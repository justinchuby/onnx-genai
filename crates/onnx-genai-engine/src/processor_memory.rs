//! Explicit request allocation domains for processor payloads. This accounts
//! owned numeric payloads, not arbitrary allocator metadata, graph IR, or RSS.
use anyhow::Context as _;
use onnx_runtime_memory_api::{DeviceKey, Tier};
use onnx_runtime_memory_governor::{
    ExternalCapacityReservation, LeaseLedger, LedgerGovernor, MemoryGovernor, MemoryLease,
    ProcessMemoryManager, RegisteredMemoryAuthority, RegisteredMemoryHolder,
};
use std::sync::{Arc, Mutex};

mod sealed {
    pub trait Sealed {}
}
#[cfg(feature = "native-backend")]
pub trait ProcessorElement: sealed::Sealed + onnx_runtime_session::HostElement {
    const ZERO: Self;
}
#[cfg(not(feature = "native-backend"))]
pub trait ProcessorElement: sealed::Sealed + Copy + Send + Sync + 'static {
    const ZERO: Self;
}
macro_rules! element {
    ($($ty:ty => $zero:expr),* $(,)?) => {$(
        impl sealed::Sealed for $ty {}
        impl ProcessorElement for $ty { const ZERO: Self = $zero; }
    )*};
}
element!(u8=>0, i8=>0, u16=>0, i16=>0, u32=>0, i32=>0, u64=>0, i64=>0, usize=>0, isize=>0, f32=>0., f64=>0., bool=>false);

/// Inspectable attribution, independent of numeric element layout. Tuples and
/// arbitrary Copy types are deliberately excluded: Copy does not prove that
/// padding is initialized or that an all-zero representation is valid.
#[derive(Clone, Copy, Debug)]
pub enum ProcessorAllocationRole {
    Scratch,
    History,
    Probabilities,
    Output,
    /// Immutable request-compiled grammar payloads shared by cursor clones.
    Program,
    /// Actual Rust serving-pool vector payload capacities, not allocator/RSS metadata.
    ServingMetadata,
    /// Native execution-state payloads and owned descriptors retained by live state or snapshots.
    SemanticState,
}
impl ProcessorAllocationRole {
    fn holder(self) -> crate::engine::memory_plan::Holder {
        use crate::engine::memory_plan::Holder;
        match self {
            Self::Scratch => Holder::ProcessorScratch,
            Self::History => Holder::ProcessorHistory,
            Self::Probabilities => Holder::ProcessorProbabilities,
            Self::Output => Holder::GenerationOutput,
            Self::Program => Holder::ConstraintProgram,
            Self::ServingMetadata => Holder::ServingMetadata,
            Self::SemanticState => Holder::NativeSessionSnapshot,
        }
    }
}

#[derive(Clone)]
pub struct ProcessorAllocationScope {
    inner: Arc<ScopeInner>,
}
struct ScopeInner {
    memory: Arc<dyn MemoryGovernor + Send + Sync>,
    storage: ScopeStorage,
    manager: Option<ProcessMemoryManager>,
    // Last: the canonical process domain outlives every allocation and grant.
    // Managed Native arrays need no extra grant; opaque backing still does.
    external: Mutex<Option<Arc<ProcessFallbackDomain>>>,
}
/// Backing allocated outside managed Native allocators still participates in
/// the exact Engine Host authority AND its shared process policy. This owns
/// conservative payload capacity, without claiming allocator/RSS facts.
struct ProcessFallbackDomain {
    manager: ProcessMemoryManager,
    authority: RegisteredMemoryAuthority,
    holder: RegisteredMemoryHolder,
}
impl ProcessFallbackDomain {
    fn new(
        memory: Arc<dyn MemoryGovernor + Send + Sync>,
        manager: &ProcessMemoryManager,
    ) -> anyhow::Result<Self> {
        let authority=manager.register_authority(DeviceKey::HOST,"processor fallback Host",Arc::new(()),memory)
            .context("register processor fallback against the owning Host authority; use the Engine's Host governor and process manager")?;
        let holder = manager
            .register_holder(&authority, "processor fallback numeric payloads", None)
            .context("register processor fallback payload owner")?;
        Ok(Self {
            manager: manager.clone(),
            authority,
            holder,
        })
    }
    fn reserve(
        &self,
        bytes: u64,
        role: ProcessorAllocationRole,
    ) -> anyhow::Result<ProcessorPayloadGrant> {
        let reservation=self.manager.reserve_external_capacity(&self.authority,&self.holder,Tier::Host,role.holder().role(),bytes)
            .with_context(||format!("admit {role:?} processor fallback payload of {bytes} bytes against shared Host/process capacity before allocation; release retained state or increase configured headroom"))?;
        Ok(ProcessorPayloadGrant::Process {
            _reservation: reservation,
        })
    }
}
impl Drop for ProcessFallbackDomain {
    fn drop(&mut self) {
        // Arrays retain the Scope until after their data and capacity owner
        // have dropped. Canonical authorities may still serve other contexts.
        let _ = self.manager.unregister_holder(&self.holder);
    }
}
enum ProcessorPayloadGrant {
    Standalone {
        _lease: MemoryLease,
    },
    Process {
        _reservation: ExternalCapacityReservation,
    },
}

enum ScopeStorage {
    /// External Rust backing and explicitly bounded standalone callers retain their
    /// own typed allocations with a real pre-allocation payload grant.
    ExternalHost,
    #[cfg(feature = "native-backend")]
    Host {
        allocator: onnx_runtime_session::HostTensorAllocator,
        already_funded: bool,
    },
}
impl ProcessorAllocationScope {
    #[cfg(feature = "native-backend")]
    pub(crate) fn ensure_matching_host_allocator(
        &self,
        allocator: &onnx_runtime_session::HostTensorAllocator,
    ) -> anyhow::Result<()> {
        let manager = self.inner.manager.as_ref().context(
            "Native proposer retained state requires the owning Engine process memory manager; use its admitted processor scope",
        )?;
        let funding = allocator.host_payload_funding().context(
            "Native proposer tensors require a governed Host provider; configure this proposer's CPU resources with the Engine Host governor and process manager",
        )?;
        anyhow::ensure!(
            funding.matches(self.inner.memory.authority_id(Tier::Host), manager),
            "Native proposer Host tensors and processor scope have different allocation authorities; bind the same Engine governor and process manager before loading the proposer"
        );
        Ok(())
    }
    pub(crate) fn same_scope(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
    #[cfg(feature = "native-backend")]
    pub(crate) fn host_authority_id(&self) -> onnx_runtime_memory_governor::MemoryAuthorityId {
        self.inner.memory.authority_id(Tier::Host)
    }
    #[cfg(test)]
    pub(crate) fn memory_governor(&self) -> &(dyn MemoryGovernor + Send + Sync) {
        self.inner.memory.as_ref()
    }
    /// A low-level caller must select a finite explicit payload budget. Engine
    /// paths instead construct a scope from their existing actual authority.
    pub fn standalone(max_bytes: u64) -> Self {
        Self {
            inner: Arc::new(ScopeInner {
                memory: Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                    DeviceKey::HOST,
                    0,
                    max_bytes,
                    0,
                ))),
                storage: ScopeStorage::ExternalHost,
                manager: None,
                external: Mutex::new(None),
            }),
        }
    }
    pub(crate) fn external_host(
        memory: Arc<dyn MemoryGovernor + Send + Sync>,
        manager: &ProcessMemoryManager,
    ) -> anyhow::Result<Self> {
        let fallback = ProcessFallbackDomain::new(Arc::clone(&memory), manager)?;
        Ok(Self {
            inner: Arc::new(ScopeInner {
                memory,
                storage: ScopeStorage::ExternalHost,
                manager: Some(manager.clone()),
                external: Mutex::new(Some(Arc::new(fallback))),
            }),
        })
    }
    #[cfg(feature = "native-backend")]
    pub(crate) fn host(
        memory: Arc<dyn MemoryGovernor + Send + Sync>,
        manager: &onnx_runtime_memory_governor::ProcessMemoryManager,
        mut allocator: onnx_runtime_session::HostTensorAllocator,
    ) -> anyhow::Result<Self> {
        let funding = allocator.host_payload_funding();
        let already_funded = funding
            .as_ref()
            .is_some_and(|domain| domain.matches(memory.authority_id(Tier::Host), manager));
        if funding.is_some() && !already_funded {
            // Do not debit or allocate through an unrelated domain. This
            // explicit staging owner is funded by this scope's Engine grant.
            allocator = onnx_runtime_session::HostTensorAllocator::standalone();
        }
        let fallback = if already_funded {
            None
        } else {
            Some(ProcessFallbackDomain::new(Arc::clone(&memory), manager)?)
        };
        Ok(Self {
            inner: Arc::new(ScopeInner {
                memory,
                storage: ScopeStorage::Host {
                    allocator,
                    already_funded,
                },
                manager: Some(manager.clone()),
                external: Mutex::new(fallback.map(Arc::new)),
            }),
        })
    }
    /// Reserve a conservative capacity BEFORE an opaque owner allocates its
    /// payload. Pair the returned token with the real backing, ensure capacity
    /// never exceeds `bytes`, and drop the backing before this token. This is
    /// not an allocator identity, measured residency, or a whole-RSS promise.
    pub fn reserve_external(
        &self,
        bytes: u64,
        role: ProcessorAllocationRole,
    ) -> anyhow::Result<ProcessorExternalAdmission> {
        Ok(ProcessorExternalAdmission {
            bytes,
            _grant: self.reserve_payload_capacity(bytes, role)?,
            _scope: self.clone(),
        })
    }
    /// Cold metadata admission in this scope's original Host/process domain.
    /// Callers binding this capability to an EP must match its actual ordinary
    /// Host allocation proof before allocating backing. This is not a complete
    /// allocator/RSS receipt or an issuer carried by a borrowed EP kernel scope.
    #[cfg(feature = "native-backend")]
    pub fn host_resource_funding(
        &self,
    ) -> anyhow::Result<onnx_runtime_ep_api::resources::ResourceFunding> {
        let manager = self.inner.manager.as_ref().context(
            "cold Host metadata requires the owning Host/process manager; use the Engine processor scope rather than a standalone or device-only budget",
        )?;
        let source = self.process_fallback_domain(manager)?;
        let domain = onnx_runtime_ep_api::resources::ResourceDomain::new(manager);
        domain.register_funding(source.authority.clone(), "cold Host metadata backing")
            .context("register metadata backing against the original processor Host authority and process policy")
    }
    fn process_fallback_domain(
        &self,
        manager: &ProcessMemoryManager,
    ) -> anyhow::Result<Arc<ProcessFallbackDomain>> {
        let existing = self
            .inner
            .external
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        let domain = if let Some(existing) = existing {
            existing
        } else {
            // Canonical authority lookup and governor callbacks run outside
            // the Scope mutex. Concurrent initializers share one winner;
            // losing temporary holders retire after releasing every lock.
            let candidate = Arc::new(ProcessFallbackDomain::new(
                Arc::clone(&self.inner.memory),
                manager,
            )?);
            let winner = {
                let mut external = self
                    .inner
                    .external
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                Arc::clone(external.get_or_insert_with(|| Arc::clone(&candidate)))
            };
            drop(candidate);
            winner
        };
        Ok(domain)
    }
    fn reserve_payload_capacity(
        &self,
        bytes: u64,
        role: ProcessorAllocationRole,
    ) -> anyhow::Result<Option<ProcessorPayloadGrant>> {
        if bytes == 0 {
            return Ok(None);
        }
        let grant = if let Some(manager) = &self.inner.manager {
            let domain = self.process_fallback_domain(manager)?;
            domain.reserve(bytes, role)?
        } else {
            let holder = role.holder();
            ProcessorPayloadGrant::Standalone {_lease:self.inner.memory.reserve(Tier::Host,bytes,holder.role(),holder.id())
                .with_context(||format!("admit {role:?} standalone processor payload of {bytes} bytes before allocation; reduce payload size or increase its explicit budget"))?}
        };
        Ok(Some(grant))
    }

    pub fn allocate<T: ProcessorElement>(
        &self,
        length: usize,
        role: ProcessorAllocationRole,
    ) -> anyhow::Result<ProcessorArray<T>> {
        // SAFETY: the global zeroed allocator returns null or an initialized
        // allocation matching the requested layout and Box deallocation policy.
        unsafe { self.allocate_with(length, role, |layout| std::alloc::alloc_zeroed(layout)) }
    }
    /// The allocator must return null or uniquely owned, zero-initialized
    /// global-allocator storage with precisely the requested layout.
    unsafe fn allocate_with<T: ProcessorElement>(
        &self,
        length: usize,
        role: ProcessorAllocationRole,
        allocate: impl FnOnce(std::alloc::Layout) -> *mut u8,
    ) -> anyhow::Result<ProcessorArray<T>> {
        let bytes = length.checked_mul(std::mem::size_of::<T>()).context(
            "processor payload length overflows; reduce vocabulary/history or request limits",
        )?;
        let bytes64 = u64::try_from(bytes).context(
            "processor payload bytes exceed the authority counter; reduce request limits",
        )?;
        if length == 0 {
            return Ok(ProcessorArray {
                data: ArrayStorage::Empty,
                _grant: None,
                scope: self.clone(),
                role,
            });
        }
        let needs_grant = match &self.inner.storage {
            ScopeStorage::ExternalHost => true,
            #[cfg(feature = "native-backend")]
            ScopeStorage::Host { already_funded, .. } => !already_funded,
        };
        let grant = if needs_grant {
            self.reserve_payload_capacity(bytes64, role)?
        } else {
            None
        };
        let data = match &self.inner.storage {
            ScopeStorage::ExternalHost=> {
                // Allocate the exact typed layout once: Vec shrink-to-box
                // must not introduce an implicit second live allocation.
                let layout = std::alloc::Layout::array::<T>(length).context("processor external Host payload exceeds addressable layout; shorten the request")?;
                // SAFETY: nonempty sealed zero-valid primitive elements have
                // nonzero size and valid all-zero representations. The exact
                // typed allocation is immediately installed in its Box owner.
                let pointer = allocate(layout).cast::<T>();
                let pointer = std::ptr::NonNull::new(pointer)
                    .ok_or_else(|| onnx_runtime_memory_api::MemoryError::AllocationFailed {
                        tier: "host",
                        requested: bytes64,
                        reason: format!("global allocator returned null for {role:?} processor payload of {length} elements aligned to {} bytes; release Host memory or reduce request limits", layout.align()),
                    })
                    .with_context(|| format!("allocate {role:?} processor external Host payload after capacity admission"))?;
                // SAFETY: pointer belongs to the global allocator with exactly
                // Layout::array::<T>(length); Box releases that same layout.
                let values = unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(pointer.as_ptr(), length)) };
                ArrayStorage::Reference(values)
            }
            #[cfg(feature="native-backend")]
            ScopeStorage::Host { allocator, .. }=>ArrayStorage::Host(allocator.array::<T>(length).with_context(||format!("allocate {role:?} processor payload of {length} elements ({bytes} bytes) in its Host domain; release retained state or increase Host headroom"))?),
        };
        Ok(ProcessorArray {
            data,
            _grant: grant,
            scope: self.clone(),
            role,
        })
    }
}

/// Unique capacity owner for caller-managed opaque backing. Store the actual
/// data before this field in a private owner so its allocation is destroyed
/// before capacity is refunded. Cloning the Scope does not clone this token.
pub struct ProcessorExternalAdmission {
    bytes: u64,
    _grant: Option<ProcessorPayloadGrant>,
    // Last: registrations survive grant settlement, even beyond Engine drop.
    _scope: ProcessorAllocationScope,
}
impl ProcessorExternalAdmission {
    pub fn bytes(&self) -> u64 {
        self.bytes
    }
    /// Hand a preflighted share to its independent backing owner without a
    /// second capacity claim. An oversized split leaves this owner unchanged.
    #[cfg(feature = "native-backend")]
    pub(crate) fn split_off(&mut self, bytes: u64) -> anyhow::Result<Self> {
        anyhow::ensure!(
            bytes <= self.bytes,
            "cannot split {bytes} bytes from a processor descriptor admission of {} bytes; use the checked remaining inventory",
            self.bytes
        );
        let grant = match self._grant.as_mut() {
            Some(ProcessorPayloadGrant::Standalone { _lease }) => {
                Some(ProcessorPayloadGrant::Standalone {
                    _lease: _lease.split_off(bytes)?,
                })
            }
            Some(ProcessorPayloadGrant::Process { _reservation }) => {
                Some(ProcessorPayloadGrant::Process {
                    _reservation: _reservation.split_off(bytes)?,
                })
            }
            None => None,
        };
        self.bytes -= bytes;
        Ok(Self {
            bytes,
            _grant: grant,
            _scope: self._scope.clone(),
        })
    }

    /// Release only the part of a unique opaque grant no longer needed by its
    /// actual backing. This never acquires capacity or creates a new failure.
    pub(crate) fn shrink_to(&mut self, retained_bytes: u64) {
        let released = self.bytes.saturating_sub(retained_bytes);
        match self._grant.as_mut() {
            Some(ProcessorPayloadGrant::Standalone { _lease }) => {
                _lease.shrink(released);
            }
            Some(ProcessorPayloadGrant::Process { _reservation }) => {
                _reservation.shrink(released);
            }
            None => {}
        }
        self.bytes -= released;
    }
}
impl std::fmt::Debug for ProcessorExternalAdmission {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ProcessorExternalAdmission")
            .field("bytes", &self.bytes)
            .finish_non_exhaustive()
    }
}

/// Unique mutable storage; no mutable Arc alias, ungoverned resize, byte view,
/// or Vec escape. Deep clone/resize admits the true old+new live peak first.
pub struct ProcessorArray<T: ProcessorElement> {
    data: ArrayStorage<T>,
    _grant: Option<ProcessorPayloadGrant>,
    scope: ProcessorAllocationScope,
    role: ProcessorAllocationRole,
}
enum ArrayStorage<T: ProcessorElement> {
    Empty,
    Reference(Box<[T]>),
    #[cfg(feature = "native-backend")]
    Host(onnx_runtime_session::OwnedHostArray<T>),
}
/// A local numeric candidate that must not enter the published idle cache
/// until every fallible step in its aggregate has succeeded.
pub(crate) struct PendingProcessorArray<T: ProcessorElement> {
    array: Option<ProcessorArray<T>>,
}
impl<T: ProcessorElement> PendingProcessorArray<T> {
    pub(crate) fn allocation_scope(&self) -> &ProcessorAllocationScope {
        &self
            .array
            .as_ref()
            .expect("pending processor array is owned")
            .scope
    }
    pub(crate) fn new(array: ProcessorArray<T>) -> Self {
        Self { array: Some(array) }
    }
    pub(crate) fn len(&self) -> usize {
        self.array
            .as_ref()
            .expect("pending processor array is owned")
            .len()
    }
    pub(crate) fn as_slice(&self) -> &[T] {
        self.array
            .as_ref()
            .expect("pending processor array is owned")
            .as_slice()
    }
    pub(crate) fn as_mut_slice(&mut self) -> &mut [T] {
        self.array
            .as_mut()
            .expect("pending processor array is owned")
            .as_mut_slice()
    }
    pub(crate) fn publish(mut self) -> ProcessorArray<T> {
        self.array
            .take()
            .expect("pending processor array publishes once")
    }
}
impl fancy_regex::budget::ExternalArray for PendingProcessorArray<usize> {
    type Element = usize;
    fn as_slice(&self) -> &[usize] {
        PendingProcessorArray::as_slice(self)
    }
    fn as_mut_slice(&mut self) -> &mut [usize] {
        PendingProcessorArray::as_mut_slice(self)
    }
}

impl<T: ProcessorElement> Drop for PendingProcessorArray<T> {
    fn drop(&mut self) {
        if let Some(array) = &self.array {
            array.require_backing_release();
        }
    }
}
impl<T: ProcessorElement> ProcessorArray<T> {
    /// Ask the original Host provider to retire this backing at its final drop.
    /// Reference storage already releases its backing and grant on drop.
    pub(crate) fn require_backing_release(&self) {
        #[cfg(feature = "native-backend")]
        if let ArrayStorage::Host(array) = &self.data {
            array.require_backing_release();
        }
    }
    pub fn as_slice(&self) -> &[T] {
        match &self.data {
            ArrayStorage::Empty => &[],
            ArrayStorage::Reference(values) => values,
            #[cfg(feature = "native-backend")]
            ArrayStorage::Host(values) => values.as_slice(),
        }
    }
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        match &mut self.data {
            ArrayStorage::Empty => &mut [],
            ArrayStorage::Reference(values) => values,
            #[cfg(feature = "native-backend")]
            ArrayStorage::Host(values) => values.as_mut_slice(),
        }
    }
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn try_clone(&self) -> anyhow::Result<Self> {
        let mut replacement = self.scope.allocate(self.len(), self.role)?;
        replacement.as_mut_slice().copy_from_slice(self.as_slice());
        Ok(replacement)
    }
    pub fn try_resize(&mut self, length: usize) -> anyhow::Result<()> {
        if length == self.len() {
            return Ok(());
        }
        let mut replacement = self.scope.allocate(length, self.role)?;
        let retained = length.min(self.len());
        replacement.as_mut_slice()[..retained].copy_from_slice(&self.as_slice()[..retained]);
        *self = replacement;
        Ok(())
    }
}
impl<T: ProcessorElement + std::fmt::Debug> std::fmt::Debug for ProcessorArray<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_slice().fmt(f)
    }
}

impl crate::Engine {
    /// Capacity-only admission for explicitly caller-owned Host payloads. This
    /// uses the actual governor/process domain without retaining a Native array
    /// allocator or claiming that an opaque Rust allocation is managed backing.
    pub fn external_host_allocation_scope(&self) -> anyhow::Result<ProcessorAllocationScope> {
        ProcessorAllocationScope::external_host(
            Arc::new(self.governor.memory().clone()),
            &self.governor.process_memory_manager(),
        )
    }

    /// Construct a processor scope from this Engine's actual immutable Host allocation domain.
    pub fn processor_allocation_scope(&self) -> anyhow::Result<ProcessorAllocationScope> {
        let memory: Arc<dyn MemoryGovernor + Send + Sync> =
            Arc::new(self.governor.memory().clone());
        #[cfg(feature = "native-backend")]
        if self.decode_backend == crate::EngineDecodeBackend::Native {
            let allocator = if let Some(decoder) = self.native_session.as_ref() {
                Some(crate::native_decode::host_tensors_for_session(
                    decoder.inference_session(),
                )?)
            } else {
                self.workflow.processor_host_tensor_allocator(
                    memory.authority_id(Tier::Host),
                    &self.governor.process_memory_manager(),
                )?
            };
            // A primitive-only workflow has no provider allocator at all. Its
            // real Rust backing is funded by the same Host/process admission;
            // this changes storage policy, never the execution backend.
            let Some(allocator) = allocator else {
                return ProcessorAllocationScope::external_host(
                    memory,
                    &self.governor.process_memory_manager(),
                );
            };
            return ProcessorAllocationScope::host(
                memory,
                &self.governor.process_memory_manager(),
                allocator,
            );
        }
        ProcessorAllocationScope::external_host(memory, &self.governor.process_memory_manager())
    }
}

impl<T: ProcessorElement> std::ops::Deref for ProcessorArray<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}
impl<'a, T: ProcessorElement> IntoIterator for &'a ProcessorArray<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

impl<T: ProcessorElement + PartialEq> PartialEq for ProcessorArray<T> {
    fn eq(&self, other: &Self) -> bool {
        self.as_slice() == other.as_slice()
    }
}
impl<T: ProcessorElement> AsRef<[T]> for ProcessorArray<T> {
    fn as_ref(&self) -> &[T] {
        self.as_slice()
    }
}

#[cfg(test)]
pub(crate) mod tests {
    #[cfg(feature = "native-backend")]
    #[test]
    fn standalone_payload_scope_cannot_masquerade_as_managed_session_host_funding() {
        let scope = super::ProcessorAllocationScope::standalone(4096);
        let error = match scope.host_resource_funding() {
            Ok(_) => panic!("standalone payload scope created a process Host capability"),
            Err(error) => error,
        };
        assert!(
            format!("{error:#}").contains("owning Host/process manager"),
            "{error:#}"
        );
        assert_eq!(
            scope.inner.memory.used(onnx_runtime_memory_api::Tier::Host),
            0
        );
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn cold_scope_metadata_keeps_actual_host_quota_and_rejects_standalone_issuance() {
        struct Metadata {
            bytes: Box<[u8; 8]>,
            _funding: onnx_runtime_ep_api::resources::ResourceGrant,
        }
        let standalone = super::ProcessorAllocationScope::standalone(4096);
        let error = standalone
            .host_resource_funding()
            .err()
            .expect("standalone has no process authority");
        assert!(format!("{error:#}").contains("owning Host/process manager"));
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            16,
            0,
        )));
        let context = allocator(&manager, books.clone());
        let scope =
            ProcessorAllocationScope::host(books.clone(), &manager, context.clone()).unwrap();
        let funding = scope.host_resource_funding().unwrap();
        assert!(funding.matches_host_payload(&context.host_payload_funding().unwrap()));
        let metadata = Metadata {
            _funding: funding
                .reserve(
                    onnx_runtime_ep_api::resources::ResourceClass::SessionWorkspace,
                    8,
                )
                .unwrap(),
            bytes: Box::new([7; 8]),
        };
        let array = context.array::<u8>(8).unwrap();
        assert_eq!(books.used(Tier::Host), 16);
        assert_eq!(manager.process_used(Tier::Host), 16);
        assert!(context.array::<u8>(1).is_err());
        assert_eq!(metadata.bytes.as_slice(), &[7; 8]);
        array.require_backing_release();
        drop(array);
        assert_eq!(books.used(Tier::Host), 8);
        assert_eq!(manager.process_used(Tier::Host), 8);
        drop(metadata);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
    use super::*;
    #[cfg(feature = "native-backend")]
    fn assert_engine_scope_process_quota_and_last_owner(
        engine: crate::Engine,
    ) -> anyhow::Result<()> {
        let manager = engine.governor.process_memory_manager();
        let scope = engine.processor_allocation_scope()?;
        let before = manager.process_used(Tier::Host);
        manager.set_process_limit(Tier::Host, before.checked_add(8).unwrap())?;
        let mut values = scope.allocate::<u32>(2, ProcessorAllocationRole::History)?;
        values.as_mut_slice().copy_from_slice(&[17, 23]);
        assert_eq!(manager.process_used(Tier::Host), before + 8);
        let failure = scope
            .allocate::<u8>(1, ProcessorAllocationRole::Scratch)
            .unwrap_err();
        assert!(
            failure
                .chain()
                .any(|cause| cause.is::<onnx_runtime_memory_api::MemoryError>()),
            "{failure:#}"
        );
        assert_eq!(values.as_slice(), [17, 23]);
        assert_eq!(manager.process_used(Tier::Host), before + 8);
        drop(values);
        let retry = scope.allocate::<u32>(2, ProcessorAllocationRole::History)?;
        assert_eq!(retry.as_slice(), [0, 0]);
        drop(engine);
        drop(scope);
        assert!(
            manager.process_used(Tier::Host) >= 8,
            "real payload keeps its admission after Engine/scope drop"
        );
        drop(retry);
        assert_eq!(manager.process_used(Tier::Host), 0);
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_primitive_workflow_scope_enforces_process_quota_and_keeps_last_owner()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        std::fs::write(
            root.path().join("inference_metadata.yaml"),
            r#"
pipeline:
  workflow:
    manifest: { adapter_abis: {} }
    inputs:
      value:
        contract: { dtype: int64, shape: [count] }
        role: { kind: opaque }
        source: { kind: literal }
        required: true
        default: 99
    outputs:
      result:
        contract: { dtype: int64, shape: [count] }
        role: tokens
        stage: pre_adapter
    components: {}
    steps:
      - { kind: emit, value: value, output: result, mode: replace }
"#,
        )?;
        let mut engine = crate::Engine::from_dir(root.path(), crate::fixture_engine_config())?;
        assert_eq!(engine.decode_backend, crate::EngineDecodeBackend::Native);
        assert!(engine.native_session.is_none());
        let output = engine.run_pipeline(crate::PipelineGenerateRequest::new(
            crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(vec![])),
        ))?;
        assert_eq!(output["result"].to_vec_i64()?, [99]);
        drop(output);
        assert_engine_scope_process_quota_and_last_owner(engine)
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn native_component_workflow_scope_enforces_process_quota_without_decoder_or_ort()
    -> anyhow::Result<()> {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained");
        let mut engine = crate::Engine::from_dir(&root, crate::fixture_engine_config())?;
        assert_eq!(engine.decode_backend, crate::EngineDecodeBackend::Native);
        assert!(engine.native_session.is_none());
        {
            let (mut session, _) = engine.open_realtime_session(
                onnx_genai_metadata::RealtimeMode::Realtime,
                &[],
                crate::TextResources::default(),
                crate::GenerationControl::new(),
            )?;
            let output = session.step(
                crate::realtime::RealtimeInput::Generate(&[7]),
                crate::realtime::RealtimeTokenBudget::Unlimited,
                crate::GenerationControl::new(),
            )?;
            assert_eq!(output.tokens, [31]);
        }
        assert!(engine.workflow.native_component_run_count().unwrap() > 0);
        assert_engine_scope_process_quota_and_last_owner(engine)
    }

    #[test]
    fn explicit_reference_scope_refuses_real_old_new_peak_and_preserves_retry() {
        let scope = ProcessorAllocationScope::standalone(36);
        let mut values = scope
            .allocate::<u32>(3, ProcessorAllocationRole::History)
            .unwrap();
        values.as_mut_slice().copy_from_slice(&[2, 3, 5]);
        let blocker = scope
            .allocate::<u8>(8, ProcessorAllocationRole::Scratch)
            .unwrap();
        assert!(values.try_resize(6).is_err());
        assert_eq!(values.as_slice(), &[2, 3, 5]);
        assert_eq!(scope.inner.memory.used(Tier::Host), 20);
        drop(blocker);
        values.try_resize(6).unwrap();
        assert_eq!(values.as_slice(), &[2, 3, 5, 0, 0, 0]);
        assert_eq!(scope.inner.memory.used(Tier::Host), 24);
        assert!(values.try_clone().is_err());
        drop(values);
        assert_eq!(scope.inner.memory.used(Tier::Host), 0);
    }
    #[test]
    fn explicit_zero_budget_allows_empty_owner_but_rejects_initialized_nonempty_payload() {
        let scope = ProcessorAllocationScope::standalone(0);
        let empty = scope
            .allocate::<f32>(0, ProcessorAllocationRole::Scratch)
            .unwrap();
        assert!(empty.is_empty());
        assert!(
            scope
                .allocate::<bool>(1, ProcessorAllocationRole::Scratch)
                .is_err()
        );
        let scope = ProcessorAllocationScope::standalone(2);
        let mut flags = scope
            .allocate::<bool>(2, ProcessorAllocationRole::Scratch)
            .unwrap();
        assert_eq!(flags.as_slice(), &[false, false]);
        flags.as_mut_slice()[1] = true;
        assert_eq!(flags.as_slice(), &[false, true]);
    }

    #[test]
    fn external_allocator_null_preserves_typed_cause_and_refunds_only_failed_admission() {
        let manager =
            ProcessMemoryManager::with_limits(onnx_runtime_memory_governor::ProcessMemoryLimits {
                host_bytes: 64,
                ..onnx_runtime_memory_governor::ProcessMemoryLimits::UNLIMITED
            })
            .unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            64,
            0,
        )));
        let scope = ProcessorAllocationScope::external_host(books.clone(), &manager).unwrap();
        let mut existing = scope
            .allocate::<u32>(2, ProcessorAllocationRole::History)
            .unwrap();
        existing.as_mut_slice().copy_from_slice(&[3, 5]);
        let pointer = existing.as_slice().as_ptr();
        let baseline = books.used(Tier::Host);
        // SAFETY: null is a permitted allocator result. The callback observes
        // the actual admitted peak without allocating or causing real OOM.
        let failure = unsafe {
            scope.allocate_with::<u32>(4, ProcessorAllocationRole::Scratch, |layout| {
                assert_eq!(layout.size(), 16);
                assert_eq!(layout.align(), std::mem::align_of::<u32>());
                assert_eq!(books.used(Tier::Host), baseline + 16);
                assert_eq!(manager.process_used(Tier::Host), baseline + 16);
                std::ptr::null_mut()
            })
        }
        .unwrap_err();
        assert!(
            failure.chain().any(|cause| matches!(
                cause.downcast_ref::<onnx_runtime_memory_api::MemoryError>(),
                Some(onnx_runtime_memory_api::MemoryError::AllocationFailed {
                    tier: "host",
                    requested: 16,
                    ..
                })
            )),
            "{failure:#}"
        );
        assert!(format!("{failure:#}").contains("global allocator returned null"));
        assert_eq!(books.used(Tier::Host), baseline);
        assert_eq!(manager.process_used(Tier::Host), baseline);
        assert_eq!(existing.as_slice().as_ptr(), pointer);
        assert_eq!(existing.as_slice(), &[3, 5]);
        assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 1);
        let retry = scope
            .allocate::<u32>(4, ProcessorAllocationRole::Scratch)
            .unwrap();
        assert_eq!(retry.as_slice(), &[0; 4]);
        drop(retry);
        drop(existing);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
    }

    #[test]
    fn reference_scope_enforces_real_process_peak_and_keeps_last_owner_funded() {
        let manager =
            ProcessMemoryManager::with_limits(onnx_runtime_memory_governor::ProcessMemoryLimits {
                host_bytes: 36,
                ..onnx_runtime_memory_governor::ProcessMemoryLimits::UNLIMITED
            })
            .unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            64,
            0,
        )));
        let scope = ProcessorAllocationScope::external_host(books.clone(), &manager).unwrap();
        let second_scope =
            ProcessorAllocationScope::external_host(books.clone(), &manager).unwrap();
        assert_eq!(
            manager.snapshot().unwrap().authority_count,
            1,
            "same physical Host books must not create another authority"
        );
        let mut values = scope
            .allocate::<u32>(3, ProcessorAllocationRole::History)
            .unwrap();
        values.as_mut_slice().copy_from_slice(&[2, 3, 5]);
        let blocker = second_scope
            .allocate::<u8>(20, ProcessorAllocationRole::Scratch)
            .unwrap();
        assert_eq!(books.used(Tier::Host), 32);
        assert_eq!(manager.process_used(Tier::Host), 32);
        assert!(
            values.try_resize(6).is_err(),
            "Host ledger can fit 56B but the real shared process ceiling is 36B"
        );
        assert_eq!(values.as_slice(), &[2, 3, 5]);
        assert_eq!(books.used(Tier::Host), 32);
        assert_eq!(manager.process_used(Tier::Host), 32);
        drop(blocker);
        values.try_resize(6).unwrap();
        assert_eq!(values.as_slice(), &[2, 3, 5, 0, 0, 0]);
        assert_eq!(books.used(Tier::Host), 24);
        assert_eq!(manager.process_used(Tier::Host), 24);
        assert!(values.try_clone().is_err());
        let retained = Arc::new(values);
        let alias = Arc::clone(&retained);
        drop(scope);
        drop(second_scope);
        drop(retained);
        assert_eq!(manager.process_used(Tier::Host), 24);
        assert_eq!(alias.as_slice(), &[2, 3, 5, 0, 0, 0]);
        drop(alias);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        let snapshot = manager.snapshot().unwrap();
        assert!(snapshot.external_capacities.is_empty());
        assert!(
            snapshot.allocations.is_empty(),
            "reference payload has capacity ownership without invented allocator identity"
        );
    }

    #[test]
    fn opaque_standalone_owner_holds_real_string_capacity_until_data_drop() {
        struct OwnedText {
            data: String,
            _admission: ProcessorExternalAdmission,
        }
        let scope = ProcessorAllocationScope::standalone(8);
        let books = Arc::clone(&scope.inner.memory);
        let admission = scope
            .reserve_external(8, ProcessorAllocationRole::Output)
            .unwrap();
        let data = String::from("payload");
        assert!(data.capacity() as u64 <= admission.bytes());
        let owner = OwnedText {
            data,
            _admission: admission,
        };
        assert!(
            scope
                .reserve_external(1, ProcessorAllocationRole::Output)
                .is_err()
        );
        drop(scope);
        assert_eq!(owner.data, "payload");
        assert_eq!(books.used(Tier::Host), 8);
        drop(owner);
        assert_eq!(books.used(Tier::Host), 0);
        let zero = ProcessorAllocationScope::standalone(0)
            .reserve_external(0, ProcessorAllocationRole::Output)
            .unwrap();
        assert_eq!(zero.bytes(), 0);
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn matching_native_scope_funds_opaque_output_beside_managed_arrays_once() {
        struct OwnedText {
            data: String,
            _admission: ProcessorExternalAdmission,
        }
        let manager =
            ProcessMemoryManager::with_limits(onnx_runtime_memory_governor::ProcessMemoryLimits {
                host_bytes: 8,
                ..onnx_runtime_memory_governor::ProcessMemoryLimits::UNLIMITED
            })
            .unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            32,
            0,
        )));
        let memory =
            onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone()).unwrap();
        let scope = ProcessorAllocationScope::host(
            books.clone(),
            &manager,
            allocator_in_memory(memory.clone()),
        )
        .unwrap();
        assert!(
            scope.inner.external.lock().unwrap().is_none(),
            "matching arrays need no external capacity domain"
        );
        let array = scope
            .allocate::<u8>(4, ProcessorAllocationRole::Scratch)
            .unwrap();
        assert_eq!(books.used(Tier::Host), 4);
        assert_eq!(manager.process_used(Tier::Host), 4);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
        assert!(
            scope
                .reserve_external(5, ProcessorAllocationRole::Output)
                .is_err(),
            "shared process ceiling must cover opaque backing too"
        );
        assert_eq!(books.used(Tier::Host), 4);
        assert_eq!(manager.process_used(Tier::Host), 4);
        let admission = scope
            .reserve_external(4, ProcessorAllocationRole::Output)
            .unwrap();
        let data = String::from("text");
        assert!(data.capacity() as u64 <= admission.bytes());
        let output = OwnedText {
            data,
            _admission: admission,
        };
        let snapshot = manager.snapshot().unwrap();
        assert_eq!(snapshot.authority_count, 1);
        assert_eq!(snapshot.external_capacities.len(), 1);
        assert_eq!(
            snapshot.external_capacities[0].role,
            onnx_runtime_memory_api::MemoryRole::Workspace { step_scoped: false }
        );
        assert_eq!(books.used(Tier::Host), 8);
        assert_eq!(manager.process_used(Tier::Host), 8);
        drop(scope);
        drop(array);
        assert_eq!(output.data, "text");
        assert_eq!(books.used(Tier::Host), 8);
        assert_eq!(manager.process_used(Tier::Host), 8);
        assert_eq!(memory.retained_bytes(), 4);
        assert_eq!(memory.trim_idle(u64::MAX).unwrap(), 4);
        assert_eq!(output.data, "text");
        assert_eq!(books.used(Tier::Host), 4);
        assert_eq!(manager.process_used(Tier::Host), 4);
        drop(output);
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
    }

    #[cfg(feature = "native-backend")]
    #[test]
    fn concurrent_opaque_admission_uses_one_canonical_scope_domain() {
        let manager =
            ProcessMemoryManager::with_limits(onnx_runtime_memory_governor::ProcessMemoryLimits {
                host_bytes: 8,
                ..onnx_runtime_memory_governor::ProcessMemoryLimits::UNLIMITED
            })
            .unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            16,
            0,
        )));
        let scope = ProcessorAllocationScope::host(
            books.clone(),
            &manager,
            allocator(&manager, books.clone()),
        )
        .unwrap();
        let start = Arc::new(std::sync::Barrier::new(3));
        let (ready_tx, ready_rx) = std::sync::mpsc::channel();
        let mut tasks = Vec::new();
        let mut releases = Vec::new();
        for _ in 0..2 {
            let scope = scope.clone();
            let start = Arc::clone(&start);
            let ready = ready_tx.clone();
            let (release_tx, release_rx) = std::sync::mpsc::channel();
            releases.push(release_tx);
            tasks.push(std::thread::spawn(move || {
                start.wait();
                let admission = scope.reserve_external(4, ProcessorAllocationRole::Output);
                ready.send(admission.is_ok()).unwrap();
                let _ = release_rx.recv_timeout(std::time::Duration::from_secs(5));
                admission
            }));
        }
        start.wait();
        let admitted = [
            ready_rx.recv_timeout(std::time::Duration::from_secs(5)),
            ready_rx.recv_timeout(std::time::Duration::from_secs(5)),
        ];
        let snapshot = manager.snapshot().unwrap();
        for release in releases {
            let _ = release.send(());
        }
        let owners = tasks
            .into_iter()
            .map(|task| task.join().unwrap())
            .collect::<anyhow::Result<Vec<_>>>()
            .unwrap();
        assert!(admitted.iter().all(|result| matches!(result, Ok(true))));
        assert_eq!(snapshot.authority_count, 1);
        assert_eq!(snapshot.external_capacities.len(), 2);
        assert_eq!(
            snapshot.external_capacities[0].holder, snapshot.external_capacities[1].holder,
            "lazy initialization must publish one shared owner domain"
        );
        assert_eq!(manager.process_used(Tier::Host), 8);
        assert_eq!(books.used(Tier::Host), 8);
        drop(owners);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(books.used(Tier::Host), 0);
    }

    #[cfg(feature = "native-backend")]
    fn allocator(
        manager: &onnx_runtime_memory_governor::ProcessMemoryManager,
        books: Arc<LedgerGovernor>,
    ) -> onnx_runtime_session::HostTensorAllocator {
        allocator_in_memory(onnx_runtime_ep_cpu::CpuBufferMemory::governed(manager, books).unwrap())
    }
    #[cfg(feature = "native-backend")]
    pub(crate) fn allocator_in_memory(
        memory: onnx_runtime_ep_cpu::CpuBufferMemory,
    ) -> onnx_runtime_session::HostTensorAllocator {
        use onnx_runtime_ep_cpu::{CpuExecutionProvider, CpuMemoryResources};
        let cpu = Arc::new(
            CpuExecutionProvider::initialized_with_resources(
                CpuMemoryResources::default()
                    .with_buffer_memory(memory)
                    .unwrap(),
            )
            .unwrap(),
        );
        let mut graph = onnx_runtime_ir::Graph::new();
        graph.opset_imports.insert(String::new(), 17);
        let value = graph.create_named_value(
            "input",
            onnx_runtime_ir::DataType::Uint8,
            onnx_runtime_ir::static_shape([0]),
        );
        graph.add_input(value);
        graph.add_output(value);
        let session = onnx_runtime_session::InferenceSession::from_graph_with_provider(
            graph,
            Arc::new(onnx_runtime_loader::WeightStore::new()),
            std::path::Path::new("."),
            cpu,
            None,
        )
        .unwrap();
        session.host_tensor_allocator().unwrap()
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn matching_domain_charges_once_and_retains_actual_funding_until_last_array_owner() {
        let manager = onnx_runtime_memory_governor::ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            36,
            0,
        )));
        let context = allocator(&manager, books.clone());
        let scope = ProcessorAllocationScope::host(books.clone(), &manager, context).unwrap();
        let mut values = scope
            .allocate::<f32>(3, ProcessorAllocationRole::Probabilities)
            .unwrap();
        values.as_mut_slice().copy_from_slice(&[0.25, 0.5, 0.25]);
        assert_eq!(books.used(Tier::Host), 12);
        assert_eq!(manager.process_used(Tier::Host), 12);
        let retained = Arc::new(values);
        let alias = retained.clone();
        drop(scope);
        drop(retained);
        assert_eq!(alias.as_slice(), &[0.25, 0.5, 0.25]);
        assert_eq!(books.used(Tier::Host), 12);
        drop(alias);
        assert_eq!(books.used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().allocations.is_empty());
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn foreign_manager_or_authority_uses_scope_grant_without_foreign_allocations() {
        for foreign_authority in [false, true] {
            let local = onnx_runtime_memory_governor::ProcessMemoryManager::new().unwrap();
            let foreign = onnx_runtime_memory_governor::ProcessMemoryManager::new().unwrap();
            let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                DeviceKey::HOST,
                0,
                36,
                0,
            )));
            let other = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                DeviceKey::HOST,
                0,
                36,
                0,
            )));
            let (context_manager, context_books) = if foreign_authority {
                (&local, other.clone())
            } else {
                (&foreign, books.clone())
            };
            let context = allocator(context_manager, context_books);
            local.set_process_limit(Tier::Host, 11).unwrap();
            let scope = ProcessorAllocationScope::host(books.clone(), &local, context).unwrap();
            assert!(
                scope
                    .allocate::<u32>(3, ProcessorAllocationRole::History)
                    .is_err()
            );
            assert_eq!(books.used(Tier::Host), 0);
            assert_eq!(local.process_used(Tier::Host), 0);
            assert_eq!(foreign.process_used(Tier::Host), 0);
            local.set_process_limit(Tier::Host, 12).unwrap();
            let values = scope
                .allocate::<u32>(3, ProcessorAllocationRole::History)
                .unwrap();
            assert_eq!(books.used(Tier::Host), 12);
            assert_eq!(other.used(Tier::Host), 0);
            assert_eq!(local.process_used(Tier::Host), 12);
            assert_eq!(foreign.process_used(Tier::Host), 0);
            drop(values);
            assert_eq!(books.used(Tier::Host), 0);
            assert_eq!(local.process_used(Tier::Host), 0);
            assert!(local.snapshot().unwrap().external_capacities.is_empty());
        }
    }
}
