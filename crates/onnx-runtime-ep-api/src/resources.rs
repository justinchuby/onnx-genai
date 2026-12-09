//! Funded native resource leases passed from an operation to its child kernels.
use crate::{EpError, Result, WorkspaceView};
use onnx_runtime_ir::DeviceId;
use onnx_runtime_memory_api::MemoryRole;
use onnx_runtime_memory_governor::{
    ExternalCapacityReservation, ProcessMemoryManager, RegisteredMemoryAuthority,
    RegisteredMemoryHolder,
};
use std::{
    num::NonZeroU64,
    ptr::NonNull,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

/// Backend-issued binding identity for its native ABI and provider context.
/// It identifies the resource slot, independently of operator or model identity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResourceBinding(pub [u8; 16]);

/// One classification determines both the ledger role and retention lifetime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ResourceClass {
    Weights,
    SessionWorkspace,
    KvCache,
    StepWorkspace,
}
impl ResourceClass {
    pub const fn memory_role(self) -> MemoryRole {
        match self {
            Self::Weights => MemoryRole::Weights,
            Self::SessionWorkspace => MemoryRole::Workspace { step_scoped: false },
            Self::KvCache => MemoryRole::KvCache,
            Self::StepWorkspace => MemoryRole::Workspace { step_scoped: true },
        }
    }
}
/// An operation may need the same native binding on several target devices.
/// Funding can still come from one physical UMA/Host domain.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResourceSlot {
    pub binding: ResourceBinding,
    pub device: DeviceId,
    pub class: ResourceClass,
}
struct DomainInner {
    manager: ProcessMemoryManager,
    sources: std::sync::Mutex<Vec<Arc<FundingInner>>>,
}
struct FundingInner {
    manager: ProcessMemoryManager,
    authority: RegisteredMemoryAuthority,
    holder: RegisteredMemoryHolder,
}
impl Drop for FundingInner {
    fn drop(&mut self) {
        if let Err(error) = self.manager.unregister_holder(&self.holder) {
            eprintln!(
                "native funding source cannot retire its holder: {error}; inspect retained capacity before removing its authority"
            );
        }
    }
}
/// A model identity and its canonical manager. Physical funding sources are
/// explicitly registered; execution devices never imply a funding tier.
#[derive(Clone)]
pub struct ResourceDomain(Arc<DomainInner>);
impl ResourceDomain {
    pub fn new(manager: &ProcessMemoryManager) -> Self {
        Self(Arc::new(DomainInner {
            manager: manager.clone(),
            sources: std::sync::Mutex::new(Vec::new()),
        }))
    }
    pub fn is_same_domain(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    /// Cold registration only. Re-registering the exact source preserves its
    /// identity; a different authority for the same physical device is rejected.
    pub fn register_funding(
        &self,
        authority: RegisteredMemoryAuthority,
        label: impl Into<Arc<str>>,
    ) -> Result<ResourceFunding> {
        if authority.memory_authority_id().is_none() {
            return Err(EpError::KernelFailed("native funding requires a governed authority; register the model's actual physical memory books".into()));
        }
        let mut sources = self.0.sources.lock().map_err(|_| {
            EpError::KernelFailed(
                "native funding registration lock was poisoned; recreate the model domain".into(),
            )
        })?;
        if let Some(source) = sources
            .iter()
            .find(|source| source.authority.device() == authority.device())
        {
            if source.authority.binding_identity() != authority.binding_identity()
                || source.authority.identity() != authority.identity()
            {
                return Err(EpError::KernelFailed(format!(
                    "native funding device {:?} already has another registered authority; create a new model domain when changing its books",
                    authority.device()
                )));
            }
            return Ok(ResourceFunding {
                domain: self.clone(),
                source: source.clone(),
            });
        }
        let holder = self
            .0
            .manager
            .register_holder(&authority, label, None)
            .map_err(|source| EpError::Backend {
                operation: "register native funding holder",
                source: Box::new(source),
            })?;
        let source = Arc::new(FundingInner {
            manager: self.0.manager.clone(),
            authority,
            holder,
        });
        sources.push(source.clone());
        Ok(ResourceFunding {
            domain: self.clone(),
            source,
        })
    }
    pub fn funding(&self, device: onnx_runtime_memory_api::DeviceKey) -> Result<ResourceFunding> {
        let sources = self.0.sources.lock().map_err(|_| {
            EpError::KernelFailed(
                "native funding lookup lock was poisoned; recreate the model domain".into(),
            )
        })?;
        let source = sources.iter().find(|source| source.authority.device() == device).ok_or_else(|| EpError::KernelFailed(format!("model domain has no registered funding source for {device:?}; register its actual authority before preparing native backing")))?;
        Ok(ResourceFunding {
            domain: self.clone(),
            source: source.clone(),
        })
    }
    /// Cold presence proof only. This neither issues capacity nor turns an
    /// execution-device source into physical Host funding.
    pub fn has_funding(&self, device: onnx_runtime_memory_api::DeviceKey) -> Result<bool> {
        let sources = self.0.sources.lock().map_err(|_| {
            EpError::KernelFailed(
                "native funding lookup lock was poisoned; recreate the model domain".into(),
            )
        })?;
        Ok(sources
            .iter()
            .any(|source| source.authority.device() == device))
    }
    pub fn uses_registered_funding(
        &self,
        manager: &ProcessMemoryManager,
        authority: &RegisteredMemoryAuthority,
    ) -> Result<bool> {
        if !self.0.manager.is_same_instance(manager) {
            return Ok(false);
        }
        let sources = self.0.sources.lock().map_err(|_| EpError::KernelFailed("native funding identity lock was poisoned; recreate the model domain before changing its resources".into()))?;
        Ok(sources.iter().any(|source| {
            source.authority.identity() == authority.identity()
                && source.authority.binding_identity() == authority.binding_identity()
        }))
    }
}
/// A cold admission capability tied to one exact model and physical authority.
/// Keep it in preparation state; child execution receives only borrowed scopes.
#[derive(Clone)]
pub struct ResourceFunding {
    domain: ResourceDomain,
    source: Arc<FundingInner>,
}
impl ResourceFunding {
    /// Compare physical books and process policy independently of model-domain
    /// and holder labels. This does not issue memory or prove allocation completion.
    pub fn shares_physical_authority(&self, other: &Self) -> bool {
        self.source.manager.is_same_instance(&other.source.manager)
            && self.device() == other.device()
            && self.source.authority.memory_authority_id()
                == other.source.authority.memory_authority_id()
    }
    /// Match the actual ordinary Host allocator before admitting cold metadata.
    /// Borrowed kernel execution scopes receive no new issuer from this proof.
    pub fn matches_host_payload(&self, proof: &crate::HostPayloadFunding) -> bool {
        self.device() == onnx_runtime_memory_api::DeviceKey::HOST
            && self
                .source
                .authority
                .memory_authority_id()
                .is_some_and(|authority| proof.matches(authority, &self.source.manager))
    }
    /// The actual registered physical source; independent of execution target.
    pub fn device(&self) -> onnx_runtime_memory_api::DeviceKey {
        self.source.authority.device()
    }

    /// Cold optional capacity only: never invokes pressure or backing creation.
    pub fn try_reserve(&self, class: ResourceClass, bytes: u64) -> Result<Option<ResourceGrant>> {
        self.domain
            .0
            .manager
            .try_reserve_external_capacity(
                &self.source.authority,
                &self.source.holder,
                self.source.authority.device().tier,
                class.memory_role(),
                bytes,
            )
            .map(|capacity| {
                capacity.map(|capacity| ResourceGrant {
                    capacity,
                    funding: self.clone(),
                    class,
                })
            })
            .map_err(|source| EpError::Backend {
                operation: "try optional native resource capacity",
                source: Box::new(source),
            })
    }

    pub fn reserve(&self, class: ResourceClass, bytes: u64) -> Result<ResourceGrant> {
        let capacity = self
            .domain
            .0
            .manager
            .reserve_external_capacity(
                &self.source.authority,
                &self.source.holder,
                self.source.authority.device().tier,
                class.memory_role(),
                bytes,
            )
            .map_err(|source| EpError::Backend {
                operation: "admit native resource capacity",
                source: Box::new(source),
            })?;
        Ok(ResourceGrant {
            capacity,
            funding: self.clone(),
            class,
        })
    }
}
/// Unique funding owner. Reservation drops before source/model registrations.
pub struct ResourceGrant {
    capacity: ExternalCapacityReservation,
    funding: ResourceFunding,
    class: ResourceClass,
}
impl ResourceGrant {
    pub(crate) fn uses_domain(&self, domain: &ResourceDomain) -> bool {
        self.funding.domain.is_same_domain(domain)
    }
    pub(crate) fn source_device(&self) -> onnx_runtime_memory_api::DeviceKey {
        self.funding.device()
    }

    pub fn bytes(&self) -> u64 {
        self.capacity.bytes()
    }
    pub fn class(&self) -> ResourceClass {
        self.class
    }
}
/// One operation's lease of funded native backing; it may return an idle arena.
///
/// # Safety
/// `funding` must cover the full owned backing capacity and stay retained by it.
/// Borrowed source storage must additionally retain its original owner. The native handle
/// stays valid until this lease drops; native work and escaped data must retain
/// their ResourceScope. Returning a loan cannot refund still-retained backing.
/// A foreign implementation must also keep its provider code/context loaded.
/// Binding/device accessors must describe this exact handle and stay immutable.
/// Bindings must distinguish incompatible native ABIs and provider contexts,
/// rather than identifying only a protocol. `funding()` must always return the
/// same immutable grant that funds this backing.
/// Scope clones extend lifetime, not exclusive storage or execution rights.
/// The binding must support shared concurrent use or serialize conflicting
/// operations internally for their complete duration, including device work.
/// Independent suballocations must not overlap; reset/recycle waits for all uses.
/// All accessors read existing facts without allocating or issuing quota.
pub unsafe trait NativeResourceLease: Send + Sync {
    fn binding(&self) -> ResourceBinding;
    fn target_device(&self) -> DeviceId;
    fn funding(&self) -> &ResourceGrant;
    fn native_handle(&self) -> NonNull<std::ffi::c_void>;
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ResourceScopeId(NonZeroU64);
impl ResourceScopeId {
    pub fn get(self) -> u64 {
        self.0.get()
    }
}
struct ScopeInner {
    id: ResourceScopeId,
    lease: Box<dyn NativeResourceLease>,
}
/// Cloning retains the same operation lease and never requests another grant.
#[derive(Clone)]
pub struct ResourceScope(Arc<ScopeInner>);
impl ResourceScope {
    pub fn new(lease: Box<dyn NativeResourceLease>) -> Result<Self> {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
            .map_err(|_| EpError::KernelFailed("native resource scope identities exhausted; recreate the runtime process before preparing more scopes".into()))?;
        Ok(Self(Arc::new(ScopeInner {
            id: ResourceScopeId(NonZeroU64::new(id).expect("scope identities start at one")),
            lease,
        })))
    }
    pub fn identity(&self) -> ResourceScopeId {
        self.0.id
    }
    pub fn slot(&self) -> ResourceSlot {
        ResourceSlot {
            binding: self.0.lease.binding(),
            device: self.0.lease.target_device(),
            class: self.class(),
        }
    }
    pub fn class(&self) -> ResourceClass {
        self.0.lease.funding().class()
    }
    pub fn capacity(&self) -> u64 {
        self.0.lease.funding().bytes()
    }
    /// Borrow this handle only while retaining the scope, including device work.
    pub fn native_handle(&self) -> NonNull<std::ffi::c_void> {
        self.0.lease.native_handle()
    }
}
/// A closed set prepared once by the outer operation. Lookup cannot issue quota.
pub struct ExecutionResources {
    domain: ResourceDomain,
    scopes: Vec<ResourceScope>,
    sources: crate::sources::SourceCatalog,
}
impl ExecutionResources {
    pub fn new(domain: ResourceDomain, scopes: Vec<ResourceScope>) -> Result<Self> {
        for (index, scope) in scopes.iter().enumerate() {
            if !domain.is_same_domain(&scope.0.lease.funding().funding.domain) {
                return Err(EpError::KernelFailed(format!(
                    "native resource scope {:?} belongs to another model domain; prepare all operation scopes from the compilation domain",
                    scope.identity()
                )));
            }
            if scopes[..index]
                .iter()
                .any(|other| other.slot() == scope.slot())
            {
                return Err(EpError::KernelFailed(format!(
                    "operation has duplicate native resource slot {:?}; bind one scope for each binding, target device and class",
                    scope.slot()
                )));
            }
        }
        Ok(Self {
            domain,
            scopes,
            sources: crate::sources::SourceCatalog::default(),
        })
    }
    /// Merge loader-admitted immutable sources into a fresh cold context.
    ///
    /// Checks every mapped source in `store`, including mappings unused by the
    /// graph. Recognized [`crate::ResourceMappingAdmission`] receipts must belong
    /// to this context's resource domain; a foreign domain fails preparation.
    /// Unknown/custom receipts are not certified and remain eligible for copying.
    /// The original context and its scopes remain unchanged. Existing sources
    /// are preserved without repeating funding or creating grants or arenas.
    pub fn with_initializer_sources<
        M: onnx_runtime_memory_api::source_mapping::ImmutableSourceMapping + 'static,
    >(
        &self,
        mappings: impl IntoIterator<Item = M>,
    ) -> Result<Self> {
        Ok(Self {
            domain: self.domain.clone(),
            scopes: self.scopes.clone(),
            sources: self.sources.merged_mappings(&self.domain, mappings)?,
        })
    }
    pub fn input_source(
        &self,
        input: &crate::TensorView<'_>,
    ) -> Result<Option<crate::sources::SourceView<'_>>> {
        self.sources.lookup(input)
    }
    pub fn uses_domain(&self, domain: &ResourceDomain) -> bool {
        self.domain.is_same_domain(domain)
    }
    pub fn require(&self, slot: ResourceSlot) -> Result<&ResourceScope> {
        self.scopes.iter().find(|scope| scope.slot() == slot)
            .ok_or_else(|| EpError::KernelFailed(format!("operation has no prepared scope for {slot:?}; admit its declared resources before execution, then let child kernels borrow that scope")))
    }
}

/// Borrowed execution state. An expert can refine its Host scratch region while
/// retaining the same outer resource envelope; this context has no issuer.
#[derive(Clone, Copy)]
pub struct KernelExecutionContext<'a> {
    workspace: Option<WorkspaceView>,
    resources: Option<&'a ExecutionResources>,
}
impl<'a> KernelExecutionContext<'a> {
    pub const fn new(
        workspace: Option<WorkspaceView>,
        resources: Option<&'a ExecutionResources>,
    ) -> Self {
        Self {
            workspace,
            resources,
        }
    }
    pub fn workspace(&self) -> Option<WorkspaceView> {
        self.workspace
    }
    pub fn resources(&self) -> Option<&'a ExecutionResources> {
        self.resources
    }
    pub fn for_workspace(&self, workspace: Option<WorkspaceView>) -> Self {
        Self::new(workspace, self.resources)
    }
    pub fn input_source(
        &self,
        input: &crate::TensorView<'_>,
    ) -> Result<Option<crate::sources::SourceView<'a>>> {
        self.resources
            .map_or(Ok(None), |resources| resources.input_source(input))
    }
    pub fn resource_scope(&self, slot: ResourceSlot) -> Result<&'a ResourceScope> {
        self.resources.ok_or_else(|| EpError::KernelFailed(format!(
            "kernel requires native resource slot {slot:?}, but execution has no resource envelope; prepare the operation's resources before dispatch"
        )))?.require(slot)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn optional_native_capacity_declines_each_book_and_allows_healthy_retry() {
        struct ObservePressure(Arc<std::sync::atomic::AtomicUsize>);
        impl onnx_runtime_memory_governor::PressureResponder for ObservePressure {
            fn on_pressure(
                &self,
                _: Tier,
                _: u64,
            ) -> std::result::Result<u64, onnx_runtime_memory_api::MemoryError> {
                self.0.fetch_add(1, Ordering::Relaxed);
                Ok(0)
            }
        }
        use onnx_runtime_memory_governor::ProcessMemoryLimits;
        for (process_limit, authority_limit) in [(1024, 2048), (2048, 1024)] {
            let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
                host_bytes: process_limit,
                ..ProcessMemoryLimits::UNLIMITED
            })
            .unwrap();
            let books = books(authority_limit);
            let pressure_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
            let responder: Arc<dyn onnx_runtime_memory_governor::PressureResponder> =
                Arc::new(ObservePressure(pressure_calls.clone()));
            let _registration = books
                .pressure_registry(Tier::Host)
                .unwrap()
                .register(&responder)
                .unwrap();
            let domain = domain(&manager, books.clone());
            let funding = domain.funding(DeviceKey::HOST).unwrap();
            assert!(
                funding
                    .try_reserve(ResourceClass::Weights, 1536)
                    .unwrap()
                    .is_none()
            );
            assert_eq!(manager.process_used(Tier::Host), 0);
            assert_eq!(books.used(Tier::Host), 0);
            assert!(manager.snapshot().unwrap().external_capacities.is_empty());
            assert_eq!(
                pressure_calls.load(Ordering::Relaxed),
                0,
                "optional capacity must not reclaim existing owners"
            );
            let healthy = funding
                .try_reserve(ResourceClass::Weights, 512)
                .unwrap()
                .unwrap();
            assert_eq!(healthy.bytes(), 512);
            assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 1);
            drop(healthy);
            assert_eq!(manager.process_used(Tier::Host), 0);
            assert_eq!(books.used(Tier::Host), 0);
        }
    }

    #[test]
    fn cold_funding_matches_physical_books_and_process_across_model_domains() {
        let manager = ProcessMemoryManager::new().unwrap();
        let other_manager = ProcessMemoryManager::new().unwrap();
        let shared = books(64);
        let other = books(64);
        let first_domain = domain(&manager, shared.clone());
        let second_domain = domain(&manager, shared.clone());
        let first = first_domain.funding(DeviceKey::HOST).unwrap();
        let second = second_domain.funding(DeviceKey::HOST).unwrap();
        assert!(!first_domain.is_same_domain(&second_domain));
        assert!(first.shares_physical_authority(&second));
        let foreign_books = domain(&manager, other.clone())
            .funding(DeviceKey::HOST)
            .unwrap();
        let foreign_process = domain(&other_manager, shared.clone())
            .funding(DeviceKey::HOST)
            .unwrap();
        assert!(!first.shares_physical_authority(&foreign_books));
        assert!(!first.shares_physical_authority(&foreign_process));
        let proof =
            crate::HostPayloadFunding::new(shared.authority_id(Tier::Host), manager.clone());
        assert!(first.matches_host_payload(&proof));
        assert!(second.matches_host_payload(&proof));
        assert!(!foreign_books.matches_host_payload(&proof));
        assert!(!foreign_process.matches_host_payload(&proof));
        assert_eq!(shared.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(other_manager.process_used(Tier::Host), 0);
    }
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor, MemoryGovernor};
    const KIND: ResourceBinding = ResourceBinding([1; 16]);
    fn slot(class: ResourceClass) -> ResourceSlot {
        ResourceSlot {
            binding: KIND,
            device: DeviceId::cpu(),
            class,
        }
    }
    struct HostLease {
        // Physical backing must disappear before its funding is returned.
        bytes: Vec<u8>,
        grant: ResourceGrant,
        device: DeviceId,
    }
    // SAFETY: this test lease owns stable initialized Host backing of exactly
    // its grant capacity; all aliases retain its enclosing ResourceScope.
    unsafe impl NativeResourceLease for HostLease {
        fn binding(&self) -> ResourceBinding {
            KIND
        }
        fn target_device(&self) -> DeviceId {
            self.device
        }
        fn funding(&self) -> &ResourceGrant {
            &self.grant
        }
        fn native_handle(&self) -> NonNull<std::ffi::c_void> {
            NonNull::new(self.bytes.as_ptr().cast_mut().cast()).unwrap()
        }
    }
    fn domain(manager: &ProcessMemoryManager, books: Arc<LedgerGovernor>) -> ResourceDomain {
        let authority = manager
            .register_authority(DeviceKey::HOST, "actual model books", Arc::new(()), books)
            .unwrap();
        {
            let domain = ResourceDomain::new(manager);
            domain
                .register_funding(authority, "native model resources")
                .unwrap();
            domain
        }
    }
    fn books(limit: u64) -> Arc<LedgerGovernor> {
        Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            limit,
            0,
        )))
    }
    fn scope(domain: &ResourceDomain, class: ResourceClass, bytes: usize) -> ResourceScope {
        let grant = domain
            .funding(DeviceKey::HOST)
            .unwrap()
            .reserve(class, bytes as u64)
            .unwrap();
        ResourceScope::new(Box::new(HostLease {
            bytes: vec![7; bytes],
            grant,
            device: DeviceId::cpu(),
        }))
        .unwrap()
    }
    #[test]
    fn one_model_envelope_uses_explicit_host_and_device_books_without_fallback() {
        let manager = ProcessMemoryManager::new().unwrap();
        let host = books(64);
        let device = DeviceKey::device(0);
        let vram = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            device, 64, 0, 0,
        )));
        let domain = domain(&manager, host.clone());
        assert!(domain.funding(device).is_err());
        let authority = manager
            .register_authority(device, "explicit VRAM books", Arc::new(()), vram.clone())
            .unwrap();
        let funding = domain
            .register_funding(authority.clone(), "VRAM preparation")
            .unwrap();
        let repeated = domain
            .register_funding(authority, "same VRAM source")
            .unwrap();
        assert!(Arc::ptr_eq(&funding.source, &repeated.source));
        let host_scope = scope(&domain, ResourceClass::StepWorkspace, 64);
        // Test-owned Host bytes stand in for native backing; this verifies
        // accounting and routing only, not CUDA allocation or execution.
        let device_scope = ResourceScope::new(Box::new(HostLease {
            bytes: vec![7; 64],
            grant: funding.reserve(ResourceClass::StepWorkspace, 64).unwrap(),
            device: DeviceId::cuda(0),
        }))
        .unwrap();
        let resources =
            ExecutionResources::new(domain.clone(), vec![host_scope, device_scope]).unwrap();
        assert_eq!(host.used(Tier::Host), 64);
        assert_eq!(vram.used(Tier::Device), 64);
        assert!(funding.reserve(ResourceClass::Weights, 1).is_err());
        assert!(domain.funding(DeviceKey::device(1)).is_err());
        assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 2);
        drop(resources);
        drop(funding);
        drop(repeated);
        drop(domain);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Device), 0);
    }

    #[test]
    fn child_borrows_share_one_grant_and_an_escaped_scope_keeps_the_domain_alive() {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = books(128);
        let domain = domain(&manager, books.clone());
        let scope = scope(&domain, ResourceClass::StepWorkspace, 128);
        let identity = scope.identity();
        let resources = ExecutionResources::new(domain.clone(), vec![scope]).unwrap();
        let context = KernelExecutionContext::new(None, Some(&resources));
        for _ in 0..32 {
            let child = context.for_workspace(None);
            let borrowed = child
                .resource_scope(slot(ResourceClass::StepWorkspace))
                .unwrap();
            assert_eq!(borrowed.identity(), identity);
            assert_eq!(borrowed.capacity(), 128);
            assert_eq!(books.used(Tier::Host), 128);
            assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 1);
        }
        assert!(
            domain
                .funding(DeviceKey::HOST)
                .unwrap()
                .reserve(ResourceClass::Weights, 1)
                .is_err()
        );
        let escaped = resources
            .require(slot(ResourceClass::StepWorkspace))
            .unwrap()
            .clone();
        drop(resources);
        drop(domain);
        assert_eq!(books.used(Tier::Host), 128);
        std::thread::spawn(move || {
            // SAFETY: KIND identifies this test's initialized Host allocation;
            // escaped owns its exact backing and funding throughout this read.
            let bytes = unsafe {
                std::slice::from_raw_parts(escaped.native_handle().as_ptr().cast::<u8>(), 128)
            };
            assert_eq!(bytes, &[7; 128]);
            drop(escaped);
        })
        .join()
        .unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
    }
    #[test]
    fn resident_input_dispatch_forwards_the_operation_scope_without_admission() {
        struct Child(ResourceScopeId);
        impl crate::Kernel for Child {
            fn execute(&self, _: &[crate::TensorView], _: &mut [crate::TensorMut]) -> Result<()> {
                panic!("resource-aware dispatch must preserve its context")
            }
            fn execute_in_context(
                &self,
                _: &[crate::TensorView],
                _: &mut [crate::TensorMut],
                context: KernelExecutionContext<'_>,
            ) -> Result<()> {
                let borrowed = context.for_workspace(None);
                assert_eq!(
                    borrowed
                        .resource_scope(slot(ResourceClass::StepWorkspace))?
                        .identity(),
                    self.0
                );
                Ok(())
            }
        }
        let manager = ProcessMemoryManager::new().unwrap();
        let books = books(128);
        let domain = domain(&manager, books.clone());
        let native = scope(&domain, ResourceClass::StepWorkspace, 128);
        let child = Child(native.identity());
        let resources = ExecutionResources::new(domain, vec![native]).unwrap();
        let context = KernelExecutionContext::new(None, Some(&resources));
        for _ in 0..32 {
            crate::Kernel::execute_with_inputs(&child, &[], &mut [], context).unwrap();
        }
        assert_eq!(books.used(Tier::Host), 128);
        assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 1);
        drop(resources);
        assert_eq!(books.used(Tier::Host), 0);
    }
    #[test]
    fn resource_classes_keep_their_actual_ledger_roles_and_lookup_cannot_relabel_them() {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = books(128);
        let domain = domain(&manager, books.clone());
        let classes = [
            ResourceClass::Weights,
            ResourceClass::SessionWorkspace,
            ResourceClass::KvCache,
            ResourceClass::StepWorkspace,
        ];
        let scopes = classes
            .into_iter()
            .map(|class| scope(&domain, class, 16))
            .collect();
        let resources = ExecutionResources::new(domain.clone(), scopes).unwrap();
        let snapshot = manager.snapshot().unwrap();
        for class in classes {
            assert_eq!(resources.require(slot(class)).unwrap().class(), class);
            assert!(
                snapshot
                    .external_capacities
                    .iter()
                    .any(|record| record.role == class.memory_role() && record.bytes == 16)
            );
        }
        assert!(
            resources
                .require(ResourceSlot {
                    binding: ResourceBinding([2; 16]),
                    ..slot(ResourceClass::Weights)
                })
                .err()
                .unwrap()
                .to_string()
                .contains("admit its declared resources")
        );
        assert_eq!(books.used(Tier::Host), 64);
        drop(resources);
        assert_eq!(books.used(Tier::Host), 0);
    }
    #[test]
    fn scopes_from_distinct_model_domains_are_rejected_even_with_shared_books() {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = books(128);
        let first = domain(&manager, books.clone());
        let other = domain(&manager, books.clone());
        let owned = scope(&other, ResourceClass::Weights, 64);
        let error = ExecutionResources::new(first, vec![owned.clone()])
            .err()
            .unwrap();
        assert!(error.to_string().contains("another model domain"));
        assert_eq!(books.used(Tier::Host), 64);
        assert_eq!(owned.class(), ResourceClass::Weights);
        drop(owned);
        assert_eq!(books.used(Tier::Host), 0);
    }
    #[test]
    fn missing_execution_resources_fail_without_creating_an_implicit_domain() {
        let context = KernelExecutionContext::new(None, None);
        assert!(context.resources().is_none());
        assert!(context.workspace().is_none());
        let error = context
            .resource_scope(slot(ResourceClass::StepWorkspace))
            .err()
            .unwrap();
        assert!(
            error
                .to_string()
                .contains("prepare the operation's resources")
        );
    }
    #[test]
    fn device_is_part_of_the_slot_without_changing_the_physical_funding_domain() {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = books(128);
        let domain = domain(&manager, books.clone());
        let mut scopes = Vec::new();
        for index in [0, 1] {
            let grant = domain
                .funding(DeviceKey::HOST)
                .unwrap()
                .reserve(ResourceClass::StepWorkspace, 32)
                .unwrap();
            scopes.push(
                ResourceScope::new(Box::new(HostLease {
                    bytes: vec![7; 32],
                    grant,
                    device: DeviceId {
                        device_type: onnx_runtime_ir::DeviceType::Cuda,
                        index,
                    },
                }))
                .unwrap(),
            );
        }
        let resources = ExecutionResources::new(domain, scopes).unwrap();
        let first_slot = ResourceSlot {
            device: DeviceId {
                device_type: onnx_runtime_ir::DeviceType::Cuda,
                index: 0,
            },
            ..slot(ResourceClass::StepWorkspace)
        };
        let second_slot = ResourceSlot {
            device: DeviceId {
                device_type: onnx_runtime_ir::DeviceType::Cuda,
                index: 1,
            },
            ..first_slot
        };
        assert_ne!(
            resources.require(first_slot).unwrap().identity(),
            resources.require(second_slot).unwrap().identity()
        );
        assert_eq!(books.used(Tier::Host), 64);
        assert_eq!(books.used(Tier::Device), 0);
        drop(resources);
        assert_eq!(books.used(Tier::Host), 0);
    }
    #[test]
    fn duplicate_kind_and_class_is_rejected_without_consuming_caller_owners() {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = books(128);
        let domain = domain(&manager, books.clone());
        let first = scope(&domain, ResourceClass::StepWorkspace, 32);
        let second = scope(&domain, ResourceClass::StepWorkspace, 32);
        assert_ne!(first.identity(), second.identity());
        let error = ExecutionResources::new(domain, vec![first.clone(), second.clone()])
            .err()
            .unwrap();
        assert!(error.to_string().contains("duplicate"));
        assert_eq!(books.used(Tier::Host), 64);
        drop(first);
        drop(second);
        assert_eq!(books.used(Tier::Host), 0);
    }
}
