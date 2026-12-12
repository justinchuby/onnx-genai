//! Device-only lease bridge. Each side allocates and frees its own Rust objects.

use onnx_runtime_memory_api::{DeviceKey, MemoryError, MemoryRole, Tier};
use onnx_runtime_memory_governor::{
    HolderId, LeaseAccounting, MemoryAuthorityId, MemoryGovernor, MemoryLease,
};
use std::{
    ffi::c_void,
    ptr,
    sync::{Arc, Mutex},
};

/// Host memory authority explicitly bound to a plugin-local device ordinal.
#[derive(Clone)]
pub struct GovernedDeviceMemory(Arc<DeviceMemory>);

struct DeviceMemory {
    ordinal: u32,
    governor: Arc<dyn MemoryGovernor + Send + Sync>,
}

impl std::fmt::Debug for GovernedDeviceMemory {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GovernedDeviceMemory")
            .field("ordinal", &self.0.ordinal)
            .finish_non_exhaustive()
    }
}

impl PartialEq for GovernedDeviceMemory {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
impl Eq for GovernedDeviceMemory {}

impl GovernedDeviceMemory {
    /// Bind an authority for the selected physical device before loading a plugin.
    pub fn new(
        ordinal: u32,
        governor: Arc<dyn MemoryGovernor + Send + Sync>,
    ) -> Result<Self, MemoryError> {
        if governor.authority_id(Tier::Device).device() != DeviceKey::device(ordinal) {
            return Err(invalid(
                0,
                "the host governor owns a different device; bind the authority for the requested ordinal",
            ));
        }
        Ok(Self(Arc::new(DeviceMemory { ordinal, governor })))
    }

    pub(super) fn abi(&self) -> GovernedDeviceV1 {
        GovernedDeviceV1 {
            ordinal: self.0.ordinal,
            context: Arc::as_ptr(&self.0).cast(),
            retain,
            release,
            reserve,
            resize,
            drop_lease,
            stat,
        }
    }

    pub(super) fn ordinal(&self) -> u32 {
        self.0.ordinal
    }
}

/// Borrowed during factory creation. Producers copy the callback table and
/// retain `context` before returning if any derived owner will use it.
/// Handles are unique host-owned objects; resize calls for a handle must be
/// serialized. A refused growth does not modify the handle.
///
/// Lease status codes are 0 (success), 1 (invalid request), 2 (refused), and
/// 3 (host panic). Role codes are persistent workspace, step workspace,
/// weights, activation, and KV cache, numbered 0 through 4. Reserve's flag
/// distinguishes admission (0) from already committed backing (1); resize's
/// flag distinguishes shrink (0) from growth (1).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GovernedDeviceV1 {
    ordinal: u32,
    context: *const c_void,
    retain: unsafe extern "C" fn(*const c_void),
    release: unsafe extern "C" fn(*const c_void),
    reserve: unsafe extern "C" fn(*const c_void, u64, u32, u8, *mut *mut c_void) -> u32,
    resize: unsafe extern "C" fn(*mut c_void, u64, u8) -> u32,
    drop_lease: unsafe extern "C" fn(*mut c_void),
    stat: unsafe extern "C" fn(*const c_void, u8) -> u64,
}

unsafe extern "C" fn stat(context: *const c_void, kind: u8) -> u64 {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let host = unsafe { &*context.cast::<DeviceMemory>() };
        match kind {
            0 => host.governor.available(Tier::Device),
            1 => host.governor.used(Tier::Device),
            2 => host.governor.oversubscribed_bytes(Tier::Device),
            _ => 0,
        }
    }))
    .unwrap_or_else(|_| {
        eprintln!("Native governed Device statistics panicked; inspect the host memory governor");
        if kind == 0 { 0 } else { u64::MAX }
    })
}
unsafe extern "C" fn retain(context: *const c_void) {
    unsafe { Arc::increment_strong_count(context.cast::<DeviceMemory>()) };
}
unsafe extern "C" fn release(context: *const c_void) {
    if std::panic::catch_unwind(|| unsafe {
        Arc::decrement_strong_count(context.cast::<DeviceMemory>())
    })
    .is_err()
    {
        std::process::abort();
    }
}
unsafe extern "C" fn reserve(
    context: *const c_void,
    bytes: u64,
    role: u32,
    committed: u8,
    out: *mut *mut c_void,
) -> u32 {
    if out.is_null() || context.is_null() {
        return 1;
    }
    unsafe { out.write(ptr::null_mut()) };
    let role = match role {
        0 => MemoryRole::Workspace { step_scoped: false },
        1 => MemoryRole::Workspace { step_scoped: true },
        2 => MemoryRole::Weights,
        3 => MemoryRole::Activation,
        4 => MemoryRole::KvCache,
        _ => return 1,
    };
    static NEXT_HOLDER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1 << 63);
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let host = unsafe { &*context.cast::<DeviceMemory>() };
        let holder = HolderId::new(NEXT_HOLDER.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
        let lease = match committed {
            0 => host.governor.reserve(Tier::Device, bytes, role, holder),
            1 => host
                .governor
                .record_committed(Tier::Device, bytes, role, holder),
            _ => return 1,
        };
        match lease {
            Ok(lease) => {
                unsafe { out.write(Box::into_raw(Box::new(lease)).cast()) };
                0
            }
            Err(error) => {
                eprintln!("Native governed device {}: {error}", host.ordinal);
                2
            }
        }
    }))
    .unwrap_or(3)
}
unsafe extern "C" fn resize(handle: *mut c_void, bytes: u64, grow: u8) -> u32 {
    if handle.is_null() {
        return 1;
    }
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let lease = unsafe { &mut *handle.cast::<MemoryLease>() };
        match grow {
            0 if bytes <= lease.bytes() => {
                lease.shrink(bytes);
                0
            }
            1 => match lease.grow(bytes) {
                Ok(()) => 0,
                Err(error) => {
                    eprintln!("Native governed lease growth: {error}");
                    2
                }
            },
            _ => 1,
        }
    }))
    .unwrap_or(3)
}
unsafe extern "C" fn drop_lease(handle: *mut c_void) {
    if std::panic::catch_unwind(|| unsafe { drop(Box::from_raw(handle.cast::<MemoryLease>())) })
        .is_err()
    {
        std::process::abort();
    }
}

struct ForeignContext {
    abi: GovernedDeviceV1,
    authority: MemoryAuthorityId,
}
// SAFETY: the host context is immutable and its callbacks are thread-safe.
unsafe impl Send for ForeignContext {}
unsafe impl Sync for ForeignContext {}
impl Drop for ForeignContext {
    fn drop(&mut self) {
        unsafe { (self.abi.release)(self.abi.context) }
    }
}

/// Producer-side adapter. Each lease's accounting keeps the foreign context
/// alive, independently of the provider, including deferred backing teardown.
pub struct ForeignDeviceGovernor(Arc<ForeignContext>);

impl ForeignDeviceGovernor {
    /// # Safety
    /// `abi` must reference a valid live Native host table for the factory call.
    pub unsafe fn retain(abi: *const GovernedDeviceV1) -> Option<Self> {
        let abi = *unsafe { abi.as_ref() }?;
        if abi.context.is_null() {
            return None;
        }
        unsafe { (abi.retain)(abi.context) };
        Some(Self(Arc::new(ForeignContext {
            abi,
            authority: MemoryAuthorityId::new(DeviceKey::device(abi.ordinal)),
        })))
    }

    /// Plugin-local device ordinal authorized by the host.
    pub fn ordinal(&self) -> u32 {
        self.0.abi.ordinal
    }

    fn lease(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
        committed: bool,
    ) -> Result<MemoryLease, MemoryError> {
        if tier != Tier::Device {
            return Err(invalid(
                bytes,
                "the Native plugin context only funds Device memory",
            ));
        }
        let role_code = match role {
            MemoryRole::Workspace { step_scoped: false } => 0,
            MemoryRole::Workspace { step_scoped: true } => 1,
            MemoryRole::Weights => 2,
            MemoryRole::Activation => 3,
            MemoryRole::KvCache => 4,
        };
        let mut handle = ptr::null_mut();
        let abi = &self.0.abi;
        let code = unsafe {
            (abi.reserve)(
                abi.context,
                bytes,
                role_code,
                u8::from(committed),
                &mut handle,
            )
        };
        if code != 0 || handle.is_null() {
            return Err(denied(bytes));
        }
        Ok(MemoryLease::new(
            tier,
            bytes,
            role,
            holder,
            Arc::new(ForeignLease {
                owner: Arc::clone(&self.0),
                handle: Mutex::new(Handle(handle)),
            }),
        ))
    }
}

impl MemoryGovernor for ForeignDeviceGovernor {
    fn authority_id(&self, _: Tier) -> MemoryAuthorityId {
        self.0.authority
    }
    fn reserve(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> Result<MemoryLease, MemoryError> {
        self.lease(tier, bytes, role, holder, false)
    }
    fn record_committed(
        &self,
        tier: Tier,
        bytes: u64,
        role: MemoryRole,
        holder: HolderId,
    ) -> Result<MemoryLease, MemoryError> {
        self.lease(tier, bytes, role, holder, true)
    }
    fn available(&self, tier: Tier) -> u64 {
        self.stat(tier, 0)
    }
    fn used(&self, tier: Tier) -> u64 {
        self.stat(tier, 1)
    }
    fn oversubscribed_bytes(&self, tier: Tier) -> u64 {
        self.stat(tier, 2)
    }
}

impl ForeignDeviceGovernor {
    fn stat(&self, tier: Tier, kind: u8) -> u64 {
        if tier != Tier::Device {
            return 0;
        }
        unsafe { (self.0.abi.stat)(self.0.abi.context, kind) }
    }
}

struct Handle(*mut c_void);
// SAFETY: the opaque pointer is uniquely owned; callbacks are serialized.
unsafe impl Send for Handle {}
struct ForeignLease {
    owner: Arc<ForeignContext>,
    handle: Mutex<Handle>,
}
impl std::fmt::Debug for ForeignLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForeignLease").finish_non_exhaustive()
    }
}
impl LeaseAccounting for ForeignLease {
    fn authority_id(&self) -> Option<MemoryAuthorityId> {
        Some(self.owner.authority)
    }
    fn try_claim(&self, _: Tier, bytes: u64, _: MemoryRole) -> Result<(), MemoryError> {
        let handle = self
            .handle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if unsafe { (self.owner.abi.resize)(handle.0, bytes, 1) } == 0 {
            Ok(())
        } else {
            Err(denied(bytes))
        }
    }
    fn release(&self, _: Tier, bytes: u64) {
        let handle = self
            .handle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if unsafe { (self.owner.abi.resize)(handle.0, bytes, 0) } != 0 {
            eprintln!(
                "Native governed lease could not return {bytes} Device bytes; retaining the claim until handle teardown"
            );
        }
    }
}
impl Drop for ForeignLease {
    fn drop(&mut self) {
        let handle = self
            .handle
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        unsafe { (self.owner.abi.drop_lease)(handle.0) };
    }
}

fn invalid(requested: u64, reason: &'static str) -> MemoryError {
    MemoryError::InvalidRequest {
        tier: Tier::Device.name(),
        requested,
        reason,
    }
}
fn denied(bytes: u64) -> MemoryError {
    invalid(
        bytes,
        "the Native host rejected the Device lease operation; inspect the host diagnostic, free device memory or raise the device limit",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor};

    #[test]
    fn producer_lease_retains_context_and_returns_split_claims() {
        let ledger = LeaseLedger::new(12, 0, 0);
        let governor = Arc::new(LedgerGovernor::new(ledger.clone()));
        let weak = Arc::downgrade(&governor);
        let host = GovernedDeviceMemory::new(0, governor).unwrap();
        let foreign = unsafe { ForeignDeviceGovernor::retain(&host.abi()) }.unwrap();
        let role = MemoryRole::Workspace { step_scoped: false };
        let holder = HolderId::new(1);
        assert!(foreign.reserve(Tier::Host, 1, role, holder).is_err());
        let mut lease = foreign.reserve(Tier::Device, 8, role, holder).unwrap();
        let committed = foreign
            .record_committed(Tier::Device, 8, role, holder)
            .unwrap();
        assert_eq!(foreign.oversubscribed_bytes(Tier::Device), 4);
        drop(committed);
        assert!(lease.grow(5).is_err());
        assert_eq!(foreign.used(Tier::Device), 8);
        let deferred = lease.reserve_sibling(4).unwrap();
        drop(foreign);
        drop(host);
        drop(lease);
        assert_eq!(ledger.used(Tier::Device), 4);
        assert!(weak.upgrade().is_some());
        drop(deferred);
        assert_eq!(ledger.used(Tier::Device), 0);
        assert!(weak.upgrade().is_none());
    }
}
