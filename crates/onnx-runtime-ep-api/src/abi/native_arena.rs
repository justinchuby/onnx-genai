//! Cold native arena preparation. Kernel dispatch only borrows the resulting scope.
use super::{code::NativeCodePin, resources::NxrtResourceSlot};
use crate::{
    EpError, Result,
    resources::{
        NativeResourceLease, ResourceBinding, ResourceClass, ResourceFunding, ResourceGrant,
        ResourceScope,
    },
};
use onnx_runtime_ir::DeviceId;
use onnx_runtime_memory_api::{DeviceKey, Tier};
use std::{
    ffi::{c_char, c_void},
    ptr::{self, NonNull},
};

type Release = unsafe extern "C" fn(*mut c_void);
type Call = unsafe extern "C" fn(*mut c_void);
#[repr(C)]
#[derive(Clone, Copy)]
struct Factory {
    struct_size: u32,
    version: u32,
    binding: [u8; 16],
    device_kind: u32,
    device_index: u32,
    custom_device_id: u32,
    funding_tier: u32,
    funding_index: u32,
    supported_classes: u32,
    context: *mut c_void,
    capacity: Option<unsafe extern "C" fn(*mut c_void, u64, *mut u64, *mut c_char, usize) -> i32>,
    create: Option<
        unsafe extern "C" fn(
            *mut c_void,
            u64,
            *mut c_void,
            Release,
            *mut *mut c_void,
            *mut c_char,
            usize,
        ) -> i32,
    >,
    destroy: Option<unsafe extern "C" fn(*mut c_void)>,
    activate: Option<
        unsafe extern "C" fn(
            *mut c_void,
            *mut c_void,
            Release,
            Call,
            *mut c_void,
            *mut c_char,
            usize,
        ) -> i32,
    >,
}
type GetFactory = unsafe extern "C" fn(u32, *mut *const Factory, *mut c_char, usize) -> i32;

/// Context must retain the typed admission cause. A failed reservation is not
/// evidence that the plugin image could not be loaded, nor permission to replay.
#[derive(Debug, thiserror::Error)]
#[error("prepare {class:?} native arena from {path} ({capacity:?} requested bytes): {source}")]
struct PreparationError {
    path: std::path::PathBuf,
    class: ResourceClass,
    capacity: crate::CapacityRange,
    #[source]
    source: EpError,
}

fn failure(operation: &str, status: i32, message: &[c_char]) -> EpError {
    let bytes: Vec<u8> = message
        .iter()
        .take_while(|&&b| b != 0)
        .map(|&b| b.to_ne_bytes()[0])
        .collect();
    EpError::KernelFailed(format!(
        "native arena {operation} returned status {status}: {}; check backend capability, requested capacity and registered funding source",
        String::from_utf8_lossy(&bytes)
    ))
}
unsafe extern "C" fn release_grant(owner: *mut c_void) {
    // SAFETY: create consumes this unique Box on entry and releases it exactly once.
    // Fence destruction too: Rust unwinding must never cross a native callback.
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
        drop(Box::from_raw(owner.cast::<ResourceGrant>()));
    }));
}
struct NativeArenaLease {
    handle: NonNull<c_void>,
    grant: NonNull<ResourceGrant>,
    binding: ResourceBinding,
    device: DeviceId,
    destroy: unsafe extern "C" fn(*mut c_void),
    _code: NativeCodePin,
}
// SAFETY: the selected factory implements the shared-use native arena ABI;
// its backing owns the transferred immutable grant until destroy and all escapes finish.
unsafe impl Send for NativeArenaLease {}
unsafe impl Sync for NativeArenaLease {}
unsafe impl NativeResourceLease for NativeArenaLease {
    fn binding(&self) -> ResourceBinding {
        self.binding
    }
    fn target_device(&self) -> DeviceId {
        self.device
    }
    fn funding(&self) -> &ResourceGrant {
        // SAFETY: this lease owns a live arena handle which retains this grant.
        unsafe { self.grant.as_ref() }
    }
    fn native_handle(&self) -> NonNull<c_void> {
        self.handle
    }
}
impl Drop for NativeArenaLease {
    fn drop(&mut self) {
        // SAFETY: the handle is unique; code stays pinned through this callback.
        unsafe { (self.destroy)(self.handle.as_ptr()) }
    }
}
/// A cold factory tied to the selected native image, independent of compiled
/// graphs. Prepare the Session envelope before graph compilation and warmup.
pub struct NativeArenaFactory {
    image: std::sync::Arc<super::code::NativeCodeImage>,
    path: std::path::PathBuf,
}
impl NativeArenaFactory {
    pub fn load(path: impl AsRef<std::path::Path>) -> Result<Self> {
        let path = path.as_ref();
        // SAFETY: the caller explicitly selects this backend image, as for the
        // plugin loader; no graph/Plan is required to create funded backing.
        let library = unsafe { libloading::Library::new(path) }.map_err(|error| EpError::EpLoadFailed {
            path: path.to_path_buf(),
            reason: format!("cannot open native arena factory image: {error}; build the resource-enabled backend and supply its absolute library path"),
        })?;
        Ok(Self {
            image: super::code::NativeCodeImage::new(library),
            path: path.to_path_buf(),
        })
    }
    /// Query rounded capacity before reserving from an explicitly chosen
    /// physical source. Native owns the grant on create entry, even on failure.
    pub fn prepare_scope(
        &self,
        funding: &ResourceFunding,
        class: ResourceClass,
        capacity: crate::CapacityRange,
    ) -> Result<ResourceScope> {
        prepare(&self.image, funding, class, capacity)
            .map_err(|source| preparation_error(&self.path, class, capacity, source))
    }
    /// Prepare one cold group. If preferences consume a later arena's required
    /// capacity, release the incomplete group and retry all minima once. Only a
    /// typed pre-backing admission refusal permits this retry.
    pub fn prepare_scopes(
        &self,
        funding: &ResourceFunding,
        requests: &[(ResourceClass, crate::CapacityRange)],
    ) -> Result<Vec<ResourceScope>> {
        prepare_group(requests, |class, capacity| {
            self.prepare_scope(funding, class, capacity)
        })
    }
}

fn prepare_group<T>(
    requests: &[(ResourceClass, crate::CapacityRange)],
    mut prepare: impl FnMut(ResourceClass, crate::CapacityRange) -> Result<T>,
) -> Result<Vec<T>> {
    let attempt: Result<Vec<T>> = requests
        .iter()
        .map(|&(class, capacity)| prepare(class, capacity))
        .collect();
    match attempt {
        Ok(scopes) => Ok(scopes),
        Err(error)
            if requests
                .iter()
                .any(|(_, range)| range.minimum() != range.preferred())
                && admission_refusal(&error) =>
        {
            // collect already dropped the partial group before reaching here.
            requests
                .iter()
                .map(|&(class, range)| prepare(class, crate::CapacityRange::exact(range.minimum())))
                .collect()
        }
        Err(error) => Err(error),
    }
}

fn admission_refusal(error: &EpError) -> bool {
    let mut cause: &(dyn std::error::Error + 'static) = error;
    loop {
        if let Some(onnx_runtime_memory_governor::AllocationTransactionError::Memory(
            onnx_runtime_memory_api::MemoryError::TierExhausted { .. }
            | onnx_runtime_memory_api::MemoryError::CapacityUnavailable { .. },
        )) = cause.downcast_ref()
        {
            return true;
        }
        let Some(source) = cause.source() else {
            return false;
        };
        cause = source;
    }
}

fn preparation_error(
    path: &std::path::Path,
    class: ResourceClass,
    capacity: crate::CapacityRange,
    source: EpError,
) -> EpError {
    EpError::Backend {
        operation: "prepare native resource arena",
        source: Box::new(PreparationError {
            path: path.to_path_buf(),
            class,
            capacity,
            source,
        }),
    }
}

fn prepare(
    image: &std::sync::Arc<super::code::NativeCodeImage>,
    funding: &ResourceFunding,
    class: ResourceClass,
    capacity_range: crate::CapacityRange,
) -> Result<ResourceScope> {
    // SAFETY: this is the backend-selected native arena C ABI entry point.
    let get = unsafe { image.library().get::<GetFactory>(b"nxrt_get_native_arena_factory\0") }
            .map_err(|error| EpError::KernelFailed(format!("selected plugin image does not export nxrt_get_native_arena_factory: {error}; rebuild it with nxrt_native_arena.h support")))?;
    let code = image.retain_for_callback()?;
    let mut table = ptr::null();
    let mut message = [0; 1024];
    // SAFETY: out pointers refer to initialized host storage for this call.
    let status = unsafe { get(1, &mut table, message.as_mut_ptr(), message.len()) };
    if status != 0 {
        return Err(failure("factory lookup", status, &message));
    }
    let table = NonNull::new(table.cast_mut())
        .ok_or_else(|| failure("factory lookup returned null table", 0, &message))?;
    // Read only the mandatory size/version prefix before reading the full table.
    // SAFETY: successful lookup returns a readable, aligned factory prefix.
    let size = unsafe { table.as_ptr().cast::<u32>().read() };
    if size < size_of::<Factory>() as u32 {
        return Err(failure(
            "factory table is too short; rebuild backend against current header",
            2,
            &message,
        ));
    }
    // SAFETY: size proves that the complete v1 table is readable.
    let table = unsafe { *table.as_ptr() };
    if table.version != 1
        || table.capacity.is_none()
        || table.create.is_none()
        || table.destroy.is_none()
        || table.activate.is_none()
    {
        return Err(failure("factory version/callback validation", 2, &message));
    }
    let class_index = match class {
        ResourceClass::Weights => 0,
        ResourceClass::SessionWorkspace => 1,
        ResourceClass::KvCache => 2,
        ResourceClass::StepWorkspace => 3,
    };
    if table.supported_classes & (1 << class_index) == 0 {
        return Err(failure(
            "requested resource class is unsupported",
            1,
            &message,
        ));
    }
    let tier = match table.funding_tier {
        0 => Tier::Device,
        1 => Tier::Host,
        2 => Tier::Disk,
        _ => return Err(failure("unknown physical funding tier", 2, &message)),
    };
    let required = DeviceKey {
        tier,
        index: table.funding_index,
    };
    if funding.device() != required {
        return Err(EpError::KernelFailed(format!(
            "native arena requires physical source {required:?}, supplied {:?}; register and explicitly select the backend's actual physical source before preparing this arena",
            funding.device()
        )));
    }
    let slot = NxrtResourceSlot {
        struct_size: size_of::<NxrtResourceSlot>() as u32,
        binding: table.binding,
        device_kind: table.device_kind,
        device_index: table.device_index,
        custom_device_id: table.custom_device_id,
        resource_class: class_index,
    }
    .resolve()
    .map_err(EpError::KernelFailed)?;
    let rounded = |requested| -> Result<u64> {
        let mut capacity = 0;
        let mut message = [0; 1024];
        // SAFETY: callbacks were validated and code/context remain pinned.
        let status = unsafe {
            table.capacity.unwrap()(
                table.context,
                requested,
                &mut capacity,
                message.as_mut_ptr(),
                message.len(),
            )
        };
        if status != 0 {
            return Err(failure("capacity query", status, &message));
        }
        if capacity < requested || capacity == 0 {
            return Err(failure(
                "capacity query returned zero or less than requested",
                2,
                &message,
            ));
        }
        Ok(capacity)
    };
    // Validate both sizes before admitting anything. An optional malformed
    // request is an error, not a reason to silently choose another size.
    let minimum = rounded(capacity_range.minimum())?;
    let preferred = if capacity_range.minimum() == capacity_range.preferred() {
        minimum
    } else {
        rounded(capacity_range.preferred())?
    };
    if preferred < minimum {
        return Err(EpError::KernelFailed("native arena capacity rounding is not monotonic; fix the backend capacity query before admitting backing".into()));
    }
    let grant = if preferred == minimum {
        funding.reserve(class, minimum)?
    } else {
        match funding.try_reserve(class, preferred)? {
            Some(grant) => grant,
            None => funding.reserve(class, minimum)?,
        }
    };
    let capacity = grant.bytes();
    let grant = NonNull::from(Box::leak(Box::new(grant)));
    let mut handle = ptr::null_mut();
    message.fill(0);
    // SAFETY: ownership of the unique grant transfers on entry, even on error.
    // Never reconstruct the Box here: native retained backing may still own it.
    let status = unsafe {
        table.create.unwrap()(
            table.context,
            capacity,
            grant.as_ptr().cast(),
            release_grant,
            &mut handle,
            message.as_mut_ptr(),
            message.len(),
        )
    };
    if status != 0 {
        return Err(failure(
            "create (native owns transferred funding)",
            status,
            &message,
        ));
    }
    let handle = NonNull::new(handle).ok_or_else(|| {
        failure(
            "create returned null handle (native owns transferred funding)",
            2,
            &message,
        )
    })?;
    ResourceScope::new(Box::new(NativeArenaLease {
        handle,
        grant,
        binding: slot.binding,
        device: slot.device,
        destroy: table.destroy.unwrap(),
        _code: code,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::ResourceDomain;
    use onnx_runtime_memory_governor::{
        LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryLimits, ProcessMemoryManager,
    };
    use std::sync::Arc;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MlxArray {
        ctx: *mut c_void,
    }
    type NewArray = unsafe extern "C" fn(*const c_void, *const i32, i32, i32) -> MlxArray;
    type FreeArray = unsafe extern "C" fn(MlxArray) -> i32;
    struct ArrayCall {
        new: NewArray,
        result: MlxArray,
    }
    unsafe extern "C" fn create_array(context: *mut c_void) {
        // SAFETY: activation borrows this stack state synchronously. MLX copies
        // these four source values into the active funded arena before returning.
        let call = unsafe { &mut *context.cast::<ArrayCall>() };
        let values = [1.0f32, 2.0, 3.0, 4.0];
        let shape = [4i32];
        call.result = unsafe { (call.new)(values.as_ptr().cast(), shape.as_ptr(), 1, 10) };
    }
    unsafe extern "C" fn release_scope(owner: *mut c_void) {
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe {
            drop(Box::from_raw(owner.cast::<ResourceScope>()));
        }));
    }
    fn escaped_array(
        image: &Arc<super::super::code::NativeCodeImage>,
        scope: &ResourceScope,
    ) -> (MlxArray, FreeArray) {
        // Resolve from the selected EP image's dependency closure, avoiding a
        // separately loaded MLX singleton or incompatible allocator context.
        let get = unsafe {
            image
                .library()
                .get::<GetFactory>(b"nxrt_get_native_arena_factory\0")
        }
        .unwrap();
        let new = *unsafe { image.library().get::<NewArray>(b"mlx_array_new_data\0") }.unwrap();
        let free = *unsafe { image.library().get::<FreeArray>(b"mlx_array_free\0") }.unwrap();
        let mut table = ptr::null();
        let mut error = [0; 1024];
        assert_eq!(
            unsafe { get(1, &mut table, error.as_mut_ptr(), error.len()) },
            0
        );
        let mut call = ArrayCall {
            new,
            result: MlxArray {
                ctx: ptr::null_mut(),
            },
        };
        let owner = Box::into_raw(Box::new(scope.clone())).cast();
        let status = unsafe {
            ((*table).activate.unwrap())(
                scope.native_handle().as_ptr(),
                owner,
                release_scope,
                create_array,
                (&mut call as *mut ArrayCall).cast(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        assert_eq!(status, 0, "{}", failure("test activation", status, &error));
        assert!(
            !call.result.ctx.is_null(),
            "MLX array must allocate actual funded backing"
        );
        (call.result, free)
    }
    #[test]
    #[ignore = "requires a resource-enabled MLX dylib and actual Metal device"]
    fn mlx_factory_holds_real_physical_grant_until_final_scope_drop() {
        let path = std::env::var_os("NXRT_MLX_PLUGIN_PATH")
            .expect("set NXRT_MLX_PLUGIN_PATH to the resource-enabled MLX plugin dylib");
        // SAFETY: this explicit test selects a plugin implementing the native factory ABI.
        let image = super::super::code::NativeCodeImage::new(
            unsafe { libloading::Library::new(&path) }.unwrap(),
        );
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: 2 << 20,
            ..ProcessMemoryLimits::UNLIMITED
        })
        .unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            2 << 20,
            0,
        )));
        let authority = manager
            .register_authority(
                DeviceKey::HOST,
                "MLX actual physical test books",
                Arc::new(()),
                books.clone(),
            )
            .unwrap();
        let domain = ResourceDomain::new(&manager);
        let funding = domain
            .register_funding(authority.clone(), "MLX native factory test")
            .unwrap();
        let factory = NativeArenaFactory {
            image: image.clone(),
            path: path.into(),
        };
        let group = factory
            .prepare_scopes(
                &funding,
                &[
                    (
                        ResourceClass::Weights,
                        crate::CapacityRange::new(512 << 10, 2 << 20).unwrap(),
                    ),
                    (
                        ResourceClass::SessionWorkspace,
                        crate::CapacityRange::exact(512 << 10),
                    ),
                    (
                        ResourceClass::StepWorkspace,
                        crate::CapacityRange::exact(512 << 10),
                    ),
                ],
            )
            .unwrap();
        assert_eq!(group.len(), 3);
        assert!(group.iter().all(|scope| scope.capacity() == 512 << 10));
        drop(group);
        let scope = factory
            .prepare_scope(
                &funding,
                ResourceClass::StepWorkspace,
                crate::CapacityRange::new(1 << 20, 4 << 20).unwrap(),
            )
            .unwrap();
        let charged = scope.capacity();
        assert!((1 << 20..4 << 20).contains(&charged));
        assert_eq!(books.used(Tier::Host), charged);
        assert_eq!(manager.process_used(Tier::Host), charged);
        assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 1);
        let preferred_scope = factory
            .prepare_scope(
                &funding,
                ResourceClass::Weights,
                crate::CapacityRange::new(512 << 10, 1 << 20).unwrap(),
            )
            .unwrap();
        assert_eq!(preferred_scope.capacity(), 1 << 20);
        drop(preferred_scope);
        let error = factory
            .prepare_scope(
                &funding,
                ResourceClass::Weights,
                crate::CapacityRange::exact(4 << 20),
            )
            .err()
            .expect("physical cap must reject before native creation");
        assert!(
            error.to_string().contains("admit native resource capacity"),
            "{error}"
        );
        assert!(admission_refusal(&error), "{error}");
        assert_eq!(manager.process_used(Tier::Host), charged);
        drop(factory);
        let (array, free_array) = escaped_array(&image, &scope);
        drop(scope);
        drop(image);
        drop(funding);
        drop(domain);
        assert_eq!(manager.process_used(Tier::Host), charged);
        // Only MLX Data retains the allocator Loan, which retains the scope.
        // There are no remaining explicit Rust scope owners here.
        let array_address = array.ctx as usize;
        std::thread::spawn(move || {
            assert_eq!(
                unsafe {
                    free_array(MlxArray {
                        ctx: array_address as *mut c_void,
                    })
                },
                0
            );
        })
        .join()
        .unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
        manager.remove_authority(&authority).unwrap();
    }
    #[test]
    fn arena_context_preserves_actual_admission_error_and_healthy_retry() {
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: 1024,
            ..ProcessMemoryLimits::UNLIMITED
        })
        .unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1024,
            0,
        )));
        let authority = manager
            .register_authority(DeviceKey::HOST, "arena admission test", Arc::new(()), books)
            .unwrap();
        let domain = ResourceDomain::new(&manager);
        let funding = domain.register_funding(authority, "arena test").unwrap();
        let rejected = funding
            .reserve(ResourceClass::Weights, 2048)
            .err()
            .expect("oversized native backing must be rejected");
        let error = preparation_error(
            std::path::Path::new("selected-native-plugin.dylib"),
            ResourceClass::Weights,
            crate::CapacityRange::exact(2048),
            rejected,
        );
        assert!(admission_refusal(&error));
        let text = error.to_string();
        for expected in [
            "selected-native-plugin.dylib",
            "Weights",
            "2048",
            "admit native resource capacity",
        ] {
            assert!(text.contains(expected), "missing {expected}: {text}");
        }
        let healthy = funding.reserve(ResourceClass::Weights, 512).unwrap();
        assert_eq!(healthy.bytes(), 512);
    }

    #[test]
    fn cold_group_releases_preferences_before_retrying_minima_and_never_replays_native_errors() {
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: 1024,
            ..ProcessMemoryLimits::UNLIMITED
        })
        .unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1024,
            0,
        )));
        let authority = manager
            .register_authority(DeviceKey::HOST, "group test", Arc::new(()), books)
            .unwrap();
        let domain = ResourceDomain::new(&manager);
        let funding = domain.register_funding(authority, "group").unwrap();
        let requests = [
            (
                ResourceClass::Weights,
                crate::CapacityRange::new(256, 1024).unwrap(),
            ),
            (
                ResourceClass::StepWorkspace,
                crate::CapacityRange::exact(256),
            ),
        ];
        let mut attempts = Vec::new();
        let group = prepare_group(&requests, |class, range| {
            attempts.push(range);
            funding.reserve(class, range.preferred())
        })
        .unwrap();
        assert_eq!(
            attempts.iter().map(|r| r.preferred()).collect::<Vec<_>>(),
            [1024, 256, 256, 256]
        );
        assert_eq!(group.iter().map(ResourceGrant::bytes).sum::<u64>(), 512);
        drop(group);
        assert_eq!(manager.process_used(Tier::Host), 0);
        let mut calls = 0;
        let failed: Result<Vec<ResourceGrant>> = prepare_group(&requests, |_, _| {
            calls += 1;
            Err(EpError::KernelFailed(
                "capacity exhausted in native create".into(),
            ))
        });
        assert!(failed.is_err());
        assert_eq!(calls, 1);
    }

    #[test]
    fn arena_context_does_not_turn_backend_diagnostics_into_capacity_refusal() {
        let error = preparation_error(
            std::path::Path::new("selected-native-plugin.dylib"),
            ResourceClass::Weights,
            crate::CapacityRange::exact(2048),
            EpError::KernelFailed("capacity exhausted: native context unavailable".into()),
        );
        assert!(!admission_refusal(&error));
        let source = std::error::Error::source(&error)
            .unwrap()
            .source()
            .unwrap()
            .downcast_ref::<EpError>()
            .unwrap();
        assert!(
            matches!(source, EpError::KernelFailed(message) if message.contains("context unavailable"))
        );
    }

    #[test]
    fn native_error_preserves_utf8_and_stops_at_nul_on_signed_or_unsigned_c_char() {
        let bytes = b"caf\xc3\xa9\0ignored";
        let message: Vec<c_char> = bytes
            .iter()
            .map(|&byte| c_char::from_ne_bytes([byte]))
            .collect();
        let error = failure("create", 9, &message).to_string();
        assert!(error.contains("café"));
        assert!(!error.contains("ignored"));
        assert!(error.contains("create") && error.contains("registered funding source"));
    }
}
