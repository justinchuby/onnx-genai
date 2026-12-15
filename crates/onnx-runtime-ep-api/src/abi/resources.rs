//! Versioned, issuer-free resource views for ORT plugin callbacks.
//! The matching C contract is `include/nxrt_resources.h`.
use super::host::{HostGraph, HostKernelContext, status_error};
use crate::resources::{
    ResourceBinding, ResourceClass, ResourceDomain, ResourceScope, ResourceSlot,
};
use onnx_runtime_ir::{DeviceId, DeviceType};
use onnx_runtime_ort_sys as ort;
use std::{
    ffi::{CStr, c_char, c_void},
    ptr::{self, NonNull},
};

pub const RESOURCE_API_VERSION: u32 = 1;

/// Read-only input mappings borrowed for one plugin Compute callback.
#[derive(Clone, Copy)]
pub struct ComputeInputSources<'a> {
    api: &'a ort::OrtApi,
    context_has_resources:
        unsafe extern "C" fn(*const ort::OrtKernelContext, *mut u32) -> ort::OrtStatusPtr,
    context_input_source_info: unsafe extern "C" fn(
        *const ort::OrtKernelContext,
        usize,
        *mut NxrtSourceInfo,
    ) -> ort::OrtStatusPtr,
    retain_context_input_source: unsafe extern "C" fn(
        *const ort::OrtKernelContext,
        usize,
        *mut *mut NxrtOwnedSource,
    ) -> ort::OrtStatusPtr,
    owned_source_info:
        unsafe extern "C" fn(*const NxrtOwnedSource, *mut NxrtSourceInfo) -> ort::OrtStatusPtr,
    release_source: unsafe extern "C" fn(*mut NxrtOwnedSource) -> ort::OrtStatusPtr,
    context_input_is_fixed: Option<
        unsafe extern "C" fn(*const ort::OrtKernelContext, usize, *mut u32) -> ort::OrtStatusPtr,
    >,
    // Keep the opaque C context as a raw pointer rather than `&OrtKernelContext`:
    // `OrtKernelContext` is zero-sized, so forming a shared reference shrinks its
    // Stacked Borrows provenance to 0 bytes and makes later retags back to
    // `&HostKernelContext` Undefined Behavior under Miri.
    context: *const ort::OrtKernelContext,
    _lifetime: std::marker::PhantomData<&'a ort::OrtKernelContext>,
}

// SAFETY: `ComputeInputSources` only reads immutable `HostKernelContext`
// metadata through the host C ABI while the Compute call is live, matching the
// `Send + Sync` bounds previously auto-derived from `&'a ort::OrtKernelContext`.
unsafe impl Send for ComputeInputSources<'_> {}
unsafe impl Sync for ComputeInputSources<'_> {}

/// Certified immutable mapped-source descriptor for one Compute input slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CertifiedMappedSourceInfo {
    identity: u64,
    base: usize,
    backing_bytes: usize,
    view_offset: usize,
    view_bytes: u64,
}

impl CertifiedMappedSourceInfo {
    pub const fn identity(&self) -> u64 {
        self.identity
    }

    pub const fn base(&self) -> usize {
        self.base
    }

    pub const fn backing_bytes(&self) -> usize {
        self.backing_bytes
    }

    pub const fn view_offset(&self) -> usize {
        self.view_offset
    }

    pub const fn view_bytes(&self) -> u64 {
        self.view_bytes
    }
}

impl<'a> ComputeInputSources<'a> {
    /// # Safety
    /// The context must belong to this host API and remain live for 'a.
    pub unsafe fn discover(
        api: &'a ort::OrtApi,
        context: *const ort::OrtKernelContext,
    ) -> Option<Self> {
        let get_api = api.GetExecutionProviderApi?;
        let release = api.ReleaseStatus?;
        let mut table = ptr::null();
        let status = unsafe { get_api(c"nxrt".as_ptr(), RESOURCE_API_VERSION, &mut table) };
        if !status.is_null() {
            unsafe { release(status) };
            return None;
        }
        if table.is_null() {
            return None;
        }
        let table_ptr = table.cast::<NxrtResourceApi>();
        // Read only the 8-byte header before touching any callback slots so a
        // legacy v1 table (15 callbacks) never forms an over-wide reference.
        let (struct_size, version) = unsafe {
            (
                ptr::addr_of!((*table_ptr).struct_size).read(),
                ptr::addr_of!((*table_ptr).version).read(),
            )
        };
        let v1_prefix_size = std::mem::offset_of!(NxrtResourceApi, context_input_is_fixed);
        if version != RESOURCE_API_VERSION || (struct_size as usize) < v1_prefix_size {
            return None;
        }
        let context_has_resources =
            unsafe { ptr::addr_of!((*table_ptr).context_has_resources).read() };
        let context_input_source_info =
            unsafe { ptr::addr_of!((*table_ptr).context_input_source_info).read() };
        let retain_context_input_source =
            unsafe { ptr::addr_of!((*table_ptr).retain_context_input_source).read() };
        let owned_source_info = unsafe { ptr::addr_of!((*table_ptr).owned_source_info).read() };
        let release_source = unsafe { ptr::addr_of!((*table_ptr).release_source).read() };
        let context_input_is_fixed = ((struct_size as usize) >= size_of::<NxrtResourceApi>())
            .then(|| unsafe { ptr::addr_of!((*table_ptr).context_input_is_fixed).read() });
        if context.is_null() {
            return None;
        }
        Some(Self {
            api,
            context_has_resources,
            context_input_source_info,
            retain_context_input_source,
            owned_source_info,
            release_source,
            context_input_is_fixed,
            context,
            _lifetime: std::marker::PhantomData,
        })
    }

    fn status_error(&self, action: &str, status: ort::OrtStatusPtr) -> crate::EpError {
        let message = self.api.GetErrorMessage.and_then(|get| {
            let ptr = unsafe { get(status) };
            (!ptr.is_null()).then(|| {
                unsafe { CStr::from_ptr(ptr) }
                    .to_string_lossy()
                    .into_owned()
            })
        });
        if let Some(release) = self.api.ReleaseStatus {
            unsafe { release(status) };
        }
        crate::EpError::KernelFailed(format!(
            "{action}: {}",
            message
                .as_deref()
                .unwrap_or("host rejected the source query")
        ))
    }

    /// Query whether this Compute context carries a native resource envelope.
    pub fn has_resources(&self) -> crate::Result<bool> {
        let mut present = 0u32;
        let status = unsafe { (self.context_has_resources)(self.context, &mut present) };
        if !status.is_null() {
            return Err(self.status_error("query resource envelope presence", status));
        }
        Ok(present != 0)
    }

    /// Whether this host table advertises `context_input_is_fixed`.
    pub fn supports_fixed_input_query(&self) -> bool {
        self.context_input_is_fixed.is_some()
    }

    /// Query whether `slot` is backed by a host-owned immutable fixed
    /// initializer whose pointer, metadata, and `ExternalMmap` provenance
    /// cannot change across `Compute` calls on this compiled plan.
    ///
    /// Fails closed (`Ok(false)`) when the host exposes an older v1 table
    /// prefix without `context_input_is_fixed`.
    pub fn is_fixed_input(&self, slot: usize) -> crate::Result<bool> {
        let Some(query) = self.context_input_is_fixed else {
            return Ok(false);
        };
        let mut fixed = 0u32;
        let status = unsafe { query(self.context, slot, &mut fixed) };
        if !status.is_null() {
            return Err(self.status_error(
                &format!("query fixed-input guarantee for input {slot}"),
                status,
            ));
        }
        Ok(fixed != 0)
    }

    /// Query the certified immutable source descriptor for `slot`, if present.
    pub fn query_slot_info(&self, slot: usize) -> crate::Result<Option<CertifiedMappedSourceInfo>> {
        let mut info = empty_source_info();
        let status = unsafe { (self.context_input_source_info)(self.context, slot, &mut info) };
        if !status.is_null() {
            return Err(
                self.status_error(&format!("query immutable mapping for input {slot}"), status)
            );
        }
        if info.present == 0 {
            return Ok(None);
        }
        let (Ok(backing_bytes), Ok(view_offset)) = (
            usize::try_from(info.backing_bytes),
            usize::try_from(info.view_offset),
        ) else {
            return Ok(None);
        };
        if info.base.is_null() || backing_bytes > isize::MAX as usize {
            return Ok(None);
        }
        Ok(Some(CertifiedMappedSourceInfo {
            identity: info.identity,
            base: info.base as usize,
            backing_bytes,
            view_offset,
            view_bytes: info.view_bytes,
        }))
    }

    /// Attach a previously queried immutable source descriptor to `input`,
    /// binding a live retention handle to this Compute context.
    ///
    /// # Safety
    /// `info` must describe an immutable source mapping certified as live for
    /// this Compute context (either queried directly from `self` or verified
    /// against `self`'s active resource envelope for the same shard identity).
    pub unsafe fn attach_certified(
        &self,
        slot: usize,
        info: CertifiedMappedSourceInfo,
        input: crate::TensorView<'a>,
    ) -> crate::Result<crate::TensorView<'a>> {
        if info.base == 0
            || info.backing_bytes > isize::MAX as usize
            || input.checked_byte_size().map(|size| size as u64) != Some(info.view_bytes)
        {
            return Ok(input);
        }
        // SAFETY: caller certifies the read-only mapped range is live for this Compute.
        let backing =
            unsafe { std::slice::from_raw_parts(info.base as *const u8, info.backing_bytes) };
        Ok(input.with_mapped_source(
            backing,
            info.view_offset,
            MappedSourceRetention {
                source: *self,
                slot,
                identity: info.identity,
            },
        ))
    }

    /// Attach the mapping only if the delivered operand still matches the
    /// source named by this context slot. Rebound or copied operands decline.
    pub fn attach(
        &self,
        slot: usize,
        input: crate::TensorView<'a>,
    ) -> crate::Result<crate::TensorView<'a>> {
        let Some(info) = self.query_slot_info(slot)? else {
            return Ok(input);
        };
        // SAFETY: `info` was just certified by `self.query_slot_info(slot)`.
        unsafe { self.attach_certified(slot, info, input) }
    }
}
/// A Compute-scoped capability for retaining a certified original mapping.
#[derive(Clone, Copy)]
pub(crate) struct MappedSourceRetention<'a> {
    source: ComputeInputSources<'a>,
    slot: usize,
    pub(crate) identity: u64,
}

impl MappedSourceRetention<'_> {
    pub(crate) fn retain(self, expected: &[u8]) -> crate::Result<RetainedMappedSource> {
        let error = |reason: &str| {
            crate::EpError::KernelFailed(format!(
                "retain immutable mapping for input {}: {reason}",
                self.slot
            ))
        };
        let release_status = self
            .source
            .api
            .ReleaseStatus
            .ok_or_else(|| error("missing ReleaseStatus"))?;
        let check = |status: ort::OrtStatusPtr, operation: &str| {
            if status.is_null() {
                return Ok(());
            }
            let message = self.source.api.GetErrorMessage.and_then(|get| {
                // SAFETY: the returned status is live until the release below.
                let ptr = unsafe { get(status) };
                (!ptr.is_null()).then(|| {
                    unsafe { CStr::from_ptr(ptr) }
                        .to_string_lossy()
                        .into_owned()
                })
            });
            unsafe { release_status(status) };
            Err(error(&format!(
                "{operation}: {}",
                message.as_deref().unwrap_or("host error")
            )))
        };
        let mut owner = ptr::null_mut();
        // SAFETY: the retention capability is borrowed from this live Compute.
        check(
            unsafe {
                (self.source.retain_context_input_source)(
                    self.source.context,
                    self.slot,
                    &mut owner,
                )
            },
            "acquire source owner",
        )?;
        let mut retained = RetainedMappedSource {
            owner: NonNull::new(owner).ok_or_else(|| error("host returned no source owner"))?,
            release: self.source.release_source,
            release_status,
            base: expected.as_ptr() as usize,
            bytes: expected.len(),
            import_backing_len: expected.len(),
        };
        let mut info = empty_source_info();
        // SAFETY: the ABI owner is live and the info slot is initialized.
        check(
            unsafe { (self.source.owned_source_info)(retained.owner.as_ptr(), &mut info) },
            "verify source owner",
        )?;
        if info.present == 0
            || info.identity != self.identity
            || info.base as usize != retained.base
            || usize::try_from(info.backing_bytes).ok() != Some(retained.bytes)
        {
            return Err(error(
                "the retained source does not match the certified input",
            ));
        }
        retained.import_backing_len = usize::try_from(info.import_backing_bytes)
            .ok()
            .filter(|&bytes| bytes >= retained.bytes && bytes <= isize::MAX as usize)
            .unwrap_or(retained.bytes);
        Ok(retained)
    }
}

/// One host lease retaining both the immutable byte mapping and its admission
/// receipt. It is independent of the Compute that issued it.
pub struct RetainedMappedSource {
    owner: NonNull<NxrtOwnedSource>,
    release: unsafe extern "C" fn(*mut NxrtOwnedSource) -> ort::OrtStatusPtr,
    release_status: unsafe extern "C" fn(ort::OrtStatusPtr),
    base: usize,
    bytes: usize,
    import_backing_len: usize,
}

// SAFETY: the resource ABI transfers a unique owner of a thread-safe
// immutable source lease. Release runs only once, after the final use.
unsafe impl Send for RetainedMappedSource {}

impl RetainedMappedSource {
    pub fn import_backing_len(&self) -> usize {
        self.import_backing_len
    }

    pub fn bytes(&self) -> &[u8] {
        // SAFETY: the retained source owns this already-validated byte range.
        unsafe { std::slice::from_raw_parts(self.base as *const u8, self.bytes) }
    }
}

impl Drop for RetainedMappedSource {
    fn drop(&mut self) {
        // SAFETY: this is the unique unreleased source handle.
        let status = unsafe { (self.release)(self.owner.as_ptr()) };
        if !status.is_null() {
            unsafe { (self.release_status)(status) };
        }
    }
}

#[repr(C)]
pub struct NxrtDomain {
    _private: [u8; 0],
}
#[repr(C)]
pub struct NxrtOwnedDomain {
    _private: [u8; 0],
}
#[repr(C)]
pub struct NxrtScope {
    _private: [u8; 0],
}
#[repr(C)]
pub struct NxrtOwnedScope {
    _private: [u8; 0],
}
#[repr(C)]
pub struct NxrtResourceSlot {
    pub struct_size: u32,
    pub binding: [u8; 16],
    pub device_kind: u32,
    pub device_index: u32,
    pub custom_device_id: u32,
    pub resource_class: u32,
}
impl NxrtResourceSlot {
    pub(super) fn resolve(&self) -> Result<ResourceSlot, String> {
        if self.struct_size < size_of::<Self>() as u32 {
            return Err(format!(
                "resource slot struct_size {} is smaller than {}; initialize it to sizeof(NxrtResourceSlot)",
                self.struct_size,
                size_of::<Self>()
            ));
        }
        if self.device_kind != 8 && self.custom_device_id != 0 {
            return Err("custom_device_id must be zero unless device_kind is Custom (8)".into());
        }
        let device_type = match self.device_kind {
            0 => DeviceType::Cpu,
            1 => DeviceType::Cuda,
            2 => DeviceType::Rocm,
            3 => DeviceType::CoreMl,
            4 => DeviceType::Mlx,
            5 => DeviceType::WebGpu,
            6 => DeviceType::Qnn,
            7 => DeviceType::OpenVino,
            8 => DeviceType::Custom(self.custom_device_id),
            value => {
                return Err(format!(
                    "resource device_kind {value} is unsupported; use the declared NxrtDeviceKind values"
                ));
            }
        };
        let class = match self.resource_class {
            0 => ResourceClass::Weights,
            1 => ResourceClass::SessionWorkspace,
            2 => ResourceClass::KvCache,
            3 => ResourceClass::StepWorkspace,
            value => {
                return Err(format!(
                    "resource class {value} is unsupported; use the declared NxrtResourceClass values"
                ));
            }
        };
        Ok(ResourceSlot {
            binding: ResourceBinding(self.binding),
            device: DeviceId::new(device_type, self.device_index),
            class,
        })
    }
}
#[repr(C)]
pub struct NxrtScopeInfo {
    pub struct_size: u32,
    pub identity: u64,
    pub funded_bytes: u64,
    pub native_handle: *mut c_void,
}
#[repr(C)]
pub struct NxrtOwnedSource {
    _private: [u8; 0],
}
#[repr(C)]
pub struct NxrtSourceInfo {
    pub struct_size: u32,
    pub present: u32,
    pub identity: u64,
    pub base: *const c_void,
    pub backing_bytes: u64,
    pub view_offset: u64,
    pub view_bytes: u64,
    pub funded_bytes: u64,
    pub funding_tier: u32,
    pub funding_index: u32,
    pub import_backing_bytes: u64,
}
/// All borrowed pointers expire with their owning callback or retained handle.
/// Only explicit retain calls allocate a handle; lookup/info do not issue quota.
#[repr(C)]
pub struct NxrtResourceApi {
    pub struct_size: u32,
    pub version: u32,
    pub graph_domain:
        unsafe extern "C" fn(*const ort::OrtGraph, *mut *const NxrtDomain) -> ort::OrtStatusPtr,
    pub retain_domain:
        unsafe extern "C" fn(*const NxrtDomain, *mut *mut NxrtOwnedDomain) -> ort::OrtStatusPtr,
    pub owned_domain_view:
        unsafe extern "C" fn(*const NxrtOwnedDomain, *mut *const NxrtDomain) -> ort::OrtStatusPtr,
    pub same_domain:
        unsafe extern "C" fn(*const NxrtDomain, *const NxrtDomain, *mut u32) -> ort::OrtStatusPtr,
    pub release_domain: unsafe extern "C" fn(*mut NxrtOwnedDomain) -> ort::OrtStatusPtr,
    pub context_scope: unsafe extern "C" fn(
        *const ort::OrtKernelContext,
        *const NxrtResourceSlot,
        *mut *const NxrtScope,
    ) -> ort::OrtStatusPtr,
    pub retain_scope: unsafe extern "C" fn(
        *const ort::OrtKernelContext,
        *const NxrtScope,
        *mut *mut NxrtOwnedScope,
    ) -> ort::OrtStatusPtr,
    pub owned_scope_view:
        unsafe extern "C" fn(*const NxrtOwnedScope, *mut *const NxrtScope) -> ort::OrtStatusPtr,
    pub scope_info: unsafe extern "C" fn(*const NxrtScope, *mut NxrtScopeInfo) -> ort::OrtStatusPtr,
    pub release_scope: unsafe extern "C" fn(*mut NxrtOwnedScope) -> ort::OrtStatusPtr,
    pub context_has_resources:
        unsafe extern "C" fn(*const ort::OrtKernelContext, *mut u32) -> ort::OrtStatusPtr,
    pub context_input_source_info: unsafe extern "C" fn(
        *const ort::OrtKernelContext,
        usize,
        *mut NxrtSourceInfo,
    ) -> ort::OrtStatusPtr,
    pub retain_context_input_source: unsafe extern "C" fn(
        *const ort::OrtKernelContext,
        usize,
        *mut *mut NxrtOwnedSource,
    ) -> ort::OrtStatusPtr,
    pub owned_source_info:
        unsafe extern "C" fn(*const NxrtOwnedSource, *mut NxrtSourceInfo) -> ort::OrtStatusPtr,
    pub release_source: unsafe extern "C" fn(*mut NxrtOwnedSource) -> ort::OrtStatusPtr,
    pub context_input_is_fixed:
        unsafe extern "C" fn(*const ort::OrtKernelContext, usize, *mut u32) -> ort::OrtStatusPtr,
}
static API: NxrtResourceApi = NxrtResourceApi {
    struct_size: size_of::<NxrtResourceApi>() as u32,
    version: RESOURCE_API_VERSION,
    graph_domain,
    retain_domain,
    owned_domain_view,
    same_domain,
    release_domain,
    context_scope,
    retain_scope,
    owned_scope_view,
    scope_info,
    release_scope,
    context_has_resources,
    context_input_source_info,
    retain_context_input_source,
    owned_source_info,
    release_source,
    context_input_is_fixed,
};
fn boundary(operation: &str, call: impl FnOnce() -> Result<(), String>) -> ort::OrtStatusPtr {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
        Ok(Ok(())) => ptr::null_mut(),
        Ok(Err(reason)) => status_error(&format!("nxrt resources {operation}: {reason}")),
        Err(_) => status_error(&format!(
            "nxrt resources {operation} panicked; recreate the provider plan and inspect its native resource ownership contract"
        )),
    }
}
// SAFETY for all callbacks: live, correctly typed handles and writable outputs
// are required by the C contract. Nulls/sizes are checked before dereferencing.
pub(super) unsafe extern "C" fn get_api(
    name: *const c_char,
    version: u32,
    out: *mut *const c_void,
) -> ort::OrtStatusPtr {
    boundary("GetExecutionProviderApi", || {
        if !out.is_null() {
            unsafe {
                *out = ptr::null();
            }
        }
        if name.is_null() || out.is_null() {
            return Err(
                "provider_name/output is null; supply nxrt and a writable API output".into(),
            );
        }
        let table = match unsafe { CStr::from_ptr(name) }.to_bytes() {
            b"nxrt" if version == 0 || version == RESOURCE_API_VERSION => {
                (&API as *const NxrtResourceApi).cast()
            }
            super::model_function::API_NAME
                if version == 0 || version == super::model_function::API_VERSION =>
            {
                super::model_function::api_ptr()
            }
            super::input_backing::API_NAME
                if version == 0 || version == super::input_backing::API_VERSION =>
            {
                super::input_backing::api_ptr()
            }
            _ => {
                return Err(format!(
                    "unsupported provider/version; request nxrt resource API version {RESOURCE_API_VERSION} or nxrt.input_backing version {} or nxrt.model_function version {}",
                    super::input_backing::API_VERSION,
                    super::model_function::API_VERSION,
                ));
            }
        };
        unsafe {
            *out = table;
        }
        Ok(())
    })
}
unsafe extern "C" fn graph_domain(
    graph: *const ort::OrtGraph,
    out: *mut *const NxrtDomain,
) -> ort::OrtStatusPtr {
    boundary("graph_domain", || {
        if !out.is_null() {
            unsafe {
                *out = ptr::null();
            }
        }
        if graph.is_null() || out.is_null() {
            return Err("graph/output is null; supply a live projected graph".into());
        }
        let domain = unsafe { &*graph.cast::<HostGraph>() }.resource_domain.as_ref().ok_or("graph has no governed model domain; compile with the model's configured governed Host provider")?;
        unsafe {
            *out = (domain as *const ResourceDomain).cast();
        }
        Ok(())
    })
}
unsafe extern "C" fn retain_domain(
    value: *const NxrtDomain,
    out: *mut *mut NxrtOwnedDomain,
) -> ort::OrtStatusPtr {
    boundary("retain_domain", || {
        if !out.is_null() {
            unsafe {
                *out = ptr::null_mut();
            }
        }
        if value.is_null() || out.is_null() {
            return Err("domain/output is null; retain a live graph-domain view".into());
        }
        unsafe {
            *out = Box::into_raw(Box::new((&*value.cast::<ResourceDomain>()).clone())).cast();
        }
        Ok(())
    })
}
unsafe extern "C" fn owned_domain_view(
    value: *const NxrtOwnedDomain,
    out: *mut *const NxrtDomain,
) -> ort::OrtStatusPtr {
    boundary("owned_domain_view", || {
        if !out.is_null() {
            unsafe {
                *out = ptr::null();
            }
        }
        if value.is_null() || out.is_null() {
            return Err("retained domain/output is null; supply an unreleased owned handle".into());
        }
        unsafe {
            *out = value.cast();
        }
        Ok(())
    })
}
unsafe extern "C" fn same_domain(
    left: *const NxrtDomain,
    right: *const NxrtDomain,
    out: *mut u32,
) -> ort::OrtStatusPtr {
    boundary("same_domain", || {
        if !out.is_null() {
            unsafe {
                *out = 0;
            }
        }
        if left.is_null() || right.is_null() || out.is_null() {
            return Err("domain/output is null; compare two live domain views".into());
        }
        unsafe {
            *out = u32::from(
                (&*left.cast::<ResourceDomain>()).is_same_domain(&*right.cast::<ResourceDomain>()),
            );
        }
        Ok(())
    })
}
unsafe extern "C" fn release_domain(value: *mut NxrtOwnedDomain) -> ort::OrtStatusPtr {
    boundary("release_domain", || {
        if !value.is_null() {
            unsafe {
                drop(Box::from_raw(value.cast::<ResourceDomain>()));
            }
        }
        Ok(())
    })
}
fn empty_source_info() -> NxrtSourceInfo {
    NxrtSourceInfo {
        struct_size: size_of::<NxrtSourceInfo>() as u32,
        present: 0,
        identity: 0,
        base: ptr::null(),
        backing_bytes: 0,
        view_offset: 0,
        view_bytes: 0,
        funded_bytes: 0,
        funding_tier: 0,
        funding_index: 0,
        import_backing_bytes: 0,
    }
}
unsafe fn prepare_source_output(out: *mut NxrtSourceInfo) -> Result<usize, String> {
    if out.is_null() {
        return Err(
            "source info output is null; initialize NxrtSourceInfo and supply writable storage"
                .into(),
        );
    }
    // SAFETY: the caller supplies the size at the start of the output buffer.
    let capacity = unsafe { out.cast::<u32>().read() } as usize;
    let minimum = std::mem::offset_of!(NxrtSourceInfo, import_backing_bytes);
    if capacity < minimum {
        return Err(
            "source info struct_size is too small; initialize it to sizeof(NxrtSourceInfo)".into(),
        );
    }
    let size = if capacity < size_of::<NxrtSourceInfo>() {
        minimum
    } else {
        size_of::<NxrtSourceInfo>()
    };
    // SAFETY: size names a complete version of the caller's writable storage.
    unsafe { write_source_info(out, size, empty_source_info()) };
    Ok(size)
}

unsafe fn write_source_info(out: *mut NxrtSourceInfo, size: usize, mut info: NxrtSourceInfo) {
    info.struct_size = size as u32;
    // SAFETY: the caller validated the complete output prefix.
    unsafe { ptr::copy_nonoverlapping(ptr::from_ref(&info).cast(), out.cast::<u8>(), size) };
}

fn source_info_values(
    identity: usize,
    backing: &[u8],
    offset: usize,
    len: usize,
    funded: u64,
    import_backing_len: usize,
    source: onnx_runtime_memory_api::DeviceKey,
) -> NxrtSourceInfo {
    NxrtSourceInfo {
        struct_size: size_of::<NxrtSourceInfo>() as u32,
        present: 1,
        identity: identity as u64,
        base: backing.as_ptr().cast(),
        backing_bytes: backing.len() as u64,
        view_offset: offset as u64,
        view_bytes: len as u64,
        funded_bytes: funded,
        funding_tier: source.tier.index() as u32,
        funding_index: source.index,
        import_backing_bytes: import_backing_len as u64,
    }
}
unsafe extern "C" fn context_input_source_info(
    context: *const ort::OrtKernelContext,
    index: usize,
    out: *mut NxrtSourceInfo,
) -> ort::OrtStatusPtr {
    boundary("context_input_source_info", || {
        if out.is_null() {
            return Err(
                "source info output pointer is null; supply an initialized NxrtSourceInfo".into(),
            );
        }
        let capacity = unsafe { out.cast::<u32>().read_unaligned() } as usize;
        let minimum = std::mem::offset_of!(NxrtSourceInfo, import_backing_bytes);
        if capacity < minimum {
            return Err(
                "source info struct_size is too small; initialize it to sizeof(NxrtSourceInfo)"
                    .into(),
            );
        }
        let size = if capacity < size_of::<NxrtSourceInfo>() {
            minimum
        } else {
            size_of::<NxrtSourceInfo>()
        };
        if context.is_null() {
            unsafe { write_source_info(out, size, empty_source_info()) };
            return Err("context is null; query a source during its live Compute".into());
        }
        let context = unsafe { &*context.cast::<HostKernelContext>() };
        let Some(input) = context.input_views.get(index) else {
            unsafe { write_source_info(out, size, empty_source_info()) };
            return Err(format!(
                "input index {index} is outside {} original positional inputs; preserve the compiled boundary",
                context.input_views.len()
            ));
        };
        if let Some(resources) = context.resources {
            match resources.input_source(&input) {
                Ok(Some(source)) => {
                    unsafe {
                        write_source_info(
                            out,
                            size,
                            source_info_values(
                                source.identity(),
                                source.backing_bytes(),
                                source.offset(),
                                source.len(),
                                source.funded_bytes(),
                                source.import_backing_len(),
                                source.funding_device(),
                            ),
                        );
                    }
                    return Ok(());
                }
                Ok(None) => {}
                Err(error) => {
                    unsafe { write_source_info(out, size, empty_source_info()) };
                    return Err(error.to_string());
                }
            }
        }
        unsafe { write_source_info(out, size, empty_source_info()) };
        Ok(())
    })
}
struct OwnedSource {
    source: crate::sources::SourceLease,
    _caller_code: super::code::NativeCodePin,
}
unsafe extern "C" fn retain_context_input_source(
    context: *const ort::OrtKernelContext,
    index: usize,
    out: *mut *mut NxrtOwnedSource,
) -> ort::OrtStatusPtr {
    boundary("retain_context_input_source", || {
        if !out.is_null() {
            unsafe {
                *out = ptr::null_mut();
            }
        }
        if context.is_null() || out.is_null() {
            return Err(
                "context/output is null; retain a source during its originating Compute".into(),
            );
        }
        let context = unsafe { &*context.cast::<HostKernelContext>() };
        let input = context.input_views.get(index).ok_or_else(|| {
            format!("input index {index} is outside the original Compute boundary")
        })?;
        let source = context.resources.ok_or("Compute has no source envelope; prepare original admitted source mappings before retaining")?.input_source(&input).map_err(|error|error.to_string())?.ok_or("input has no certified immutable source; preserve original mapping provenance and attach its actual same-domain mapping admission before retaining")?;
        let code = context.native_code.ok_or("Compute has no caller code owner; export sources through the configured plugin bridge")?.retain_for_callback().map_err(|error|error.to_string())?;
        unsafe {
            *out = Box::into_raw(Box::new(OwnedSource {
                source: source.retain(),
                _caller_code: code,
            }))
            .cast();
        }
        Ok(())
    })
}
unsafe extern "C" fn owned_source_info(
    value: *const NxrtOwnedSource,
    out: *mut NxrtSourceInfo,
) -> ort::OrtStatusPtr {
    boundary("owned_source_info", || {
        let size = unsafe { prepare_source_output(out)? };
        if value.is_null() {
            return Err("owned source is null; supply an unreleased source owner".into());
        }
        let source = &unsafe { &*value.cast::<OwnedSource>() }.source;
        unsafe {
            write_source_info(
                out,
                size,
                source_info_values(
                    source.identity(),
                    source.backing_bytes(),
                    source.offset(),
                    source.bytes().len(),
                    source.funded_bytes(),
                    source.import_backing_len(),
                    source.funding_device(),
                ),
            );
        }
        Ok(())
    })
}
unsafe extern "C" fn release_source(value: *mut NxrtOwnedSource) -> ort::OrtStatusPtr {
    boundary("release_source", || {
        if !value.is_null() {
            unsafe {
                drop(Box::from_raw(value.cast::<OwnedSource>()));
            }
        }
        Ok(())
    })
}

unsafe extern "C" fn context_has_resources(
    context: *const ort::OrtKernelContext,
    out: *mut u32,
) -> ort::OrtStatusPtr {
    boundary("context_has_resources", || {
        if !out.is_null() {
            unsafe {
                *out = 0;
            }
        }
        if context.is_null() || out.is_null() {
            return Err("context/output is null; supply a live Compute context and writable presence output".into());
        }
        let context = unsafe { &*context.cast::<HostKernelContext>() };
        unsafe {
            *out = u32::from(context.resources.is_some());
        }
        Ok(())
    })
}

unsafe extern "C" fn context_input_is_fixed(
    context: *const ort::OrtKernelContext,
    index: usize,
    out: *mut u32,
) -> ort::OrtStatusPtr {
    boundary("context_input_is_fixed", || {
        if !out.is_null() {
            unsafe {
                *out = 0;
            }
        }
        if context.is_null() || out.is_null() {
            return Err(
                "context/output is null; supply a live Compute context and writable fixed-input flag output"
                    .into(),
            );
        }
        let context = unsafe { &*context.cast::<HostKernelContext>() };
        if index >= context.input_views.len() {
            return Err(format!(
                "input index {index} is outside {} original positional inputs; preserve the compiled boundary",
                context.input_views.len()
            ));
        }
        unsafe {
            *out = u32::from(context.input_views.is_fixed(index));
        }
        Ok(())
    })
}
unsafe extern "C" fn context_scope(
    context: *const ort::OrtKernelContext,
    slot: *const NxrtResourceSlot,
    out: *mut *const NxrtScope,
) -> ort::OrtStatusPtr {
    boundary("context_scope", || {
        if !out.is_null() {
            unsafe {
                *out = ptr::null();
            }
        }
        if context.is_null() || slot.is_null() || out.is_null() {
            return Err("context/slot/output is null; supply a live Compute context and initialized resource slot".into());
        }
        if unsafe { slot.cast::<u32>().read() } < size_of::<NxrtResourceSlot>() as u32 {
            return Err(
                "resource slot struct_size is too small; initialize it to sizeof(NxrtResourceSlot)"
                    .into(),
            );
        }
        let context = unsafe { &*context.cast::<HostKernelContext>() };
        let slot = unsafe { &*slot }.resolve()?;
        let resources = context.resources.ok_or("Compute has no native resource envelope; prepare the operation's resources before dispatch")?;
        let scope = resources.require(slot).map_err(|error| error.to_string())?;
        unsafe {
            *out = (scope as *const ResourceScope).cast();
        }
        Ok(())
    })
}
unsafe extern "C" fn retain_scope(
    context: *const ort::OrtKernelContext,
    value: *const NxrtScope,
    out: *mut *mut NxrtOwnedScope,
) -> ort::OrtStatusPtr {
    boundary("retain_scope", || {
        if !out.is_null() {
            unsafe {
                *out = ptr::null_mut();
            }
        }
        if context.is_null() || value.is_null() || out.is_null() {
            return Err(
                "context/scope/output is null; retain a scope during its live Compute callback"
                    .into(),
            );
        }
        let context = unsafe { &*context.cast::<HostKernelContext>() };
        let scope = unsafe { &*value.cast::<ResourceScope>() };
        let prepared = context.resources.ok_or("Compute has no native resource envelope; prepare operation resources before retaining a scope")?.require(scope.slot()).map_err(|error| error.to_string())?;
        if prepared.identity() != scope.identity() {
            return Err("scope does not belong to this Compute envelope; retain the scope returned by this context".into());
        }
        let code = context.native_code.ok_or("Compute has no caller code owner; use the configured plugin bridge to export native scopes")?.retain_for_callback().map_err(|error| error.to_string())?;
        unsafe {
            *out = Box::into_raw(Box::new(OwnedScope {
                scope: scope.clone(),
                _caller_code: code,
            }))
            .cast();
        }
        Ok(())
    })
}
struct OwnedScope {
    scope: ResourceScope,
    _caller_code: super::code::NativeCodePin,
}

unsafe extern "C" fn owned_scope_view(
    value: *const NxrtOwnedScope,
    out: *mut *const NxrtScope,
) -> ort::OrtStatusPtr {
    boundary("owned_scope_view", || {
        if !out.is_null() {
            unsafe {
                *out = ptr::null();
            }
        }
        if value.is_null() || out.is_null() {
            return Err("retained scope/output is null; supply an unreleased owned handle".into());
        }
        unsafe {
            *out = (&(*value.cast::<OwnedScope>()).scope as *const ResourceScope).cast();
        }
        Ok(())
    })
}
unsafe extern "C" fn scope_info(
    value: *const NxrtScope,
    out: *mut NxrtScopeInfo,
) -> ort::OrtStatusPtr {
    boundary("scope_info", || {
        if out.is_null() {
            return Err("scope info output is null; supply initialized NxrtScopeInfo".into());
        }
        if unsafe { out.cast::<u32>().read() } < size_of::<NxrtScopeInfo>() as u32 {
            return Err(
                "scope info struct_size is too small; initialize it to sizeof(NxrtScopeInfo)"
                    .into(),
            );
        }
        unsafe {
            *out = NxrtScopeInfo {
                struct_size: size_of::<NxrtScopeInfo>() as u32,
                identity: 0,
                funded_bytes: 0,
                native_handle: ptr::null_mut(),
            };
        }
        if value.is_null() {
            return Err("scope is null; supply a live borrowed or retained scope view".into());
        }
        let scope = unsafe { &*value.cast::<ResourceScope>() };
        unsafe {
            *out = NxrtScopeInfo {
                struct_size: size_of::<NxrtScopeInfo>() as u32,
                identity: scope.identity().get(),
                funded_bytes: scope.capacity(),
                native_handle: scope.native_handle().as_ptr(),
            };
        }
        Ok(())
    })
}
unsafe extern "C" fn release_scope(value: *mut NxrtOwnedScope) -> ort::OrtStatusPtr {
    boundary("release_scope", || {
        if !value.is_null() {
            unsafe {
                drop(Box::from_raw(value.cast::<OwnedScope>()));
            }
        }
        Ok(())
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resources::{ExecutionResources, NativeResourceLease, ResourceGrant};
    use onnx_runtime_ir::DataType;
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };
    use std::{ptr::NonNull, sync::Arc};
    struct Native {
        bytes: Vec<u8>,
        grant: ResourceGrant,
        panic_handle: bool,
    }
    // SAFETY: exact owned initialized Host capacity, immutable binding/device,
    // and backing drops before funding; no external callback code is involved.
    unsafe impl NativeResourceLease for Native {
        fn binding(&self) -> ResourceBinding {
            ResourceBinding([9; 16])
        }
        fn target_device(&self) -> DeviceId {
            DeviceId::cpu()
        }
        fn funding(&self) -> &ResourceGrant {
            &self.grant
        }
        fn native_handle(&self) -> NonNull<c_void> {
            assert!(!self.panic_handle, "injected provider accessor failure");
            NonNull::new(self.bytes.as_ptr().cast_mut().cast()).unwrap()
        }
    }
    fn check(status: ort::OrtStatusPtr) {
        super::super::host::check_status(
            std::path::Path::new("resource ABI test"),
            "test callback",
            status,
        )
        .unwrap();
    }
    #[test]
    #[cfg_attr(
        miri,
        ignore = "requires OS file mappings or the native dynamic loader; exercised by native unit and callback tests"
    )]
    fn certified_c_source_retains_original_mapping_and_books_after_compute_drop() {
        use crate::{
            DevicePtr, ExternalMmapRegion, TensorBacking, TensorView,
            sources::ResourceMappingAdmission,
        };
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1024,
            0,
        )));
        let authority = manager
            .register_authority(
                DeviceKey::HOST,
                "C source original books",
                Arc::new(()),
                books.clone(),
            )
            .unwrap();
        let domain = ResourceDomain::new(&manager);
        let funding = domain
            .register_funding(authority, "C original mapping")
            .unwrap();
        let path = std::env::temp_dir().join(format!(
            "nxrt-c-source-{}-{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::write(&path, [0u8, 1, 2, 3, 4, 5, 6, 7]).unwrap();
        let mut store = onnx_runtime_loader::WeightStore::with_mapping_admission(Arc::new(
            ResourceMappingAdmission::new(funding).unwrap(),
        ));
        store.map_external(&path).unwrap();
        let (base, id) = {
            let map = store.retained_external_mappings().next().unwrap();
            (map.bytes().as_ptr(), map.identity())
        };
        let resources = ExecutionResources::new(domain, vec![])
            .unwrap()
            .with_initializer_sources(store.retained_external_mappings())
            .unwrap();
        let shape = [3usize];
        let strides = [1i64];
        let tagged = TensorView::new(
            DevicePtr(base.wrapping_add(1).cast()),
            DataType::Uint8,
            &shape,
            &strides,
            DeviceId::cpu(),
        )
        .with_byte_offset(2)
        .with_backing(TensorBacking::ExternalMmap(ExternalMmapRegion {
            mapping_id: id,
            offset: 1,
            len: 6,
        }));
        let inputs = [
            tagged,
            TensorView::new(
                DevicePtr(base.cast()),
                DataType::Uint8,
                &shape,
                &strides,
                DeviceId::cpu(),
            ),
        ];
        let image = super::super::code::NativeCodeImage::current_process();
        let mut context = HostKernelContext::new(&inputs, &mut []).unwrap();
        context.resources = Some(&resources);
        context.native_code = Some(&image);
        let raw = (&context as *const HostKernelContext).cast();
        let mut info = empty_source_info();
        let mut retained = ptr::null_mut();
        let retained_rust;
        unsafe {
            let reader = ComputeInputSources::discover(&*super::super::host::ort_api(), raw)
                .expect("native host advertises the source API");
            assert!(reader.has_resources().unwrap());
            assert!(
                !reader.is_fixed_input(0).unwrap(),
                "caller-borrowed input must not be certified as host-fixed"
            );
            assert!(reader.is_fixed_input(99).is_err());
            let slot0_info = reader
                .query_slot_info(0)
                .unwrap()
                .expect("slot 0 is a certified mapped source");
            assert_eq!(slot0_info.identity(), id as u64);
            assert_eq!(slot0_info.base(), base as usize);
            assert_eq!(slot0_info.backing_bytes(), 8);
            assert!(reader.query_slot_info(1).unwrap().is_none());
            let certified = reader.attach_certified(0, slot0_info, inputs[0]).unwrap();
            assert_eq!(certified.mapped_source().unwrap().as_ptr(), base);
            assert_eq!(certified.mapped_source_identity(), Some(id as u64));
            let mut prefix = empty_source_info();
            prefix.struct_size = std::mem::offset_of!(NxrtSourceInfo, import_backing_bytes) as u32;
            prefix.import_backing_bytes = u64::MAX;
            check((API.context_input_source_info)(raw, 0, &mut prefix));
            assert_eq!(prefix.backing_bytes, 8);
            assert_eq!(prefix.import_backing_bytes, u64::MAX);
            let original = reader.attach(0, inputs[0]).unwrap();
            assert_eq!(original.mapped_source().unwrap().as_ptr(), base);
            assert_eq!(original.mapped_source().unwrap().len(), 8);
            assert_eq!(original.mapped_source_identity(), Some(id as u64));
            retained_rust = original.retain_mapped_source().unwrap().unwrap();
            assert!(
                reader
                    .attach(1, inputs[0])
                    .unwrap()
                    .retain_mapped_source()
                    .unwrap()
                    .is_none()
            );
            assert!(
                reader
                    .attach(0, inputs[1])
                    .unwrap()
                    .mapped_source()
                    .is_none()
            );
            assert!(
                reader
                    .attach(1, inputs[0])
                    .unwrap()
                    .mapped_source()
                    .is_none()
            );
            assert!(reader.attach(99, inputs[0]).is_err());
            for _ in 0..32 {
                check((API.context_input_source_info)(raw, 0, &mut info));
                assert_eq!(info.present, 1);
                assert_eq!(info.identity, id as u64);
                assert_eq!(info.base, base.cast());
                assert_eq!(info.backing_bytes, 8);
                assert_eq!(
                    info.import_backing_bytes,
                    retained_rust.import_backing_len() as u64
                );
                if cfg!(target_os = "macos") {
                    assert!(info.import_backing_bytes > info.backing_bytes);
                } else {
                    assert_eq!(info.import_backing_bytes, info.backing_bytes);
                }
                assert_eq!(info.view_offset, 3);
                assert_eq!(info.view_bytes, 3);
                assert_eq!(info.funded_bytes, 8);
                assert_eq!(info.funding_tier, 1);
            }
            check((API.retain_context_input_source)(raw, 0, &mut retained));
            check((API.context_input_source_info)(raw, 1, &mut info));
            assert_eq!(info.present, 0);
            assert!(info.base.is_null());
            let mut rejected = std::ptr::NonNull::<NxrtOwnedSource>::dangling().as_ptr();
            let error = (API.retain_context_input_source)(raw, 1, &mut rejected);
            assert!(!error.is_null());
            assert!(rejected.is_null());
            super::super::host::release_status(error);
            let error = (API.context_input_source_info)(raw, 99, &mut info);
            assert!(!error.is_null());
            assert_eq!(info.present, 0);
            super::super::host::release_status(error);
            let mut short = 4u32;
            let error = (API.context_input_source_info)(raw, 0, (&mut short as *mut u32).cast());
            assert!(!error.is_null());
            super::super::host::release_status(error);
            #[repr(C)]
            struct Extended {
                info: NxrtSourceInfo,
                tail: u64,
            }
            let mut extended = Extended {
                info: empty_source_info(),
                tail: 0xabcdef,
            };
            extended.info.struct_size = size_of::<Extended>() as u32;
            check((API.context_input_source_info)(raw, 0, &mut extended.info));
            assert_eq!(extended.tail, 0xabcdef);
        }
        assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 1);
        drop(context);
        drop(resources);
        drop(store);
        drop(image);
        #[cfg(unix)]
        std::fs::remove_file(&path).unwrap();
        assert_eq!(books.used(Tier::Host), 8);
        let retained = retained as usize;
        std::thread::spawn(move || unsafe {
            let retained = retained as *mut NxrtOwnedSource;
            let mut info = empty_source_info();
            check((API.owned_source_info)(retained, &mut info));
            assert_eq!(
                std::slice::from_raw_parts(
                    info.base.cast::<u8>().add(info.view_offset as usize),
                    info.view_bytes as usize
                ),
                &[3, 4, 5]
            );
            check((API.release_source)(retained));
            check((API.release_source)(ptr::null_mut()));
            assert_eq!(retained_rust.bytes(), &[0, 1, 2, 3, 4, 5, 6, 7]);
            drop(retained_rust);
        })
        .join()
        .unwrap();
        #[cfg(not(unix))]
        std::fs::remove_file(&path).unwrap();
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert!(manager.snapshot().unwrap().external_capacities.is_empty());
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "requires OS file mappings or the native dynamic loader; exercised by native unit and callback tests"
    )]
    fn negotiated_scope_views_survive_context_and_model_drop_without_another_grant() {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            128,
            0,
        )));
        let authority = manager
            .register_authority(DeviceKey::HOST, "test model", Arc::new(()), books.clone())
            .unwrap();
        let domain = ResourceDomain::new(&manager);
        let source = domain
            .register_funding(authority, "test native source")
            .unwrap();
        let scope = ResourceScope::new(Box::new(Native {
            bytes: vec![23; 128],
            panic_handle: false,
            grant: source.reserve(ResourceClass::StepWorkspace, 128).unwrap(),
        }))
        .unwrap();
        let identity = scope.identity().get();
        let resources = ExecutionResources::new(domain.clone(), vec![scope]).unwrap();
        let code = super::super::code::NativeCodeImage::current_process();
        let mut context = HostKernelContext::new(&[], &mut []).unwrap();
        context.resources = Some(&resources);
        context.native_code = Some(&code);
        let mut api = ptr::null();
        // SAFETY: all callback pointers and initialized ABI structs are live.
        unsafe {
            check(((*super::super::host::ort_api())
                .GetExecutionProviderApi
                .unwrap())(c"nxrt".as_ptr(), 1, &mut api));
            let api = &*api.cast::<NxrtResourceApi>();
            let mut present = 0;
            check((api.context_has_resources)(
                (&context as *const HostKernelContext).cast(),
                &mut present,
            ));
            assert_eq!(present, 1);
            let graph =
                HostGraph::new(&onnx_runtime_ir::Graph::new(), Some(domain.clone()), None).unwrap();
            let mut graph_domain = ptr::null();
            check((api.graph_domain)(
                (&graph as *const HostGraph).cast(),
                &mut graph_domain,
            ));
            let mut retained_domain = ptr::null_mut();
            check((api.retain_domain)(graph_domain, &mut retained_domain));
            let mut domain_view = ptr::null();
            check((api.owned_domain_view)(retained_domain, &mut domain_view));
            let mut same = 0;
            check((api.same_domain)(graph_domain, domain_view, &mut same));
            assert_eq!(same, 1);
            let other = ResourceDomain::new(&manager);
            check((api.same_domain)(
                graph_domain,
                (&other as *const ResourceDomain).cast(),
                &mut same,
            ));
            assert_eq!(same, 0);
            drop(graph);

            assert_eq!(api.struct_size as usize, size_of::<NxrtResourceApi>());
            let slot = NxrtResourceSlot {
                struct_size: size_of::<NxrtResourceSlot>() as u32,
                binding: [9; 16],
                device_kind: 0,
                device_index: 0,
                custom_device_id: 0,
                resource_class: 3,
            };
            let mut borrowed = ptr::null();
            for _ in 0..32 {
                check((api.context_scope)(
                    (&context as *const HostKernelContext).cast(),
                    &slot,
                    &mut borrowed,
                ));
            }
            let mut retained = ptr::null_mut();
            check((api.retain_scope)(
                (&context as *const HostKernelContext).cast(),
                borrowed,
                &mut retained,
            ));
            assert_eq!(manager.snapshot().unwrap().external_capacities.len(), 1);
            drop(context);
            drop(resources);
            drop(source);
            drop(domain);
            check((api.release_domain)(retained_domain));
            assert_eq!(books.used(Tier::Host), 128);
            // Transfer the opaque owned handle; this host scope is Send+Sync.
            let retained = retained as usize;
            std::thread::spawn(move || {
                let retained = retained as *mut NxrtOwnedScope;
                let mut view = ptr::null();
                check((API.owned_scope_view)(retained, &mut view));
                let mut info = NxrtScopeInfo {
                    struct_size: size_of::<NxrtScopeInfo>() as u32,
                    identity: 0,
                    funded_bytes: 0,
                    native_handle: ptr::null_mut(),
                };
                check((API.scope_info)(view, &mut info));
                assert_eq!(info.identity, identity);
                assert_eq!(info.funded_bytes, 128);
                assert_eq!(*(info.native_handle.cast::<u8>()), 23);
                check((API.release_scope)(retained));
            })
            .join()
            .unwrap();
        }
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
    }
    #[test]
    fn negotiation_and_missing_envelopes_fail_with_cleared_outputs() {
        // SAFETY: null arguments deliberately exercise validation; all outputs
        // and contexts are otherwise live and writable.
        unsafe {
            let mut api = NonNull::<u8>::dangling()
                .as_ptr()
                .cast::<c_void>()
                .cast_const();
            let error = get_api(c"nxrt".as_ptr(), 99, &mut api);
            assert!(!error.is_null());
            assert!(api.is_null());
            super::super::host::release_status(error);
            let context = HostKernelContext::new(&[], &mut []).unwrap();
            let mut present = 77;
            check((API.context_has_resources)(
                (&context as *const HostKernelContext).cast(),
                &mut present,
            ));
            assert_eq!(present, 0);
            present = 77;
            let status = (API.context_has_resources)(ptr::null(), &mut present);
            assert!(!status.is_null());
            assert_eq!(present, 0);
            super::super::host::release_status(status);
            let status = (API.context_has_resources)(
                (&context as *const HostKernelContext).cast(),
                ptr::null_mut(),
            );
            assert!(!status.is_null());
            super::super::host::release_status(status);

            let slot = NxrtResourceSlot {
                struct_size: size_of::<NxrtResourceSlot>() as u32,
                binding: [9; 16],
                device_kind: 0,
                device_index: 0,
                custom_device_id: 0,
                resource_class: 3,
            };
            let mut scope = NonNull::<NxrtScope>::dangling().as_ptr().cast_const();
            let error = (API.context_scope)(
                (&context as *const HostKernelContext).cast(),
                &slot,
                &mut scope,
            );
            assert!(!error.is_null());
            assert!(scope.is_null());
            let error = super::super::host::check_status(
                std::path::Path::new("test"),
                "context_scope",
                error,
            )
            .unwrap_err()
            .to_string();
            assert!(
                error.contains("prepare the operation's resources"),
                "{error}"
            );
            for bad in [
                NxrtResourceSlot {
                    device_kind: 99,
                    ..slot
                },
                NxrtResourceSlot {
                    resource_class: 99,
                    ..slot
                },
                NxrtResourceSlot {
                    custom_device_id: 1,
                    ..slot
                },
            ] {
                let status = (API.context_scope)(
                    (&context as *const HostKernelContext).cast(),
                    &bad,
                    &mut scope,
                );
                assert!(!status.is_null());
                assert!(scope.is_null());
                super::super::host::release_status(status);
            }
            let short = 4u32;
            let error = (API.context_scope)(
                (&context as *const HostKernelContext).cast(),
                (&short as *const u32).cast(),
                &mut scope,
            );
            assert!(!error.is_null());
            assert!(scope.is_null());
            super::super::host::release_status(error);
            let mut info = NxrtScopeInfo {
                struct_size: size_of::<NxrtScopeInfo>() as u32,
                identity: 42,
                funded_bytes: 42,
                native_handle: NonNull::<u8>::dangling().as_ptr().cast(),
            };
            let error = (API.scope_info)(ptr::null(), &mut info);
            assert!(!error.is_null());
            assert_eq!(info.identity, 0);
            assert!(info.native_handle.is_null());
            super::super::host::release_status(error);
            check((API.release_scope)(ptr::null_mut()));
        }
    }

    #[test]
    fn discover_accepts_legacy_15_callback_v1_table_and_fails_closed_on_is_fixed() {
        #[repr(C)]
        struct LegacyV1Table {
            struct_size: u32,
            version: u32,
            graph_domain: unsafe extern "C" fn(
                *const ort::OrtGraph,
                *mut *const NxrtDomain,
            ) -> ort::OrtStatusPtr,
            retain_domain: unsafe extern "C" fn(
                *const NxrtDomain,
                *mut *mut NxrtOwnedDomain,
            ) -> ort::OrtStatusPtr,
            owned_domain_view: unsafe extern "C" fn(
                *const NxrtOwnedDomain,
                *mut *const NxrtDomain,
            ) -> ort::OrtStatusPtr,
            same_domain: unsafe extern "C" fn(
                *const NxrtDomain,
                *const NxrtDomain,
                *mut u32,
            ) -> ort::OrtStatusPtr,
            release_domain: unsafe extern "C" fn(*mut NxrtOwnedDomain) -> ort::OrtStatusPtr,
            context_scope: unsafe extern "C" fn(
                *const ort::OrtKernelContext,
                *const NxrtResourceSlot,
                *mut *const NxrtScope,
            ) -> ort::OrtStatusPtr,
            retain_scope: unsafe extern "C" fn(
                *const ort::OrtKernelContext,
                *const NxrtScope,
                *mut *mut NxrtOwnedScope,
            ) -> ort::OrtStatusPtr,
            owned_scope_view: unsafe extern "C" fn(
                *const NxrtOwnedScope,
                *mut *const NxrtScope,
            ) -> ort::OrtStatusPtr,
            scope_info:
                unsafe extern "C" fn(*const NxrtScope, *mut NxrtScopeInfo) -> ort::OrtStatusPtr,
            release_scope: unsafe extern "C" fn(*mut NxrtOwnedScope) -> ort::OrtStatusPtr,
            context_has_resources:
                unsafe extern "C" fn(*const ort::OrtKernelContext, *mut u32) -> ort::OrtStatusPtr,
            context_input_source_info: unsafe extern "C" fn(
                *const ort::OrtKernelContext,
                usize,
                *mut NxrtSourceInfo,
            ) -> ort::OrtStatusPtr,
            retain_context_input_source: unsafe extern "C" fn(
                *const ort::OrtKernelContext,
                usize,
                *mut *mut NxrtOwnedSource,
            ) -> ort::OrtStatusPtr,
            owned_source_info: unsafe extern "C" fn(
                *const NxrtOwnedSource,
                *mut NxrtSourceInfo,
            ) -> ort::OrtStatusPtr,
            release_source: unsafe extern "C" fn(*mut NxrtOwnedSource) -> ort::OrtStatusPtr,
        }
        assert_eq!(
            size_of::<LegacyV1Table>(),
            std::mem::offset_of!(NxrtResourceApi, context_input_is_fixed)
        );
        static LEGACY_TABLE: LegacyV1Table = LegacyV1Table {
            struct_size: size_of::<LegacyV1Table>() as u32,
            version: RESOURCE_API_VERSION,
            graph_domain,
            retain_domain,
            owned_domain_view,
            same_domain,
            release_domain,
            context_scope,
            retain_scope,
            owned_scope_view,
            scope_info,
            release_scope,
            context_has_resources,
            context_input_source_info,
            retain_context_input_source,
            owned_source_info,
            release_source,
        };
        unsafe extern "C" fn get_legacy_api(
            _: *const c_char,
            _: u32,
            out: *mut *const c_void,
        ) -> ort::OrtStatusPtr {
            unsafe { *out = (&LEGACY_TABLE as *const LegacyV1Table).cast() };
            ptr::null_mut()
        }
        unsafe extern "C" fn release_legacy_status(status: ort::OrtStatusPtr) {
            super::super::host::release_status(status);
        }
        let mut fake_ort: ort::OrtApi = unsafe { std::mem::zeroed() };
        fake_ort.GetExecutionProviderApi = Some(get_legacy_api);
        fake_ort.ReleaseStatus = Some(release_legacy_status);
        let context = HostKernelContext::new(&[], &mut []).unwrap();
        let raw = (&context as *const HostKernelContext).cast();
        let discovered = unsafe { ComputeInputSources::discover(&fake_ort, raw) }
            .expect("legacy 15-callback v1 table must be discovered without over-wide reference");
        assert!(!discovered.has_resources().unwrap());
        assert!(
            !discovered.is_fixed_input(0).unwrap(),
            "legacy 15-callback table must fail closed on is_fixed_input"
        );
    }

    #[test]
    fn provider_accessor_panic_is_status_and_oversized_output_preserves_tail() {
        let manager = ProcessMemoryManager::new().unwrap();
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            16,
            0,
        )));
        let authority = manager
            .register_authority(
                DeviceKey::HOST,
                "fault test model",
                Arc::new(()),
                books.clone(),
            )
            .unwrap();
        let domain = ResourceDomain::new(&manager);
        let source = domain
            .register_funding(authority, "fault native source")
            .unwrap();
        let scope = ResourceScope::new(Box::new(Native {
            bytes: vec![23; 16],
            grant: source.reserve(ResourceClass::StepWorkspace, 16).unwrap(),
            panic_handle: true,
        }))
        .unwrap();
        #[repr(C)]
        struct Extended {
            info: NxrtScopeInfo,
            tail: u64,
        }
        let mut output = Extended {
            info: NxrtScopeInfo {
                struct_size: size_of::<Extended>() as u32,
                identity: 42,
                funded_bytes: 42,
                native_handle: ptr::null_mut(),
            },
            tail: 0x1234abcd,
        };
        // SAFETY: the oversized output and scope are live. The mock deliberately
        // panics in an accessor; no invalid native address is ever dereferenced.
        unsafe {
            let status =
                (API.scope_info)((&scope as *const ResourceScope).cast(), &mut output.info);
            assert!(!status.is_null());
            let error = super::super::host::check_status(
                std::path::Path::new("test"),
                "scope_info",
                status,
            )
            .unwrap_err()
            .to_string();
            assert!(error.contains("scope_info panicked"), "{error}");
        }
        assert_eq!(output.info.identity, 0);
        assert!(output.info.native_handle.is_null());
        assert_eq!(output.tail, 0x1234abcd);
        assert_eq!(books.used(Tier::Host), 16);
        drop(scope);
        assert_eq!(books.used(Tier::Host), 0);
    }
}
