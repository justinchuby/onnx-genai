//! Optional native plugin allocator for dense external-memory tensor bindings.

use crate::{EpError, Result};
use onnx_runtime_ir::{DataType, checked_expected_bytes};
use std::ffi::{CStr, c_char, c_void};
use std::ptr::{self, NonNull};
use std::sync::{Arc, Mutex};

pub const VERSION: u32 = 1;

#[repr(C)]
#[derive(Default)]
pub struct SharedTensorApi {
    pub context: *mut c_void,
    pub allocate: Option<Allocate>,
    pub release_tensor: Option<Release>,
    pub release_allocator: Option<Release>,
}

pub type Allocate = unsafe extern "C" fn(
    *mut c_void,
    i32,
    usize,
    *mut *mut c_void,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> i32;
type SupportsDtype = unsafe extern "C" fn(*mut c_void, i32) -> i32;
type IsHostAccessible = unsafe extern "C" fn(*mut c_void) -> i32;
pub type Release = unsafe extern "C" fn(*mut c_void);
type Get =
    unsafe extern "C" fn(u32, *const c_char, *mut SharedTensorApi, *mut c_char, usize) -> i32;

fn failure(operation: &str, code: i32, error: &[c_char]) -> EpError {
    let bytes: Vec<_> = error
        .iter()
        .take_while(|&&byte| byte != 0)
        .map(|&byte| byte.to_ne_bytes()[0])
        .collect();
    EpError::KernelFailed(format!(
        "shared tensor {operation} returned status {code}: {}",
        String::from_utf8_lossy(&bytes)
    ))
}

/// Retains a plugin allocator and its loaded code while tensors remain live.
pub struct PluginSharedTensorAllocator {
    context: Mutex<NonNull<c_void>>,
    allocate: Allocate,
    release_tensor: Release,
    release_allocator: Release,
    supports_float16: bool,
    supports_float8_e4m3fn: bool,
    host_accessible: bool,
    _image: Arc<super::code::NativeCodeImage>,
}

// SAFETY: the ABI allows its context to move between threads. Allocation is serialized.
unsafe impl Send for PluginSharedTensorAllocator {}
// SAFETY: callbacks on the allocator context are serialized and tensor releases use independent owners.
unsafe impl Sync for PluginSharedTensorAllocator {}

impl PluginSharedTensorAllocator {
    pub(super) fn from_image(
        image: &Arc<super::code::NativeCodeImage>,
        registration: Option<&CStr>,
    ) -> Result<Option<Arc<Self>>> {
        // SAFETY: a configured plugin image exposes the versioned symbol with this signature.
        let Ok(get) = (unsafe {
            image
                .library()
                .get::<Get>(b"nxrt_get_shared_tensor_allocator\0")
        }) else {
            return Ok(None);
        };
        let mut api = SharedTensorApi::default();
        let mut error = [0; 1024];
        // SAFETY: the registration and output slots are live until return.
        let status = unsafe {
            get(
                VERSION,
                registration.unwrap_or(c"").as_ptr(),
                &mut api,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        match status {
            1 => return Ok(None),
            0 => {}
            _ => return Err(failure("capability discovery", status, &error)),
        }
        let (Some(context), Some(allocate), Some(release_tensor), Some(release_allocator)) = (
            NonNull::new(api.context),
            api.allocate,
            api.release_tensor,
            api.release_allocator,
        ) else {
            if let (Some(context), Some(release)) =
                (NonNull::new(api.context), api.release_allocator)
            {
                // SAFETY: the successful call transferred this context.
                unsafe { release(context.as_ptr()) };
            }
            return Err(EpError::KernelFailed("shared tensor plugin returned an incomplete allocator; install a matching plugin build".into()));
        };
        // SAFETY: the optional callback takes the live, discovered allocator
        // context. No allocations can race with capability discovery.
        let (supports_float16, supports_float8_e4m3fn) = unsafe {
            match image
                .library()
                .get::<SupportsDtype>(b"nxrt_shared_tensor_supports_dtype\0")
            {
                Ok(supports) => (
                    supports(context.as_ptr(), DataType::Float16.to_onnx()) == 1,
                    supports(context.as_ptr(), DataType::Float8E4M3FN.to_onnx()) == 1,
                ),
                Err(_) => (false, false),
            }
        };
        // SAFETY: same live allocator context; absence defaults conservatively to device-only.
        let host_accessible = unsafe {
            match image
                .library()
                .get::<IsHostAccessible>(b"nxrt_shared_tensor_is_host_accessible\0")
            {
                Ok(query) => query(context.as_ptr()) == 1,
                Err(_) => false,
            }
        };
        Ok(Some(Arc::new(Self {
            context: Mutex::new(context),
            allocate,
            release_tensor,
            release_allocator,
            supports_float16,
            supports_float8_e4m3fn,
            host_accessible,
            _image: Arc::clone(image),
        })))
    }

    /// Returns `true` when the plugin explicitly certified that allocated
    /// pointers are CPU-accessible Host memory safe for direct Host reads/writes.
    pub fn is_host_accessible(&self) -> bool {
        self.host_accessible
    }

    pub fn supports_dtype(&self, dtype: DataType) -> bool {
        dtype == DataType::Float32
            || (dtype == DataType::Float16 && self.supports_float16)
            || (dtype == DataType::Float8E4M3FN && self.supports_float8_e4m3fn)
    }

    pub fn allocate(
        self: &Arc<Self>,
        dtype: DataType,
        shape: &[usize],
    ) -> Result<PluginSharedTensor> {
        let bytes = checked_expected_bytes(dtype, shape)
            .filter(|&bytes| bytes != 0)
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "invalid shared tensor size for {dtype:?} {shape:?}"
                ))
            })?;
        let mut owner = ptr::null_mut();
        let mut data = ptr::null_mut();
        let mut error = [0; 1024];
        let context = self
            .context
            .lock()
            .unwrap_or_else(|poison| poison.into_inner());
        // SAFETY: the allocator context and output slots are live, with exclusive context access.
        let status = unsafe {
            (self.allocate)(
                context.as_ptr(),
                dtype.to_onnx(),
                bytes,
                &mut owner,
                &mut data,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(failure("allocation", status, &error));
        }
        let Some(owner) = NonNull::new(owner) else {
            return Err(EpError::KernelFailed(
                "shared tensor plugin returned no allocation owner".into(),
            ));
        };
        let Some(data) = NonNull::new(data) else {
            // SAFETY: allocation succeeded and transferred the owner.
            unsafe { (self.release_tensor)(owner.as_ptr()) };
            return Err(EpError::KernelFailed(
                "shared tensor plugin returned no binding address".into(),
            ));
        };
        Ok(PluginSharedTensor {
            allocator: Arc::clone(self),
            owner,
            data,
            bytes,
        })
    }
}

impl Drop for PluginSharedTensorAllocator {
    fn drop(&mut self) {
        let context = self
            .context
            .get_mut()
            .unwrap_or_else(|poison| poison.into_inner());
        // SAFETY: the last reference owns the context; the library remains loaded.
        unsafe { (self.release_allocator)(context.as_ptr()) };
    }
}

/// A uniquely owned scratch allocation. An external output binding may
/// overwrite it before returning an execution error; commit it only on success.
pub struct PluginSharedTensor {
    allocator: Arc<PluginSharedTensorAllocator>,
    owner: NonNull<c_void>,
    data: NonNull<c_void>,
    bytes: usize,
}

// SAFETY: the owner may travel with its allocator, which is thread-safe.
// Writes require an exclusive loan and completion before subsequent reads.
unsafe impl Send for PluginSharedTensor {}
unsafe impl Sync for PluginSharedTensor {}

// SAFETY: each ABI allocation has a distinct owner and a stable address until release.
unsafe impl crate::ExternalDeviceAllocation for PluginSharedTensor {
    fn address(&self) -> NonNull<c_void> {
        self.data
    }

    fn byte_len(&self) -> usize {
        self.bytes
    }
}

impl Drop for PluginSharedTensor {
    fn drop(&mut self) {
        // SAFETY: this is the unique owner returned by allocate.
        unsafe { (self.allocator.release_tensor)(self.owner.as_ptr()) };
    }
}
