//! Optional native plugin allocator for dense external-memory tensor bindings.

use crate::{EpError, Result};
use onnx_runtime_ir::{DataType, checked_expected_bytes};
use std::ffi::{CString, c_char, c_void};
use std::path::Path;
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
pub type Release = unsafe extern "C" fn(*mut c_void);
type Get =
    unsafe extern "C" fn(u32, *const c_char, *mut SharedTensorApi, *mut c_char, usize) -> i32;

fn failure(operation: &str, code: i32, error: &[c_char]) -> EpError {
    let bytes: Vec<_> = error
        .iter()
        .take_while(|&&byte| byte != 0)
        .map(|&byte| byte as u8)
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
    _library: libloading::Library,
}

// SAFETY: the ABI allows its context to move between threads. Allocation is serialized.
unsafe impl Send for PluginSharedTensorAllocator {}
// SAFETY: callbacks on the allocator context are serialized and tensor releases use independent owners.
unsafe impl Sync for PluginSharedTensorAllocator {}

impl PluginSharedTensorAllocator {
    /// Discover the allocator for the same plugin registration used by the Session.
    ///
    /// # Safety
    /// The image and its dependency libraries must be trusted and implement this ABI.
    pub unsafe fn load(path: &Path, registration: Option<&str>) -> Result<Option<Arc<Self>>> {
        let registration = CString::new(registration.unwrap_or_default()).map_err(|_| {
            EpError::KernelFailed("shared tensor plugin registration contains a NUL byte".into())
        })?;
        // SAFETY: native code trust is required by the caller.
        let library = unsafe { libloading::Library::new(path) }.map_err(|error| {
            EpError::KernelFailed(format!(
                "load shared tensor plugin '{}': {error}",
                path.display()
            ))
        })?;
        // SAFETY: a trusted image exposes the versioned symbol with this signature.
        let Ok(get) = (unsafe { library.get::<Get>(b"nxrt_get_shared_tensor_allocator\0") }) else {
            return Ok(None);
        };
        let mut api = SharedTensorApi::default();
        let mut error = [0; 1024];
        // SAFETY: the registration and output slots are live until return.
        let status = unsafe {
            get(
                VERSION,
                registration.as_ptr(),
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
        Ok(Some(Arc::new(Self {
            context: Mutex::new(context),
            allocate,
            release_tensor,
            release_allocator,
            _library: library,
        })))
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

pub struct PluginSharedTensor {
    allocator: Arc<PluginSharedTensorAllocator>,
    owner: NonNull<c_void>,
    data: NonNull<c_void>,
    bytes: usize,
}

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
