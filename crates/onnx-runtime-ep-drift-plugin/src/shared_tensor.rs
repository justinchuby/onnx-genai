//! Ownership of backend-allocated tensors for zero-copy external-memory bindings.

use std::ffi::{CStr, c_char, c_void};
use std::io::Error;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::Arc;

use onnx_runtime_ir::{DataType, checked_expected_bytes};

type Result<T> = std::result::Result<T, Error>;

fn invalid(message: impl Into<String>) -> Error {
    Error::new(std::io::ErrorKind::InvalidInput, message.into())
}

type Allocate = unsafe extern "C" fn(usize, *mut *mut c_void, *mut c_char, usize) -> *mut c_void;
type Release = unsafe extern "C" fn(*mut c_void);
type Transfers = unsafe extern "C" fn(*const c_void, *mut u64, *mut u64);

/// Loaded Drift backend with support for shared tensor allocations.
pub struct SharedBackend {
    allocate: Allocate,
    release: Release,
    transfers: Transfers,
    _library: libloading::Library,
}

impl SharedBackend {
    /// Loads the shared-tensor ABI from the selected Drift backend library.
    ///
    /// # Safety
    /// The library must be trusted and implement the ML Drift backend ABI.
    pub unsafe fn load(path: &Path) -> Result<Arc<Self>> {
        // SAFETY: the backend path is explicitly chosen for this trusted native EP.
        unsafe {
            let library = libloading::Library::new(path).map_err(|error| {
                invalid(format!(
                    "Load Drift shared tensor backend '{}': {error}",
                    path.display()
                ))
            })?;
            let symbol_error = |error| {
                invalid(format!(
                    "Drift backend '{}' does not expose the shared tensor ABI: {error}",
                    path.display()
                ))
            };
            Ok(Arc::new(Self {
                allocate: *library
                    .get(b"nxrt_drift_allocate_shared_tensor")
                    .map_err(symbol_error)?,
                release: *library
                    .get(b"nxrt_drift_release_shared_tensor")
                    .map_err(symbol_error)?,
                transfers: *library
                    .get(b"nxrt_drift_shared_tensor_transfers")
                    .map_err(symbol_error)?,
                _library: library,
            }))
        }
    }

    /// Allocates a nonempty, dense FP32 shared tensor.
    pub fn allocate(self: &Arc<Self>, shape: Vec<usize>) -> Result<SharedTensor> {
        let bytes = checked_expected_bytes(DataType::Float32, &shape)
            .filter(|&bytes| bytes > 0)
            .ok_or_else(|| {
                invalid(format!(
                    "Metal shared cache cannot allocate FP32 shape {shape:?}"
                ))
            })?;
        let mut data = std::ptr::null_mut();
        let mut error = [0; 1024];
        // SAFETY: the backend writes only through the live output slots.
        let handle = unsafe { (self.allocate)(bytes, &mut data, error.as_mut_ptr(), error.len()) };
        let Some(handle) = NonNull::new(handle) else {
            // SAFETY: the native diagnostic preserves NUL termination.
            let detail = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
            return Err(invalid(format!(
                "Allocate Metal shared cache for shape {shape:?}: {detail}"
            )));
        };
        let Some(data) = NonNull::new(data.cast::<f32>()).filter(|data| data.as_ptr().is_aligned())
        else {
            // SAFETY: ownership of the successful handle has not been transferred.
            unsafe { (self.release)(handle.as_ptr()) };
            return Err(invalid(
                "Metal shared cache allocator returned no aligned tensor address",
            ));
        };
        Ok(SharedTensor {
            backend: Arc::clone(self),
            handle,
            data,
            bytes,
            shape,
        })
    }
}

/// Owns a shared tensor and keeps its backend loaded until release.
pub struct SharedTensor {
    backend: Arc<SharedBackend>,
    handle: NonNull<c_void>,
    data: NonNull<f32>,
    bytes: usize,
    shape: Vec<usize>,
}

impl Drop for SharedTensor {
    fn drop(&mut self) {
        // SAFETY: raw binding users must finish execution before releasing the owner.
        unsafe { (self.backend.release)(self.handle.as_ptr()) };
    }
}

impl SharedTensor {
    /// Returns the number of GPU reads and writes recorded by the backend.
    pub fn transfers(&self) -> (u64, u64) {
        let (mut read, mut written) = (0, 0);
        // SAFETY: the handle and output slots are live until this returns.
        unsafe { (self.backend.transfers)(self.handle.as_ptr(), &mut read, &mut written) };
        (read, written)
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn byte_len(&self) -> usize {
        self.bytes
    }

    /// Returns the address for a read-only binding through an external-memory ABI.
    pub fn as_ptr(&self) -> *mut f32 {
        self.data.as_ptr()
    }

    /// Returns the address for a writable binding. The caller must keep this
    /// allocation alive and exclusive until the GPU has finished writing.
    pub fn as_mut_ptr(&mut self) -> *mut f32 {
        self.data.as_ptr()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_backend_library_names_the_configured_path() {
        let directory = std::env::temp_dir();
        let path = directory.join("nxrt-nonexistent-drift-shared-backend");
        // SAFETY: the test supplies a nonexistent path without loading native code.
        let Err(error) = (unsafe { SharedBackend::load(&path) }) else {
            panic!("unexpected Drift library at {}", path.display());
        };
        assert!(error.to_string().contains(&path.display().to_string()));
    }
}
