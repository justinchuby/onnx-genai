//! Ownership of backend-allocated tensors for zero-copy external-memory bindings.

use std::collections::BTreeMap;
use std::ffi::{CStr, c_char, c_void};
use std::io::Error;
use std::path::Path;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use mldrift_sys::v5::NxrtDriftSharedTensor;
use onnx_runtime_ir::{DataType, checked_expected_bytes};

type Result<T> = std::result::Result<T, Error>;

fn invalid(message: impl Into<String>) -> Error {
    Error::new(std::io::ErrorKind::InvalidInput, message.into())
}

type Allocate =
    unsafe extern "C" fn(usize, *mut *mut c_void, *mut c_char, usize) -> *mut NxrtDriftSharedTensor;
type Release = unsafe extern "C" fn(*mut NxrtDriftSharedTensor);
type Transfers = unsafe extern "C" fn(*const NxrtDriftSharedTensor, *mut u64, *mut u64);

/// Loaded Drift backend with support for shared tensor allocations.
pub struct SharedBackend {
    allocate: Allocate,
    release: Release,
    transfers: Transfers,
    _api: super::drift::Api,
}

impl SharedBackend {
    /// Loads the shared-tensor ABI from the selected Drift backend library.
    ///
    /// # Safety
    /// The library must be trusted and implement the ML Drift backend ABI.
    pub unsafe fn load(path: &Path) -> Result<Arc<Self>> {
        // SAFETY: the caller vouches for the backend library and ABI.
        let library = unsafe { libloading::Library::new(path) }.map_err(|error| {
            invalid(format!("Load Drift backend '{}': {error}", path.display()))
        })?;
        let api = unsafe { super::drift::Api::query(Arc::new(library), path) }
            .map_err(|error| invalid(error.to_string()))?
            .ok_or_else(|| {
                invalid(format!(
                    "Drift backend '{}' lacks nxrt_drift_api_v5; rebuild the matching backend",
                    path.display()
                ))
            })?;
        Self::from_api(api, path)
    }

    fn from_api(api: super::drift::Api, path: &Path) -> Result<Arc<Self>> {
        let missing = |entry| {
            invalid(format!(
                "Drift backend '{}' omits {entry}; rebuild the matching backend",
                path.display()
            ))
        };
        let table = api.table();
        Ok(Arc::new(Self {
            allocate: table
                .allocate_shared_tensor
                .ok_or_else(|| missing("allocate_shared_tensor"))?,
            release: table
                .release_shared_tensor
                .ok_or_else(|| missing("release_shared_tensor"))?,
            transfers: table
                .shared_tensor_transfers
                .ok_or_else(|| missing("shared_tensor_transfers"))?,
            _api: api,
        }))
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
        self.allocate_bytes(shape, bytes)
    }

    fn allocate_bytes(self: &Arc<Self>, shape: Vec<usize>, bytes: usize) -> Result<SharedTensor> {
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
    handle: NonNull<NxrtDriftSharedTensor>,
    data: NonNull<f32>,
    bytes: usize,
    shape: Vec<usize>,
}

// SAFETY: the native backend returns exclusive storage valid until its owner is released.
unsafe impl onnx_runtime_ep_api::ExternalDeviceAllocation for SharedTensor {
    fn address(&self) -> NonNull<c_void> {
        self.data.cast()
    }

    fn byte_len(&self) -> usize {
        self.bytes
    }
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

fn ffi_status(
    error: *mut c_char,
    capacity: usize,
    call: impl FnOnce() -> std::result::Result<i32, String>,
) -> i32 {
    let detail = match std::panic::catch_unwind(std::panic::AssertUnwindSafe(call)) {
        Ok(Ok(status)) => return status,
        Ok(Err(detail)) => detail,
        Err(_) => "Drift shared tensor callback panicked".into(),
    };
    if !error.is_null() && capacity > 0 {
        let len = detail.len().min(capacity - 1);
        // SAFETY: callers of these exports supply a writable diagnostic buffer of capacity bytes.
        unsafe {
            std::ptr::copy_nonoverlapping(detail.as_ptr(), error.cast(), len);
            error.add(len).write(0);
        }
    }
    -1
}

/// # Safety
/// Registration and output pointers must satisfy the nxrt shared tensor allocator ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_get_shared_tensor_allocator(
    version: u32,
    registration: *const c_char,
    out: *mut onnx_runtime_ep_api::abi::shared_tensor::SharedTensorApi,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    use onnx_runtime_ep_api::abi::shared_tensor::{SharedTensorApi, VERSION};
    ffi_status(error, capacity, || {
        if version != VERSION || out.is_null() {
            return Err(format!(
                "Drift shared tensor allocator requires ABI version {VERSION} and an output slot"
            ));
        }
        let min_size = std::mem::size_of::<SharedTensorApi>() as u32;
        // SAFETY: caller initialized `out->struct_size` per NxrtSharedTensorApi contract.
        let caller_size = unsafe { (*out).struct_size };
        if caller_size < min_size {
            return Err(format!(
                "Drift shared tensor allocator requires struct_size >= {min_size}, got {caller_size}"
            ));
        }
        // SAFETY: registration is null or a live C string.
        let registration = unsafe { registration.as_ref().map(|_| CStr::from_ptr(registration)) };
        let (path, backend) = super::selected_backend(registration)?;
        if backend.name != "metal" {
            return Ok(1);
        }
        let allocator = SharedBackend::from_api(backend.primitive_api.clone(), &path)
            .map_err(|error| error.to_string())?;
        let api = SharedTensorApi {
            struct_size: min_size,
            version: VERSION,
            context: Box::into_raw(Box::new(allocator)).cast(),
            allocate: Some(allocate_shared),
            release_tensor: Some(release_tensor),
            release_allocator: Some(release_allocator),
            supports_dtype: Some(nxrt_shared_tensor_supports_dtype),
            is_host_accessible: Some(nxrt_shared_tensor_is_host_accessible),
        };
        // SAFETY: the caller supplies a writable output slot of at least `min_size` bytes.
        unsafe { out.write(api) };
        Ok(0)
    })
}

// Native scoped external bindings borrow caller-owned scratch. Ordinary
// outputs, including ORT-owned buffers, never acquire this permission.
static SHARED_SCRATCH: Mutex<BTreeMap<usize, usize>> = Mutex::new(BTreeMap::new());

pub(crate) fn is_scratch_output(output: &mut onnx_runtime_ep_api::TensorMut<'_>) -> bool {
    let scratch = SHARED_SCRATCH
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    scratch.get(&(output.data_ptr_mut::<u8>() as usize)) == Some(&output.byte_size())
}

pub(crate) fn scratch_outputs(outputs: &mut [onnx_runtime_ep_api::TensorMut<'_>]) -> Vec<bool> {
    let scratch = SHARED_SCRATCH
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    outputs
        .iter_mut()
        .map(|output| {
            scratch.get(&(output.data_ptr_mut::<u8>() as usize)) == Some(&output.byte_size())
        })
        .collect()
}

pub(crate) struct SharedScratch(SharedTensor);

impl SharedScratch {
    pub(crate) fn new(tensor: SharedTensor) -> Self {
        let mut scratch = SHARED_SCRATCH
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        scratch.insert(tensor.as_ptr() as usize, tensor.bytes);
        Self(tensor)
    }
}

impl Drop for SharedScratch {
    fn drop(&mut self) {
        let mut scratch = SHARED_SCRATCH
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        scratch.remove(&(self.0.as_ptr() as usize));
    }
}

fn shared_element_size(dtype: i32) -> Option<usize> {
    match dtype {
        dtype if dtype == DataType::Float32.to_onnx() => Some(size_of::<f32>()),
        dtype if dtype == DataType::Float16.to_onnx() => Some(size_of::<u16>()),
        dtype if dtype == DataType::Float8E4M3FN.to_onnx() => Some(size_of::<u8>()),
        _ => None,
    }
}

/// Queries the storage types accepted by a discovered Drift Metal allocator.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_shared_tensor_supports_dtype(context: *mut c_void, dtype: i32) -> i32 {
    i32::from(!context.is_null() && shared_element_size(dtype).is_some())
}

/// Reports that Drift Metal shared tensors use CPU-accessible unified memory.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_shared_tensor_is_host_accessible(context: *mut c_void) -> i32 {
    i32::from(!context.is_null())
}

unsafe extern "C" fn allocate_shared(
    context: *mut c_void,
    dtype: i32,
    bytes: usize,
    owner: *mut *mut c_void,
    data: *mut *mut c_void,
    error: *mut c_char,
    capacity: usize,
) -> i32 {
    ffi_status(error, capacity, || {
        let width = shared_element_size(dtype)
            .filter(|width| bytes != 0 && bytes.is_multiple_of(*width))
            .ok_or_else(|| format!(
                "Drift Metal shared tensors require nonempty dense FP32 or FP16 storage, got ONNX dtype {dtype} and {bytes} bytes"
            ))?;
        if context.is_null() || owner.is_null() || data.is_null() {
            return Err(
                "Drift shared tensor allocation requires a context and both output slots".into(),
            );
        }
        // SAFETY: context is the live allocator owner transferred during discovery.
        let allocator = unsafe { &*context.cast::<Arc<SharedBackend>>() };
        let tensor = allocator
            .allocate_bytes(vec![bytes / width], bytes)
            .map_err(|error| error.to_string())?;
        let address = tensor.as_ptr().cast();
        // SAFETY: the ABI caller supplies these writable output slots.
        unsafe {
            owner.write(Box::into_raw(Box::new(SharedScratch::new(tensor))).cast());
            data.write(address);
        }
        Ok(0)
    })
}

unsafe extern "C" fn release_tensor(owner: *mut c_void) {
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: the caller releases the unique owner of a successful allocation exactly once.
        unsafe { drop(Box::from_raw(owner.cast::<SharedScratch>())) };
    });
}

unsafe extern "C" fn release_allocator(owner: *mut c_void) {
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: the caller releases the unique allocator context exactly once.
        unsafe { drop(Box::from_raw(owner.cast::<Arc<SharedBackend>>())) };
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_accessible_query_checks_live_context() {
        let mut dummy = 0u8;
        assert_eq!(
            nxrt_shared_tensor_is_host_accessible(std::ptr::null_mut()),
            0
        );
        assert_eq!(
            nxrt_shared_tensor_is_host_accessible((&mut dummy as *mut u8).cast()),
            1
        );
    }

    #[test]
    #[ignore = "requires the primitive Drift Metal backend"]
    fn metal_shared_allocator_advertises_and_allocates_fp16() -> Result<()> {
        let path = std::env::var_os(crate::BACKEND_PATH)
            .ok_or_else(|| invalid("configure the Metal backend for this test"))?;
        // SAFETY: the test runs with the configured, trusted Metal backend.
        let allocator = unsafe { SharedBackend::load(Path::new(&path)) }?;
        let context = std::ptr::from_ref(&allocator).cast_mut().cast();
        let dtype = DataType::Float16.to_onnx();
        assert_eq!(nxrt_shared_tensor_supports_dtype(context, dtype), 1);
        assert_eq!(
            nxrt_shared_tensor_supports_dtype(context, DataType::Int64.to_onnx()),
            0
        );
        let mut owner = std::ptr::null_mut();
        let mut data = std::ptr::null_mut();
        let mut error = [0; 1024];
        // SAFETY: all ABI pointers refer to live storage for the call.
        let status = unsafe {
            allocate_shared(
                context,
                dtype,
                6,
                &mut owner,
                &mut data,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        assert_eq!(status, 0);
        assert!(!owner.is_null() && !data.is_null());
        // SAFETY: the successful call transferred exactly one owner.
        let owner = unsafe { Box::from_raw(owner.cast::<SharedScratch>()) };
        assert_eq!(owner.0.byte_len(), 6);
        assert_eq!(owner.0.as_ptr().cast::<c_void>(), data);
        Ok(())
    }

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
