//! Explicit ORT reference views over backend-neutral workflow storage.
use crate::{MemoryInfo, OrtError, Result};
#[cfg(feature = "cuda")]
use nxrt_cuda_memory::cudart;
#[cfg(test)]
use nxrt_model_io::value::tensor_elements;
use nxrt_model_io::{DataType, ForeignTensorStorage, ModelIoError, Value};
#[cfg(test)]
use std::borrow::Cow;
use std::ptr::NonNull;
#[cfg(test)]
use std::sync::Arc;
struct OrtValueHandle {
    ptr: NonNull<nxrt_ort_sys::OrtValue>,
    api: &'static nxrt_ort_sys::OrtApi,
}
impl OrtValueHandle {
    fn new(ptr: NonNull<nxrt_ort_sys::OrtValue>) -> Result<Self> {
        let api = crate::error::api()?;
        api.ReleaseValue
            .ok_or(OrtError::ApiUnavailable("ReleaseValue"))?;
        Ok(Self { ptr, api })
    }
}
impl Drop for OrtValueHandle {
    fn drop(&mut self) {
        if let Some(release) = self.api.ReleaseValue {
            unsafe { release(self.ptr.as_ptr()) };
        }
    }
}
fn neutral_error(error: OrtError) -> ModelIoError {
    ModelIoError::BackendExecution {
        backend: "ORT",
        operation: "access explicit reference tensor".into(),
        source: Box::new(error),
    }
}
impl ForeignTensorStorage for OrtValueHandle {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn data_ptr(&self) -> nxrt_model_io::Result<*mut std::ffi::c_void> {
        tensor_data_ptr(self.ptr.as_ptr()).map_err(neutral_error)
    }
    fn is_host_resident(&self) -> nxrt_model_io::Result<bool> {
        ort_host_resident(self.ptr.as_ptr()).map_err(neutral_error)
    }
    fn device_id(&self) -> nxrt_model_io::Result<i32> {
        ort_device_id(self.ptr.as_ptr()).map_err(neutral_error)
    }
    fn cuda_device_id(&self) -> nxrt_model_io::Result<Option<i32>> {
        ort_cuda_device_id(self.ptr.as_ptr()).map_err(neutral_error)
    }
}

#[cfg(feature = "cuda")]
pub(crate) trait CaptureValueExt {
    fn write_i64_prefix_device(&self, data: &[i64], device_id: i32) -> Result<()>;
    fn fill_i64_range_device(
        &self,
        start: usize,
        count: usize,
        value: i64,
        device_id: i32,
    ) -> Result<()>;
}

#[cfg(feature = "cuda")]
impl CaptureValueExt for Value {
    fn write_i64_prefix_device(&self, data: &[i64], device_id: i32) -> Result<()> {
        let dst =
            capture_i64_destination(self, 0, data.len(), device_id, "write_i64_prefix_device")?;
        if let Some(dst) = dst {
            write_captured_i64(dst, data, device_id)?;
        }
        Ok(())
    }

    fn fill_i64_range_device(
        &self,
        start: usize,
        count: usize,
        value: i64,
        device_id: i32,
    ) -> Result<()> {
        let dst = capture_i64_destination(self, start, count, device_id, "fill_i64_range_device")?;
        if let Some(dst) = dst {
            write_captured_i64(dst, &vec![value; count], device_id)?;
        }
        Ok(())
    }
}

#[cfg(feature = "cuda")]
fn capture_i64_destination(
    tensor: &Value,
    start: usize,
    count: usize,
    device_id: i32,
    operation: &str,
) -> Result<Option<usize>> {
    if tensor.dtype() != DataType::Int64 {
        return Err(OrtError::InvalidArgument(format!(
            "{operation} requires an Int64 tensor, got {:?}",
            tensor.dtype()
        )));
    }
    let end = start
        .checked_add(count)
        .ok_or_else(|| OrtError::InvalidArgument(format!("{operation} range overflows usize")))?;
    if end > tensor.numel() {
        return Err(OrtError::InvalidArgument(format!(
            "{operation} end {end} exceeds tensor capacity {}",
            tensor.numel()
        )));
    }
    if count == 0 {
        return Ok(None);
    }
    if tensor.cuda_device_id()? != Some(device_id) {
        return Err(OrtError::InvalidArgument(format!(
            "{operation} requires a device-resident tensor on CUDA device {device_id}; \
             use the captured session's device input"
        )));
    }
    let base = tensor.data_ptr_addr()?;
    let dst = start
        .checked_mul(std::mem::size_of::<i64>())
        .and_then(|offset| base.checked_add(offset))
        .ok_or_else(|| {
            OrtError::InvalidArgument(format!("{operation} byte offset overflows usize"))
        })?;
    Ok(Some(dst))
}

#[cfg(feature = "cuda")]
fn write_captured_i64(dst: usize, data: &[i64], device_id: i32) -> Result<()> {
    // SAFETY: this borrows the initialized bytes of `data` for the copy.
    let src = unsafe {
        std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
    };
    let _guard = cudart::DeviceGuard::set(device_id)?;
    // SAFETY: `capture_i64_destination` checked dtype, residency, and extent.
    // CaptureState retains the destination and fences before ORT replays.
    unsafe { cudart::memcpy_host_to_device(dst, src)? };
    Ok(())
}

#[cfg(all(test, feature = "cuda"))]
mod capture_input_tests {
    use super::*;

    #[test]
    fn capture_i64_update_rejects_host_and_out_of_bounds_writes_before_cuda() {
        let value = Value::from_slice_i64(&[10, 20], &[2]).unwrap();
        let wrong_device = value.write_i64_prefix_device(&[1], 0).unwrap_err();
        assert!(wrong_device.to_string().contains("device-resident tensor"));
        let outside = value.fill_i64_range_device(1, 2, 1, 0).unwrap_err();
        assert!(outside.to_string().contains("exceeds tensor capacity"));
        value.fill_i64_range_device(2, 0, 1, 0).unwrap();
        assert_eq!(value.to_vec_i64().unwrap(), [10, 20]);
    }
}

pub trait OrtValueExt: Sized {
    fn as_ptr(&self) -> Result<*const nxrt_ort_sys::OrtValue>;
    fn raw_ptr_addr(&self) -> Result<usize> {
        Ok(self.as_ptr()? as usize)
    }
    /// Take ownership of a tensor value returned by the selected ORT API.
    ///
    /// # Safety
    /// `ptr` must be non-null and point to a live tensor `OrtValue` created by
    /// the currently selected ORT API, whose `ReleaseValue` callback can release
    /// it. The caller transfers sole release ownership and must not release the
    /// handle after this call, including when validation returns an error. Any
    /// external storage borrowed by the ORT tensor must remain valid for the
    /// returned value and all of its aliases; transferring the handle does not
    /// transfer ownership of memory that ORT itself does not own.
    unsafe fn from_raw(ptr: *mut nxrt_ort_sys::OrtValue) -> Result<Self>;
    fn empty_in(shape: &[i64], dtype: DataType, allocator: &crate::Allocator<'_>) -> Result<Self>;
}
impl OrtValueExt for Value {
    fn as_ptr(&self) -> Result<*const nxrt_ort_sys::OrtValue> {
        if let Some(storage) = self.foreign_storage() {
            let handle=storage.as_any().downcast_ref::<OrtValueHandle>().ok_or_else(||OrtError::InvalidArgument("tensor is owned by another backend; use that backend's explicit conversion before ORT reference execution".into()))?;
            return Ok(handle.ptr.as_ptr());
        }
        self.with_reference_view(
            || {
                let data = self.data_ptr_addr()? as *mut std::ffi::c_void;
                let bytes = self
                    .numel()
                    .checked_mul(self.dtype().byte_size())
                    .ok_or_else(|| {
                        ModelIoError::InvalidArgument(
                            "reference tensor byte extent overflows".into(),
                        )
                    })?;
                let ptr = if let Some(owner) = self.alias_owner() {
                    create_tensor_with_data_at(
                        reference_memory_info(owner).map_err(neutral_error)?,
                        data,
                        bytes,
                        self.shape(),
                        self.dtype(),
                    )
                } else if let Some(placement) = self.placement() {
                    create_tensor_with_data_in(
                        data,
                        bytes,
                        self.shape(),
                        self.dtype(),
                        &MemoryInfo::from_placement(placement),
                    )
                } else {
                    create_tensor_with_data(data, bytes, self.shape(), self.dtype())
                };
                OrtValueHandle::new(ptr.map_err(neutral_error)?).map_err(neutral_error)
            },
            |handle: &OrtValueHandle| handle.ptr.as_ptr().cast_const(),
        )
        .map_err(Into::into)
    }
    unsafe fn from_raw(ptr: *mut nxrt_ort_sys::OrtValue) -> Result<Self> {
        let handle = OrtValueHandle::new(NonNull::new(ptr).ok_or(OrtError::NullPointer)?)?;
        let (shape, dtype) = tensor_shape_and_type(handle.ptr.as_ptr())?;
        unsafe { Value::from_foreign_storage(shape, dtype, Box::new(handle)) }.map_err(Into::into)
    }
    fn empty_in(shape: &[i64], dtype: DataType, allocator: &crate::Allocator<'_>) -> Result<Self> {
        if shape.iter().any(|&d| d < 0) {
            return Err(OrtError::InvalidArgument(format!(
                "negative tensor extent {shape:?}"
            )));
        }
        let _access = allocator.enter("allocate tensor")?;
        let mut ptr = std::ptr::null_mut();
        let api = crate::error::api()?;
        let create = api
            .CreateTensorAsOrtValue
            .ok_or(OrtError::ApiUnavailable("CreateTensorAsOrtValue"))?;
        // SAFETY: `shape` points to `shape.len()` i64 dimensions, `ptr` is a
        // valid out-parameter, and `allocator` remains valid for the call.
        crate::error::check_status(unsafe {
            create(
                allocator.as_ptr(),
                shape.as_ptr(),
                shape.len(),
                dtype.to_onnx() as _,
                &mut ptr,
            )
        })?;
        // Preserve the actual allocation and its matching ORT release owner.
        unsafe { Self::from_raw(ptr) }
    }
}
fn reference_memory_info(value: &Value) -> Result<*const nxrt_ort_sys::OrtMemoryInfo> {
    let mut root = value;
    while let Some(owner) = root.alias_owner() {
        root = owner;
    }
    tensor_memory_info(root.as_ptr()?)
}
fn ort_host_resident(value: *const nxrt_ort_sys::OrtValue) -> Result<bool> {
    let api = crate::error::api()?;
    let get_memory_info = api
        .GetTensorMemoryInfo
        .ok_or(OrtError::ApiUnavailable("GetTensorMemoryInfo"))?;
    let get_device_type = api
        .MemoryInfoGetDeviceType
        .ok_or(OrtError::ApiUnavailable("MemoryInfoGetDeviceType"))?;
    let get_name = api
        .MemoryInfoGetName
        .ok_or(OrtError::ApiUnavailable("MemoryInfoGetName"))?;
    let mut memory_info = std::ptr::null();
    // SAFETY: `self.ptr` is a valid tensor OrtValue. ORT owns the returned
    // OrtMemoryInfo for the lifetime of the value, so it must not be freed.
    crate::error::check_status(unsafe { get_memory_info(value, &mut memory_info) })?;
    if memory_info.is_null() {
        return Err(OrtError::NullPointer);
    }
    let mut device_type = nxrt_ort_sys::OrtMemoryInfoDeviceType_CPU;
    // SAFETY: `memory_info` is the non-null table ORT just returned, and
    // `device_type` is a valid out-parameter for the duration of the call.
    unsafe { get_device_type(memory_info, &mut device_type) };
    if device_type != nxrt_ort_sys::OrtMemoryInfoDeviceType_CPU {
        return Ok(false);
    }
    let mut name = std::ptr::null();
    // SAFETY: `memory_info` is valid and `name` is a live out-parameter.
    crate::error::check_status(unsafe { get_name(memory_info, &mut name) })?;
    if name.is_null() {
        return Err(OrtError::NullPointer);
    }
    // `CreateMemoryInfo`, used by the built-in CUDA allocator, does not
    // encode an OrtDevice type and ORT reports CPU here despite returning
    // a device pointer. The allocator name remains authoritative.
    let name = unsafe { std::ffi::CStr::from_ptr(name) }.to_string_lossy();
    Ok(!matches!(name.as_ref(), "Cuda" | "DML" | "WebGPU_Buffer"))
}
fn ort_device_id(value: *const nxrt_ort_sys::OrtValue) -> Result<i32> {
    let api = crate::error::api()?;
    let get_memory_info = api
        .GetTensorMemoryInfo
        .ok_or(OrtError::ApiUnavailable("GetTensorMemoryInfo"))?;
    let get_device_id = api
        .MemoryInfoGetId
        .ok_or(OrtError::ApiUnavailable("MemoryInfoGetId"))?;
    let mut memory_info = std::ptr::null();
    // SAFETY: `self.ptr` is a valid tensor OrtValue. ORT owns the returned
    // OrtMemoryInfo for the lifetime of the value.
    crate::error::check_status(unsafe { get_memory_info(value, &mut memory_info) })?;
    if memory_info.is_null() {
        return Err(OrtError::NullPointer);
    }
    let mut device_id = 0;
    // SAFETY: `memory_info` is valid and `device_id` is a live out-parameter.
    crate::error::check_status(unsafe { get_device_id(memory_info, &mut device_id) })?;
    Ok(device_id)
}

fn ort_cuda_device_id(value: *const nxrt_ort_sys::OrtValue) -> Result<Option<i32>> {
    let memory_info = tensor_memory_info(value)?;
    let api = crate::error::api()?;
    let get_name = api
        .MemoryInfoGetName
        .ok_or(OrtError::ApiUnavailable("MemoryInfoGetName"))?;
    let mut name = std::ptr::null();
    // SAFETY: ORT's memory descriptor is owned by the live tensor and `name`
    // is a writable out-parameter.
    crate::error::check_status(unsafe { get_name(memory_info, &mut name) })?;
    if name.is_null() {
        return Err(OrtError::NullPointer);
    }
    // SAFETY: ORT owns the string for the lifetime of the memory descriptor.
    if unsafe { std::ffi::CStr::from_ptr(name) }.to_bytes() == b"Cuda" {
        ort_device_id(value).map(Some)
    } else {
        Ok(None)
    }
}
fn create_tensor_with_data(
    data: *mut std::ffi::c_void,
    bytes: usize,
    shape: &[i64],
    dtype: DataType,
) -> Result<NonNull<nxrt_ort_sys::OrtValue>> {
    let memory_info = MemoryInfo::cpu()?;
    create_tensor_with_data_in(data, bytes, shape, dtype, &memory_info)
}

fn create_tensor_with_data_in(
    data: *mut std::ffi::c_void,
    bytes: usize,
    shape: &[i64],
    dtype: DataType,
    memory_info: &MemoryInfo,
) -> Result<NonNull<nxrt_ort_sys::OrtValue>> {
    create_tensor_with_data_at(memory_info.resolve()?.as_ptr(), data, bytes, shape, dtype)
}

fn create_tensor_with_data_at(
    memory_info: *const nxrt_ort_sys::OrtMemoryInfo,
    data: *mut std::ffi::c_void,
    bytes: usize,
    shape: &[i64],
    dtype: DataType,
) -> Result<NonNull<nxrt_ort_sys::OrtValue>> {
    let mut ptr = std::ptr::null_mut();
    let api = crate::error::api()?;
    let create = api
        .CreateTensorWithDataAsOrtValue
        .ok_or(OrtError::ApiUnavailable("CreateTensorWithDataAsOrtValue"))?;
    // SAFETY: `data` is valid for `bytes` for at least the lifetime of the
    // OrtValue -- owned by `Value::backing` for the owning constructors, and by
    // the caller's contract for the external one. `shape` is valid for the call.
    crate::error::check_status(unsafe {
        create(
            memory_info,
            data,
            bytes,
            shape.as_ptr(),
            shape.len(),
            dtype.to_onnx() as _,
            &mut ptr,
        )
    })?;
    NonNull::new(ptr).ok_or(OrtError::NullPointer)
}

pub(crate) fn tensor_memory_info(
    value: *const nxrt_ort_sys::OrtValue,
) -> Result<*const nxrt_ort_sys::OrtMemoryInfo> {
    let api = crate::error::api()?;
    let get_memory_info = api
        .GetTensorMemoryInfo
        .ok_or(OrtError::ApiUnavailable("GetTensorMemoryInfo"))?;
    let mut memory_info = std::ptr::null();
    // SAFETY: `value` is a valid tensor OrtValue and ORT owns the returned
    // memory-info object for the tensor's lifetime.
    crate::error::check_status(unsafe { get_memory_info(value, &mut memory_info) })?;
    if memory_info.is_null() {
        return Err(OrtError::NullPointer);
    }
    Ok(memory_info)
}

fn tensor_shape_and_type(value: *const nxrt_ort_sys::OrtValue) -> Result<(Vec<i64>, DataType)> {
    let api = crate::error::api()?;
    let get_info = api
        .GetTensorTypeAndShape
        .ok_or(OrtError::ApiUnavailable("GetTensorTypeAndShape"))?;
    let get_type = api
        .GetTensorElementType
        .ok_or(OrtError::ApiUnavailable("GetTensorElementType"))?;
    let get_dim_count = api
        .GetDimensionsCount
        .ok_or(OrtError::ApiUnavailable("GetDimensionsCount"))?;
    let get_dims = api
        .GetDimensions
        .ok_or(OrtError::ApiUnavailable("GetDimensions"))?;
    let release = api
        .ReleaseTensorTypeAndShapeInfo
        .ok_or(OrtError::ApiUnavailable("ReleaseTensorTypeAndShapeInfo"))?;

    let mut info = std::ptr::null_mut();
    // SAFETY: `value` is a valid ORT tensor value owned elsewhere; `info` is an
    // out-parameter released before returning.
    crate::error::check_status(unsafe { get_info(value, &mut info) })?;
    if info.is_null() {
        return Err(OrtError::NullPointer);
    }

    let result = (|| {
        let mut dtype = nxrt_ort_sys::ONNX_TENSOR_ELEMENT_DATA_TYPE_UNDEFINED;
        // SAFETY: `info` is a valid tensor type info pointer.
        crate::error::check_status(unsafe { get_type(info, &mut dtype) })?;
        let dtype = DataType::from_onnx(dtype as i32).ok_or_else(|| {
            OrtError::InvalidArgument(format!("unknown ONNX tensor dtype {dtype}"))
        })?;

        let mut dim_count = 0usize;
        // SAFETY: `info` is valid and `dim_count` is an out-parameter.
        crate::error::check_status(unsafe { get_dim_count(info, &mut dim_count) })?;
        let mut shape = vec![0i64; dim_count];
        // SAFETY: `shape` has `dim_count` slots for ORT to fill.
        crate::error::check_status(unsafe { get_dims(info, shape.as_mut_ptr(), dim_count) })?;
        Ok((shape, dtype))
    })();

    // SAFETY: `info` was allocated by ORT for this call and is released once.
    unsafe { release(info) };
    result
}

fn tensor_data_ptr(value: *mut nxrt_ort_sys::OrtValue) -> Result<*mut std::ffi::c_void> {
    let api = crate::error::api()?;
    let get_data = api
        .GetTensorMutableData
        .ok_or(OrtError::ApiUnavailable("GetTensorMutableData"))?;
    let mut data = std::ptr::null_mut();
    // SAFETY: `value` is a valid tensor OrtValue; ORT returns a pointer valid
    // until the value is released. The caller keeps the owner alive.
    crate::error::check_status(unsafe { get_data(value, &mut data) })?;
    if data.is_null() {
        return Err(OrtError::NullPointer);
    }
    Ok(data)
}
#[cfg(test)]
mod host_residency_tests {
    use super::*;

    #[test]
    fn an_empty_tensor_can_be_aliased_and_read_back() {
        // Workflow state that grows along an axis starts at length zero, and the
        // engine aliases every island output before running it. Both have to
        // work for a tensor that owns no bytes.
        let owner = Value::empty(&[1, 4, 0, 2, 2], DataType::Float32).expect("empty tensor");
        let alias = Value::into_alias_with_shape(owner, &[1, 4, 0, 2, 2]).expect("alias");
        assert_eq!(alias.shape(), [1, 4, 0, 2, 2]);
        assert_eq!(alias.numel(), 0);
        assert!(alias.to_vec_f32().expect("read back").is_empty());
        assert!(alias.as_raw_bytes().expect("borrow bytes").is_empty());
    }

    #[test]
    fn a_host_tensor_reports_host_residency_and_lends_its_bytes() {
        let value = Value::from_slice_f32(&[1.0, 2.0], &[2]).expect("build a host tensor");
        assert!(value.is_host_resident().expect("memory info is available"));
        assert_eq!(value.device_id().expect("device ID is available"), 0);
        assert_eq!(
            value.as_raw_bytes().expect("host bytes are borrowable"),
            &[1.0f32, 2.0]
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>()[..],
            "the borrowed bytes must be the tensor's little-endian elements"
        );
    }

    #[test]
    fn borrowed_bytes_match_the_copying_accessor() {
        let value = Value::from_slice_i64(&[7, -3, 0], &[3]).expect("build a host tensor");
        assert_eq!(
            value.as_raw_bytes().expect("host bytes"),
            &value.to_raw_bytes().expect("copied bytes")[..]
        );
    }
}

#[cfg(test)]
mod clone_owned_tests {
    use super::*;

    /// `clone_owned` must deep-copy EVERY POD dtype, not just the typed fast
    /// paths (f32/f16/bf16/i64). Before generalization it returned
    /// `InvalidArgument("cannot clone tensor with dtype ...")` for Bool, Int32,
    /// Uint8, etc., which is exactly the blocker gemma-3n's Bool audio mask hit.
    /// Dtype + shape + raw bytes must round-trip identically, and the clone must
    /// own an independent buffer.
    fn assert_clone_owned_round_trips(bytes: Vec<u8>, shape: &[i64], dtype: DataType) {
        let original = Value::from_raw_bytes(bytes.clone(), shape, dtype)
            .unwrap_or_else(|e| panic!("build {dtype:?} tensor: {e}"));
        let cloned = original
            .clone_owned()
            .unwrap_or_else(|e| panic!("clone_owned {dtype:?}: {e}"));

        assert_eq!(cloned.dtype(), dtype, "{dtype:?}: dtype must round-trip");
        assert_eq!(cloned.shape(), shape, "{dtype:?}: shape must round-trip");
        assert_eq!(
            cloned.to_raw_bytes().expect("cloned bytes"),
            bytes,
            "{dtype:?}: raw bytes must round-trip identically"
        );
        // The clone owns a distinct buffer, not an alias over the original's.
        assert_ne!(
            original.as_ptr().unwrap() as usize,
            cloned.as_ptr().unwrap() as usize,
            "{dtype:?}: clone must be an independent OrtValue"
        );
    }

    #[test]
    fn clone_owned_round_trips_bool() {
        // 1 byte per Bool element; ORT stores false/true as 0/1.
        assert_clone_owned_round_trips(vec![1, 0, 1, 1], &[4], DataType::Bool);
        let value =
            Value::from_raw_bytes(vec![1, 0, 1, 1], &[4], DataType::Bool).expect("bool value");
        assert_eq!(
            value.to_vec_bool().expect("bool readback"),
            [true, false, true, true]
        );
    }

    #[test]
    fn clone_owned_round_trips_int32() {
        let bytes: Vec<u8> = [1i32, -2, 3, -4]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        assert_clone_owned_round_trips(bytes, &[2, 2], DataType::Int32);
    }

    #[test]
    fn clone_owned_round_trips_uint8() {
        assert_clone_owned_round_trips(vec![0, 255, 7, 128], &[2, 2], DataType::Uint8);
    }

    #[test]
    fn clone_owned_round_trips_empty_bool_tensor() {
        // An empty tensor is a legitimate zero-element window and must clone.
        assert_clone_owned_round_trips(Vec::new(), &[0], DataType::Bool);
    }

    #[test]
    fn clone_owned_round_trips_multidim_bool() {
        // 2x3 Bool mask, exercising a multi-dimensional shape.
        assert_clone_owned_round_trips(vec![1, 0, 1, 0, 1, 1], &[2, 3], DataType::Bool);
    }

    #[test]
    fn clone_owned_still_round_trips_the_typed_fast_path() {
        // The generalization must not regress the existing typed dtypes.
        let original = Value::from_slice_i64(&[7, -3, 0, 42], &[4]).expect("i64 tensor");
        let cloned = original.clone_owned().expect("clone i64");
        assert_eq!(cloned.dtype(), DataType::Int64);
        assert_eq!(cloned.to_vec_i64().expect("i64 out"), vec![7, -3, 0, 42]);
    }
}

/// Hardware validation of the device-resident captured-decode input helpers
/// (`write_i64_prefix_device` / `fill_i64_range_device`) added for the
/// IoBinding + CUDA-graph fix (issue microsoft/onnxruntime#29782). These are the
/// primitives that update `input_ids` / `position_ids` / `attention_mask` in
/// place on the device each token so the captured graph observes them on replay
/// without a per-step clear + re-bind of the whole IoBinding set.
///
/// Requires a CUDA GPU and a CUDA-enabled ONNX Runtime, so the tests are
/// `#[ignore]`d by default. Run from the repo root (PowerShell):
///
/// ```text
/// $ort = "ort-gpu\onnxruntime-win-x64-gpu_cuda12-1.28.0"
/// $env:ONNX_GENAI_ORT_LIB_DIR = (Resolve-Path "$ort\lib")
/// $env:PATH = "$((Resolve-Path "$ort\lib"));$env:PATH"
/// cargo test -p nxrt-ort --features cuda --lib -- --ignored --nocapture cuda_device_write
/// ```
#[cfg(all(test, feature = "cuda"))]
mod cuda_device_write_tests {
    use super::{CaptureValueExt, DataType, OrtValueExt, Value, cudart};
    use crate::{Allocator, Environment, Session, SessionOptions, ep_selection};
    use std::path::Path;
    use std::sync::Arc;

    const TINY_LLM: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/tiny-llm-sharedbuffer/model.onnx.textproto"
    );

    /// Build a CUDA session and return its device KV allocator together with the
    /// EP-bound device id and the owning [`Environment`], or `None` when CUDA is
    /// unavailable so the caller can skip gracefully.
    ///
    /// The `Environment` is returned (not dropped here) on purpose: ORT requires
    /// the `OrtEnv` to outlive every `OrtSession`. Releasing the session after
    /// its environment is a use-after-free that crashes with STATUS_ACCESS_VIOLATION
    /// at `ReleaseSession`.
    ///
    /// The session comes back as an `Arc` because the allocator co-owns it:
    /// that is what guarantees `ReleaseAllocator` precedes `ReleaseSession`
    /// no matter what order the caller drops the tuple in.
    fn cuda_device_allocator() -> Option<(Environment, Arc<Session>, Allocator<'static>, i32)> {
        let env = Environment::new("cuda-device-write-test").expect("env");
        let options =
            SessionOptions::with_execution_provider(ep_selection("cuda")).with_intra_op_threads(1);
        let session = match Session::new(&env, Path::new(TINY_LLM), options) {
            Ok(session) => Arc::new(session),
            Err(error) => {
                eprintln!("cuda session build failed: {error}");
                return None;
            }
        };
        let Some(device_id) = session.cuda_device_id() else {
            eprintln!("cuda_device_id() is None (CUDA EP not attached?)");
            return None;
        };
        match Session::shared_device_allocator(&session) {
            Ok(Some(allocator)) => Some((env, session, allocator, device_id)),
            Ok(None) => {
                eprintln!(
                    "device_kv_allocator() returned None (CUDA runtime/cuDNN not on the search path?)"
                );
                None
            }
            Err(error) => {
                eprintln!("device_kv_allocator() failed: {error}");
                None
            }
        }
    }

    /// Read back the full `count`-element Int64 device tensor into a host `Vec`.
    fn read_device_i64(value: &Value, count: usize) -> Vec<i64> {
        let source = value.data_ptr_addr().expect("device pointer");
        let mut bytes = vec![0u8; count * std::mem::size_of::<i64>()];
        assert!(count <= value.numel());
        let _guard = cudart::DeviceGuard::set(value.device_id().unwrap()).unwrap();
        // SAFETY: the live device value covers this read on its own device.
        unsafe { cudart::memcpy_device_to_host(&mut bytes, source) }.expect("device-to-host copy");
        bytes
            .chunks_exact(std::mem::size_of::<i64>())
            .map(|chunk| i64::from_ne_bytes(chunk.try_into().expect("i64 chunk")))
            .collect()
    }

    /// Release the CUDA resources in ORT's required ownership order: the device
    /// `Value` (frees memory through the allocator), then the `Allocator`, then
    /// the `Session`, and finally the `Environment`. ORT mandates that the
    /// `OrtEnv` outlive every `OrtSession`; releasing them out of order (e.g.
    /// dropping the environment first) is a use-after-free that crashes with
    /// STATUS_ACCESS_VIOLATION. Dropping in this order releases cleanly.
    #[test]
    #[ignore = "requires a CUDA GPU + CUDA-enabled ONNX Runtime"]
    fn cuda_device_write_prefix_round_trips_through_device_memory() {
        let Some((env, session, allocator, device_id)) = cuda_device_allocator() else {
            eprintln!("skipping: no CUDA device allocator available");
            return;
        };

        // A prefix write must land exactly, leaving the untouched tail alone.
        let capacity = 6;
        let tensor = Value::empty_in(&[1, capacity as i64], DataType::Int64, &allocator)
            .expect("device tensor");
        tensor
            .fill_i64_range_device(0, capacity, -1, device_id)
            .expect("initialize tail");
        let prefix = [7_i64, 11, 13, 17];
        tensor
            .write_i64_prefix_device(&prefix, device_id)
            .expect("prefix write");

        let read_back = read_device_i64(&tensor, capacity);
        assert_eq!(&read_back[..prefix.len()], &prefix);
        assert_eq!(&read_back[prefix.len()..], &[-1_i64, -1]);

        // Scope-end drops run in reverse declaration order (tensor, allocator,
        // session, env), and the allocator's `Arc<Session>` makes the
        // allocator-before-session half of that a guarantee rather than a habit.
        drop((tensor, allocator, session, env));
    }

    #[test]
    #[ignore = "requires a CUDA GPU + CUDA-enabled ONNX Runtime"]
    fn cuda_alias_preserves_device_residency_without_copying() {
        let Some((env, session, allocator, device_id)) = cuda_device_allocator() else {
            return;
        };
        let owner = Value::empty_in(&[4], DataType::Int64, &allocator).expect("device allocation");
        assert!(!owner.is_host_resident().expect("device residency"));
        let host = Value::from_slice_i64(&[9, 8, 7, 6], &[4]).expect("host tensor");
        let error = owner
            .copy_from_host(&host)
            .expect_err("CUDA allocation must not be host-accessible");
        assert!(
            error.to_string().contains("lives on a device"),
            "unexpected error: {error}"
        );
        let bytes = [1_i64, 2, 3, 4]
            .into_iter()
            .flat_map(i64::to_ne_bytes)
            .collect::<Vec<_>>();
        let _guard = cudart::DeviceGuard::set(device_id).unwrap();
        // SAFETY: the live owner covers four Int64 elements on this device.
        unsafe { cudart::memcpy_host_to_device(owner.data_ptr_addr().unwrap(), &bytes) }
            .expect("host-to-device copy");
        let owner_ptr = owner.data_ptr_addr().unwrap();
        let alias = Value::into_alias_with_shape(owner, &[2]).expect("device alias");
        let alias_clone = alias
            .try_alias_clone()
            .expect("alias backing")
            .expect("alias clone");
        assert_eq!(alias.device_id().expect("alias device"), device_id);
        assert_eq!(alias.data_ptr_addr().unwrap(), owner_ptr);
        assert_eq!(alias_clone.data_ptr_addr().unwrap(), owner_ptr);
        assert_eq!(read_device_i64(&alias, 2), vec![1, 2]);
        drop(alias_clone);
        drop(alias);
        drop(allocator);
        drop(session);
        drop(env);
    }

    #[test]
    #[ignore = "requires a CUDA GPU + CUDA-enabled ONNX Runtime"]
    fn cuda_device_fill_range_round_trips_through_device_memory() {
        let Some((env, session, allocator, device_id)) = cuda_device_allocator() else {
            eprintln!("skipping: no CUDA device allocator available");
            return;
        };

        // Zero the whole mask, then mark a valid region — the captured attention
        // mask update pattern (leading ones, zeroed tail).
        let capacity = 8;
        let mask = Value::empty_in(&[1, capacity as i64], DataType::Int64, &allocator)
            .expect("device mask");
        mask.fill_i64_range_device(0, capacity, 0, device_id)
            .expect("zero mask");
        mask.fill_i64_range_device(0, 5, 1, device_id)
            .expect("mark valid");

        let read_back = read_device_i64(&mask, capacity);
        assert_eq!(read_back, vec![1, 1, 1, 1, 1, 0, 0, 0]);

        drop((mask, allocator, session, env));
    }
}

#[cfg(test)]
mod external_memory_tests {
    use super::*;

    /// ORT must read the caller's buffer, not a copy of it.
    ///
    /// Constructing successfully proves nothing: a constructor that quietly
    /// copied would pass any test that only checks the value comes back. This
    /// mutates the source buffer *after* the tensor exists and requires the
    /// change to be visible through ORT, which is only true if nothing copied.
    #[test]
    fn ort_reads_through_to_the_callers_buffer_rather_than_a_copy() {
        let mut buffer = vec![1.0f32, 2.0, 3.0, 4.0];
        let info = MemoryInfo::cpu().expect("cpu memory info");
        let value = unsafe {
            Value::from_external_memory(
                buffer.as_mut_ptr().cast(),
                std::mem::size_of_val(&buffer[..]),
                &[2, 2],
                DataType::Float32,
                &info,
            )
        }
        .expect("wrapping a host buffer");

        buffer[0] = 99.0;
        let seen = value.to_vec_f32().expect("reading back the tensor");
        assert_eq!(
            seen[0], 99.0,
            "the tensor did not observe a write to the caller's buffer, so it copied"
        );
    }

    /// A buffer too small for the shape is refused before ORT can read past it.
    #[test]
    fn a_buffer_too_small_for_its_shape_is_refused() {
        let mut buffer = vec![0.0f32; 3];
        let info = MemoryInfo::cpu().expect("cpu memory info");
        let error = unsafe {
            Value::from_external_memory(
                buffer.as_mut_ptr().cast(),
                std::mem::size_of_val(&buffer[..]),
                &[2, 2],
                DataType::Float32,
                &info,
            )
        }
        .map(|_| ())
        .expect_err("3 floats cannot hold a 2x2 tensor");
        let message = error.to_string();
        assert!(
            message.contains("too small") && message.contains("16"),
            "the error should name the size actually needed: {message}"
        );
    }

    /// A null pointer is refused rather than handed to ORT.
    #[test]
    fn a_null_pointer_is_refused() {
        let info = MemoryInfo::cpu().expect("cpu memory info");
        let error = unsafe {
            Value::from_external_memory(std::ptr::null_mut(), 16, &[2, 2], DataType::Float32, &info)
        }
        .map(|_| ())
        .expect_err("null is not a buffer");
        assert!(error.to_string().contains("null pointer"), "{error}");
    }

    /// Host-side mutation helpers refuse externally owned tensors.
    ///
    /// They write through a host pointer, and an external buffer may be device
    /// memory — where that write would be a wild store rather than an error.
    #[test]
    fn host_side_mutation_refuses_an_externally_owned_tensor() {
        let mut buffer = vec![0.0f32; 8];
        let info = MemoryInfo::cpu().expect("cpu memory info");
        let mut value = unsafe {
            Value::from_external_memory(
                buffer.as_mut_ptr().cast(),
                std::mem::size_of_val(&buffer[..]),
                &[2, 2, 2],
                DataType::Float32,
                &info,
            )
        }
        .expect("wrapping a host buffer");

        let error = value
            .zero_rank3_row(0)
            .expect_err("zeroing an external tensor from the host must be refused");
        assert!(
            error.to_string().contains("externally owned"),
            "the refusal should say why: {error}"
        );
    }

    /// A larger buffer than the shape needs is allowed.
    ///
    /// Callers sub-allocate from a pool, so an exact fit is the exception.
    #[test]
    fn a_buffer_larger_than_the_shape_is_accepted() {
        let mut buffer = vec![7.0f32; 64];
        let info = MemoryInfo::cpu().expect("cpu memory info");
        let value = unsafe {
            Value::from_external_memory(
                buffer.as_mut_ptr().cast(),
                std::mem::size_of_val(&buffer[..]),
                &[2, 2],
                DataType::Float32,
                &info,
            )
        }
        .expect("a pool sub-allocation is normally larger than the tensor");
        assert_eq!(value.to_vec_f32().expect("read back")[0], 7.0);
    }
    /// A tensor whose memory was declared to live on a device must refuse every
    /// host accessor.
    ///
    /// These all reach the bytes through `GetTensorMutableData`, which returns
    /// the tensor's own address with no indication of where it lives. Without
    /// this check the failure is a wild read or store, not an error -- and it
    /// is reachable from entirely safe code once the unsafe constructor has
    /// been called correctly.
    #[test]
    fn host_accessors_refuse_a_tensor_declared_to_live_on_a_device() {
        let Ok(device_info) = MemoryInfo::dml(0) else {
            return; // no device memory info available here
        };
        // Host memory, deliberately mislabelled as device memory: this test is
        // about the bookkeeping, and a real device pointer is not needed to
        // prove the accessors consult it.
        let mut backing = vec![0i64; 4];
        let value = unsafe {
            Value::from_external_memory(
                backing.as_mut_ptr().cast(),
                std::mem::size_of_val(backing.as_slice()),
                &[4],
                DataType::Int64,
                &device_info,
            )
        }
        .expect("wrapping external device memory");

        assert!(!value.is_host_accessible());
        for (name, result) in [
            ("to_raw_bytes", value.to_raw_bytes().map(|_| ())),
            ("to_vec_i64", value.to_vec_i64().map(|_| ())),
            ("write_i64_prefix", value.write_i64_prefix(&[1, 2])),
            ("fill_i64_range", value.fill_i64_range(0, 2, 7)),
        ] {
            let error = result.expect_err("host access to device memory must be refused");
            assert!(
                error.to_string().contains(name),
                "the error must name the operation that was refused, got: {error}"
            );
        }
    }

    /// The same accessors must keep working when the external memory really is
    /// on the host, or the check above would just be breaking the feature.
    #[test]
    fn host_accessors_still_work_for_external_host_memory() {
        let info = MemoryInfo::cpu().expect("cpu memory info");
        let mut backing = vec![5i64, 6, 7, 8];
        let value = unsafe {
            Value::from_external_memory(
                backing.as_mut_ptr().cast(),
                std::mem::size_of_val(backing.as_slice()),
                &[4],
                DataType::Int64,
                &info,
            )
        }
        .expect("wrapping external host memory");

        assert!(value.is_host_accessible());
        assert_eq!(value.to_vec_i64().expect("read back"), vec![5, 6, 7, 8]);
    }
}

/// Regression coverage for the unaligned / zero-length tensor data pointer that
/// aborted `CLI ORT` on `main`.
///
/// `Value::from_raw_bytes` handed ORT the pointer of a `Vec<u8>`, which is only
/// 1-byte aligned and, when empty, is `Vec`'s dangling sentinel `0x1` rather
/// than an allocation. ORT stores that pointer verbatim and returns it from
/// `GetTensorMutableData`, so reading the tensor back as its element type built
/// a slice from a pointer not aligned for `T`. `slice::from_raw_parts` requires
/// alignment **even at length 0**, so the debug UB check aborted the process
/// (SIGABRT on Linux, `STATUS_STACK_BUFFER_OVERRUN` on Windows).
///
/// These are deterministic on every platform: the dangling-`Vec` sentinel, the
/// `from_raw_parts` precondition, and the synthetic misaligned pointers below
/// do not depend on the host allocator, the OS, or test ordering.
#[cfg(test)]
mod element_alignment_tests {
    use super::*;

    /// Every dtype, with the accessor a caller would actually reach for.
    fn read_back_empty(dtype: DataType) -> usize {
        let value = Value::from_raw_bytes(Vec::new(), &[0, 8], dtype)
            .unwrap_or_else(|e| panic!("build an empty {dtype:?} tensor: {e}"));
        assert_eq!(value.numel(), 0, "{dtype:?}");
        match dtype {
            DataType::Float32 => value.to_vec_f32().expect("f32 read").len(),
            DataType::Float16 => value.to_vec_f16_bits().expect("f16 read").len(),
            DataType::BFloat16 => value.to_vec_bf16_bits().expect("bf16 read").len(),
            DataType::Int64 => value.to_vec_i64().expect("i64 read").len(),
            _ => value.to_raw_bytes().expect("raw read").len(),
        }
    }

    /// The exact abort: an empty tensor of a multi-byte dtype, read back as its
    /// element type. Every one of these panicked the process before the fix; the
    /// 1-byte dtypes are included so the case that *did* work stays working.
    #[test]
    fn an_empty_tensor_reads_back_empty_for_every_dtype() {
        for dtype in [
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Int64,
            DataType::Int32,
            DataType::Uint32,
            DataType::Int16,
            DataType::Uint16,
            DataType::Int8,
            DataType::Uint8,
            DataType::Uint64,
            DataType::Bool,
            DataType::Float8E4M3FN,
            DataType::Float8E5M2,
        ] {
            assert_eq!(read_back_empty(dtype), 0, "{dtype:?} must read back empty");
        }
    }

    /// The invariant itself, asserted on the address ORT hands back rather than
    /// on a symptom: a `Vec<u8>`-backed tensor must still expose an
    /// element-aligned data pointer, empty or not.
    #[test]
    fn a_raw_bytes_tensor_exposes_an_element_aligned_data_pointer() {
        for dtype in [
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Int64,
            DataType::Int32,
            DataType::Bool,
        ] {
            for rows in [0i64, 1, 3] {
                let bytes = vec![0u8; (rows as usize) * 8 * dtype.byte_size()];
                let value = Value::from_raw_bytes(bytes, &[rows, 8], dtype)
                    .unwrap_or_else(|e| panic!("build {dtype:?} [{rows}, 8]: {e}"));
                let address = value.data_ptr_addr().expect("data pointer");
                assert!(
                    address.is_multiple_of(dtype.byte_size()),
                    "{dtype:?} [{rows}, 8]: ORT returned {address:#x}, which is not aligned to \
                     {} bytes",
                    dtype.byte_size()
                );
                assert!(
                    address > 0xffff,
                    "{dtype:?} [{rows}, 8]: {address:#x} is a dangling sentinel, not an allocation"
                );
            }
        }
    }

    /// Non-empty bytes must survive the aligned backing unchanged — the fix must
    /// not silently truncate, pad, or reorder the tail that does not fill a
    /// whole 8-byte word.
    #[test]
    fn raw_bytes_round_trip_through_the_aligned_backing() {
        // 5 x u16 = 10 bytes: not a multiple of the 8-byte backing word, so the
        // partial tail word is exercised.
        let bits: Vec<u16> = vec![0x3C00, 0x0001, 0xFFFF, 0x8000, 0x1234];
        let bytes: Vec<u8> = bits.iter().flat_map(|v| v.to_le_bytes()).collect();
        let value = Value::from_raw_bytes(bytes.clone(), &[5], DataType::Float16)
            .expect("build a 5-element fp16 tensor");
        assert_eq!(value.to_raw_bytes().expect("raw bytes"), bytes);
        assert_eq!(value.to_vec_f16_bits().expect("f16 bits"), bits);
    }

    /// In-place writers must still work on a `Vec<u8>`-backed Int64 tensor,
    /// whose backing had alignment 1 before the fix — `copy_nonoverlapping` and
    /// `ptr::write` impose the same alignment precondition as `from_raw_parts`.
    #[test]
    fn in_place_i64_writes_work_on_a_raw_bytes_backed_tensor() {
        let value = Value::from_raw_bytes(vec![0u8; 4 * 8], &[4], DataType::Int64)
            .expect("build an i64 tensor from raw bytes");
        value.write_i64_prefix(&[11, 22]).expect("prefix write");
        value.fill_i64_range(2, 2, -7).expect("range fill");
        assert_eq!(
            value.to_vec_i64().expect("read back"),
            vec![11, 22, -7, -7],
            "in-place writes through a raw-bytes backing must land"
        );
    }

    /// A deliberately misaligned pointer, built by offsetting an 8-aligned
    /// allocation by one byte so the misalignment is guaranteed on every
    /// platform rather than left to the allocator.
    #[test]
    fn tensor_elements_copies_rather_than_borrowing_a_misaligned_pointer() {
        let mut storage = [0u64; 4];
        let base = storage.as_mut_ptr().cast::<u8>();
        assert!(
            (base as usize).is_multiple_of(8),
            "u64 storage is 8-aligned"
        );
        // SAFETY: `base + 1 .. base + 13` is inside the 32-byte allocation.
        let misaligned = unsafe { base.add(1) };
        let expected: [u32; 3] = [0xDEAD_BEEF, 0x0000_0001, 0xFFFF_FFFF];
        // SAFETY: writing 12 bytes at offset 1 of a 32-byte allocation, as bytes
        // (alignment 1), from a distinct source.
        unsafe {
            std::ptr::copy_nonoverlapping(
                expected.as_ptr().cast::<u8>(),
                misaligned,
                std::mem::size_of_val(&expected),
            );
        }

        // SAFETY: 3 initialized `u32`s worth of bytes live at `misaligned`, and
        // `storage` outlives the returned view.
        let view = unsafe { tensor_elements::<u32>(misaligned.cast::<u32>(), 3) };
        assert!(
            matches!(view, Cow::Owned(_)),
            "a misaligned pointer must be copied, never borrowed as a slice"
        );
        assert_eq!(
            &view[..],
            &expected[..],
            "the copy must preserve the values"
        );
    }

    /// The fast path must stay a borrow: a copy on every aligned read would be a
    /// silent per-token regression on the logits path.
    #[test]
    fn tensor_elements_borrows_an_aligned_pointer_in_place() {
        let storage = [1u32, 2, 3, 4];
        // SAFETY: `storage` is a live, aligned `[u32; 4]` that outlives the view.
        let view = unsafe { tensor_elements::<u32>(storage.as_ptr(), 4) };
        assert!(
            matches!(view, Cow::Borrowed(_)),
            "an aligned pointer must be borrowed in place, not copied"
        );
        assert_eq!(&view[..], &storage[..]);
    }

    /// Length 0 must never dereference or even align-check the pointer: this is
    /// the precondition the abort actually tripped.
    #[test]
    fn tensor_elements_yields_an_empty_slice_for_a_misaligned_zero_length_read() {
        // `0x1` is exactly what `Vec::<u8>::new().as_mut_ptr()` produces and what
        // ORT handed back in the failing job.
        let dangling = std::ptr::without_provenance::<u16>(1);
        // SAFETY: `len` is 0, so no element is read and the pointer is never
        // dereferenced.
        let view = unsafe { tensor_elements::<u16>(dangling, 0) };
        assert!(view.is_empty());
        assert!(matches!(view, Cow::Borrowed(_)));
    }

    /// An external buffer is the only one this crate does not allocate, so it is
    /// the only remaining way to violate the invariant. It must be refused at
    /// the boundary, loudly, instead of becoming UB on the first read.
    #[test]
    fn an_unaligned_external_buffer_is_refused_with_a_named_alignment() {
        let mut storage = [0u64; 4];
        let base = storage.as_mut_ptr().cast::<u8>();
        // SAFETY: one byte into a 32-byte allocation.
        let misaligned = unsafe { base.add(1) };
        let info = MemoryInfo::cpu().expect("cpu memory info");
        let error = unsafe {
            Value::from_external_memory(misaligned.cast(), 16, &[2, 2], DataType::Float32, &info)
        }
        .map(|_| ())
        .expect_err("a 1-byte-offset buffer is not aligned for f32");
        let message = error.to_string();
        assert!(
            message.contains("not aligned") && message.contains('4'),
            "the error must name the alignment f32 requires: {message}"
        );
    }

    /// A zero-element external buffer is accepted whatever its pointer, because
    /// no reader ever dereferences it — and the obvious way to spell "empty" in
    /// Rust, `Vec::<u8>::new()`, yields the misaligned dangling `0x1`.
    ///
    /// This is not hypothetical: `governed_allocator_session`'s real-session
    /// test feeds exactly this when a model input has zero elements.
    #[test]
    fn a_zero_length_external_buffer_is_accepted_despite_a_dangling_pointer() {
        let mut empty: Vec<u8> = Vec::new();
        assert_eq!(empty.as_mut_ptr() as usize, 1, "Vec's dangling sentinel");
        let info = MemoryInfo::cpu().expect("cpu memory info");
        let value = unsafe {
            Value::from_external_memory(
                empty.as_mut_ptr().cast(),
                0,
                &[0, 8],
                DataType::Float32,
                &info,
            )
        }
        .expect("a zero-element tensor has nothing to misalign");
        assert_eq!(value.numel(), 0);
        assert!(value.to_vec_f32().expect("read back").is_empty());
    }

    /// The rejection must be about alignment, not about external buffers: a
    /// correctly aligned one still works.
    #[test]
    fn an_aligned_external_buffer_is_still_accepted() {
        let mut storage = [0u64; 4];
        let info = MemoryInfo::cpu().expect("cpu memory info");
        let value = unsafe {
            Value::from_external_memory(
                storage.as_mut_ptr().cast(),
                std::mem::size_of_val(&storage),
                &[2, 2],
                DataType::Float32,
                &info,
            )
        }
        .expect("an 8-aligned buffer is aligned for f32");
        assert_eq!(value.to_vec_f32().expect("read back"), vec![0.0; 4]);
    }

    /// `clone_owned` deep-copies through the same accessors, so an empty tensor
    /// of a multi-byte dtype used to abort there too.
    #[test]
    fn clone_owned_round_trips_an_empty_float16_tensor() {
        let value =
            Value::from_raw_bytes(Vec::new(), &[0, 8], DataType::Float16).expect("empty fp16");
        let cloned = value.clone_owned().expect("clone an empty fp16 tensor");
        assert_eq!(cloned.dtype(), DataType::Float16);
        assert_eq!(cloned.shape(), &[0, 8]);
        assert!(cloned.to_vec_f16_bits().expect("read back").is_empty());
    }

    /// `to_vec_f32_lossy` widens fp16 through its own `from_raw_parts` site, so
    /// it needs the same zero-length rule as `tensor_data_to_vec`.
    #[test]
    fn lossy_f32_widening_handles_an_empty_half_tensor() {
        for dtype in [DataType::Float16, DataType::BFloat16, DataType::Float32] {
            let value = Value::from_raw_bytes(Vec::new(), &[0, 8], dtype)
                .unwrap_or_else(|e| panic!("empty {dtype:?}: {e}"));
            assert!(
                value.to_vec_f32_lossy().expect("widen").is_empty(),
                "{dtype:?} must widen to an empty vec"
            );
        }
    }

    /// The borrowing byte accessor must answer an empty tensor without asking
    /// ORT for a data pointer at all.
    #[test]
    fn byte_accessors_answer_an_empty_tensor_without_a_data_pointer() {
        let value =
            Value::from_raw_bytes(Vec::new(), &[0, 8], DataType::Float16).expect("empty fp16");
        assert!(value.as_raw_bytes().expect("borrowed bytes").is_empty());
        assert!(value.to_raw_bytes().expect("copied bytes").is_empty());
    }
}

#[cfg(test)]
// A `Value` is deliberately neither Send nor Sync: an OrtValue belongs to
// the thread that created it. `Arc` is nonetheless what the alias backing
// takes, so these cases build one exactly the way the production path does.
#[allow(clippy::arc_with_non_send_sync)]
mod alias_offset_tests {
    use super::*;

    /// An offset alias sees the window it named, and nothing before it.
    #[test]
    fn an_offset_alias_reads_from_the_offset() {
        let owner = Arc::new(Value::from_slice_i64(&[10, 11, 12, 13, 14, 15], &[6]).unwrap());
        let view = Value::alias_with_offset(Arc::clone(&owner), 2, &[3]).unwrap();
        assert_eq!(view.shape(), &[3]);
        assert_eq!(view.to_vec_i64().unwrap(), vec![12, 13, 14]);
    }

    /// A zero offset is the prefix alias, so one implementation serves both.
    #[test]
    fn a_zero_offset_alias_is_the_prefix() {
        let owner = Arc::new(Value::from_slice_i64(&[1, 2, 3, 4], &[4]).unwrap());
        let prefix = Value::alias_with_shape(Arc::clone(&owner), &[2]).unwrap();
        let offset = Value::alias_with_offset(owner, 0, &[2]).unwrap();
        assert_eq!(prefix.to_vec_i64().unwrap(), offset.to_vec_i64().unwrap());
    }

    /// A window running past the owner is refused, naming both extents.
    ///
    /// Silently clamping would hand a kernel a shorter tensor than its contract
    /// declares; reading past the end would hand it another allocation's bytes.
    #[test]
    fn a_window_past_the_end_is_refused() {
        let owner = Arc::new(Value::from_slice_i64(&[1, 2, 3, 4], &[4]).unwrap());
        let Err(error) = Value::alias_with_offset(owner, 3, &[2]) else {
            panic!("a window past the end of the owner must be refused");
        };
        let message = error.to_string();
        assert!(
            message.contains("past the end"),
            "the refusal must say the window leaves the allocation: {message}"
        );
    }

    /// Re-aliasing an offset view reproduces the same window.
    ///
    /// Every carried value in the interpreter passes through
    /// `try_alias_clone`. An alias that recorded only its shape would re-alias
    /// to the owner's *prefix* — same shape, same dtype, another tensor's
    /// bytes, and no error anywhere to notice it.
    #[test]
    fn re_aliasing_an_offset_view_keeps_the_offset() {
        let owner = Arc::new(Value::from_slice_i64(&[10, 11, 12, 13, 14, 15], &[6]).unwrap());
        let view = Value::alias_with_offset(owner, 2, &[3]).unwrap();
        let cloned = view
            .try_alias_clone()
            .expect("an alias is alias-cloneable")
            .unwrap();
        assert_eq!(cloned.to_vec_i64().unwrap(), vec![12, 13, 14]);
        assert_eq!(cloned.to_vec_i64().unwrap(), view.to_vec_i64().unwrap());
    }

    /// Offsets compose, so narrowing twice narrows twice.
    #[test]
    fn offsets_compose_through_a_re_alias() {
        let owner = Arc::new(Value::from_slice_i64(&[0, 1, 2, 3, 4, 5, 6, 7], &[8]).unwrap());
        let first = Value::alias_with_offset(owner, 2, &[4]).unwrap();
        let re_aliased = Arc::new(first.try_alias_clone().expect("aliasable").unwrap());
        let second = Value::alias_with_offset(re_aliased, 1, &[2]).unwrap();
        assert_eq!(second.to_vec_i64().unwrap(), vec![3, 4]);
    }

    /// The owner outlives every view derived from it.
    #[test]
    fn a_view_keeps_its_owner_alive() {
        let view = {
            let owner = Arc::new(Value::from_slice_i64(&[7, 8, 9], &[3]).unwrap());
            Value::alias_with_offset(owner, 1, &[2]).unwrap()
        };
        assert_eq!(view.to_vec_i64().unwrap(), vec![8, 9]);
    }

    /// Packed-axis slicing reuses the payload buffer and advances by whole rows.
    #[test]
    fn an_axis_zero_view_has_buffer_identity_without_a_payload_copy() {
        let owner = Arc::new(Value::from_slice_i64(&[0, 1, 2, 3, 4, 5], &[3, 2]).unwrap());
        let owner_ptr = owner.data_ptr_addr().unwrap();
        let view = Value::axis0_view(Arc::clone(&owner), 1, 2).unwrap();
        assert_eq!(view.shape(), &[2, 2]);
        assert_eq!(view.to_vec_i64().unwrap(), vec![2, 3, 4, 5]);
        assert_eq!(
            view.data_ptr_addr().unwrap(),
            owner_ptr + 2 * std::mem::size_of::<i64>()
        );
    }

    /// An Int64 read is an owned snapshot, so shared in-place mutation cannot
    /// invalidate a safe Rust borrow held by the caller.
    #[test]
    fn an_i64_snapshot_remains_valid_across_shared_mutation() {
        let value = Value::from_slice_i64(&[0, 2, 5], &[3]).unwrap();
        let snapshot = value.to_vec_i64().unwrap();
        value.fill_i64_range(0, 3, 9).unwrap();
        assert_eq!(snapshot, [0, 2, 5]);
        assert_eq!(value.to_vec_i64().unwrap(), [9, 9, 9]);
    }
}

#[cfg(test)]
mod neutral_storage_tests {
    use super::*;
    #[test]
    fn resource_owners_follow_nested_views_without_copying_storage() -> Result<()> {
        struct Owner(Arc<std::sync::atomic::AtomicUsize>);
        impl Drop for Owner {
            fn drop(&mut self) {
                self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        }
        let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let value = Value::from_vec_f32(vec![1.0, 2.0], &[2])?;
        let pointer = value.data_ptr_addr()?;
        let value = value
            .with_owner(Arc::new(Owner(Arc::clone(&dropped))))?
            .with_owner(Arc::new(Owner(Arc::clone(&dropped))))?;
        let alias = value
            .try_alias_clone()
            .expect("resource-owned values are shared views")?;
        drop(value);
        assert_eq!(alias.data_ptr_addr()?, pointer);
        assert_eq!(alias.to_vec_f32()?, vec![1.0, 2.0]);
        assert_eq!(dropped.load(std::sync::atomic::Ordering::SeqCst), 0);
        drop(alias);
        assert_eq!(dropped.load(std::sync::atomic::Ordering::SeqCst), 2);
        Ok(())
    }

    #[test]
    // The production alias API shares allocation owners through Arc; these
    // handles stay on this process's test thread, including cached ORT views.
    #[allow(clippy::arc_with_non_send_sync)]
    fn host_values_and_aliases_work_without_ort() -> Result<()> {
        const CHILD: &str = "NXRT_NEUTRAL_VALUE_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "value::neutral_storage_tests::host_values_and_aliases_work_without_ort",
                    "--nocapture",
                ])
                .env(CHILD, "1")
                .env(
                    "ONNX_GENAI_ORT_LIB",
                    "/missing/nxrt-native-value-test/onnxruntime",
                )
                .output()
                .unwrap();
            assert!(
                output.status.success(),
                "{}{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stdout).contains("1 passed"));
            return Ok(());
        }
        let oversized = Value::empty(&[i64::MAX, 2], DataType::Uint8)
            .err()
            .expect("capacity must be rejected without panicking");
        assert!(!oversized.to_string().is_empty());
        #[cfg(target_pointer_width = "64")]
        assert!(
            oversized.to_string().contains("cannot allocate"),
            "{oversized}"
        );
        assert!(Value::empty(&[i64::MAX, 2], DataType::Float32).is_err());
        let value = Arc::new(Value::from_vec_i64(vec![10, 20, 30, 40], &[4])?);
        let alias = Value::alias_with_offset(Arc::clone(&value), 1, &[2])?;
        let cloned = alias.try_alias_clone().unwrap()?;
        assert_eq!(alias.to_vec_i64()?, [20, 30]);
        assert_eq!(cloned.data_ptr_addr()?, alias.data_ptr_addr()?);
        alias.write_i64_prefix(&[7, 8])?;
        assert_eq!(value.to_vec_i64()?, [10, 7, 8, 40]);
        let nested =
            Value::alias_with_offset(Arc::new(cloned.try_alias_clone().unwrap()?), 1, &[1])?;
        assert_eq!(nested.to_vec_i64()?, [8]);
        assert!(nested.as_ptr().is_err());
        assert_eq!(nested.to_vec_i64()?, [8]);
        let deep = alias.clone_owned()?;
        alias.fill_i64_range(0, 2, 9)?;
        assert_eq!(deep.to_vec_i64()?, [7, 8]);
        assert_eq!(cloned.to_vec_i64()?, [9, 9]);
        drop(value);
        assert_eq!(cloned.to_vec_i64()?, [9, 9]);
        for dtype in [
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float8E4M3FN,
            DataType::Float8E5M2,
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
            DataType::Uint8,
            DataType::Uint16,
            DataType::Uint32,
            DataType::Uint64,
            DataType::Bool,
        ] {
            let raw = vec![1; dtype.byte_size() * 2];
            let tensor = Value::from_raw_bytes(raw.clone(), &[2], dtype)?;
            assert_eq!(tensor.as_raw_bytes()?, raw);
            assert!(tensor.is_host_resident()?);
            assert_eq!(tensor.device_id()?, 0);
            assert_eq!(tensor.clone_owned()?.as_raw_bytes()?, raw);
            assert!(Value::empty(&[0, 2], dtype)?.as_raw_bytes()?.is_empty());
        }
        let floats = Value::from_vec_f32(vec![0., 2., 1.], &[1, 3])?;
        assert_eq!(floats.argmax_last_row()?, 1);
        assert_eq!(floats.as_slice_f32()?, [0., 2., 1.]);
        assert_eq!(
            Value::from_vec_f16_bits(vec![0x3c00], &[1])?.to_vec_f32_lossy()?,
            [1.]
        );
        assert_eq!(
            Value::from_vec_bf16_bits(vec![0x3f80], &[1])?.to_vec_f32_lossy()?,
            [1.]
        );
        struct ExternalOwner {
            values: Vec<f32>,
            drops: Arc<std::sync::atomic::AtomicUsize>,
        }
        impl Drop for ExternalOwner {
            fn drop(&mut self) {
                self.drops.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            }
        }
        let drops = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let mut owner = Box::new(ExternalOwner {
            values: vec![1., 2., 3., 4.],
            drops: Arc::clone(&drops),
        });
        let pointer = owner.values.as_mut_ptr();
        // SAFETY: owner owns this complete CPU allocation; no-copy views keep
        // that owner alive. Only the tensor accessors reach it after admission.
        let external = unsafe {
            Value::from_external_memory_with_owner(
                pointer.cast(),
                16,
                &[2, 2],
                DataType::Float32,
                &MemoryInfo::cpu()?,
                owner,
            )?
        };
        let shared = external.try_alias_clone().unwrap()?;
        let window = Value::axis0_view(Arc::new(external), 1, 1)?;
        assert_eq!(window.to_vec_f32()?, [3., 4.]);
        drop(shared);
        assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 0);
        assert!(window.as_ptr().is_err());
        assert_eq!(window.to_vec_f32()?, [3., 4.]);
        drop(window);
        assert_eq!(drops.load(std::sync::atomic::Ordering::SeqCst), 1);
        let error = alias.as_ptr().unwrap_err();
        let diagnostic = error.to_string();
        for expected in [
            "ORT access explicit reference tensor",
            "resolve ORT memory info for Cpu device 0",
            "Failed to load ONNX Runtime from explicit runtime selection",
            "/missing/nxrt-native-value-test/onnxruntime",
            "ONNX_GENAI_ORT_LIB",
            "Fix: set ONNX_GENAI_ORT_LIB",
        ] {
            assert!(
                diagnostic.contains(expected),
                "missing {expected:?}: {diagnostic}"
            );
        }
        assert_eq!(alias.to_vec_i64()?, [9, 9]);
        Ok(())
    }
}
