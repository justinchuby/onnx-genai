//! Explicit workflow value transfers. Model I/O owns tensor geometry and
//! external backing; the executing backend supplies its memory operations.

use nxrt_model_io::{ModelIoError, Result, Value};

#[cfg(feature = "ort-cuda")]
use nxrt_cuda_memory::cudart;
#[cfg(feature = "ort-cuda")]
use nxrt_model_io::{DataType, MemoryPlacement};

#[cfg(feature = "ort-cuda")]
fn cuda_error(error: cudart::CudartError) -> ModelIoError {
    ModelIoError::InvalidArgument(error.to_string())
}

fn check_copy_geometry(destination: &Value, source: &Value, operation: &str) -> Result<()> {
    if destination.shape() != source.shape() || destination.dtype() != source.dtype() {
        return Err(ModelIoError::InvalidArgument(format!(
            "{operation} requires identical tensors, destination {:?} {:?}, source {:?} {:?}",
            destination.dtype(),
            destination.shape(),
            source.dtype(),
            source.shape()
        )));
    }
    Ok(())
}

fn check_cuda_value(value: &Value, device_id: i32) -> Result<()> {
    let actual = value.cuda_device_id()?;
    if actual != Some(device_id) {
        return Err(ModelIoError::InvalidArgument(format!(
            "CUDA transfer needs CUDA backing on device {device_id}, found {actual:?}; \
             transfer through the owning backend first"
        )));
    }
    Ok(())
}

#[cfg(feature = "ort-cuda")]
fn copy_bytes(value: &Value) -> Result<usize> {
    Value::checked_element_count(value.shape())?
        .checked_mul(value.dtype().byte_size())
        .ok_or_else(|| ModelIoError::InvalidArgument("CUDA tensor copy byte size overflows".into()))
}

#[cfg(feature = "ort-cuda")]
fn has_distinct_cuda_ranges(dst: usize, src: usize, bytes: usize) -> Result<bool> {
    let distance = dst.abs_diff(src);
    if bytes == 0 || distance == 0 {
        return Ok(false);
    }
    if distance < bytes {
        return Err(ModelIoError::InvalidArgument(
            "CUDA tensor copy buffers overlap; use a distinct destination".into(),
        ));
    }
    Ok(true)
}

/// Copy a workflow value into an existing same-shaped, same-typed value on
/// Host or the given CUDA device without replacing either backing allocation.
///
/// # Safety
/// Host-to-Host copies require non-overlapping ranges. The caller must retain
/// allocations and order competing accesses until the copy completes.
pub unsafe fn copy_cuda(destination: &Value, source: &Value, device_id: i32) -> Result<()> {
    check_copy_geometry(destination, source, "CUDA tensor copy")?;
    let destination_host = destination.is_host_resident()?;
    let source_host = source.is_host_resident()?;
    if destination_host && source_host {
        return destination.copy_from_host(source);
    }
    if !destination_host {
        check_cuda_value(destination, device_id)?;
    }
    if !source_host {
        check_cuda_value(source, device_id)?;
    }
    #[cfg(feature = "ort-cuda")]
    {
        let bytes = copy_bytes(destination)?;
        if bytes == 0 {
            return Ok(());
        }
        let dst = destination.data_ptr_addr()?;
        let src = source.data_ptr_addr()?;
        let _guard = cudart::DeviceGuard::set(device_id).map_err(cuda_error)?;
        // Both Value owners survive the copy. Geometry above pins the byte
        // count; the workflow caller owns device placement and stream ordering.
        match (destination_host, source_host) {
            (false, true) => {
                // SAFETY: this copies the host slice into its existing device
                // destination; the workflow holds both allocations.
                unsafe { cudart::memcpy_host_to_device(dst, source.as_raw_bytes()?) }
            }
            (true, false) => {
                // SAFETY: the host destination is valid for `bytes`, and the
                // value owner keeps the distinct device source alive.
                let dst = unsafe { std::slice::from_raw_parts_mut(dst as *mut u8, bytes) };
                // SAFETY: the current device owns the source, covering `bytes`.
                unsafe { cudart::memcpy_device_to_host(dst, src) }
            }
            (false, false) => {
                if !has_distinct_cuda_ranges(dst, src, bytes)? {
                    return Ok(());
                }
                // SAFETY: the caller holds CUDA-accessible allocations and
                // geometry and non-overlap were checked above.
                unsafe { cudart::memcpy_device_to_device(dst, src, bytes) }
            }
            (true, true) => unreachable!(),
        }
        .map_err(cuda_error)
    }
    #[cfg(not(feature = "ort-cuda"))]
    {
        let _ = device_id;
        Err(ModelIoError::InvalidArgument(
            "tensor copy involves CUDA memory but this build has no CUDA support".into(),
        ))
    }
}

/// # Safety
/// Both values must be CUDA-accessible, and remain alive and ordered until
/// the workflow's completion fence.
unsafe fn enqueue_cuda_copy(destination: &Value, source: &Value, device_id: i32) -> Result<()> {
    check_copy_geometry(destination, source, "asynchronous CUDA tensor copy")?;
    if destination.is_host_resident()? || source.is_host_resident()? {
        return Err(ModelIoError::InvalidArgument(
            "asynchronous CUDA tensor copy requires device-resident tensors".into(),
        ));
    }
    check_cuda_value(destination, device_id)?;
    check_cuda_value(source, device_id)?;
    #[cfg(feature = "ort-cuda")]
    {
        let bytes = copy_bytes(destination)?;
        if bytes == 0 {
            return Ok(());
        }
        let dst = destination.data_ptr_addr()?;
        let src = source.data_ptr_addr()?;
        if !has_distinct_cuda_ranges(dst, src, bytes)? {
            return Ok(());
        }
        let _guard = cudart::DeviceGuard::set(device_id).map_err(cuda_error)?;
        // SAFETY: caller lifetime and stream ordering, with validated extents.
        unsafe { cudart::memcpy_device_to_device_async(dst, src, bytes) }.map_err(cuda_error)
    }
    #[cfg(not(feature = "ort-cuda"))]
    {
        let _ = device_id;
        Err(ModelIoError::InvalidArgument(
            "asynchronous CUDA copy requires the ort-cuda feature".into(),
        ))
    }
}

/// Run a set of retained transfers and synchronize once, even if a later
/// transfer fails. No destination is published before this returns.
///
/// # Safety
/// The caller must order the last producer before this batch and retain the
/// borrowed bindings across it.
pub(super) unsafe fn copy_cuda_batch<'a>(
    pairs: impl IntoIterator<Item = (&'a Value, &'a Value)>,
    device_id: i32,
    enqueue: bool,
) -> anyhow::Result<()> {
    let mut pairs = pairs.into_iter().peekable();
    if pairs.peek().is_none() {
        return Ok(());
    }
    #[cfg(feature = "ort-cuda")]
    let _guard = cudart::DeviceGuard::set(device_id)?;
    let result = pairs.try_for_each(|(destination, source)| {
        // SAFETY: the pair list borrows both bindings through completion.
        unsafe {
            if enqueue && !source.is_host_resident()? {
                enqueue_cuda_copy(destination, source, device_id)
            } else {
                copy_cuda(destination, source, device_id)
            }
        }
    });
    #[cfg(feature = "ort-cuda")]
    let completion = || cudart::synchronize_default_stream().map_err(anyhow::Error::from);
    #[cfg(not(feature = "ort-cuda"))]
    let completion = || Ok(());
    complete_cuda_copy_batch(result, completion)
}

fn complete_cuda_copy_batch(
    result: Result<()>,
    completion: impl FnOnce() -> anyhow::Result<()>,
) -> anyhow::Result<()> {
    match (result, completion()) {
        (Ok(()), completion) => completion,
        (Err(copy_error), Ok(())) => Err(copy_error.into()),
        (Err(copy_error), Err(fence_error)) => Err(anyhow::anyhow!(
            "CUDA transfer batch failed: {copy_error}; CUDA completion also failed: {fence_error:#}"
        )),
    }
}

/// Materialize a workflow value into a newly allocated Host tensor.
///
/// # Safety
/// A device value must be CUDA-accessible on the selected device and its last
/// writer must complete before this copy.
pub unsafe fn materialize_cuda_on_host(value: &Value, device_id: i32) -> Result<Value> {
    let host = Value::empty(value.shape(), value.dtype())?;
    // SAFETY: the caller established device accessibility and readiness; the
    // CUDA-to-Host copy completes before exposing this new allocation.
    unsafe { copy_cuda(&host, value, device_id)? };
    Ok(host)
}

/// Publish an allocation without initializing it. Callers must fully overwrite
/// its bytes or zero it before passing it on.
#[cfg(feature = "ort-cuda")]
pub(super) fn allocate_cuda(shape: &[i64], dtype: DataType, device_id: i32) -> Result<Value> {
    let bytes = Value::checked_element_count(shape)?
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| {
            ModelIoError::InvalidArgument(format!("tensor {shape:?} byte size overflows usize"))
        })?;
    if bytes == 0 {
        return Err(ModelIoError::InvalidArgument(format!(
            "cannot allocate a device tensor with no elements (shape {shape:?}); an empty \
             tensor has no device address to publish, so build it on the host instead"
        )));
    }
    let allocation = cudart::CudaAllocation::new(device_id, bytes).map_err(cuda_error)?;
    let device_ptr = allocation.device_ptr() as *mut std::ffi::c_void;
    // SAFETY: the exact allocation is attached to the value, including any
    // derived alias, and it lives on the stated device for the entire view.
    unsafe {
        Value::from_external_memory_with_owner(
            device_ptr,
            bytes,
            shape,
            dtype,
            &MemoryPlacement::cuda(device_id),
            Box::new(allocation),
        )
    }
}

/// # Safety
/// The value must own a writable allocation on `device_id`, with no competing
/// use before the zeroing completes on the default stream.
#[cfg(feature = "ort-cuda")]
pub(super) unsafe fn zero_cuda(value: &Value, device_id: i32) -> Result<()> {
    check_cuda_value(value, device_id)?;
    let bytes = Value::checked_element_count(value.shape())?
        .checked_mul(value.dtype().byte_size())
        .ok_or_else(|| {
            ModelIoError::InvalidArgument("device zero-fill byte size overflows usize".into())
        })?;
    if bytes == 0 {
        return Ok(());
    }
    let _guard = cudart::DeviceGuard::set(device_id).map_err(cuda_error)?;
    // SAFETY: the caller holds this device binding and orders use of its bytes.
    unsafe { cudart::memset_zero(value.data_ptr_addr()?, bytes) }.map_err(cuda_error)
}

#[cfg(test)]
mod tests {
    use super::*;

    struct OtherDevice([i64; 2]);

    impl nxrt_model_io::ForeignTensorStorage for OtherDevice {
        fn data_ptr(&self) -> Result<*mut std::ffi::c_void> {
            Ok(self.0.as_ptr().cast_mut().cast())
        }

        fn is_host_resident(&self) -> Result<bool> {
            Ok(false)
        }

        fn device_id(&self) -> Result<i32> {
            Ok(0)
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn workflow_copy_refuses_non_cuda_storage_with_matching_ordinal() {
        // SAFETY: this test storage owns exactly two contiguous Int64s; it
        // exposes no Host or CUDA capability and must not reach a copy.
        let source = unsafe {
            Value::from_foreign_storage(
                vec![2],
                nxrt_model_io::DataType::Int64,
                Box::new(OtherDevice([4, 8])),
            )
        }
        .unwrap();
        let destination = Value::from_slice_i64(&[-1, -1], &[2]).unwrap();
        assert_eq!(source.device_id().unwrap(), 0);
        assert!(super::super::device_ops::residency_of(&source).is_err());
        // SAFETY: both owners remain live and there are no concurrent accesses.
        let error = unsafe { copy_cuda(&destination, &source, 0) }.unwrap_err();
        assert!(error.to_string().contains("needs CUDA backing"));
        assert_eq!(destination.to_vec_i64().unwrap(), [-1, -1]);
    }

    #[test]
    fn workflow_copy_keeps_host_destination_and_rejects_mismatched_geometry() {
        let destination = Value::from_slice_i64(&[-1, -1], &[2]).unwrap();
        let source = Value::from_slice_i64(&[4, 8], &[2]).unwrap();
        let address = destination.data_ptr_addr().unwrap();
        // SAFETY: both host values remain live and are not accessed concurrently.
        unsafe { copy_cuda(&destination, &source, 0) }.unwrap();
        assert_eq!(destination.data_ptr_addr().unwrap(), address);
        assert_eq!(destination.to_vec_i64().unwrap(), [4, 8]);

        let reshaped = Value::from_slice_i64(&[7, 9], &[1, 2]).unwrap();
        // SAFETY: these are distinct owned host buffers.
        let error = unsafe { copy_cuda(&destination, &reshaped, 0) }.unwrap_err();
        assert!(error.to_string().contains("requires identical tensors"));
        assert_eq!(destination.to_vec_i64().unwrap(), [4, 8]);
    }

    #[cfg(feature = "ort-cuda")]
    #[test]
    fn workflow_cuda_copy_range_rejects_partial_overlap_but_allows_disjoint_views() {
        assert!(!has_distinct_cuda_ranges(64, 64, 16).unwrap());
        assert!(has_distinct_cuda_ranges(80, 64, 16).unwrap());
        let error = has_distinct_cuda_ranges(64, 72, 16).unwrap_err();
        assert!(error.to_string().contains("buffers overlap"));
    }

    #[test]
    fn workflow_copy_batch_fences_even_if_a_later_copy_fails() {
        let mut fenced = false;
        let err = complete_cuda_copy_batch(
            Err(ModelIoError::InvalidArgument("second copy failed".into())),
            || {
                fenced = true;
                anyhow::bail!("completion failed");
            },
        )
        .unwrap_err();
        assert!(fenced);
        assert!(err.to_string().contains("second copy failed"));
        assert!(err.to_string().contains("completion failed"));
    }
}
