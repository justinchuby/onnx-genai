use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::DataType;

use super::{
    Backend, DeviceGraph, SQRT_CODE, diagnostic, drift_shape, validate_disjoint_buffers,
    word_buffer::with_word_buffers,
};

pub(super) type Compile = unsafe extern "C" fn(u32, i32, *mut c_char, usize) -> *mut c_void;

fn elements(shapes: &[Vec<usize>]) -> Option<i32> {
    let [shape] = shapes else { return None };
    drift_shape(shapes)?;
    let count = shape
        .iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim))?;
    let count = i32::try_from(count).ok()?;
    (count > 0 && count <= (i32::MAX - 3) / 4).then_some(count)
}

pub(super) fn supports(op: u32, shapes: &[Vec<usize>], dtypes: &[DataType]) -> bool {
    cfg!(target_endian = "little")
        && op == SQRT_CODE
        && dtypes == [DataType::Float16]
        && elements(shapes).is_some()
}

pub(super) fn prepare(
    op: u32,
    shapes: &[Vec<usize>],
    backend: Arc<Backend>,
    fp32: Box<dyn Kernel>,
) -> Box<dyn Kernel> {
    let Some(count) =
        elements(shapes).filter(|_| cfg!(target_endian = "little") && op == SQRT_CODE)
    else {
        return fp32;
    };
    Box::new(PackedUnary {
        op,
        shape: shapes[0].clone(),
        count,
        backend,
        fp32,
        compiled: Mutex::new(None),
    })
}

struct PackedUnary {
    op: u32,
    shape: Vec<usize>,
    count: i32,
    backend: Arc<Backend>,
    fp32: Box<dyn Kernel>,
    compiled: Mutex<Option<DeviceGraph>>,
}

impl Kernel for PackedUnary {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs
            .first()
            .is_some_and(|input| input.dtype == DataType::Float32)
        {
            return self.fp32.execute(inputs, outputs);
        }
        let invalid = || {
            EpError::KernelFailed(format!(
                "ML Drift Sqrt requires matching dense host FP16 tensors with shape {:?}; use supported tensors or enable CPU fallback",
                self.shape
            ))
        };
        let ([input], [output]) = (inputs, outputs) else {
            return Err(invalid());
        };
        if input.dtype != DataType::Float16
            || output.dtype != input.dtype
            || input.shape != self.shape
            || output.shape != self.shape
            || input.is_absent()
            || output.is_absent()
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(invalid());
        }
        input.validate()?;
        output.validate()?;
        let source = input.data_ptr::<u8>();
        let destination = output.data_ptr_mut::<u8>();
        if source.is_null() || destination.is_null() {
            return Err(invalid());
        }
        validate_disjoint_buffers(
            "FP16 Sqrt",
            source,
            input.byte_size(),
            destination,
            output.byte_size(),
        )?;
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(
                "ML Drift Sqrt graph lock is poisoned; recreate the Session".into(),
            )
        })?;
        let mut error = [0; 1024];
        if compiled.is_none() {
            // SAFETY: the opcode and element count were validated at admission.
            let handle = unsafe {
                (self.backend.compile_packed_unary)(
                    self.op,
                    self.count,
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            *compiled = Some(DeviceGraph {
                handle: NonNull::new(handle)
                    .ok_or_else(|| diagnostic("compile FP16 Sqrt", &error))?,
                backend: Arc::clone(&self.backend),
            });
        }
        let graph = compiled.as_ref().ok_or_else(invalid)?;
        // SAFETY: the validated host input covers these bytes and is disjoint from the output.
        let bytes = unsafe { std::slice::from_raw_parts(source, input.byte_size()) };
        // SAFETY: the validated output is writable and remains live through the synchronous run.
        unsafe {
            with_word_buffers(bytes, destination, output.byte_size(), |src, dst| {
                let status = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    [src.cast()].as_ptr(),
                    [dst.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if status != 0 {
                    return Err(diagnostic("execute FP16 Sqrt", &error));
                }
                Ok(())
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_sqrt_admission_requires_fp16_and_representable_shape() {
        assert_eq!(
            supports(SQRT_CODE, &[vec![1, 2, 1, 3, 5]], &[DataType::Float16]),
            cfg!(target_endian = "little")
        );
        assert!(!supports(SQRT_CODE, &[vec![3]], &[DataType::BFloat16]));
        assert!(!supports(SQRT_CODE, &[vec![0]], &[DataType::Float16]));
        assert!(!supports(
            SQRT_CODE,
            &[vec![(i32::MAX as usize / 4) + 1]],
            &[DataType::Float16]
        ));
        assert!(!supports(0, &[vec![3]], &[DataType::Float16]));
    }
}
