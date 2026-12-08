use std::{
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::DataType;

use super::{
    ADD_CODE, Backend, DIV_CODE, DeviceGraph, MUL_CODE, POW_CODE, SUB_CODE, broadcast_shape,
    diagnostic, drift_shape, validate_disjoint_buffers,
    word_buffer::{WordInput, with_word_output},
};

pub(super) type Compile =
    unsafe extern "C" fn(u32, *const i32, *const i32, i32, *mut c_char, usize) -> *mut c_void;

struct Geometry {
    left: [i32; 4],
    right: [i32; 4],
    output: Vec<usize>,
}

fn geometry(shapes: &[Vec<usize>]) -> Option<Geometry> {
    let [left, right] = shapes else {
        return None;
    };
    let geometry = if left == right {
        drift_shape(shapes)?;
        let count = left
            .iter()
            .try_fold(1usize, |count, &dim| count.checked_mul(dim))?;
        let count = i32::try_from(count).ok()?;
        Geometry {
            left: [1, 1, 1, count],
            right: [1, 1, 1, count],
            output: left.clone(),
        }
    } else {
        let broadcast = broadcast_shape(shapes)?;
        Geometry {
            left: broadcast.left,
            right: broadcast.right,
            output: broadcast.output,
        }
    };
    for shape in [left, right, &geometry.output] {
        let count = shape
            .iter()
            .try_fold(1usize, |count, &dim| count.checked_mul(dim))?;
        if count == 0 || count > ((i32::MAX - 3) / 4) as usize {
            return None;
        }
    }
    Some(geometry)
}

fn supports_opcode(op: u32) -> bool {
    matches!(op, ADD_CODE | SUB_CODE | MUL_CODE | DIV_CODE | POW_CODE)
}

pub(super) fn supports(op: u32, shapes: &[Vec<usize>], dtypes: &[DataType]) -> bool {
    cfg!(target_endian = "little")
        && supports_opcode(op)
        && (matches!(dtypes, [DataType::Float16, DataType::Float16])
            || matches!(dtypes, [DataType::BFloat16, DataType::BFloat16]) && op != POW_CODE)
        && geometry(shapes).is_some()
}

pub(super) fn prepare(
    op: u32,
    shapes: &[Vec<usize>],
    backend: Arc<Backend>,
    fp32: Box<dyn Kernel>,
) -> Box<dyn Kernel> {
    let Some(geometry) =
        geometry(shapes).filter(|_| cfg!(target_endian = "little") && supports_opcode(op))
    else {
        return fp32;
    };
    Box::new(PackedBinary {
        op,
        shapes: shapes.to_vec(),
        geometry,
        backend,
        fp32,
        compiled: Mutex::new(None),
    })
}

struct PackedBinary {
    op: u32,
    shapes: Vec<Vec<usize>>,
    geometry: Geometry,
    backend: Arc<Backend>,
    fp32: Box<dyn Kernel>,
    compiled: Mutex<Option<(i32, DeviceGraph)>>,
}

impl Kernel for PackedBinary {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs
            .first()
            .is_some_and(|input| input.dtype == DataType::Float32)
        {
            return self.fp32.execute(inputs, outputs);
        }
        let invalid = || {
            EpError::KernelFailed(format!(
                "ML Drift binary operation requires matching dense host FP16 or BF16 inputs {:?} and output {:?}; use supported shapes and types or enable CPU fallback",
                self.shapes, self.geometry.output
            ))
        };
        let ([left, right], [output]) = (inputs, outputs) else {
            return Err(invalid());
        };
        let storage = match left.dtype {
            DataType::Float16 => 1,
            DataType::BFloat16 if self.op != POW_CODE => 2,
            _ => return Err(invalid()),
        };
        if right.dtype != left.dtype
            || output.dtype != left.dtype
            || left.shape != self.shapes[0]
            || right.shape != self.shapes[1]
            || output.shape != self.geometry.output
            || [left, right].iter().any(|input| {
                input.is_absent() || !input.is_contiguous() || !input.device.is_host_accessible()
            })
            || output.is_absent()
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
        {
            return Err(invalid());
        }
        left.validate()?;
        right.validate()?;
        output.validate()?;
        let output_ptr = output.data_ptr_mut::<u8>();
        let output_bytes = output.byte_size();
        let mut sources = Vec::with_capacity(2);
        for input in [left, right] {
            let source = input.data_ptr::<u8>();
            if source.is_null() || output_ptr.is_null() {
                return Err(invalid());
            }
            validate_disjoint_buffers(
                "binary operation",
                source,
                input.byte_size(),
                output_ptr,
                output_bytes,
            )?;
            // SAFETY: the validated contiguous host view covers these bytes,
            // and the disjoint output remains exclusively borrowed through the run.
            let bytes = unsafe { std::slice::from_raw_parts(source, input.byte_size()) };
            sources.push(WordInput::new(bytes));
        }
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(
                "ML Drift binary graph lock is poisoned; recreate the Session and retry".into(),
            )
        })?;
        let mut error = [0; 1024];
        if compiled
            .as_ref()
            .is_none_or(|(cached, _)| *cached != storage)
        {
            // SAFETY: the shape descriptors, opcode and storage describe validated inputs.
            let handle = unsafe {
                (self.backend.compile_packed_binary)(
                    self.op,
                    self.geometry.left.as_ptr(),
                    self.geometry.right.as_ptr(),
                    storage,
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            let handle = NonNull::new(handle)
                .ok_or_else(|| diagnostic("compile binary operation", &error))?;
            *compiled = Some((
                storage,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let graph = &compiled.as_ref().ok_or_else(invalid)?.1;
        let pointers = [sources[0].as_ptr().cast(), sources[1].as_ptr().cast()];
        // SAFETY: output is validated, disjoint, and lives through the synchronous run.
        unsafe {
            with_word_output(output_ptr, output_bytes, |destination| {
                let status = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    pointers.as_ptr(),
                    [destination.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if status != 0 {
                    return Err(diagnostic("execute binary operation", &error));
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
    fn narrow_binary_admission_requires_matching_types_and_broadcastable_shapes() {
        let shapes = [vec![2, 1, 5], vec![3, 1]];
        if !cfg!(target_endian = "little") {
            assert!(!supports(
                0,
                &shapes,
                &[DataType::Float16, DataType::Float16]
            ));
            return;
        }
        assert!(supports(
            0,
            &shapes,
            &[DataType::Float16, DataType::Float16]
        ));
        assert!(supports(
            0,
            &shapes,
            &[DataType::BFloat16, DataType::BFloat16]
        ));
        assert!(!supports(
            POW_CODE,
            &shapes,
            &[DataType::BFloat16, DataType::BFloat16]
        ));
        assert!(!supports(
            0,
            &shapes,
            &[DataType::Float16, DataType::Float32]
        ));
        assert!(!supports(
            0,
            &[vec![2, 5], vec![3, 5]],
            &[DataType::Float16, DataType::Float16]
        ));
        assert!(!supports(
            0,
            &[vec![0, 5], vec![0, 5]],
            &[DataType::Float16, DataType::Float16]
        ));
        assert!(!supports(
            0,
            &[vec![((i32::MAX - 3) / 4) as usize + 1], vec![]],
            &[DataType::Float16, DataType::Float16]
        ));
    }

    #[test]
    fn equal_high_rank_shapes_are_flattened_without_changing_output() {
        let shape = vec![2, 1, 2, 1, 3];
        let spec = geometry(&[shape.clone(), shape.clone()]).unwrap();
        assert_eq!(spec.left, [1, 1, 1, 12]);
        assert_eq!(spec.right, spec.left);
        assert_eq!(spec.output, shape);
        assert!(geometry(&[vec![1, 2, 1, 2, 3], vec![1]]).is_none());
    }
}
