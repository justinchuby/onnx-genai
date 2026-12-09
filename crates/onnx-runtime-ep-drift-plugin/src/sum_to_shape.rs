use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape};

use super::{
    Backend, DeviceGraph, diagnostic,
    region::builder::{Builder, ReductionPrimitive, WordFormat},
    word_buffer::with_word_buffers,
};

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain == "pkg.onnax" && node.op_type == "SumToShape" && opset == 1
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift SumToShape: {reason}"))
}

fn storage(dtype: DataType) -> Option<Option<WordFormat>> {
    match dtype {
        DataType::Float32 => Some(None),
        DataType::Float16 => Some(Some(WordFormat::Float16)),
        DataType::BFloat16 => Some(Some(WordFormat::BFloat16)),
        _ => None,
    }
}

pub(super) fn admit(node: &Node, shapes: &[Shape], types: &[DataType]) -> Result<()> {
    if !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || !node.attributes.is_empty()
    {
        return Err(failure(
            "expected a gradient, target shape, and one output with no attributes",
        ));
    }
    if !matches!(types, [grad, DataType::Int64] if storage(*grad).is_some()) {
        return Err(failure(
            "expected FP32, FP16 or BF16 gradient and INT64 target shape",
        ));
    }
    if !matches!(shapes, [grad, target] if matches!(target.as_slice(), [len]
        if len.as_static().is_none_or(|len| len <= grad.len())))
    {
        return Err(failure(
            "target shape must be a vector no longer than the gradient rank",
        ));
    }
    Ok(())
}

pub(super) fn prepare(backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(SumToShape {
        backend,
        compiled: Mutex::new(None),
    })
}

#[derive(PartialEq, Eq)]
struct Plan {
    input_count: i32,
    output_count: i32,
    packed: Option<WordFormat>,
    // Each reduction is the width axis of a contiguous [outer, reduce, inner] view.
    stages: Vec<[i32; 3]>,
}

impl Plan {
    fn new(
        gradient: &TensorView<'_>,
        target: &[usize],
        packed: Option<WordFormat>,
    ) -> Result<Self> {
        let count = |dims: &[usize]| -> Result<usize> {
            if dims.contains(&0) {
                return Ok(0);
            }
            dims.iter()
                .try_fold(1usize, |size, &dim| size.checked_mul(dim))
                .filter(|&size| size <= (i32::MAX - 3) as usize)
                .ok_or_else(|| failure("gradient or target exceeds GPU addressing limits"))
        };
        let leading = gradient
            .shape
            .len()
            .checked_sub(target.len())
            .ok_or_else(|| failure("target rank exceeds gradient rank"))?;
        for (axis, (&desired, &actual)) in target.iter().zip(&gradient.shape[leading..]).enumerate()
        {
            if desired != 1 && desired != actual {
                return Err(failure(format_args!(
                    "target dimension {axis} is {desired}, which cannot broadcast to gradient dimension {actual}"
                )));
            }
        }
        let (input_count, output_count) = (count(gradient.shape)?, count(target)?);
        let mut stages = Vec::new();
        if input_count != 0 && output_count != 0 {
            let (mut outer, mut inner) = (input_count, 1);
            for (axis, &original) in gradient.shape.iter().enumerate().rev() {
                outer /= original;
                let dimension = axis.checked_sub(leading).map_or(1, |i| target[i]);
                if original != dimension {
                    stages.push([outer as i32, original as i32, inner as i32]);
                }
                inner *= dimension;
            }
        }
        Ok(Self {
            input_count: input_count as i32,
            output_count: output_count as i32,
            packed,
            stages,
        })
    }

    fn compile(&self, backend: &Arc<Backend>) -> Result<DeviceGraph> {
        let mut builder = Builder::new(&backend.builder_api)?;
        let handle = if self.input_count == 0 {
            // The empty input binds a single zero word supplied by with_word_buffers.
            const FILL: &str = r#"
MAIN_FUNCTION($0) {
    int slice = ucl::GetGlobalId<2>();
    if (slice >= args.output.Slices()) return;
    args.output.Write(ucl::Init<VECTOR_TYPE>(args.placeholder.Read(0, 0, 0).x), 0, 0, slice);
}
"#;
            let scalar = [1, 1, 1, 1];
            let output = if self.packed.is_some() {
                let placeholder = builder.word_input(scalar)?;
                builder.named_word_shader(
                    [(c"placeholder", placeholder)],
                    [1, 1, 1, (self.output_count + 1) / 2],
                    None,
                    &FILL.replace("VECTOR_TYPE", "int4"),
                )?
            } else {
                let placeholder = builder.float_input(scalar)?;
                builder.named_shader(
                    [(c"placeholder", placeholder)],
                    [1, 1, 1, self.output_count],
                    &FILL.replace("VECTOR_TYPE", "float4"),
                )?
            };
            builder.finish(&[output])?
        } else {
            let mut value = builder.flat_float_input(self.input_count, self.packed)?;
            for &[outer, reduced, inner] in &self.stages {
                let view = builder.reshape(value, [1, outer, reduced, inner])?;
                value = builder.reduce(view, ReductionPrimitive::Sum, 1 << 2)?;
            }
            let result = builder.reshape(value, [1, 1, 1, self.output_count])?;
            builder.finish_flat_float(result, self.output_count, self.packed)?
        };
        Ok(DeviceGraph {
            backend: Arc::clone(backend),
            handle,
        })
    }
}

struct SumToShape {
    backend: Arc<Backend>,
    compiled: Mutex<Option<(Plan, DeviceGraph)>>,
}

impl Kernel for SumToShape {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [gradient, shape] = inputs else {
            return Err(failure("expected gradient and target shape inputs"));
        };
        let [output] = outputs else {
            return Err(failure("expected exactly one output"));
        };
        let dtype = storage(gradient.dtype)
            .ok_or_else(|| failure("gradient must be FP32, FP16 or BF16"))?;
        if [gradient, shape].iter().any(|input| {
            input.is_absent() || !input.is_contiguous() || !input.device.is_host_accessible()
        }) || output.is_absent()
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
            || output.dtype != gradient.dtype
            || shape.dtype != DataType::Int64
            || shape.shape.len() != 1
        {
            return Err(failure(
                "expected dense, host-accessible gradient, INT64 shape vector and matching output",
            ));
        }
        gradient.validate()?;
        shape.validate()?;
        output.validate()?;
        let target = if shape.shape[0] == 0 {
            Vec::new()
        } else {
            let pointer = shape.data_ptr::<i64>();
            if !pointer.is_aligned() {
                return Err(failure("target shape requires aligned INT64 elements"));
            }
            // SAFETY: the validated tensor is a dense vector of INT64 values.
            unsafe { std::slice::from_raw_parts(pointer, shape.shape[0]) }
                .iter().enumerate()
                .map(|(i, &dimension)| {
                    i32::try_from(dimension).ok().filter(|&value| value >= 0)
                        .map(|value| value as usize)
                        .ok_or_else(|| failure(format_args!(
                            "target dimension {i} must be a nonnegative int32 value; got {dimension}"
                        )))
                })
                .collect::<Result<Vec<_>>>()?
        };
        let plan = Plan::new(gradient, &target, dtype)?;
        if output.shape != target {
            return Err(failure(format_args!(
                "output shape {:?} must match target {target:?}",
                output.shape
            )));
        }
        let out_bytes = output.byte_size();
        if out_bytes == 0 {
            return Ok(());
        }
        let destination = output.data_ptr_mut::<u8>();
        if plan.input_count == plan.output_count && plan.stages.is_empty() {
            // SAFETY: the validated gradient and output cover the same number of bytes.
            // This is an identity view, so the data preserve every original bit.
            unsafe { std::ptr::copy(gradient.data_ptr::<u8>(), destination, out_bytes) };
            return Ok(());
        }
        let source = if gradient.byte_size() == 0 {
            &[]
        } else {
            // SAFETY: the gradient is a validated, nonempty dense host tensor.
            unsafe { std::slice::from_raw_parts(gradient.data_ptr::<u8>(), gradient.byte_size()) }
        };
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| failure("compiled graph lock is poisoned"))?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((key, graph)) if *key == plan => graph,
            _ => {
                let graph = plan.compile(&self.backend)?;
                &cache.insert((plan, graph)).1
            }
        };
        // SAFETY: the output is validated for this byte count; word staging handles alignment
        // and the zero placeholder for an empty gradient.
        unsafe {
            with_word_buffers(source, destination, out_bytes, |src, dst| {
                let result = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    [src.cast()].as_ptr(),
                    [dst.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if result != 0 {
                    Err(diagnostic("execute SumToShape", &error))
                } else {
                    Ok(())
                }
            })
        }
    }
}
