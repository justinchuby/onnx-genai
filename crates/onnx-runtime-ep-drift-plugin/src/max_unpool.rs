//! Deterministic, bit-preserving MaxUnpool.

use std::sync::Arc;

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Node, max_unpool as rules};

use super::{Backend, word_gather::WordGather};

pub(super) fn prepare(
    node: &Node,
    opset: u64,
    rank: usize,
    backend: Arc<Backend>,
) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(MaxUnpool {
        geometry: rules::Geometry::from_node(node, rank).map_err(EpError::KernelFailed)?,
        opset,
        gather: WordGather::new(backend),
    }))
}

struct MaxUnpool {
    geometry: rules::Geometry,
    opset: u64,
    gather: WordGather,
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift MaxUnpool: {reason}"))
}

impl Kernel for MaxUnpool {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([data, indices, rest @ ..], [output]) = (inputs, outputs) else {
            return Err(failure(
                "expected X, I, optional output_shape and one output",
            ));
        };
        if rest.len() > 1
            || data.is_absent()
            || indices.is_absent()
            || output.is_absent()
            || inputs
                .iter()
                .filter(|input| !input.is_absent())
                .any(|input| !input.is_contiguous() || !input.device.is_host_accessible())
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
        {
            return Err(failure(
                "expected dense host data, indices, shape controls and output",
            ));
        }
        let width = rules::element_bytes(self.opset, data.dtype).map_err(EpError::KernelFailed)?;
        rules::validate_i64("I", indices.dtype).map_err(EpError::KernelFailed)?;
        rules::validate_indices_shape(data.shape, indices.shape).map_err(EpError::KernelFailed)?;
        for input in inputs.iter().filter(|input| !input.is_absent()) {
            input.validate()?;
        }
        output.validate()?;
        let explicit = rest
            .first()
            .filter(|input| !input.is_absent())
            .map(|input| {
                rules::validate_i64("output_shape", input.dtype).map_err(EpError::KernelFailed)?;
                rules::validate_control_shape(data.shape.len(), input.shape)
                    .map_err(EpError::KernelFailed)?;
                // SAFETY: the validated dense control holds one INT64 per input dimension.
                Ok::<_, EpError>(
                    (0..data.shape.len())
                        .map(|i| unsafe { input.data_ptr::<i64>().add(i).read_unaligned() })
                        .collect::<Vec<_>>(),
                )
            })
            .transpose()?;
        let expected = self
            .geometry
            .output_shape(data.shape, explicit.as_deref())
            .map_err(EpError::KernelFailed)?;
        if output.shape != expected || output.dtype != data.dtype {
            return Err(failure(format_args!(
                "output is {:?} {:?}; expected {:?} {expected:?}",
                output.dtype, output.shape, data.dtype
            )));
        }
        let bytes_in =
            rules::checked_bytes("X", data.shape, width).map_err(EpError::KernelFailed)?;
        let bytes_out =
            rules::checked_bytes("output", &expected, width).map_err(EpError::KernelFailed)?;
        let inputs_count = bytes_in / width;
        let outputs_count = bytes_out / width;
        let bound = (i32::MAX - 3) as usize;
        if inputs_count > bound || outputs_count > bound {
            return Err(failure("element count exceeds the GPU index range"));
        }
        if outputs_count == 0 && inputs_count == 0 {
            return Ok(());
        }
        let mut lookup = Vec::new();
        lookup.try_reserve_exact(outputs_count).map_err(|error| {
            failure(format_args!(
                "cannot allocate index table for {outputs_count} output elements: {error}"
            ))
        })?;
        lookup.resize(outputs_count, -1i32);
        for source in 0..inputs_count {
            // SAFETY: I is dense INT64 with the validated shape of X.
            let index = unsafe { indices.data_ptr::<i64>().add(source).read_unaligned() };
            let target = usize::try_from(index).ok().filter(|&index| index < outputs_count)
                .ok_or_else(|| failure(format_args!("I[{source}]={index} is outside [0, {outputs_count}); supply flat output indices")))?;
            lookup[target] = source as i32;
        }

        // SAFETY: the dense tensor views were validated before resolving storage lengths.
        let input = if bytes_in == 0 {
            &[]
        } else {
            unsafe { std::slice::from_raw_parts(data.data_ptr::<u8>(), bytes_in) }
        };
        let output_bytes =
            unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<u8>(), bytes_out) };
        self.gather
            .run(input, output_bytes, [1, inputs_count, 1], &lookup, width)
    }
}
