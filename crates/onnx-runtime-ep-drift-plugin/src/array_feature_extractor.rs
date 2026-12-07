use std::sync::Arc;

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node, Shape};

use super::{Backend, word_gather::WordGather};

pub(super) fn matches(node: &Node, opset: u64) -> bool {
    node.domain == "ai.onnx.ml" && opset >= 1 && node.op_type == "ArrayFeatureExtractor"
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift ArrayFeatureExtractor: {reason}"))
}

fn data_width(dtype: DataType) -> Option<usize> {
    match dtype {
        DataType::Float32 | DataType::Int32 => Some(4),
        DataType::Float64 | DataType::Int64 => Some(8),
        _ => None,
    }
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    if !node.attributes.is_empty()
        || !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
        || !matches!(node.outputs.as_slice(), [Some(_)])
    {
        return Err(failure(
            "expects data, indices and a single output without attributes",
        ));
    }
    let ([data, _], [dtype, DataType::Int64]) = (shapes, dtypes) else {
        return Err(failure("expects numeric data and INT64 indices"));
    };
    if data.is_empty() || data_width(*dtype).is_none() {
        return Err(failure(
            "data must have a trailing feature axis and fixed numeric type",
        ));
    }
    Ok(())
}

pub(super) fn prepare(backend: Arc<Backend>) -> Box<dyn Kernel> {
    Box::new(ExtractFeatures(WordGather::new(backend)))
}

struct ExtractFeatures(WordGather);

impl Kernel for ExtractFeatures {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([data, indices], [output]) = (inputs, outputs) else {
            return Err(failure("expects data, indices and one output"));
        };
        let Some((&feature_count, prefix)) = data.shape.split_last() else {
            return Err(failure("data must have a trailing feature axis"));
        };
        let width = data_width(data.dtype).ok_or_else(|| failure("unsupported data dtype"))?;
        if data.is_absent()
            || indices.is_absent()
            || output.is_absent()
            || indices.dtype != DataType::Int64
            || output.dtype != data.dtype
            || !data.is_contiguous()
            || !indices.is_contiguous()
            || !output.is_contiguous()
            || !data.device.is_host_accessible()
            || !indices.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(failure(
                "expects dense host numeric data, INT64 indices, and an output matching the data dtype",
            ));
        }
        data.validate()?;
        indices.validate()?;
        output.validate()?;
        let outer = prefix
            .iter()
            .try_fold(1usize, |count, dim| count.checked_mul(*dim))
            .ok_or_else(|| failure("data shape exceeds the supported element count"))?;
        let selected = indices.byte_size() / size_of::<i64>();
        if selected == 0 {
            return Err(failure("indices must contain at least one feature index"));
        }
        let mut expected = if prefix.is_empty() {
            vec![1]
        } else {
            prefix.to_vec()
        };
        expected.push(selected);
        if output.shape != expected {
            return Err(failure(format_args!(
                "output shape {:?} must be {expected:?}",
                output.shape
            )));
        }
        // Validate the input control tensor and narrow indices before GPU gather.
        // Payload values and output bytes are kept in the existing word gather.
        let bytes =
            unsafe { std::slice::from_raw_parts(indices.data_ptr::<u8>(), indices.byte_size()) };
        let lookup = bytes.chunks_exact(size_of::<i64>()).enumerate().map(|(slot, word)| {
            let mut bytes = [0; 8];
            bytes.copy_from_slice(word);
            let index = i64::from_ne_bytes(bytes);
            usize::try_from(index).ok()
                .filter(|&index| index < feature_count)
                .and_then(|index| i32::try_from(index).ok())
                .ok_or_else(|| failure(format_args!("indices[{slot}]={index} is outside 0..{feature_count} or the GPU index range")))
        }).collect::<Result<Vec<_>>>()?;
        if outer == 0 {
            return Ok(());
        }
        // SAFETY: nonempty validated contiguous host buffers live through the synchronous gather.
        let data = unsafe { std::slice::from_raw_parts(data.data_ptr::<u8>(), data.byte_size()) };
        let output_len = output.byte_size();
        let output =
            unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<u8>(), output_len) };
        self.0
            .run(data, output, [outer, feature_count, 1], &lookup, width)
    }
}
