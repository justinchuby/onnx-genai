use super::{emit_float_node, emit_node, inline_constant, int64_vector};
use crate::{Attribute, DataType, Graph, Node, ValueId};

fn reshape(graph: &mut Graph, input: ValueId, dims: &[i64]) -> ValueId {
    let shape = int64_vector(graph, dims);
    emit_float_node(graph, "Reshape", 14, vec![Some(input), Some(shape)])
}

fn cast_attributes(dtype: DataType) -> [(&'static str, Attribute); 1] {
    [("to", Attribute::Int(i64::from(dtype.to_onnx())))]
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(input)], [Some(output)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return Err("provide Col2Im1d columns and one reconstructed output".into());
    };
    let value = graph.value(*input);
    let dtype = value.dtype();
    let output_value = graph.value(*output);
    if !matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) || (output_value.dtype() != dtype && output_value.dtype() != DataType::Undefined)
    {
        return Err("Col2Im1d input and output must share FLOAT, FLOAT16 or BFLOAT16".into());
    }
    let static_extent = |d: &crate::Dim| {
        d.as_static()
            .and_then(|n| i32::try_from(n).ok())
            .filter(|&n| n > 0)
            .map(i64::from)
    };
    let Some([frames, patch]) = value.tensor_shape().and_then(|shape| {
        let [frames, patch] = shape.as_slice() else {
            return None;
        };
        Some([static_extent(frames)?, static_extent(patch)?])
    }) else {
        return Err("declare Col2Im1d input [frames, channels * kernel_width] with positive static INT32 dimensions".into());
    };
    for name in node.attributes.keys() {
        if !matches!(name.as_str(), "stride" | "channels" | "padding") {
            return Err(format!("remove unsupported Col2Im1d attribute {name:?}"));
        }
    }
    let integer = |name, default, minimum| {
        node.attr(name)
            .map_or(default, Attribute::as_int)
            .filter(|&n| n >= minimum && i32::try_from(n).is_ok())
            .ok_or_else(|| format!("declare Col2Im1d {name} as INT32 >= {minimum}"))
    };
    let stride = integer("stride", Some(1), 1)?;
    let channels = integer("channels", None, 1)?;
    let padding = integer("padding", Some(0), 0)?;
    if patch % channels != 0 {
        return Err(format!(
            "Col2Im1d patch width {patch} must be a multiple of channels {channels}"
        ));
    }
    let kernel = patch / channels;
    let samples = (frames - 1) * stride + kernel - 2 * padding;
    if samples <= 0 || samples > i64::from(i32::MAX) {
        return Err(format!(
            "Col2Im1d output width {samples} must be positive and fit INT32; adjust frame count, stride or padding"
        ));
    }
    let expected = [channels, samples];
    if output_value.tensor_shape().is_some_and(|shape| {
        shape.len() != expected.len()
            || shape
                .iter()
                .zip(expected)
                .any(|(d, n)| d.as_static().is_some_and(|v| v != n as usize))
    }) {
        return Err(format!("declare Col2Im1d output with shape {expected:?}"));
    }

    let overlap = ((kernel - 1) / stride + 1).min(frames);
    let sentinel = frames * kernel;
    let max_elements = i64::from(i32::MAX) - 3;
    if channels * (sentinel + 1) > max_elements
        || (channels * samples)
            .checked_mul(overlap)
            .is_none_or(|count| count > max_elements)
    {
        return Err("Col2Im1d gather extent exceeds INT32; reduce frame count or overlap".into());
    }
    // Gather only the windows able to contribute to each sample, in frame
    // order. Padding and holes between windows use one zero sentinel.
    let mut indices = Vec::new();
    indices
        .try_reserve_exact((samples * overlap) as usize * size_of::<i64>())
        .map_err(|_| "cannot allocate Col2Im1d overlap indices; reduce frame count or overlap")?;
    for sample in 0..samples {
        let position = sample + padding;
        let first = (position - kernel + 1 + stride - 1)
            .div_euclid(stride)
            .max(0);
        let last = (position / stride).min(frames - 1);
        for offset in 0..overlap {
            let frame = first + offset;
            let index = if frame <= last {
                frame * kernel + position - frame * stride
            } else {
                sentinel
            };
            indices.extend_from_slice(&index.to_le_bytes());
        }
    }
    let indices = inline_constant(
        graph,
        DataType::Int64,
        vec![samples as usize, overlap as usize],
        indices,
    );
    let columns = if dtype == DataType::Float32 {
        *input
    } else {
        emit_node(
            graph,
            "Cast",
            13,
            vec![Some(*input)],
            DataType::Float32,
            cast_attributes(DataType::Float32),
        )
    };
    let columns = reshape(graph, columns, &[frames, channels, kernel]);
    let channel_major = emit_node(
        graph,
        "Transpose",
        13,
        vec![Some(columns)],
        DataType::Float32,
        [("perm", Attribute::Ints(vec![1, 0, 2]))],
    );
    let flat = reshape(graph, channel_major, &[channels, sentinel]);
    let padding = int64_vector(graph, &[0, 0, 0, 1]);
    let padded = emit_float_node(graph, "Pad", 13, vec![Some(flat), Some(padding)]);
    let windows = emit_node(
        graph,
        "Gather",
        13,
        vec![Some(padded), Some(indices)],
        DataType::Float32,
        [("axis", Attribute::Int(1))],
    );
    let axes = int64_vector(graph, &[2]);
    let mut result = if dtype == DataType::Float32 {
        let mut sum = Node::new(
            node.id,
            "ReduceSum",
            vec![Some(windows), Some(axes)],
            vec![*output],
        );
        sum.attributes.insert("keepdims".into(), Attribute::Int(0));
        sum
    } else {
        let sum = emit_node(
            graph,
            "ReduceSum",
            13,
            vec![Some(windows), Some(axes)],
            DataType::Float32,
            [("keepdims", Attribute::Int(0))],
        );
        let mut cast = Node::new(node.id, "Cast", vec![Some(sum)], vec![*output]);
        cast.attributes
            .extend(cast_attributes(dtype).map(|(name, value)| (name.into(), value)));
        cast
    };
    result.version = Some(13);
    result.name.clone_from(&node.name);
    Ok(result)
}
