use super::{WIN_PART, emit_float_node, emit_node, int64_vector};
use crate::{Attribute, DataType, Graph, Node, ValueId};

fn reshape_args(graph: &mut Graph, input: ValueId, dims: &[usize]) -> Vec<Option<ValueId>> {
    let dims = int64_vector(graph, &dims.iter().map(|&n| n as i64).collect::<Vec<_>>());
    vec![Some(input), Some(dims)]
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(input)], [Some(output)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return Err(format!("provide {} one input and one output", node.op_type));
    };
    let partition = node.op_type == WIN_PART;
    let x = graph.value(*input);
    let target = graph.value(*output);
    if x.dtype() != DataType::Float32
        || !matches!(target.dtype(), DataType::Float32 | DataType::Undefined)
    {
        return Err(format!("{} requires FLOAT input and output", node.op_type));
    }
    let static_extent = |d: &crate::Dim| d.as_static().filter(|&n| n > 0 && n <= i32::MAX as usize);
    let shape: Vec<_> = x
        .tensor_shape()
        .and_then(|dims| dims.iter().map(static_extent).collect())
        .ok_or_else(|| {
            format!(
                "declare {} input with positive static INT32 dimensions",
                node.op_type
            )
        })?;
    let positive = |name| {
        node.attr(name)
            .and_then(Attribute::as_int)
            .and_then(|n| i32::try_from(n).ok())
            .filter(|&n| n > 0)
            .map(|n| n as usize)
            .ok_or_else(|| format!("declare {} {name} as a positive INT32", node.op_type))
    };
    let window = positive("window_size")?;
    let (height, width, channels) = match (partition, shape.as_slice()) {
        (true, &[height, width, channels]) if node.attributes.len() == 1 => (height, width, channels),
        (false, &[_, wh, ww, channels]) if wh == window && ww == window && node.attributes.len() == 3 =>
            (positive("height")?, positive("width")?, channels),
        _ if partition => return Err("WinPart requires X [H,W,C] and only the window_size attribute".into()),
        _ => return Err("WinUnpart requires X [num_windows,window_size,window_size,C] and window_size, height, width attributes".into()),
    };
    let rows = height.div_ceil(window);
    let columns = width.div_ceil(window);
    let padded_h = rows * window;
    let padded_w = columns * window;
    crate::checked_numel(&[padded_h, padded_w, channels])
        .filter(|&n| n <= i32::MAX as usize - 3)
        .ok_or("padded window extent exceeds INT32; reduce the image or window dimensions")?;
    let windows = [rows * columns, window, window, channels];
    let image = [height, width, channels];
    if !partition && shape != windows {
        return Err(format!(
            "WinUnpart input {shape:?} must have window shape {windows:?} for output {image:?}"
        ));
    }
    let expected = if partition {
        windows.as_slice()
    } else {
        image.as_slice()
    };
    if target.tensor_shape().is_some_and(|dims| {
        dims.len() != expected.len()
            || dims
                .iter()
                .zip(expected)
                .any(|(d, &n)| d.as_static().is_some_and(|v| v != n))
    }) {
        return Err(format!(
            "declare {} output with shape {expected:?}",
            node.op_type
        ));
    }

    let padded = padded_h != height || padded_w != width;
    let input = if partition && padded {
        let dims = int64_vector(
            graph,
            &[
                0,
                0,
                0,
                (padded_h - height) as i64,
                (padded_w - width) as i64,
                0,
            ],
        );
        emit_float_node(graph, "Pad", 13, vec![Some(*input), Some(dims)])
    } else {
        *input
    };
    let packed_width = window * channels;
    let tiles = if partition {
        [rows, window, columns, packed_width]
    } else {
        [rows, columns, window, packed_width]
    };
    let view = reshape_args(graph, input, &tiles);
    let view = emit_float_node(graph, "Reshape", 14, view);
    let reordered = emit_node(
        graph,
        "Transpose",
        13,
        vec![Some(view)],
        DataType::Float32,
        [("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
    );
    let mut result = if !partition && padded {
        let view = reshape_args(graph, reordered, &[padded_h, padded_w, channels]);
        let image = emit_float_node(graph, "Reshape", 14, view);
        let starts = int64_vector(graph, &[0, 0]);
        let ends = int64_vector(graph, &[height as i64, width as i64]);
        let axes = int64_vector(graph, &[0, 1]);
        let mut crop = Node::new(
            node.id,
            "Slice",
            vec![Some(image), Some(starts), Some(ends), Some(axes)],
            vec![*output],
        );
        crop.version = Some(13);
        crop
    } else {
        let view = reshape_args(graph, reordered, expected);
        let mut reshape = Node::new(node.id, "Reshape", view, vec![*output]);
        reshape.version = Some(14);
        reshape
    };
    result.name.clone_from(&node.name);
    Ok(result)
}
