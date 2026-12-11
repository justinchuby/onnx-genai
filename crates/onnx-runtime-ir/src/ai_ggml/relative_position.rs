use super::{emit_float_node, emit_node, inline_constant, int64_vector};
use crate::{Attribute, DataType, Graph, Node, ValueId};

fn shape(graph: &Graph, id: ValueId, name: &str) -> Result<Vec<usize>, String> {
    graph
        .value(id)
        .tensor_shape()
        .and_then(|dims| {
            dims.iter()
                .map(|d| d.as_static().filter(|&n| n > 0 && n <= i32::MAX as usize))
                .collect()
        })
        .ok_or_else(|| format!("declare {name} with positive static INT32 extents"))
}

fn output(graph: &Graph, id: ValueId, dtype: DataType, expected: &[usize]) -> Result<(), String> {
    let value = graph.value(id);
    if (value.dtype != dtype && value.dtype != DataType::Undefined)
        || value.tensor_shape().is_some_and(|dims| {
            dims.len() != expected.len()
                || dims
                    .iter()
                    .zip(expected)
                    .any(|(dim, &size)| dim.as_static().is_some_and(|actual| actual != size))
        })
    {
        return Err(format!(
            "declare output as {dtype:?} with shape {expected:?}"
        ));
    }
    Ok(())
}

fn reshape_args(graph: &mut Graph, input: ValueId, dims: &[usize]) -> Vec<Option<ValueId>> {
    let shape = int64_vector(graph, &dims.iter().map(|&n| n as i64).collect::<Vec<_>>());
    vec![Some(input), Some(shape)]
}

fn reshape(graph: &mut Graph, input: ValueId, dims: &[usize]) -> ValueId {
    let args = reshape_args(graph, input, dims);
    emit_float_node(graph, "Reshape", 14, args)
}

fn tensor_extent(dims: &[usize]) -> Result<usize, String> {
    crate::checked_numel(dims)
        .filter(|&n| n <= i32::MAX as usize - 3)
        .ok_or_else(|| format!("relative position tensor extent {dims:?} exceeds INT32"))
}

pub(super) fn get(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(input)], [Some(y)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return Err("provide GetRelPos the relative position table and one output".into());
    };
    if !node.attributes.is_empty() || graph.value(*input).dtype != DataType::Float16 {
        return Err("GetRelPos uses a FLOAT16 table and no attributes".into());
    }
    let dims = shape(graph, *input, "GetRelPos table")?;
    let [offsets, channels] = dims.as_slice() else {
        return Err("GetRelPos table must have shape [2*L-1,C]".into());
    };
    if offsets % 2 == 0 {
        return Err(
            "GetRelPos table length must be odd (2*L-1 for equal query and key length L)".into(),
        );
    }
    let size = offsets.div_ceil(2);
    output(graph, *y, DataType::Float16, &[size, size, *channels])?;
    tensor_extent(&[size, size, *channels])?;
    let mut ids = Vec::new();
    ids.try_reserve_exact(size * size * size_of::<i32>())
        .map_err(|_| "cannot allocate GetRelPos lookup table; reduce the grid size")?;
    for q in 0..size {
        for k in 0..size {
            let row = (size - 1 + q - k) as i32;
            ids.extend_from_slice(&row.to_le_bytes());
        }
    }
    let ids = inline_constant(graph, DataType::Int32, vec![size, size], ids);
    let table = emit_node(
        graph,
        "Cast",
        13,
        vec![Some(*input)],
        DataType::Float32,
        [("to", Attribute::Int(i64::from(DataType::Float32.to_onnx())))],
    );
    let gathered = emit_float_node(graph, "Gather", 13, vec![Some(table), Some(ids)]);
    let mut cast = Node::new(node.id, "Cast", vec![Some(gathered)], vec![*y]);
    cast.version = Some(13);
    cast.attributes.insert(
        "to".into(),
        Attribute::Int(i64::from(DataType::Float16.to_onnx())),
    );
    cast.name.clone_from(&node.name);
    Ok(cast)
}

pub(super) fn add(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(base), Some(width), Some(height)], [Some(y)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err(
            "provide AddRelPos attention scores, width and height bias, and one output".into(),
        );
    };
    if !node.attributes.is_empty()
        || [*base, *width, *height]
            .into_iter()
            .any(|id| graph.value(id).dtype != DataType::Float32)
    {
        return Err("AddRelPos uses FLOAT operands and no attributes".into());
    }
    let dims = shape(graph, *width, "AddRelPos width bias")?;
    let &[planes, qh, qw, side] = dims.as_slice() else {
        return Err("AddRelPos biases must have shape [P,QH,QW,S]".into());
    };
    if shape(graph, *height, "AddRelPos height bias")? != dims {
        return Err("AddRelPos width and height bias shapes must match".into());
    }
    tensor_extent(&[planes, qh, qw, side, side])?;
    let queries = qh * qw;
    let scores = [planes, queries, side * side];
    if shape(graph, *base, "AddRelPos attention scores")? != scores {
        return Err(format!(
            "declare AddRelPos attention scores with shape {scores:?}"
        ));
    }
    output(graph, *y, DataType::Float32, &scores)?;
    let wx = reshape(graph, *width, &[planes, queries, 1, side]);
    let hy = reshape(graph, *height, &[planes, queries, side, 1]);
    let base = reshape(graph, *base, &[planes, queries, side, side]);

    // ggml updates a cell's height term first if the height index precedes
    // (or equals) its width index. Preserve that order for FLOAT rounding.
    let mut mask = Vec::new();
    mask.try_reserve_exact(side * side)
        .map_err(|_| "cannot allocate AddRelPos order mask; reduce the key grid size")?;
    for h in 0..side {
        mask.extend((0..side).map(|w| u8::from(h <= w)));
    }
    let mask = inline_constant(graph, DataType::Bool, vec![side, side], mask);
    let first = emit_float_node(graph, "Where", 16, vec![Some(mask), Some(hy), Some(wx)]);
    let second = emit_float_node(graph, "Where", 16, vec![Some(mask), Some(wx), Some(hy)]);
    let sum = emit_float_node(graph, "Add", 14, vec![Some(base), Some(first)]);
    let sum = emit_float_node(graph, "Add", 14, vec![Some(sum), Some(second)]);
    let args = reshape_args(graph, sum, &scores);
    let mut result = Node::new(node.id, "Reshape", args, vec![*y]);
    result.version = Some(14);
    result.name.clone_from(&node.name);
    Ok(result)
}
