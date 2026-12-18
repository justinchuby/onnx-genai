use super::{ACC, emit_node, inline_constant, int64_vector};
use crate::{Attribute, DataType, Graph, Node, NodeId, ValueId};

fn shape(graph: &Graph, id: ValueId, port: &str) -> Result<Vec<usize>, String> {
    graph
        .value(id)
        .tensor_shape()
        .filter(|dims| (1..=4).contains(&dims.len()))
        .and_then(|dims| {
            dims.iter()
                .map(|dim| dim.as_static().filter(|&n| n > 0))
                .collect()
        })
        .ok_or_else(|| format!("declare {port} with one through four positive static dimensions"))
}

fn flatten(graph: &mut Graph, input: ValueId, dtype: DataType, count: usize) -> ValueId {
    let shape = int64_vector(graph, &[count as i64]);
    emit_node(
        graph,
        "Reshape",
        14,
        vec![Some(input), Some(shape)],
        dtype,
        [],
    )
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(base), Some(update)], [Some(output)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err(format!(
            "provide {} base, updates, and one output",
            node.op_type
        ));
    };
    let add = node.op_type == ACC;
    let dtype = graph.value(*base).dtype();
    let target = graph.value(*output);
    if !(dtype == DataType::Float32 || (!add && dtype == DataType::Int32))
        || graph.value(*update).dtype() != dtype
        || (target.dtype() != dtype && target.dtype() != DataType::Undefined)
    {
        return Err(format!(
            "{} tensors must share FLOAT, or INT32 for Set",
            node.op_type
        ));
    }
    let base_shape = shape(graph, *base, "base")?;
    let update_shape = shape(graph, *update, "updates")?;
    if target.tensor_shape().is_some_and(|dims| {
        dims.len() != base_shape.len()
            || dims
                .iter()
                .zip(&base_shape)
                .any(|(dim, &n)| dim.as_static().is_some_and(|actual| actual != n))
    }) {
        return Err(format!(
            "declare {} output with the same shape {base_shape:?} as base",
            node.op_type
        ));
    }
    let count = |dims: &[usize]| {
        crate::checked_numel(dims)
            .filter(|&size| size <= i32::MAX as usize - 3)
            .ok_or("strided update extent exceeds INT32; reduce tensor size")
    };
    let base_count = count(&base_shape)?;
    let update_count = count(&update_shape)?;
    if update_count > base_count {
        return Err("strided update element count must not exceed the base".into());
    }
    if node
        .attributes
        .keys()
        .any(|name| !matches!(name.as_str(), "offset" | "strides"))
    {
        return Err(format!(
            "{} supports only offset and strides attributes in units of elements",
            node.op_type
        ));
    }
    let offset = match node.attr("offset") {
        None => 0,
        Some(value) => value
            .as_int()
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n < base_count)
            .ok_or("strided update offset must point inside the base")?,
    };
    let (&width, outer_shape) = update_shape.split_last().expect("validated rank");
    let strides = match node.attr("strides") {
        None if outer_shape.is_empty() => &[][..],
        Some(Attribute::Ints(strides))
            if strides.len() == outer_shape.len()
                && strides.iter().all(|&s| s >= 0 && s <= i32::MAX as i64) =>
        {
            strides
        }
        _ => {
            return Err(format!(
                "declare {} strides with {} nonnegative INT32 element strides, in outer-to-inner order",
                node.op_type,
                outer_shape.len()
            ));
        }
    };
    let strides: Vec<_> = strides.iter().map(|&s| s as usize).collect();
    let last = outer_shape
        .iter()
        .zip(&strides)
        .try_fold(offset, |sum, (&extent, &stride)| {
            sum.checked_add((extent - 1).checked_mul(stride)?)
        })
        .and_then(|start| start.checked_add(width))
        .filter(|&end| end <= base_count);
    if last.is_none() {
        return Err(format!(
            "{} update addresses exceed base extent {base_count}; reduce offset, strides, or update shape",
            node.op_type
        ));
    }
    let rows = update_count / width;
    let mut addresses = Vec::new();
    addresses
        .try_reserve_exact(rows)
        .map_err(|_| "cannot allocate strided update row addresses; reduce update size")?;
    for row in 0..rows {
        let mut remaining = row;
        let mut start = offset;
        for (&extent, &stride) in outer_shape.iter().zip(&strides).rev() {
            start += remaining % extent * stride;
            remaining /= extent;
        }
        addresses.push((start, row));
    }
    // Two overlapping ggml rows would write the same range without an
    // ordering guarantee. Admit only disjoint ranges.
    addresses.sort_unstable();
    if addresses
        .windows(2)
        .any(|rows| rows[0].0 + width > rows[1].0)
    {
        return Err(format!(
            "{} update rows overlap; use strides that address disjoint elements",
            node.op_type
        ));
    }
    addresses.sort_unstable_by_key(|&(_, row)| row);
    let mut indices = Vec::new();
    indices
        .try_reserve_exact(update_count * size_of::<i32>())
        .map_err(|_| "cannot allocate strided update indices; reduce update size")?;
    for (start, _) in addresses {
        for index in start..start + width {
            indices.extend_from_slice(&(index as i32).to_le_bytes());
        }
    }
    let indices = inline_constant(graph, DataType::Int32, vec![update_count], indices);
    let base = flatten(graph, *base, dtype, base_count);
    let update = flatten(graph, *update, dtype, update_count);
    let result = graph.create_value(dtype, crate::static_shape([base_count]));
    let mut scatter = Node::new(
        NodeId(0),
        "ScatterElements",
        vec![Some(base), Some(indices), Some(update)],
        vec![result],
    );
    scatter.version = Some(16);
    if add {
        scatter
            .attributes
            .insert("reduction".into(), Attribute::String("add".into()));
    }
    graph.insert_node(scatter);
    let shape = int64_vector(
        graph,
        &base_shape.iter().map(|&n| n as i64).collect::<Vec<_>>(),
    );
    let mut finish = Node::new(
        node.id,
        "Reshape",
        vec![Some(result), Some(shape)],
        vec![*output],
    );
    finish.version = Some(14);
    finish.name.clone_from(&node.name);
    Ok(finish)
}
