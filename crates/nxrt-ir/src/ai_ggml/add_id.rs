use super::{emit_float_node, emit_node, inline_constant, int64_vector};
use crate::{DataType, Graph, Node, ValueId};

fn shape(graph: &Graph, id: ValueId, label: &str) -> Result<Vec<usize>, String> {
    graph
        .value(id)
        .tensor_shape()
        .and_then(|dims| {
            dims.iter()
                .map(|dim| dim.as_static().filter(|&n| n > 0 && n <= i32::MAX as usize))
                .collect()
        })
        .ok_or_else(|| format!("declare AddId {label} with positive static INT32 dimensions"))
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(x), Some(bias), Some(ids)], [Some(output)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err("provide AddId X, expert bias bank, route IDs, and one output".into());
    };
    if !node.attributes.is_empty() {
        return Err("remove AddId attributes; selection is specified by its route IDs".into());
    }
    let id_type = DataType::Int32;
    let target = graph.value(*output);
    if graph.value(*x).dtype() != DataType::Float32
        || graph.value(*bias).dtype() != DataType::Float32
        || !matches!(target.dtype(), DataType::Float32 | DataType::Undefined)
        || graph.value(*ids).dtype() != id_type
    {
        return Err("AddId requires FLOAT X, expert bias and output, and INT32 route IDs".into());
    }
    let x_shape = shape(graph, *x, "X")?;
    let bias_shape = shape(graph, *bias, "bias")?;
    let ids_shape = shape(graph, *ids, "route IDs")?;
    let ([leading @ .., tokens, slots, width], [experts, bias_width], [id_tokens, id_slots]) = (
        x_shape.as_slice(),
        bias_shape.as_slice(),
        ids_shape.as_slice(),
    ) else {
        return Err("use AddId X [M,S,N] or [B,M,S,N], bias [E,N] and route IDs [M,S]".into());
    };
    if leading.len() > 1 || width != bias_width || tokens != id_tokens || slots != id_slots {
        return Err(format!(
            "AddId X {x_shape:?}, bias {bias_shape:?} and IDs {ids_shape:?} must share their corresponding route and channel extents"
        ));
    }
    if target.tensor_shape().is_some_and(|dims| {
        dims.len() != x_shape.len()
            || dims
                .iter()
                .zip(&x_shape)
                .any(|(dim, &n)| dim.as_static().is_some_and(|actual| actual != n))
    }) {
        return Err(format!(
            "declare AddId output with shape {x_shape:?} to match X"
        ));
    }

    let scalar = |graph: &mut Graph, value: i32| {
        inline_constant(graph, id_type, vec![], value.to_le_bytes().to_vec())
    };
    let skip_id = scalar(graph, -1);
    let row_zero = scalar(graph, 0);
    let invalid_id = scalar(graph, *experts as i32);
    let axis = int64_vector(graph, &[-1]);
    let ids = emit_node(
        graph,
        "Unsqueeze",
        13,
        vec![Some(*ids), Some(axis)],
        id_type,
        [],
    );
    let skipped = emit_node(
        graph,
        "Equal",
        13,
        vec![Some(ids), Some(skip_id)],
        DataType::Bool,
        [],
    );
    let too_negative = emit_node(
        graph,
        "Less",
        13,
        vec![Some(ids), Some(skip_id)],
        DataType::Bool,
        [],
    );
    let selected = emit_node(
        graph,
        "Where",
        16,
        vec![Some(skipped), Some(row_zero), Some(ids)],
        id_type,
        [],
    );
    // Standard Gather wraps negative indices. Translate invalid negatives to
    // a guaranteed out-of-range row; positive errors are validated by Gather.
    let indices = emit_node(
        graph,
        "Where",
        16,
        vec![Some(too_negative), Some(invalid_id), Some(selected)],
        id_type,
        [],
    );
    let bias = emit_float_node(graph, "Gather", 13, vec![Some(*bias), Some(indices)]);
    if let Some(gather) = graph.value(bias).producer {
        graph
            .node_mut(gather)
            .set_name("AddId route IDs must be -1 or inside the expert bias bank");
    }
    let axis = int64_vector(graph, &[2]);
    let bias = emit_float_node(graph, "Squeeze", 13, vec![Some(bias), Some(axis)]);
    let sum = emit_float_node(graph, "Add", 14, vec![Some(*x), Some(bias)]);
    let mut result = Node::new(
        node.id,
        "Where",
        vec![Some(skipped), Some(*x), Some(sum)],
        vec![*output],
    );
    result.version = Some(16);
    result.name.clone_from(&node.name);
    Ok(result)
}
