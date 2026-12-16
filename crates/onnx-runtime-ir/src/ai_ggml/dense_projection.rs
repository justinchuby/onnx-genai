use super::{arithmetic, emit_float_node, emit_node, glu_scalar, inline_constant, int64_vector};
use crate::{Attribute, DataType, Graph, Node, ValueId};

fn cast(graph: &mut Graph, value: ValueId, to: DataType) -> ValueId {
    emit_node(
        graph,
        "Cast",
        13,
        vec![Some(value)],
        to,
        [("to", Attribute::Int(i64::from(to.to_onnx())))],
    )
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(x), Some(w)], [Some(y)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return Err("bind MulMat activation X, weights W and output Y".into());
    };
    if !node.attributes.is_empty() {
        return Err(
            "dense MulMat has no attributes; provide format and shape for packed weights".into(),
        );
    }
    let weight_type = validate_types(graph, *x, *w, *y, "MulMat")?;
    let weights = arithmetic::shape(graph, *w, "MulMat W")?;
    let [batch @ .., width, depth] = weights.as_slice() else {
        return Err("dense MulMat W must have shape [...,N,K]".into());
    };
    let mut output_shape = graph
        .value(*x)
        .tensor_shape()
        .filter(|dims| (1..=4).contains(&dims.len()))
        .cloned()
        .ok_or("declare dense MulMat X with one through four axes")?;
    let x_batch = output_shape.len().saturating_sub(2);
    if batch.len() > x_batch {
        return Err("dense MulMat W cannot have more batch axes than X".into());
    }
    let last = output_shape
        .last_mut()
        .expect("nonempty rank was validated");
    if last.as_static().is_some_and(|k| k != *depth) {
        return Err(format!(
            "dense MulMat X and W must share input width {depth}"
        ));
    }
    *last = crate::Dim::Static(*width);
    if graph.value(*y).tensor_shape().is_some_and(|dims| {
        dims.len() != output_shape.len()
            || dims.iter().zip(&output_shape).any(
                |(a, b)| matches!((a.as_static(), b.as_static()), (Some(a), Some(b)) if a != b),
            )
    }) {
        return Err(format!(
            "declare dense MulMat Y with shape {output_shape:?}"
        ));
    }

    let mut repeats = Vec::new();
    for (axis, &from) in batch.iter().enumerate() {
        if from == 1 {
            continue;
        }
        let to = output_shape[x_batch - batch.len() + axis].as_static()
            .filter(|&n| n > 0 && n <= i32::MAX as usize && n % from == 0)
            .ok_or_else(|| format!("dense MulMat X batch axis must be a positive static multiple of W axis {axis} extent {from}"))?;
        if from != to {
            let mut ids = Vec::new();
            ids.try_reserve_exact(to).map_err(
                |_| "cannot allocate dense MulMat grouped indices; reduce the batch extent",
            )?;
            ids.extend((0..to).map(|index| (index / (to / from)) as i64));
            repeats.push((axis, ids));
        }
    }

    let mut w = *w;
    for (axis, ids) in repeats {
        let ids = int64_vector(graph, &ids);
        w = emit_node(
            graph,
            "Gather",
            13,
            vec![Some(w), Some(ids)],
            weight_type,
            [("axis", Attribute::Int(axis as i64))],
        );
    }
    let (x, w) = compute_operands(graph, *x, w, weight_type);
    let mut perm: Vec<_> = (0..weights.len() as i64).collect();
    perm.swap(weights.len() - 1, weights.len() - 2);
    let w = emit_node(
        graph,
        "Transpose",
        13,
        vec![Some(w)],
        DataType::Float32,
        [("perm", Attribute::Ints(perm))],
    );
    let y_dtype = graph.value(*y).dtype();
    if matches!(y_dtype, DataType::Float16 | DataType::BFloat16) {
        let mm = emit_float_node(graph, "MatMul", 13, vec![Some(x), Some(w)]);
        let mut result = Node::new(node.id, "Cast", vec![Some(mm)], vec![*y]);
        result.version = Some(13);
        result
            .attributes
            .insert("to".into(), Attribute::Int(i64::from(y_dtype.to_onnx())));
        result.name.clone_from(&node.name);
        return Ok(result);
    }
    let mut result = Node::new(node.id, "MatMul", vec![Some(x), Some(w)], vec![*y]);
    result.version = Some(13);
    result.name.clone_from(&node.name);
    Ok(result)
}

fn validate_types(
    graph: &Graph,
    x: ValueId,
    w: ValueId,
    y: ValueId,
    op: &str,
) -> Result<DataType, String> {
    let weight_type = graph.value(w).dtype();
    let activation_type = graph.value(x).dtype();
    let output_type = graph.value(y).dtype();
    if !matches!(
        weight_type,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) || !matches!(
        activation_type,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) || !matches!(
        output_type,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16 | DataType::Undefined
    ) {
        return Err(format!(
            "dense {op} requires FLOAT, FLOAT16 or BFLOAT16 inputs and output"
        ));
    }
    Ok(weight_type)
}

fn compute_operands(
    graph: &mut Graph,
    mut x: ValueId,
    mut w: ValueId,
    weight_type: DataType,
) -> (ValueId, ValueId) {
    // ggml uses F16 × F32 directly. The BF16 dot narrows FLOAT
    // activations before multiplication.
    let activation_type = graph.value(x).dtype();
    if weight_type == DataType::BFloat16 && activation_type == DataType::Float32 {
        x = cast(graph, x, DataType::BFloat16);
    }
    if activation_type != DataType::Float32 || weight_type == DataType::BFloat16 {
        x = cast(graph, x, DataType::Float32);
    }
    if weight_type != DataType::Float32 {
        w = cast(graph, w, DataType::Float32);
    }
    (x, w)
}

pub(super) fn lower_routed(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(x), Some(w), Some(ids)], [Some(y)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err("bind MulMatId activation X, weights W, IDs and output Y".into());
    };
    if !node.attributes.is_empty() {
        return Err(
            "dense MulMatId has no attributes; provide format and shape for packed weights".into(),
        );
    }
    let weight_type = validate_types(graph, *x, *w, *y, "MulMatId")?;
    let id_type = graph.value(*ids).dtype();
    if !matches!(id_type, DataType::Int32 | DataType::Int64) {
        return Err("dense MulMatId requires INT32 or INT64 IDs".into());
    }
    let bank = arithmetic::shape(graph, *w, "MulMatId W")?;
    let [_, width, depth] = bank.as_slice() else {
        return Err("dense MulMatId W must have shape [experts,N,K]".into());
    };
    let x_shape = graph
        .value(*x)
        .tensor_shape()
        .ok_or("declare dense MulMatId X shape")?;
    let ids_shape = graph
        .value(*ids)
        .tensor_shape()
        .ok_or("declare dense MulMatId IDs shape")?;
    let [tokens, selections] = ids_shape.as_slice() else {
        return Err("dense MulMatId IDs must have shape [tokens,selections]".into());
    };
    if !matches!(x_shape.len(), 2 | 3)
        || x_shape
            .last()
            .and_then(|d| d.as_static())
            .is_some_and(|k| k != *depth)
        || matches!((x_shape.first().and_then(|d| d.as_static()), tokens.as_static()), (Some(a), Some(b)) if a != b)
    {
        return Err(format!(
            "dense MulMatId requires X [tokens,{depth}] or [tokens,slots,{depth}] matching IDs token count"
        ));
    }
    let expected = [*tokens, *selections, crate::Dim::Static(*width)];
    if graph.value(*y).tensor_shape().is_some_and(|dims| {
        dims.len() != 3
            || dims.iter().zip(expected).any(
                |(a, b)| matches!((a.as_static(), b.as_static()), (Some(a), Some(b)) if a != b),
            )
    }) {
        return Err(format!("declare dense MulMatId Y with shape {expected:?}"));
    }
    let selection_extent = selections.as_static();
    let slotwise = x_shape.len() == 3;
    let route_slots = if slotwise {
        let slots = x_shape[1].as_static();
        if slots == Some(0) {
            return Err("dense MulMatId X slots must have a positive extent".into());
        }
        if let (Some(slots), Some(count)) = (slots, selection_extent) {
            if count == 0 || count > i32::MAX as usize || count % slots != 0 {
                return Err(
                    "dense MulMatId route count must be a positive static multiple of X slots"
                        .into(),
                );
            }
            let mut indices = Vec::new();
            indices
                .try_reserve_exact(count)
                .map_err(|_| "cannot allocate dense MulMatId slot indices")?;
            indices.extend((0..count).map(|route| (route % slots) as i64));
            Some((count as i64, int64_vector(graph, &indices)))
        } else {
            None
        }
    } else {
        None
    };
    let (mut x, w) = compute_operands(graph, *x, *w, weight_type);
    let skip_value = if id_type == DataType::Int32 {
        (-1_i32).to_le_bytes().to_vec()
    } else {
        (-1_i64).to_le_bytes().to_vec()
    };
    let skip_id = inline_constant(graph, id_type, vec![], skip_value);
    let safe_id = inline_constant(graph, id_type, vec![], vec![0; id_type.byte_size()]);
    let skipped = emit_node(
        graph,
        "Equal",
        13,
        vec![Some(*ids), Some(skip_id)],
        DataType::Bool,
        [],
    );
    let mut routes = emit_node(
        graph,
        "Where",
        16,
        vec![Some(skipped), Some(safe_id), Some(*ids)],
        id_type,
        [],
    );
    let restore = if slotwise {
        let (slots, restore) = if let Some((count, indices)) = route_slots {
            (indices, int64_vector(graph, &[-1, count, *width as i64]))
        } else {
            dynamic_slot_indices(graph, x, *ids, *width)
        };
        let selected = emit_node(
            graph,
            "Gather",
            13,
            vec![Some(x), Some(slots)],
            DataType::Float32,
            [("axis", Attribute::Int(1))],
        );
        let matrix = int64_vector(graph, &[-1, *depth as i64]);
        x = emit_float_node(graph, "Reshape", 14, vec![Some(selected), Some(matrix)]);
        let route_matrix = int64_vector(graph, &[-1, 1]);
        routes = emit_node(
            graph,
            "Reshape",
            14,
            vec![Some(routes), Some(route_matrix)],
            id_type,
            [],
        );
        Some(restore)
    } else {
        None
    };
    let projected = emit_node(
        graph,
        "GroupedMatMul",
        29,
        vec![Some(x), Some(w), Some(routes)],
        DataType::Float32,
        [("transB", Attribute::Int(1))],
    );
    let projected = if let Some(shape) = restore {
        emit_node(
            graph,
            "Reshape",
            14,
            vec![Some(projected), Some(shape)],
            DataType::Float32,
            [("allowzero", Attribute::Int(1))],
        )
    } else {
        projected
    };
    let extended_ids = if let Some(count) = selection_extent.filter(|&n| n > 0) {
        let shape = int64_vector(graph, &[-1, count as i64, 1]);
        emit_node(
            graph,
            "Reshape",
            14,
            vec![Some(*ids), Some(shape)],
            id_type,
            [],
        )
    } else {
        let axes = int64_vector(graph, &[-1]);
        emit_node(
            graph,
            "Unsqueeze",
            13,
            vec![Some(*ids), Some(axes)],
            id_type,
            [],
        )
    };
    let mask = emit_node(
        graph,
        "Equal",
        13,
        vec![Some(extended_ids), Some(skip_id)],
        DataType::Bool,
        [],
    );
    let zero = glu_scalar(graph, 0.0);
    let y_dtype = graph.value(*y).dtype();
    if matches!(y_dtype, DataType::Float16 | DataType::BFloat16) {
        let selected = emit_float_node(
            graph,
            "Where",
            16,
            vec![Some(mask), Some(zero), Some(projected)],
        );
        let mut result = Node::new(node.id, "Cast", vec![Some(selected)], vec![*y]);
        result.version = Some(13);
        result
            .attributes
            .insert("to".into(), Attribute::Int(i64::from(y_dtype.to_onnx())));
        result.name.clone_from(&node.name);
        return Ok(result);
    }
    let mut result = Node::new(
        node.id,
        "Where",
        vec![Some(mask), Some(zero), Some(projected)],
        vec![*y],
    );
    result.version = Some(16);
    result.name.clone_from(&node.name);
    Ok(result)
}

/// Form one slot index per runtime selection. The checked scalar Gather makes
/// the wire's exact divisibility requirement part of the graph dataflow.
fn dynamic_slot_indices(
    graph: &mut Graph,
    x: ValueId,
    ids: ValueId,
    width: usize,
) -> (ValueId, ValueId) {
    use super::portable_body::Body;
    use DataType::Int64;

    let mut body = Body(graph);
    let ids_shape = body.unary("Shape", ids, Int64);
    let indices = slot_indices(&mut body, x, ids_shape);
    let width = body.vector(&[width as i64]);
    let restore = body.op(
        "Concat",
        &[ids_shape, width],
        Int64,
        [("axis", Attribute::Int(0))],
    );
    (indices, restore)
}

pub(super) fn slot_indices(
    body: &mut super::portable_body::Body<'_>,
    x: ValueId,
    ids_shape: ValueId,
) -> ValueId {
    use DataType::Int64;
    let x_shape = body.unary("Shape", x, Int64);
    let one = body.int(1);
    let slots = body.binary("Gather", x_shape, one, Int64);
    let selections = body.binary("Gather", ids_shape, one, Int64);
    let remainder = body.binary("Mod", selections, slots, Int64);
    let check = body.vector(&[0]);
    let check = body.binary("Gather", check, remainder, Int64);
    let selections = body.binary("Add", selections, check, Int64);
    let zero = body.int(0);
    let indices = body.ternary("Range", [zero, selections, one], Int64);
    body.binary("Mod", indices, slots, Int64)
}
