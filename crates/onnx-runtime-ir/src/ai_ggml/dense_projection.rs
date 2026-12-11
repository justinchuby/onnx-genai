use super::{arithmetic, emit_node, int64_vector};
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
    let weight_type = graph.value(*w).dtype;
    let activation_type = graph.value(*x).dtype;
    if !matches!(
        weight_type,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) || !matches!(
        activation_type,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) || (activation_type == DataType::Float16 && weight_type == DataType::BFloat16)
        || !matches!(
            graph.value(*y).dtype,
            DataType::Float32 | DataType::Undefined
        )
    {
        return Err("dense MulMat requires FLOAT, FLOAT16 or BFLOAT16 inputs and FLOAT Y; BFLOAT16 W accepts FLOAT or BFLOAT16 X".into());
    }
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
    let mut x = *x;
    // ggml uses F16 × F32 directly. The BF16 dot narrows FLOAT
    // activations before multiplication.
    if weight_type == DataType::BFloat16 && activation_type == DataType::Float32 {
        x = cast(graph, x, DataType::BFloat16);
    }
    if activation_type != DataType::Float32 || weight_type == DataType::BFloat16 {
        x = cast(graph, x, DataType::Float32);
    }
    if weight_type != DataType::Float32 {
        w = cast(graph, w, DataType::Float32);
    }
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
    let mut result = Node::new(node.id, "MatMul", vec![Some(x), Some(w)], vec![*y]);
    result.version = Some(13);
    result.name.clone_from(&node.name);
    Ok(result)
}
