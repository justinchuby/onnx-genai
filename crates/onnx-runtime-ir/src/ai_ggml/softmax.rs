use super::{attention_bias_slopes, emit_float_node, emit_node, glu_scalar, int64_vector};
use crate::{Attribute, DataType, Graph, Node, ValueId};

fn shape(graph: &Graph, id: ValueId, label: &str) -> Result<Vec<usize>, String> {
    graph
        .value(id)
        .tensor_shape()
        .and_then(|dims| {
            dims.iter()
                .map(|d| d.as_static().filter(|&n| n > 0 && n <= i32::MAX as usize))
                .collect()
        })
        .ok_or_else(|| format!("declare SoftMax {label} with positive static INT32 extents"))
}

fn padded_shape(shape: &[usize]) -> Result<[usize; 4], String> {
    if !(1..=4).contains(&shape.len())
        || crate::checked_numel(shape).is_none_or(|n| n > i32::MAX as usize - 3)
    {
        return Err(format!(
            "SoftMax tensor shape {shape:?} must have rank one to four and a representable INT32 element count"
        ));
    }
    let mut padded = [1; 4];
    padded[4 - shape.len()..].copy_from_slice(shape);
    Ok(padded)
}

fn reshape(graph: &mut Graph, data: ValueId, shape: &[usize]) -> ValueId {
    let shape = int64_vector(graph, &shape.iter().map(|&d| d as i64).collect::<Vec<_>>());
    emit_float_node(graph, "Reshape", 14, vec![Some(data), Some(shape)])
}

fn slice(graph: &mut Graph, data: ValueId, axis: i64, len: usize) -> ValueId {
    let begin = int64_vector(graph, &[0]);
    let end = int64_vector(graph, &[len as i64]);
    let axis = int64_vector(graph, &[axis]);
    emit_float_node(
        graph,
        "Slice",
        13,
        vec![Some(data), Some(begin), Some(end), Some(axis)],
    )
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(x), extras @ ..], [Some(y)]) = (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err("provide SoftMax logits X and one output, with optional mask and sinks".into());
    };
    let (mask, sinks) = match extras {
        [] => (None, None),
        [mask] => (*mask, None),
        [mask, sinks] => (*mask, *sinks),
        _ => return Err("SoftMax has only three input slots: X, mask, and sinks".into()),
    };
    if node
        .attributes
        .keys()
        .any(|k| !matches!(k.as_str(), "scale" | "max_bias"))
    {
        return Err("SoftMax supports only scale and max_bias attributes".into());
    }
    let scalar = |name, default| match node.attr(name) {
        None => Ok(default),
        Some(Attribute::Float(v)) if v.is_finite() => Ok(*v),
        _ => Err(format!("set SoftMax {name} to a finite FLOAT")),
    };
    let scale = scalar("scale", 1.)?;
    let max_bias = scalar("max_bias", 0.)?;
    if max_bias > 0. && mask.is_none() {
        return Err("provide a SoftMax additive mask when max_bias is positive".into());
    }
    let target = graph.value(*y);
    if graph.value(*x).dtype() != DataType::Float32
        || !matches!(target.dtype(), DataType::Float32 | DataType::Undefined)
    {
        return Err("SoftMax input X and output must be FLOAT".into());
    }
    let original = shape(graph, *x, "X")?;
    let x_shape @ [batch, heads, queries, keys] = padded_shape(&original)?;
    if target.tensor_shape().is_some_and(|dims| {
        dims.len() != original.len()
            || dims
                .iter()
                .zip(&original)
                .any(|(d, &n)| d.as_static().is_some_and(|a| a != n))
    }) {
        return Err(format!(
            "declare SoftMax output to match X shape {original:?}"
        ));
    }
    let mask_shape = if let Some(mask) = mask {
        if !matches!(
            graph.value(mask).dtype(),
            DataType::Float32 | DataType::Float16
        ) {
            return Err("SoftMax additive mask must be FLOAT or FLOAT16".into());
        }
        let mask_shape @ [mb, mh, mq, mk] = padded_shape(&shape(graph, mask, "mask")?)?;
        if mq < queries || keys != mk || batch % mb != 0 || heads % mh != 0 {
            return Err(format!(
                "SoftMax mask {mask_shape:?} must cover X query and key extents and divide its batch and head extents {x_shape:?}"
            ));
        }
        Some(mask_shape)
    } else {
        None
    };
    if let Some(sinks) = sinks {
        if graph.value(sinks).dtype() != DataType::Float32
            || shape(graph, sinks, "sinks")? != [heads]
        {
            return Err(format!("SoftMax sinks must be FLOAT with shape [{heads}]"));
        }
        padded_shape(&[batch, heads, queries, keys + 1])?;
    }

    let mut logits = reshape(graph, *x, &x_shape);
    if scale != 1. {
        let scalar = glu_scalar(graph, scale);
        logits = emit_float_node(graph, "Mul", 14, vec![Some(logits), Some(scalar)]);
    }
    if let (Some(mask), Some(dims)) = (mask, mask_shape) {
        let mask = if graph.value(mask).dtype() == DataType::Float16 {
            emit_node(
                graph,
                "Cast",
                13,
                vec![Some(mask)],
                DataType::Float32,
                [("to", Attribute::Int(i64::from(DataType::Float32.to_onnx())))],
            )
        } else {
            mask
        };
        let mut mask = reshape(graph, mask, &dims);
        if dims[2] != queries {
            mask = slice(graph, mask, 2, queries);
        }
        for (axis, count) in [batch, heads].into_iter().enumerate() {
            if dims[axis] > 1 && dims[axis] != count {
                let ids = (0..count)
                    .map(|i| (i % dims[axis]) as i64)
                    .collect::<Vec<_>>();
                let ids = int64_vector(graph, &ids);
                mask = emit_node(
                    graph,
                    "Gather",
                    13,
                    vec![Some(mask), Some(ids)],
                    DataType::Float32,
                    [("axis", Attribute::Int(axis as i64))],
                );
            }
        }
        if max_bias > 0. {
            let slopes = attention_bias_slopes(graph, heads, max_bias);
            mask = emit_float_node(graph, "Mul", 14, vec![Some(mask), Some(slopes)]);
        }
        logits = emit_float_node(graph, "Add", 14, vec![Some(logits), Some(mask)]);
    }
    if let Some(sinks) = sinks {
        let sink = reshape(graph, sinks, &[1, heads, 1, 1]);
        let dims = int64_vector(graph, &[batch as i64, heads as i64, queries as i64, 1]);
        let sink = emit_float_node(graph, "Expand", 13, vec![Some(sink), Some(dims)]);
        logits = emit_node(
            graph,
            "Concat",
            13,
            vec![Some(logits), Some(sink)],
            DataType::Float32,
            [("axis", Attribute::Int(3))],
        );
    }
    let mut probabilities = emit_node(
        graph,
        "Softmax",
        13,
        vec![Some(logits)],
        DataType::Float32,
        [("axis", Attribute::Int(3))],
    );
    if sinks.is_some() {
        probabilities = slice(graph, probabilities, 3, keys);
    }
    let dims = int64_vector(
        graph,
        &original.iter().map(|&d| d as i64).collect::<Vec<_>>(),
    );
    let mut result = Node::new(
        node.id,
        "Reshape",
        vec![Some(probabilities), Some(dims)],
        vec![*y],
    );
    result.version = Some(14);
    result.name.clone_from(&node.name);
    Ok(result)
}

pub(super) fn lower_back(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(dy), Some(y)], [Some(dx)]) = (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err("provide SoftMaxBack inputs DY and Y and one output DX".into());
    };
    if node
        .attributes
        .keys()
        .any(|key| !matches!(key.as_str(), "scale" | "max_bias"))
    {
        return Err("SoftMaxBack supports only scale and max_bias attributes".into());
    }
    let scale = match node.attr("scale") {
        None => 1.0,
        Some(Attribute::Float(scale)) if scale.is_finite() => *scale,
        _ => return Err("set SoftMaxBack scale to a finite FLOAT".into()),
    };
    match node.attr("max_bias") {
        None => (),
        Some(Attribute::Float(value)) if *value == 0.0 => (),
        _ => return Err("set SoftMaxBack max_bias to FLOAT zero".into()),
    }
    let dims = super::arithmetic::shape(graph, *dy, "SoftMaxBack DY")?;
    if graph.value(*dy).dtype() != DataType::Float32
        || graph.value(*y).dtype() != DataType::Float32
        || super::arithmetic::shape(graph, *y, "SoftMaxBack Y")? != dims
    {
        return Err("SoftMaxBack requires FLOAT DY and Y of identical shape".into());
    }
    super::arithmetic::validate_output(graph, *dx, super::SOFT_MAX_BACK, DataType::Float32, &dims)?;

    let product = emit_float_node(graph, "Mul", 13, vec![Some(*y), Some(*dy)]);
    let axes = int64_vector(graph, &[-1]);
    let dot = emit_node(
        graph,
        "ReduceSum",
        13,
        vec![Some(product), Some(axes)],
        DataType::Float32,
        [("keepdims", Attribute::Int(1))],
    );
    let centered = emit_float_node(graph, "Sub", 13, vec![Some(*dy), Some(dot)]);
    let scaled = if scale == 1.0 {
        centered
    } else {
        let scale = glu_scalar(graph, scale);
        emit_float_node(graph, "Mul", 13, vec![Some(scale), Some(centered)])
    };
    let mut result = Node::new(node.id, "Mul", vec![Some(scaled), Some(*y)], vec![*dx]);
    result.version = Some(13);
    result.name.clone_from(&node.name);
    Ok(result)
}
