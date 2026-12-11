use super::{emit_float_node, emit_node, glu_scalar, inline_constant, int64_vector};
use crate::{Attribute, DataType, Graph, Node, ValueId};

fn ports(node: &Node) -> Result<(ValueId, ValueId), String> {
    match (node.inputs.as_slice(), node.outputs.as_slice()) {
        ([Some(input)], [Some(output)]) => Ok((*input, *output)),
        _ => Err(format!("provide {} one input and one output", node.op_type)),
    }
}

pub(super) fn lower_embedding(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let (input, output) = ports(node)?;
    let value = graph.value(input);
    if value.dtype != DataType::Float32
        || !matches!(
            graph.value(output).dtype,
            DataType::Float32 | DataType::Undefined
        )
    {
        return Err("TimestepEmbedding requires FLOAT input and output".into());
    }
    let count = value
        .tensor_shape()
        .and_then(|dims| {
            let [count] = dims.as_slice() else {
                return None;
            };
            count
                .as_static()
                .filter(|&n| n > 0 && n <= i32::MAX as usize)
        })
        .ok_or("declare TimestepEmbedding input as a vector with positive static INT32 length")?;
    if node.attributes.len() != 2 {
        return Err("provide TimestepEmbedding attributes 'dim' and 'max_period'".into());
    }
    let positive = |name| {
        node.attr(name)
            .and_then(Attribute::as_int)
            .filter(|&n| n > 0 && i32::try_from(n).is_ok())
            .ok_or_else(|| format!("declare TimestepEmbedding '{name}' as a positive INT32"))
    };
    let dim = positive("dim")? as usize;
    let period = positive("max_period")? as f32;
    if count
        .checked_mul(dim)
        .is_none_or(|n| n > i32::MAX as usize - 3)
    {
        return Err(
            "TimestepEmbedding output extent exceeds INT32; reduce the timestep count or dim"
                .into(),
        );
    }
    if graph.value(output).tensor_shape().is_some_and(|dims| {
        dims.len() != 2
            || dims
                .iter()
                .zip([count, dim])
                .any(|(d, n)| d.as_static().is_some_and(|v| v != n))
    }) {
        return Err(format!(
            "declare TimestepEmbedding output with shape [{count},{dim}]"
        ));
    }
    let half = dim / 2;
    let mut result = if half == 0 {
        let zero = glu_scalar(graph, 0.);
        let shape = int64_vector(graph, &[count as i64, 1]);
        Node::new(
            node.id,
            "Expand",
            vec![Some(zero), Some(shape)],
            vec![output],
        )
    } else {
        let mut frequencies = Vec::new();
        frequencies
            .try_reserve_exact(half * size_of::<f32>())
            .map_err(|_| "cannot allocate TimestepEmbedding frequencies; reduce dim")?;
        let scale = -period.ln();
        for index in 0..half {
            let frequency = (scale * index as f32 / half as f32).exp();
            frequencies.extend_from_slice(&frequency.to_le_bytes());
        }
        let frequencies = inline_constant(graph, DataType::Float32, vec![half], frequencies);
        let axes = int64_vector(graph, &[1]);
        let times = emit_float_node(graph, "Unsqueeze", 13, vec![Some(input), Some(axes)]);
        let phase = emit_float_node(graph, "Mul", 14, vec![Some(times), Some(frequencies)]);
        let cosine = emit_float_node(graph, "Cos", 7, vec![Some(phase)]);
        let sine = emit_float_node(graph, "Sin", 7, vec![Some(phase)]);
        if dim % 2 == 0 {
            let mut concat = Node::new(
                node.id,
                "Concat",
                vec![Some(cosine), Some(sine)],
                vec![output],
            );
            concat.attributes.insert("axis".into(), Attribute::Int(1));
            concat
        } else {
            let pairs = emit_node(
                graph,
                "Concat",
                13,
                vec![Some(cosine), Some(sine)],
                DataType::Float32,
                [("axis", Attribute::Int(1))],
            );
            let padding = int64_vector(graph, &[0, 0, 0, 1]);
            Node::new(
                node.id,
                "Pad",
                vec![Some(pairs), Some(padding)],
                vec![output],
            )
        }
    };
    result.version = Some(13);
    result.name.clone_from(&node.name);
    Ok(result)
}

pub(super) fn lower_tri(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let (input, output) = ports(node)?;
    let value = graph.value(input);
    let dtype = value.dtype;
    let target = graph.value(output);
    if !matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) || (target.dtype != dtype && target.dtype != DataType::Undefined)
    {
        return Err("Tri requires matching FLOAT, FLOAT16 or BFLOAT16 input and output".into());
    }
    let shape = value
        .tensor_shape()
        .filter(|dims| (2..=4).contains(&dims.len()))
        .ok_or("declare Tri input as a rank two through four tensor")?;
    let [.., rows, cols] = shape.as_slice() else {
        unreachable!("rank validated")
    };
    if !matches!((rows.as_static(), cols.as_static()), (Some(r), Some(c)) if r == c && r > 0) {
        return Err(
            "declare Tri input with positive equal static row and column dimensions".into(),
        );
    }
    if target.tensor_shape().is_some_and(|dims| {
        dims.len() != shape.len()
            || dims.iter().zip(shape).any(|(a, b)| {
                a.as_static()
                    .zip(b.as_static())
                    .is_some_and(|(a, b)| a != b)
            })
    }) {
        return Err("declare Tri output with the same shape as its input".into());
    }
    if node.attributes.len() != 1 {
        return Err("provide Tri attribute 'mode'".into());
    }
    let (upper, diagonal) = match node.attr("mode").and_then(Attribute::as_str) {
        Some("upper_diagonal") => (1, 0i64),
        Some("upper") => (1, 1),
        Some("lower_diagonal") => (0, 0),
        Some("lower") => (0, -1),
        _ => return Err("Tri mode must be upper_diagonal, upper, lower_diagonal, or lower".into()),
    };
    let diagonal = inline_constant(
        graph,
        DataType::Int64,
        vec![],
        diagonal.to_le_bytes().to_vec(),
    );
    let mut result = Node::new(
        node.id,
        "Trilu",
        vec![Some(input), Some(diagonal)],
        vec![output],
    );
    result.version = Some(14);
    result.name.clone_from(&node.name);
    result
        .attributes
        .insert("upper".into(), Attribute::Int(upper));
    Ok(result)
}
