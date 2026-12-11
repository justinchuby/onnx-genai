use super::{REPEAT, emit_node, inline_constant};
use crate::{Attribute, DataType, Graph, Node, ValueId, checked_numel};

fn validate_shape(dims: Vec<usize>, label: &str) -> Result<Vec<usize>, String> {
    if (1..=4).contains(&dims.len())
        && !dims.contains(&0)
        && checked_numel(&dims).is_some_and(|n| n <= i32::MAX as usize - 3)
    {
        Ok(dims)
    } else {
        Err(format!(
            "declare {label} with one through four positive dimensions and an INT32 element count"
        ))
    }
}

fn shape(graph: &Graph, id: ValueId, label: &str) -> Result<Vec<usize>, String> {
    let shape = graph
        .value(id)
        .tensor_shape()
        .and_then(|dims| dims.iter().map(|dim| dim.as_static()).collect())
        .ok_or_else(|| format!("declare {label} with static dimensions"))?;
    validate_shape(shape, label)
}

fn gather_indices(
    graph: &mut Graph,
    axis: usize,
    period: usize,
    extents: &[usize],
) -> Result<ValueId, String> {
    let count = extents.iter().product::<usize>();
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(count * size_of::<i32>())
        .map_err(|_| {
            format!(
                "cannot allocate ggml repeat indices for axis {axis}; reduce the destination extent"
            )
        })?;
    for i in 0..count {
        // The first gather can introduce leading axes. Each such slice
        // starts its source traversal at the same element.
        let index = (i % extents[extents.len() - 1] % period) as i32;
        bytes.extend_from_slice(&index.to_le_bytes());
    }
    Ok(inline_constant(
        graph,
        DataType::Int32,
        extents.to_vec(),
        bytes,
    ))
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let [Some(output)] = node.outputs.as_slice() else {
        return Err(format!("provide {} exactly one output", node.op_type));
    };
    let (data, source, expected) = if node.op_type == REPEAT {
        let [Some(x)] = node.inputs.as_slice() else {
            return Err("provide Repeat one input X".into());
        };
        let dtype = graph.value(*x).dtype;
        if !matches!(
            dtype,
            DataType::Float32
                | DataType::Float16
                | DataType::BFloat16
                | DataType::Int16
                | DataType::Int32
        ) {
            return Err("Repeat requires FLOAT, FLOAT16, BFLOAT16, INT16 or INT32 input".into());
        }
        let target = match (
            node.attributes.len(),
            node.attr("shape").and_then(Attribute::as_ints),
        ) {
            (1, Some(dims)) => dims
                .iter()
                .map(|&d| usize::try_from(d).ok())
                .collect::<Option<Vec<_>>>(),
            _ => None,
        }
        .ok_or("declare Repeat integer attribute shape with the destination dimensions")?;
        (None, *x, validate_shape(target, "Repeat output")?)
    } else {
        let [Some(a), Some(b)] = node.inputs.as_slice() else {
            return Err(format!("provide {} two operands A and B", node.op_type));
        };
        if !node.attributes.is_empty()
            || [*a, *b]
                .into_iter()
                .any(|id| graph.value(id).dtype != DataType::Float32)
        {
            return Err(format!(
                "{} requires FLOAT operands and no attributes",
                node.op_type
            ));
        }
        (Some(*a), *b, shape(graph, *a, "arithmetic A")?)
    };

    let dtype = graph.value(source).dtype;
    let target = graph.value(*output);
    if (target.dtype != dtype && target.dtype != DataType::Undefined)
        || target.tensor_shape().is_some_and(|actual| {
            actual.len() != expected.len()
                || actual
                    .iter()
                    .zip(&expected)
                    .any(|(d, &n)| d.as_static().is_some_and(|a| a != n))
        })
    {
        return Err(format!(
            "declare {} output as {dtype:?} with shape {expected:?}",
            node.op_type
        ));
    }
    let source_shape = shape(graph, source, "repeat source")?;
    if source_shape.len() > expected.len() {
        return Err(format!(
            "ggml repeat input rank exceeds destination rank: {source_shape:?} into {expected:?}"
        ));
    }
    let leading = expected.len() - source_shape.len();
    if source_shape
        .iter()
        .zip(&expected[leading..])
        .any(|(&src, &dst)| dst % src != 0)
    {
        return Err(format!(
            "ggml repeat destination {expected:?} must be whole multiples of right-aligned input {source_shape:?}"
        ));
    }

    let mut steps = Vec::new();
    if data.is_none() && leading > 0 {
        steps.push((0, source_shape[0], &expected[..=leading]));
    }
    for (axis, (&period, &extent)) in source_shape.iter().zip(&expected[leading..]).enumerate() {
        if period == extent
            || (data.is_some() && period == 1)
            || (data.is_none() && leading > 0 && axis == 0)
        {
            continue;
        }
        let dst_axis = axis + leading;
        let output_axis = if data.is_some() { axis } else { dst_axis };
        steps.push((output_axis, period, &expected[dst_axis..=dst_axis]));
    }
    if data.is_none() && steps.is_empty() {
        steps.push((0, source_shape[0], &expected[..1]));
    }

    let mut repeated = source;
    let mut steps = steps.into_iter().peekable();
    while let Some((axis, period, extents)) = steps.next() {
        let indices = gather_indices(graph, axis, period, extents)?;
        let inputs = vec![Some(repeated), Some(indices)];
        let attr = Attribute::Int(axis as i64);
        if data.is_none() && steps.peek().is_none() {
            let mut gather = Node::new(node.id, "Gather", inputs, vec![*output]);
            gather.version = Some(13);
            gather.attributes.insert("axis".into(), attr);
            gather.name.clone_from(&node.name);
            return Ok(gather);
        }
        repeated = emit_node(graph, "Gather", 13, inputs, dtype, [("axis", attr)]);
    }
    let mut lowered = Node::new(
        node.id,
        node.op_type.clone(),
        vec![data, Some(repeated)],
        vec![*output],
    );
    lowered.version = Some(13);
    lowered.name.clone_from(&node.name);
    Ok(lowered)
}
