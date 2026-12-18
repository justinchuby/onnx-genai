use super::{PAD_REFLECT_1D, emit_node, int64_vector};
use crate::{Attribute, DataType, Graph, Node, ValueId};

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(input)], [Some(output)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return Err(format!("provide {} input X and one output", node.op_type));
    };
    let value = graph.value(*input);
    if value.dtype() != DataType::Float32
        || !matches!(
            graph.value(*output).dtype(),
            DataType::Float32 | DataType::Undefined
        )
    {
        return Err(format!("{} input and output must be FLOAT", node.op_type));
    }
    let mut shape: Vec<_> = value
        .tensor_shape()
        .filter(|dims| (1..=4).contains(&dims.len()))
        .and_then(|dims| {
            dims.iter()
                .map(|dim| dim.as_static().filter(|&n| n > 0 && n <= i32::MAX as usize))
                .collect()
        })
        .ok_or_else(|| {
            format!(
                "declare {} X with one to four positive static INT32 dimensions",
                node.op_type
            )
        })?;

    let reflect = node.op_type == PAD_REFLECT_1D;
    let attribute = if reflect { "pads" } else { "shifts" };
    if node.attributes.len() != 1 {
        return Err(format!(
            "{} requires exactly one attribute, '{attribute}'",
            node.op_type
        ));
    }
    let values = node
        .attr(attribute)
        .and_then(Attribute::as_ints)
        .ok_or_else(|| format!("declare {} {attribute} as an integer list", node.op_type))?;
    if reflect {
        let [left, right] = *values else {
            return Err("PadReflect1d pads must contain [left,right]".into());
        };
        let width = shape.last_mut().expect("rank checked");
        if [left, right].iter().any(|&n| n < 0 || n >= *width as i64) {
            return Err(format!(
                "PadReflect1d pads {values:?} must be nonnegative and less than input width {width}"
            ));
        }
        *width = width
            .checked_add((left + right) as usize)
            .filter(|&n| n <= i32::MAX as usize)
            .ok_or("PadReflect1d output width exceeds INT32; use smaller pads or input")?;
    } else if values.len() != shape.len()
        || values
            .iter()
            .zip(&shape)
            .any(|(&shift, &extent)| shift <= -(extent as i64) || shift >= extent as i64)
    {
        return Err(format!(
            "Roll needs one shift per axis in shape {shape:?}, with magnitude smaller than the corresponding axis extent"
        ));
    }
    if graph.value(*output).tensor_shape().is_some_and(|dims| {
        dims.len() != shape.len()
            || dims
                .iter()
                .zip(&shape)
                .any(|(dim, &n)| dim.as_static().is_some_and(|actual| actual != n))
    }) {
        return Err(format!(
            "declare {} output with shape {shape:?}",
            node.op_type
        ));
    }
    let mut lowered = if reflect {
        let rank = shape.len();
        let mut pads = vec![0; rank * 2];
        pads[rank - 1] = values[0];
        pads[2 * rank - 1] = values[1];
        let pads = int64_vector(graph, &pads);
        let mut pad = Node::new(
            node.id,
            "Pad",
            vec![Some(*input), Some(pads)],
            vec![*output],
        );
        pad.attributes
            .insert("mode".into(), Attribute::String("reflect".into()));
        pad
    } else {
        roll(graph, node, *input, *output, shape, values)?
    };
    lowered.version = Some(13);
    lowered.name.clone_from(&node.name);
    Ok(lowered)
}

fn roll(
    graph: &mut Graph,
    node: &Node,
    input: ValueId,
    output: ValueId,
    shape: Vec<usize>,
    shifts: &[i64],
) -> Result<Node, String> {
    let mut data = input;
    let mut axes = shape
        .into_iter()
        .zip(shifts)
        .enumerate()
        .filter(|(_, (_, shift))| **shift != 0)
        .peekable();
    while let Some((axis, (extent, &shift))) = axes.next() {
        let extent = extent as i64;
        let mut indices = Vec::new();
        indices.try_reserve_exact(extent as usize).map_err(|_| {
            format!("cannot allocate Roll indices for axis {axis}; use a smaller input")
        })?;
        indices.extend((0..extent).map(|i| (i - shift).rem_euclid(extent)));
        let indices = int64_vector(graph, &indices);
        let inputs = vec![Some(data), Some(indices)];
        let axis_attr = Attribute::Int(axis as i64);
        if axes.peek().is_none() {
            let mut gather = Node::new(node.id, "Gather", inputs, vec![output]);
            gather.attributes.insert("axis".into(), axis_attr);
            return Ok(gather);
        }
        data = emit_node(
            graph,
            "Gather",
            13,
            inputs,
            DataType::Float32,
            [("axis", axis_attr)],
        );
    }
    Ok(Node::new(
        node.id,
        "Identity",
        vec![Some(data)],
        vec![output],
    ))
}
