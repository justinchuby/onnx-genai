use super::{CONV_2D_DW, emit_float_node, emit_node, int64_vector};
use crate::{Attribute, DataType, Graph, Node, ValueId};

fn shape(graph: &Graph, id: ValueId, label: &str) -> Result<[i64; 4], String> {
    graph
        .value(id)
        .tensor_shape()
        .and_then(|shape| {
            let [n, c, h, w] = shape.as_slice() else {
                return None;
            };
            Some([n, c, h, w].map(|dim| {
                dim.as_static()
                    .and_then(|n| i32::try_from(n).ok())
                    .filter(|&n| n > 0)
            }))
        })
        .and_then(|[n, c, h, w]| Some([n?, c?, h?, w?].map(i64::from)))
        .ok_or_else(|| format!("declare {label} with four positive static INT32 dimensions"))
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(weights), Some(input)], [Some(output)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err(format!(
            "provide {} weights, input X, and one output",
            node.op_type
        ));
    };
    let depthwise = node.op_type == CONV_2D_DW;
    let weight_type = graph.value(*weights).dtype();
    if graph.value(*input).dtype() != DataType::Float32
        || !matches!(
            graph.value(*output).dtype(),
            DataType::Float32 | DataType::Undefined
        )
    {
        return Err(format!("{} X and output must be FLOAT", node.op_type));
    }
    if !matches!(weight_type, DataType::Float32 | DataType::Float16)
        && !(depthwise && weight_type == DataType::BFloat16)
    {
        return Err(format!(
            "{} weights have type {weight_type:?}; use FLOAT or FLOAT16, or BFLOAT16 for Conv2dDw",
            node.op_type
        ));
    }
    let [batch, channels, height, width] = shape(graph, *input, "input X")?;
    let [filters, filter_channels, kh, kw] = shape(graph, *weights, "convolution weights")?;
    let groups = if depthwise { channels } else { 1 };
    if filter_channels * groups != channels || (depthwise && filters != channels) {
        return Err(format!(
            "{} weights [{filters},{filter_channels},{kh},{kw}] do not match {channels} input channels; use [C,1,KH,KW] for Conv2dDw or [O,C,KH,KW] for Conv2d",
            node.op_type
        ));
    }
    for key in node.attributes.keys() {
        if !matches!(key.as_str(), "strides" | "pads" | "dilations") {
            return Err(format!(
                "remove unsupported {} attribute {key:?}",
                node.op_type
            ));
        }
    }
    let pair = |name, default, min| match node.attr(name) {
        None => Ok([default; 2]),
        Some(value) => value
            .as_ints()
            .and_then(|values| <[i64; 2]>::try_from(values).ok())
            .filter(|values| values.iter().all(|&v| v >= min && i32::try_from(v).is_ok()))
            .ok_or_else(|| {
                format!(
                    "{} {name} must contain two INT32 values >= {min} in height, width order",
                    node.op_type
                )
            }),
    };
    let strides = pair("strides", 1, 1)?;
    let dilations = pair("dilations", 1, 1)?;
    let pads = pair("pads", 0, i64::from(i32::MIN))?;
    let spatial = [height, width];
    let kernel = [kh, kw];
    let mut expected = [batch, filters, 0, 0];
    for axis in 0..2 {
        let available = spatial[axis] + 2 * pads[axis];
        let required = 1 + (kernel[axis] - 1) * dilations[axis];
        if available < required || i32::try_from(available).is_err() {
            return Err(format!(
                "{} axis {axis} has padded extent {available} and kernel span {required}; use a representable extent that fits the dilated kernel",
                node.op_type
            ));
        }
        expected[axis + 2] = (available - required) / strides[axis] + 1;
    }
    if graph.value(*output).tensor_shape().is_some_and(|shape| {
        shape.len() != expected.len()
            || shape
                .iter()
                .zip(expected)
                .any(|(dim, size)| dim.as_static().is_some_and(|v| v != size as usize))
    }) {
        return Err(format!(
            "declare {} output with shape {expected:?}",
            node.op_type
        ));
    }
    let input = if pads.iter().any(|&p| p < 0) {
        let crop = pads.map(|p| (-p).max(0));
        let starts = int64_vector(graph, &crop);
        let ends = int64_vector(graph, &[height - crop[0], width - crop[1]]);
        let axes = int64_vector(graph, &[2, 3]);
        emit_float_node(
            graph,
            "Slice",
            13,
            vec![Some(*input), Some(starts), Some(ends), Some(axes)],
        )
    } else {
        *input
    };
    let weights = if weight_type != DataType::Float32 {
        emit_node(
            graph,
            "Cast",
            13,
            vec![Some(*weights)],
            DataType::Float32,
            [("to", Attribute::Int(i64::from(DataType::Float32.to_onnx())))],
        )
    } else {
        *weights
    };
    let mut lowered = Node::new(
        node.id,
        "Conv",
        vec![Some(input), Some(weights)],
        vec![*output],
    );
    lowered.version = Some(11);
    lowered.name.clone_from(&node.name);
    let [ph, pw] = pads.map(|p| p.max(0));
    lowered.attributes.extend([
        ("group".into(), Attribute::Int(groups)),
        ("strides".into(), Attribute::Ints(strides.to_vec())),
        ("dilations".into(), Attribute::Ints(dilations.to_vec())),
        ("pads".into(), Attribute::Ints(vec![ph, pw, ph, pw])),
    ]);
    Ok(lowered)
}
