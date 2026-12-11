use super::{CONV_TRANSPOSE_1D, emit_float_node, emit_node, int64_vector};
use crate::{Attribute, DataType, Graph, Node, NodeId, ValueId, conv::Transpose2d};

fn shape(graph: &Graph, id: ValueId, port: &str) -> Result<Vec<usize>, String> {
    graph
        .value(id)
        .tensor_shape()
        .and_then(|dims| {
            dims.iter()
                .map(|dim| {
                    dim.as_static()
                        .filter(|&n| n != 0 && n <= i32::MAX as usize)
                })
                .collect()
        })
        .ok_or_else(|| {
            format!("declare transposed convolution {port} with positive static INT32 dimensions")
        })
}

fn reshape(graph: &mut Graph, id: ValueId, dims: &[usize]) -> ValueId {
    let shape = int64_vector(graph, &dims.iter().map(|&n| n as i64).collect::<Vec<_>>());
    emit_float_node(graph, "Reshape", 14, vec![Some(id), Some(shape)])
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
    let weight_type = graph.value(*weights).dtype;
    if !matches!(weight_type, DataType::Float32 | DataType::Float16)
        || graph.value(*input).dtype != DataType::Float32
        || !matches!(
            graph.value(*output).dtype,
            DataType::Float32 | DataType::Undefined
        )
    {
        return Err(format!(
            "{} requires FLOAT X and output and FLOAT or FLOAT16 weights",
            node.op_type
        ));
    }

    let one_dimensional = node.op_type == CONV_TRANSPOSE_1D;
    for key in node.attributes.keys() {
        if key != "stride" {
            return Err(format!(
                "{} supports only 'stride'; remove {key:?} and use zero padding and unit dilation",
                node.op_type
            ));
        }
    }
    let stride = match node.attr("stride") {
        None => 1,
        Some(value) => value
            .as_int()
            .filter(|&n| n > 0 && i32::try_from(n).is_ok())
            .ok_or_else(|| format!("{} stride must be a positive INT32", node.op_type))?,
    };
    let input_shape = shape(graph, *input, "X")?;
    let weight_shape = shape(graph, *weights, "weights")?;
    let (input_2d, weights_2d) = match (
        one_dimensional,
        input_shape.as_slice(),
        weight_shape.as_slice(),
    ) {
        (true, &[cin, width], &[wc, cout, kw]) => ([1, cin, 1, width], [wc, cout, 1, kw]),
        (false, &[batch, cin, height, width], &[wc, cout, kh, kw]) => {
            ([batch, cin, height, width], [wc, cout, kh, kw])
        }
        _ => {
            return Err(format!(
                "{} expects X [Cin,W] and weights [Cin,Cout,KW] for 1D, or X [N,Cin,H,W] and weights [Cin,Cout,KH,KW] for 2D",
                node.op_type
            ));
        }
    };
    let mut conv = Node::new(node.id, "ConvTranspose", vec![], vec![]);
    conv.version = Some(11);
    conv.attributes.insert(
        "strides".into(),
        Attribute::Ints(vec![if one_dimensional { 1 } else { stride }, stride]),
    );
    let output_2d = Transpose2d::parse(&conv)?.output_shape(&input_2d, &weights_2d)?;
    if output_2d.iter().any(|&extent| extent > i32::MAX as usize) {
        return Err(format!(
            "{} output extent exceeds INT32; reduce the stride or input size",
            node.op_type
        ));
    }
    let output_shape = if one_dimensional {
        vec![output_2d[1], output_2d[3]]
    } else {
        output_2d.to_vec()
    };
    if graph.value(*output).tensor_shape().is_some_and(|dims| {
        dims.len() != output_shape.len()
            || dims
                .iter()
                .zip(&output_shape)
                .any(|(dim, &n)| dim.as_static().is_some_and(|actual| actual != n))
    }) {
        return Err(format!(
            "declare {} output with shape {output_shape:?}",
            node.op_type
        ));
    }
    let weights = if weight_type == DataType::Float16 {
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

    let mut lowered = if one_dimensional {
        let input = reshape(graph, *input, &input_2d);
        let weights = reshape(graph, weights, &weights_2d);
        let result = graph.create_value(DataType::Float32, crate::static_shape(output_2d));
        conv.inputs = vec![Some(input), Some(weights)];
        conv.outputs = vec![Some(result)];
        graph.insert_node(conv);
        let shape = int64_vector(graph, &[output_shape[0] as i64, output_shape[1] as i64]);
        let mut view = Node::new(
            node.id,
            "Reshape",
            vec![Some(result), Some(shape)],
            vec![*output],
        );
        view.version = Some(14);
        view
    } else {
        conv.inputs = vec![Some(*input), Some(weights)];
        conv.outputs = vec![Some(*output)];
        conv
    };
    lowered.name.clone_from(&node.name);
    Ok(lowered)
}
