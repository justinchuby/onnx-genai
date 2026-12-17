//! Standard ONNX bodies for FLOAT packed expert projections.

use super::{dense_projection, emit_float_node, emit_node, int64_vector};
use crate::{
    Attribute, DataType, Dim, Graph, Node, RUNTIME_DOMAIN, ValueId,
    dequantize_packed::Metadata,
    packed_arithmetic::ActivationArithmetic,
    quantized_grouped::{PACKED_EXPERT_MLP_OP, PACKED_OP, PACKED_SWIGLU_OP},
};

pub fn expand(graph: &mut Graph, node: &Node) -> Option<Node> {
    if node.domain != RUNTIME_DOMAIN
        || !matches!(
            node.op_type.as_str(),
            PACKED_OP | PACKED_SWIGLU_OP | PACKED_EXPERT_MLP_OP
        )
        || ActivationArithmetic::from_node(node).ok()? != ActivationArithmetic::Float32
    {
        return None;
    }
    let ([Some(x), Some(gate), Some(ids), rest @ ..], [Some(y)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return None;
    };
    let gate_shape = Metadata::from_node(node).ok()?.shape().to_vec();
    let [_, hidden, _] = gate_shape.as_slice() else {
        return None;
    };
    let gate = decode(graph, node, *gate, "format", "shape")?;
    if node.op_type == PACKED_OP {
        return project(graph, node, *x, gate, *ids, *y);
    }
    let [Some(up), tail @ ..] = rest else {
        return None;
    };
    let up = decode(graph, node, *up, "up_format", "shape")?;
    let gate_result = temporary(graph);
    let up_result = temporary(graph);
    let gate_projection = project(graph, node, *x, gate, *ids, gate_result)?;
    graph.insert_node(gate_projection);
    let up_projection = project(graph, node, *x, up, *ids, up_result)?;
    graph.insert_node(up_projection);

    let activated = temporary(graph);
    let mut swiglu = Node::new(
        node.id,
        "SwiGLU",
        vec![Some(gate_result), Some(up_result)],
        vec![activated],
    );
    swiglu.version = Some(29);
    if node.op_type == PACKED_SWIGLU_OP {
        swiglu.outputs = vec![Some(*y)];
        return Some(swiglu);
    }
    graph.insert_node(swiglu);

    let [Some(down), weights @ ..] = tail else {
        return None;
    };
    let down = decode(graph, node, *down, "down_format", "down_shape")?;
    let width = graph.value(down).shape().get(1)?.as_static()? as i64;
    let activation_dims = int64_vector(graph, &[-1, *hidden as i64]);
    let activation = emit_float_node(
        graph,
        "Reshape",
        14,
        vec![Some(activated), Some(activation_dims)],
    );
    let route_dims = int64_vector(graph, &[-1, 1]);
    let route_type = graph.value(*ids).dtype();
    let flat_ids = emit_node(
        graph,
        "Reshape",
        14,
        vec![Some(*ids), Some(route_dims)],
        route_type,
        [],
    );
    // The shapes needed by the shared routed lowering follow from the reshape.
    let rows = Dim::Symbolic(graph.create_symbol(None));
    graph
        .value_mut(activation)
        .set_tensor_facts(DataType::Float32, vec![rows, Dim::Static(*hidden)]);
    graph
        .value_mut(flat_ids)
        .set_tensor_facts(route_type, vec![rows, Dim::Static(1)]);
    if weights.is_empty() {
        return project(graph, node, activation, down, flat_ids, *y);
    }
    let [Some(weights)] = weights else {
        return None;
    };
    let selections = node.attr("mixture_selections")?.as_int()?;
    let projected = temporary(graph);
    let projection = project(graph, node, activation, down, flat_ids, projected)?;
    graph.insert_node(projection);
    let result_dims = int64_vector(graph, &[-1, selections, width]);
    let result = emit_float_node(
        graph,
        "Reshape",
        14,
        vec![Some(projected), Some(result_dims)],
    );
    let axis = int64_vector(graph, &[2]);
    let weights = emit_float_node(graph, "Unsqueeze", 13, vec![Some(*weights), Some(axis)]);
    let weighted = emit_float_node(graph, "Mul", 14, vec![Some(result), Some(weights)]);
    let selection_axis = int64_vector(graph, &[1]);
    let mut reduce = Node::new(
        node.id,
        "ReduceSum",
        vec![Some(weighted), Some(selection_axis)],
        vec![*y],
    );
    reduce.version = Some(13);
    reduce
        .attributes
        .insert("keepdims".into(), Attribute::Int(0));
    Some(reduce)
}

fn temporary(graph: &mut Graph) -> ValueId {
    let value = graph.create_value(DataType::Float32, vec![]);
    graph.mark_value_shape_unknown(value);
    value
}

fn project(
    graph: &mut Graph,
    node: &Node,
    x: ValueId,
    bank: ValueId,
    ids: ValueId,
    y: ValueId,
) -> Option<Node> {
    let projection = Node::new(
        node.id,
        super::MUL_MAT_ID,
        vec![Some(x), Some(bank), Some(ids)],
        vec![y],
    );
    dense_projection::lower_routed(graph, &projection).ok()
}

fn decode(
    graph: &mut Graph,
    node: &Node,
    bank: ValueId,
    format: &str,
    shape: &str,
) -> Option<ValueId> {
    let mut decode = Node::new(node.id, "DequantizePacked", vec![Some(bank)], vec![]);
    decode.version = Some(29);
    for (target, source) in [("format", format), ("shape", shape)] {
        decode
            .attributes
            .insert(target.into(), node.attr(source)?.clone());
    }
    let metadata = Metadata::from_node(&decode).ok()?;
    let value = graph.create_value(
        metadata.dtype(),
        metadata.shape().iter().copied().map(Dim::Static).collect(),
    );
    decode.outputs = vec![Some(value)];
    graph.insert_node(decode);
    Some(value)
}
