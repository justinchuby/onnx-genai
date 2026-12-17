use super::{CROSS_ENTROPY_LOSS, arithmetic, emit_float_node, emit_node, glu_scalar, int64_vector};
use crate::{Attribute, DataType, Graph, Node};

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let op = node.op_type.as_str();
    let ([Some(dx)], true) = (node.outputs.as_slice(), node.attributes.is_empty()) else {
        return Err(format!("declare one {op} output and remove attributes"));
    };
    let (x, labels, grad) = match (op, node.inputs.as_slice()) {
        (CROSS_ENTROPY_LOSS, [Some(x), Some(labels)]) => (*x, *labels, None),
        (CROSS_ENTROPY_LOSS, _) => return Err("bind CrossEntropyLoss inputs X and labels".into()),
        (_, [Some(grad), Some(x), Some(labels)]) => (*x, *labels, Some(*grad)),
        _ => return Err("bind CrossEntropyLossBack inputs DY, X and labels".into()),
    };
    let dims = arithmetic::shape(graph, x, "cross entropy X")?;
    if graph.value(x).dtype() != DataType::Float32
        || graph.value(labels).dtype() != DataType::Float32
        || arithmetic::shape(graph, labels, "cross entropy labels")? != dims
    {
        return Err(format!(
            "{op} requires FLOAT X and labels of identical shape"
        ));
    }
    let rows = dims[..dims.len() - 1].iter().product::<usize>() as f32;
    let inputs = if let Some(grad) = grad {
        let value = graph.value(grad);
        if value.dtype() != DataType::Float32
            || !value.tensor_shape().is_some_and(|shape| {
                shape.is_empty() || (shape.len() == 1 && shape[0].as_static() == Some(1))
            })
        {
            return Err("CrossEntropyLossBack requires FLOAT DY with scalar or [1] shape".into());
        }
        arithmetic::validate_output(graph, *dx, op, DataType::Float32, &dims)?;
        let probability = emit_node(
            graph,
            "Softmax",
            13,
            vec![Some(x)],
            DataType::Float32,
            [("axis", Attribute::Int(-1))],
        );
        let residual = emit_float_node(graph, "Sub", 13, vec![Some(probability), Some(labels)]);
        let count = glu_scalar(graph, rows);
        let factor = emit_float_node(graph, "Div", 13, vec![Some(grad), Some(count)]);
        vec![Some(residual), Some(factor)]
    } else {
        arithmetic::validate_output(graph, *dx, op, DataType::Float32, &[1])?;
        let width = dims[dims.len() - 1] as i64;
        let matrix_shape = int64_vector(graph, &[-1, width, 1]);
        let logits = emit_float_node(graph, "Reshape", 14, vec![Some(x), Some(matrix_shape)]);
        let labels = emit_float_node(graph, "Reshape", 14, vec![Some(labels), Some(matrix_shape)]);
        let log_probability = emit_node(
            graph,
            "LogSoftmax",
            13,
            vec![Some(logits)],
            DataType::Float32,
            [("axis", Attribute::Int(-2))],
        );
        let weighted = emit_float_node(graph, "Mul", 13, vec![Some(log_probability), Some(labels)]);
        let classes = int64_vector(graph, &[-2]);
        let row_sum = emit_node(
            graph,
            "ReduceSum",
            13,
            vec![Some(weighted), Some(classes)],
            DataType::Float32,
            [("keepdims", Attribute::Int(1))],
        );
        let axis = int64_vector(graph, &[-1]);
        let flat_shape = int64_vector(graph, &[-1]);
        let flat = emit_float_node(graph, "Reshape", 14, vec![Some(row_sum), Some(flat_shape)]);
        let sum = emit_node(
            graph,
            "ReduceSum",
            13,
            vec![Some(flat), Some(axis)],
            DataType::Float32,
            [("keepdims", Attribute::Int(1))],
        );
        let factor = glu_scalar(graph, -1.0 / rows);
        vec![Some(sum), Some(factor)]
    };
    let mut lowered = Node::new(node.id, "Mul", inputs, vec![*dx]);
    lowered.version = Some(13);
    lowered.name.clone_from(&node.name);
    Ok(lowered)
}
