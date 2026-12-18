use super::{arithmetic, emit_node, int64_vector};
use crate::{Attribute, DataType, Graph, Node};

pub(super) fn lower_dense(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(weights), Some(ids)], [Some(output)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err("bind GetRows inputs W and IDs and one output".into());
    };
    if !node.attributes.is_empty() {
        return Err(
            "dense GetRows has no attributes; use format and shape for a packed bank".into(),
        );
    }
    let storage = graph.value(*weights).dtype();
    let dtype = match storage {
        DataType::Float32 | DataType::Float16 | DataType::BFloat16 => DataType::Float32,
        DataType::Int32 => DataType::Int32,
        _ => return Err("dense GetRows W must be FLOAT, FLOAT16, BFLOAT16 or INT32; specify format and shape for UINT8 packed storage".into()),
    };
    let index_type = graph.value(*ids).dtype();
    if !matches!(index_type, DataType::Int32 | DataType::Int64) {
        return Err("GetRows requires INT32 or INT64 IDs".into());
    }
    let bank = arithmetic::shape(graph, *weights, "GetRows W")?;
    let indices = arithmetic::shape(graph, *ids, "GetRows IDs")?;
    let [batch @ .., _, width] = bank.as_slice() else {
        return Err("GetRows W must have at least a row axis and a row-width axis".into());
    };
    if indices.len() != batch.len() + 1 || indices[..batch.len()] != *batch {
        return Err(format!(
            "GetRows IDs must have shape {batch:?} followed by a selection axis, got {indices:?}"
        ));
    }
    let mut expected = indices.clone();
    expected.push(*width);
    arithmetic::validate_shape(expected.clone(), "GetRows output")?;
    arithmetic::validate_output(graph, *output, super::GET_ROWS, dtype, &expected)?;

    let mut gather = if batch.is_empty() {
        Node::new(
            node.id,
            "Gather",
            vec![Some(*weights), Some(*ids)],
            vec![*output],
        )
    } else {
        let mut tuple_shape: Vec<_> = indices.iter().map(|&n| n as i64).collect();
        tuple_shape.push(1);
        let shape = int64_vector(graph, &tuple_shape);
        let tuples = emit_node(
            graph,
            "Reshape",
            14,
            vec![Some(*ids), Some(shape)],
            index_type,
            [],
        );
        let mut gather = Node::new(
            node.id,
            "GatherND",
            vec![Some(*weights), Some(tuples)],
            vec![*output],
        );
        gather
            .attributes
            .insert("batch_dims".into(), Attribute::Int(batch.len() as i64));
        gather
    };
    gather.version = Some(if batch.is_empty() { 13 } else { 29 });
    let mut lowered = if storage == dtype {
        gather
    } else {
        let selected = graph.create_value(storage, crate::static_shape(expected));
        gather.outputs = vec![Some(selected)];
        graph.insert_node(gather);
        let mut cast = Node::new(node.id, "Cast", vec![Some(selected)], vec![*output]);
        cast.attributes
            .insert("to".into(), Attribute::Int(i64::from(dtype.to_onnx())));
        cast.version = Some(13);
        cast
    };
    lowered.name.clone_from(&node.name);
    Ok(lowered)
}
