use super::{arithmetic, portable_body::Body, selection::Selection};
use crate::{Attribute, DataType, Graph, Node};
use DataType::{Bool, Float32, Int32, Int64};

pub fn expand(graph: &mut Graph, node: &Node) -> Option<Node> {
    let ([Some(input)], [Some(output)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return None;
    };
    let spec = Selection::from_node(node).ok()?;
    let input_shape = arithmetic::shape(graph, *input, "row selection input").ok()?;
    let output_shape = spec.output_shape(Float32, &input_shape).ok()?;
    let k = *output_shape.last()? as i64;
    let mut body = Body(graph);
    let result = if k == 0 {
        let zero = body.vector(&[0]);
        let axis = body.vector(&[-1]);
        body.op("Slice", &[*input, zero, zero, axis], Float32, [])
    } else {
        // Signed IEEE bits are monotonic for positives and reversed for
        // negatives. Reflect the negative bits and merge both zero signs.
        let bits = body.op(
            "BitCast",
            &[*input],
            Int32,
            [("to", Attribute::Int(i64::from(Int32.to_onnx())))],
        );
        let zero = body.int32(0);
        let negative = body.binary("Less", bits, zero, Bool);
        let min = body.int32(i32::MIN);
        // Subtraction is evaluated for the whole tensor. Mask the positive
        // bit patterns first so it stays inside the signed INT32 range.
        let negative_bits = body.ternary("Where", [negative, bits, zero], Int32);
        let reverse = body.binary("Sub", min, negative_bits, Int32);
        let order = body.ternary("Where", [negative, reverse, bits], Int32);
        let nan = body.unary("IsNaN", *input, Bool);
        let last = body.int32(if spec.descending { i32::MIN } else { i32::MAX });
        let order = body.ternary("Where", [nan, last, order], Int32);
        let k = body.vector(&[k]);
        let values = body.0.create_value(Int32, vec![]);
        let indices = body.0.create_value(Int64, vec![]);
        body.0.mark_value_shape_unknown(values);
        body.0.mark_value_shape_unknown(indices);
        let mut topk = Node::new(
            node.id,
            "TopK",
            vec![Some(order), Some(k)],
            vec![values, indices],
        );
        topk.version = Some(29);
        topk.attributes
            .insert("largest".into(), Attribute::Int(i64::from(spec.descending)));
        body.0.insert_node(topk);
        indices
    };
    let mut cast = Node::new(node.id, "Cast", vec![Some(result)], vec![*output]);
    cast.attributes
        .insert("to".into(), Attribute::Int(i64::from(Int32.to_onnx())));
    cast.version = Some(29);
    Some(cast)
}
