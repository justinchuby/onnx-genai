use super::{
    arithmetic,
    portable_body::Body,
    reduction::{self, Reduction},
};
use crate::{Attribute, DataType, Graph, Node};
use DataType::{Bool, Float32, Int32, Int64};

pub fn expand(graph: &mut Graph, node: &Node) -> Option<Node> {
    let ([Some(first), rest @ ..], [Some(output)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return None;
    };
    let shape = arithmetic::shape(graph, *first, "reduction input").ok()?;
    let dtype = graph.value(*first).dtype();
    let mut body = Body(graph);
    let value = match Reduction::parse(&node.op_type) {
        Some(Reduction::CountEqual) => {
            let [Some(second)] = rest else { return None };
            let matches = body.binary("Equal", *first, *second, Bool);
            let matches = body.cast(matches, Int64);
            let matches = body.reshape(matches, &[-1], Int64);
            body.reduce("ReduceSum", matches, &[0], Int64, true)
        }
        Some(Reduction::Sum) => {
            let input = body.reshape(*first, &[-1], dtype);
            if dtype == Float32 {
                let sum = body.sum_double(input, &[0], true);
                body.cast(sum, dtype)
            } else {
                let input = body.cast(input, Float32);
                let sum = body.reduce("ReduceSum", input, &[0], Float32, true);
                body.cast(sum, dtype)
            }
        }
        Some(Reduction::Mean | Reduction::SumRows) => {
            let sum = body.sum_double(*first, &[-1], true);
            let sum = body.cast(sum, Float32);
            if node.op_type == Reduction::Mean.name() {
                let size = body.float(*shape.last()? as f32);
                body.binary("Div", sum, size, Float32)
            } else {
                sum
            }
        }
        Some(Reduction::CumSum) => {
            let axis = body.int(-1);
            let sum = body.binary("CumSum", *first, axis, Float32);
            // CumSum starts at +0. ggml starts at the first lane, preserving
            // -0 throughout a prefix consisting exclusively of negative zeros.
            let bits = body.op(
                "BitCast",
                &[*first],
                Int32,
                [("to", Attribute::Int(i64::from(Int32.to_onnx())))],
            );
            let negative_zero = body.int32(i32::MIN);
            let is_negative_zero = body.binary("Equal", bits, negative_zero, Bool);
            let other = body.unary("Not", is_negative_zero, Bool);
            let other = body.cast(other, Int32);
            let prefix = body.binary("CumSum", other, axis, Int32);
            let zero = body.int32(0);
            let prefix = body.binary("Equal", prefix, zero, Bool);
            let negative_zero = body.float(-0.);
            body.ternary("Where", [prefix, negative_zero, sum], Float32)
        }
        Some(Reduction::ArgMax) => {
            // ggml resets its running maximum on NaN. The final run of
            // non-NaN values determines the answer, including the last tie.
            let width = *shape.last()? as i64;
            let positions = body.vector(&(0..width).collect::<Vec<_>>());
            let unset = body.int(-1);
            let nan = body.unary("IsNaN", *first, Bool);
            let valid_positions = body.ternary("Where", [nan, unset, positions], Int64);
            let last = body.reduce("ReduceMax", valid_positions, &[-1], Int64, true);
            let before = body.binary("Less", positions, last, Bool);
            let separator = body.binary("And", before, nan, Bool);
            let separators = body.ternary("Where", [separator, positions, unset], Int64);
            let last_separator = body.reduce("ReduceMax", separators, &[-1], Int64, true);
            let after = body.binary("Greater", positions, last_separator, Bool);
            let within = body.binary("LessOrEqual", positions, last, Bool);
            let valid = body.binary("And", after, within, Bool);
            let low = body.float(f32::NEG_INFINITY);
            let values = body.ternary("Where", [valid, *first, low], Float32);
            let max = body.reduce("ReduceMax", values, &[-1], Float32, true);
            let max = body.binary("Equal", values, max, Bool);
            let candidates = body.binary("And", max, valid, Bool);
            let zero = body.int(0);
            let candidates = body.ternary("Where", [candidates, positions, zero], Int64);
            let indices = body.reduce("ReduceMax", candidates, &[-1], Int64, false);
            body.cast(indices, Int32)
        }
        None if node.op_type == super::REPEAT_BACK => {
            let target = reduction::repeat_back_shape(node, dtype, &shape).ok()?;
            let first_axis = shape.len().checked_sub(target.len())?;
            let mut expanded = Vec::new();
            let mut axes = Vec::new();
            for (index, &full) in shape.iter().enumerate() {
                let width = index.checked_sub(first_axis).map_or(1, |i| target[i]);
                axes.push(expanded.len() as i64);
                expanded.extend([(full / width) as i64, width as i64]);
            }
            let input = body.reshape(*first, &expanded, Float32);
            let result = body.reduce("ReduceSum", input, &axes, Float32, false);
            body.reshape(
                result,
                &target.into_iter().map(|x| x as i64).collect::<Vec<_>>(),
                Float32,
            )
        }
        None if node.op_type == super::GET_ROWS_BACK => {
            let [Some(ids)] = rest else { return None };
            let dims = [node.attr("rows")?.as_int()?, *shape.last()? as i64];
            let dims = body.vector(&dims);
            let zero = body.float(0.);
            let base = body.binary("Expand", zero, dims, Float32);
            let ids = body.cast(*ids, Int64);
            let zero = body.int(0);
            let negative = body.binary("Less", ids, zero, Bool);
            let invalid = body.int(i64::MAX);
            let ids = body.ternary("Where", [negative, invalid, ids], Int64);
            let indices = body.unsqueeze(ids, &[-1], Int64);
            let updates = if dtype != Float32 {
                body.cast(*first, Float32)
            } else {
                *first
            };
            body.op(
                "ScatterND",
                &[base, indices, updates],
                Float32,
                [("reduction", Attribute::String(b"add".to_vec()))],
            )
        }
        _ => return None,
    };
    let mut result = Node::new(node.id, "Identity", vec![Some(value)], vec![*output]);
    result.version = Some(29);
    Some(result)
}
