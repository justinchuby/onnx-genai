//! Preserve the GGML Q8_0 activation dot contract in a standard ONNX function.

use super::portable_body::Body;
use crate::{
    Attribute, DataType, Graph, Node, ValueId,
    dequantize_packed::{Format, Metadata},
    quantized_grouped,
};
use DataType::{Bool, Float16, Float32, Int8, Int32, Int64, Uint8, Uint16};

pub fn expand(graph: &mut Graph, node: &Node) -> Option<Node> {
    let format = Format::parse(node.attr("format")?.as_str()?)?;
    if !matches!(format, Format::Q4_0 | Format::Q8_0) {
        return None;
    }
    let [Some(x), Some(w), routes @ ..] = node.inputs.as_slice() else {
        return None;
    };
    let dimensions = if node.op_type == "BlockQuantizedMatMul" {
        ["N", "K"]
            .into_iter()
            .map(|name| usize::try_from(node.attr(name)?.as_int()?).ok())
            .collect::<Option<Vec<_>>>()?
    } else {
        Metadata::from_node(node).ok()?.shape().to_vec()
    };
    let [prefix @ .., width, depth] = dimensions.as_slice() else {
        return None;
    };
    let [Some(output)] = node.outputs.as_slice() else {
        return None;
    };
    let rank = graph.value(*x).rank();
    let slot_count = graph
        .value(*x)
        .tensor_shape()
        .and_then(|shape| shape.get(1))
        .and_then(|dim| dim.as_static());
    let blocks = (depth / 32) as i64;
    if blocks == 0 || depth % 32 != 0 {
        return None;
    }
    let packed_bytes = format.block().1 as i64;
    let width = *width as i64;
    let mut body = Body(graph);
    let zero = body.float(0.);
    let one = body.float(1.);
    let mut skipped = None;
    let mut x = *x;
    let mut weights_shape = vec![width, blocks, packed_bytes];
    let (weights, output_shape) = match (node.op_type.as_str(), prefix, routes) {
        ("BlockQuantizedMatMul", [], []) => {
            let rows = body.op("Shape", &[x], Int64, [("end", Attribute::Int(-1))]);
            let width = body.vector(&[width]);
            let shape = body.op(
                "Concat",
                &[rows, width],
                Int64,
                [("axis", Attribute::Int(0))],
            );
            (body.reshape(*w, &weights_shape, Uint8), shape)
        }
        (quantized_grouped::PACKED_OP, [experts], [Some(ids)]) => {
            let experts = *experts as i64;
            let ids = body.cast(*ids, Int64);
            let route_shape = body.unary("Shape", ids, Int64);
            let output_width = body.vector(&[width]);
            let shape = body.op(
                "Concat",
                &[route_shape, output_width],
                Int64,
                [("axis", Attribute::Int(0))],
            );
            let no_route = body.int(-1);
            let skip = body.binary("Equal", ids, no_route, Bool);
            let zero_id = body.int(0);
            let negative = body.binary("Less", ids, zero_id, Bool);
            let out_of_range = body.int(experts);
            let checked = body.ternary("Where", [negative, out_of_range, ids], Int64);
            let active = body.ternary("Where", [skip, zero_id, checked], Int64);
            weights_shape.insert(0, experts);
            let weights = body.reshape(*w, &weights_shape, Uint8);
            let weights = body.op(
                "Gather",
                &[weights, active],
                Uint8,
                [("axis", Attribute::Int(0))],
            );
            x = if rank == Some(2) {
                body.unsqueeze(x, &[1], Float32)
            } else if rank == Some(3) {
                let slots = slot_count.filter(|&n| n > 0)? as i64;
                let dim = body.int(1);
                let selections = body.binary("Gather", route_shape, dim, Int64);
                let indices = body.ternary("Range", [zero_id, selections, dim], Int64);
                let slots = body.int(slots);
                let indices = body.binary("Mod", indices, slots, Int64);
                body.op(
                    "Gather",
                    &[x, indices],
                    Float32,
                    [("axis", Attribute::Int(1))],
                )
            } else {
                return None;
            };
            let mask = body.unsqueeze(skip, &[-1], Bool);
            x = body.ternary("Where", [mask, zero, x], Float32);
            skipped = Some(mask);
            (
                body.reshape(weights, &[-1, width, blocks, packed_bytes], Uint8),
                shape,
            )
        }
        _ => return None,
    };
    let x = body.reshape(x, &[-1, blocks, 32], Float32);
    let abs = body.unary("Abs", x, Float32);
    let peak = body.reduce("ReduceMax", abs, &[-1], Float32, true);
    let max_code = body.float(127.);
    let scale = body.binary("Div", peak, max_code, Float32);
    let zero_peak = body.binary("Equal", peak, zero, Bool);
    let nonzero = body.ternary("Where", [zero_peak, one, scale], Float32);
    let reciprocal = body.binary("Div", one, nonzero, Float32);
    let product = body.binary("Mul", x, reciprocal, Float32);

    // Subtracting the floor before comparing to 0.5 avoids a rounded addition.
    let activation = body.round_away(product);
    let min_code = body.float(-127.);
    let activation = body.op("Clip", &[activation, min_code, max_code], Float32, []);
    let activation = body.cast(activation, Int32);
    let activation = body.unsqueeze(activation, &[1], Int32);

    let low = body.take(weights, 0);
    let high = body.take(weights, 1);
    let low = body.cast(low, Int32);
    let high = body.cast(high, Int32);
    let byte = body.int32(256);
    let high = body.binary("Mul", high, byte, Int32);
    let bits = body.binary("Add", low, high, Int32);
    let bits = body.cast(bits, Uint16);
    let half_scale = body.op(
        "BitCast",
        &[bits],
        Float16,
        [("to", Attribute::Int(i64::from(Float16.to_onnx())))],
    );
    let weight_scale = body.cast(half_scale, Float32);
    let codes = body.vector(&(2..packed_bytes).collect::<Vec<_>>());
    let codes = body.op(
        "Gather",
        &[weights, codes],
        Uint8,
        [("axis", Attribute::Int(-1))],
    );
    let codes = if format == Format::Q8_0 {
        let codes = body.op(
            "BitCast",
            &[codes],
            Int8,
            [("to", Attribute::Int(i64::from(Int8.to_onnx())))],
        );
        body.cast(codes, Int32)
    } else {
        let codes = body.cast(codes, Int32);
        let sixteen = body.int32(16);
        let high = body.binary("Div", codes, sixteen, Int32);
        let low = body.binary("Mod", codes, sixteen, Int32);
        let joined = body.op(
            "Concat",
            &[low, high],
            Int32,
            [("axis", Attribute::Int(-1))],
        );
        let midpoint = body.int32(8);
        body.binary("Sub", joined, midpoint, Int32)
    };

    let product = body.binary("Mul", activation, codes, Int32);
    let dot = body.reduce("ReduceSum", product, &[-1], Int32, false);
    let dot = body.cast(dot, Float32);
    let stored_scale = body.cast(scale, Float16);
    let stored_scale = body.cast(stored_scale, Float32);
    let scale_invalid = body.unary("IsInf", stored_scale, Bool);
    let scale_zero = body.binary("Equal", stored_scale, zero, Bool);
    let nonzero_peak = body.unary("Not", zero_peak, Bool);
    let underflow = body.binary("And", scale_zero, nonzero_peak, Bool);
    let scale_invalid = body.binary("Or", scale_invalid, underflow, Bool);
    let input_invalid = body.unary("IsInf", x, Bool);
    let nan = body.unary("IsNaN", x, Bool);
    let input_invalid = body.binary("Or", input_invalid, nan, Bool);
    let activation_invalid = body.binary("Or", input_invalid, scale_invalid, Bool);
    let mut weight_invalid = body.unary("IsInf", weight_scale, Bool);
    let nan = body.unary("IsNaN", weight_scale, Bool);
    weight_invalid = body.binary("Or", weight_invalid, nan, Bool);
    let stored_scale = body.op(
        "Transpose",
        &[stored_scale],
        Float32,
        [("perm", Attribute::Ints(vec![0, 2, 1]))],
    );
    let scales = body.binary("Mul", stored_scale, weight_scale, Float32);
    let products = body.binary("Mul", dot, scales, Float32);
    let mut reduced = body.reduce("ReduceSum", products, &[-1], Float32, false);
    reduced = body.binary("Add", reduced, zero, Float32);

    // Standard ONNX has no Assert. A checked scalar Gather rejects
    // invalid active blocks while making the validation a data dependency.
    if let Some(mask) = skipped {
        let flat = body.reshape(mask, &[-1, 1], Bool);
        let flat = body.unsqueeze(flat, &[-1], Bool);
        let valid = body.unary("Not", flat, Bool);
        weight_invalid = body.binary("And", weight_invalid, valid, Bool);
    }
    let activation_invalid = invalid_flag(&mut body, activation_invalid);
    let weight_invalid = invalid_flag(&mut body, weight_invalid);
    let invalid = body.binary("Max", activation_invalid, weight_invalid, Int64);
    let zeros = body.vector(&[0, 0]);
    let index = body.binary("Add", invalid, invalid, Int64);
    let checked = body.binary("Gather", zeros, index, Int64);
    let checked = body.cast(checked, Float32);
    reduced = body.binary("Add", reduced, checked, Float32);
    let mut result = if let Some(mask) = skipped {
        let out = body.op("Reshape", &[reduced, output_shape], Float32, []);
        Node::new(
            node.id,
            "Where",
            vec![Some(mask), Some(zero), Some(out)],
            vec![*output],
        )
    } else {
        Node::new(
            node.id,
            "Reshape",
            vec![Some(reduced), Some(output_shape)],
            vec![*output],
        )
    };
    result.version = Some(29);
    Some(result)
}

fn invalid_flag(body: &mut Body<'_>, input: ValueId) -> ValueId {
    let input = body.cast(input, Int64);
    // Append a valid lane so the reduction also accepts empty inputs.
    let input = body.reshape(input, &[-1], Int64);
    let zero = body.vector(&[0]);
    let input = body.op(
        "Concat",
        &[input, zero],
        Int64,
        [("axis", Attribute::Int(0))],
    );
    body.reduce("ReduceMax", input, &[0], Int64, false)
}
