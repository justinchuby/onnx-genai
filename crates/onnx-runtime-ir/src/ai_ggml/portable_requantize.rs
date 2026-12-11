use super::{inline_constant, movement::PACKED_CPY, portable_body::Body};
use crate::{
    Attribute, DataType, Graph, Node, ValueId,
    dequantize_packed::{Format, Metadata},
};
use DataType::{Bool, Float8E4M3FN, Float16, Float32, Int8, Int32, Int64, Uint8, Uint16};
mod fp4;
mod iq4;
mod k_quants;
use fp4::encode_fp4;
use iq4::encode_iq4;
use k_quants::{encode_affine_k, encode_q3_k, encode_q6_k};

use Format::{
    F8E4M3, Iq4Nl, Iq4Xs, Mxfp4, Nvfp4, Q1_0, Q2_0, Q2K, Q3K, Q4_0, Q4_1, Q4K, Q5_0, Q5_1, Q5K,
    Q6K, Q8_0, Tq1_0, Tq2_0,
};

pub fn expand(graph: &mut Graph, node: &Node) -> Option<Node> {
    let metadata = Metadata::from_node(node).ok()?;
    let format = metadata.format();
    if !matches!(
        format,
        F8E4M3
            | Q1_0
            | Q2_0
            | Q4_0
            | Q4_1
            | Q5_0
            | Q5_1
            | Q2K
            | Q3K
            | Q4K
            | Q5K
            | Q6K
            | Q8_0
            | Tq1_0
            | Tq2_0
            | Mxfp4
            | Nvfp4
            | Iq4Nl
            | Iq4Xs
    ) {
        return None;
    }
    let [Some(output)] = node.outputs.as_slice() else {
        return None;
    };
    let mut body = Body(graph);
    let source = match (node.op_type.as_str(), node.inputs.as_slice()) {
        (super::PACKED_ADD, [Some(packed), Some(rhs)]) => {
            let weight = body.op(
                "DequantizePacked",
                &[*packed],
                Float32,
                [
                    ("format", Attribute::String(format.name().into())),
                    (
                        "shape",
                        Attribute::Ints(metadata.shape().iter().map(|&n| n as i64).collect()),
                    ),
                ],
            );
            body.binary("Add", weight, *rhs, Float32)
        }
        (PACKED_CPY, [Some(x)]) => body.cast(*x, Float32),
        _ => return None,
    };
    let encoded = if format == F8E4M3 {
        let fp8 = body.cast(source, Float8E4M3FN);
        let bytes = bit_cast(&mut body, fp8, Uint8);
        let nan = body.unary("IsNaN", source, Bool);
        let magnitude = body.unary("Abs", source, Float32);
        let max = body.float(448.);
        let saturated = body.binary("GreaterOrEqual", magnitude, max, Bool);
        let zero = body.float(0.);
        let negative = body.binary("Less", source, zero, Bool);
        let positive = byte(&mut body, 0x7e);
        let negative_value = byte(&mut body, 0xfe);
        let limit = body.ternary("Where", [negative, negative_value, positive], Uint8);
        let bytes = body.ternary("Where", [saturated, limit, bytes], Uint8);
        let nan_code = byte(&mut body, 0x7f);
        body.ternary("Where", [nan, nan_code, bytes], Uint8)
    } else {
        let block = body.reshape(source, &[-1, format.block().0 as i64], Float32);
        let invalid = nonfinite(&mut body, block);
        let (encoded, invalid) = if format == Q1_0 {
            let abs = body.unary("Abs", block, Float32);
            let sum = body.reduce("ReduceSum", abs, &[-1], Float32, true);
            let width = body.float(format.block().0 as f32);
            let scale = body.binary("Div", sum, width, Float32);
            let zero = body.float(0.);
            let sign = body.binary("GreaterOrEqual", block, zero, Bool);
            let lanes = body.cast(sign, Int32);
            let indices = (0..format.block().0).map(|i| i as i64).collect::<Vec<_>>();
            let codes = pack(&mut body, lanes, &indices, &[1, 2, 4, 8, 16, 32, 64, 128]);
            let header = scale_bytes(&mut body, scale);
            let payload = body.cast(codes, Uint8);
            let encoded = concat(&mut body, &[header, payload], Uint8);
            let bad_scale = nonfinite(&mut body, scale);
            (encoded, body.binary("Or", invalid, bad_scale, Bool))
        } else if matches!(format, Q2K | Q4K | Q5K) {
            encode_affine_k(&mut body, format, block, invalid)
        } else if format == Q3K {
            encode_q3_k(&mut body, block, invalid)
        } else if format == Q6K {
            encode_q6_k(&mut body, block, invalid)
        } else if matches!(format, Iq4Nl | Iq4Xs) {
            encode_iq4(&mut body, format == Iq4Xs, block, invalid)
        } else if matches!(format, Mxfp4 | Nvfp4) {
            encode_fp4(&mut body, format, block, invalid)
        } else {
            encode_block(&mut body, format, block, invalid)?
        };
        // An out-of-range Gather is the portable assertion for an input
        // that the GGML encoder cannot encode. Zero is the success byte.
        let invalid = body.cast(invalid, Int64);
        let invalid = body.reshape(invalid, &[-1], Int64);
        let valid = body.vector(&[0]);
        let invalid = body.op(
            "Concat",
            &[invalid, valid],
            Int64,
            [("axis", Attribute::Int(0))],
        );
        let invalid = body.reduce("ReduceMax", invalid, &[0], Int64, false);
        let zeros = inline_constant(body.0, Uint8, vec![1], vec![0]);
        let checked = body.binary("Gather", zeros, invalid, Uint8);
        let encoded = body.cast(encoded, Int32);
        let checked = body.cast(checked, Int32);
        let checked = body.binary("Add", encoded, checked, Int32);
        body.cast(checked, Uint8)
    };
    let dims = body.vector(&[-1]);
    let mut result = Node::new(
        node.id,
        "Reshape",
        vec![Some(encoded), Some(dims)],
        vec![*output],
    );
    result.version = Some(29);
    Some(result)
}

fn encode_block(
    body: &mut Body<'_>,
    format: Format,
    block: ValueId,
    invalid: ValueId,
) -> Option<(ValueId, ValueId)> {
    let zero = body.float(0.);
    let one = body.float(1.);
    let abs = body.unary("Abs", block, Float32);
    let peak = extremum(body, abs, block, "ArgMax");
    let abs_peak = body.unary("Abs", peak, Float32);
    let all_zero = body.binary("Equal", abs_peak, zero, Bool);
    let peak = body.ternary("Where", [all_zero, zero, peak], Float32);
    let affine = matches!(format, Q4_1 | Q5_1);
    let five_bit = matches!(format, Q5_0 | Q5_1);
    let mut min = None;
    let scale = match format {
        Q2_0 | Tq1_0 | Tq2_0 => abs_peak,
        Q4_0 | Q5_0 | Q8_0 => {
            let (peak, divisor) = match format {
                Q4_0 => (peak, -8.),
                Q5_0 => (peak, -16.),
                _ => (abs_peak, 127.),
            };
            let divisor = body.float(divisor);
            body.binary("Div", peak, divisor, Float32)
        }
        Q4_1 | Q5_1 => {
            let lowest = extremum(body, block, block, "ArgMin");
            let highest = extremum(body, block, block, "ArgMax");
            min = Some(lowest);
            let range = body.binary("Sub", highest, lowest, Float32);
            let levels = body.float(if five_bit { 31. } else { 15. });
            body.binary("Div", range, levels, Float32)
        }
        _ => return None,
    };
    let is_zero = body.binary("Equal", scale, zero, Bool);
    let reciprocal = body.binary("Div", one, scale, Float32);
    let reciprocal = body.ternary("Where", [is_zero, zero, reciprocal], Float32);
    let scale_invalid = nonfinite(body, scale);
    let inverse_invalid = nonfinite(body, reciprocal);
    let bad = body.binary("Or", scale_invalid, inverse_invalid, Bool);
    let invalid = body.binary("Or", invalid, bad, Bool);
    let mut headers = vec![scale_bytes(body, scale)];
    let block = if let Some(min) = min {
        headers.push(scale_bytes(body, min));
        body.binary("Sub", block, min, Float32)
    } else {
        block
    };
    let scaled = body.binary("Mul", block, reciprocal, Float32);
    let encoded = match format {
        Q8_0 => {
            let rounded = body.round_away(scaled);
            let codes = body.cast(rounded, Int8);
            let payload = bit_cast(body, codes, Uint8);
            concat(body, &[headers[0], payload], Uint8)
        }
        Q2_0 | Tq1_0 | Tq2_0 => {
            let rounded = body.round_away(scaled);
            let rounded = body.binary("Add", rounded, one, Float32);
            let trits = body.cast(rounded, Int32);
            let payload = match format {
                Q2_0 => pack(
                    body,
                    trits,
                    &(0..format.block().0 as i64).collect::<Vec<_>>(),
                    &[1, 4, 16, 64],
                ),
                Tq2_0 => {
                    let indices = (0..64)
                        .flat_map(|i| (0..4).map(move |plane| i / 32 * 128 + i % 32 + plane * 32))
                        .collect::<Vec<_>>();
                    pack(body, trits, &indices, &[1, 4, 16, 64])
                }
                _ => {
                    let mut parts = Vec::new();
                    for (start, stride, weights) in [
                        (0, 32, &[81, 27, 9, 3, 1][..]),
                        (160, 16, &[81, 27, 9, 3, 1][..]),
                        (240, 4, &[81, 27, 9, 3][..]),
                    ] {
                        let indices = (0..stride)
                            .flat_map(|i| {
                                (0..weights.len() as i64)
                                    .map(move |plane| start + i + plane * stride)
                            })
                            .collect::<Vec<_>>();
                        parts.push(pack(body, trits, &indices, weights));
                    }
                    let codes = concat(body, &parts, Int32);
                    let shift = body.int32(256);
                    let round = body.int32(242);
                    let denom = body.int32(243);
                    let codes = body.binary("Mul", codes, shift, Int32);
                    let codes = body.binary("Add", codes, round, Int32);
                    body.binary("Div", codes, denom, Int32)
                }
            };
            let payload = body.cast(payload, Uint8);
            if format == Q2_0 {
                concat(body, &[headers[0], payload], Uint8)
            } else {
                concat(body, &[payload, headers[0]], Uint8)
            }
        }
        _ => {
            let offset = body.float(if affine {
                0.5
            } else if five_bit {
                16.5
            } else {
                8.5
            });
            let limit = body.float(if five_bit { 31. } else { 15. });
            let shifted = body.binary("Add", scaled, offset, Float32);
            let codes = body.op("Clip", &[shifted, zero, limit], Float32, []);
            let codes = body.cast(codes, Int32);
            let sixteen = body.int32(16);
            if five_bit {
                let high = body.binary("Div", codes, sixteen, Int32);
                let high = pack(
                    body,
                    high,
                    &(0..32).collect::<Vec<_>>(),
                    &[1, 2, 4, 8, 16, 32, 64, 128],
                );
                headers.push(body.cast(high, Uint8));
            }
            let low = body.binary("Mod", codes, sixteen, Int32);
            let indices = (0..16).flat_map(|i| [i, i + 16]).collect::<Vec<_>>();
            let packed = pack(body, low, &indices, &[1, 16]);
            headers.push(body.cast(packed, Uint8));
            concat(body, &headers, Uint8)
        }
    };
    Some((encoded, invalid))
}

fn scale_ratio(body: &mut Body<'_>, numerator: ValueId, denominator: ValueId) -> ValueId {
    let zero = body.float(0.);
    let valid = body.binary("Greater", denominator, zero, Bool);
    let scale = body.binary("Div", numerator, denominator, Float32);
    body.ternary("Where", [valid, scale, zero], Float32)
}

fn float_vector(body: &mut Body<'_>, values: &[f32]) -> ValueId {
    inline_constant(
        body.0,
        Float32,
        vec![values.len()],
        values.iter().flat_map(|n| n.to_le_bytes()).collect(),
    )
}

fn nonfinite(body: &mut Body<'_>, value: ValueId) -> ValueId {
    let nan = body.unary("IsNaN", value, Bool);
    let inf = body.unary("IsInf", value, Bool);
    body.binary("Or", nan, inf, Bool)
}

fn byte(body: &mut Body<'_>, value: u8) -> ValueId {
    inline_constant(body.0, Uint8, vec![], vec![value])
}

fn bit_cast(body: &mut Body<'_>, input: ValueId, dtype: DataType) -> ValueId {
    body.op(
        "BitCast",
        &[input],
        dtype,
        [("to", Attribute::Int(i64::from(dtype.to_onnx())))],
    )
}

fn concat(body: &mut Body<'_>, inputs: &[ValueId], dtype: DataType) -> ValueId {
    body.op("Concat", inputs, dtype, [("axis", Attribute::Int(-1))])
}

fn extremum(body: &mut Body<'_>, order: ValueId, values: ValueId, op: &str) -> ValueId {
    let i = body.op(op, &[order], Int64, [("axis", Attribute::Int(-1))]);
    body.op(
        "GatherElements",
        &[values, i],
        Float32,
        [("axis", Attribute::Int(-1))],
    )
}

fn scale_bytes(body: &mut Body<'_>, scale: ValueId) -> ValueId {
    let half = body.cast(scale, Float16);
    let bits = bit_cast(body, half, Uint16);
    let bits = body.cast(bits, Int32);
    let byte = body.int32(256);
    let lo = body.binary("Mod", bits, byte, Int32);
    let hi = body.binary("Div", bits, byte, Int32);
    let joined = concat(body, &[lo, hi], Int32);
    body.cast(joined, Uint8)
}

fn pack(body: &mut Body<'_>, lanes: ValueId, indices: &[i64], weights: &[i32]) -> ValueId {
    let indices = inline_constant(
        body.0,
        Int64,
        vec![indices.len() / weights.len(), weights.len()],
        indices.iter().flat_map(|n| n.to_le_bytes()).collect(),
    );
    let weights = inline_constant(
        body.0,
        Int32,
        vec![weights.len()],
        weights.iter().flat_map(|n| n.to_le_bytes()).collect(),
    );
    let lanes = body.op(
        "Gather",
        &[lanes, indices],
        Int32,
        [("axis", Attribute::Int(-1))],
    );
    let scaled = body.binary("Mul", lanes, weights, Int32);
    body.reduce("ReduceSum", scaled, &[-1], Int32, false)
}
