use super::{inline_constant, movement::PACKED_CPY, portable_body::Body};
use crate::{
    Attribute, DataType, Graph, Node, ValueId,
    dequantize_packed::{Format, IQ4_NL_CODEBOOK, Metadata},
};
use DataType::{Bool, Float8E4M3FN, Float16, Float32, Int8, Int32, Int64, Uint8, Uint16};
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

fn encode_affine_k(
    body: &mut Body<'_>,
    format: Format,
    block: ValueId,
    mut invalid: ValueId,
) -> (ValueId, ValueId) {
    let q2 = format == Q2K;
    let (width, count, limit, offset, steps) = match format {
        Q2K => (16, 16, 3., -0.5, 15),
        Q4K => (32, 8, 15., -1., 20),
        _ => (32, 8, 31., -0.5, 15),
    };
    let values = body.reshape(block, &[-1, count, width], Float32);
    let zero = body.float(0.);
    let one = body.float(1.);
    let levels = body.float(limit);
    let abs = body.unary("Abs", values, Float32);
    let weight = if q2 {
        abs
    } else {
        let square = body.binary("Mul", values, values, Float32);
        let mean = body.reduce("ReduceMean", square, &[-1], Float32, true);
        let rms = body.unary("Sqrt", mean, Float32);
        body.binary("Add", abs, rms, Float32)
    };
    let sum_w = body.reduce("ReduceSum", weight, &[-1], Float32, true);
    let wx = body.binary("Mul", weight, values, Float32);
    let sum_x = body.reduce("ReduceSum", wx, &[-1], Float32, true);
    let min = body.reduce("ReduceMin", values, &[-1], Float32, true);
    let mut min = body.binary("Min", min, zero, Float32);
    let max = body.reduce("ReduceMax", values, &[-1], Float32, true);
    let flat = body.binary("Equal", max, min, Bool);
    let difference = body.binary("Sub", max, min, Float32);
    let difference = body.ternary("Where", [flat, one, difference], Float32);
    let inverse = body.binary("Div", levels, difference, Float32);
    let mut scale = body.binary("Div", one, inverse, Float32);
    let mut codes = affine_codes(body, values, min, inverse, zero, levels);
    let mut best = affine_error(body, values, codes, scale, min, weight, q2);
    let mut failed = nonfinite(body, best);
    let bad = nonfinite(body, inverse);
    failed = body.binary("Or", failed, bad, Bool);
    for step in 0..=steps {
        let numerator = body.float(offset + 0.1 * step as f32 + limit);
        let range = body.binary("Sub", max, min, Float32);
        let range = body.ternary("Where", [flat, one, range], Float32);
        let inverse = body.binary("Div", numerator, range, Float32);
        let candidate = affine_codes(body, values, min, inverse, zero, levels);
        let weighted_code = body.binary("Mul", weight, candidate, Float32);
        let sum_l = body.reduce("ReduceSum", weighted_code, &[-1], Float32, true);
        let weighted_square = body.binary("Mul", weighted_code, candidate, Float32);
        let sum_l2 = body.reduce("ReduceSum", weighted_square, &[-1], Float32, true);
        let weighted_cross = body.binary("Mul", weighted_code, values, Float32);
        let sum_xl = body.reduce("ReduceSum", weighted_cross, &[-1], Float32, true);
        let det_a = body.binary("Mul", sum_w, sum_l2, Float32);
        let det_b = body.binary("Mul", sum_l, sum_l, Float32);
        let determinant = body.binary("Sub", det_a, det_b, Float32);
        let scale_a = body.binary("Mul", sum_w, sum_xl, Float32);
        let scale_b = body.binary("Mul", sum_x, sum_l, Float32);
        let scale_c = body.binary("Sub", scale_a, scale_b, Float32);
        let candidate_scale = body.binary("Div", scale_c, determinant, Float32);
        let min_a = body.binary("Mul", sum_l2, sum_x, Float32);
        let min_b = body.binary("Mul", sum_l, sum_xl, Float32);
        let min_c = body.binary("Sub", min_a, min_b, Float32);
        let candidate_min = body.binary("Div", min_c, determinant, Float32);
        let positive_min = body.binary("Greater", candidate_min, zero, Bool);
        let zero_scale = body.binary("Div", sum_xl, sum_l2, Float32);
        let candidate_scale = body.ternary(
            "Where",
            [positive_min, zero_scale, candidate_scale],
            Float32,
        );
        let candidate_min = body.ternary("Where", [positive_min, zero, candidate_min], Float32);
        let error = affine_error(
            body,
            values,
            candidate,
            candidate_scale,
            candidate_min,
            weight,
            q2,
        );
        let better = body.binary("Less", error, best, Bool);
        let admissible = body.binary("Greater", determinant, zero, Bool);
        let better = body.binary("And", better, admissible, Bool);
        let active = body.unary("Not", flat, Bool);
        let better = body.binary("And", better, active, Bool);
        best = body.ternary("Where", [better, error, best], Float32);
        scale = body.ternary("Where", [better, candidate_scale, scale], Float32);
        min = body.ternary("Where", [better, candidate_min, min], Float32);
        codes = body.ternary("Where", [better, candidate, codes], Float32);
        let bad_det = nonfinite(body, determinant);
        let bad_inv = nonfinite(body, inverse);
        let bad = body.binary("Or", bad_det, bad_inv, Bool);
        failed = body.binary("Or", failed, bad, Bool);
    }
    let active = body.unary("Not", flat, Bool);
    let failed = body.binary("And", failed, active, Bool);
    invalid = combine_group_flags(body, invalid, failed);
    scale = body.ternary("Where", [flat, zero, scale], Float32);
    codes = body.ternary("Where", [flat, zero, codes], Float32);
    let min = body.unary("Neg", min, Float32);
    let dims = [-1, count];
    let scales = body.reshape(scale, &dims, Float32);
    let mins = body.reshape(min, &dims, Float32);
    let storage_limit = body.float(if q2 { 15. } else { 63. });
    let (d, ls, scale_bad) = affine_header(body, scales, storage_limit, zero);
    let (m, lm, min_bad) = affine_header(body, mins, storage_limit, zero);
    let header_bad = body.binary("Or", scale_bad, min_bad, Bool);
    invalid = body.binary("Or", invalid, header_bad, Bool);
    let step = body.binary("Mul", d, ls, Float32);
    let step = body.unsqueeze(step, &[-1], Float32);
    let offset = body.binary("Mul", m, lm, Float32);
    let offset = body.unsqueeze(offset, &[-1], Float32);
    let offset = body.unary("Neg", offset, Float32);
    let adjusted = body.binary("Sub", values, offset, Float32);
    let adjusted = body.binary("Div", adjusted, step, Float32);
    let adjusted = quant_q6(body, adjusted, zero, levels);
    let no_step = body.binary("Equal", step, zero, Bool);
    let codes = body.ternary("Where", [no_step, codes, adjusted], Float32);
    let codes = body.reshape(codes, &[-1, 256], Float32);
    let codes = body.cast(codes, Int32);
    let ls = body.cast(ls, Int32);
    let lm = body.cast(lm, Int32);
    let sixteen = body.int32(16);
    let d = scale_bytes(body, d);
    let m = scale_bytes(body, m);
    if q2 {
        let shifted = body.binary("Mul", lm, sixteen, Int32);
        let local = body.binary("Add", ls, shifted, Int32);
        let indices = (0..64)
            .flat_map(|lane| (0..4).map(move |plane| lane / 32 * 128 + lane % 32 + plane * 32))
            .collect::<Vec<_>>();
        let payload = pack(body, codes, &indices, &[1, 4, 16, 64]);
        let local = body.cast(local, Uint8);
        let payload = body.cast(payload, Uint8);
        return (concat(body, &[local, payload, d, m], Uint8), invalid);
    }
    let mut headers = vec![d, m];
    let start = body.vector(&[0, 1, 2, 3]);
    let tail = body.vector(&[4, 5, 6, 7]);
    let sixty_four = body.int32(64);
    let mut last = None;
    for local in [ls, lm] {
        let early = body.op(
            "Gather",
            &[local, start],
            Int32,
            [("axis", Attribute::Int(-1))],
        );
        let late = body.op(
            "Gather",
            &[local, tail],
            Int32,
            [("axis", Attribute::Int(-1))],
        );
        let high = body.binary("Div", late, sixteen, Int32);
        let high = body.binary("Mul", high, sixty_four, Int32);
        let packed = body.binary("Add", early, high, Int32);
        headers.push(body.cast(packed, Uint8));
        let low = body.binary("Mod", late, sixteen, Int32);
        if let Some(ls_low) = last {
            let shifted = body.binary("Mul", low, sixteen, Int32);
            let packed = body.binary("Add", ls_low, shifted, Int32);
            headers.push(body.cast(packed, Uint8));
        }
        last = Some(low);
    }
    if format == Q5K {
        let high = body.binary("Div", codes, sixteen, Int32);
        let indices = (0..32)
            .flat_map(|lane| (0..8).map(move |plane| lane + plane * 32))
            .collect::<Vec<_>>();
        let packed = pack(body, high, &indices, &[1, 2, 4, 8, 16, 32, 64, 128]);
        headers.push(body.cast(packed, Uint8));
    }
    let low = body.binary("Mod", codes, sixteen, Int32);
    let indices = (0..128)
        .flat_map(|lane| [lane / 32 * 64 + lane % 32, lane / 32 * 64 + lane % 32 + 32])
        .collect::<Vec<_>>();
    let payload = pack(body, low, &indices, &[1, 16]);
    headers.push(body.cast(payload, Uint8));
    (concat(body, &headers, Uint8), invalid)
}

fn affine_codes(
    body: &mut Body<'_>,
    values: ValueId,
    offset: ValueId,
    inverse: ValueId,
    low: ValueId,
    high: ValueId,
) -> ValueId {
    let centered = body.binary("Sub", values, offset, Float32);
    let scaled = body.binary("Mul", inverse, centered, Float32);
    quant_q6(body, scaled, low, high)
}

fn affine_error(
    body: &mut Body<'_>,
    values: ValueId,
    codes: ValueId,
    scale: ValueId,
    min: ValueId,
    weight: ValueId,
    absolute: bool,
) -> ValueId {
    let value = body.binary("Mul", scale, codes, Float32);
    let predicted = body.binary("Add", value, min, Float32);
    let diff = body.binary("Sub", predicted, values, Float32);
    let loss = if absolute {
        body.unary("Abs", diff, Float32)
    } else {
        body.binary("Mul", diff, diff, Float32)
    };
    let loss = body.binary("Mul", weight, loss, Float32);
    body.reduce("ReduceSum", loss, &[-1], Float32, true)
}

fn affine_header(
    body: &mut Body<'_>,
    values: ValueId,
    limit: ValueId,
    zero: ValueId,
) -> (ValueId, ValueId, ValueId) {
    let maximum = body.reduce("ReduceMax", values, &[-1], Float32, true);
    let maximum = body.binary("Max", maximum, zero, Float32);
    let inverse = body.binary("Div", limit, maximum, Float32);
    let positive = body.binary("Greater", maximum, zero, Bool);
    let inverse = body.ternary("Where", [positive, inverse, zero], Float32);
    let scaled = body.binary("Mul", inverse, values, Float32);
    let codes = quant_q6(body, scaled, zero, limit);
    let scale = body.binary("Div", maximum, limit, Float32);
    let scale = body.cast(scale, Float16);
    let scale = body.cast(scale, Float32);
    let invalid_inversion = nonfinite(body, inverse);
    let invalid_scale = nonfinite(body, scale);
    let invalid = body.binary("Or", invalid_inversion, invalid_scale, Bool);
    (scale, codes, invalid)
}

fn combine_group_flags(body: &mut Body<'_>, invalid: ValueId, group: ValueId) -> ValueId {
    let group = body.cast(group, Int64);
    let group = body.reduce("ReduceMax", group, &[1, 2], Int64, true);
    let group = body.reshape(group, &[-1, 1], Int64);
    let group = body.cast(group, Bool);
    body.binary("Or", invalid, group, Bool)
}

fn encode_q3_k(body: &mut Body<'_>, block: ValueId, mut invalid: ValueId) -> (ValueId, ValueId) {
    let groups = body.reshape(block, &[-1, 16, 16], Float32);
    let abs = body.unary("Abs", groups, Float32);
    let peak = extremum(body, abs, groups, "ArgMax");
    let eps = body.float(1e-15);
    let abs_peak = body.unary("Abs", peak, Float32);
    let tiny = body.binary("Less", abs_peak, eps, Bool);
    let zero = body.float(0.);
    let one = body.float(1.);
    let low = body.float(-4.);
    let high = body.float(3.);
    let peak = body.ternary("Where", [tiny, one, peak], Float32);
    let inverse = body.binary("Div", low, peak, Float32);
    let scaled = body.binary("Mul", inverse, groups, Float32);
    let levels = quant_q6(body, scaled, low, high);
    let square = body.binary("Mul", groups, groups, Float32);
    let weighted = body.binary("Mul", square, groups, Float32);
    let lx = body.binary("Mul", weighted, levels, Float32);
    let l2 = body.binary("Mul", square, levels, Float32);
    let l2 = body.binary("Mul", l2, levels, Float32);
    let mut sum_lx = body.reduce("ReduceSum", lx, &[-1], Float32, true);
    let mut sum_l2 = body.reduce("ReduceSum", l2, &[-1], Float32, true);
    let mut failed = body.unary("IsNaN", zero, Bool);
    let mut lanes = Vec::with_capacity(16);
    for lane in 0..16 {
        let index = body.vector(&[lane]);
        let read = |body: &mut Body<'_>, input| {
            body.op(
                "Gather",
                &[input, index],
                Float32,
                [("axis", Attribute::Int(-1))],
            )
        };
        lanes.push((
            read(body, groups),
            read(body, square),
            read(body, weighted),
            read(body, levels),
        ));
    }
    for _ in 0..5 {
        for (x, weight, weighted, level) in &mut lanes {
            let old_x = body.binary("Mul", *weighted, *level, Float32);
            let lx = body.binary("Sub", sum_lx, old_x, Float32);
            let old_q = body.binary("Mul", *weight, *level, Float32);
            let old_q = body.binary("Mul", old_q, *level, Float32);
            let l2 = body.binary("Sub", sum_l2, old_q, Float32);
            let numerator = body.binary("Mul", *x, l2, Float32);
            let proposed = body.binary("Div", numerator, lx, Float32);
            let candidate = quant_q6(body, proposed, low, high);
            let different = body.binary("Equal", candidate, *level, Bool);
            let different = body.unary("Not", different, Bool);
            let lx_positive = body.binary("Greater", lx, zero, Bool);
            let consider = body.binary("And", different, lx_positive, Bool);
            let add_x = body.binary("Mul", *weighted, candidate, Float32);
            let next_lx = body.binary("Add", lx, add_x, Float32);
            let add_q = body.binary("Mul", *weight, candidate, Float32);
            let add_q = body.binary("Mul", add_q, candidate, Float32);
            let next_l2 = body.binary("Add", l2, add_q, Float32);
            let score = body.binary("Mul", next_lx, next_lx, Float32);
            let score = body.binary("Mul", score, sum_l2, Float32);
            let threshold = body.binary("Mul", sum_lx, sum_lx, Float32);
            let threshold = body.binary("Mul", threshold, next_l2, Float32);
            let better = body.binary("Greater", score, threshold, Bool);
            let positive = body.binary("Greater", next_l2, zero, Bool);
            let better = body.binary("And", better, positive, Bool);
            let better = body.binary("And", better, consider, Bool);
            *level = body.ternary("Where", [better, candidate, *level], Float32);
            sum_lx = body.ternary("Where", [better, next_lx, sum_lx], Float32);
            sum_l2 = body.ternary("Where", [better, next_l2, sum_l2], Float32);
            let a = nonfinite(body, score);
            let b = nonfinite(body, threshold);
            let bad = body.binary("Or", a, b, Bool);
            let bad = body.binary("And", bad, consider, Bool);
            failed = body.binary("Or", failed, bad, Bool);
        }
    }
    let scales = scale_ratio(body, sum_lx, sum_l2);
    let bad_scale = nonfinite(body, scales);
    failed = body.binary("Or", failed, bad_scale, Bool);
    let active = body.unary("Not", tiny, Bool);
    failed = body.binary("And", failed, active, Bool);
    invalid = combine_group_flags(body, invalid, failed);
    let scales = body.ternary("Where", [tiny, zero, scales], Float32);
    let scales = body.reshape(scales, &[-1, 16], Float32);
    let abs = body.unary("Abs", scales, Float32);
    let peak = extremum(body, abs, scales, "ArgMax");
    let no_peak = body.binary("Equal", peak, zero, Bool);
    let peak = body.ternary("Where", [no_peak, one, peak], Float32);
    let numerator = body.float(-32.);
    let inverse = body.binary("Div", numerator, peak, Float32);
    let global = body.binary("Div", one, inverse, Float32);
    let global = body.cast(global, Float16);
    let global = body.cast(global, Float32);
    let global = body.ternary("Where", [no_peak, zero, global], Float32);
    let bad_scale = nonfinite(body, global);
    let bad_inverse = nonfinite(body, inverse);
    let bad = body.binary("Or", bad_scale, bad_inverse, Bool);
    invalid = body.binary("Or", invalid, bad, Bool);
    let levels = body.binary("Mul", scales, inverse, Float32);
    let low_scale = body.float(-32.);
    let high_scale = body.float(31.);
    let signed = quant_q6(body, levels, low_scale, high_scale);
    let step = body.binary("Mul", global, signed, Float32);
    let step = body.unsqueeze(step, &[-1], Float32);
    let no_step = body.binary("Equal", step, zero, Bool);
    let updated = body.binary("Div", groups, step, Float32);
    let updated = quant_q6(body, updated, low, high);
    let bias = body.float(4.);
    let updated = body.binary("Add", updated, bias, Float32);
    let originals = lanes
        .into_iter()
        .map(|(_, _, _, value)| value)
        .collect::<Vec<_>>();
    let originals = concat(body, &originals, Float32);
    let originals = body.binary("Add", originals, bias, Float32);
    let originals = body.ternary("Where", [tiny, zero, originals], Float32);
    let codes = body.ternary("Where", [no_step, originals, updated], Float32);
    let codes = body.reshape(codes, &[-1, 256], Float32);
    let codes = body.cast(codes, Int32);
    let four = body.int32(4);
    let l = body.binary("Mod", codes, four, Int32);
    let h = body.binary("Div", codes, four, Int32);
    let low_idx = (0..64)
        .flat_map(|lane| (0..4).map(move |i| lane / 32 * 128 + lane % 32 + i * 32))
        .collect::<Vec<_>>();
    let high_idx = (0..32)
        .flat_map(|lane| (0..8).map(move |i| lane + i * 32))
        .collect::<Vec<_>>();
    let low_payload = pack(body, l, &low_idx, &[1, 4, 16, 64]);
    let high_payload = pack(body, h, &high_idx, &[1, 2, 4, 8, 16, 32, 64, 128]);
    let bias = body.float(32.);
    let scale_codes = body.binary("Add", signed, bias, Float32);
    let scale_codes = body.ternary("Where", [no_peak, zero, scale_codes], Float32);
    let scale_codes = body.cast(scale_codes, Int32);
    let sixteen = body.int32(16);
    let low_scales = body.binary("Mod", scale_codes, sixteen, Int32);
    let high_scales = body.binary("Div", scale_codes, sixteen, Int32);
    let low_idx = (0..8).flat_map(|lane| [lane, lane + 8]).collect::<Vec<_>>();
    let high_idx = (0..4)
        .flat_map(|lane| (0..4).map(move |i| lane + 4 * i))
        .collect::<Vec<_>>();
    let low_scales = pack(body, low_scales, &low_idx, &[1, 16]);
    let high_scales = pack(body, high_scales, &high_idx, &[1, 4, 16, 64]);
    let payload = [high_payload, low_payload, low_scales, high_scales].map(|x| body.cast(x, Uint8));
    let scale = scale_bytes(body, global);
    (
        concat(body, &[payload.as_slice(), &[scale]].concat(), Uint8),
        invalid,
    )
}

fn encode_q6_k(body: &mut Body<'_>, block: ValueId, invalid: ValueId) -> (ValueId, ValueId) {
    let groups = body.reshape(block, &[-1, 16, 16], Float32);
    let abs = body.unary("Abs", groups, Float32);
    let peak = extremum(body, abs, groups, "ArgMax");
    let peak_abs = body.unary("Abs", peak, Float32);
    let epsilon = body.float(1.0e-15);
    let tiny = body.binary("Less", peak_abs, epsilon, Bool);
    let zero = body.float(0.);
    let one = body.float(1.);
    let valid_peak = body.ternary("Where", [tiny, one, peak], Float32);
    let square = body.binary("Mul", groups, groups, Float32);
    let weighted = body.binary("Mul", square, groups, Float32);
    let low = body.float(-32.);
    let high = body.float(31.);
    let mut inverse = body.binary("Div", low, valid_peak, Float32);
    let (x, q) = fit_q6(body, groups, square, weighted, inverse, low, high);
    let mut scale = scale_ratio(body, x, q);
    let mut best = body.binary("Mul", scale, x, Float32);
    let valid = body.unary("Not", tiny, Bool);
    let mut local_bad = nonfinite(body, scale);
    for step in (-9..=9).filter(|&step| step != 0) {
        let numerator = body.float(-(32. + 0.1 * step as f32));
        let candidate = body.binary("Div", numerator, valid_peak, Float32);
        let (x, q) = fit_q6(body, groups, square, weighted, candidate, low, high);
        let score = body.binary("Mul", x, x, Float32);
        let threshold = body.binary("Mul", best, q, Float32);
        let better = body.binary("Greater", score, threshold, Bool);
        let positive = body.binary("Greater", q, zero, Bool);
        let better = body.binary("And", better, positive, Bool);
        let ratio = scale_ratio(body, x, q);
        let objective = body.binary("Mul", ratio, x, Float32);
        scale = body.ternary("Where", [better, ratio, scale], Float32);
        inverse = body.ternary("Where", [better, candidate, inverse], Float32);
        best = body.ternary("Where", [better, objective, best], Float32);
        let bad_score = nonfinite(body, score);
        let bad_threshold = nonfinite(body, threshold);
        let bad = body.binary("Or", bad_score, bad_threshold, Bool);
        local_bad = body.binary("Or", local_bad, bad, Bool);
    }
    let bad_scale = nonfinite(body, scale);
    local_bad = body.binary("Or", local_bad, bad_scale, Bool);
    local_bad = body.binary("And", local_bad, valid, Bool);
    let local_bad = body.cast(local_bad, Int64);
    let local_bad = body.reduce("ReduceMax", local_bad, &[1, 2], Int64, true);
    let local_bad = body.reshape(local_bad, &[-1, 1], Int64);
    let local_bad = body.cast(local_bad, Bool);
    let mut invalid = body.binary("Or", invalid, local_bad, Bool);

    let scale = body.ternary("Where", [tiny, zero, scale], Float32);
    let fitted = body.binary("Mul", groups, inverse, Float32);
    let fitted = quant_q6(body, fitted, low, high);
    let bias = body.float(32.);
    let fitted = body.binary("Add", fitted, bias, Float32);
    let original_codes = body.ternary("Where", [tiny, zero, fitted], Float32);

    let axis = body.vector(&[-1]);
    let scales = body.binary("Squeeze", scale, axis, Float32);
    let abs_scales = body.unary("Abs", scales, Float32);
    let peak_scale = extremum(body, abs_scales, scales, "ArgMax");
    let magnitude = body.unary("Abs", peak_scale, Float32);
    let all_zero = body.binary("Less", magnitude, epsilon, Bool);
    let safe_peak = body.ternary("Where", [all_zero, one, peak_scale], Float32);
    let maximum = body.float(-128.);
    let inverse = body.binary("Div", maximum, safe_peak, Float32);
    let global = body.binary("Div", one, inverse, Float32);
    let global = body.cast(global, Float16);
    let global = body.cast(global, Float32);
    let global = body.ternary("Where", [all_zero, zero, global], Float32);
    let bad = nonfinite(body, global);
    invalid = body.binary("Or", invalid, bad, Bool);
    let signed = body.binary("Mul", scales, inverse, Float32);
    let signed = body.unary("Round", signed, Float32);
    let max = body.float(127.);
    let signed = body.binary("Min", signed, max, Float32);
    let signed = body.ternary("Where", [all_zero, zero, signed], Float32);
    let step = body.binary("Mul", global, signed, Float32);
    let step = body.unsqueeze(step, &[-1], Float32);
    let no_step = body.binary("Equal", step, zero, Bool);
    let scaled = body.binary("Div", groups, step, Float32);
    let requantized = quant_q6(body, scaled, low, high);
    let requantized = body.binary("Add", requantized, bias, Float32);
    let codes = body.ternary("Where", [no_step, original_codes, requantized], Float32);
    let codes = body.reshape(codes, &[-1, 256], Float32);
    let codes = body.ternary("Where", [all_zero, zero, codes], Float32);
    let codes = body.cast(codes, Int32);
    let sixteen = body.int32(16);
    let low = body.binary("Mod", codes, sixteen, Int32);
    let high = body.binary("Div", codes, sixteen, Int32);
    let low_indices = (0..2)
        .flat_map(|half| (0..64).flat_map(move |lane| [half * 128 + lane, half * 128 + lane + 64]))
        .collect::<Vec<_>>();
    let high_indices = (0..64)
        .flat_map(|lane| (0..4).map(move |plane| lane / 32 * 128 + lane % 32 + plane * 32))
        .collect::<Vec<_>>();
    let low = pack(body, low, &low_indices, &[1, 16]);
    let high = pack(body, high, &high_indices, &[1, 4, 16, 64]);
    let low = body.cast(low, Uint8);
    let high = body.cast(high, Uint8);
    let signed = body.cast(signed, Int8);
    let signed = bit_cast(body, signed, Uint8);
    let stored = scale_bytes(body, global);
    (concat(body, &[low, high, signed, stored], Uint8), invalid)
}

fn quant_q6(body: &mut Body<'_>, x: ValueId, low: ValueId, high: ValueId) -> ValueId {
    let rounded = body.unary("Round", x, Float32);
    body.op("Clip", &[rounded, low, high], Float32, [])
}

fn fit_q6(
    body: &mut Body<'_>,
    values: ValueId,
    square: ValueId,
    weighted: ValueId,
    inverse: ValueId,
    low: ValueId,
    high: ValueId,
) -> (ValueId, ValueId) {
    let value = body.binary("Mul", values, inverse, Float32);
    let level = quant_q6(body, value, low, high);
    let x = body.binary("Mul", weighted, level, Float32);
    let q = body.binary("Mul", square, level, Float32);
    let q = body.binary("Mul", q, level, Float32);
    (
        body.reduce("ReduceSum", x, &[-1], Float32, true),
        body.reduce("ReduceSum", q, &[-1], Float32, true),
    )
}

fn encode_iq4(
    body: &mut Body<'_>,
    xs: bool,
    block: ValueId,
    mut invalid: ValueId,
) -> (ValueId, ValueId) {
    let block = if xs {
        body.reshape(block, &[-1, 8, 32], Float32)
    } else {
        block
    };
    let codebook = IQ4_NL_CODEBOOK.map(f32::from);
    let midpoints: [f32; 15] = std::array::from_fn(|i| (codebook[i] + codebook[i + 1]) * 0.5);
    let mids = float_vector(body, &midpoints);
    let table = float_vector(body, &codebook);
    let abs = body.unary("Abs", block, Float32);
    let peak = extremum(body, abs, block, "ArgMax");
    let abs_peak = body.unary("Abs", peak, Float32);
    let eps = body.float(1.0e-15);
    let tiny = body.binary("Less", abs_peak, eps, Bool);
    let zero = body.float(0.);
    let one = body.float(1.);
    let valid_peak = body.ternary("Where", [tiny, one, peak], Float32);
    let lowest = body.float(codebook[0]);
    let signed_peak = if xs {
        body.unary("Neg", valid_peak, Float32)
    } else {
        valid_peak
    };
    let initial = body.binary("Div", signed_peak, lowest, Float32);
    let initial = body.binary("Div", one, initial, Float32);
    let square = body.binary("Mul", block, block, Float32);
    let (qx, q2) = iq4_stats(body, block, square, initial, mids, table);
    let mut scale = scale_ratio(body, qx, q2);
    let mut scale_invalid = nonfinite(body, qx);
    let bad = nonfinite(body, q2);
    scale_invalid = body.binary("Or", scale_invalid, bad, Bool);
    if xs {
        let mut best = body.binary("Mul", scale, qx, Float32);
        for step in -7..=7 {
            let numerator = body.float(step as f32 + codebook[0]);
            let candidate = body.binary("Div", numerator, valid_peak, Float32);
            let (x, q) = iq4_stats(body, block, square, candidate, mids, table);
            let score = body.binary("Mul", x, x, Float32);
            let threshold = body.binary("Mul", best, q, Float32);
            let greater = body.binary("Greater", score, threshold, Bool);
            let nonzero = body.binary("Greater", q, zero, Bool);
            let improve = body.binary("And", greater, nonzero, Bool);
            let candidate = scale_ratio(body, x, q);
            scale = body.ternary("Where", [improve, candidate, scale], Float32);
            let score_bad = nonfinite(body, score);
            let threshold_bad = nonfinite(body, threshold);
            let invalid_step = body.binary("Or", score_bad, threshold_bad, Bool);
            scale_invalid = body.binary("Or", scale_invalid, invalid_step, Bool);
            let score = body.binary("Mul", candidate, x, Float32);
            best = body.ternary("Where", [improve, score, best], Float32);
        }
    }
    let scale = body.ternary("Where", [tiny, zero, scale], Float32);
    let invalid_scale = nonfinite(body, scale);
    let scale_invalid = body.binary("Or", scale_invalid, invalid_scale, Bool);
    let active = body.unary("Not", tiny, Bool);
    let scale_invalid = body.binary("And", scale_invalid, active, Bool);
    let scale_invalid = body.cast(scale_invalid, Int64);
    let scale_invalid = body.reshape(scale_invalid, &[-1], Int64);
    let scale_invalid = body.reduce("ReduceMax", scale_invalid, &[0], Int64, false);
    let scale_invalid = body.cast(scale_invalid, Bool);
    invalid = body.binary("Or", invalid, scale_invalid, Bool);
    let mut headers = Vec::new();
    let inverse = if xs {
        let axis = body.vector(&[-1]);
        let local = body.binary("Squeeze", scale, axis, Float32);
        let abs = body.unary("Abs", local, Float32);
        let peak = extremum(body, abs, local, "ArgMax");
        let divisor = body.float(-32.);
        let scale = body.binary("Div", peak, divisor, Float32);
        let stored = body.cast(scale, Float16);
        let stored = body.cast(stored, Float32);
        let bad = nonfinite(body, stored);
        invalid = body.binary("Or", invalid, bad, Bool);
        headers.push(scale_bytes(body, scale));
        let inverse = reciprocal_zero(body, scale);
        let unrounded = body.binary("Mul", inverse, local, Float32);
        let rounded = body.unary("Round", unrounded, Float32);
        let lo = body.float(-32.);
        let hi = body.float(31.);
        let levels = body.op("Clip", &[rounded, lo, hi], Float32, []);
        let level = body.cast(levels, Int32);
        let bias = body.int32(32);
        let code = body.binary("Add", level, bias, Int32);
        let sixteen = body.int32(16);
        let high = body.binary("Div", code, sixteen, Int32);
        let low = body.binary("Mod", code, sixteen, Int32);
        let high = pack(body, high, &(0..8).collect::<Vec<_>>(), &[1, 4, 16, 64]);
        let low = pack(body, low, &(0..8).collect::<Vec<_>>(), &[1, 16]);
        headers.extend([body.cast(high, Uint8), body.cast(low, Uint8)]);
        let step = body.binary("Mul", scale, levels, Float32);
        let inverse = reciprocal_zero(body, step);
        let invalid_inverse = nonfinite(body, inverse);
        let invalid_inverse = body.cast(invalid_inverse, Int64);
        let invalid_inverse = body.reduce("ReduceMax", invalid_inverse, &[-1], Int64, true);
        let invalid_inverse = body.cast(invalid_inverse, Bool);
        invalid = body.binary("Or", invalid, invalid_inverse, Bool);
        body.unsqueeze(inverse, &[-1], Float32)
    } else {
        let stored = body.cast(scale, Float16);
        let stored = body.cast(stored, Float32);
        let bad = nonfinite(body, stored);
        invalid = body.binary("Or", invalid, bad, Bool);
        headers.push(scale_bytes(body, scale));
        initial
    };
    let normalized = body.binary("Mul", block, inverse, Float32);
    let mut codes = iq4_codes(body, normalized, mids);
    if !xs {
        let zero = body.int32(0);
        codes = body.ternary("Where", [tiny, zero, codes], Int32);
    }
    let codes = pack(
        body,
        codes,
        &(0..16).flat_map(|i| [i, i + 16]).collect::<Vec<_>>(),
        &[1, 16],
    );
    let codes = body.cast(codes, Uint8);
    headers.push(if xs {
        body.reshape(codes, &[-1, 128], Uint8)
    } else {
        codes
    });
    (concat(body, &headers, Uint8), invalid)
}

fn iq4_codes(body: &mut Body<'_>, normalized: ValueId, midpoints: ValueId) -> ValueId {
    let normalized = body.unsqueeze(normalized, &[-1], Float32);
    let exceeds = body.binary("GreaterOrEqual", normalized, midpoints, Bool);
    let exceeds = body.cast(exceeds, Int32);
    body.reduce("ReduceSum", exceeds, &[-1], Int32, false)
}

fn iq4_stats(
    body: &mut Body<'_>,
    value: ValueId,
    square: ValueId,
    inverse: ValueId,
    mids: ValueId,
    table: ValueId,
) -> (ValueId, ValueId) {
    let normalized = body.binary("Mul", inverse, value, Float32);
    let code = iq4_codes(body, normalized, mids);
    let levels = body.binary("Gather", table, code, Float32);
    let weighted = body.binary("Mul", square, levels, Float32);
    let x = body.binary("Mul", weighted, value, Float32);
    let q = body.binary("Mul", weighted, levels, Float32);
    (
        body.reduce("ReduceSum", x, &[-1], Float32, true),
        body.reduce("ReduceSum", q, &[-1], Float32, true),
    )
}

fn reciprocal_zero(body: &mut Body<'_>, value: ValueId) -> ValueId {
    let zero = body.float(0.);
    let one = body.float(1.);
    let is_zero = body.binary("Equal", value, zero, Bool);
    let inverse = body.binary("Div", one, value, Float32);
    body.ternary("Where", [is_zero, zero, inverse], Float32)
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

fn encode_fp4(
    body: &mut Body<'_>,
    format: Format,
    block: ValueId,
    invalid: ValueId,
) -> (ValueId, ValueId) {
    let block = if format == Nvfp4 {
        body.reshape(block, &[-1, 16], Float32)
    } else {
        block
    };
    let abs = body.unary("Abs", block, Float32);
    let peak = body.reduce("ReduceMax", abs, &[-1], Float32, true);
    let zero = body.float(0.);
    let zero_int = body.int32(0);
    let (header, scale, invalid) = if format == Mxfp4 {
        let peak_zero = body.binary("Equal", peak, zero, Bool);
        let one = body.float(1.);
        let finite_peak = body.ternary("Where", [peak_zero, one, peak], Float32);
        let log = body.unary("Log", finite_peak, Float32);
        let ln2 = body.float(std::f32::consts::LN_2);
        let exponent = body.binary("Div", log, ln2, Float32);
        let exponent = body.unary("Floor", exponent, Float32);
        let exponent = body.cast(exponent, Int32);
        let bias = body.int32(125);
        let exponent = body.binary("Add", exponent, bias, Int32);
        let exponent = body.ternary("Where", [peak_zero, zero_int, exponent], Int32);
        let minimum = body.binary("Less", exponent, zero_int, Bool);
        let invalid = body.binary("Or", invalid, minimum, Bool);
        let header = body.cast(exponent, Uint8);
        let shift = body.int32(1 << 23);
        let bits = body.binary("Mul", exponent, shift, Int32);
        let subnormal = body.int32(0x0040_0000);
        let scale_is_zero = body.binary("Equal", exponent, zero_int, Bool);
        let bits = body.ternary("Where", [scale_is_zero, subnormal, bits], Int32);
        let scale = bit_cast(body, bits, Float32);
        (header, scale, invalid)
    } else {
        let six = body.float(6.);
        let normalizer = body.binary("Div", peak, six, Float32);
        let header = ue4m3(body, normalizer);
        let code = bit_cast(body, header, Float8E4M3FN);
        let scale = body.cast(code, Float32);
        (header, scale, invalid)
    };
    let table = [
        0.0_f32, 0.5, 1., 1.5, 2., 3., 4., 6., -0., -0.5, -1., -1.5, -2., -3., -4., -6.,
    ];
    let table = inline_constant(
        body.0,
        Float32,
        vec![16],
        table.iter().flat_map(|x| x.to_le_bytes()).collect(),
    );
    let reconstruction = body.binary("Mul", scale, table, Float32);
    let reconstruction = body.unsqueeze(reconstruction, &[1], Float32);
    let original = body.unsqueeze(block, &[-1], Float32);
    let delta = body.binary("Sub", reconstruction, original, Float32);
    let distance = body.unary("Abs", delta, Float32);
    let codes = body.op(
        "ArgMin",
        &[distance],
        Int64,
        [
            ("axis", Attribute::Int(-1)),
            ("keepdims", Attribute::Int(0)),
        ],
    );
    let codes = body.cast(codes, Int32);
    let half = if format == Nvfp4 { 8 } else { 16 };
    let indices = (0..half).flat_map(|i| [i, i + half]).collect::<Vec<_>>();
    let payload = pack(body, codes, &indices, &[1, 16]);
    let payload = body.cast(payload, Uint8);
    let (header, payload) = if format == Nvfp4 {
        (
            body.reshape(header, &[-1, 4], Uint8),
            body.reshape(payload, &[-1, 32], Uint8),
        )
    } else {
        (header, payload)
    };
    (concat(body, &[header, payload], Uint8), invalid)
}

fn ue4m3(body: &mut Body<'_>, value: ValueId) -> ValueId {
    let zero = body.int32(0);
    let raw = bit_cast(body, value, Int32);
    let divisor = body.int32(1 << 23);
    let exponent = body.binary("Div", raw, divisor, Int32);
    let bias = body.int32(120);
    let exponent = body.binary("Sub", exponent, bias, Int32);
    let times = body.float(512.);
    let half = body.float(0.5);
    let subnormal = body.binary("Mul", value, times, Float32);
    let subnormal = body.binary("Add", subnormal, half, Float32);
    let subnormal = body.cast(subnormal, Int32);
    let seven = body.int32(7);
    let subnormal = body.binary("Min", subnormal, seven, Int32);
    let digit_shift = body.int32(1 << 19);
    let bits = body.binary("Div", raw, digit_shift, Int32);
    let sixteen = body.int32(16);
    let low = body.binary("Mod", bits, sixteen, Int32);
    let two = body.int32(2);
    let mantissa = body.binary("Div", low, two, Int32);
    let half_bit = body.binary("Mod", low, two, Int32);
    let mantissa = body.binary("Add", mantissa, half_bit, Int32);
    let eight = body.int32(8);
    let exponent_bits = body.binary("Mul", exponent, eight, Int32);
    let rounded = body.binary("Add", exponent_bits, mantissa, Int32);
    let fifteen = body.int32(0x78);
    let maximum = body.int32(0x7e);
    let overflow = body.binary("GreaterOrEqual", rounded, fifteen, Bool);
    let rounded = body.ternary("Where", [overflow, maximum, rounded], Int32);
    let is_subnormal = body.binary("LessOrEqual", exponent, zero, Bool);
    let code = body.ternary("Where", [is_subnormal, subnormal, rounded], Int32);
    body.cast(code, Uint8)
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
