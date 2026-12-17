use super::{Body, concat, extremum, float_vector, nonfinite, pack, scale_bytes, scale_ratio};
use crate::{
    DataType::{Bool, Float16, Float32, Int32, Int64, Uint8},
    ValueId,
    dequantize_packed::IQ4_NL_CODEBOOK,
};

pub(super) fn encode_iq4(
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
