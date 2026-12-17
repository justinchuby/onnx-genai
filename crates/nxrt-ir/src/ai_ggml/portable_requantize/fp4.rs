use super::{Body, bit_cast, concat, pack};
use crate::ai_ggml::inline_constant;
use crate::{
    Attribute,
    DataType::{Bool, Float8E4M3FN, Float32, Int32, Int64, Uint8},
    ValueId,
    dequantize_packed::Format::{self, Mxfp4, Nvfp4},
};

pub(super) fn encode_fp4(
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
