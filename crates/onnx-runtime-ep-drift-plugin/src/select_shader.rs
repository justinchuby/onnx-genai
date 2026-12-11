//! Comparison, selection and fixed-width word programs.

use std::fmt::Write;

use onnx_runtime_ep_api::{EpError, Result};

use super::{
    SelectOp,
    region::builder::{Api, Builder},
};

type Shape = [i32; 4];
const LANES: [char; 4] = ['x', 'y', 'z', 'w'];
const PAIRS: [(char, char); 2] = [('x', 'y'), ('z', 'w')];

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Words {
    pub code: u32,
    pub width: usize,
    pub signed: bool,
}

pub(super) enum Operation {
    Predicate(SelectOp, bool),
    Int64Predicate(SelectOp),
    Words(Words),
}

pub(super) fn compile(
    api: &Api,
    operation: Operation,
    inputs: &[Shape],
    output: Shape,
) -> Result<crate::drift::HostExecutable> {
    if let Operation::Int64Predicate(op) = operation {
        return compile_int64(api, op, inputs, output);
    }
    let integer_predicate = matches!(operation, Operation::Predicate(_, true));
    let (count, word_inputs, select, paired) = match operation {
        Operation::Predicate(op, integer) => match op {
            SelectOp::Where => (3, integer, true, false),
            SelectOp::And | SelectOp::Or | SelectOp::Xor => (2, true, false, false),
            SelectOp::Not => (1, true, false, false),
            SelectOp::IsNaN
            | SelectOp::IsInf
            | SelectOp::IsPositiveInf
            | SelectOp::IsNegativeInf
            | SelectOp::IsNeitherInf => (1, false, false, false),
            _ => (2, integer, false, false),
        },
        Operation::Int64Predicate(_) => unreachable!("handled above"),
        Operation::Words(words) => (
            if words.code == 18 { 1 } else { 2 },
            true,
            false,
            words.width == 8,
        ),
    };
    let failure = |detail| EpError::KernelFailed(format!("ML Drift selection: {detail}"));
    if count != inputs.len() {
        return Err(failure("operand count does not match the operation"));
    }
    let mut builder = Builder::new(api)?;
    let mut operands = Vec::with_capacity(count);
    for (index, (&name, &shape)) in [c"left", c"right", c"other"].iter().zip(inputs).enumerate() {
        for (axis, (&input, target)) in shape.iter().zip(output).enumerate() {
            let unit = if paired && axis == 3 { 2 } else { 1 };
            if input % unit != 0 || target % unit != 0 || (input != unit && input != target) {
                return Err(failure(
                    "operand cannot broadcast to the output in wire words",
                ));
            }
        }
        let value = if word_inputs || (select && index == 0) {
            builder.word_input(shape)?
        } else {
            builder.float_input(shape)?
        };
        let value = if shape == output {
            value
        } else {
            builder.tile(value, output)?
        };
        operands.push((name, value));
    }
    let source = shader_source(operation, count, select)?;
    let result = if select && !integer_predicate {
        builder.named_shader(&operands, output, &source)?
    } else {
        builder.named_word_shader(&operands, output, None, &source)?
    };
    builder.finish(&[result])
}

fn shader_source(operation: Operation, count: usize, select: bool) -> Result<String> {
    let mut source = SHADER_START.to_owned();
    if count >= 2 {
        source.push_str("  args.right::type c = args.right.Read(x, y, s, b);\n");
    }
    match operation {
        Operation::Predicate(predicate, _) => {
            if select {
                source.push_str(SELECT);
            } else {
                predicate_source(&mut source, predicate);
            }
        }
        Operation::Int64Predicate(_) => unreachable!("handled above"),
        Operation::Words(words) => word_source(&mut source, words)?,
    }
    source.push_str(SHADER_END);
    Ok(source)
}

pub(super) fn int64_arithmetic_source(code: u32) -> Result<String> {
    shader_source(
        Operation::Words(Words {
            code,
            width: 8,
            signed: true,
        }),
        2,
        false,
    )
}

fn compile_int64(
    api: &Api,
    op: SelectOp,
    inputs: &[Shape],
    output: Shape,
) -> Result<crate::drift::HostExecutable> {
    let where_op = op == SelectOp::Where;
    let invalid =
        || EpError::KernelFailed("ML Drift INT64 comparison or Where exceeds word geometry".into());
    let paired = |mut shape: Shape| -> Option<Shape> {
        if shape
            .iter()
            .map(|&extent| i64::from(extent))
            .product::<i64>()
            > i64::from(i32::MAX - 3) / 2
        {
            return None;
        }
        shape[3] = shape[3].checked_mul(2)?;
        Some(shape)
    };
    let words = paired(output).ok_or_else(invalid)?;
    let mut builder = Builder::new(api)?;
    let mut operands = Vec::new();
    let count = if where_op { 3 } else { 2 };
    if inputs.len() != count {
        return Err(invalid());
    }
    for (slot, (&shape, name)) in inputs.iter().zip([c"left", c"right", c"other"]).enumerate() {
        if super::lowering_binary::broadcast_output(shape, output) != Ok(output) {
            return Err(invalid());
        }
        let wire = if where_op && slot == 0 {
            shape
        } else {
            paired(shape).ok_or_else(invalid)?
        };
        operands.push((name, builder.word_input(wire)?));
    }

    let shader = int64_predicate_source(op, inputs)?;
    let result = builder.named_word_shader(
        operands,
        if where_op { words } else { output },
        None,
        &shader,
    )?;
    builder.finish(&[result])
}

pub(super) fn int64_predicate_source(op: SelectOp, inputs: &[Shape]) -> Result<String> {
    let where_op = op == SelectOp::Where;
    let invalid = || EpError::KernelFailed("ML Drift INT64 predicate signature is invalid".into());
    let count = if where_op { 3 } else { 2 };
    if inputs.len() != count {
        return Err(invalid());
    }

    let read = |slot: usize, element: &str, words_per_element: usize| {
        let [batch, height, width, channels] = inputs[slot];
        let name = ["left", "right", "other"][slot];
        let coord = |size, index| if size == 1 { "0" } else { index };
        let channel = if channels == 1 {
            "0".to_owned()
        } else {
            format!("({element} * {words_per_element})")
        };
        let cell = format!(
            "args.{name}.Read({}, {}, {channel} / 4, {})",
            coord(width, "x"),
            coord(height, "y"),
            coord(batch, "b"),
        );
        (cell, format!("{channel} % 4"))
    };
    let mut shader = INT64_START.to_owned();
    if where_op {
        let (predicate, pred_lane) = read(0, "element", 1);
        let (yes, yes_lane) = read(1, "element", 2);
        let (no, no_lane) = read(2, "element", 2);
        write!(
            shader,
            r#"
  for (int pair = 0; pair < 2; ++pair) {{
    int element = s * 2 + pair;
    if (element * 2 >= args.output.Channels()) break;
    bool choose_yes = {predicate}[{pred_lane}] != 0;
    int4 yes = {yes};
    int4 no = {no};
    result[pair * 2] = choose_yes ? yes[{yes_lane}] : no[{no_lane}];
    result[pair * 2 + 1] = choose_yes ? yes[{yes_lane} + 1] : no[{no_lane} + 1];
  }}
"#
        )
        .unwrap();
    } else {
        let comparison = match op {
            SelectOp::Equal => "equal",
            SelectOp::Less => "less",
            SelectOp::LessOrEqual => "less || equal",
            SelectOp::Greater => "!less && !equal",
            SelectOp::GreaterOrEqual => "!less",
            _ => return Err(invalid()),
        };
        let (left, left_lane) = read(0, "element", 2);
        let (right, right_lane) = read(1, "element", 2);
        write!(
            shader,
            r#"
  for (int lane = 0; lane < 4; ++lane) {{
    int element = s * 4 + lane;
    if (element >= args.output.Channels()) break;
    int4 a = {left};
    int4 c = {right};
    int ah = a[{left_lane} + 1];
    int ch = c[{right_lane} + 1];
    uint al = ucl::Reinterpret<int, uint>(a[{left_lane}]);
    uint cl = ucl::Reinterpret<int, uint>(c[{right_lane}]);
    bool equal = ah == ch && al == cl;
    bool less = ah == ch ? al < cl : ah < ch;
    result[lane] = ({comparison}) ? 1 : 0;
  }}
"#
        )
        .unwrap();
    }
    shader.push_str(SHADER_END);
    Ok(shader)
}

pub(super) fn word_predicate_source(op: SelectOp, inputs: usize) -> Result<String> {
    shader_source(Operation::Predicate(op, false), inputs, false)
}

pub(super) fn fp32_where_source() -> Result<String> {
    shader_source(Operation::Predicate(SelectOp::Where, false), 3, true)
}

const INT64_START: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() || s >= args.output.Slices()) return;
  int4 result = ucl::Init<int4>(0);
"#;

fn predicate_source(code: &mut String, op: SelectOp) {
    let expression = match op {
        SelectOp::Equal => "a.$ == c.$",
        SelectOp::Less => "a.$ < c.$",
        SelectOp::LessOrEqual => "a.$ <= c.$",
        SelectOp::Greater => "a.$ > c.$",
        SelectOp::GreaterOrEqual => "a.$ >= c.$",
        SelectOp::And => "(a.$ & c.$) != 0",
        SelectOp::Or => "(a.$ | c.$) != 0",
        SelectOp::Xor => "(a.$ ^ c.$) != 0",
        SelectOp::Not => "a.$ == 0",
        SelectOp::IsNaN => "(ucl::Reinterpret<float, uint>(a.$) & 0x7fffffffu) > 0x7f800000u",
        SelectOp::IsInf => "(ucl::Reinterpret<float, uint>(a.$) & 0x7fffffffu) == 0x7f800000u",
        SelectOp::IsPositiveInf => "ucl::Reinterpret<float, uint>(a.$) == 0x7f800000u",
        SelectOp::IsNegativeInf => "ucl::Reinterpret<float, uint>(a.$) == 0xff800000u",
        SelectOp::IsNeitherInf => "false",
        SelectOp::Where => unreachable!("Where emits its three-input shader"),
    };
    for lane in LANES {
        writeln!(
            code,
            "  result.{lane} = {} ? 1 : 0;",
            expression.replace('$', &lane.to_string())
        )
        .unwrap();
    }
}

fn word_source(code: &mut String, words: Words) -> Result<()> {
    match words.code {
        15 => code.push_str("  result = a & c;\n"),
        16 => code.push_str("  result = a | c;\n"),
        17 => code.push_str("  result = a ^ c;\n"),
        18 => code.push_str("  result = ~a;\n"),
        19 | 20 => shift(code, words.code == 20, words.width * 8, words.signed),
        21 | 22 => integer_mod(code, words.code == 21, words.width * 8, words.signed),
        23 | 24 => float_mod(code, words.code == 23),
        25..=29 if words.width == 8 && words.signed => integer_arithmetic(code, words.code),
        30 if words.width == 8 && words.signed => integer_division(code),
        other => {
            return Err(EpError::KernelFailed(format!(
                "ML Drift selection has no word operation for opcode {other}"
            )));
        }
    }
    Ok(())
}

fn integer_arithmetic(code: &mut String, operation: u32) {
    for (lo, hi) in PAIRS {
        writeln!(code, "  {{ uint al = ucl::Reinterpret<int, uint>(a.{lo}); uint ah = ucl::Reinterpret<int, uint>(a.{hi}); uint bl = ucl::Reinterpret<int, uint>(c.{lo}); uint bh = ucl::Reinterpret<int, uint>(c.{hi}); uint low; uint high;").unwrap();
        match operation {
            25 => code.push_str("    low = al + bl; high = ah + bh + (low < al ? 1u : 0u);\n"),
            26 => code.push_str("    low = al - bl; high = ah - bh - (al < bl ? 1u : 0u);\n"),
            27 => code.push_str(
                "    uint a0 = al & 65535u; uint a1 = al >> 16u; uint b0 = bl & 65535u; uint b1 = bl >> 16u;\n\
                 uint cross = a1 * b0 + ((a0 * b0) >> 16u);\n\
                 uint upper = a1 * b1 + (cross >> 16u) + (((cross & 65535u) + a0 * b1) >> 16u);\n\
                 low = al * bl; high = upper + ah * bl + al * bh;\n",
            ),
            28 | 29 => {
                let compare = if operation == 28 { '<' } else { '>' };
                writeln!(code, "    int signed_a = ucl::Reinterpret<uint, int>(ah); int signed_b = ucl::Reinterpret<uint, int>(bh); bool use_a = ah == bh ? al {compare} bl : signed_a {compare} signed_b; low = use_a ? al : bl; high = use_a ? ah : bh;").unwrap();
            }
            _ => unreachable!("validated integer arithmetic operation"),
        }
        writeln!(code, "    result.{lo} = ucl::Reinterpret<uint, int>(low); result.{hi} = ucl::Reinterpret<uint, int>(high); }}").unwrap();
    }
}

fn shift(code: &mut String, right: bool, width: usize, signed: bool) {
    if width < 64 {
        writeln!(code, "  const uint bit_width = {width}u;").unwrap();
        for lane in LANES {
            writeln!(code, "  {{ uint value = ucl::Reinterpret<int, uint>(a.{lane}); uint amount = ucl::Reinterpret<int, uint>(c.{lane});").unwrap();
            code.push_str("    uint shifted = 0u;\n");
            if right && signed {
                code.push_str(SHIFT_SIGN);
            }
            code.push_str("    if (amount < bit_width) {\n");
            code.push_str(if right {
                "      shifted = value >> amount;\n"
            } else {
                "      shifted = value << amount;\n"
            });
            if right && signed {
                code.push_str(SHIFT_FILL);
            }
            writeln!(
                code,
                "    }}\n    result.{lane} = ucl::Reinterpret<uint, int>(shifted); }}"
            )
            .unwrap();
        }
        return;
    }
    // A vector holds two adjacent low/high word pairs.
    for (lo, hi) in PAIRS {
        writeln!(code, "  {{ uint low = ucl::Reinterpret<int, uint>(a.{lo}); uint high = ucl::Reinterpret<int, uint>(a.{hi}); uint amount = ucl::Reinterpret<int, uint>(c.{lo}); uint amount_hi = ucl::Reinterpret<int, uint>(c.{hi});").unwrap();
        code.push_str("    uint fill = 0u;\n");
        if right && signed {
            code.push_str(SHIFT_LONG_SIGN);
        }
        code.push_str(SHIFT_LONG_BEGIN);
        code.push_str(if right {
            SHIFT_LONG_RIGHT_LOW
        } else {
            SHIFT_LONG_LEFT_LOW
        });
        code.push_str("      } else if (amount == 32u) {\n");
        code.push_str(if right {
            "        out_low = high;\n"
        } else {
            "        out_high = low;\n"
        });
        code.push_str("      } else {\n");
        code.push_str(if right {
            SHIFT_LONG_RIGHT_HIGH
        } else {
            SHIFT_LONG_LEFT_HIGH
        });
        writeln!(code, "      }}\n    }}\n    result.{lo} = ucl::Reinterpret<uint, int>(out_low);\n    result.{hi} = ucl::Reinterpret<uint, int>(out_high); }}").unwrap();
    }
}

fn integer_division(code: &mut String) {
    for (lo, hi) in PAIRS {
        writeln!(code, "  {{ uint low = ucl::Reinterpret<int, uint>(a.{lo}); uint high = ucl::Reinterpret<int, uint>(a.{hi}); uint divisor_low = ucl::Reinterpret<int, uint>(c.{lo}); uint divisor_high = ucl::Reinterpret<int, uint>(c.{hi});").unwrap();
        code.push_str(MOD_LONG_SIGN);
        long_division(code, true);
        code.push_str(
            r#"
    if (value_negative != divisor_negative) {
      quotient_high = 0u - quotient_high;
      if (quotient_low != 0u) { quotient_high -= 1u; }
      quotient_low = 0u - quotient_low;
    }
"#,
        );
        writeln!(code, "    result.{lo} = ucl::Reinterpret<uint, int>(quotient_low); result.{hi} = ucl::Reinterpret<uint, int>(quotient_high); }}").unwrap();
    }
}

fn long_division(code: &mut String, quotient: bool) {
    code.push_str("    uint rem_low = 0u; uint rem_high = 0u;\n");
    if quotient {
        code.push_str("    uint quotient_low = 0u; uint quotient_high = 0u;\n");
    }
    code.push_str("    if (divisor_low != 0u || divisor_high != 0u) {\n      if (high == 0u && divisor_high == 0u) {\n");
    code.push_str(if quotient {
        "        quotient_low = low / divisor_low;\n"
    } else {
        "        rem_low = low % divisor_low;\n"
    });
    code.push_str("      } else {\n        for (int bit = 0; bit < 64; ++bit) {\n");
    if quotient {
        code.push_str("          quotient_high = (quotient_high << 1u) | (quotient_low >> 31u); quotient_low <<= 1u;\n");
    }
    code.push_str(
        r#"
          rem_high = (rem_high << 1u) | (rem_low >> 31u);
          rem_low = (rem_low << 1u) | (high >> 31u);
          high = (high << 1u) | (low >> 31u);
          low <<= 1u;
          if (rem_high > divisor_high ||
              (rem_high == divisor_high && rem_low >= divisor_low)) {
            rem_high -= divisor_high;
            if (rem_low < divisor_low) { rem_high -= 1u; }
            rem_low -= divisor_low;
"#,
    );
    if quotient {
        code.push_str("            quotient_low |= 1u;\n");
    }
    code.push_str("          }\n        }\n      }\n    }\n");
}

fn integer_mod(code: &mut String, floor: bool, width: usize, signed: bool) {
    let negative = if floor {
        "divisor_negative"
    } else {
        "value_negative"
    };
    if width < 64 {
        if signed {
            writeln!(code, "  const uint bit_width = {width}u;").unwrap();
        }
        for lane in LANES {
            writeln!(code, "  {{ uint value = ucl::Reinterpret<int, uint>(a.{lane}); uint divisor = ucl::Reinterpret<int, uint>(c.{lane});").unwrap();
            if signed {
                code.push_str(MOD_SIGN);
            }
            code.push_str(MOD_SHORT);
            if signed {
                if floor {
                    code.push_str(MOD_FLOOR);
                }
                writeln!(
                    code,
                    "    if ({negative}) {{ remainder = 0u - remainder; }}"
                )
                .unwrap();
            }
            writeln!(
                code,
                "    result.{lane} = ucl::Reinterpret<uint, int>(remainder); }}"
            )
            .unwrap();
        }
        return;
    }
    for (lo, hi) in PAIRS {
        writeln!(code, "  {{ uint low = ucl::Reinterpret<int, uint>(a.{lo}); uint high = ucl::Reinterpret<int, uint>(a.{hi}); uint divisor_low = ucl::Reinterpret<int, uint>(c.{lo}); uint divisor_high = ucl::Reinterpret<int, uint>(c.{hi});").unwrap();
        if signed {
            code.push_str(MOD_LONG_SIGN);
        }
        long_division(code, false);
        if signed {
            if floor {
                code.push_str(MOD_LONG_FLOOR);
            }
            writeln!(code, "    if ({negative}) {{").unwrap();
            code.push_str(MOD_LONG_NEGATE);
        }
        writeln!(code, "    result.{lo} = ucl::Reinterpret<uint, int>(rem_low);\n    result.{hi} = ucl::Reinterpret<uint, int>(rem_high); }}").unwrap();
    }
}

fn float_mod(code: &mut String, floor: bool) {
    for lane in LANES {
        writeln!(code, "  {{ uint lhs = ucl::Reinterpret<int, uint>(a.{lane}); uint rhs = ucl::Reinterpret<int, uint>(c.{lane});").unwrap();
        code.push_str(MOD_FLOAT);
        if floor {
            code.push_str(MOD_FLOAT_FLOOR);
        }
        writeln!(
            code,
            "    result.{lane} = ucl::Reinterpret<uint, int>(bits | sign_x); }}"
        )
        .unwrap();
    }
}

const SHIFT_SIGN: &str = r#"
    uint fill = 0u;
    if ((value & (1u << (bit_width - 1u))) != 0u) {
      fill = 0xffffffffu;
    }
    shifted = fill;
"#;

const SHIFT_FILL: &str = r#"
      if (amount != 0u) {
        shifted |= fill << (bit_width - amount);
      }
"#;

const SHIFT_LONG_SIGN: &str = r#"
    if ((high & 0x80000000u) != 0u) {
      fill = 0xffffffffu;
    }
"#;

const SHIFT_LONG_BEGIN: &str = r#"
    uint out_low = fill;
    uint out_high = fill;
    if (amount_hi == 0u && amount < 64u) {
      if (amount == 0u) {
        out_low = low;
        out_high = high;
      } else if (amount < 32u) {
"#;

const SHIFT_LONG_RIGHT_LOW: &str = r#"
        out_low = (low >> amount) | (high << (32u - amount));
        out_high = (high >> amount) | (fill << (32u - amount));
"#;

const SHIFT_LONG_LEFT_LOW: &str = r#"
        out_low = low << amount;
        out_high = (high << amount) | (low >> (32u - amount));
"#;

const SHIFT_LONG_RIGHT_HIGH: &str = r#"
        out_low = (high >> (amount - 32u)) | (fill << (64u - amount));
"#;

const SHIFT_LONG_LEFT_HIGH: &str = r#"
        out_high = low << (amount - 32u);
"#;

const MOD_SIGN: &str = r#"
    uint sign_bit = 1u << (bit_width - 1u);
    uint mask = 0xffffffffu >> (32u - bit_width);
    bool value_negative = (value & sign_bit) != 0u;
    bool divisor_negative = (divisor & sign_bit) != 0u;
    if (value_negative) { value = (0u - value) & mask; }
    if (divisor_negative) { divisor = (0u - divisor) & mask; }
"#;

const MOD_SHORT: &str = r#"
    uint remainder = 0u;
    if (divisor != 0u) { remainder = value % divisor; }
"#;

const MOD_FLOOR: &str = r#"
    if (remainder != 0u && value_negative != divisor_negative) {
      remainder = divisor - remainder;
    }
"#;

const MOD_LONG_SIGN: &str = r#"
    bool value_negative = (high & 0x80000000u) != 0u;
    bool divisor_negative = (divisor_high & 0x80000000u) != 0u;
    if (value_negative) {
      high = 0u - high;
      if (low != 0u) { high -= 1u; }
      low = 0u - low;
    }
    if (divisor_negative) {
      divisor_high = 0u - divisor_high;
      if (divisor_low != 0u) { divisor_high -= 1u; }
      divisor_low = 0u - divisor_low;
    }
"#;

const MOD_LONG_FLOOR: &str = r#"
    if ((rem_low != 0u || rem_high != 0u) && value_negative != divisor_negative) {
      rem_high = divisor_high - rem_high;
      if (divisor_low < rem_low) { rem_high -= 1u; }
      rem_low = divisor_low - rem_low;
    }
"#;

const MOD_LONG_NEGATE: &str = r#"
      rem_high = 0u - rem_high;
      if (rem_low != 0u) { rem_high -= 1u; }
      rem_low = 0u - rem_low;
    }
"#;

const MOD_FLOAT: &str = r#"
    uint x = lhs & 0x7fffffffu;
    uint y = rhs & 0x7fffffffu;
    uint sign_x = lhs & 0x80000000u;
    uint sign_y = rhs & 0x80000000u;
    uint bits = x;
    if (x >= 0x7f800000u || y > 0x7f800000u || y == 0u) {
      bits = 0x7fc00000u;
    } else if (x >= y) {
      // Reduce binary significands without forming a rounded FP32 quotient.
      int exponent_x = ucl::Convert<int>(x >> 23u);
      int exponent_y = ucl::Convert<int>(y >> 23u);
      uint numerator = x & 0x007fffffu;
      uint denominator = y & 0x007fffffu;
      if (exponent_x == 0) {
        exponent_x = 1;
        while (numerator < 0x00800000u) {
          numerator <<= 1u;
          exponent_x -= 1;
        }
      } else {
        numerator |= 0x00800000u;
      }
      if (exponent_y == 0) {
        exponent_y = 1;
        while (denominator < 0x00800000u) {
          denominator <<= 1u;
          exponent_y -= 1;
        }
      } else {
        denominator |= 0x00800000u;
      }
      for (int step = exponent_x; step > exponent_y && numerator != 0u; --step) {
        if (numerator >= denominator) { numerator -= denominator; }
        numerator <<= 1u;
      }
      if (numerator >= denominator) { numerator -= denominator; }
      bits = 0u;
      if (numerator != 0u) {
        while (numerator < 0x00800000u && exponent_y > 1) {
          numerator <<= 1u;
          exponent_y -= 1;
        }
        if (exponent_y < 1) {
          bits = numerator >> ucl::Convert<uint>(1 - exponent_y);
        } else if (numerator < 0x00800000u) {
          bits = numerator;
        } else {
          bits = (ucl::Convert<uint>(exponent_y) << 23u) | (numerator & 0x007fffffu);
        }
      }
    }
"#;

const MOD_FLOAT_FLOOR: &str = r#"
    if (bits == 0u) {
      sign_x = sign_y;
    } else if (bits < 0x7f800000u && sign_x != sign_y) {
      // Subtract magnitudes before applying the divisor's sign.
      // Subnormal and first-binade encodings share the same quantum.
      if (y <= 0x00ffffffu) {
        bits = y - bits;
      } else if (y < 0x7f800000u) {
        // Keep three low bits for round-to-nearest-even, including a sticky
        // bit for digits lost when aligning the remainder to the divisor.
        uint exponent = y >> 23u;
        uint rem_exponent = bits >> 23u;
        uint rem = bits & 0x007fffffu;
        if (rem_exponent == 0u) {
          rem_exponent = 1u;
        } else {
          rem |= 0x00800000u;
        }
        rem <<= 3u;
        uint distance = exponent - rem_exponent;
        if (distance >= 27u) {
          rem = 1u;
        } else if (distance != 0u) {
          uint lost = rem & ((1u << distance) - 1u);
          rem >>= distance;
          if (lost != 0u) { rem |= 1u; }
        }
        uint diff = (((y & 0x007fffffu) | 0x00800000u) << 3u) - rem;
        while (diff < 0x04000000u && exponent > 1u) {
          diff <<= 1u;
          exponent -= 1u;
        }
        uint significand = diff >> 3u;
        uint rounding = diff & 7u;
        if (rounding > 4u || (rounding == 4u && (significand & 1u) != 0u)) {
          significand += 1u;
        }
        if (significand >= 0x01000000u) {
          significand >>= 1u;
          exponent += 1u;
        }
        if (significand < 0x00800000u) {
          bits = significand;
        } else {
          bits = (exponent << 23u) | (significand & 0x007fffffu);
        }
      } else {
        bits = y;
      }
      sign_x = sign_y;
    }
"#;

const SHADER_START: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      s >= args.output.Slices()) {
    return;
  }
  args.left::type a = args.left.Read(x, y, s, b);
  args.output::type result;
"#;

const SELECT: &str = r#"
  args.other::type d = args.other.Read(x, y, s, b);
  result.x = a.x != 0 ? c.x : d.x;
  result.y = a.y != 0 ? c.y : d.y;
  result.z = a.z != 0 ? c.z : d.z;
  result.w = a.w != 0 ? c.w : d.w;
"#;

const SHADER_END: &str = r#"
  args.output.Write(result, x, y, s, b);
}
"#;
