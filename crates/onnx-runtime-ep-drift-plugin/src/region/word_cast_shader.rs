//! Exact GPU conversions between packed host words and FP32 graph values.

use super::builder::WordFormat;

pub(crate) fn packed(width: i32, format: WordFormat, unpack: bool) -> ([i32; 3], String) {
    let slices = (width - 1) / 4 + 1;
    let grid_x = slices.min(1024);
    let rows = (slices - 1) / grid_x + 1;
    let grid_y = rows.min(1024);
    let grid = [grid_x, grid_y, (rows - 1) / grid_y + 1];
    let header = format!(
        "MAIN_FUNCTION($0) {{\n  int x = ucl::GetGlobalId<0>();\n  int y = ucl::GetGlobalId<1>();\n  \
         if (x >= {grid_x} || y >= {grid_y}) return;\n  \
         int slice = (ucl::GetGlobalId<2>() * {grid_y} + y) * {grid_x} + x;\n  \
         if (slice >= args.output.Slices()) return;\n"
    );
    let code = match (unpack, format) {
        (true, WordFormat::BFloat16) => [UNPACK, UNPACK_BF16, UNPACK_END].concat(),
        (true, WordFormat::Float16) => [UNPACK, UNPACK_F16, UNPACK_END].concat(),
        (true, WordFormat::Float8E4M3Fn) => [UNPACK_F8, UNPACK_F8E4M3, UNPACK_END].concat(),
        (false, WordFormat::BFloat16) => [PACK, PACK_VALUE, PACK_BF16, PACK_END].concat(),
        (false, WordFormat::Float16) => [PACK, PACK_VALUE, PACK_F16, PACK_END].concat(),
        (false, WordFormat::Float8E4M3Fn) => {
            [PACK_F8, PACK_VALUE, PACK_F8E4M3, PACK_F8_END].concat()
        }
    };
    (grid, header + &code)
}

// Produce one packed vector at an already-validated aligned slice. The
// same integer rounding routine is used by the standalone FP16 Cast.
pub(crate) fn pack_f16_scatter_slice() -> String {
    let read = PACK_VALUE.replace(
        "args.src.Read(0, 0, index / 4)[index % 4]",
        "args.values.Read(0, 0, 2 * source_slice + index / 4)[index % 4]",
    );
    format!(
        r#"
    for (int lane = 0; lane < 4; ++lane) {{
      uint packed_bits = 0u;
      for (int part = 0; part < 2; ++part) {{
        int index = lane * 2 + part;
        {read}
        {PACK_F16}
        packed_bits |= narrowed << ucl::Convert<uint>(16 * part);
      }}
      replacement[lane] = ucl::Reinterpret<uint, int>(packed_bits);
    }}
"#
    )
}

/// Produce one packed `int4` slice (16 `Float8E4M3FN` bytes) from 4 consecutive
/// FP32 `float4` slices at `4 * source_slice + 0..4`.
pub(crate) fn pack_f8e4m3_scatter_slice() -> String {
    let read = PACK_VALUE.replace(
        "args.src.Read(0, 0, index / 4)[index % 4]",
        "args.values.Read(0, 0, 4 * source_slice + index / 4)[index % 4]",
    );
    format!(
        r#"
    for (int lane = 0; lane < 4; ++lane) {{
      uint packed_bits = 0u;
      for (int part = 0; part < 4; ++part) {{
        int index = lane * 4 + part;
        {read}
        {PACK_F8E4M3}
        packed_bits |= narrowed << ucl::Convert<uint>(8 * part);
      }}
      replacement[lane] = ucl::Reinterpret<uint, int>(packed_bits);
    }}
"#
    )
}

/// Inline Metal helper expression: decode a `uint` containing 4 `Float8E4M3FN`
/// bytes into a `half4` via branchless `ushort4` vector arithmetic (exact for
/// all 256 codes including subnormals, +/-0, +/-448, and NaN).
pub(crate) fn unpack_f8e4m3_u32_to_half4_expr(word_expr: &str) -> String {
    format!(
        "({{ uint _w = ({word_expr}); \
         ushort4 _b = ushort4(as_type<uchar4>(_w)); \
         ushort4 _sb = (_b & ushort4(0x80u)) << 8u; \
         ushort4 _e4 = (_b >> 3u) & ushort4(0x0fu); \
         ushort4 _m3 = _b & ushort4(0x07u); \
         ushort4 _sub = as_type<ushort4>(half4(_m3) * half4(0.001953125h)) | _sb; \
         ushort4 _norm = _sb | ((_e4 + ushort4(8u)) << 10u) | (_m3 << 7u); \
         ushort4 _bits = select(select(_norm, _sb | ushort4(0x7e00u), (_e4 == ushort4(15u)) & (_m3 == ushort4(7u))), _sub, _e4 == ushort4(0u)); \
         as_type<half4>(_bits); }})"
    )
}

pub(super) const I64_TO_F32: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  if (x >= args.output.Width()) {
    return;
  }
  int4 words = args.source.Read(x, 0, 0);
  bool negative = words.y < 0;
  uint low = ucl::Reinterpret<int, uint>(words.x);
  uint high = ucl::Reinterpret<int, uint>(words.y);
  if (negative) {
    low = ~low + 1u;
    high = ~high;
    if (low == 0u) {
      high = high + 1u;
    }
  }
  uint guard_bit = 0u;
  uint sticky = 0u;
  float scale = 1.0f;
  while (high != 0u || low >= 16777216u) {
    sticky = sticky | guard_bit;
    guard_bit = low & 1u;
    low = (low >> 1u) | (high << 31u);
    high = high >> 1u;
    scale = scale * 2.0f;
  }
  low = low + (guard_bit & (sticky | (low & 1u)));
  float4 result;
  result.x = ucl::Convert<float>(low) * scale;
  if (negative) {
    result.x = -result.x;
  }
  result.y = 0.0f;
  result.z = 0.0f;
  result.w = 0.0f;
  args.output.Write(result, x, 0, 0);
}
"#;

const UNPACK: &str = r#"
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i >= args.output.Channels()) continue;
    int word = i / 2;
    uint packed_bits = ucl::Reinterpret<int, uint>(args.src.Read(0, 0, word / 4)[word % 4]);
    uint bits = (packed_bits >> ucl::Convert<uint>(16 * (i % 2))) & 0xffffu;
"#;

const UNPACK_BF16: &str = r#"    uint widened = bits << 16u;
"#;

const UNPACK_F16: &str = r#"
    uint fraction = bits & 0x03ffu;
    uint sign = (bits & 0x8000u) << 16u;
    uint exponent = (bits >> 10u) & 31u;
    uint widened = sign;
    if (exponent == 31u) {
      widened = sign | 0x7f800000u | (fraction << 13u);
      if (fraction != 0u) widened |= 0x00400000u;
    } else if (exponent != 0u) {
      widened = sign | ((exponent + 112u) << 23u) | (fraction << 13u);
    } else if (fraction != 0u) {
      // The smallest nonzero FP16 value is a normal FP32 value.
      uint power = 113u;
      while (fraction < 0x0400u) {
        fraction <<= 1u;
        power -= 1u;
      }
      widened = sign | (power << 23u) | ((fraction & 0x03ffu) << 13u);
    }
"#;

const UNPACK_END: &str = r#"
    result[lane] = ucl::Reinterpret<uint, float>(widened);
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const PACK: &str = r#"
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) continue;
    uint packed_bits = 0u;
    for (int part = 0; part < 2; ++part) {
      int index = word * 2 + part;
      if (index >= args.src.Channels()) continue;
"#;

const PACK_VALUE: &str = r#"
      uint bits = ucl::Reinterpret<float, uint>(args.src.Read(0, 0, index / 4)[index % 4]);
      uint exponent = (bits >> 23u) & 0xffu;
      uint fraction = bits & 0x007fffffu;
"#;

const PACK_BF16: &str = r#"
      uint narrowed = (bits + 0x7fffu + ((bits >> 16u) & 1u)) >> 16u;
      if (exponent == 255u && fraction != 0u) { narrowed = (bits >> 16u) | 0x0040u; }
"#;

const PACK_F16: &str = r#"
      uint sign = (bits >> 16u) & 0x8000u;
      uint narrowed = sign;
      int power = ucl::Convert<int>(exponent) - 127;
      if (exponent == 255u) {
        narrowed |= 0x7c00u;
        if (fraction != 0u) { narrowed |= 0x0200u | (fraction >> 13u); }
      } else if (power > 15) {
        narrowed |= 0x7c00u;
      } else if (power >= -25) {
        uint shift = ucl::Convert<uint>(13 + max(0, -14 - power));
        uint significand = fraction | 0x00800000u;
        uint halfway = 1u << (shift - 1u);
        uint truncated = significand >> shift;
        uint remainder = significand & ((1u << shift) - 1u);
        if (remainder > halfway || (remainder == halfway && (truncated & 1u) != 0u)) {
          truncated += 1u;
        }
        uint exponent_base = 0u;
        if (power >= -14) { exponent_base = ucl::Convert<uint>(power + 14) << 10u; }
        narrowed |= exponent_base + truncated;
      }
"#;

const PACK_END: &str = r#"
      packed_bits |= narrowed << ucl::Convert<uint>(16 * part);
    }
    result[lane] = ucl::Reinterpret<uint, int>(packed_bits);
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const UNPACK_F8: &str = r#"
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int i = slice * 4 + lane;
    if (i >= args.output.Channels()) continue;
    int word = i / 4;
    uint packed_bits = ucl::Reinterpret<int, uint>(args.src.Read(0, 0, word / 4)[word % 4]);
    uint bits = (packed_bits >> ucl::Convert<uint>(8 * (i % 4))) & 0xffu;
"#;

const UNPACK_F8E4M3: &str = r#"
    uint sign = (bits & 0x80u) << 24u;
    uint exp4 = (bits >> 3u) & 0x0fu;
    uint mant = bits & 0x07u;
    uint widened = sign;
    if (exp4 == 15u && mant == 7u) {
      widened = sign | 0x7fc00000u;
    } else if (exp4 != 0u) {
      widened = sign | ((exp4 + 120u) << 23u) | (mant << 20u);
    } else if (mant != 0u) {
      uint power = 121u;
      while (mant < 8u) {
        mant <<= 1u;
        power -= 1u;
      }
      widened = sign | (power << 23u) | ((mant & 7u) << 20u);
    }
"#;

const PACK_F8: &str = r#"
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int word = slice * 4 + lane;
    if (word >= args.output.Channels()) continue;
    uint packed_bits = 0u;
    for (int part = 0; part < 4; ++part) {
      int index = word * 4 + part;
      if (index >= args.src.Channels()) continue;
"#;

const PACK_F8E4M3: &str = r#"
      uint sign = (bits >> 24u) & 0x80u;
      uint narrowed = sign;
      int power = ucl::Convert<int>(exponent) - 127;
      if (exponent == 255u) {
        narrowed |= (fraction != 0u) ? 0x7fu : 0x7eu;
      } else if (power > 8) {
        narrowed |= 0x7eu;
      } else if (power >= -10) {
        uint shift = ucl::Convert<uint>(20 + max(0, -6 - power));
        uint significand = fraction | 0x00800000u;
        uint halfway = 1u << (shift - 1u);
        uint truncated = significand >> shift;
        uint remainder = significand & ((1u << shift) - 1u);
        if (remainder > halfway || (remainder == halfway && (truncated & 1u) != 0u)) {
          truncated += 1u;
        }
        uint exponent_base = 0u;
        if (power >= -6) { exponent_base = ucl::Convert<uint>(power + 6) << 3u; }
        uint mag = exponent_base + truncated;
        if (mag > 0x7eu) { mag = 0x7eu; }
        narrowed |= mag;
      }
"#;

const PACK_F8_END: &str = r#"
      packed_bits |= narrowed << ucl::Convert<uint>(8 * part);
    }
    result[lane] = ucl::Reinterpret<uint, int>(packed_bits);
  }
  args.output.Write(result, 0, 0, slice);
}
"#;
