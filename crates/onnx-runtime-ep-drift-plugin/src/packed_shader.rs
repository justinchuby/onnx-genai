//! Shader code for reading original GGUF packed blocks.

pub(super) fn read_byte(offset: &str) -> String {
    format!(
        "((ucl::Reinterpret<int, uint>(args.weights.Read(0, 0, ({offset}) / 16)[(({offset}) / 4) % 4]) >> ucl::Convert<uint>(8 * (({offset}) % 4))) & 255u)"
    )
}

pub(super) fn read_half(name: &str, offset: usize) -> String {
    let lo = read_byte(&format!("base + {offset}"));
    let hi = read_byte(&format!("base + {}", offset + 1));
    widen_half(name, &format!("{lo} | ({hi} << 8u)"))
}

pub(super) fn widen_half(name: &str, bits: &str) -> String {
    format!(
        r#"
      uint {name}_bits = {bits};
      uint {name}_exp = ({name}_bits >> 10u) & 31u;
      uint {name}_frac = {name}_bits & 1023u;
      uint {name}_sign = ({name}_bits & 32768u) << 16u;
      float {name} = ucl::Reinterpret<uint, float>(
          {name}_sign | ((({name}_exp == 31u ? 255u : {name}_exp + 112u)) << 23u)
          | ({name}_frac << 13u));
      if ({name}_exp == 0u) {{
        {name} = ucl::Convert<float>({name}_frac) * 0.000000059604644775390625f;
        if ({name}_sign != 0u) {name} = -{name};
      }}
"#
    )
}

pub(super) const SWIGLU_LANE: &str = r#"
    float e = exp(-abs(gate));
    float activated = gate >= 0.0f ? gate / (1.0f + e) : (gate * e) / (1.0f + e);
    if (ucl::Reinterpret<float, uint>(gate) == 0xff800000u) activated = 0.0f;
    result[lane] = activated * up;
"#;
