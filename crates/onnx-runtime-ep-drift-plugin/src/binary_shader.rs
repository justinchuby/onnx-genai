//! Drift shader source for FP32 binary lowerings with ONNX-specific semantics.

use std::fmt::Write;

use super::lowering_binary::ElementwiseOperation;

#[derive(Clone, Copy)]
pub(super) enum BinaryShader {
    Arithmetic(ElementwiseOperation),
    SigmoidMul(usize),
    Pow,
    Maximum,
    Minimum,
    LeakyRelu,
    Elu,
    Celu,
    ThresholdRelu,
}

impl BinaryShader {
    /// Both input coordinates are resolved in the shader, so broadcasting
    /// does not require an expanded intermediate tensor.
    pub(super) fn source(self, left: [i32; 4], right: [i32; 4], output: [i32; 4]) -> String {
        let mut source = GRID.to_owned();
        for (name, [batch, height, width, channels]) in [("left", left), ("right", right)] {
            let scalar_channel = channels == 1 && output[3] != 1;
            let coord = |size, index| if size == 1 { "0" } else { index };
            let (x, y, b) = (coord(width, "x"), coord(height, "y"), coord(batch, "b"));
            if scalar_channel {
                writeln!(
                    source,
                    "  float4 {name} = ucl::Init<float4>(args.{name}.Read({x}, {y}, 0, {b}).x);"
                )
                .unwrap();
                if output[3] % 4 != 0 {
                    writeln!(
                        source,
                        "  for (int lane = 0; lane < 4; ++lane) {{
    if (s * 4 + lane >= args.output.Channels()) {name}[lane] = 0.0f;
  }}"
                    )
                    .unwrap();
                }
            } else {
                writeln!(
                    source,
                    "  float4 {name} = args.{name}.Read({x}, {y}, s, {b});"
                )
                .unwrap();
            }
        }
        source.push_str("  float4 result;\n");
        for lane in ['x', 'y', 'z', 'w'] {
            self.write_lane(&mut source, lane);
        }
        source.push_str("  args.output.Write(result, x, y, s, b);\n}\n");
        source
    }

    fn write_lane(self, source: &mut String, lane: char) {
        let a = format!("left.{lane}");
        let b = format!("right.{lane}");
        let result = format!("result.{lane}");

        match self {
            Self::Arithmetic(op) => {
                let symbol = match op {
                    ElementwiseOperation::Add => "+",
                    ElementwiseOperation::Mul => "*",
                    ElementwiseOperation::Div => "/",
                    ElementwiseOperation::Sub => "-",
                };
                writeln!(source, "  {result} = {a} {symbol} {b};").unwrap();
            }
            Self::SigmoidMul(slot) => {
                let gate = if slot == 0 { &a } else { &b };
                writeln!(
                    source,
                    "  float sigmoid_{lane} = 1.0f / (1.0f + exp(-{gate}));"
                )
                .unwrap();
                let (left, right) = if slot == 0 {
                    (format!("sigmoid_{lane}"), b)
                } else {
                    (a, format!("sigmoid_{lane}"))
                };
                writeln!(source, "  {result} = {left} * {right};").unwrap();
            }
            Self::Pow => {
                // WGSL pow is undefined for negative bases. Handle the sign
                // and exceptional values before evaluating the magnitude.
                writeln!(source, "  {{ float base = {a}; float exponent = {b};").unwrap();
                source.push_str(POW);
                writeln!(source, "    {result} = value;\n  }}").unwrap();
            }
            Self::Maximum | Self::Minimum => {
                let kernel = match self {
                    Self::Maximum => "max",
                    _ => "min",
                };
                writeln!(
                    source,
                    r#"  if ((ucl::Reinterpret<float, uint>({a}) & 0x7fffffffu) > 0x7f800000u) {{
    {result} = {a};
  }} else if ((ucl::Reinterpret<float, uint>({b}) & 0x7fffffffu) > 0x7f800000u) {{
    {result} = {b};
  }} else {{
    {result} = {kernel}({a}, {b});
  }}"#
                )
                .unwrap();
            }
            Self::LeakyRelu => {
                writeln!(
                    source,
                    "  {result} = {a};\n  if ({a} < 0.0f) {{\n    {result} = {b} * {a};\n  }}"
                )
                .unwrap();
            }
            Self::Elu | Self::Celu => {
                writeln!(source, "  {result} = {a};\n  if ({a} < 0.0f) {{").unwrap();
                if matches!(self, Self::Celu) {
                    writeln!(source, "    float exponent = {a} / {b};").unwrap();
                } else {
                    writeln!(source, "    float exponent = {a};").unwrap();
                }
                source.push_str("    float delta = exponent > -0.0001f ? exponent * (1.0f + 0.5f * exponent) : exp(exponent) - 1.0f;\n");
                writeln!(source, "    {result} = {b} * delta;\n  }}").unwrap();
            }
            Self::ThresholdRelu => {
                writeln!(source, "  {result} = {a} > {b} ? {a} : 0.0f;").unwrap();
            }
        }
    }
}

const GRID: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      s >= args.output.Slices()) return;
"#;

const POW: &str = r#"
    uint base_bits = ucl::Reinterpret<float, uint>(base);
    uint abs_base = base_bits & 0x7fffffffu;
    uint abs_exp = ucl::Reinterpret<float, uint>(exponent) & 0x7fffffffu;
    uint nan_bits = 0x7fc00000u | (base_bits & 0x80000000u);
    float value;
    if (abs_exp == 0u || base_bits == 0x3f800000u) {
      value = 1.0f;
    } else if (abs_base > 0x7f800000u || abs_exp > 0x7f800000u) {
      value = ucl::Reinterpret<uint, float>(nan_bits);
    } else if (abs_exp == 0x7f800000u) {
      value = 1.0f;
      if (abs_base != 0x3f800000u) {
        value = (abs_base > 0x3f800000u) == (exponent > 0.0f)
            ? ucl::Reinterpret<uint, float>(abs_exp) : 0.0f;
      }
    } else if (exponent == 2.0f) {
      value = base * base;
    } else {
      float abs_exponent = fabs(exponent);
      bool integer = abs_exponent == floor(abs_exponent);
      uint sign = 0u;
      if (integer && abs_exponent < 16777216.0f &&
          (ucl::Convert<uint>(abs_exponent) & 1u) != 0u) {
        sign = base_bits & 0x80000000u;
      }
      if (abs_base == 0u || abs_base == 0x7f800000u) {
        uint magnitude = (abs_base == 0u) == (exponent < 0.0f) ? 0x7f800000u : 0u;
        value = ucl::Reinterpret<uint, float>(magnitude | sign);
      } else if ((base_bits & 0x80000000u) != 0u && !integer) {
        value = ucl::Reinterpret<uint, float>(nan_bits);
      } else {
        float magnitude = pow(fabs(base), exponent);
        value = ucl::Reinterpret<uint, float>(ucl::Reinterpret<float, uint>(magnitude) | sign);
      }
    }
"#;

#[cfg(test)]
mod tests {
    use super::BinaryShader;

    #[test]
    fn scalar_broadcast_zeros_only_padding_lanes() {
        let shader = BinaryShader::Pow.source([2, 1, 5, 7], [1, 3, 1, 1], [2, 3, 5, 7]);
        assert!(shader.contains("ucl::Init<float4>(args.right.Read(0, y, 0, 0).x)"));
        assert!(shader.contains("s * 4 + lane >= args.output.Channels()) right[lane] = 0.0f"));

        let shader = BinaryShader::Pow.source([1, 3, 1, 1], [2, 1, 5, 7], [2, 3, 5, 7]);
        assert!(shader.contains("float4 right = args.right.Read(x, 0, s, b);"));
        assert!(!shader.contains("right[lane] = 0.0f"));
        assert!(shader.contains("ucl::Init<float4>(args.left.Read(0, y, 0, 0).x)"));
        assert!(shader.contains("left[lane] = 0.0f"));
    }
}
