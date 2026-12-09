use onnx_runtime_ep_api::Result;

use super::region::builder::{Builder, Value};

pub(super) struct Threshold {
    bias_bits: u32,
    lambd_bits: u32,
}

impl Threshold {
    pub(super) fn from_geometry([bias, lambd, ..]: [i32; 4]) -> Self {
        Self {
            bias_bits: bias as u32,
            lambd_bits: lambd as u32,
        }
    }

    pub(super) fn emit(
        self,
        builder: &mut Builder<'_>,
        input: Value,
        shape: [i32; 4],
    ) -> Result<Value> {
        let Self {
            bias_bits,
            lambd_bits,
        } = self;
        // Emit attributes as exact bits, including nonfinite values and signed zero.
        let shader = format!(
            r#"
MAIN_FUNCTION($0) {{
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int x = linear / args.output.Batch();
  int y = ucl::GetGlobalId<1>();
  int s = ucl::GetGlobalId<2>();
  if (x >= args.output.Width() || y >= args.output.Height() ||
      s >= args.output.Slices()) return;

  float bias = ucl::Reinterpret<uint, float>(0x{bias_bits:08x}u);
  float lambd = ucl::Reinterpret<uint, float>(0x{lambd_bits:08x}u);
  float4 source = args.src.Read(x, y, s, b);
  float4 result = ucl::Init<float4>(0.0f);
  if ((0x{lambd_bits:08x}u & 0x7fffffffu) <= 0x7f800000u) {{
    for (int lane = 0; lane < 4; ++lane) {{
      if (s * 4 + lane >= args.output.Channels()) break;
      float value = source[lane];
      uint magnitude = ucl::Reinterpret<float, uint>(value) & 0x7fffffffu;
      if (magnitude > 0x7f800000u) continue;
      if (value < -lambd) {{
        result[lane] = value + bias;
      }} else if (value > lambd) {{
        result[lane] = value - bias;
      }}
    }}
  }}
  args.output.Write(result, x, y, s, b);
}}
"#
        );
        builder.named_shader([(c"src", input)], shape, &shader)
    }
}
