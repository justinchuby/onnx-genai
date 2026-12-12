//! NCHW window and convolution shaders used by Drift regions.

use onnx_runtime_ep_api::Result;

use super::builder::{Builder, Value};

pub(super) fn convolution(
    builder: &mut Builder<'_>,
    input: Value,
    weights: Value,
    output: [i32; 4],
    [sh, sw, dh, dw, pt, pl, _, _]: [i32; 8],
    transposed: bool,
) -> Result<Value> {
    let input_channels = input.shape()[1];
    let [_, weight_channels, kh, kw] = weights.shape();
    let filters = output[1];
    let (in_group, out_group) = if transposed {
        (
            input_channels / (filters / weight_channels),
            weight_channels,
        )
    } else {
        (
            weight_channels,
            filters / (input_channels / weight_channels),
        )
    };
    let coordinates = if transposed {
        format!(
            "int yh = y + {pt} - ky; int xw = x + {pl} - kx;\n
             if (yh < 0 || xw < 0 || yh % {sh} != 0 || xw % {sw} != 0) continue;\n
             int iy = yh / {sh}; int ix = xw / {sw};\n
             int filter_batch = channel; int filter_channel = c % {out_group};"
        )
    } else {
        format!(
            "int iy = y * {sh} + ky * {dh} - {pt}; int ix = x * {sw} + kx * {dw} - {pl};\n
             int filter_batch = c; int filter_channel = local;"
        )
    };
    let code = format!(
        r#"{START}
  for (int lane = 0; lane < 4; ++lane) {{
    int x = 4 * slice + lane;
    if (x >= args.output.Channels()) continue;
    float sum = 0.0f;
    int group = c / {out_group};
    for (int local = 0; local < {in_group}; ++local) {{
      int channel = group * {in_group} + local;
      for (int ky = 0; ky < {kh}; ++ky) {{
        for (int kx = 0; kx < {kw}; ++kx) {{
          {coordinates}
          if (iy < 0 || iy >= args.src.Width() || ix < 0 || ix >= args.src.Channels()) continue;
          float source_value = args.src.Read(iy, channel, ix / 4, b)[ix % 4];
          float weight = args.weights.Read(ky, filter_channel, kx / 4, filter_batch)[kx % 4];
          sum += source_value * weight;
        }}
      }}
    }}
    result[lane] = sum;
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
    );
    builder.named_shader([(c"src", input), (c"weights", weights)], output, &code)
}

pub(super) fn pool(
    builder: &mut Builder<'_>,
    input: Value,
    output: [i32; 4],
    [kh, kw, sh, sw, pt, pl, power, _]: [i32; 8],
    opcode: u32,
) -> Result<Value> {
    let max_pool = opcode == 43;
    let (accumulation, finish) = match (opcode, power) {
        (43, _) => ("sum = max(sum, value);".to_owned(), String::new()),
        (44, _) => (
            "sum += value;".to_owned(),
            "sum = count == 0 ? ucl::Reinterpret<uint, float>(0x7fc00000u) : sum / ucl::Convert<float>(count);".into(),
        ),
        (45, _) => (
            "sum += value;".to_owned(),
            format!("sum /= ucl::Convert<float>({kh}) * ucl::Convert<float>({kw});"),
        ),
        (70, 1) => ("sum += fabs(value);".to_owned(), String::new()),
        (70, 2) => (
            "sum += value * value;".to_owned(),
            "sum = sqrt(sum);".into(),
        ),
        _ => (
            format!("if (value != 0.0f) sum += pow(fabs(value), ucl::Convert<float>({power}));"),
            format!("if (sum != 0.0f) sum = pow(sum, 1.0f / ucl::Convert<float>({power}));"),
        ),
    };
    let init = if max_pool {
        "ucl::Reinterpret<uint, float>(0xff800000u)"
    } else {
        "0.0f"
    };
    let code = format!(
        r#"{START}
  int top = y * {sh} - {pt};
  for (int lane = 0; lane < 4; ++lane) {{
    int x = slice * 4 + lane;
    if (x >= args.output.Channels()) continue;
    int left = x * {sw} - {pl};
    float sum = {init};
    int count = 0;
    for (int h = max(0, top); h < min(args.src.Width(), top + {kh}); ++h) {{
      for (int w = max(0, left); w < min(args.src.Channels(), left + {kw}); ++w) {{
        float value = args.src.Read(h, c, w / 4, b)[w % 4];
        {accumulation}
        count += 1;
      }}
    }}
    {finish}
    result[lane] = sum;
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
    );
    builder.named_shader([(c"src", input)], output, &code)
}

const START: &str = r#"
MAIN_FUNCTION($0) {
  int linear = ucl::GetGlobalId<0>();
  int b = linear % args.output.Batch();
  int y = linear / args.output.Batch();
  int c = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (y >= args.output.Width() || c >= args.output.Height() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
"#;
