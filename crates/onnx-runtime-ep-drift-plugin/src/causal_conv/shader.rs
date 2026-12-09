//! Depthwise causal convolution over the validated flat host tensor ports.

use std::ptr::NonNull;

use onnx_runtime_ep_api::Result;

use super::error;
use crate::region::builder::{self, Api, ShaderPort, WordFormat};

const SILU: &str = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  float4 x = args.input.Read(0, 0, slice);
  args.output.Write(x / (1.0f + exp(-x)), 0, 0, slice);
}
"#;

pub(super) fn compile(
    api: &Api,
    descriptor: [i32; 10],
) -> Result<NonNull<crate::NxrtDriftExecutable>> {
    let [
        batch,
        channels,
        length,
        taps,
        history,
        dilation,
        bias,
        past,
        storage,
        activation,
    ] = descriptor;
    let packed = match storage {
        0 => None,
        1 => Some(WordFormat::Float16),
        2 => Some(WordFormat::BFloat16),
        _ => return Err(error("unsupported convolution storage")),
    };
    let count = batch * channels * length;
    let port = |name, count| ShaderPort {
        name,
        shape: [1, 1, 1, count],
        packed,
        transform: None,
    };
    let mut inputs = vec![port(c"x", count), port(c"w", channels * taps)];
    if bias != 0 {
        inputs.push(port(c"bias", channels));
    }
    if past != 0 {
        inputs.push(port(c"past", batch * channels * history));
    }
    let mut output = port(c"dst", count);
    output.transform = (activation == 2).then_some(SILU);
    let bias = if bias != 0 {
        "args.bias.Read(0, 0, channel / 4)[channel % 4]"
    } else {
        "0.0f"
    };
    let prior = if past != 0 {
        "int index = row * history + position; value = args.past.Read(0, 0, index / 4)[index % 4];"
    } else {
        ""
    };
    let activate = if activation == 1 {
        "total / (1.0f + exp(-total))"
    } else {
        "total"
    };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  const int length = {length};
  const int channels = {channels};
  const int history = {history};
  const int taps = {taps};
  const int dilation = {dilation};
  int slice = ucl::GetGlobalId<0>();
  if (slice >= args.dst.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int index = slice * 4 + lane;
    if (index >= args.dst.Channels()) continue;
    int row = index / length;
    int channel = row % channels;
    int time = index % length;
    float total = {bias};
    for (int tap = 0; tap < taps; ++tap) {{
      int position = time + tap * dilation;
      float value = 0.0f;
      if (position >= history) {{
        int index = row * length + position - history;
        value = args.x.Read(0, 0, index / 4)[index % 4];
      }} else {{
        {prior}
      }}
      int weight = channel * taps + tap;
      float coefficient = args.w.Read(0, 0, weight / 4)[weight % 4];
      total += coefficient * value;
    }}
    result[lane] = {activate};
  }}
  args.dst.Write(result, 0, 0, slice);
}}
"#
    );
    builder::fixed_shader_graph(
        api,
        &inputs,
        &[output],
        [1 + (count - 1) / 4, 1, 1],
        &source,
        None,
        None,
        None,
        None,
        None,
    )
}
