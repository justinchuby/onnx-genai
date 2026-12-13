//! Depthwise causal convolution over the validated flat host tensor ports.

use onnx_runtime_ep_api::Result;

use super::error;
use crate::region::builder::{self, Api, ShaderPort, WordFormat};

const SILU: &str = r#"
MAIN_FUNCTION($0) {
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  float4 x = args.input.Read(0, 0, slice);
  float4 result = x / (1.0f + exp(-x));
  args.output.Write(result, 0, 0, slice);
}
"#;

pub(super) fn compile(api: &Api, descriptor: [i32; 10]) -> Result<crate::drift::HostExecutable> {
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
    let source = convolution(
        [channels, length, taps, history, dilation],
        bias != 0,
        past != 0,
        activation == 1,
        false,
        false,
        None,
        None,
        [1 + (count - 1) / 4, 1, 1],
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

#[allow(clippy::too_many_arguments)]
pub(super) fn convolution(
    [channels, length, taps, history, dilation]: [i32; 5],
    bias: bool,
    past: bool,
    silu: bool,
    present: bool,
    channel_weights: bool,
    parts: Option<[[i32; 2]; 3]>,
    part_norms: Option<[u32; 2]>,
    [grid_x, grid_y, _]: [i32; 3],
) -> String {
    let bias = if bias {
        "args.bias.Read(0, 0, channel / 4)[channel % 4]"
    } else {
        "0.0f"
    };
    let prior = if past {
        "int index = row * history + position; value = args.past.Read(0, 0, index / 4)[index % 4];"
    } else {
        ""
    };
    let save_history = if present {
        format!(
            r#"
  if (slice < args.present.Slices()) {{
    float4 saved = ucl::Init<float4>(0.0f);
    for (int lane = 0; lane < 4; ++lane) {{
      int index = slice * 4 + lane;
      if (index >= args.present.Channels()) continue;
      int row = index / history;
      int position = length + index % history;
      float value = 0.0f;
      if (position >= history) {{
        int current = row * length + position - history;
        value = args.x.Read(0, 0, current / 4)[current % 4];
      }} else {{
        {prior}
      }}
      saved[lane] = value;
    }}
    args.present.Write(saved, 0, 0, slice);
  }}
"#
        )
    } else {
        String::new()
    };
    let (output_slices, output_channels, write) = if let Some(parts) = parts {
        let mut start = 0;
        let mut write = String::new();
        for (i, [columns, width]) in parts.into_iter().enumerate() {
            let slices = width / 4;
            let end = start + columns * slices;
            let local = format!("(slice - {start})");
            let prefix = if i == 0 { "" } else { "else " };
            write.push_str(&format!(
                "{prefix}if (slice < {end}) args.part{i}.Write(result, {local} / {slices}, 0, {local} % {slices}); "
            ));
            start = end;
        }
        ((channels / 4).to_string(), channels.to_string(), write)
    } else {
        (
            "args.dst.Slices()".into(),
            "args.dst.Channels()".into(),
            "args.dst.Write(result, 0, 0, slice);".into(),
        )
    };
    let normalize = part_norms
        .zip(parts)
        .map_or_else(String::new, |([q, k], parts)| {
            let q_end = parts[0][0] * parts[0][1] / 4;
            let k_end = q_end + parts[1][0] * parts[1][1] / 4;
            format!(
                r#"
  if (slice < {k_end}) {{
    float sum = simd_sum(dot(result, result));
    uint bits = slice >= {q_end} ? {k}u : {q}u;
    float epsilon = ucl::Reinterpret<uint, float>(bits);
    result /= sqrt(sum + epsilon);
  }}
"#
            )
        });
    let activate = if silu {
        "total / (1.0f + exp(-total))"
    } else {
        "total"
    };
    let coefficient = if channel_weights {
        "float coefficient = args.w.Read(channel, 0, tap / 4)[tap % 4];"
    } else {
        "int weight = channel * taps + tap; float coefficient = args.w.Read(0, 0, weight / 4)[weight % 4];"
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  const int length = {length};
  const int channels = {channels};
  const int history = {history};
  const int taps = {taps};
  const int dilation = {dilation};
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= {grid_x} || gy >= {grid_y}) return;
  int slice = (ucl::GetGlobalId<2>() * {grid_y} + gy) * {grid_x} + gx;
  {save_history}
  if (slice >= {output_slices}) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int index = slice * 4 + lane;
    if (index >= {output_channels}) continue;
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
      {coefficient}
      total += coefficient * value;
    }}
    result[lane] = {activate};
  }}
  {normalize}
  {write}
}}
"#
    )
}
