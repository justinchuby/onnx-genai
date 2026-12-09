use std::{ffi::c_void, ptr::NonNull};

use onnx_runtime_ep_api::{EpError, Result};
use onnx_runtime_ir::scatter::ScatterReduction;

use crate::region::builder::{Api, word_grid, word_shader_grid};

pub(super) fn compile(
    api: &Api,
    count: i32,
    updates: i32,
    reduction: ScatterReduction,
) -> Result<NonNull<c_void>> {
    let output = [1, 1, 1, count];
    let updates = [1, 1, 1, updates];
    let [x, y, z] = word_grid(count as usize);
    let combine = match reduction {
        ScatterReduction::None => "bits = update;".into(),
        ScatterReduction::Add => arithmetic("+"),
        ScatterReduction::Mul => arithmetic("*"),
        ScatterReduction::Max => extremum(">"),
        ScatterReduction::Min => extremum("<"),
        ScatterReduction::Mean => {
            return Err(EpError::KernelFailed(
                "ML Drift scatter does not implement the mean reduction; select a provider that supports reduction=mean".into(),
            ));
        }
    };
    // One invocation owns a complete packed output slice. Its links are
    // constructed by the host in original update order, so repeated indices
    // preserve last-write behavior and floating-point evaluation order.
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  int gx = ucl::GetGlobalId<0>();
  int gy = ucl::GetGlobalId<1>();
  if (gx >= {x} || gy >= {y}) return;
  int slice = gx + {x} * (gy + {y} * ucl::GetGlobalId<2>());
  if (slice >= args.output.Slices()) return;
  int4 result = args.data.Read(0, 0, slice);
  int4 starts = args.heads.Read(0, 0, slice);
  for (int lane = 0; lane < 4; ++lane) {{
    if (slice * 4 + lane < args.output.Channels()) {{
      int index = starts[lane];
      int bits = result[lane];
      while (index >= 0) {{
        int4 packed_lanes = args.values.Read(0, 0, index / 4);
        int update = packed_lanes[index % 4];
        {combine}
        int4 links = args.next.Read(0, 0, index / 4);
        index = links[index % 4];
      }}
      result[lane] = bits;
    }}
  }}
  args.output.Write(result, 0, 0, slice);
}}
"#
    );
    word_shader_grid(
        api,
        [
            (c"data", output),
            (c"values", updates),
            (c"heads", output),
            (c"next", updates),
        ],
        output,
        Some([x, y, z]),
        &shader,
    )
}

fn arithmetic(symbol: &str) -> String {
    format!(
        r#"
float value = ucl::Reinterpret<int, float>(bits)
    {symbol} ucl::Reinterpret<int, float>(update);
bits = ucl::Reinterpret<float, int>(value);
"#
    )
}

fn extremum(symbol: &str) -> String {
    format!(
        r#"
uint a = ucl::Reinterpret<int, uint>(bits);
uint b = ucl::Reinterpret<int, uint>(update);
if ((a & 0x7fffffffu) > 0x7f800000u || (b & 0x7fffffffu) > 0x7f800000u) {{
  bits = 2143289344;
}} else {{
  float left = ucl::Reinterpret<int, float>(bits);
  float right = ucl::Reinterpret<int, float>(update);
  if (right {symbol} left) {{ bits = update; }}
}}
"#
    )
}
