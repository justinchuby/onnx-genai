//! NCHW window and convolution shaders used by Drift regions.

use onnx_runtime_ep_api::Result;

use super::builder::{Builder, Value};
use crate::lowering_binary::ElementwiseOperation;

/// Emit unrolled `float4` slice-cached, weight-hoisted inner accumulation for
/// contiguous horizontal convolution (`sw == 1 && dw == 1 && kw <= 9 && pl >= 0`).
///
/// For output `slice` (`ox = 4*slice + 0..3`), all `kw * 4` horizontal taps read
/// from only `((offset0 + kw + 2) / 4) + 1` contiguous `float4` source slices
/// (e.g. 3 loads for both `kw=3, pl=1` and `kw=7, pl=3`) and `(kw + 3) / 4`
/// weight `float4` loads. Padded lanes are masked to `0.0f` on BOTH source and
/// weight via loop-invariant branchless predicates so there is zero warp
/// divergence and `0.0 * Inf/NaN` weights on padded taps never produce NaN.
fn emit_contiguous_width_taps(
    iw: i32,
    kw: i32,
    pl: i32,
    src_row: &str,
    w_row: &str,
    w_batch: &str,
) -> (i32, String, String) {
    let left_pad_slices = (pl + 3) / 4;
    let offset0 = 4 * left_pad_slices - pl;
    let n_slices = (offset0 + kw + 2) / 4 + 1;
    let src_slices = (iw + 3) / 4;
    let tail = iw % 4;
    let w_slices = (kw + 3) / 4;
    let lanes = ["x", "y", "z", "w"];

    let mut mask_decls = String::new();
    for fx in 0..kw {
        for lane in 0..4 {
            let off = lane + fx - pl;
            mask_decls.push_str(&format!(
                "  bool m_{fx}_{lane} = (4 * slice + ({off}) >= 0) && (4 * slice + ({off}) < {iw});\n"
            ));
        }
    }

    let mut body = String::new();
    for k in 0..n_slices {
        body.push_str(&format!(
            "        int s{k} = base_slice + {k};\n        float4 sv{k} = (s{k} >= 0 && s{k} < {src_slices}) ? args.src.Read({src_row}, channel, s{k}, b) : ucl::Init<float4>(0.0f);\n"
        ));
        if tail != 0 {
            let masked = match tail {
                1 => format!("ucl::Init<float4>(sv{k}.x, 0.0f, 0.0f, 0.0f)"),
                2 => format!("ucl::Init<float4>(sv{k}.x, sv{k}.y, 0.0f, 0.0f)"),
                _ => format!("ucl::Init<float4>(sv{k}.x, sv{k}.y, sv{k}.z, 0.0f)"),
            };
            body.push_str(&format!(
                "        if (s{k} == {}) sv{k} = {masked};\n",
                src_slices - 1
            ));
        }
    }
    for ws in 0..w_slices {
        body.push_str(&format!(
            "        float4 w{ws} = args.weights.Read({w_row}, local, {ws}, {w_batch});\n"
        ));
    }
    for fx in 0..kw {
        let pos = offset0 + fx;
        let si = pos / 4;
        let rem = pos % 4;
        let ws = fx / 4;
        let wl = lanes[(fx % 4) as usize];
        let v_expr = match rem {
            0 => format!("sv{si}"),
            1 => format!(
                "ucl::Init<float4>(sv{si}.y, sv{si}.z, sv{si}.w, sv{}.x)",
                si + 1
            ),
            2 => format!(
                "ucl::Init<float4>(sv{si}.z, sv{si}.w, sv{}.x, sv{}.y)",
                si + 1,
                si + 1
            ),
            _ => format!(
                "ucl::Init<float4>(sv{si}.w, sv{}.x, sv{}.y, sv{}.z)",
                si + 1,
                si + 1,
                si + 1
            ),
        };
        body.push_str(&format!(
            "        {{ float wt = w{ws}.{wl}; result += ({v_expr}) * ucl::Init<float4>(m_{fx}_0 ? wt : 0.0f, m_{fx}_1 ? wt : 0.0f, m_{fx}_2 ? wt : 0.0f, m_{fx}_3 ? wt : 0.0f); }}\n"
        ));
    }
    (left_pad_slices, mask_decls, body)
}

pub(super) fn convolution(
    builder: &mut Builder<'_>,
    input: Value,
    weights: Value,
    output: [i32; 4],
    [sh, sw, dh, dw, pt, pl, _, _]: [i32; 8],
    transposed: bool,
) -> Result<Value> {
    let [batch, input_channels, ih, iw] = input.shape();
    let [_, weight_channels, kh, kw] = weights.shape();
    let [_, filters, oh, ow] = output;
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
    // Pointwise 1x1 non-transposed ungrouped Conv is an exact zero-copy GEMM:
    // weights [1, 1, OC, IC] x input [1, 1, IC, H*W] -> output [1, OC, H, W].
    if !transposed
        && batch == 1
        && in_group == input_channels
        && out_group == filters
        && kh == 1
        && kw == 1
        && sh == 1
        && sw == 1
        && pt == 0
        && pl == 0
        && ih == oh
        && iw == ow
        && let Some(spatial) = ih.checked_mul(iw)
    {
        let w_mat = builder.reshape(weights, [1, 1, filters, input_channels])?;
        let x_mat = builder.reshape(input, [1, 1, input_channels, spatial])?;
        let y_mat = builder.batched_matmul(w_mat, x_mat, [1, 1, filters, spatial])?;
        return builder.reshape(y_mat, output);
    }

    // 1D ungrouped ConvTranspose (e.g. Oobleck/AVAE audio vocoders) lowers to
    // one GPU GEMM `W^T [OC*kw, IC] x X [IC, L] -> col [OC, kw, L]` followed by
    // a lightweight `ceil(kw/sw)`-tap col2im fold, replacing O(IC * kw/sw) inner
    // scalar loops with tiled Metal GEMM.
    if transposed
        && batch == 1
        && in_group == input_channels
        && out_group == filters
        && kh == 1
        && sh == 1
        && dh == 1
        && dw == 1
        && pt == 0
        && ih == 1
        && oh == 1
        && let Some(oc_kw) = filters.checked_mul(kw)
        && oc_kw.checked_mul(iw).is_some_and(|n| n <= 32_000_000)
    {
        let w_flat = builder.reshape(weights, [1, 1, input_channels, oc_kw])?;
        let w_t = builder.transpose(w_flat, [0, 1, 3, 2], [1, 1, oc_kw, input_channels])?;
        let x_mat = builder.reshape(input, [1, 1, input_channels, iw])?;
        let col_mat = builder.batched_matmul(w_t, x_mat, [1, 1, oc_kw, iw])?;
        let col = builder.reshape(col_mat, [1, filters, kw, iw])?;
        let col2im = format!(
            r#"{START}
  for (int lane = 0; lane < 4; ++lane) {{
    int ox = 4 * slice + lane;
    if (ox >= {ow}) continue;
    int x_pad = ox + {pl};
    int kx0 = (x_pad >= 0) ? (x_pad % {sw}) : (({sw} - ((-x_pad) % {sw})) % {sw});
    int ix = (x_pad - kx0) / {sw};
    float sum = 0.0f;
    for (int kx = kx0; kx < {kw}; kx += {sw}) {{
      if (ix < 0) break;
      if (ix < {iw}) {{
        sum += args.col.Read(kx, c, ix / 4, 0)[ix % 4];
      }}
      ix -= 1;
    }}
    result[lane] = sum;
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
        );
        return builder.named_shader([(c"col", col)], output, &col2im);
    }

    let code = if transposed && dh == 1 && dw == 1 {
        // Hoist per-lane stride residue (`kx0`) and starting source index (`ix0`)
        // outside the `in_group` loop using scalar registers (no local arrays to
        // avoid GPU stack spills), eliminating inner-loop integer division/modulo.
        format!(
            r#"{START}
  int y_pad = y + {pt};
  int ky0 = (y_pad >= 0) ? (y_pad % {sh}) : (({sh} - ((-y_pad) % {sh})) % {sh});
  int group = c / {out_group};
  int filter_channel = c % {out_group};
  for (int lane = 0; lane < 4; ++lane) {{
    int x = 4 * slice + lane;
    if (x >= args.output.Channels()) continue;
    int x_pad = x + {pl};
    int kx0 = (x_pad >= 0) ? (x_pad % {sw}) : (({sw} - ((-x_pad) % {sw})) % {sw});
    int ix0 = (x_pad - kx0) / {sw};
    float sum = 0.0f;
    for (int local = 0; local < {in_group}; ++local) {{
      int channel = group * {in_group} + local;
      for (int ky = ky0; ky < {kh}; ky += {sh}) {{
        int yh = y_pad - ky;
        if (yh < 0) break;
        int iy = yh / {sh};
        if (iy >= args.src.Width()) continue;
        int ix = ix0;
        for (int kx = kx0; kx < {kw}; kx += {sw}) {{
          if (ix < 0) break;
          if (ix < args.src.Channels()) {{
            float source_value = args.src.Read(iy, channel, ix / 4, b)[ix % 4];
            float weight = args.weights.Read(ky, filter_channel, kx / 4, channel)[kx % 4];
            sum += source_value * weight;
          }}
          ix -= 1;
        }}
      }}
    }}
    result[lane] = sum;
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
        )
    } else if !transposed && sw == 1 && dw == 1 && kw <= 9 && pl >= 0 {
        let (left_pad_slices, mask_decls, tap_body) =
            emit_contiguous_width_taps(iw, kw, pl, "iy", "ky", "c");
        format!(
            r#"{START}
  int group = c / {out_group};
  int base_slice = slice - {left_pad_slices};
{mask_decls}  for (int local = 0; local < {in_group}; ++local) {{
    int channel = group * {in_group} + local;
    for (int ky = 0; ky < {kh}; ++ky) {{
      int iy = y * {sh} + ky * {dh} - {pt};
      if (iy < 0 || iy >= {ih}) continue;
{tap_body}
    }}
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
        )
    } else if !transposed {
        // Weight-hoisted general 1D/2D Conv: read each weight once across all 4 output lanes.
        format!(
            r#"{START}
  int group = c / {out_group};
  for (int local = 0; local < {in_group}; ++local) {{
    int channel = group * {in_group} + local;
    for (int ky = 0; ky < {kh}; ++ky) {{
      int iy = y * {sh} + ky * {dh} - {pt};
      if (iy < 0 || iy >= args.src.Width()) continue;
      for (int kx = 0; kx < {kw}; ++kx) {{
        float weight = args.weights.Read(ky, local, kx / 4, c)[kx % 4];
        for (int lane = 0; lane < 4; ++lane) {{
          int x = 4 * slice + lane;
          if (x >= args.output.Channels()) continue;
          int ix = x * {sw} + kx * {dw} - {pl};
          if (ix < 0 || ix >= args.src.Channels()) continue;
          float source_value = args.src.Read(iy, channel, ix / 4, b)[ix % 4];
          result[lane] += source_value * weight;
        }}
      }}
    }}
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
        )
    } else {
        format!(
            r#"{START}
  int group = c / {out_group};
  int filter_channel = c % {out_group};
  for (int local = 0; local < {in_group}; ++local) {{
    int channel = group * {in_group} + local;
    for (int ky = 0; ky < {kh}; ++ky) {{
      int yh = y + {pt} - ky * {dh};
      if (yh < 0 || yh % {sh} != 0) continue;
      int iy = yh / {sh};
      if (iy >= args.src.Width()) continue;
      for (int kx = 0; kx < {kw}; ++kx) {{
        float weight = args.weights.Read(ky, filter_channel, kx / 4, channel)[kx % 4];
        for (int lane = 0; lane < 4; ++lane) {{
          int x = 4 * slice + lane;
          if (x >= args.output.Channels()) continue;
          int xw = x + {pl} - kx * {dw};
          if (xw < 0 || xw % {sw} != 0) continue;
          int ix = xw / {sw};
          if (ix >= args.src.Channels()) continue;
          float source_value = args.src.Read(iy, channel, ix / 4, b)[ix % 4];
          result[lane] += source_value * weight;
        }}
      }}
    }}
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
        )
    };
    builder.named_shader([(c"src", input), (c"weights", weights)], output, &code)
}

/// Fused 3D convolution (+ optional bias) operating directly on contiguous
/// `[B, C, D, H, W]` tensors viewed as 4D `[B, C, D * H, W]` buffers with zero copy.
#[allow(clippy::too_many_arguments)]
pub(super) fn convolution_3d(
    builder: &mut Builder<'_>,
    input: Value,
    weights: Value,
    bias: Option<Value>,
    in_dhw: [i32; 3],
    k_dhw: [i32; 3],
    out_dhw: [i32; 3],
    strides: [i32; 3],
    dilations: [i32; 3],
    pads: [i32; 3],
    groups: i32,
) -> Result<Value> {
    let [batch, ic, _, _] = input.shape();
    let [oc, ic_g, _, _] = weights.shape();
    let [id, ih, iw] = in_dhw;
    let [kd, kh, kw] = k_dhw;
    let [od, oh, ow] = out_dhw;
    let [sd, sh, sw] = strides;
    let [dd, dh, dw] = dilations;
    let [pd, pt, pl] = pads;
    let oc_g = oc / groups;
    let output_shape = [batch, oc, od * oh, ow];

    // Pointwise 1x1x1 ungrouped 3D Conv is an exact zero-copy GEMM:
    // weights [1, 1, OC, IC] x input [1, 1, IC, D*H*W] -> output [1, OC, D*H, W].
    if batch == 1
        && groups == 1
        && kd == 1
        && kh == 1
        && kw == 1
        && sd == 1
        && sh == 1
        && sw == 1
        && pd == 0
        && pt == 0
        && pl == 0
        && id == od
        && ih == oh
        && iw == ow
        && let Some(spatial) = id.checked_mul(ih).and_then(|dh| dh.checked_mul(iw))
    {
        let w_mat = builder.reshape(weights, [1, 1, oc, ic])?;
        let x_mat = builder.reshape(input, [1, 1, ic, spatial])?;
        let y_mat = builder.batched_matmul(w_mat, x_mat, [1, 1, oc, spatial])?;
        let y = builder.reshape(y_mat, output_shape)?;
        return if let Some(bias) = bias {
            builder.elementwise(ElementwiseOperation::Add, y, bias, output_shape)
        } else {
            Ok(y)
        };
    }

    let bias_init = if bias.is_some() {
        "args.bias.Read(0, c, 0, 0).x"
    } else {
        "0.0f"
    };
    let code = if sw == 1 && dw == 1 && kw <= 9 && pl >= 0 {
        let (left_pad_slices, mask_decls, tap_body) =
            emit_contiguous_width_taps(iw, kw, pl, "src_row", "w_row", "c");
        format!(
            r#"{START}
  int od_idx = y / {oh};
  int oy = y % {oh};
  int group = c / {oc_g};
  result = ucl::Init<float4>({bias_init});
  int base_slice = slice - {left_pad_slices};
{mask_decls}  for (int local = 0; local < {ic_g}; ++local) {{
    int channel = group * {ic_g} + local;
    for (int fz = 0; fz < {kd}; ++fz) {{
      int iz = od_idx * {sd} + fz * {dd} - {pd};
      if (iz < 0 || iz >= {id}) continue;
      int z_src_base = iz * {ih};
      int z_w_base = fz * {kh};
      for (int fy = 0; fy < {kh}; ++fy) {{
        int iy = oy * {sh} + fy * {dh} - {pt};
        if (iy < 0 || iy >= {ih}) continue;
        int src_row = z_src_base + iy;
        int w_row = z_w_base + fy;
{tap_body}
      }}
    }}
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
        )
    } else {
        // Weight-hoisted general 3D Conv: read each weight once across all 4 output lanes.
        format!(
            r#"{START}
  int od_idx = y / {oh};
  int oy = y % {oh};
  int group = c / {oc_g};
  result = ucl::Init<float4>({bias_init});
  for (int local = 0; local < {ic_g}; ++local) {{
    int channel = group * {ic_g} + local;
    for (int fz = 0; fz < {kd}; ++fz) {{
      int iz = od_idx * {sd} + fz * {dd} - {pd};
      if (iz < 0 || iz >= {id}) continue;
      int z_src_base = iz * {ih};
      int z_w_base = fz * {kh};
      for (int fy = 0; fy < {kh}; ++fy) {{
        int iy = oy * {sh} + fy * {dh} - {pt};
        if (iy < 0 || iy >= {ih}) continue;
        int src_row = z_src_base + iy;
        int w_row = z_w_base + fy;
        for (int fx = 0; fx < {kw}; ++fx) {{
          float weight = args.weights.Read(w_row, local, fx / 4, c)[fx % 4];
          for (int lane = 0; lane < 4; ++lane) {{
            int ox = 4 * slice + lane;
            if (ox >= {ow}) continue;
            int ix = ox * {sw} + fx * {dw} - {pl};
            if (ix < 0 || ix >= {iw}) continue;
            float source_value = args.src.Read(src_row, channel, ix / 4, b)[ix % 4];
            result[lane] += source_value * weight;
          }}
        }}
      }}
    }}
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
        )
    };
    if let Some(bias) = bias {
        builder.named_shader(
            [(c"src", input), (c"weights", weights), (c"bias", bias)],
            output_shape,
            &code,
        )
    } else {
        builder.named_shader(
            [(c"src", input), (c"weights", weights)],
            output_shape,
            &code,
        )
    }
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
