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

struct Conv3dProgram {
    code: String,
    output_shape: [i32; 4],
    workgroup: Option<([i32; 3], [u32; 3])>,
}

#[allow(clippy::too_many_arguments)]
fn build_conv3d_half_program(
    supports_subgroup: bool,
    supports_tensor_ops: bool,
    batch: i32,
    ic: i32,
    bias_dtype: Option<onnx_runtime_ir::DataType>,
    weight_dtype: onnx_runtime_ir::DataType,
    in_dhw: [i32; 3],
    k_dhw: [i32; 3],
    out_dhw: [i32; 3],
    strides: [i32; 3],
    dilations: [i32; 3],
    pads: [i32; 3],
    oc: i32,
) -> Conv3dProgram {
    use onnx_runtime_ir::DataType;
    let [id, ih, iw] = in_dhw;
    let [kd, kh, kw] = k_dhw;
    let [od, oh, ow] = out_dhw;
    let [sd, sh, sw] = strides;
    let [dd, dh, dw] = dilations;
    let [pd, pt, pl] = pads;
    let output_shape = [batch, oc, od * oh, ow];
    let kd_kh = kd * kh;
    let widen = |expr: &str, dtype: DataType| -> String {
        match dtype {
            DataType::BFloat16 => format!("as_type<float>(uint({expr}) << 16u)"),
            DataType::Float16 => format!("float(as_type<half>({expr}))"),
            _ => unreachable!("validated half dtype"),
        }
    };
    let w_load_fx = widen("w_ptr[w_base + fx]", weight_dtype);
    let bias_epilogue = match bias_dtype {
        Some(DataType::Float32) => "args.bias.Read(0, out_oc, 0, 0).x".to_string(),
        Some(dt @ (DataType::BFloat16 | DataType::Float16)) => widen(
            "reinterpret_cast<device const ushort*>(args.bias.GetHandle())[out_oc]",
            dt,
        ),
        _ => "0.0f".to_string(),
    };

    // Keep horizontally padded Conv2d/3d (e.g. VAE upsample layers with
    // `pads=[1,1,1,1]`) on the tiled `simdgroup` MMA fast path whenever `sw==1`,
    // `dw==1`, and `kw <= 12` (fits `InRow[32][44]`). Falling back to the
    // 6-nested-loop scalar shader for padded layers caused >1.3 s single-dispatch
    // Metal GPU lockups that froze macOS WindowServer for ~84 frames at a time.
    // The `i32::MAX - 32` / `i32::MAX - 31` bounds prevent signed 32-bit overflow
    // in `(ow + 31) / 32` and the shader's `s_first` floor-division on extreme pads.
    let last_h_tap = (ow as i64 - 1)
        .checked_mul(sw as i64)
        .and_then(|a| a.checked_add((kw as i64 - 1).checked_mul(dw as i64)?))
        .and_then(|a| a.checked_sub(pl as i64));
    let no_horizontal_pad = pl == 0 && last_h_tap.is_some_and(|t| t >= 0 && t < iw as i64);
    let can_use_subgroup_tile = supports_subgroup
        && sw == 1
        && dw == 1
        && (1..=12).contains(&kw)
        && (0..=i32::MAX - 32).contains(&pl)
        && ow <= i32::MAX - 31;
    if !can_use_subgroup_tile {
        let bias_scalar = match bias_dtype {
            Some(DataType::Float32) => "args.bias.Read(0, c, 0, 0).x".to_string(),
            Some(dt @ (DataType::BFloat16 | DataType::Float16)) => widen(
                "reinterpret_cast<device const ushort*>(args.bias.GetHandle())[c]",
                dt,
            ),
            _ => "0.0f".to_string(),
        };
        let code = format!(
            r#"{START}
  int od_idx = y / {oh};
  int oy = y % {oh};
  device const ushort* w_ptr = reinterpret_cast<device const ushort*>(args.weights.GetHandle());
  float b_val = {bias_scalar};
  for (int lane = 0; lane < 4; ++lane) {{
    int ox = slice * 4 + lane;
    if (ox >= {ow}) continue;
    float sum = b_val;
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
        for (int ic_w = 0; ic_w < {ic}; ++ic_w) {{
          int w_base = ((c * {ic} + ic_w) * {kd_kh} + w_row) * {kw};
          for (int fx = 0; fx < {kw}; ++fx) {{
            int ix = ox * {sw} + fx * {dw} - {pl};
            if (ix < 0 || ix >= {iw}) continue;
            float src_val = args.src.Read(src_row, ic_w, ix / 4, b)[ix % 4];
            float w_val = {w_load_fx};
            sum += src_val * w_val;
          }}
        }}
      }}
    }}
    result[lane] = sum;
  }}
  args.output.Write(result, y, c, slice, b);
}}
"#
        );
        return Conv3dProgram {
            code,
            output_shape,
            workgroup: None,
        };
    }

    // When width <= 16, height is even, and all vertical taps are strictly in
    // bounds (so neither paired row can multiply a padded 0.0f by an Inf weight),
    // pack two output rows into one 32-pixel simdgroup tile to halve DRAM weight traffic.
    let last_v_tap = (oh as i64 - 1)
        .checked_mul(sh as i64)
        .and_then(|a| a.checked_add((kh as i64 - 1).checked_mul(dh as i64)?));
    let no_vertical_pad = pt == 0 && last_v_tap.is_some_and(|t| t < ih as i64);
    let pair_rows =
        no_horizontal_pad && no_vertical_pad && ow <= 16 && oh % 2 == 0 && (16 + kw - 1) <= 23;
    let x_tiles = if pair_rows { 1 } else { (ow + 31) / 32 };
    let y_tiles_per_d = if pair_rows { oh / 2 } else { oh };
    let y_per_batch = od * y_tiles_per_d * x_tiles;
    let y_groups = batch * y_per_batch;
    let z_groups = (oc + 31) / 32;
    // Always initialize the full simdgroup_load column span (16 + kw - 1 per
    // row in pair_rows mode, 32 + kw - 1 in single-row mode) so out-of-bounds
    // columns are explicitly zeroed and never read uninitialized SRAM.
    let tile_in_row_w = if pair_rows { 16 + kw - 1 } else { 32 + kw - 1 };
    let valid_in_row_w = if pair_rows { ow + kw - 1 } else { 32 + kw - 1 };
    let row_stride = 48; // bank-conflict-free >= 24 + 23
    let src_slices = (iw + 3) / 4;
    // When Metal 3.1+/4.0 is available (`supports_tensor_ops`), `kw <= 3`, and
    // weights are BFloat16 (same 8-bit exponent range as FP32, so narrowing
    // FP32 activations to `bfloat` never overflows finite values like `70000.0`
    // to `inf`), stage activations and all `kw` horizontal weight taps directly
    // in `bfloat` SRAM (`Ws[kw][32][36]`), eliminating 5 of 6 barriers per
    // `ic0` step and executing mixed-precision `simdgroup_bfloat8x8` ->
    // `simdgroup_float8x8` FMAs at 2x throughput. Keep FP32 activations for
    // Float16 weights to preserve full FP32 dynamic range.
    let use_native_half_mma = supports_tensor_ops && kw <= 3 && weight_dtype == DataType::BFloat16;
    let (sram_ty, mma_ty, zero_sram, cast_in, w_load_sram) = if use_native_half_mma {
        (
            "bfloat",
            "simdgroup_bfloat8x8",
            "bfloat(0.0bf)",
            "bfloat",
            "as_type<bfloat>(w_ptr[w_base + fx])",
        )
    } else {
        (
            "float",
            "simdgroup_float8x8",
            "0.0f",
            "float",
            w_load_fx.as_str(),
        )
    };
    // Padded-border IEEE-754 repair: zero-clamped `InRow` staging lets the fast
    // MMA loop run unbranched, but a padded border tap can multiply `0.0 * Inf`
    // (-> NaN) or overflow intermediate BF16/pre-bias terms (-> ±Inf) where the
    // exact masked FP32 scalar accumulation stays finite. Guard with `!isfinite`
    // (not just `isnan`) so finite normal borders incur only one cheap register
    // test while non-finite border lanes recompute the exact masked FP32 sum.
    let border_repair = |vec_name: &str, base_col: &str| -> String {
        if no_horizontal_pad {
            String::new()
        } else {
            format!(
                r#"
      for (int ln = 0; ln < 4; ++ln) {{
        int ox = ({base_col}) + ln;
        if (ox < {ow} && (ox < {pl} || ox + {kw} - 1 - {pl} >= {iw}) && !isfinite({vec_name}[ln])) {{
          float rsum = b_val;
          for (int fz = 0; fz < {kd}; ++fz) {{
            int iz = od_idx * {sd} + fz * {dd} - {pd};
            if (iz < 0 || iz >= {id}) continue;
            for (int fy = 0; fy < {kh}; ++fy) {{
              int iy = oy * {sh} + fy * {dh} - {pt};
              if (iy < 0 || iy >= {ih}) continue;
              int src_row = iz * {ih} + iy;
              int w_row = fz * {kh} + fy;
              for (int ic_w = 0; ic_w < {ic}; ++ic_w) {{
                int w_base = ((out_oc * {ic} + ic_w) * {kd_kh} + w_row) * {kw};
                for (int fx = 0; fx < {kw}; ++fx) {{
                  int ix = ox + fx - {pl};
                  if (ix < 0 || ix >= {iw}) continue;
                  rsum += args.src.Read(src_row, ic_w, ix / 4, b)[ix % 4] * ({w_load_fx});
                }}
              }}
            }}
          }}
          {vec_name}[ln] = rsum;
        }}
      }}"#
            )
        }
    };
    let repair_v0 = border_repair("v0", "ox0 + p0");
    let repair_v1 = border_repair("v1", "ox0 + p0 + 4");

    let code = if use_native_half_mma && !pair_rows {
        format!(
            r#"
MAIN_FUNCTION($0) {{
  int tid = ucl::GetLocalId<0>();
  int sg = tid >> 5;
  int lane = tid & 31;
  int group_y = ucl::GetGroupId<1>();
  int b = group_y / {y_per_batch};
  int local_y = group_y % {y_per_batch};
  int y = local_y / {x_tiles};
  int x_tile = local_y % {x_tiles};
  int ox0 = x_tile * 32;
  int ix_start = ox0 - {pl};
  int s_first = (ix_start >= 0) ? (ix_start / 4) : -(((-ix_start) + 3) / 4);
  int oc0 = ucl::GetGroupId<2>() * 32;
  int od_idx = y / {oh};
  int oy = y % {oh};
  device const ushort* w_ptr = reinterpret_cast<device const ushort*>(args.weights.GetHandle());

  simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c2 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c3 = simdgroup_float8x8(0.0f);
  threadgroup {sram_ty} InRow[32][44];
  threadgroup {sram_ty} Ws[{kw}][32][36];
  threadgroup float OutTile[32][36];

  int ch_local = tid >> 2;
  int sub = tid & 3;
  int oc_idx = oc0 + ch_local;
  bool oc_valid = oc_idx < {oc};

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
      for (int ic0 = 0; ic0 < {ic}; ic0 += 32) {{
        int ic_load = ic0 + ch_local;
        bool ch_valid = ic_load < {ic};
        #pragma unroll
        for (int s_step = 0; s_step < 3; ++s_step) {{
          int sl = s_first + sub + s_step * 4;
          float4 v = (ch_valid && sl >= 0 && sl < {src_slices})
              ? args.src.Read(src_row, ic_load, sl, b)
              : float4(0.0f);
          int ix0 = sl * 4;
          int p0 = ix0 - ix_start;
          if (p0 >= 0 && p0 < {tile_in_row_w}) InRow[ch_local][p0] = (ix0 >= 0 && ix0 < {iw}) ? {cast_in}(v.x) : {zero_sram};
          if (p0 + 1 >= 0 && p0 + 1 < {tile_in_row_w}) InRow[ch_local][p0 + 1] = (ix0 + 1 >= 0 && ix0 + 1 < {iw}) ? {cast_in}(v.y) : {zero_sram};
          if (p0 + 2 >= 0 && p0 + 2 < {tile_in_row_w}) InRow[ch_local][p0 + 2] = (ix0 + 2 >= 0 && ix0 + 2 < {iw}) ? {cast_in}(v.z) : {zero_sram};
          if (p0 + 3 >= 0 && p0 + 3 < {tile_in_row_w}) InRow[ch_local][p0 + 3] = (ix0 + 3 >= 0 && ix0 + 3 < {iw}) ? {cast_in}(v.w) : {zero_sram};
        }}
        int ic_w = ic0 + lane;
        bool ic_valid = ic_w < {ic};
        #pragma unroll
        for (int r = 0; r < 8; ++r) {{
          int oc_r = oc0 + sg * 8 + r;
          if (oc_r < {oc} && ic_valid) {{
            int w_base = ((oc_r * {ic} + ic_w) * {kd_kh} + w_row) * {kw};
            #pragma unroll
            for (int fx = 0; fx < {kw}; ++fx) {{
              Ws[fx][sg * 8 + r][lane] = {w_load_sram};
            }}
          }} else {{
            #pragma unroll
            for (int fx = 0; fx < {kw}; ++fx) {{
              Ws[fx][sg * 8 + r][lane] = {zero_sram};
            }}
          }}
        }}
        ucl::SyncThreads<WorkGroup, Local>();
        #pragma unroll
        for (int fx = 0; fx < {kw}; ++fx) {{
          #pragma unroll
          for (int kk = 0; kk < 32; kk += 8) {{
            {mma_ty} w_mat, x0, x1, x2, x3;
            simdgroup_load(w_mat, &Ws[fx][sg * 8][kk], 36);
            simdgroup_load(x0, &InRow[kk][fx + 0], 44);
            simdgroup_load(x1, &InRow[kk][fx + 8], 44);
            simdgroup_load(x2, &InRow[kk][fx + 16], 44);
            simdgroup_load(x3, &InRow[kk][fx + 24], 44);
            simdgroup_multiply_accumulate(c0, w_mat, x0, c0);
            simdgroup_multiply_accumulate(c1, w_mat, x1, c1);
            simdgroup_multiply_accumulate(c2, w_mat, x2, c2);
            simdgroup_multiply_accumulate(c3, w_mat, x3, c3);
          }}
        }}
        ucl::SyncThreads<WorkGroup, Local>();
      }}
    }}
  }}

  simdgroup_store(c0, &OutTile[sg * 8][0], 36);
  simdgroup_store(c1, &OutTile[sg * 8][8], 36);
  simdgroup_store(c2, &OutTile[sg * 8][16], 36);
  simdgroup_store(c3, &OutTile[sg * 8][24], 36);
  ucl::SyncThreads<WorkGroup, Local>();

  int out_oc = oc_idx;
  if (oc_valid) {{
    float b_val = {bias_epilogue};
    int s0 = (ox0 >> 2) + sub * 2;
    int p0 = sub * 8;
    if (s0 < args.output.Slices()) {{
      float4 v0 = float4(OutTile[ch_local][p0], OutTile[ch_local][p0 + 1], OutTile[ch_local][p0 + 2], OutTile[ch_local][p0 + 3]) + b_val;{repair_v0}
      args.output.Write(v0, y, out_oc, s0, b);
    }}
    if (s0 + 1 < args.output.Slices()) {{
      float4 v1 = float4(OutTile[ch_local][p0 + 4], OutTile[ch_local][p0 + 5], OutTile[ch_local][p0 + 6], OutTile[ch_local][p0 + 7]) + b_val;{repair_v1}
      args.output.Write(v1, y, out_oc, s0 + 1, b);
    }}
  }}
}}
"#
        )
    } else if pair_rows {
        format!(
            r#"
MAIN_FUNCTION($0) {{
  int tid = ucl::GetLocalId<0>();
  int sg = tid >> 5;
  int lane = tid & 31;
  int group_y = ucl::GetGroupId<1>();
  int b = group_y / {y_per_batch};
  int local_y = group_y % {y_per_batch};
  int od_idx = local_y / {y_tiles_per_d};
  int oy0 = (local_y % {y_tiles_per_d}) * 2;
  int oc0 = ucl::GetGroupId<2>() * 32;
  device const ushort* w_ptr = reinterpret_cast<device const ushort*>(args.weights.GetHandle());

  simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c2 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c3 = simdgroup_float8x8(0.0f);
  threadgroup float InRow[32][48];
  threadgroup float Ws[32][36];

  int ch_local = tid >> 2;
  int sub = tid & 3;
  int oc_idx = oc0 + ch_local;
  bool oc_valid = oc_idx < {oc};

  for (int fz = 0; fz < {kd}; ++fz) {{
    int iz = od_idx * {sd} + fz * {dd} - {pd};
    if (iz < 0 || iz >= {id}) continue;
    int z_src_base = iz * {ih};
    int z_w_base = fz * {kh};
    for (int fy = 0; fy < {kh}; ++fy) {{
      int iy0 = oy0 * {sh} + fy * {dh} - {pt};
      int iy1 = (oy0 + 1) * {sh} + fy * {dh} - {pt};
      bool y0_valid = iy0 >= 0 && iy0 < {ih};
      bool y1_valid = iy1 >= 0 && iy1 < {ih};
      if (!y0_valid && !y1_valid) continue;
      int src_row0 = z_src_base + iy0;
      int src_row1 = z_src_base + iy1;
      int w_row = z_w_base + fy;
      for (int ic0 = 0; ic0 < {ic}; ic0 += 32) {{
        int ic_load = ic0 + ch_local;
        bool ch_valid = ic_load < {ic};
        // Row 0 -> InRow[ch][0..23], Row 1 -> InRow[ch][24..47]
        // Initialize every column in [0, tile_in_row_w) so simdgroup_load never
        // reads uninitialized threadgroup memory even when ow < 16.
        #pragma unroll
        for (int s_step = 0; s_step < 2; ++s_step) {{
          int sl = sub + s_step * 4;
          int p0 = sl * 4;
          float4 v0 = (ch_valid && y0_valid && sl < {src_slices})
              ? args.src.Read(src_row0, ic_load, sl, b)
              : float4(0.0f);
          float4 v1 = (ch_valid && y1_valid && sl < {src_slices})
              ? args.src.Read(src_row1, ic_load, sl, b)
              : float4(0.0f);
          if (p0 < {tile_in_row_w}) {{
            bool ok = p0 < {valid_in_row_w} && p0 < {iw};
            InRow[ch_local][p0] = ok ? v0.x : 0.0f;
            InRow[ch_local][24 + p0] = ok ? v1.x : 0.0f;
          }}
          if (p0 + 1 < {tile_in_row_w}) {{
            bool ok = p0 + 1 < {valid_in_row_w} && p0 + 1 < {iw};
            InRow[ch_local][p0 + 1] = ok ? v0.y : 0.0f;
            InRow[ch_local][24 + p0 + 1] = ok ? v1.y : 0.0f;
          }}
          if (p0 + 2 < {tile_in_row_w}) {{
            bool ok = p0 + 2 < {valid_in_row_w} && p0 + 2 < {iw};
            InRow[ch_local][p0 + 2] = ok ? v0.z : 0.0f;
            InRow[ch_local][24 + p0 + 2] = ok ? v1.z : 0.0f;
          }}
          if (p0 + 3 < {tile_in_row_w}) {{
            bool ok = p0 + 3 < {valid_in_row_w} && p0 + 3 < {iw};
            InRow[ch_local][p0 + 3] = ok ? v0.w : 0.0f;
            InRow[ch_local][24 + p0 + 3] = ok ? v1.w : 0.0f;
          }}
        }}
        int ic_w = ic0 + lane;
        bool ic_valid = ic_w < {ic};
        float w_reg[8][{kw}];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {{
          int oc_r = oc0 + sg * 8 + r;
          if (oc_r < {oc} && ic_valid) {{
            int w_base = ((oc_r * {ic} + ic_w) * {kd_kh} + w_row) * {kw};
            #pragma unroll
            for (int fx = 0; fx < {kw}; ++fx) {{
              w_reg[r][fx] = {w_load_fx};
            }}
          }} else {{
            #pragma unroll
            for (int fx = 0; fx < {kw}; ++fx) {{
              w_reg[r][fx] = 0.0f;
            }}
          }}
        }}
        #pragma unroll
        for (int fx = 0; fx < {kw}; ++fx) {{
          #pragma unroll
          for (int r = 0; r < 8; ++r) {{
            Ws[sg * 8 + r][lane] = w_reg[r][fx];
          }}
          ucl::SyncThreads<WorkGroup, Local>();
          #pragma unroll
          for (int kk = 0; kk < 32; kk += 8) {{
            simdgroup_float8x8 w_mat, x0, x1, x2, x3;
            simdgroup_load(w_mat, &Ws[sg * 8][kk], 36);
            simdgroup_load(x0, &InRow[kk][fx + 0], {row_stride});
            simdgroup_load(x1, &InRow[kk][fx + 8], {row_stride});
            simdgroup_load(x2, &InRow[kk][24 + fx + 0], {row_stride});
            simdgroup_load(x3, &InRow[kk][24 + fx + 8], {row_stride});
            simdgroup_multiply_accumulate(c0, w_mat, x0, c0);
            simdgroup_multiply_accumulate(c1, w_mat, x1, c1);
            simdgroup_multiply_accumulate(c2, w_mat, x2, c2);
            simdgroup_multiply_accumulate(c3, w_mat, x3, c3);
          }}
          ucl::SyncThreads<WorkGroup, Local>();
        }}
      }}
    }}
  }}

  simdgroup_store(c0, &Ws[sg * 8][0], 36);
  simdgroup_store(c1, &Ws[sg * 8][8], 36);
  simdgroup_store(c2, &Ws[sg * 8][16], 36);
  simdgroup_store(c3, &Ws[sg * 8][24], 36);
  ucl::SyncThreads<WorkGroup, Local>();

  int out_oc = oc_idx;
  if (oc_valid) {{
    float b_val = {bias_epilogue};
    int y0_out = od_idx * {oh} + oy0;
    int y1_out = y0_out + 1;
    if (sub < args.output.Slices()) {{
      int p0 = sub * 4;
      float4 v0 = float4(Ws[ch_local][p0], Ws[ch_local][p0 + 1], Ws[ch_local][p0 + 2], Ws[ch_local][p0 + 3]) + b_val;
      args.output.Write(v0, y0_out, out_oc, sub, b);
      float4 v1 = float4(Ws[ch_local][16 + p0], Ws[ch_local][16 + p0 + 1], Ws[ch_local][16 + p0 + 2], Ws[ch_local][16 + p0 + 3]) + b_val;
      args.output.Write(v1, y1_out, out_oc, sub, b);
    }}
  }}
}}
"#
        )
    } else {
        format!(
            r#"
MAIN_FUNCTION($0) {{
  int tid = ucl::GetLocalId<0>();
  int sg = tid >> 5;
  int lane = tid & 31;
  int group_y = ucl::GetGroupId<1>();
  int b = group_y / {y_per_batch};
  int local_y = group_y % {y_per_batch};
  int y = local_y / {x_tiles};
  int x_tile = local_y % {x_tiles};
  int ox0 = x_tile * 32;
  int ix_start = ox0 - {pl};
  int s_first = (ix_start >= 0) ? (ix_start / 4) : -(((-ix_start) + 3) / 4);
  int oc0 = ucl::GetGroupId<2>() * 32;
  int od_idx = y / {oh};
  int oy = y % {oh};
  device const ushort* w_ptr = reinterpret_cast<device const ushort*>(args.weights.GetHandle());

  simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c2 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c3 = simdgroup_float8x8(0.0f);
  threadgroup float InRow[32][44];
  threadgroup float Ws[32][36];

  int ch_local = tid >> 2;
  int sub = tid & 3;
  int oc_idx = oc0 + ch_local;
  bool oc_valid = oc_idx < {oc};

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
      for (int ic0 = 0; ic0 < {ic}; ic0 += 32) {{
        int ic_load = ic0 + ch_local;
        bool ch_valid = ic_load < {ic};
        #pragma unroll
        for (int s_step = 0; s_step < 3; ++s_step) {{
          int sl = s_first + sub + s_step * 4;
          float4 v = (ch_valid && sl >= 0 && sl < {src_slices})
              ? args.src.Read(src_row, ic_load, sl, b)
              : float4(0.0f);
          int ix0 = sl * 4;
          int p0 = ix0 - ix_start;
          if (p0 >= 0 && p0 < {tile_in_row_w}) InRow[ch_local][p0] = (ix0 >= 0 && ix0 < {iw}) ? v.x : 0.0f;
          if (p0 + 1 >= 0 && p0 + 1 < {tile_in_row_w}) InRow[ch_local][p0 + 1] = (ix0 + 1 >= 0 && ix0 + 1 < {iw}) ? v.y : 0.0f;
          if (p0 + 2 >= 0 && p0 + 2 < {tile_in_row_w}) InRow[ch_local][p0 + 2] = (ix0 + 2 >= 0 && ix0 + 2 < {iw}) ? v.z : 0.0f;
          if (p0 + 3 >= 0 && p0 + 3 < {tile_in_row_w}) InRow[ch_local][p0 + 3] = (ix0 + 3 >= 0 && ix0 + 3 < {iw}) ? v.w : 0.0f;
        }}
        int ic_w = ic0 + lane;
        bool ic_valid = ic_w < {ic};
        float w_reg[8][{kw}];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {{
          int oc_r = oc0 + sg * 8 + r;
          if (oc_r < {oc} && ic_valid) {{
            int w_base = ((oc_r * {ic} + ic_w) * {kd_kh} + w_row) * {kw};
            #pragma unroll
            for (int fx = 0; fx < {kw}; ++fx) {{
              w_reg[r][fx] = {w_load_fx};
            }}
          }} else {{
            #pragma unroll
            for (int fx = 0; fx < {kw}; ++fx) {{
              w_reg[r][fx] = 0.0f;
            }}
          }}
        }}
        #pragma unroll
        for (int fx = 0; fx < {kw}; ++fx) {{
          #pragma unroll
          for (int r = 0; r < 8; ++r) {{
            Ws[sg * 8 + r][lane] = w_reg[r][fx];
          }}
          ucl::SyncThreads<WorkGroup, Local>();
          #pragma unroll
          for (int kk = 0; kk < 32; kk += 8) {{
            simdgroup_float8x8 w_mat, x0, x1, x2, x3;
            simdgroup_load(w_mat, &Ws[sg * 8][kk], 36);
            simdgroup_load(x0, &InRow[kk][fx + 0], 44);
            simdgroup_load(x1, &InRow[kk][fx + 8], 44);
            simdgroup_load(x2, &InRow[kk][fx + 16], 44);
            simdgroup_load(x3, &InRow[kk][fx + 24], 44);
            simdgroup_multiply_accumulate(c0, w_mat, x0, c0);
            simdgroup_multiply_accumulate(c1, w_mat, x1, c1);
            simdgroup_multiply_accumulate(c2, w_mat, x2, c2);
            simdgroup_multiply_accumulate(c3, w_mat, x3, c3);
          }}
          ucl::SyncThreads<WorkGroup, Local>();
        }}
      }}
    }}
  }}

  simdgroup_store(c0, &Ws[sg * 8][0], 36);
  simdgroup_store(c1, &Ws[sg * 8][8], 36);
  simdgroup_store(c2, &Ws[sg * 8][16], 36);
  simdgroup_store(c3, &Ws[sg * 8][24], 36);
  ucl::SyncThreads<WorkGroup, Local>();

  int out_oc = oc_idx;
  if (oc_valid) {{
    float b_val = {bias_epilogue};
    int s0 = (ox0 >> 2) + sub * 2;
    int p0 = sub * 8;
    if (s0 < args.output.Slices()) {{
      float4 v0 = float4(Ws[ch_local][p0], Ws[ch_local][p0 + 1], Ws[ch_local][p0 + 2], Ws[ch_local][p0 + 3]) + b_val;{repair_v0}
      args.output.Write(v0, y, out_oc, s0, b);
    }}
    if (s0 + 1 < args.output.Slices()) {{
      float4 v1 = float4(Ws[ch_local][p0 + 4], Ws[ch_local][p0 + 5], Ws[ch_local][p0 + 6], Ws[ch_local][p0 + 7]) + b_val;{repair_v1}
      args.output.Write(v1, y, out_oc, s0 + 1, b);
    }}
  }}
}}
"#
        )
    };
    Conv3dProgram {
        code,
        output_shape,
        workgroup: Some(([128, y_groups, z_groups], [128, 1, 1])),
    }
}

/// Fused 3D convolution (+ optional bias) operating directly on contiguous
/// `[B, C, D, H, W]` tensors viewed as 4D `[B, C, D * H, W]` buffers with zero copy.
/// Direct zero-copy half-precision (BF16/FP16) 3D convolution reading flat
/// row-major packed weights from a `[1, 1, 1, numel/2]` I32 port (no FP32
/// weight copy or C-padding repack). Uses tiled `simdgroup_float8x8` when all
/// horizontal taps are strictly in-bounds (preserving IEEE-754 `0 * Inf`
/// semantics on padded borders via a masked scalar fallback).
#[allow(clippy::too_many_arguments)]
pub(super) fn convolution_3d_half(
    builder: &mut Builder<'_>,
    input: Value,
    weights: Value,
    bias: Option<(Value, onnx_runtime_ir::DataType)>,
    weight_dtype: onnx_runtime_ir::DataType,
    in_dhw: [i32; 3],
    k_dhw: [i32; 3],
    out_dhw: [i32; 3],
    strides: [i32; 3],
    dilations: [i32; 3],
    pads: [i32; 3],
    oc: i32,
) -> Result<Value> {
    let [batch, ic, _, _] = input.shape();
    let program = build_conv3d_half_program(
        builder.supports_subgroup(),
        builder.supports_tensor_ops(),
        batch,
        ic,
        bias.map(|(_, dt)| dt),
        weight_dtype,
        in_dhw,
        k_dhw,
        out_dhw,
        strides,
        dilations,
        pads,
        oc,
    );
    match (program.workgroup, bias) {
        (Some((grid, group)), Some((bias_val, _))) => builder.named_shader_workgroup(
            [(c"src", input), (c"weights", weights), (c"bias", bias_val)],
            program.output_shape,
            grid,
            group,
            &program.code,
        ),
        (Some((grid, group)), None) => builder.named_shader_workgroup(
            [(c"src", input), (c"weights", weights)],
            program.output_shape,
            grid,
            group,
            &program.code,
        ),
        (None, Some((bias_val, _))) => builder.named_shader(
            [(c"src", input), (c"weights", weights), (c"bias", bias_val)],
            program.output_shape,
            &program.code,
        ),
        (None, None) => builder.named_shader(
            [(c"src", input), (c"weights", weights)],
            program.output_shape,
            &program.code,
        ),
    }
}

/// Whole-graph entry point sharing the exact same verified half-precision 3D
/// convolution shader (`simdgroup_bfloat8x8` MMA / `simdgroup_float8x8` /
/// masked scalar fallback) without duplicating shader source.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_conv3d_half(
    builder: &mut crate::drift::builder::Builder,
    supports_subgroup: bool,
    input: &crate::drift::builder::Value,
    weights: &crate::drift::builder::Value,
    bias: Option<(&crate::drift::builder::Value, onnx_runtime_ir::DataType)>,
    weight_dtype: onnx_runtime_ir::DataType,
    in_dhw: [i32; 3],
    k_dhw: [i32; 3],
    out_dhw: [i32; 3],
    strides: [i32; 3],
    dilations: [i32; 3],
    pads: [i32; 3],
    oc: i32,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let [batch, ic, _, _] = input.shape();
    let supports_tensor_ops = builder.supports_tensor_ops()?;
    let program = build_conv3d_half_program(
        supports_subgroup,
        supports_tensor_ops,
        batch,
        ic,
        bias.map(|(_, dt)| dt),
        weight_dtype,
        in_dhw,
        k_dhw,
        out_dhw,
        strides,
        dilations,
        pads,
        oc,
    );
    let out_desc = Tensor::new(program.output_shape, Scalar::F32)?;
    let (grid, group) = match program.workgroup {
        Some((g, wg)) => (Some([g[0] as u32, g[1] as u32, g[2] as u32]), Some(wg)),
        None => (None, None),
    };
    let mut sh_ins: Vec<(&std::ffi::CStr, &crate::drift::builder::Value)> =
        vec![(c"src", input), (c"weights", weights)];
    if let Some((b, _)) = bias {
        sh_ins.push((c"bias", b));
    }
    // SAFETY: coordinates and packed weight/bias indices are validated against
    // exact `[batch, ic, id*ih, iw]`, `[oc, ic, kd, kh, kw]`, and `[batch, oc, od*oh, ow]` extents.
    let res = unsafe {
        builder.shader(
            &program.code,
            &sh_ins,
            &[(c"output", out_desc)],
            grid,
            group,
        )
    }?;
    Ok(res[0].clone())
}

#[allow(clippy::too_many_arguments)]
fn build_conv3d_fp32_program(
    supports_subgroup: bool,
    batch: i32,
    ic: i32,
    oc: i32,
    ic_g: i32,
    has_bias: bool,
    in_dhw: [i32; 3],
    k_dhw: [i32; 3],
    out_dhw: [i32; 3],
    strides: [i32; 3],
    dilations: [i32; 3],
    pads: [i32; 3],
    groups: i32,
) -> Conv3dProgram {
    let [id, ih, iw] = in_dhw;
    let [kd, kh, kw] = k_dhw;
    let [od, oh, ow] = out_dhw;
    let [sd, sh, sw] = strides;
    let [dd, dh, dw] = dilations;
    let [pd, pt, pl] = pads;
    let oc_g = oc / groups;
    let output_shape = [batch, oc, od * oh, ow];

    // Tiled Apple Silicon `simdgroup_float8x8` implicit-GEMM 3D convolution
    // for strictly interior (no horizontal padding) shapes so Inf/NaN weights
    // on skipped border taps never multiply by 0.0f.
    if supports_subgroup
        && batch == 1
        && groups == 1
        && sw == 1
        && dw == 1
        && (1..=8).contains(&kw)
        && pl == 0
        && (ow - 1) + (kw - 1) < iw
        && oc >= 8
        && ow >= 8
        && let Some(x_tiles) = ow.checked_add(31).map(|v| v / 32)
        && let Some(y_groups) = od.checked_mul(oh).and_then(|v| v.checked_mul(x_tiles))
        && let Some(z_groups) = oc.checked_add(31).map(|v| v / 32)
    {
        let in_row_w = 32 + kw - 1;
        let src_slices = (iw + 3) / 4;
        let bias_epilogue = if has_bias {
            "args.bias.Read(0, out_oc, 0, 0).x"
        } else {
            "0.0f"
        };
        let code = format!(
            r#"
MAIN_FUNCTION($0) {{
  int tid = ucl::GetLocalId<0>();
  int sg = tid >> 5;
  int group_y = ucl::GetGroupId<1>();
  int y = group_y / {x_tiles};
  int x_tile = group_y % {x_tiles};
  int ox0 = x_tile * 32;
  int oc0 = ucl::GetGroupId<2>() * 32;
  int od_idx = y / {oh};
  int oy = y % {oh};
  int ix_start = ox0 - {pl};
  int s_first = ix_start >= 0 ? (ix_start >> 2) : -(((-ix_start) + 3) >> 2);

  simdgroup_float8x8 c0 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c1 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c2 = simdgroup_float8x8(0.0f);
  simdgroup_float8x8 c3 = simdgroup_float8x8(0.0f);
  threadgroup float InRow[32][44];
  threadgroup float Ws[32][36];

  int ch_local = tid >> 2;
  int sub = tid & 3;
  int oc_idx = oc0 + ch_local;
  bool oc_valid = oc_idx < {oc};
  int k_base = sub * 8;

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
      for (int ic0 = 0; ic0 < {ic}; ic0 += 32) {{
        int ic_load = ic0 + ch_local;
        bool ch_valid = ic_load < {ic};
        #pragma unroll
        for (int s_step = 0; s_step < 3; ++s_step) {{
          int sl = s_first + sub + s_step * 4;
          float4 v = (ch_valid && sl >= 0 && sl < {src_slices})
              ? args.src.Read(src_row, ic_load, sl)
              : float4(0.0f);
          int ix0 = sl * 4;
          int p0 = ix0 - ix_start;
          if (p0 >= 0 && p0 < {in_row_w}) InRow[ch_local][p0] = (ix0 >= 0 && ix0 < {iw}) ? v.x : 0.0f;
          if (p0 + 1 >= 0 && p0 + 1 < {in_row_w}) InRow[ch_local][p0 + 1] = (ix0 + 1 >= 0 && ix0 + 1 < {iw}) ? v.y : 0.0f;
          if (p0 + 2 >= 0 && p0 + 2 < {in_row_w}) InRow[ch_local][p0 + 2] = (ix0 + 2 >= 0 && ix0 + 2 < {iw}) ? v.z : 0.0f;
          if (p0 + 3 >= 0 && p0 + 3 < {in_row_w}) InRow[ch_local][p0 + 3] = (ix0 + 3 >= 0 && ix0 + 3 < {iw}) ? v.w : 0.0f;
        }}
        for (int fx = 0; fx < {kw}; ++fx) {{
          int w_slice = fx >> 2;
          int w_lane = fx & 3;
          #pragma unroll
          for (int j = 0; j < 8; ++j) {{
            int ic_w = ic0 + k_base + j;
            Ws[ch_local][k_base + j] = (oc_valid && ic_w < {ic})
                ? args.weights.Read(w_row, ic_w, w_slice, oc_idx)[w_lane]
                : 0.0f;
          }}
          ucl::SyncThreads<WorkGroup, Local>();
          #pragma unroll
          for (int kk = 0; kk < 32; kk += 8) {{
            simdgroup_float8x8 w_mat, x0, x1, x2, x3;
            simdgroup_load(w_mat, &Ws[sg * 8][kk], 36);
            simdgroup_load(x0, &InRow[kk][fx + 0], 44);
            simdgroup_load(x1, &InRow[kk][fx + 8], 44);
            simdgroup_load(x2, &InRow[kk][fx + 16], 44);
            simdgroup_load(x3, &InRow[kk][fx + 24], 44);
            simdgroup_multiply_accumulate(c0, w_mat, x0, c0);
            simdgroup_multiply_accumulate(c1, w_mat, x1, c1);
            simdgroup_multiply_accumulate(c2, w_mat, x2, c2);
            simdgroup_multiply_accumulate(c3, w_mat, x3, c3);
          }}
          ucl::SyncThreads<WorkGroup, Local>();
        }}
      }}
    }}
  }}

  simdgroup_store(c0, &Ws[sg * 8][0], 36);
  simdgroup_store(c1, &Ws[sg * 8][8], 36);
  simdgroup_store(c2, &Ws[sg * 8][16], 36);
  simdgroup_store(c3, &Ws[sg * 8][24], 36);
  ucl::SyncThreads<WorkGroup, Local>();

  int out_oc = oc_idx;
  if (oc_valid) {{
    float b_val = {bias_epilogue};
    int s0 = (ox0 >> 2) + sub * 2;
    int p0 = sub * 8;
    if (s0 < args.output.Slices()) {{
      float4 v0 = float4(Ws[ch_local][p0], Ws[ch_local][p0 + 1], Ws[ch_local][p0 + 2], Ws[ch_local][p0 + 3]) + b_val;
      args.output.Write(v0, y, out_oc, s0);
    }}
    if (s0 + 1 < args.output.Slices()) {{
      float4 v1 = float4(Ws[ch_local][p0 + 4], Ws[ch_local][p0 + 5], Ws[ch_local][p0 + 6], Ws[ch_local][p0 + 7]) + b_val;
      args.output.Write(v1, y, out_oc, s0 + 1);
    }}
  }}
}}
"#
        );
        return Conv3dProgram {
            code,
            output_shape,
            workgroup: Some(([128, y_groups, z_groups], [128, 1, 1])),
        };
    }

    let bias_init = if has_bias {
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
    Conv3dProgram {
        code,
        output_shape,
        workgroup: None,
    }
}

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
    let [pd, pt, pl] = pads;
    let output_shape = [batch, oc, od * oh, ow];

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

    let program = build_conv3d_fp32_program(
        builder.supports_subgroup(),
        batch,
        ic,
        oc,
        ic_g,
        bias.is_some(),
        in_dhw,
        k_dhw,
        out_dhw,
        strides,
        dilations,
        pads,
        groups,
    );
    match (program.workgroup, bias) {
        (Some((grid, group)), Some(bias)) => builder.named_shader_workgroup(
            [(c"src", input), (c"weights", weights), (c"bias", bias)],
            program.output_shape,
            grid,
            group,
            &program.code,
        ),
        (Some((grid, group)), None) => builder.named_shader_workgroup(
            [(c"src", input), (c"weights", weights)],
            program.output_shape,
            grid,
            group,
            &program.code,
        ),
        (None, Some(bias)) => builder.named_shader(
            [(c"src", input), (c"weights", weights), (c"bias", bias)],
            program.output_shape,
            &program.code,
        ),
        (None, None) => builder.named_shader(
            [(c"src", input), (c"weights", weights)],
            program.output_shape,
            &program.code,
        ),
    }
}

/// Whole-graph entry point sharing the exact same verified FP32 3D convolution
/// shader (`1x1x1` GEMM / `simdgroup_float8x8` / contiguous tap / general).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_conv3d(
    builder: &mut crate::drift::builder::Builder,
    supports_subgroup: bool,
    input: &crate::drift::builder::Value,
    weights: &crate::drift::builder::Value,
    bias: Option<&crate::drift::builder::Value>,
    in_dhw: [i32; 3],
    k_dhw: [i32; 3],
    out_dhw: [i32; 3],
    strides: [i32; 3],
    dilations: [i32; 3],
    pads: [i32; 3],
    groups: i32,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Binary, Scalar, Tensor};
    let [batch, ic, _, _] = input.shape();
    let [oc, ic_g, _, _] = weights.shape();
    let [id, ih, iw] = in_dhw;
    let [kd, kh, kw] = k_dhw;
    let [od, oh, ow] = out_dhw;
    let [sd, sh, sw] = strides;
    let [pd, pt, pl] = pads;
    let output_shape = [batch, oc, od * oh, ow];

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
        let y_mat = builder.matmul(&w_mat, &x_mat)?;
        let y = builder.reshape(&y_mat, output_shape)?;
        return if let Some(bias) = bias {
            builder.binary(Binary::Add, &y, bias)
        } else {
            Ok(y)
        };
    }

    let program = build_conv3d_fp32_program(
        supports_subgroup,
        batch,
        ic,
        oc,
        ic_g,
        bias.is_some(),
        in_dhw,
        k_dhw,
        out_dhw,
        strides,
        dilations,
        pads,
        groups,
    );
    let out_desc = Tensor::new(program.output_shape, Scalar::F32)?;
    let (grid, group) = match program.workgroup {
        Some((g, wg)) => (Some([g[0] as u32, g[1] as u32, g[2] as u32]), Some(wg)),
        None => (None, None),
    };
    let mut sh_ins: Vec<(&std::ffi::CStr, &crate::drift::builder::Value)> =
        vec![(c"src", input), (c"weights", weights)];
    if let Some(b) = bias {
        sh_ins.push((c"bias", b));
    }
    // SAFETY: coordinates are validated against exact `[batch, ic, id*ih, iw]`,
    // `[oc, ic_g, kd*kh, kw]`, and `[batch, oc, od*oh, ow]` extents.
    let res = unsafe {
        builder.shader(
            &program.code,
            &sh_ins,
            &[(c"output", out_desc)],
            grid,
            group,
        )
    }?;
    Ok(res[0].clone())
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
