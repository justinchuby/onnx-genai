//! Lowering for vision operators (`GridSample`, `AffineGrid`, `Col2Im`, `im2col`, opset 29 `Resize`,
//! `DeformConv`, `RoiAlign`, `MaxRoiPool`, `NonMaxSuppression`, `DepthToSpace`, and opset 28+
//! `SpaceToDepth(mode="CRD")`).

use onnx_runtime_ir::{Attribute, DataType, ValueId};

use crate::error::Result;
use crate::ops::{DispatchOutcome, LoweringCtx};

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        // Grid & spatial transformers
        "aten.grid_sampler.default"
            | "aten.grid_sampler_2d.default"
            | "aten.grid_sampler_3d.default"
            | "aten.affine_grid_generator.default"
            // Unfold / Fold
            | "aten.col2im.default"
            | "aten.im2col.default"
            // Upsample / Resize family (default + vec + exact + antialias)
            | "aten.upsample_nearest1d.default"
            | "aten.upsample_nearest2d.default"
            | "aten.upsample_nearest3d.default"
            | "aten.upsample_nearest1d.vec"
            | "aten.upsample_nearest2d.vec"
            | "aten.upsample_nearest3d.vec"
            | "aten._upsample_nearest_exact1d.default"
            | "aten._upsample_nearest_exact2d.default"
            | "aten._upsample_nearest_exact3d.default"
            | "aten._upsample_nearest_exact1d.vec"
            | "aten._upsample_nearest_exact2d.vec"
            | "aten._upsample_nearest_exact3d.vec"
            | "aten.upsample_linear1d.default"
            | "aten.upsample_linear1d.vec"
            | "aten.upsample_bilinear2d.default"
            | "aten.upsample_bilinear2d.vec"
            | "aten._upsample_bilinear2d_aa.default"
            | "aten._upsample_bilinear2d_aa.vec"
            | "aten.upsample_bicubic2d.default"
            | "aten.upsample_bicubic2d.vec"
            | "aten._upsample_bicubic2d_aa.default"
            | "aten._upsample_bicubic2d_aa.vec"
            | "aten.upsample_trilinear3d.default"
            | "aten.upsample_trilinear3d.vec"
            // Pixel shuffle / unshuffle
            | "aten.pixel_shuffle.default"
            | "aten.pixel_unshuffle.default"
            // Torchvision ops
            | "torchvision.deform_conv2d.default"
            | "torchvision.deform_conv2d"
            | "torchvision.roi_align.default"
            | "torchvision.roi_align"
            | "torchvision.ps_roi_align.default"
            | "torchvision.ps_roi_align"
            | "torchvision.roi_pool.default"
            | "torchvision.roi_pool"
            | "torchvision.nms.default"
            | "torchvision.nms"
    )
}

pub fn try_lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Option<DispatchOutcome> {
    if !supports(target) {
        return None;
    }
    Some(lower(ctx, target).into())
}

fn lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    match target {
        "aten.grid_sampler.default"
        | "aten.grid_sampler_2d.default"
        | "aten.grid_sampler_3d.default" => lower_grid_sampler(ctx),
        "aten.affine_grid_generator.default" => lower_affine_grid_generator(ctx),
        "aten.col2im.default" => lower_col2im(ctx),
        "aten.im2col.default" => lower_im2col(ctx),
        t if t.starts_with("aten.upsample_") || t.starts_with("aten._upsample_") => {
            lower_upsample(ctx, target)
        }
        "aten.pixel_shuffle.default" => lower_pixel_shuffle(ctx),
        "aten.pixel_unshuffle.default" => lower_pixel_unshuffle(ctx),
        "torchvision.deform_conv2d.default" | "torchvision.deform_conv2d" => {
            lower_deform_conv2d(ctx)
        }
        "torchvision.roi_align.default" | "torchvision.roi_align" => lower_roi_align(ctx),
        "torchvision.ps_roi_align.default" | "torchvision.ps_roi_align" => lower_ps_roi_align(ctx),
        "torchvision.roi_pool.default" | "torchvision.roi_pool" => lower_roi_pool(ctx),
        "torchvision.nms.default" | "torchvision.nms" => lower_nms(ctx),
        _ => unreachable!(),
    }
}

fn lower_grid_sampler(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let input = ctx.tensor_arg("input", 0)?;
    let grid = ctx.tensor_arg("grid", 1)?;
    let interp_mode = ctx.int_arg("interpolation_mode", 2, Some(0))?;
    let pad_mode = ctx.int_arg("padding_mode", 3, Some(0))?;
    let align_corners = ctx.bool_arg("align_corners", 4, Some(false))?;

    // Opset 20+ GridSample mode strings: "linear", "nearest", "cubic".
    let mode_str = match interp_mode {
        0 => "linear",
        1 => "nearest",
        2 => "cubic",
        other => {
            return Err(ctx.err(format!(
                "unsupported grid_sampler interpolation_mode {other} (expected 0=bilinear/linear, 1=nearest, 2=bicubic/cubic)"
            )));
        }
    };
    let pad_str = match pad_mode {
        0 => "zeros",
        1 => "border",
        2 => "reflection",
        other => {
            return Err(ctx.err(format!(
                "unsupported grid_sampler padding_mode {other} (expected 0=zeros, 1=border, 2=reflection)"
            )));
        }
    };
    let dt = ctx.builder.dtype(input);
    let grid_cast = ctx.builder.cast(grid, dt);
    let out = ctx.builder.emit1(
        "GridSample",
        vec![Some(input), Some(grid_cast)],
        dt,
        vec![
            ("align_corners", Attribute::Int(i64::from(align_corners))),
            ("mode", Attribute::String(mode_str.as_bytes().to_vec())),
            (
                "padding_mode",
                Attribute::String(pad_str.as_bytes().to_vec()),
            ),
        ],
    );
    Ok(vec![out])
}

fn lower_affine_grid_generator(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let theta = ctx.tensor_arg("theta", 0)?;
    let size_elems = ctx.symints_arg("size", 1)?;
    let align_corners = ctx.bool_arg("align_corners", 2, Some(false))?;
    let size_t = ctx.builder.build_shape_tensor(&size_elems);
    let dt = ctx.builder.dtype(theta);
    let out = ctx.builder.emit1(
        "AffineGrid",
        vec![Some(theta), Some(size_t)],
        dt,
        vec![("align_corners", Attribute::Int(i64::from(align_corners)))],
    );
    Ok(vec![out])
}

fn expand_pair(vals: &[i64], default: i64) -> [i64; 2] {
    match vals {
        [] => [default, default],
        [a] => [*a, *a],
        [a, b, ..] => [*a, *b],
    }
}

fn lower_col2im(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let mut x = ctx.tensor_arg("self", 0)?;
    let output_size_elems = ctx.symints_arg("output_size", 1)?;
    let kernel_size = ctx
        .opt_ints_arg("kernel_size", 2)?
        .ok_or_else(|| ctx.err("col2im requires 'kernel_size'"))?;
    let dilation = ctx
        .opt_ints_arg("dilation", 3)?
        .unwrap_or_else(|| vec![1, 1]);
    let padding = ctx
        .opt_ints_arg("padding", 4)?
        .unwrap_or_else(|| vec![0, 0]);
    let stride = ctx.opt_ints_arg("stride", 5)?.unwrap_or_else(|| vec![1, 1]);

    // Handle 2-D unbatched `[C*kH*kW, L]` input by adding/removing a unit batch dimension.
    let unbatched = ctx.builder.rank(x) == Some(2);
    if unbatched {
        x = ctx.builder.unsqueeze(x, &[0]);
    }

    let k = expand_pair(&kernel_size, 1);
    let d = expand_pair(&dilation, 1);
    let p = expand_pair(&padding, 0);
    let s = expand_pair(&stride, 1);

    let image_shape = ctx.builder.build_shape_tensor(&output_size_elems);
    let block_shape = ctx.builder.const_i64_vec(&k);
    let dt = ctx.builder.dtype(x);
    let mut out = ctx.builder.emit1(
        "Col2Im",
        vec![Some(x), Some(image_shape), Some(block_shape)],
        dt,
        vec![
            ("dilations", Attribute::Ints(d.to_vec())),
            ("pads", Attribute::Ints(vec![p[0], p[1], p[0], p[1]])),
            ("strides", Attribute::Ints(s.to_vec())),
        ],
    );
    if unbatched {
        let ax0 = ctx.builder.const_i64_vec(&[0]);
        out = ctx.builder.squeeze(out, Some(ax0));
    }
    Ok(vec![out])
}

fn im2col_axis_indices(
    ctx: &mut LoweringCtx<'_, '_>,
    input_d: ValueId,
    kernel_d: i64,
    dilation_d: i64,
    padding_d: i64,
    stride_d: i64,
) -> ValueId {
    let offset = ctx
        .builder
        .const_i64((padding_d * 2) - (dilation_d * (kernel_d - 1)));
    let blocks_d = ctx.builder.add(input_d, offset);
    let zero = ctx.builder.const_i64(0);
    let stride_v = ctx.builder.const_i64(stride_d);
    let block_starts = ctx.builder.range(zero, blocks_d, stride_v);
    let block_starts_2d = ctx.builder.unsqueeze(block_starts, &[0]);

    let k_limit = ctx.builder.const_i64(kernel_d * dilation_d);
    let dil_v = ctx.builder.const_i64(dilation_d);
    let kernel_grid = ctx.builder.range(zero, k_limit, dil_v);
    let kernel_grid_2d = ctx.builder.unsqueeze(kernel_grid, &[1]);

    ctx.builder.add(block_starts_2d, kernel_grid_2d)
}

fn im2col_static_indices(
    ctx: &mut LoweringCtx<'_, '_>,
    input_d: i64,
    kernel_d: i64,
    dilation_d: i64,
    padding_d: i64,
    stride_d: i64,
) -> Option<(ValueId, i64)> {
    let blocks_d = input_d + 2 * padding_d - dilation_d * (kernel_d - 1);
    if blocks_d <= 0 || stride_d <= 0 || kernel_d <= 0 {
        return None;
    }
    let out_d = (blocks_d - 1) / stride_d + 1;
    let mut bytes = Vec::with_capacity((kernel_d * out_d) as usize * 8);
    for k in 0..kernel_d {
        let k_off = k * dilation_d;
        for b in 0..out_d {
            let idx = b * stride_d + k_off;
            bytes.extend_from_slice(&idx.to_le_bytes());
        }
    }
    let tensor = onnx_runtime_ir::TensorData::from_raw(
        DataType::Int64,
        vec![kernel_d as usize, out_d as usize],
        bytes,
    );
    Some((ctx.builder.constant_tensor(tensor), out_d))
}

fn lower_im2col(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let mut x = ctx.tensor_arg("self", 0)?;
    let kernel_size = ctx
        .opt_ints_arg("kernel_size", 1)?
        .ok_or_else(|| ctx.err("im2col requires 'kernel_size'"))?;
    let dilation = ctx
        .opt_ints_arg("dilation", 2)?
        .unwrap_or_else(|| vec![1, 1]);
    let padding = ctx
        .opt_ints_arg("padding", 3)?
        .unwrap_or_else(|| vec![0, 0]);
    let stride = ctx.opt_ints_arg("stride", 4)?.unwrap_or_else(|| vec![1, 1]);

    // Capture static spatial/channel dims before any unsqueeze so static inputs emit 4 nodes total.
    let orig_dims: Option<Vec<Option<i64>>> = ctx
        .builder
        .known_shape(x)
        .map(|s| s.iter().map(|d| d.as_static().map(|n| n as i64)).collect());
    let unbatched = ctx.builder.rank(x) == Some(3);
    if unbatched {
        x = ctx.builder.unsqueeze(x, &[0]);
    }

    let [kh, kw] = expand_pair(&kernel_size, 1);
    let [dh, dw] = expand_pair(&dilation, 1);
    let [ph, pw] = expand_pair(&padding, 0);
    let [sh, sw] = expand_pair(&stride, 1);

    let (static_n, static_c, static_h, static_w) = match orig_dims.as_deref() {
        Some([c, h, w]) if unbatched => (Some(1), *c, *h, *w),
        Some([n, c, h, w]) => (*n, *c, *h, *w),
        _ => (None, None, None, None),
    };

    let (row_indices, static_oh) =
        match static_h.and_then(|h| im2col_static_indices(ctx, h, kh, dh, ph, sh)) {
            Some((t, oh)) => (t, Some(oh)),
            None => {
                let shape = ctx.builder.shape(x, None, None);
                let idx2 = ctx.builder.const_i64(2);
                let h_dim = ctx.builder.gather(shape, idx2, 0);
                (im2col_axis_indices(ctx, h_dim, kh, dh, ph, sh), None)
            }
        };
    let (col_indices, static_ow) =
        match static_w.and_then(|w| im2col_static_indices(ctx, w, kw, dw, pw, sw)) {
            Some((t, ow)) => (t, Some(ow)),
            None => {
                let shape = ctx.builder.shape(x, None, None);
                let idx3 = ctx.builder.const_i64(3);
                let w_dim = ctx.builder.gather(shape, idx3, 0);
                (im2col_axis_indices(ctx, w_dim, kw, dw, pw, sw), None)
            }
        };

    let padded = if ph == 0 && pw == 0 {
        x
    } else {
        let pads = ctx.builder.const_i64_vec(&[0, 0, ph, pw, 0, 0, ph, pw]);
        let dt = ctx.builder.dtype(x);
        ctx.builder
            .emit1("Pad", vec![Some(x), Some(pads)], dt, Vec::new())
    };

    let g1 = ctx.builder.gather(padded, row_indices, 2);
    let g2 = ctx.builder.gather(g1, col_indices, 4);
    let transposed = ctx.builder.transpose(g2, vec![0, 1, 2, 4, 3, 5]);

    let out_shape = match (static_n, static_c, static_oh, static_ow) {
        (Some(n), Some(c), Some(oh), Some(ow)) => {
            if unbatched {
                ctx.builder.const_i64_vec(&[c * kh * kw, oh * ow])
            } else {
                ctx.builder.const_i64_vec(&[n, c * kh * kw, oh * ow])
            }
        }
        _ => {
            let shape = ctx.builder.shape(x, None, None);
            let idx0 = ctx.builder.const_i64(0);
            let idx1 = ctx.builder.const_i64(1);
            let n_dim = ctx.builder.gather(shape, idx0, 0);
            let c_dim = ctx.builder.gather(shape, idx1, 0);
            let khkw = ctx.builder.const_i64(kh * kw);
            let c_unfolded = ctx.builder.mul(c_dim, khkw);
            let c_1d = ctx.builder.unsqueeze(c_unfolded, &[0]);
            let neg1 = ctx.builder.const_i64_vec(&[-1]);
            if unbatched {
                ctx.builder.concat(&[c_1d, neg1], 0)
            } else {
                let n_1d = ctx.builder.unsqueeze(n_dim, &[0]);
                ctx.builder.concat(&[n_1d, c_1d, neg1], 0)
            }
        }
    };
    Ok(vec![ctx.builder.reshape(transposed, out_shape, false)])
}

/// Lower the full `aten.upsample_*` / `aten._upsample_*` family onto opset 29 `Resize`
/// using native `axes`, `antialias`, `coordinate_transformation_mode`, `cubic_coeff_a`,
/// `nearest_mode`, and `mode`.
fn lower_upsample(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let dt = ctx.builder.dtype(x);

    let spatial_rank: usize = if target.contains("1d") {
        1
    } else if target.contains("3d") {
        3
    } else {
        2
    };
    let is_nearest = target.contains("nearest");
    let is_nearest_exact = target.contains("nearest_exact");
    let is_bicubic = target.contains("bicubic");
    let is_aa = target.contains("_aa");
    let is_vec = target.ends_with(".vec");

    let mode = if is_nearest {
        "nearest"
    } else if is_bicubic {
        "cubic"
    } else {
        "linear"
    };
    let align_corners = if is_nearest {
        false
    } else {
        ctx.bool_arg("align_corners", 2, Some(false))?
    };

    if is_aa && align_corners {
        return Err(ctx.err(
            "antialiased upsample (`_upsample_*_aa`) with `align_corners=true` is not supported: \
             PyTorch's antialiased `align_corners=True` filter support and center differ from ONNX \
             `Resize(antialias=1, coordinate_transformation_mode=\"align_corners\")`; use \
             `align_corners=False` or non-antialiased `interpolate` instead",
        ));
    }

    // Non-aligned linear/cubic and nearest_exact all use `half_pixel` to match PyTorch 2.15
    // (including length-1 output averaging on linear interpolation).
    let coord_mode = if is_nearest_exact {
        "half_pixel"
    } else if is_nearest {
        "asymmetric"
    } else if align_corners {
        "align_corners"
    } else {
        "half_pixel"
    };

    let output_size_elems = match ctx.find_arg("output_size", 1) {
        None | Some(crate::schema::Argument::AsNone(_)) => None,
        Some(_) => Some(ctx.symints_arg("output_size", 1)?),
    };
    let scale_pos = if is_nearest { 2 } else { 3 };
    let scale_factors = if is_vec {
        ctx.opt_floats_arg("scale_factors", scale_pos)?
    } else {
        // Default overload passes individual optional `scales_h`/`scales_w`/`scales_d` (or `scales`).
        let mut sfs = Vec::new();
        let names: &[&str] = match spatial_rank {
            1 => &["scales"],
            2 => &["scales_h", "scales_w"],
            _ => &["scales_d", "scales_h", "scales_w"],
        };
        for (i, &nm) in names.iter().enumerate() {
            if let Some(v) = ctx.opt_float_arg(nm, scale_pos + i)? {
                sfs.push(v);
            }
        }
        if sfs.len() == spatial_rank {
            Some(sfs)
        } else {
            ctx.opt_floats_arg("scale_factors", scale_pos)?
        }
    };

    let spatial_axes: Vec<i64> = (0..spatial_rank).map(|i| (i + 2) as i64).collect();
    // ONNX Resize takes either `scales` or `sizes`, not both.
    // When both `output_size` and explicit `scale_factors` are provided:
    // - If `floor(in * scale) == out` on every spatial axis: emit single `Resize(scales)` (exact size + ratio).
    // - If `floor(in * scale) >= out` on every spatial axis: emit `Resize(scales)` + `Slice(0..out)` so both
    //   the exact requested output size AND the explicit PyTorch sampling ratio `1 / scale` are preserved.
    // - If `floor(in * scale) < out` on any axis: fail closed instead of returning the wrong shape or ratio.
    let static_in_spatial: Option<Vec<i64>> = ctx.builder.known_shape(x).and_then(|sh| {
        if sh.len() < 2 + spatial_rank {
            return None;
        }
        (0..spatial_rank)
            .map(|i| sh[2 + i].as_static().map(|v| v as i64))
            .collect()
    });
    // Helper: if `static_in_spatial` is known and `out_d = floor(in_d * sf_d)` reproduces the
    // exact `f64` sampling ratio `out_d / in_d == sf_d` on every spatial axis (for example
    // `in=10, sf=0.7` where `floor(10 * 0.7_f64) = 7` but `floor(10 * 0.7_f32) = 6`), return the
    // exact `sizes` vector so ONNX `Resize` preserves both exact output extent and sampling ratio.
    let exact_sizes_for_scales = |sf: &[f64]| -> Option<Vec<i64>> {
        let in_sp = static_in_spatial.as_ref()?;
        let mut sizes = Vec::with_capacity(spatial_rank);
        for i in 0..spatial_rank {
            if in_sp[i] <= 0 {
                return None;
            }
            let out_d = ((in_sp[i] as f64) * sf[i]).floor() as i64;
            if out_d <= 0 {
                return None;
            }
            let ratio = (out_d as f64) / (in_sp[i] as f64);
            if (ratio - sf[i]).abs() > 1e-12 * sf[i].abs().max(1.0) {
                return None;
            }
            sizes.push(out_d);
        }
        Some(sizes)
    };

    let mut post_crop: Option<Vec<(i64, i64)>> = None;
    let inputs = match (scale_factors, output_size_elems) {
        (Some(sf), Some(out_elems)) => {
            let static_out_spatial: Option<Vec<i64>> = out_elems
                .iter()
                .map(|e| match *e {
                    crate::builder::ShapeElement::Static(v) => Some(v),
                    crate::builder::ShapeElement::Dynamic(_) => None,
                })
                .collect();
            if let (Some(in_sp), Some(out_sp)) = (&static_in_spatial, &static_out_spatial) {
                let mut crops = Vec::new();
                for i in 0..spatial_rank {
                    let scaled_len = ((in_sp[i] as f64) * sf[i]).floor() as i64;
                    if scaled_len < out_sp[i] {
                        return Err(ctx.err(format!(
                            "upsample with explicit scale_factor={} on axis {} (input extent {}) yields \
                             floor(in*scale)={} < requested output_size={}; ONNX Resize cannot both apply \
                             that explicit scale and extrapolate beyond floor(in*scale)",
                            sf[i],
                            2 + i,
                            in_sp[i],
                            scaled_len,
                            out_sp[i]
                        )));
                    }
                    if scaled_len > out_sp[i] {
                        crops.push(((2 + i) as i64, out_sp[i]));
                    }
                }
                if crops.is_empty()
                    && let Some(exact_sizes) = exact_sizes_for_scales(&sf)
                {
                    let sizes_t = ctx.builder.const_i64_vec(&exact_sizes);
                    vec![Some(x), None, None, Some(sizes_t)]
                } else {
                    if !crops.is_empty() {
                        post_crop = Some(crops);
                    }
                    let sf_f32: Vec<f32> = sf.into_iter().map(|v| v as f32).collect();
                    let scales_t = ctx.builder.const_f32_vec(&sf_f32);
                    vec![Some(x), None, Some(scales_t)]
                }
            } else {
                // Dynamic shapes with both `output_size` and `scale_factors`: preserve the exact
                // requested `output_size` via `sizes`.
                let sizes_t = ctx.builder.build_shape_tensor(&out_elems);
                vec![Some(x), None, None, Some(sizes_t)]
            }
        }
        (Some(sf), None) => {
            if let Some(exact_sizes) = exact_sizes_for_scales(&sf) {
                let sizes_t = ctx.builder.const_i64_vec(&exact_sizes);
                vec![Some(x), None, None, Some(sizes_t)]
            } else {
                let sf_f32: Vec<f32> = sf.into_iter().map(|v| v as f32).collect();
                let scales_t = ctx.builder.const_f32_vec(&sf_f32);
                vec![Some(x), None, Some(scales_t)]
            }
        }
        (None, Some(out_spatial)) => {
            let sizes_t = ctx.builder.build_shape_tensor(&out_spatial);
            vec![Some(x), None, None, Some(sizes_t)]
        }
        (None, None) => {
            return Err(ctx.err("upsample requires either 'output_size' or 'scale_factors'"));
        }
    };

    let mut attrs = vec![
        ("axes", Attribute::Ints(spatial_axes)),
        ("mode", Attribute::String(mode.as_bytes().to_vec())),
        (
            "coordinate_transformation_mode",
            Attribute::String(coord_mode.as_bytes().to_vec()),
        ),
    ];
    if is_nearest_exact {
        attrs.push((
            "nearest_mode",
            Attribute::String(b"round_prefer_ceil".to_vec()),
        ));
    } else if is_nearest {
        attrs.push(("nearest_mode", Attribute::String(b"floor".to_vec())));
    }
    if is_bicubic {
        // PyTorch uses Pillow's `-0.5` cubic kernel for antialiased bicubic downsampling and
        // `-0.75` for non-antialiased bicubic interpolation.
        let coeff = if is_aa { -0.5 } else { -0.75 };
        attrs.push(("cubic_coeff_a", Attribute::Float(coeff)));
    }
    if is_aa {
        attrs.push(("antialias", Attribute::Int(1)));
        attrs.push(("exclude_outside", Attribute::Int(1)));
    }

    let mut out = ctx.builder.emit1("Resize", inputs, dt, attrs);
    if let Some(crops) = post_crop {
        let starts: Vec<i64> = vec![0; crops.len()];
        let ends: Vec<i64> = crops.iter().map(|&(_, end)| end).collect();
        let axes: Vec<i64> = crops.iter().map(|&(ax, _)| ax).collect();
        let s_t = ctx.builder.const_i64_vec(&starts);
        let e_t = ctx.builder.const_i64_vec(&ends);
        let a_t = ctx.builder.const_i64_vec(&axes);
        out = ctx.builder.slice(out, s_t, e_t, Some(a_t), None);
    }
    Ok(vec![out])
}

/// Lower `aten.pixel_shuffle(self, upscale_factor)` -> `DepthToSpace(mode="CRD")`.
fn lower_pixel_shuffle(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let r = ctx.int_arg("upscale_factor", 1, None)?;
    let dt = ctx.builder.dtype(x);
    let attrs = vec![
        ("blocksize", Attribute::Int(r)),
        ("mode", Attribute::String(b"CRD".to_vec())),
    ];

    if ctx.builder.rank(x) == Some(4) || ctx.builder.rank(x).is_none() {
        return Ok(vec![ctx.builder.emit1(
            "DepthToSpace",
            vec![Some(x)],
            dt,
            attrs,
        )]);
    }

    // Collapse leading batch dimensions to 4-D, apply DepthToSpace, then restore leading dims.
    let batch_dims = ctx.builder.shape(x, Some(0), Some(-3));
    let chw_dims = ctx.builder.shape(x, Some(-3), None);
    let neg1 = ctx.builder.const_i64_vec(&[-1]);
    let sh_4d = ctx.builder.concat(&[neg1, chw_dims], 0);
    let x_4d = ctx.builder.reshape(x, sh_4d, false);
    let y_4d = ctx
        .builder
        .emit1("DepthToSpace", vec![Some(x_4d)], dt, attrs);
    let out_chw = ctx.builder.shape(y_4d, Some(1), None);
    let out_sh = ctx.builder.concat(&[batch_dims, out_chw], 0);
    Ok(vec![ctx.builder.reshape(y_4d, out_sh, true)])
}

/// Lower `aten.pixel_unshuffle(self, downscale_factor)` -> opset 28/29 native `SpaceToDepth(mode="CRD")`.
fn lower_pixel_unshuffle(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let r = ctx.int_arg("downscale_factor", 1, None)?;
    let dt = ctx.builder.dtype(x);
    let attrs = vec![
        ("blocksize", Attribute::Int(r)),
        ("mode", Attribute::String(b"CRD".to_vec())),
    ];

    if ctx.builder.rank(x) == Some(4) || ctx.builder.rank(x).is_none() {
        return Ok(vec![ctx.builder.emit1(
            "SpaceToDepth",
            vec![Some(x)],
            dt,
            attrs,
        )]);
    }

    let batch_dims = ctx.builder.shape(x, Some(0), Some(-3));
    let chw_dims = ctx.builder.shape(x, Some(-3), None);
    let neg1 = ctx.builder.const_i64_vec(&[-1]);
    let sh_4d = ctx.builder.concat(&[neg1, chw_dims], 0);
    let x_4d = ctx.builder.reshape(x, sh_4d, false);
    let y_4d = ctx
        .builder
        .emit1("SpaceToDepth", vec![Some(x_4d)], dt, attrs);
    let out_chw = ctx.builder.shape(y_4d, Some(1), None);
    let out_sh = ctx.builder.concat(&[batch_dims, out_chw], 0);
    Ok(vec![ctx.builder.reshape(y_4d, out_sh, true)])
}

fn lower_deform_conv2d(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let input = ctx.tensor_arg("input", 0)?;
    let weight = ctx.tensor_arg("weight", 1)?;
    let offset = ctx.tensor_arg("offset", 2)?;
    let mask = ctx.opt_tensor_arg("mask", 3)?;
    let bias = ctx.opt_tensor_arg("bias", 4)?;
    let stride_h = ctx.int_arg("stride_h", 5, Some(1))?;
    let stride_w = ctx.int_arg("stride_w", 6, Some(1))?;
    let pad_h = ctx.int_arg("pad_h", 7, Some(0))?;
    let pad_w = ctx.int_arg("pad_w", 8, Some(0))?;
    let dilation_h = ctx.int_arg("dilation_h", 9, Some(1))?;
    let dilation_w = ctx.int_arg("dilation_w", 10, Some(1))?;
    let groups = ctx.int_arg("groups", 11, Some(1))?;
    let offset_groups = ctx.int_arg("offset_groups", 12, Some(1))?;
    let use_mask = ctx.bool_arg("use_mask", 13, Some(mask.is_some()))?;

    let dt = ctx.builder.dtype(input);
    let mut inputs = vec![Some(input), Some(weight), Some(offset)];
    let effective_mask = if use_mask { mask } else { None };
    if bias.is_some() || effective_mask.is_some() {
        inputs.push(bias);
    }
    if effective_mask.is_some() {
        inputs.push(effective_mask);
    }
    let out = ctx.builder.emit1(
        "DeformConv",
        inputs,
        dt,
        vec![
            ("dilations", Attribute::Ints(vec![dilation_h, dilation_w])),
            ("strides", Attribute::Ints(vec![stride_h, stride_w])),
            ("pads", Attribute::Ints(vec![pad_h, pad_w, pad_h, pad_w])),
            ("group", Attribute::Int(groups)),
            ("offset_group", Attribute::Int(offset_groups)),
        ],
    );
    Ok(vec![out])
}

fn lower_roi_align(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let input = ctx.tensor_arg("input", 0)?;
    let rois = ctx.tensor_arg("rois", 1)?;
    let spatial_scale = ctx.float_arg("spatial_scale", 2, None)?;
    let pooled_height = ctx.int_arg("pooled_height", 3, None)?;
    let pooled_width = ctx.int_arg("pooled_width", 4, None)?;
    let raw_sampling_ratio = ctx.int_arg("sampling_ratio", 5, Some(-1))?;
    let aligned = ctx.bool_arg("aligned", 6, Some(false))?;

    let sampling_ratio = raw_sampling_ratio.max(0);
    let coord_mode = if aligned {
        "half_pixel"
    } else {
        "output_half_pixel"
    };

    let ax1 = ctx.builder.const_i64_vec(&[1]);
    let s0 = ctx.builder.const_i64_vec(&[0]);
    let s1 = ctx.builder.const_i64_vec(&[1]);
    let s5 = ctx.builder.const_i64_vec(&[5]);

    let batch_col = ctx.builder.slice(rois, s0, s1, Some(ax1), None);
    let batch_1d = ctx.builder.squeeze(batch_col, Some(ax1));
    let batch_indices = ctx.builder.cast(batch_1d, DataType::Int64);
    let rois_coords = ctx.builder.slice(rois, s1, s5, Some(ax1), None);

    let dt = ctx.builder.dtype(input);
    let out = ctx.builder.emit1(
        "RoiAlign",
        vec![Some(input), Some(rois_coords), Some(batch_indices)],
        dt,
        vec![
            (
                "coordinate_transformation_mode",
                Attribute::String(coord_mode.as_bytes().to_vec()),
            ),
            ("spatial_scale", Attribute::Float(spatial_scale as f32)),
            ("output_height", Attribute::Int(pooled_height)),
            ("output_width", Attribute::Int(pooled_width)),
            ("sampling_ratio", Attribute::Int(sampling_ratio)),
        ],
    );
    Ok(vec![out])
}

fn lower_ps_roi_align(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let input = ctx.tensor_arg("input", 0)?;
    let pooled_height = ctx.int_arg("pooled_height", 3, None)?;
    let pooled_width = ctx.int_arg("pooled_width", 4, None)?;
    let bins = pooled_height * pooled_width;
    let channels = ctx
        .builder
        .known_shape(input)
        .and_then(|s| s.get(1))
        .and_then(|d| d.as_static())
        .map(|c| c as i64)
        .ok_or_else(|| {
            ctx.err("torchvision.ps_roi_align requires a static channel dimension (input.shape[1])")
        })?;
    if bins <= 0 || channels % bins != 0 {
        return Err(ctx.err(format!(
            "torchvision.ps_roi_align requires channels ({channels}) divisible by pooled_height*pooled_width ({bins})"
        )));
    }
    // Run aligned RoiAlign, then select position-sensitive channels.
    let rois = ctx.tensor_arg("rois", 1)?;
    let spatial_scale = ctx.float_arg("spatial_scale", 2, None)?;
    let sampling_ratio = ctx.int_arg("sampling_ratio", 5, Some(-1))?.max(0);
    let ax1 = ctx.builder.const_i64_vec(&[1]);
    let s0 = ctx.builder.const_i64_vec(&[0]);
    let s1 = ctx.builder.const_i64_vec(&[1]);
    let s5 = ctx.builder.const_i64_vec(&[5]);
    let batch_slice = ctx.builder.slice(rois, s0, s1, Some(ax1), None);
    let batch_squeezed = ctx.builder.squeeze(batch_slice, Some(ax1));
    let batch_indices = ctx.builder.cast(batch_squeezed, DataType::Int64);
    let rois_coords = ctx.builder.slice(rois, s1, s5, Some(ax1), None);
    let dt = ctx.builder.dtype(input);
    let aligned = ctx.builder.emit1(
        "RoiAlign",
        vec![Some(input), Some(rois_coords), Some(batch_indices)],
        dt,
        vec![
            (
                "coordinate_transformation_mode",
                Attribute::String(b"half_pixel".to_vec()),
            ),
            ("spatial_scale", Attribute::Float(spatial_scale as f32)),
            ("output_height", Attribute::Int(pooled_height)),
            ("output_width", Attribute::Int(pooled_width)),
            ("sampling_ratio", Attribute::Int(sampling_ratio)),
        ],
    );
    let flat = ctx.builder.emit1(
        "Flatten",
        vec![Some(aligned)],
        dt,
        vec![("axis", Attribute::Int(1))],
    );
    let indices: Vec<i64> = (0..channels).map(|c| c * bins + (c % bins)).collect();
    let idx_t = ctx.builder.const_i64_vec(&indices);
    let selected = ctx.builder.gather(flat, idx_t, 1);
    let out_sh = ctx
        .builder
        .const_i64_vec(&[-1, channels / bins, pooled_height, pooled_width]);
    let result = ctx.builder.reshape(selected, out_sh, false);

    if ctx.node.outputs.len() >= 2 && ctx.output_slot_is_live(1) {
        let map_vals: Vec<i64> = (0..channels).collect();
        let map_i64 = ctx.builder.const_i64_vec(&map_vals);
        let map_t = ctx.builder.cast(map_i64, DataType::Int32);
        let map_sh = ctx
            .builder
            .const_i64_vec(&[1, channels / bins, pooled_height, pooled_width]);
        let map_4d = ctx.builder.reshape(map_t, map_sh, false);
        let res_sh = ctx.builder.shape(result, None, None);
        let mapping = ctx.builder.expand(map_4d, res_sh);
        return Ok(vec![result, mapping]);
    }
    Ok(vec![result])
}

fn lower_roi_pool(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let input = ctx.tensor_arg("input", 0)?;
    let rois = ctx.tensor_arg("rois", 1)?;
    let spatial_scale = ctx.float_arg("spatial_scale", 2, None)?;
    let pooled_height = ctx.int_arg("pooled_height", 3, None)?;
    let pooled_width = ctx.int_arg("pooled_width", 4, None)?;
    let dt = ctx.builder.dtype(input);
    let pooled = ctx.builder.emit1(
        "MaxRoiPool",
        vec![Some(input), Some(rois)],
        dt,
        vec![
            (
                "pooled_shape",
                Attribute::Ints(vec![pooled_height, pooled_width]),
            ),
            ("spatial_scale", Attribute::Float(spatial_scale as f32)),
        ],
    );
    Ok(vec![pooled])
}

fn lower_nms(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let boxes = ctx.tensor_arg("boxes", 0)?;
    let scores = ctx.tensor_arg("scores", 1)?;
    let iou_threshold = ctx.float_arg("iou_threshold", 2, None)?;

    let boxes_3d = ctx.builder.unsqueeze(boxes, &[0]);
    let scores_3d = ctx.builder.unsqueeze(scores, &[0, 1]);
    let max_out = ctx.builder.const_i64(i64::MAX);
    let iou_t = ctx.builder.const_f32(iou_threshold as f32);

    let nms_out = ctx.builder.emit1(
        "NonMaxSuppression",
        vec![Some(boxes_3d), Some(scores_3d), Some(max_out), Some(iou_t)],
        DataType::Int64,
        Vec::new(),
    );
    let s2 = ctx.builder.const_i64_vec(&[2]);
    let s3 = ctx.builder.const_i64_vec(&[3]);
    let ax1 = ctx.builder.const_i64_vec(&[1]);
    let col2 = ctx.builder.slice(nms_out, s2, s3, Some(ax1), None);
    let neg1 = ctx.builder.const_i64_vec(&[-1]);
    Ok(vec![ctx.builder.reshape(col2, neg1, false)])
}
