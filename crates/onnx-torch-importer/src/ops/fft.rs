//! Lowering for PyTorch FFT, STFT, and window operators onto native ONNX opset 29
//! `DFT`, `STFT`, `HannWindow`, `HammingWindow`, and `BlackmanWindow`.

use onnx_runtime_ir::{Attribute, DataType, ValueId};

use crate::error::Result;
use crate::ops::complex::emit_conj;
use crate::ops::{DispatchOutcome, LoweringCtx};

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        // Low-level decomposed ATen FFT primitives
        "aten._fft_c2c.default"
            | "aten._fft_c2r.default"
            | "aten._fft_r2c.default"
            // High-level 1D / 2D / ND FFT ops
            | "aten.fft_fft.default"
            | "aten.fft_ifft.default"
            | "aten.fft_rfft.default"
            | "aten.fft_irfft.default"
            | "aten.fft_hfft.default"
            | "aten.fft_ihfft.default"
            | "aten.fft_fft2.default"
            | "aten.fft_ifft2.default"
            | "aten.fft_rfft2.default"
            | "aten.fft_irfft2.default"
            | "aten.fft_fftn.default"
            | "aten.fft_ifftn.default"
            | "aten.fft_rfftn.default"
            | "aten.fft_irfftn.default"
            // STFT
            | "aten.stft.default"
            | "aten.stft.center"
            // Window generators
            | "aten.hann_window.default"
            | "aten.hann_window.periodic"
            | "aten.hamming_window.default"
            | "aten.hamming_window.periodic"
            | "aten.hamming_window.periodic_alpha"
            | "aten.hamming_window.periodic_alpha_beta"
            | "aten.blackman_window.default"
            | "aten.blackman_window.periodic"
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
        "aten._fft_c2c.default" => lower_fft_c2c_raw(ctx),
        "aten._fft_c2r.default" => lower_fft_c2r_raw(ctx),
        "aten._fft_r2c.default" => lower_fft_r2c_raw(ctx),
        "aten.fft_fft.default" => lower_highlevel_fft1d(ctx, Fft1dKind::Fft),
        "aten.fft_ifft.default" => lower_highlevel_fft1d(ctx, Fft1dKind::Ifft),
        "aten.fft_rfft.default" => lower_highlevel_fft1d(ctx, Fft1dKind::Rfft),
        "aten.fft_irfft.default" => lower_highlevel_fft1d(ctx, Fft1dKind::Irfft),
        "aten.fft_hfft.default" => lower_highlevel_fft1d(ctx, Fft1dKind::Hfft),
        "aten.fft_ihfft.default" => lower_highlevel_fft1d(ctx, Fft1dKind::Ihfft),
        "aten.fft_fft2.default" => lower_highlevel_fftn(ctx, FftnKind::Fft, true),
        "aten.fft_ifft2.default" => lower_highlevel_fftn(ctx, FftnKind::Ifft, true),
        "aten.fft_rfft2.default" => lower_highlevel_fftn(ctx, FftnKind::Rfft, true),
        "aten.fft_irfft2.default" => lower_highlevel_fftn(ctx, FftnKind::Irfft, true),
        "aten.fft_fftn.default" => lower_highlevel_fftn(ctx, FftnKind::Fft, false),
        "aten.fft_ifftn.default" => lower_highlevel_fftn(ctx, FftnKind::Ifft, false),
        "aten.fft_rfftn.default" => lower_highlevel_fftn(ctx, FftnKind::Rfft, false),
        "aten.fft_irfftn.default" => lower_highlevel_fftn(ctx, FftnKind::Irfft, false),
        "aten.stft.default" | "aten.stft.center" => lower_stft(ctx, target == "aten.stft.center"),
        "aten.hann_window.default" | "aten.hann_window.periodic" => {
            lower_window(ctx, "HannWindow", target.ends_with(".periodic"))
        }
        "aten.hamming_window.default" | "aten.hamming_window.periodic" => {
            lower_hamming_window_explicit(ctx, target.ends_with(".periodic"), false, false)
        }
        "aten.hamming_window.periodic_alpha" | "aten.hamming_window.periodic_alpha_beta" => {
            lower_hamming_window_explicit(ctx, true, true, target.ends_with("_beta"))
        }
        "aten.blackman_window.default" | "aten.blackman_window.periodic" => {
            lower_window(ctx, "BlackmanWindow", target.ends_with(".periodic"))
        }
        _ => unreachable!(),
    }
}

/// Parse PyTorch `norm` string (`None`/`"backward"` -> 0, `"ortho"` -> 1, `"forward"` -> 2).
fn parse_norm_str(norm: Option<&str>) -> Result<i64> {
    match norm {
        None | Some("backward") => Ok(0),
        Some("ortho") => Ok(1),
        Some("forward") => Ok(2),
        Some(other) => Err(crate::error::ImportError::Lowering {
            node: "fft".to_string(),
            target: "fft".to_string(),
            detail: format!(
                "unsupported FFT norm {other:?}; expected None, \"backward\", \"ortho\", or \"forward\""
            ),
        }),
    }
}

/// Emit opset 20+/29 native `DFT(input, dft_length?, axis, inverse=..., onesided=...)`.
fn emit_dft(
    ctx: &mut LoweringCtx<'_, '_>,
    input: ValueId,
    dft_length: Option<ValueId>,
    axis: i64,
    inverse: bool,
    onesided: bool,
) -> ValueId {
    let dt = ctx.builder.dtype(input);
    let axis_t = ctx.builder.const_i64(axis);
    ctx.builder.emit1(
        "DFT",
        vec![Some(input), dft_length, Some(axis_t)],
        dt,
        vec![
            ("inverse", Attribute::Int(i64::from(inverse))),
            ("onesided", Attribute::Int(i64::from(onesided))),
        ],
    )
}

/// Apply PyTorch FFT normalization accounting for ONNX `DFT(inverse=1)` already dividing by `N`.
/// - `norm == 0` ("backward"): forward divides by 1, inverse multiplies by `N` (Wait: PyTorch
///   backward norm divides by `N` on **inverse** and by `1` on forward — so ONNX `DFT(inverse=1)`
///   already matches `norm=0`! Wait: check PyTorch `aten/src/ATen/native/SpectralOps.cpp`!)
///   In PyTorch `fft_norm_mode`:
///   - `0` = `none` (unnormalized): forward = 1, inverse = 1 (so undo ONNX's 1/N by `* N`!)
///   - `1` = `by_root_n` (`"ortho"`): forward = `/ sqrt(N)`, inverse = `/ sqrt(N)` (undo 1/N -> `* sqrt(N)`)
///   - `2` = `by_n` (divide by N): forward = `/ N`, inverse = `/ N` (ONNX `DFT(inverse=1)` already divides by `N`!)
fn apply_fft_norm(
    ctx: &mut LoweringCtx<'_, '_>,
    x: ValueId,
    norm_mode: i64,
    signal_size: ValueId,
    inverse: bool,
) -> ValueId {
    let dt = ctx.builder.dtype(x);
    if !inverse {
        match norm_mode {
            1 => {
                let sz = ctx.builder.cast(signal_size, dt);
                let root = ctx.builder.sqrt(sz);
                ctx.builder.div(x, root)
            }
            2 => {
                let sz = ctx.builder.cast(signal_size, dt);
                ctx.builder.div(x, sz)
            }
            _ => x,
        }
    } else {
        match norm_mode {
            0 => {
                let sz = ctx.builder.cast(signal_size, dt);
                ctx.builder.mul(x, sz)
            }
            1 => {
                let sz = ctx.builder.cast(signal_size, dt);
                let root = ctx.builder.sqrt(sz);
                ctx.builder.mul(x, root)
            }
            _ => x,
        }
    }
}

/// Convert high-level PyTorch `norm` string (`"backward"`/`"ortho"`/`"forward"`) to `_fft_*`
/// internal norm mode `(0=none, 1=by_root_n, 2=by_n)` depending on `inverse`.
fn highlevel_norm_to_internal(norm_str: Option<&str>, inverse: bool) -> Result<i64> {
    let high = parse_norm_str(norm_str)?;
    Ok(match (high, inverse) {
        (0, false) => 0, // backward forward -> none
        (0, true) => 2,  // backward inverse -> by_n
        (1, _) => 1,     // ortho -> by_root_n
        (2, false) => 2, // forward forward -> by_n
        (2, true) => 0,  // forward inverse -> none
        _ => 0,
    })
}

fn scalar_axis_size(ctx: &mut LoweringCtx<'_, '_>, x: ValueId, axis: i64) -> ValueId {
    if let Some(sh) = ctx.builder.known_shape(x)
        && let Some(n) = sh.get(axis as usize).and_then(|d| d.as_static())
    {
        return ctx.builder.const_i64(n as i64);
    }
    let dim_1d = ctx.builder.shape(x, Some(axis), Some(axis + 1));
    let empty = ctx.builder.const_i64_vec(&[]);
    ctx.builder.reshape(dim_1d, empty, false)
}

/// Core multi-axis C2C DFT lowering.
fn emit_fft_c2c(
    ctx: &mut LoweringCtx<'_, '_>,
    input: ValueId,
    dims: &[i64],
    lengths: &[Option<ValueId>],
    norm_mode: i64,
    forward: bool,
) -> Result<ValueId> {
    let lrank = ctx
        .builder
        .logical_rank(input)
        .ok_or_else(|| ctx.err("FFT requires known input rank"))?;
    let norm_dims: Vec<i64> = dims
        .iter()
        .map(|&d| ctx.normalize_axis(d, lrank))
        .collect::<Result<_>>()?;

    let add_batch = norm_dims.contains(&0);
    let mut x = if add_batch {
        ctx.builder.unsqueeze(input, &[0])
    } else {
        input
    };

    for (idx, &raw_d) in norm_dims.iter().enumerate().rev() {
        let axis = raw_d + i64::from(add_batch);
        let dft_len = lengths.get(idx).copied().flatten();
        x = emit_dft(ctx, x, dft_len, axis, !forward, false);
        let sig_sz = dft_len.unwrap_or_else(|| scalar_axis_size(ctx, x, axis));
        x = apply_fft_norm(ctx, x, norm_mode, sig_sz, !forward);
    }

    if add_batch {
        let ax0 = ctx.builder.const_i64_vec(&[0]);
        x = ctx.builder.squeeze(x, Some(ax0));
    }
    ctx.builder.mark_complex(x);
    Ok(x)
}

/// Core multi-axis R2C DFT lowering.
fn emit_fft_r2c(
    ctx: &mut LoweringCtx<'_, '_>,
    input: ValueId,
    dims: &[i64],
    lengths: &[Option<ValueId>],
    norm_mode: i64,
    onesided: bool,
) -> Result<ValueId> {
    let rank = ctx
        .builder
        .rank(input)
        .ok_or_else(|| ctx.err("real FFT requires known input rank"))?;
    let dt = if ctx.builder.dtype(input).is_float() {
        ctx.builder.dtype(input)
    } else {
        DataType::Float32
    };
    let x_f = ctx.builder.cast(input, dt);
    let norm_dims: Vec<i64> = dims
        .iter()
        .map(|&d| ctx.normalize_axis(d, rank))
        .collect::<Result<_>>()?;

    let add_batch = norm_dims.contains(&0);
    let mut x = if add_batch {
        ctx.builder.unsqueeze(x_f, &[0, -1])
    } else {
        ctx.builder.unsqueeze(x_f, &[-1])
    };

    for (rev_i, (orig_i, &raw_d)) in norm_dims.iter().enumerate().rev().enumerate() {
        let axis = raw_d + i64::from(add_batch);
        let dft_len = lengths.get(orig_i).copied().flatten();
        let sig_sz = dft_len.unwrap_or_else(|| scalar_axis_size(ctx, x, axis));
        x = apply_fft_norm(ctx, x, norm_mode, sig_sz, false);
        // Onesided applies only to the last transformed axis (first in reverse order).
        let axis_onesided = onesided && rev_i == 0;
        x = emit_dft(ctx, x, Some(sig_sz), axis, false, axis_onesided);
    }

    if add_batch {
        let ax0 = ctx.builder.const_i64_vec(&[0]);
        x = ctx.builder.squeeze(x, Some(ax0));
    }
    ctx.builder.mark_complex(x);
    Ok(x)
}

/// Core multi-axis C2R inverse DFT lowering.
fn emit_fft_c2r(
    ctx: &mut LoweringCtx<'_, '_>,
    input: ValueId,
    dims: &[i64],
    lengths: &[Option<ValueId>],
    last_dim_size: Option<ValueId>,
    norm_mode: i64,
) -> Result<ValueId> {
    let lrank = ctx
        .builder
        .logical_rank(input)
        .ok_or_else(|| ctx.err("inverse real FFT requires known input rank"))?;
    let norm_dims: Vec<i64> = dims
        .iter()
        .map(|&d| ctx.normalize_axis(d, lrank))
        .collect::<Result<_>>()?;

    // Check `0 in norm_dims` across ALL dims (fixes torch-onnx's dim[0]-only check!).
    let add_batch = norm_dims.contains(&0);
    let mut x = if add_batch {
        ctx.builder.unsqueeze(input, &[0])
    } else {
        input
    };

    let n_dims = norm_dims.len();
    for (idx, &raw_d) in norm_dims.iter().enumerate() {
        let axis = raw_d + i64::from(add_batch);
        let is_last = idx + 1 == n_dims;
        let dft_len = if is_last {
            last_dim_size.or_else(|| lengths.get(idx).copied().flatten())
        } else {
            lengths.get(idx).copied().flatten()
        };
        if is_last {
            // Reconstruct the full Hermitian-symmetric spectrum along `axis` when onesided input
            // is passed to `irfft` (or pass `dft_length` directly to ONNX `DFT(inverse=1, onesided=1)`?
            // ONNX `DFT(inverse=1, onesided=1)` takes `dft_length` and reconstructs full real output!).
            let target_len = match dft_len {
                Some(l) => l,
                None => {
                    // Default PyTorch `irfft` length = 2 * (in_size - 1).
                    let cur = scalar_axis_size(ctx, x, axis);
                    let one = ctx.builder.const_i64(1);
                    let two = ctx.builder.const_i64(2);
                    let m1 = ctx.builder.sub(cur, one);
                    ctx.builder.mul(m1, two)
                }
            };
            x = emit_dft(ctx, x, Some(target_len), axis, true, true);
            x = apply_fft_norm(ctx, x, norm_mode, target_len, true);
        } else {
            x = emit_dft(ctx, x, dft_len, axis, true, false);
            let sig_sz = dft_len.unwrap_or_else(|| scalar_axis_size(ctx, x, axis));
            x = apply_fft_norm(ctx, x, norm_mode, sig_sz, true);
        }
    }

    if add_batch {
        let ax0 = ctx.builder.const_i64_vec(&[0]);
        x = ctx.builder.squeeze(x, Some(ax0));
    }
    // ONNX `DFT(inverse=1, onesided=1)` emits a single trailing real lane `[..., 1]`;
    // squeeze that lane directly instead of splitting a nonexistent imaginary lane 1.
    let neg1 = ctx.builder.const_i64_vec(&[-1]);
    let re = ctx.builder.squeeze(x, Some(neg1));
    Ok(re)
}

fn lower_fft_c2c_raw(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let dims = ctx
        .opt_ints_arg("dim", 1)?
        .ok_or_else(|| ctx.err("aten._fft_c2c requires 'dim'"))?;
    let norm = ctx.int_arg("normalization", 2, Some(0))?;
    let forward = ctx.bool_arg("forward", 3, Some(true))?;
    let lengths = vec![None; dims.len()];
    Ok(vec![emit_fft_c2c(ctx, x, &dims, &lengths, norm, forward)?])
}

fn lower_fft_c2r_raw(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let dims = ctx
        .opt_ints_arg("dim", 1)?
        .ok_or_else(|| ctx.err("aten._fft_c2r requires 'dim'"))?;
    let norm = ctx.int_arg("normalization", 2, Some(0))?;
    let last_dim = if let Some(n) = ctx.opt_int_arg("last_dim_size", 3)? {
        if n == -1 {
            None
        } else {
            Some(ctx.builder.const_i64(n))
        }
    } else if let Some(v) = ctx.opt_tensor_arg("last_dim_size", 3)? {
        Some(ctx.builder.cast(v, DataType::Int64))
    } else {
        None
    };
    let lengths = vec![None; dims.len()];
    Ok(vec![emit_fft_c2r(ctx, x, &dims, &lengths, last_dim, norm)?])
}

fn lower_fft_r2c_raw(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let dims = ctx
        .opt_ints_arg("dim", 1)?
        .ok_or_else(|| ctx.err("aten._fft_r2c requires 'dim'"))?;
    let norm = ctx.int_arg("normalization", 2, Some(0))?;
    let onesided = ctx.bool_arg("onesided", 3, Some(true))?;
    let lengths = vec![None; dims.len()];
    Ok(vec![emit_fft_r2c(ctx, x, &dims, &lengths, norm, onesided)?])
}

#[derive(Clone, Copy)]
enum Fft1dKind {
    Fft,
    Ifft,
    Rfft,
    Irfft,
    Hfft,
    Ihfft,
}

fn lower_highlevel_fft1d(ctx: &mut LoweringCtx<'_, '_>, kind: Fft1dKind) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let n_opt = ctx
        .opt_int_arg("n", 1)?
        .filter(|&n| n != -1)
        .map(|n| ctx.builder.const_i64(n));
    let dim = ctx.int_arg("dim", 2, Some(-1))?;
    let norm_str = ctx.opt_str_arg("norm", 3)?;
    let dims = [dim];
    let lengths = [n_opt];

    match kind {
        Fft1dKind::Fft => {
            let norm = highlevel_norm_to_internal(norm_str, false)?;
            if ctx.builder.is_complex(x) {
                Ok(vec![emit_fft_c2c(ctx, x, &dims, &lengths, norm, true)?])
            } else {
                Ok(vec![emit_fft_r2c(ctx, x, &dims, &lengths, norm, false)?])
            }
        }
        Fft1dKind::Ifft => {
            let norm = highlevel_norm_to_internal(norm_str, true)?;
            let xc = if ctx.builder.is_complex(x) {
                x
            } else {
                let dt = if ctx.builder.dtype(x).is_float() {
                    ctx.builder.dtype(x)
                } else {
                    DataType::Float32
                };
                crate::ops::complex::lift_real(ctx.builder, x, dt)?
            };
            Ok(vec![emit_fft_c2c(ctx, xc, &dims, &lengths, norm, false)?])
        }
        Fft1dKind::Rfft => {
            let norm = highlevel_norm_to_internal(norm_str, false)?;
            Ok(vec![emit_fft_r2c(ctx, x, &dims, &lengths, norm, true)?])
        }
        Fft1dKind::Irfft => {
            let norm = highlevel_norm_to_internal(norm_str, true)?;
            let xc = if ctx.builder.is_complex(x) {
                x
            } else {
                let dt = if ctx.builder.dtype(x).is_float() {
                    ctx.builder.dtype(x)
                } else {
                    DataType::Float32
                };
                crate::ops::complex::lift_real(ctx.builder, x, dt)?
            };
            Ok(vec![emit_fft_c2r(ctx, xc, &dims, &lengths, n_opt, norm)?])
        }
        Fft1dKind::Hfft => {
            // hfft(x, n, dim, norm) == irfft(conj(x), n, dim, flip_norm(norm))
            let flipped = match norm_str {
                None | Some("backward") => Some("forward"),
                Some("forward") => Some("backward"),
                other => other,
            };
            let norm = highlevel_norm_to_internal(flipped, true)?;
            let xc = if ctx.builder.is_complex(x) {
                emit_conj(ctx.builder, x)?
            } else {
                let dt = if ctx.builder.dtype(x).is_float() {
                    ctx.builder.dtype(x)
                } else {
                    DataType::Float32
                };
                crate::ops::complex::lift_real(ctx.builder, x, dt)?
            };
            Ok(vec![emit_fft_c2r(ctx, xc, &dims, &lengths, n_opt, norm)?])
        }
        Fft1dKind::Ihfft => {
            // ihfft(x, n, dim, norm) == conj(rfft(x, n, dim, flip_norm(norm)))
            let flipped = match norm_str {
                None | Some("backward") => Some("forward"),
                Some("forward") => Some("backward"),
                other => other,
            };
            let norm = highlevel_norm_to_internal(flipped, false)?;
            let res = emit_fft_r2c(ctx, x, &dims, &lengths, norm, true)?;
            Ok(vec![emit_conj(ctx.builder, res)?])
        }
    }
}

#[derive(Clone, Copy)]
enum FftnKind {
    Fft,
    Ifft,
    Rfft,
    Irfft,
}

fn lower_highlevel_fftn(
    ctx: &mut LoweringCtx<'_, '_>,
    kind: FftnKind,
    is_2d: bool,
) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let s_opt = ctx.opt_ints_arg("s", 1)?;
    let dim_opt = ctx.opt_ints_arg("dim", 2)?;
    let norm_str = ctx.opt_str_arg("norm", 3)?;

    let logical_rank = if ctx.builder.is_complex(x) {
        ctx.builder.logical_rank(x)
    } else {
        ctx.builder.rank(x)
    }
    .ok_or_else(|| ctx.err("multi-dim FFT requires known input rank"))?;

    let dims: Vec<i64> = match dim_opt {
        Some(d) => d,
        None if is_2d => vec![-2, -1],
        None => {
            if let Some(ref s) = s_opt {
                let k = s.len();
                ((logical_rank - k)..logical_rank)
                    .map(|i| i as i64)
                    .collect()
            } else {
                (0..logical_rank as i64).collect()
            }
        }
    };
    // PyTorch treats `s[i] == -1` as "use the input extent along `dims[i]`" (and on the final
    // axis of `irfft*`, the inferred real length `2 * (in_size - 1)`), so map `-1` to `None`.
    let lengths: Vec<Option<ValueId>> = match s_opt {
        Some(s) => s
            .into_iter()
            .map(|n| {
                if n == -1 {
                    None
                } else {
                    Some(ctx.builder.const_i64(n))
                }
            })
            .collect(),
        None => vec![None; dims.len()],
    };

    match kind {
        FftnKind::Fft => {
            let norm = highlevel_norm_to_internal(norm_str, false)?;
            if ctx.builder.is_complex(x) {
                Ok(vec![emit_fft_c2c(ctx, x, &dims, &lengths, norm, true)?])
            } else {
                Ok(vec![emit_fft_r2c(ctx, x, &dims, &lengths, norm, false)?])
            }
        }
        FftnKind::Ifft => {
            let norm = highlevel_norm_to_internal(norm_str, true)?;
            let xc = if ctx.builder.is_complex(x) {
                x
            } else {
                let dt = if ctx.builder.dtype(x).is_float() {
                    ctx.builder.dtype(x)
                } else {
                    DataType::Float32
                };
                crate::ops::complex::lift_real(ctx.builder, x, dt)?
            };
            Ok(vec![emit_fft_c2c(ctx, xc, &dims, &lengths, norm, false)?])
        }
        FftnKind::Rfft => {
            let norm = highlevel_norm_to_internal(norm_str, false)?;
            Ok(vec![emit_fft_r2c(ctx, x, &dims, &lengths, norm, true)?])
        }
        FftnKind::Irfft => {
            let norm = highlevel_norm_to_internal(norm_str, true)?;
            let xc = if ctx.builder.is_complex(x) {
                x
            } else {
                let dt = if ctx.builder.dtype(x).is_float() {
                    ctx.builder.dtype(x)
                } else {
                    DataType::Float32
                };
                crate::ops::complex::lift_real(ctx.builder, x, dt)?
            };
            let last_len = lengths.last().copied().flatten();
            Ok(vec![emit_fft_c2r(
                ctx, xc, &dims, &lengths, last_len, norm,
            )?])
        }
    }
}

/// Lower `aten.stft.default` and `aten.stft.center` -> native ONNX `STFT`.
fn lower_stft(ctx: &mut LoweringCtx<'_, '_>, has_center: bool) -> Result<Vec<ValueId>> {
    let mut x = ctx.tensor_arg("self", 0)?;
    let is_complex_sig = ctx.builder.is_complex(x);
    let n_fft = ctx.int_arg("n_fft", 1, None)?;
    let hop_length = ctx.opt_int_arg("hop_length", 2)?.unwrap_or(n_fft / 4);
    let win_length = ctx.opt_int_arg("win_length", 3)?;
    let window = ctx.opt_tensor_arg("window", 4)?;
    let default_onesided = !is_complex_sig;
    let (center, pad_mode, normalized, onesided, return_complex) = if has_center {
        (
            ctx.bool_arg("center", 5, Some(true))?,
            ctx.opt_str_arg("pad_mode", 6)?.unwrap_or("reflect"),
            ctx.bool_arg("normalized", 7, Some(false))?,
            ctx.bool_arg("onesided", 8, Some(default_onesided))?,
            ctx.bool_arg("return_complex", 9, Some(false))?,
        )
    } else {
        (
            false,
            "reflect",
            ctx.bool_arg("normalized", 5, Some(false))?,
            ctx.bool_arg("onesided", 6, Some(default_onesided))?,
            ctx.bool_arg("return_complex", 7, Some(false))?,
        )
    };
    let dt = ctx.builder.dtype(x);
    let is_rank1 = if is_complex_sig {
        ctx.builder.logical_rank(x) == Some(1)
    } else {
        ctx.builder.rank(x) == Some(1)
    };

    // When `center=True`, pad signal symmetrically by `n_fft // 2` on the signal axis
    // (preserving the trailing lane `2` for packed complex signals `[..., 2]`).
    if center {
        let pad = n_fft / 2;
        let pads = match (is_complex_sig, is_rank1) {
            (false, true) => ctx.builder.const_i64_vec(&[pad, pad]),
            (false, false) => ctx.builder.const_i64_vec(&[0, pad, 0, pad]),
            (true, true) => ctx.builder.const_i64_vec(&[pad, 0, pad, 0]),
            (true, false) => ctx.builder.const_i64_vec(&[0, pad, 0, 0, pad, 0]),
        };
        let onnx_mode = match pad_mode {
            "constant" => "constant",
            "replicate" => "edge",
            _ => "reflect",
        };
        x = ctx.builder.emit1(
            "Pad",
            vec![Some(x), Some(pads)],
            dt,
            vec![("mode", Attribute::String(onnx_mode.as_bytes().to_vec()))],
        );
    }

    // ONNX `STFT` expects 3-D `[B, L, C]` where `C == 1` (real) or `C == 2` (complex).
    x = match (is_complex_sig, is_rank1) {
        (false, true) => ctx.builder.unsqueeze(x, &[0, -1]),
        (false, false) => ctx.builder.unsqueeze(x, &[-1]),
        (true, true) => ctx.builder.unsqueeze(x, &[0]),
        (true, false) => x,
    };

    // Center-pad supplied or default window to `n_fft` whenever `win_length < n_fft`.
    let win_ready = if let Some(w) = window {
        let wc = ctx.builder.cast(w, dt);
        let static_wl = ctx
            .builder
            .known_shape(wc)
            .and_then(|s| s.first())
            .and_then(|d| d.as_static())
            .map(|v| v as i64)
            .or(win_length);
        match static_wl {
            Some(wl) if wl == n_fft => wc,
            Some(wl) if wl < n_fft => {
                let left = (n_fft - wl) / 2;
                let right = n_fft - left - wl;
                let pads = ctx.builder.const_i64_vec(&[left, right]);
                ctx.builder
                    .emit1("Pad", vec![Some(wc), Some(pads)], dt, Vec::new())
            }
            Some(wl) => {
                return Err(ctx.err(format!(
                    "aten.stft window length {wl} exceeds n_fft={n_fft}"
                )));
            }
            None => {
                let wl_1d = ctx.builder.shape(wc, Some(0), Some(1));
                let nfft_1d = ctx.builder.const_i64_vec(&[n_fft]);
                let zero_1d = ctx.builder.const_i64_vec(&[0]);
                let two_1d = ctx.builder.const_i64_vec(&[2]);
                let diff = ctx.builder.sub(nfft_1d, wl_1d);
                let pad_total = ctx.builder.max2(diff, zero_1d);
                let left = ctx.builder.div(pad_total, two_1d);
                let right = ctx.builder.sub(pad_total, left);
                let pads = ctx.builder.concat(&[left, right], 0);
                ctx.builder
                    .emit1("Pad", vec![Some(wc), Some(pads)], dt, Vec::new())
            }
        }
    } else if let Some(wl) = win_length {
        if wl < n_fft {
            let left = (n_fft - wl) / 2;
            let right = n_fft - left - wl;
            let sh_l = ctx.builder.const_i64_vec(&[left]);
            let z_l = ctx.builder.constant_of_shape(sh_l, 0.0, dt)?;
            let sh_w = ctx.builder.const_i64_vec(&[wl]);
            let ones = ctx.builder.constant_of_shape(sh_w, 1.0, dt)?;
            let sh_r = ctx.builder.const_i64_vec(&[right]);
            let z_r = ctx.builder.constant_of_shape(sh_r, 0.0, dt)?;
            ctx.builder.concat(&[z_l, ones, z_r], 0)
        } else {
            let sh_n = ctx.builder.const_i64_vec(&[n_fft]);
            ctx.builder.constant_of_shape(sh_n, 1.0, dt)?
        }
    } else {
        let sh_n = ctx.builder.const_i64_vec(&[n_fft]);
        ctx.builder.constant_of_shape(sh_n, 1.0, dt)?
    };

    let hop_t = ctx.builder.const_i64(hop_length);
    let dft_t = ctx.builder.const_i64(n_fft);
    let stft = ctx.builder.emit1(
        "STFT",
        vec![Some(x), Some(hop_t), Some(win_ready), Some(dft_t)],
        dt,
        vec![("onesided", Attribute::Int(i64::from(onesided)))],
    );
    let mut out = ctx.builder.transpose(stft, vec![0, 2, 1, 3]);
    if is_rank1 {
        let ax0 = ctx.builder.const_i64_vec(&[0]);
        out = ctx.builder.squeeze(out, Some(ax0));
    }
    if normalized {
        let scale = ctx.builder.const_scalar((n_fft as f64).sqrt(), dt)?;
        out = ctx.builder.div(out, scale);
    }
    if return_complex {
        ctx.builder.mark_complex(out);
    }
    Ok(vec![out])
}

/// Lower `aten.{hann,blackman}_window(.default/.periodic)` -> native ONNX `*Window`,
/// preserving PyTorch's singleton `[1.0]` result when `window_length == 1`.
fn lower_window(
    ctx: &mut LoweringCtx<'_, '_>,
    onnx_op: &str,
    has_periodic: bool,
) -> Result<Vec<ValueId>> {
    let static_len = ctx.opt_int_arg("window_length", 0)?;
    let periodic = if has_periodic {
        ctx.bool_arg("periodic", 1, Some(true))?
    } else {
        true
    };
    let dtype_pos = if has_periodic { 2 } else { 1 };
    let out_dt = ctx
        .opt_dtype_arg("dtype", dtype_pos)?
        .unwrap_or(DataType::Float32);

    if static_len == Some(1) {
        let sh1 = ctx.builder.const_i64_vec(&[1]);
        return Ok(vec![ctx.builder.constant_of_shape(sh1, 1.0, out_dt)?]);
    }

    let size = ctx.tensor_arg("window_length", 0)?;
    let size_i64 = ctx.builder.cast(size, DataType::Int64);
    let raw = ctx.builder.emit1(
        onnx_op,
        vec![Some(size_i64)],
        out_dt,
        vec![
            ("periodic", Attribute::Int(i64::from(periodic))),
            (
                "output_datatype",
                Attribute::Int(i64::from(out_dt.to_onnx())),
            ),
        ],
    );
    if static_len.is_some() {
        return Ok(vec![raw]);
    }
    let one_i = ctx.builder.const_i64(1);
    let is_one = ctx.builder.equal(size_i64, one_i);
    let one_f = ctx.builder.const_scalar(1.0, out_dt)?;
    Ok(vec![ctx.builder.where_op(is_one, one_f, raw)])
}

/// Lower all `aten.hamming_window.*` overloads onto native opset-29 `HammingWindow`
/// (`alpha = 0.54`, `beta = 0.46` by default, returning `[1.0]` for `window_length == 1` to match
/// PyTorch 2.15 since ONNX `HammingWindow(periodic=1, size=1)` evaluates to `alpha - beta = 0.08`).
fn lower_hamming_window_explicit(
    ctx: &mut LoweringCtx<'_, '_>,
    has_periodic: bool,
    has_alpha: bool,
    has_beta: bool,
) -> Result<Vec<ValueId>> {
    let static_len = ctx.opt_int_arg("window_length", 0)?;
    let periodic = if has_periodic {
        ctx.bool_arg("periodic", 1, Some(true))?
    } else {
        true
    };
    let alpha = if has_alpha {
        ctx.float_arg("alpha", 2, Some(0.54))?
    } else {
        0.54
    };
    let beta = if has_beta {
        ctx.float_arg("beta", 3, Some(0.46))?
    } else {
        0.46
    };
    let dtype_pos = match (has_periodic, has_alpha, has_beta) {
        (false, false, false) => 1,
        (true, false, false) => 2,
        (true, true, false) => 3,
        _ => 4,
    };
    let out_dt = ctx
        .opt_dtype_arg("dtype", dtype_pos)?
        .unwrap_or(DataType::Float32);

    if static_len == Some(1) {
        let sh1 = ctx.builder.const_i64_vec(&[1]);
        return Ok(vec![ctx.builder.constant_of_shape(sh1, 1.0, out_dt)?]);
    }

    let size = ctx.tensor_arg("window_length", 0)?;
    let size_i64 = ctx.builder.cast(size, DataType::Int64);

    let is_default_coeffs = alpha == 0.54 && beta == 0.46;
    let lossless_in_f32 = f64::from(alpha as f32) == alpha && f64::from(beta as f32) == beta;
    // ONNX `HammingWindow` attributes `alpha`/`beta` are 32-bit floats; for `Float64` outputs with
    // custom coefficients that do not round-trip losslessly through `f32` (e.g. `alpha = 1e40`),
    // evaluate the cosine formula directly in `Float64` instead of narrowing to `f32`.
    if out_dt == DataType::Float64 && !(is_default_coeffs || lossless_in_f32) {
        let zero = ctx.builder.const_i64(0);
        let one = ctx.builder.const_i64(1);
        let n = ctx.builder.range(zero, size_i64, one);
        let n_f = ctx.builder.cast(n, DataType::Float64);
        let denom_i = if periodic {
            ctx.builder.max2(size_i64, one)
        } else {
            let m1 = ctx.builder.sub(size_i64, one);
            ctx.builder.max2(m1, one)
        };
        let denom_f = ctx.builder.cast(denom_i, DataType::Float64);
        let two_pi = ctx
            .builder
            .const_scalar(std::f64::consts::TAU, DataType::Float64)?;
        let num = ctx.builder.mul(n_f, two_pi);
        let angle = ctx.builder.div(num, denom_f);
        let cos_v = ctx
            .builder
            .emit1("Cos", vec![Some(angle)], DataType::Float64, Vec::new());
        let alpha_v = ctx.builder.const_scalar(alpha, DataType::Float64)?;
        let beta_v = ctx.builder.const_scalar(beta, DataType::Float64)?;
        let term = ctx.builder.mul(beta_v, cos_v);
        let win = ctx.builder.sub(alpha_v, term);
        if static_len.is_some() {
            return Ok(vec![win]);
        }
        let is_one = ctx.builder.equal(size_i64, one);
        let one_f = ctx.builder.const_scalar(1.0, DataType::Float64)?;
        return Ok(vec![ctx.builder.where_op(is_one, one_f, win)]);
    }

    let mut attrs = vec![
        ("periodic", Attribute::Int(i64::from(periodic))),
        (
            "output_datatype",
            Attribute::Int(i64::from(out_dt.to_onnx())),
        ),
    ];
    // At opset 29, `HammingWindow` defaults to `alpha=0.54`, `beta=0.46`; omit them for `Float64`
    // defaults so the kernel uses exact `f64` constants, and emit explicit `f32` attributes otherwise.
    if !(out_dt == DataType::Float64 && is_default_coeffs) {
        attrs.push(("alpha", Attribute::Float(alpha as f32)));
        attrs.push(("beta", Attribute::Float(beta as f32)));
    }
    let raw = ctx
        .builder
        .emit1("HammingWindow", vec![Some(size_i64)], out_dt, attrs);
    if static_len.is_some() {
        return Ok(vec![raw]);
    }
    let one_i = ctx.builder.const_i64(1);
    let is_one = ctx.builder.equal(size_i64, one_i);
    let one_f = ctx.builder.const_scalar(1.0, out_dt)?;
    Ok(vec![ctx.builder.where_op(is_one, one_f, raw)])
}
