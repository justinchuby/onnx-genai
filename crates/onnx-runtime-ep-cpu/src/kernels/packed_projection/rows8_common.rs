//! Shared helpers for governed 8-row (`rows8`) packed-projection layouts.
//!
//! Centralizes little-endian block readers, x86_64 SIMD feature checks,
//! pool-aware parallel group repacking, and the Q8_K `rows8` strip driver
//! shared across `Q5_K` and `Q6_K` repacked projections.
use super::error;
use super::q8_k::{ACTIVATION_BYTES, ROWS8};
use onnx_runtime_ep_api::Result;

pub(super) const GEMM_ROWS4: usize = 4;
pub(super) const GEMM_ROWS8: usize = 8;

pub(super) type Rows8Dot = fn(&[u8], &[u8]) -> [f32; ROWS8];
pub(super) type Rows16Dot = fn(&[u8], &[u8], &[u8]) -> ([f32; ROWS8], [f32; ROWS8]);
pub(super) type Rows8Gemm4Dot = fn(&[u8], [&[u8]; GEMM_ROWS4]) -> [[f32; ROWS8]; GEMM_ROWS4];
pub(super) type Rows8Gemm8Dot = fn(&[u8], [&[u8]; GEMM_ROWS8]) -> [[f32; ROWS8]; GEMM_ROWS8];

#[derive(Clone, Copy)]
pub(super) struct Rows8Kernels {
    pub(super) rows8: Rows8Dot,
    pub(super) rows16: Option<Rows16Dot>,
    pub(super) gemm4: Option<Rows8Gemm4Dot>,
    pub(super) gemm8: Option<Rows8Gemm8Dot>,
}

#[inline(always)]
pub(super) fn f16_le(bytes: &[u8], off: usize) -> f32 {
    half::f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32()
}

#[inline(always)]
pub(super) fn f32_le(bytes: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

#[inline(always)]
pub(super) fn u32_le(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]])
}

/// Haswell / Broadwell / Skylake / Kaby / Coffee / Comet Lake (and newer):
/// requires both base `avx` and `avx2`.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn has_avx2() -> bool {
    std::arch::is_x86_feature_detected!("avx") && std::arch::is_x86_feature_detected!("avx2")
}

/// Cascade Lake / Ice Lake / Tiger Lake / Rocket Lake / Sapphire+ Rapids:
/// 512-bit + 256-bit EVEX VNNI with AVX + AVX2 support.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn has_avx512_vnni() -> bool {
    has_avx2()
        && std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512vnni")
}

/// Alder Lake / Raptor Lake / Meteor Lake / Arrow Lake / Lunar Lake (and
/// Sapphire+ Rapids when exposed): 256-bit VEX `vpdpbusd` without requiring AVX-512.
#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn has_avx_vnni() -> bool {
    has_avx2() && std::arch::is_x86_feature_detected!("avxvnni")
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn has_avx512_vnni_f16c() -> bool {
    has_avx512_vnni() && std::arch::is_x86_feature_detected!("f16c")
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn has_avx_vnni_f16c() -> bool {
    has_avx_vnni() && std::arch::is_x86_feature_detected!("f16c")
}

#[cfg(target_arch = "x86_64")]
#[inline]
pub(super) fn has_avx2_f16c() -> bool {
    has_avx2() && std::arch::is_x86_feature_detected!("f16c")
}

/// Repack `num_groups` 8-row weight groups into `target`, parallelizing via the
/// active projection task runtime when `num_groups >= 16` and not already inside
/// an explicit Rayon pool.
pub(super) fn parallel_repack_groups(
    target: &mut [u8],
    group_stride: usize,
    num_groups: usize,
    repack_one: impl Fn(usize, &mut [u8]) + Sync,
) {
    if num_groups >= 16
        && crate::kernels::decoded_projection::active_projection_pool_width() > 1
        && !crate::kernels::decoded_projection::in_explicit_rayon_pool()
    {
        let grain = (num_groups / 32).max(1);
        crate::task_runtime::chunk_runs_mut(target, group_stride, grain, |g_start, out_run| {
            for (offset, group_out) in out_run.chunks_exact_mut(group_stride).enumerate() {
                repack_one(g_start + offset, group_out);
            }
        });
    } else {
        for (group_index, group_out) in target.chunks_exact_mut(group_stride).enumerate() {
            repack_one(group_index, group_out);
        }
    }
}

/// Evaluate `features` over `rows` quantized `q8_k` activations using a
/// governed `rows8` repack for aligned 8-row groups and `IntegerRowDot::strip`
/// for any unaligned prefix or tail features.
#[allow(clippy::too_many_arguments)]
pub(super) fn strip_q8_k_rows8(
    label: &str,
    group_block_bytes: usize,
    kernels: Rows8Kernels,
    dot: super::IntegerRowDot,
    packed: &[u8],
    rows8: &[u8],
    row_bytes: usize,
    n: usize,
    activations: &[u8],
    activation_stride: usize,
    rows: usize,
    features: std::ops::Range<usize>,
    mut emit: impl FnMut(usize, usize, f32),
) -> Result<()> {
    let blocks = activation_stride / ACTIVATION_BYTES;
    let group_stride = blocks * group_block_bytes;
    if blocks == 0
        || activation_stride != blocks * ACTIVATION_BYTES
        || (n / ROWS8).checked_mul(group_stride) != Some(rows8.len())
        || features.end > n
    {
        return Err(error(format!(
            "{label} rows8 strip requires {}-byte repack for N={n}, features {features:?}; got {} bytes with activation stride {activation_stride}",
            (n / ROWS8).saturating_mul(group_stride),
            rows8.len()
        )));
    }
    let grouped = n / ROWS8 * ROWS8;
    let act_row = |r: usize| &activations[r * activation_stride..(r + 1) * activation_stride];

    if rows == 1 {
        let act = act_row(0);
        let mut f = features.start;
        while f < features.end {
            if let Some(r16_fn) = kernels.rows16
                && f.is_multiple_of(ROWS8)
                && f + 2 * ROWS8 <= features.end.min(grouped)
            {
                let g0 = &rows8[(f / ROWS8) * group_stride..][..group_stride];
                let g1 = &rows8[(f / ROWS8 + 1) * group_stride..][..group_stride];
                let (d0, d1) = r16_fn(g0, g1, act);
                for (lane, val) in d0.into_iter().enumerate() {
                    emit(0, f + lane, val);
                }
                for (lane, val) in d1.into_iter().enumerate() {
                    emit(0, f + ROWS8 + lane, val);
                }
                f += 2 * ROWS8;
            } else if f.is_multiple_of(ROWS8) && f + ROWS8 <= features.end.min(grouped) {
                let g = &rows8[(f / ROWS8) * group_stride..][..group_stride];
                for (lane, val) in (kernels.rows8)(g, act).into_iter().enumerate() {
                    emit(0, f + lane, val);
                }
                f += ROWS8;
            } else {
                let tail_end = if f < grouped {
                    features.end.min((f / ROWS8 + 1) * ROWS8)
                } else {
                    features.end
                };
                dot.strip(
                    packed,
                    row_bytes,
                    act,
                    activation_stride,
                    1,
                    f..tail_end,
                    &mut emit,
                )?;
                f = tail_end;
            }
        }
        return Ok(());
    }

    const ROW_TILE: usize = 64;
    let mut row_base = 0;
    while row_base < rows {
        let row_end = (row_base + ROW_TILE).min(rows);
        let mut f = features.start;
        while f < features.end {
            if f.is_multiple_of(ROWS8) && f + ROWS8 <= features.end.min(grouped) {
                let g = &rows8[(f / ROWS8) * group_stride..][..group_stride];
                let mut r = row_base;
                if let Some(g8_fn) = kernels.gemm8 {
                    while r + GEMM_ROWS8 <= row_end {
                        let acts = std::array::from_fn(|i| act_row(r + i));
                        let block = g8_fn(g, acts);
                        for (i, vals) in block.into_iter().enumerate() {
                            for (lane, val) in vals.into_iter().enumerate() {
                                emit(r + i, f + lane, val);
                            }
                        }
                        r += GEMM_ROWS8;
                    }
                }
                if let Some(g4_fn) = kernels.gemm4 {
                    while r + GEMM_ROWS4 <= row_end {
                        let acts = std::array::from_fn(|i| act_row(r + i));
                        let block = g4_fn(g, acts);
                        for (i, vals) in block.into_iter().enumerate() {
                            for (lane, val) in vals.into_iter().enumerate() {
                                emit(r + i, f + lane, val);
                            }
                        }
                        r += GEMM_ROWS4;
                    }
                }
                while r < row_end {
                    let vals = (kernels.rows8)(g, act_row(r));
                    for (lane, val) in vals.into_iter().enumerate() {
                        emit(r, f + lane, val);
                    }
                    r += 1;
                }
                f += ROWS8;
            } else {
                let tail_end = if f < grouped {
                    features.end.min((f / ROWS8 + 1) * ROWS8)
                } else {
                    features.end
                };
                let act_slice =
                    &activations[row_base * activation_stride..row_end * activation_stride];
                dot.strip(
                    packed,
                    row_bytes,
                    act_slice,
                    activation_stride,
                    row_end - row_base,
                    f..tail_end,
                    |r, feat, val| emit(row_base + r, feat, val),
                )?;
                f = tail_end;
            }
        }
        row_base = row_end;
    }
    Ok(())
}
