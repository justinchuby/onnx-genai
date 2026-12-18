//! Explicit `activation_arithmetic='q8_k'`: ggml Q8_K activations against
//! Q2_K/Q4_K/Q5_K/Q6_K super-block weights.
//!
//! Each 256-value activation block stores `d: f32`, 256 `i8` codes and 16
//! `i16` sums of consecutive 16-code groups (292 bytes, ggml `block_q8_K`).
//! Quantization follows ggml `quantize_row_q8_K_ref`: the first value with the
//! largest magnitude supplies `max`, `iscale = -127 / max`, codes are
//! `min(127, nearest_int(iscale * x))` with ties to even, and `d = 1 / iscale`.
//!
//! A weight super-block contributes exact `i32` integer sums combined once
//! with f32 scales: affine banks add `(a.d * w.d) * S - (a.d * w.dmin) * M`
//! and Q6_K adds `(a.d * w.d) * S`, accumulated over super-blocks in K order. Scalar
//! and AVX2 implementations compute identical integers and identical f32
//! operation sequences, so they produce bit-identical outputs.
use super::super::block_quantized_matmul::BlockFormat;
use super::super::decoded_projection::ProjectionScratch;
use super::error;
use nxrt_ep_api::Result;

pub(super) const QK_K: usize = 256;
pub(super) const ACTIVATION_BYTES: usize = 4 + QK_K + 32;
const Q2_K_BYTES: usize = 84;
const Q4_K_BYTES: usize = 144;
const Q5_K_BYTES: usize = 176;
const Q6_K_BYTES: usize = 210;
/// Output rows sharing each activation load in the tiled dot.
pub(super) const TILE: usize = 4;

pub(super) type TileDot = fn([&[u8]; TILE], &[u8]) -> [f32; TILE];

/// Output rows in one persistent Q4_K group (see [`repack_q4_k_rows8`]).
pub(super) const ROWS8: usize = 8;
/// Activation rows sharing each weight decode in the prefill GEMM tiles.
pub(super) const GEMM_ROWS: usize = 4;
pub(super) const GEMM_ROWS8: usize = 8;
pub(super) const GEMM_ROWS16: usize = 16;

pub(super) type Rows8GemmDot = fn(&[u8], [&[u8]; GEMM_ROWS]) -> [[f32; ROWS8]; GEMM_ROWS];
pub(super) type Rows8Gemm8Dot = fn(&[u8], [&[u8]; GEMM_ROWS8]) -> [[f32; ROWS8]; GEMM_ROWS8];
pub(super) type Rows8Gemm16Dot = fn(&[u8], [&[u8]; GEMM_ROWS16]) -> [[f32; ROWS8]; GEMM_ROWS16];
pub(super) type TileGemm4Dot = fn([&[u8]; TILE], [&[u8]; GEMM_ROWS]) -> [[f32; TILE]; GEMM_ROWS];
pub(super) type TileGemm8Dot = fn([&[u8]; TILE], [&[u8]; GEMM_ROWS8]) -> [[f32; TILE]; GEMM_ROWS8];
pub(super) type TileGemm16Dot =
    fn([&[u8]; TILE], [&[u8]; GEMM_ROWS16]) -> [[f32; TILE]; GEMM_ROWS16];
/// One 8-row Q4_K super-block group: `d: f32[8]`, `dmin: f32[8]` (exact f16
/// widening), unpacked 6-bit `scales: u8[8 sub][8 row]`, `mins: u8[8 sub][8 row]`,
/// then 4-byte interleaved quants: for `pair in 0..4`, `t in 0..8`, `lane in 0..8`,
/// 4 packed bytes at `ROWS8_QUANTS + (pair * 8 + t) * 32 + 4 * lane`. This lets
/// AVX-512 VNNI execute 512-bit `vpdpbusd` directly across 8 or 16 output rows
/// with zero horizontal reductions.
pub(super) const Q4_K_ROWS8_BYTES: usize = 64 + 128 + ROWS8 * 128;
const ROWS8_SCALES: usize = 64;
const ROWS8_MINS: usize = 128;
const ROWS8_QUANTS: usize = 192;

pub(super) type Rows8Dot = fn(&[u8], &[u8]) -> [f32; ROWS8];
pub(super) type Rows16Dot = fn(&[u8], &[u8], &[u8]) -> ([f32; ROWS8], [f32; ROWS8]);
pub(super) type Rows16Gemm4Dot =
    fn(&[u8], &[u8], [&[u8]; GEMM_ROWS]) -> [[f32; 2 * ROWS8]; GEMM_ROWS];
pub(super) type Rows16Gemm8Dot =
    fn(&[u8], &[u8], [&[u8]; GEMM_ROWS8]) -> [[f32; 2 * ROWS8]; GEMM_ROWS8];

/// Bytes of the persistent rows8 form of a `[N, ceil(K/256)]` Q4_K weight.
/// Only `floor(N/8)*8` leading rows are repacked; tail rows keep the original
/// layout.
pub(super) fn q4_k_rows8_bytes(k: usize, n: usize) -> Option<usize> {
    (n / ROWS8)
        .checked_mul(k.div_ceil(QK_K))?
        .checked_mul(Q4_K_ROWS8_BYTES)
}

/// One-time load repack of Q4_K rows into 8-row interleaved groups (the
/// llama.cpp `block_q4_Kx8` strategy, with this crate's own documented byte
/// layout). Group `g`, super-block `b` starts at `(g * blocks + b) * 1216`.
/// Values are unchanged: scales/minimums are unpacked exactly and f16 scales
/// widen exactly, so dots over the repack equal dots over the source bits.
pub(super) fn repack_q4_k_rows8(
    packed: &[u8],
    k: usize,
    n: usize,
    target: &mut [u8],
) -> Result<()> {
    let blocks = k.div_ceil(QK_K);
    let stride = blocks.checked_mul(Q4_K_BYTES);
    if stride.and_then(|stride| stride.checked_mul(n)) != Some(packed.len())
        || q4_k_rows8_bytes(k, n) != Some(target.len())
    {
        return Err(error(format!(
            "q8_k rows8 repack storage does not match K={k}, N={n}: packed {} bytes, target {} bytes; supply the exact Q4_K weight and q4_k_rows8_bytes target",
            packed.len(),
            target.len()
        )));
    }
    if blocks == 0 {
        return Ok(());
    }
    let stride = blocks * Q4_K_BYTES;
    let num_groups = n / ROWS8;
    let group_stride = blocks * Q4_K_ROWS8_BYTES;
    let repack_group = |group_index: usize, group: &mut [u8]| {
        for (block, out) in group.chunks_exact_mut(Q4_K_ROWS8_BYTES).enumerate() {
            for lane in 0..ROWS8 {
                let row = group_index * ROWS8 + lane;
                let weight = &packed[row * stride + block * Q4_K_BYTES..][..Q4_K_BYTES];
                let (scales, mins) = q4_k_scales(weight);
                out[4 * lane..4 * lane + 4].copy_from_slice(&f16(weight, 0).to_le_bytes());
                out[32 + 4 * lane..36 + 4 * lane].copy_from_slice(&f16(weight, 2).to_le_bytes());
                for sub in 0..8 {
                    out[ROWS8_SCALES + 8 * sub + lane] = scales[sub];
                    out[ROWS8_MINS + 8 * sub + lane] = mins[sub];
                }
                for pair in 0..4 {
                    for t in 0..8 {
                        out[ROWS8_QUANTS + (pair * 8 + t) * 32 + 4 * lane..][..4]
                            .copy_from_slice(&weight[16 + 32 * pair + 4 * t..][..4]);
                    }
                }
            }
        }
    };
    super::rows8_common::parallel_repack_groups(target, group_stride, num_groups, repack_group);
    Ok(())
}

#[inline(always)]
fn rows8_f32(block: &[u8], at: usize) -> f32 {
    super::rows8_common::f32_le(block, at)
}

/// Scalar reference over one rows8 group; per row it computes the same
/// integers and f32 sequence as [`q4_k_row_scalar`].
pub(super) fn q4_k_rows8_scalar(group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
    let mut sums = [0f32; ROWS8];
    for (block, activation) in group
        .chunks_exact(Q4_K_ROWS8_BYTES)
        .zip(activations.chunks_exact(ACTIVATION_BYTES))
    {
        let codes = &activation[4..4 + QK_K];
        let d = activation_scale(activation);
        for (lane, sum) in sums.iter_mut().enumerate() {
            let (mut scaled, mut minimum) = (0i32, 0i32);
            for pair in 0..4 {
                let (mut dot_lo, mut dot_hi) = (0i32, 0i32);
                for t in 0..8 {
                    let q4 = &block[ROWS8_QUANTS + (pair * 8 + t) * 32 + 4 * lane..][..4];
                    let a_lo = &codes[64 * pair + 4 * t..][..4];
                    let a_hi = &codes[64 * pair + 32 + 4 * t..][..4];
                    for i in 0..4 {
                        dot_lo += i32::from(q4[i] & 15) * i32::from(a_lo[i] as i8);
                        dot_hi += i32::from(q4[i] >> 4) * i32::from(a_hi[i] as i8);
                    }
                }
                let sub_lo = 2 * pair;
                let sub_hi = sub_lo + 1;
                scaled += i32::from(block[ROWS8_SCALES + 8 * sub_lo + lane]) * dot_lo
                    + i32::from(block[ROWS8_SCALES + 8 * sub_hi + lane]) * dot_hi;
                minimum += i32::from(block[ROWS8_MINS + 8 * sub_lo + lane])
                    * (activation_sum(activation, 2 * sub_lo)
                        + activation_sum(activation, 2 * sub_lo + 1))
                    + i32::from(block[ROWS8_MINS + 8 * sub_hi + lane])
                        * (activation_sum(activation, 2 * sub_hi)
                            + activation_sum(activation, 2 * sub_hi + 1));
            }
            *sum += (d * rows8_f32(block, 4 * lane)) * scaled as f32
                - (d * rows8_f32(block, 32 + 4 * lane)) * minimum as f32;
        }
    }
    sums
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx512_vnni() -> bool {
    super::rows8_common::has_avx512_vnni()
}

pub(super) fn rows8_dot() -> Rows8Dot {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            return q4_k_rows8_avx512_dispatch;
        }
        if super::rows8_common::has_avx_vnni() {
            return q4_k_rows8_avx_vnni_dispatch;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return q4_k_rows8_avx2_dispatch;
        }
    }
    q4_k_rows8_scalar
}

pub(super) fn rows16_dot() -> Option<Rows16Dot> {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            return Some(q4_k_rows16_avx512_dispatch);
        }
        if super::rows8_common::has_avx_vnni() {
            return Some(q4_k_rows16_avx_vnni_dispatch);
        }
    }
    None
}

/// Scalar reference for the prefill tile: each activation row independently
/// through [`q4_k_rows8_scalar`].
pub(super) fn q4_k_rows8_gemm_scalar(
    group: &[u8],
    activations: [&[u8]; GEMM_ROWS],
) -> [[f32; ROWS8]; GEMM_ROWS] {
    activations.map(|activation| q4_k_rows8_scalar(group, activation))
}

pub(super) fn rows8_gemm_dot() -> Rows8GemmDot {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            return q4_k_rows8_gemm_avx512_dispatch;
        }
        if super::rows8_common::has_avx_vnni() {
            return q4_k_rows8_gemm_avx_vnni_dispatch;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return q4_k_rows8_gemm_avx2_dispatch;
        }
    }
    q4_k_rows8_gemm_scalar
}

pub(super) fn rows8_gemm8_dot() -> Option<Rows8Gemm8Dot> {
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        return Some(q4_k_rows8_gemm8_avx512_dispatch);
    }
    None
}

pub(super) fn rows8_gemm16_dot() -> Option<Rows8Gemm16Dot> {
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        return Some(q4_k_rows8_gemm16_avx512_dispatch);
    }
    None
}

pub(super) fn rows16_gemm4_dot() -> Option<Rows16Gemm4Dot> {
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        return Some(q4_k_rows16_gemm4_avx512_dispatch);
    }
    None
}

pub(super) fn rows16_gemm8_dot() -> Option<Rows16Gemm8Dot> {
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        return Some(q4_k_rows16_gemm8_avx512_dispatch);
    }
    None
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KFormat {
    Q2K,
    Q4K,
    Q5K,
    Q6K,
}

impl KFormat {
    pub(super) fn from_format(format: BlockFormat) -> Result<Self> {
        use nxrt_ir::dequantize_packed::Format;
        match format {
            BlockFormat::Q2K | BlockFormat::Onnx(Format::Q2K) => Ok(Self::Q2K),
            BlockFormat::Onnx(Format::Q4K) => Ok(Self::Q4K),
            BlockFormat::Q5K | BlockFormat::Onnx(Format::Q5K) => Ok(Self::Q5K),
            BlockFormat::Q6K | BlockFormat::Onnx(Format::Q6K) => Ok(Self::Q6K),
            _ => Err(error(format!(
                "activation_arithmetic='q8_k' does not implement weight format {format:?}; use gguf:q2_k, gguf:q4_k, gguf:q5_k, or gguf:q6_k weights, or select activation_arithmetic='float32' with block_layout_version=1"
            ))),
        }
    }

    fn bytes(self) -> usize {
        match self {
            Self::Q2K => Q2_K_BYTES,
            Self::Q4K => Q4_K_BYTES,
            Self::Q5K => Q5_K_BYTES,
            Self::Q6K => Q6_K_BYTES,
        }
    }

    pub(super) fn row_dot(self) -> fn(&[u8], &[u8]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512_vnni() {
                return match self {
                    Self::Q2K => q2_k_row_scalar,
                    Self::Q4K => q4_k_row_avx512_dispatch,
                    Self::Q5K => q5_k_row_scalar,
                    Self::Q6K => q6_k_row_avx512_dispatch,
                };
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return match self {
                    Self::Q2K => q2_k_row_scalar,
                    Self::Q4K => q4_k_row_avx2_dispatch,
                    Self::Q5K => q5_k_row_scalar,
                    Self::Q6K => q6_k_row_avx2_dispatch,
                };
            }
        }
        self.scalar_row_dot()
    }

    pub(super) fn scalar_row_dot(self) -> fn(&[u8], &[u8]) -> f32 {
        match self {
            Self::Q2K => q2_k_row_scalar,
            Self::Q4K => q4_k_row_scalar,
            Self::Q5K => q5_k_row_scalar,
            Self::Q6K => q6_k_row_scalar,
        }
    }

    pub(super) fn tile_dot(self) -> TileDot {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512_vnni() {
                return match self {
                    Self::Q4K => q4_k_tile_avx512_dispatch,
                    Self::Q2K | Self::Q5K => self.scalar_tile_dot(),
                    Self::Q6K => q6_k_tile_avx512_dispatch,
                };
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return match self {
                    Self::Q4K => q4_k_tile_avx2_dispatch,
                    Self::Q2K | Self::Q5K => self.scalar_tile_dot(),
                    Self::Q6K => q6_k_tile_avx2_dispatch,
                };
            }
        }
        self.scalar_tile_dot()
    }

    pub(super) fn tile_gemm4_dot(self) -> Option<TileGemm4Dot> {
        #[cfg(target_arch = "x86_64")]
        {
            if has_avx512_vnni() {
                return match self {
                    Self::Q4K => Some(q4_k_tile_gemm4_avx512_dispatch),
                    Self::Q2K | Self::Q5K => None,
                    Self::Q6K => Some(q6_k_tile_gemm4_avx512_dispatch),
                };
            }
            if std::arch::is_x86_feature_detected!("avx2") && matches!(self, Self::Q6K) {
                return Some(q6_k_tile_gemm4_avx2_dispatch);
            }
        }
        None
    }

    pub(super) fn tile_gemm8_dot(self) -> Option<TileGemm8Dot> {
        #[cfg(target_arch = "x86_64")]
        if has_avx512_vnni() {
            return match self {
                Self::Q4K => Some(q4_k_tile_gemm8_avx512_dispatch),
                Self::Q2K | Self::Q5K => None,
                Self::Q6K => Some(q6_k_tile_gemm8_avx512_dispatch),
            };
        }
        None
    }

    pub(super) fn tile_gemm16_dot(self) -> Option<TileGemm16Dot> {
        #[cfg(target_arch = "x86_64")]
        if has_avx512_vnni() {
            return match self {
                Self::Q4K => Some(q4_k_tile_gemm16_avx512_dispatch),
                Self::Q2K | Self::Q5K => None,
                Self::Q6K => Some(q6_k_tile_gemm16_avx512_dispatch),
            };
        }
        None
    }

    pub(super) fn scalar_tile_dot(self) -> TileDot {
        match self {
            Self::Q2K => {
                |weights, activations| weights.map(|weights| q2_k_row_scalar(weights, activations))
            }
            Self::Q4K => {
                |weights, activations| weights.map(|weights| q4_k_row_scalar(weights, activations))
            }
            Self::Q5K => {
                |weights, activations| weights.map(|weights| q5_k_row_scalar(weights, activations))
            }
            Self::Q6K => {
                |weights, activations| weights.map(|weights| q6_k_row_scalar(weights, activations))
            }
        }
    }
}

pub(super) fn geometry(rows: usize, k: usize, n: usize) -> Result<(usize, usize)> {
    if rows == 0 || n == 0 {
        return Ok((0, 0));
    }
    let invalid = || {
        error(format!(
            "q8_k projection dimensions rows={rows}, K={k}, N={n} overflow workspace sizing; reduce batch or projection dimensions"
        ))
    };
    let _ = rows.checked_mul(n).ok_or_else(invalid)?;
    let bytes = rows
        .checked_mul(k.div_ceil(QK_K))
        .and_then(|n| n.checked_mul(ACTIVATION_BYTES))
        .ok_or_else(invalid)?;
    Ok((0, bytes))
}

#[inline(always)]
fn nearest_int(value: f32) -> i32 {
    // ggml nearest_int: valid for |value| <= 2^22, rounds ties to even.
    let bits = (value + 12_582_912.0f32).to_bits() as i32;
    (bits & 0x007f_ffff) - 0x0040_0000
}

/// Quantize one activation super-block. `values` may be shorter than 256 for
/// a partial final K block; missing lanes are zero.
pub(super) fn quantize_block(values: &[f32], target: &mut [u8]) {
    debug_assert!(values.len() <= QK_K);
    debug_assert_eq!(target.len(), ACTIVATION_BYTES);
    let mut amax = 0f32;
    let mut max = 0f32;
    for &value in values {
        let magnitude = value.abs();
        if magnitude > amax {
            amax = magnitude;
            max = value;
        }
    }
    if amax == 0. {
        target.fill(0);
        return;
    }
    let iscale = -127. / max;
    // ggml asserts |iscale * x| <= 2^22 - 1 in nearest_int, so it leaves a
    // finite maximum below 127 / f32::MAX (iscale overflows) undefined. q8_k
    // defines such a block as ggml's all-zero block: every magnitude is below
    // 4e-37, so its exact contribution is below any representable product.
    if !iscale.is_finite() {
        target.fill(0);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if values.len() == QK_K && std::arch::is_x86_feature_detected!("avx2") {
        let (scale, rest) = target.split_at_mut(4);
        let (codes, sums) = rest.split_at_mut(QK_K);
        // SAFETY: runtime detected AVX2; `quantize_block_256` overwrites every
        // byte of `codes` (256) and `sums` (32), so pre-zeroing is unnecessary.
        unsafe { avx2::quantize_block_256(values, iscale, codes, sums) };
        scale.copy_from_slice(&(1. / iscale).to_le_bytes());
        return;
    }
    target.fill(0);
    let (scale, rest) = target.split_at_mut(4);
    let (codes, sums) = rest.split_at_mut(QK_K);
    for (code, &value) in codes.iter_mut().zip(values) {
        *code = nearest_int(iscale * value).min(127) as i8 as u8;
    }
    for (group, sum) in sums.chunks_exact_mut(2).enumerate() {
        let total: i32 = codes[16 * group..16 * group + 16]
            .iter()
            .map(|&code| i32::from(code as i8))
            .sum();
        sum.copy_from_slice(&(total as i16).to_le_bytes());
    }
    scale.copy_from_slice(&(1. / iscale).to_le_bytes());
}

#[inline(always)]
fn activation_scale(block: &[u8]) -> f32 {
    f32::from_le_bytes([block[0], block[1], block[2], block[3]])
}

#[inline(always)]
fn activation_sum(block: &[u8], group: usize) -> i32 {
    i32::from(i16::from_le_bytes([
        block[4 + QK_K + 2 * group],
        block[4 + QK_K + 2 * group + 1],
    ]))
}

#[inline(always)]
fn f16(block: &[u8], at: usize) -> f32 {
    half::f16::from_le_bytes([block[at], block[at + 1]]).to_f32()
}

/// Q4_K minimum correction `M = sum_j min_j * (bsum_2j + bsum_2j+1)`.
#[inline(always)]
fn q4_k_minimum_sum(activation: &[u8], mins: &[u8; 8]) -> i32 {
    (0..8)
        .map(|sub| {
            i32::from(mins[sub])
                * (activation_sum(activation, 2 * sub) + activation_sum(activation, 2 * sub + 1))
        })
        .sum()
}

#[inline(always)]
fn q4_k_scales(weight: &[u8]) -> ([u8; 8], [u8; 8]) {
    // ggml's packed 6-bit unpack: bytes 0..8 become scales, 8..16 minimums.
    const LOW6: u32 = 0x3f3f_3f3f;
    const LOW4: u32 = 0x0f0f_0f0f;
    const LOW2: u32 = 0x0303_0303;
    let word = |at: usize| u32::from_le_bytes(weight[4 + at..8 + at].try_into().unwrap());
    let (w0, w1, w2) = (word(0), word(4), word(8));
    let scales_high = (w2 & LOW4) | (((w0 >> 6) & LOW2) << 4);
    let mins_high = ((w2 >> 4) & LOW4) | (((w1 >> 6) & LOW2) << 4);
    let mut scales = [0u8; 8];
    let mut mins = [0u8; 8];
    scales[..4].copy_from_slice(&(w0 & LOW6).to_le_bytes());
    scales[4..].copy_from_slice(&scales_high.to_le_bytes());
    mins[..4].copy_from_slice(&(w1 & LOW6).to_le_bytes());
    mins[4..].copy_from_slice(&mins_high.to_le_bytes());
    (scales, mins)
}

#[inline(always)]
fn q4_k_combine(weight: &[u8], activation: &[u8], scaled: i32, minimum: i32) -> f32 {
    let d = activation_scale(activation);
    (d * f16(weight, 0)) * scaled as f32 - (d * f16(weight, 2)) * minimum as f32
}

#[inline(always)]
fn q6_k_combine(weight: &[u8], activation: &[u8], scaled: i32) -> f32 {
    (activation_scale(activation) * f16(weight, 208)) * scaled as f32
}

#[inline(always)]
fn q6_k_offset(weight: &[u8], activation: &[u8]) -> i32 {
    (0..16)
        .map(|group| i32::from(weight[192 + group] as i8) * activation_sum(activation, group))
        .sum::<i32>()
        * 32
}

fn q4_k_block_scalar(weight: &[u8], activation: &[u8]) -> (i32, i32) {
    let (scales, mins) = q4_k_scales(weight);
    let codes = &activation[4..4 + QK_K];
    let mut scaled = 0i32;
    for sub in 0..8 {
        let quants = &weight[16 + sub / 2 * 32..][..32];
        let shift = 4 * (sub % 2);
        let dot: i32 = quants
            .iter()
            .zip(&codes[32 * sub..32 * sub + 32])
            .map(|(&packed, &code)| i32::from((packed >> shift) & 15) * i32::from(code as i8))
            .sum();
        scaled += i32::from(scales[sub]) * dot;
    }
    (scaled, q4_k_minimum_sum(activation, &mins))
}

fn q6_k_block_scalar(weight: &[u8], activation: &[u8]) -> i32 {
    let low_bits = &weight[..128];
    let high_bits = &weight[128..192];
    let scales = &weight[192..208];
    let codes = &activation[4..4 + QK_K];
    let mut groups = [0i32; 16];
    for half in 0..2 {
        for lane in 0..32 {
            let high = high_bits[32 * half + lane];
            for quarter in 0..4 {
                let packed = low_bits[64 * half + 32 * (quarter & 1) + lane];
                let low = if quarter < 2 {
                    packed & 15
                } else {
                    packed >> 4
                };
                let quant = i32::from(low | (((high >> (2 * quarter)) & 3) << 4));
                let index = 128 * half + 32 * quarter + lane;
                groups[index / 16] += quant * i32::from(codes[index] as i8);
            }
        }
    }
    let scaled: i32 = groups
        .iter()
        .zip(scales)
        .map(|(&sum, &scale)| sum * i32::from(scale as i8))
        .sum();
    scaled - q6_k_offset(weight, activation)
}

fn q5_k_block_scalar(weight: &[u8], activation: &[u8]) -> (i32, i32) {
    let (scales, mins) = q4_k_scales(weight);
    let high_bits = &weight[16..48];
    let quants = &weight[48..176];
    let codes = &activation[4..4 + QK_K];
    let mut scaled = 0i32;
    for sub in 0..8 {
        let q_slice = &quants[sub / 2 * 32..][..32];
        let shift = 4 * (sub % 2);
        let dot: i32 = (0..32)
            .map(|lane| {
                let low = (q_slice[lane] >> shift) & 15;
                let high = ((high_bits[lane] >> sub) & 1) << 4;
                i32::from(low | high) * i32::from(codes[32 * sub + lane] as i8)
            })
            .sum();
        scaled += i32::from(scales[sub]) * dot;
    }
    (scaled, q4_k_minimum_sum(activation, &mins))
}

pub(super) fn q5_k_row_scalar(weights: &[u8], activations: &[u8]) -> f32 {
    weights
        .chunks_exact(Q5_K_BYTES)
        .zip(activations.chunks_exact(ACTIVATION_BYTES))
        .fold(0., |sum, (weight, activation)| {
            let (scaled, minimum) = q5_k_block_scalar(weight, activation);
            sum + q4_k_combine(weight, activation, scaled, minimum)
        })
}

fn q2_k_row_scalar(weights: &[u8], activations: &[u8]) -> f32 {
    weights
        .chunks_exact(Q2_K_BYTES)
        .zip(activations.chunks_exact(ACTIVATION_BYTES))
        .fold(0., |sum, (weight, activation)| {
            let codes = &activation[4..4 + QK_K];
            let (mut scaled, mut minimum) = (0i32, 0i32);
            for (group, &scale_min) in weight[..16].iter().enumerate() {
                // Each stored 16-byte lane is shared by four 2-bit groups.
                let at = 16 + (group / 8) * 32 + (group % 2) * 16;
                let shift = 2 * (group / 2 % 4);
                let dot: i32 = weight[at..at + 16]
                    .iter()
                    .zip(&codes[group * 16..(group + 1) * 16])
                    .map(|(&w, &a)| i32::from((w >> shift) & 3) * i32::from(a as i8))
                    .sum();
                scaled += i32::from(scale_min & 15) * dot;
                minimum += i32::from(scale_min >> 4) * activation_sum(activation, group);
            }
            let d = activation_scale(activation);
            sum + ((d * f16(weight, 80)) * scaled as f32 - (d * f16(weight, 82)) * minimum as f32)
        })
}

pub(super) fn q4_k_row_scalar(weights: &[u8], activations: &[u8]) -> f32 {
    weights
        .chunks_exact(Q4_K_BYTES)
        .zip(activations.chunks_exact(ACTIVATION_BYTES))
        .fold(0., |sum, (weight, activation)| {
            let (scaled, minimum) = q4_k_block_scalar(weight, activation);
            sum + q4_k_combine(weight, activation, scaled, minimum)
        })
}

pub(super) fn q6_k_row_scalar(weights: &[u8], activations: &[u8]) -> f32 {
    weights
        .chunks_exact(Q6_K_BYTES)
        .zip(activations.chunks_exact(ACTIVATION_BYTES))
        .fold(0., |sum, (weight, activation)| {
            let scaled = q6_k_block_scalar(weight, activation);
            sum + q6_k_combine(weight, activation, scaled)
        })
}

#[cfg(target_arch = "x86_64")]
mod avx2;

#[cfg(target_arch = "x86_64")]
mod avx_vnni;

#[cfg(target_arch = "x86_64")]
mod avx512_vnni;

#[cfg(target_arch = "x86_64")]
fn q4_k_row_avx512_dispatch(weights: &[u8], activations: &[u8]) -> f32 {
    // SAFETY: selected only after runtime AVX-512 VNNI detection.
    unsafe { avx512_vnni::q4_k_row(weights, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q6_k_row_avx512_dispatch(weights: &[u8], activations: &[u8]) -> f32 {
    // SAFETY: selected only after runtime AVX-512 VNNI detection.
    unsafe { avx512_vnni::q6_k_row(weights, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q4_k_tile_avx512_dispatch(weights: [&[u8]; TILE], activations: &[u8]) -> [f32; TILE] {
    // SAFETY: selected only after runtime AVX-512 VNNI detection.
    unsafe { avx512_vnni::q4_k_tile(weights, activations) }
}

#[cfg(target_arch = "x86_64")]
#[cfg(target_arch = "x86_64")]
fn q4_k_rows16_avx512_dispatch(
    g0: &[u8],
    g1: &[u8],
    activations: &[u8],
) -> ([f32; ROWS8], [f32; ROWS8]) {
    // SAFETY: `rows16_dot` verified AVX-512F/BW/VL/VNNI.
    unsafe { avx512_vnni::q4_k_rows16(g0, g1, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q4_k_rows8_avx512_dispatch(group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
    // SAFETY: selected only after runtime AVX-512 VNNI detection.
    unsafe { avx512_vnni::q4_k_rows8(group, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q4_k_rows8_gemm_avx512_dispatch(
    group: &[u8],
    activations: [&[u8]; GEMM_ROWS],
) -> [[f32; ROWS8]; GEMM_ROWS] {
    // SAFETY: selected only after runtime AVX-512 VNNI detection.
    unsafe { avx512_vnni::q4_k_rows8_gemm(group, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q4_k_rows8_gemm8_avx512_dispatch(
    group: &[u8],
    activations: [&[u8]; GEMM_ROWS8],
) -> [[f32; ROWS8]; GEMM_ROWS8] {
    unsafe { avx512_vnni::q4_k_rows8_gemm_m::<GEMM_ROWS8>(group, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q4_k_rows8_gemm16_avx512_dispatch(
    group: &[u8],
    activations: [&[u8]; GEMM_ROWS16],
) -> [[f32; ROWS8]; GEMM_ROWS16] {
    unsafe { avx512_vnni::q4_k_rows8_gemm_m::<GEMM_ROWS16>(group, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q4_k_rows16_gemm4_avx512_dispatch(
    group0: &[u8],
    group1: &[u8],
    activations: [&[u8]; GEMM_ROWS],
) -> [[f32; 2 * ROWS8]; GEMM_ROWS] {
    unsafe { avx512_vnni::q4_k_rows16_gemm_m::<GEMM_ROWS>(group0, group1, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q4_k_rows16_gemm8_avx512_dispatch(
    group0: &[u8],
    group1: &[u8],
    activations: [&[u8]; GEMM_ROWS8],
) -> [[f32; 2 * ROWS8]; GEMM_ROWS8] {
    unsafe { avx512_vnni::q4_k_rows16_gemm_m::<GEMM_ROWS8>(group0, group1, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q4_k_tile_gemm4_avx512_dispatch(
    weights: [&[u8]; TILE],
    activations: [&[u8]; GEMM_ROWS],
) -> [[f32; TILE]; GEMM_ROWS] {
    // SAFETY: selected only after runtime AVX-512 VNNI detection.
    unsafe { avx512_vnni::q4_k_tile_gemm4(weights, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q4_k_tile_gemm8_avx512_dispatch(
    weights: [&[u8]; TILE],
    activations: [&[u8]; GEMM_ROWS8],
) -> [[f32; TILE]; GEMM_ROWS8] {
    unsafe { avx512_vnni::q4_k_tile_gemm_m::<GEMM_ROWS8>(weights, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q4_k_tile_gemm16_avx512_dispatch(
    weights: [&[u8]; TILE],
    activations: [&[u8]; GEMM_ROWS16],
) -> [[f32; TILE]; GEMM_ROWS16] {
    unsafe { avx512_vnni::q4_k_tile_gemm_m::<GEMM_ROWS16>(weights, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q6_k_tile_gemm4_avx512_dispatch(
    weights: [&[u8]; TILE],
    activations: [&[u8]; GEMM_ROWS],
) -> [[f32; TILE]; GEMM_ROWS] {
    // SAFETY: selected only after runtime AVX-512 VNNI detection.
    unsafe { avx512_vnni::q6_k_tile_gemm4(weights, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q6_k_tile_gemm8_avx512_dispatch(
    weights: [&[u8]; TILE],
    activations: [&[u8]; GEMM_ROWS8],
) -> [[f32; TILE]; GEMM_ROWS8] {
    unsafe { avx512_vnni::q6_k_tile_gemm_m::<GEMM_ROWS8>(weights, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q6_k_tile_gemm16_avx512_dispatch(
    weights: [&[u8]; TILE],
    activations: [&[u8]; GEMM_ROWS16],
) -> [[f32; TILE]; GEMM_ROWS16] {
    unsafe { avx512_vnni::q6_k_tile_gemm_m::<GEMM_ROWS16>(weights, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q6_k_tile_gemm4_avx2_dispatch(
    weights: [&[u8]; TILE],
    activations: [&[u8]; GEMM_ROWS],
) -> [[f32; TILE]; GEMM_ROWS] {
    unsafe { avx2::q6_k_tile_gemm4(weights, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q6_k_tile_avx512_dispatch(weights: [&[u8]; TILE], activations: &[u8]) -> [f32; TILE] {
    // SAFETY: selected only after runtime AVX-512 VNNI detection.
    unsafe { avx512_vnni::q6_k_tile(weights, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q4_k_row_avx2_dispatch(weights: &[u8], activations: &[u8]) -> f32 {
    // SAFETY: selected only after runtime AVX2 detection.
    unsafe { avx2::q4_k_row(weights, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q6_k_row_avx2_dispatch(weights: &[u8], activations: &[u8]) -> f32 {
    // SAFETY: selected only after runtime AVX2 detection.
    unsafe { avx2::q6_k_row(weights, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q4_k_rows8_avx_vnni_dispatch(group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
    // SAFETY: selected only after runtime AVX2 + AVX-VNNI detection.
    unsafe { avx_vnni::q4_k_rows8(group, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q4_k_rows16_avx_vnni_dispatch(
    g0: &[u8],
    g1: &[u8],
    activations: &[u8],
) -> ([f32; ROWS8], [f32; ROWS8]) {
    // SAFETY: selected only after runtime AVX2 + AVX-VNNI detection.
    unsafe { avx_vnni::q4_k_rows16(g0, g1, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q4_k_rows8_gemm_avx_vnni_dispatch(
    group: &[u8],
    activations: [&[u8]; GEMM_ROWS],
) -> [[f32; ROWS8]; GEMM_ROWS] {
    // SAFETY: selected only after runtime AVX2 + AVX-VNNI detection.
    unsafe { avx_vnni::q4_k_rows8_gemm(group, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q4_k_tile_avx2_dispatch(weights: [&[u8]; TILE], activations: &[u8]) -> [f32; TILE] {
    // SAFETY: selected only after runtime AVX2 detection.
    unsafe { avx2::q4_k_tile(weights, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q4_k_rows8_avx2_dispatch(group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
    // SAFETY: selected only after runtime AVX2 detection.
    unsafe { avx2::q4_k_rows8(group, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q4_k_rows8_gemm_avx2_dispatch(
    group: &[u8],
    activations: [&[u8]; GEMM_ROWS],
) -> [[f32; ROWS8]; GEMM_ROWS] {
    // SAFETY: selected only after runtime AVX2 detection.
    unsafe { avx2::q4_k_rows8_gemm(group, activations) }
}

#[cfg(target_arch = "x86_64")]
fn q6_k_tile_avx2_dispatch(weights: [&[u8]; TILE], activations: &[u8]) -> [f32; TILE] {
    // SAFETY: selected only after runtime AVX2 detection.
    unsafe { avx2::q6_k_tile(weights, activations) }
}

/// Publishes a packed view only after every activation block was overwritten,
/// including partial-K padding. Parallelizes across rows during prefill.
fn prepare_activations<'a>(
    input: &[f32],
    rows: usize,
    k: usize,
    bytes: &'a mut [u8],
) -> Result<&'a [u8]> {
    let stride = k.div_ceil(QK_K) * ACTIVATION_BYTES;
    if rows >= 8
        && stride > 0
        && rows.saturating_mul(k) >= 32 * 1024
        && crate::task_runtime::caller_has_standard_fp_mode()
    {
        let active_bytes = &mut bytes[..rows * stride];
        let err_slot = std::sync::Mutex::new(None::<nxrt_ep_api::EpError>);
        let run_chunk = |row_start: usize, out_run: &mut [u8]| {
            for (offset, dst) in out_run.chunks_exact_mut(stride).enumerate() {
                let row = row_start + offset;
                if let Err(e) = quantize_row(row, &input[row * k..(row + 1) * k], dst) {
                    let mut guard = err_slot.lock().unwrap();
                    if guard.is_none() {
                        *guard = Some(e);
                    }
                    return;
                }
            }
        };
        if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
            use rayon::prelude::*;
            let tasks = rayon::current_num_threads().max(1).min(rows);
            let rows_per_task = rows.div_ceil(tasks);
            active_bytes
                .par_chunks_mut(rows_per_task * stride)
                .enumerate()
                .for_each(|(task, out_run)| {
                    run_chunk(task * rows_per_task, out_run);
                });
        } else {
            crate::task_runtime::chunk_runs_mut(active_bytes, stride, 1, run_chunk);
        }
        if let Some(e) = err_slot.into_inner().unwrap() {
            return Err(e);
        }
        return Ok(bytes);
    }
    for (row, values) in input.chunks_exact(k).enumerate().take(rows) {
        quantize_row(row, values, &mut bytes[row * stride..(row + 1) * stride])?;
    }
    Ok(bytes)
}

/// Quantize one activation row into `ceil(K/256)` Q8_K blocks.
pub(super) fn quantize_row(row: usize, values: &[f32], target: &mut [u8]) -> Result<()> {
    if let Some(column) = values.iter().position(|value| !value.is_finite()) {
        return Err(error(format!(
            "q8_k projection activation row {row} column {column} is non-finite; select activation_arithmetic='float32' with block_layout_version=1"
        )));
    }
    for (chunk, block) in values
        .chunks(QK_K)
        .zip(target.chunks_exact_mut(ACTIVATION_BYTES))
    {
        quantize_block(chunk, block);
        #[cfg(test)]
        super::ACTIVATION_CONVERSIONS.with(|v| v.set(v.get() + 1));
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn project(
    format: BlockFormat,
    packed: &[u8],
    input: &[f32],
    rows: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
    scratch: &mut ProjectionScratch<'_>,
    output: &mut [f32],
) -> Result<()> {
    project_with(
        format, packed, None, input, rows, k, n, bias, scratch, output,
    )
}

/// [`project`] with a persistent [`repack_q4_k_rows8`] form of `packed`:
/// 8-aligned full groups use the rows8 kernel, remaining features use the
/// original tiled/row dots. Outputs are bit-identical to [`project`].
#[allow(clippy::too_many_arguments)]
pub(super) fn project_rows8(
    format: BlockFormat,
    packed: &[u8],
    rows8: &[u8],
    input: &[f32],
    rows: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
    scratch: &mut ProjectionScratch<'_>,
    output: &mut [f32],
) -> Result<()> {
    let k_fmt = KFormat::from_format(format)?;
    let expected_bytes = match k_fmt {
        KFormat::Q2K => None,
        KFormat::Q4K => q4_k_rows8_bytes(k, n),
        KFormat::Q5K => super::q5_k_rows8::q5_k_rows8_bytes(k, n),
        KFormat::Q6K => super::q6_k_rows8::q6_k_rows8_bytes(k, n),
    };
    if expected_bytes != Some(rows8.len()) {
        return Err(error(format!(
            "q8_k rows8 projection requires a gguf:q4_k, gguf:q5_k, or gguf:q6_k weight and its {}-byte repack for K={k}, N={n}, got format {format:?} and {} bytes; repack with rows8 or use the original layout",
            expected_bytes.unwrap_or(0),
            rows8.len()
        )));
    }
    project_with(
        format,
        packed,
        Some(rows8),
        input,
        rows,
        k,
        n,
        bias,
        scratch,
        output,
    )
}

#[allow(clippy::too_many_arguments)]
fn project_with(
    format: BlockFormat,
    packed: &[u8],
    rows8: Option<&[u8]>,
    input: &[f32],
    rows: usize,
    k: usize,
    n: usize,
    bias: Option<&[f32]>,
    scratch: &mut ProjectionScratch<'_>,
    output: &mut [f32],
) -> Result<()> {
    let format = KFormat::from_format(format)?;
    let blocks = k.div_ceil(QK_K);
    let stride = blocks
        .checked_mul(format.bytes())
        .ok_or_else(|| error("q8_k packed weight row byte count overflows; reduce K"))?;
    if rows.checked_mul(k) != Some(input.len())
        || n.checked_mul(stride) != Some(packed.len())
        || rows.checked_mul(n) != Some(output.len())
        || bias.is_some_and(|b| b.len() != n)
    {
        return Err(error(format!(
            "q8_k projection storage does not match rows={rows}, K={k}, N={n}; supply exact activation, packed weight, output and bias lengths"
        )));
    }
    let (_, activation_bytes) = geometry(rows, k, n)?;
    let (_, activation_storage) = scratch.split_initialized_bytes(0, activation_bytes)?;
    if output.is_empty() {
        return Ok(());
    }
    if k == 0 {
        for row in output.chunks_exact_mut(n) {
            for (feature, value) in row.iter_mut().enumerate() {
                *value = bias.map_or(0., |bias| bias[feature]);
            }
        }
        return Ok(());
    }
    let activations = prepare_activations(input, rows, k, activation_storage)?;
    let activation_stride = blocks * ACTIVATION_BYTES;
    let dot = super::IntegerRowDot {
        kind: super::IntegerKind::Q8K(format),
    };
    let bias_of = |feature: usize| bias.map_or(0., |bias| bias[feature]);
    super::dispatch_row_major_columns(output, rows, n, &|first, count, out_ptr| {
        let emit = |row: usize, feature: usize, val: f32| {
            // SAFETY: each shard owns disjoint column range `first..first+count`
            // across all `0..rows` within `output[row * n + feature]`.
            unsafe {
                *out_ptr.add(row * n + feature) = val + bias_of(feature);
            }
        };
        if let Some(rows8) = rows8 {
            dot.strip_rows8(
                packed,
                rows8,
                stride,
                n,
                activations,
                activation_stride,
                rows,
                first..first + count,
                emit,
            )
        } else {
            dot.strip(
                packed,
                stride,
                activations,
                activation_stride,
                rows,
                first..first + count,
                emit,
            )
        }
    })?;
    if rows8.is_some() {
        nxrt_ep_api::record_kernel_variant!(
            "packed_projection.q8_k.rows8",
            "Q8_K activations against persistent 8-row Q4_K repack (4-row prefill tiles, row tails): rows={rows}, K={k}, N={n}"
        );
    } else {
        nxrt_ep_api::record_kernel_variant!(
            "packed_projection.q8_k",
            "Q8_K activation integer super-block dots: format={format:?}, rows={rows}, K={k}, N={n}"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests;
