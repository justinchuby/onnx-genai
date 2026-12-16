//! Explicit `activation_arithmetic='q8_k'`: ggml Q8_K activations against
//! Q4_K/Q6_K super-block weights.
//!
//! Each 256-value activation block stores `d: f32`, 256 `i8` codes and 16
//! `i16` sums of consecutive 16-code groups (292 bytes, ggml `block_q8_K`).
//! Quantization follows ggml `quantize_row_q8_K_ref`: the first value with the
//! largest magnitude supplies `max`, `iscale = -127 / max`, codes are
//! `min(127, nearest_int(iscale * x))` with ties to even, and `d = 1 / iscale`.
//!
//! A weight super-block contributes exact `i32` integer sums combined once
//! with f32 scales: Q4_K adds `(a.d * w.d) * S - (a.d * w.dmin) * M` and Q6_K
//! adds `(a.d * w.d) * S`, accumulated over super-blocks in K order. Scalar
//! and AVX2 implementations compute identical integers and identical f32
//! operation sequences, so they produce bit-identical outputs.
use super::super::block_quantized_matmul::BlockFormat;
use super::super::decoded_projection::ProjectionScratch;
use super::error;
use onnx_runtime_ep_api::Result;

pub(super) const QK_K: usize = 256;
pub(super) const ACTIVATION_BYTES: usize = 4 + QK_K + 32;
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
    if num_groups >= 16
        && crate::kernels::decoded_projection::active_projection_pool_width() > 1
        && !crate::kernels::decoded_projection::in_explicit_rayon_pool()
    {
        #[derive(Clone, Copy)]
        struct SendMutU8(*mut u8);
        // SAFETY: each group writes strictly disjoint `[g * group_stride..(g + 1) * group_stride]`.
        unsafe impl Send for SendMutU8 {}
        unsafe impl Sync for SendMutU8 {}

        let dst_base = SendMutU8(target.as_mut_ptr());
        let grain = (num_groups / 32).max(1);
        crate::task_runtime::for_each_range(num_groups, grain, |start, end| {
            let p = dst_base;
            for g in start..end {
                // SAFETY: `g < num_groups` and ranges are disjoint across tasks.
                let group = unsafe {
                    std::slice::from_raw_parts_mut(p.0.add(g * group_stride), group_stride)
                };
                repack_group(g, group);
            }
        });
    } else {
        for (group_index, group) in target.chunks_exact_mut(group_stride).enumerate() {
            repack_group(group_index, group);
        }
    }
    Ok(())
}

#[inline(always)]
fn rows8_f32(block: &[u8], at: usize) -> f32 {
    f32::from_le_bytes([block[at], block[at + 1], block[at + 2], block[at + 3]])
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
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("avx512vl")
        && std::arch::is_x86_feature_detected!("avx512vnni")
}

pub(super) fn rows8_dot() -> Rows8Dot {
    #[cfg(target_arch = "x86_64")]
    {
        if has_avx512_vnni() {
            return q4_k_rows8_avx512_dispatch;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            return q4_k_rows8_avx2_dispatch;
        }
    }
    q4_k_rows8_scalar
}

pub(super) fn rows16_dot() -> Option<Rows16Dot> {
    #[cfg(target_arch = "x86_64")]
    if has_avx512_vnni() {
        return Some(q4_k_rows16_avx512_dispatch);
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
    Q4K,
    Q5K,
    Q6K,
}

impl KFormat {
    pub(super) fn from_format(format: BlockFormat) -> Result<Self> {
        use onnx_runtime_ir::dequantize_packed::Format;
        match format {
            BlockFormat::Onnx(Format::Q4K) => Ok(Self::Q4K),
            BlockFormat::Q5K | BlockFormat::Onnx(Format::Q5K) => Ok(Self::Q5K),
            BlockFormat::Q6K | BlockFormat::Onnx(Format::Q6K) => Ok(Self::Q6K),
            _ => Err(error(format!(
                "activation_arithmetic='q8_k' does not implement weight format {format:?}; use gguf:q4_k, gguf:q5_k, or gguf:q6_k weights, or select activation_arithmetic='float32' with block_layout_version=1"
            ))),
        }
    }

    fn bytes(self) -> usize {
        match self {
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
                    Self::Q4K => q4_k_row_avx512_dispatch,
                    Self::Q5K => q5_k_row_scalar,
                    Self::Q6K => q6_k_row_avx512_dispatch,
                };
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return match self {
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
                    Self::Q5K => self.scalar_tile_dot(),
                    Self::Q6K => q6_k_tile_avx512_dispatch,
                };
            }
            if std::arch::is_x86_feature_detected!("avx2") {
                return match self {
                    Self::Q4K => q4_k_tile_avx2_dispatch,
                    Self::Q5K => self.scalar_tile_dot(),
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
                    Self::Q5K => None,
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
                Self::Q5K => None,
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
                Self::Q5K => None,
                Self::Q6K => Some(q6_k_tile_gemm16_avx512_dispatch),
            };
        }
        None
    }

    pub(super) fn scalar_tile_dot(self) -> TileDot {
        match self {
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
mod avx2 {
    use super::*;
    use std::arch::x86_64::*;

    #[inline(always)]
    unsafe fn load(bytes: &[u8], at: usize) -> __m256i {
        debug_assert!(at + 32 <= bytes.len());
        // SAFETY: callers pass in-bounds 32-byte windows of fixed-size blocks.
        unsafe { _mm256_loadu_si256(bytes.as_ptr().add(at).cast()) }
    }

    #[inline(always)]
    unsafe fn horizontal_sum(value: __m256i) -> i32 {
        // SAFETY: only reached from AVX2 kernels selected by runtime detection.
        unsafe {
            let sum = _mm_add_epi32(
                _mm256_castsi256_si128(value),
                _mm256_extracti128_si256::<1>(value),
            );
            let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b0100_1110>(sum));
            let sum = _mm_add_epi32(sum, _mm_shuffle_epi32::<0b1011_0001>(sum));
            _mm_cvtsi128_si32(sum)
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn q4_k_row(weights: &[u8], activations: &[u8]) -> f32 {
        let mut sum = 0f32;
        let nibbles = _mm256_set1_epi8(0x0f);
        for (weight, activation) in weights
            .chunks_exact(Q4_K_BYTES)
            .zip(activations.chunks_exact(ACTIVATION_BYTES))
        {
            let (scales, mins) = q4_k_scales(weight);
            let mut accumulator = _mm256_setzero_si256();
            for pair in 0..4 {
                // SAFETY: the 144-byte Q4_K block holds 128 quant bytes at 16
                // and the 292-byte activation block 256 codes at 4.
                let packed = unsafe { load(weight, 16 + 32 * pair) };
                let low = _mm256_and_si256(packed, nibbles);
                let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                let first = unsafe { load(activation, 4 + 64 * pair) };
                let second = unsafe { load(activation, 4 + 64 * pair + 32) };
                let first = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(low, first),
                    _mm256_set1_epi16(i16::from(scales[2 * pair])),
                );
                let second = _mm256_madd_epi16(
                    _mm256_maddubs_epi16(high, second),
                    _mm256_set1_epi16(i16::from(scales[2 * pair + 1])),
                );
                accumulator = _mm256_add_epi32(accumulator, _mm256_add_epi32(first, second));
            }
            let scaled = unsafe { horizontal_sum(accumulator) };
            let minimum = q4_k_minimum_sum(activation, &mins);
            sum += q4_k_combine(weight, activation, scaled, minimum);
        }
        sum
    }

    /// One persistent rows8 group against one activation row. Each activation
    /// code window is loaded once for eight rows; pre-unpacked scales and
    /// pre-widened f32 `d`/`dmin` remove per-row unpacking, and the eight
    /// integer sums and combines run as single vectors. Per lane the integers
    /// equal [`q4_k_row`]'s and the f32 sequence is
    /// `sum + ((a.d*d)*S - (a.d*dmin)*M)` with separate (unfused) roundings,
    /// so results are bit-identical.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn q4_k_rows8(group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
        let nibbles = _mm256_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let mut sums = _mm256_setzero_ps();
        for (block, activation) in group
            .chunks_exact(Q4_K_ROWS8_BYTES)
            .zip(activations.chunks_exact(ACTIVATION_BYTES))
        {
            let mut scaled = _mm256_setzero_si256();
            for pair in 0..4 {
                let mut acc_lo = _mm256_setzero_si256();
                let mut acc_hi = _mm256_setzero_si256();
                let off = 4 + 64 * pair;
                for t in 0..8 {
                    let packed = unsafe { load(block, ROWS8_QUANTS + (pair * 8 + t) * 32) };
                    let low = _mm256_and_si256(packed, nibbles);
                    let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                    let a_lo = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(activation.as_ptr().add(off + 4 * t).cast())
                    });
                    let a_hi = _mm256_set1_epi32(unsafe {
                        std::ptr::read_unaligned(activation.as_ptr().add(off + 32 + 4 * t).cast())
                    });
                    acc_lo = _mm256_add_epi32(
                        acc_lo,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(low, a_lo), ones),
                    );
                    acc_hi = _mm256_add_epi32(
                        acc_hi,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(high, a_hi), ones),
                    );
                }
                let s_lo = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(block.as_ptr().add(ROWS8_SCALES + 16 * pair).cast())
                });
                let s_hi = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(block.as_ptr().add(ROWS8_SCALES + 16 * pair + 8).cast())
                });
                scaled = _mm256_add_epi32(scaled, _mm256_mullo_epi32(acc_lo, s_lo));
                scaled = _mm256_add_epi32(scaled, _mm256_mullo_epi32(acc_hi, s_hi));
            }
            // SAFETY: the 16 i16 group sums occupy activation bytes 260..292.
            let pair_sums = _mm256_madd_epi16(unsafe { load(activation, 4 + QK_K) }, ones);
            let mut minimum = _mm256_setzero_si256();
            for sub in 0..8 {
                // SAFETY: 8 minimum bytes per sub-block lie within 128..192.
                let mins = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(block.as_ptr().add(ROWS8_MINS + 8 * sub).cast())
                });
                let sum = _mm256_permutevar8x32_epi32(pair_sums, _mm256_set1_epi32(sub as i32));
                minimum = _mm256_add_epi32(minimum, _mm256_mullo_epi32(mins, sum));
            }
            let d_act = _mm256_set1_ps(activation_scale(activation));
            // SAFETY: f32 d at 0..32 and dmin at 32..64 of the group block.
            let (d, dmin) = unsafe {
                (
                    _mm256_loadu_ps(block.as_ptr().cast()),
                    _mm256_loadu_ps(block.as_ptr().add(32).cast()),
                )
            };
            let term = _mm256_sub_ps(
                _mm256_mul_ps(_mm256_mul_ps(d_act, d), _mm256_cvtepi32_ps(scaled)),
                _mm256_mul_ps(_mm256_mul_ps(d_act, dmin), _mm256_cvtepi32_ps(minimum)),
            );
            sums = _mm256_add_ps(sums, term);
        }
        let mut out = [0f32; ROWS8];
        // SAFETY: `out` holds exactly eight f32 lanes.
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sums) };
        out
    }

    /// One rows8 group against `GEMM_ROWS` activation rows over the 4-byte
    /// interleaved layout: each packed 32-byte quant slice is unpacked once and
    /// feeds all 4 activation rows with zero horizontal reductions.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn q4_k_rows8_gemm(
        group: &[u8],
        activations: [&[u8]; GEMM_ROWS],
    ) -> [[f32; ROWS8]; GEMM_ROWS] {
        let nibbles = _mm256_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let mut sums = [_mm256_setzero_ps(); GEMM_ROWS];
        for (index, block) in group.chunks_exact(Q4_K_ROWS8_BYTES).enumerate() {
            let rows: [&[u8]; GEMM_ROWS] = std::array::from_fn(|row| {
                &activations[row][index * ACTIVATION_BYTES..][..ACTIVATION_BYTES]
            });
            let mut scaled = [_mm256_setzero_si256(); GEMM_ROWS];
            for pair in 0..4 {
                let mut acc_lo = [_mm256_setzero_si256(); GEMM_ROWS];
                let mut acc_hi = [_mm256_setzero_si256(); GEMM_ROWS];
                let off = 4 + 64 * pair;
                for t in 0..8 {
                    let packed = unsafe { load(block, ROWS8_QUANTS + (pair * 8 + t) * 32) };
                    let low = _mm256_and_si256(packed, nibbles);
                    let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                    for r in 0..GEMM_ROWS {
                        let a_lo = _mm256_set1_epi32(unsafe {
                            std::ptr::read_unaligned(rows[r].as_ptr().add(off + 4 * t).cast())
                        });
                        let a_hi = _mm256_set1_epi32(unsafe {
                            std::ptr::read_unaligned(rows[r].as_ptr().add(off + 32 + 4 * t).cast())
                        });
                        acc_lo[r] = _mm256_add_epi32(
                            acc_lo[r],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(low, a_lo), ones),
                        );
                        acc_hi[r] = _mm256_add_epi32(
                            acc_hi[r],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(high, a_hi), ones),
                        );
                    }
                }
                let s_lo = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(block.as_ptr().add(ROWS8_SCALES + 16 * pair).cast())
                });
                let s_hi = _mm256_cvtepu8_epi32(unsafe {
                    _mm_loadl_epi64(block.as_ptr().add(ROWS8_SCALES + 16 * pair + 8).cast())
                });
                for r in 0..GEMM_ROWS {
                    scaled[r] = _mm256_add_epi32(scaled[r], _mm256_mullo_epi32(acc_lo[r], s_lo));
                    scaled[r] = _mm256_add_epi32(scaled[r], _mm256_mullo_epi32(acc_hi[r], s_hi));
                }
            }
            let (d, dmin) = unsafe {
                (
                    _mm256_loadu_ps(block.as_ptr().cast()),
                    _mm256_loadu_ps(block.as_ptr().add(32).cast()),
                )
            };
            for ((total, sc), activation) in sums.iter_mut().zip(scaled).zip(rows) {
                let pair_sums = _mm256_madd_epi16(unsafe { load(activation, 4 + QK_K) }, ones);
                let mut minimum = _mm256_setzero_si256();
                for sub in 0..8 {
                    let mins = _mm256_cvtepu8_epi32(unsafe {
                        _mm_loadl_epi64(block.as_ptr().add(ROWS8_MINS + 8 * sub).cast())
                    });
                    let sum = _mm256_permutevar8x32_epi32(pair_sums, _mm256_set1_epi32(sub as i32));
                    minimum = _mm256_add_epi32(minimum, _mm256_mullo_epi32(mins, sum));
                }
                let d_act = _mm256_set1_ps(activation_scale(activation));
                let term = _mm256_sub_ps(
                    _mm256_mul_ps(_mm256_mul_ps(d_act, d), _mm256_cvtepi32_ps(sc)),
                    _mm256_mul_ps(_mm256_mul_ps(d_act, dmin), _mm256_cvtepi32_ps(minimum)),
                );
                *total = _mm256_add_ps(*total, term);
            }
        }
        let mut out = [[0f32; ROWS8]; GEMM_ROWS];
        for (target, sum) in out.iter_mut().zip(sums) {
            // SAFETY: each target holds exactly eight f32 lanes.
            unsafe { _mm256_storeu_ps(target.as_mut_ptr(), sum) };
        }
        out
    }

    /// `TILE` output rows against one activation row: each activation code
    /// window is loaded once and feeds every row's accumulator (the llama.cpp
    /// multi-output GEMV structure). Per row, the integer sums and the f32
    /// combine sequence equal [`q4_k_row`], so results are bit-identical.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn q4_k_tile(weights: [&[u8]; TILE], activations: &[u8]) -> [f32; TILE] {
        let mut sums = [0f32; TILE];
        let nibbles = _mm256_set1_epi8(0x0f);
        for (block, activation) in activations.chunks_exact(ACTIVATION_BYTES).enumerate() {
            let blocks: [&[u8]; TILE] = std::array::from_fn(|row| {
                &weights[row][block * Q4_K_BYTES..(block + 1) * Q4_K_BYTES]
            });
            let unpacked: [([u8; 8], [u8; 8]); TILE] =
                std::array::from_fn(|row| q4_k_scales(blocks[row]));
            let mut accumulators = [_mm256_setzero_si256(); TILE];
            for pair in 0..4 {
                // SAFETY: fixed-size Q4_K and Q8_K blocks as in `q4_k_row`.
                let first = unsafe { load(activation, 4 + 64 * pair) };
                let second = unsafe { load(activation, 4 + 64 * pair + 32) };
                for row in 0..TILE {
                    let packed = unsafe { load(blocks[row], 16 + 32 * pair) };
                    let low = _mm256_and_si256(packed, nibbles);
                    let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                    let scales = &unpacked[row].0;
                    let first = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(low, first),
                        _mm256_set1_epi16(i16::from(scales[2 * pair])),
                    );
                    let second = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(high, second),
                        _mm256_set1_epi16(i16::from(scales[2 * pair + 1])),
                    );
                    accumulators[row] =
                        _mm256_add_epi32(accumulators[row], _mm256_add_epi32(first, second));
                }
            }
            for row in 0..TILE {
                let scaled = unsafe { horizontal_sum(accumulators[row]) };
                let minimum = q4_k_minimum_sum(activation, &unpacked[row].1);
                sums[row] += q4_k_combine(blocks[row], activation, scaled, minimum);
            }
        }
        sums
    }

    /// Q6_K counterpart of [`q4_k_tile`], bit-identical to [`q6_k_row`].
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn q6_k_tile(weights: [&[u8]; TILE], activations: &[u8]) -> [f32; TILE] {
        let mut sums = [0f32; TILE];
        let nibbles = _mm256_set1_epi8(0x0f);
        let pairs = _mm256_set1_epi8(3);
        for (block, activation) in activations.chunks_exact(ACTIVATION_BYTES).enumerate() {
            let blocks: [&[u8]; TILE] = std::array::from_fn(|row| {
                &weights[row][block * Q6_K_BYTES..(block + 1) * Q6_K_BYTES]
            });
            let mut accumulators = [_mm256_setzero_si256(); TILE];
            for half in 0..2 {
                // SAFETY: fixed-size Q6_K and Q8_K blocks as in `q6_k_row`.
                let codes: [__m256i; 4] = std::array::from_fn(|quarter| unsafe {
                    load(activation, 4 + 128 * half + 32 * quarter)
                });
                for row in 0..TILE {
                    let weight = blocks[row];
                    let scales = &weight[192..208];
                    let low0 = unsafe { load(weight, 64 * half) };
                    let low1 = unsafe { load(weight, 64 * half + 32) };
                    let high = unsafe { load(weight, 128 + 32 * half) };
                    let quants = [
                        _mm256_or_si256(
                            _mm256_and_si256(low0, nibbles),
                            _mm256_slli_epi16::<4>(_mm256_and_si256(high, pairs)),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(low1, nibbles),
                            _mm256_slli_epi16::<4>(_mm256_and_si256(
                                _mm256_srli_epi16::<2>(high),
                                pairs,
                            )),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(low0), nibbles),
                            _mm256_slli_epi16::<4>(_mm256_and_si256(
                                _mm256_srli_epi16::<4>(high),
                                pairs,
                            )),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(low1), nibbles),
                            _mm256_slli_epi16::<4>(_mm256_and_si256(
                                _mm256_srli_epi16::<6>(high),
                                pairs,
                            )),
                        ),
                    ];
                    for (quarter, quant) in quants.into_iter().enumerate() {
                        let group = 8 * half + 2 * quarter;
                        let scale = _mm256_set_m128i(
                            _mm_set1_epi16(i16::from(scales[group + 1] as i8)),
                            _mm_set1_epi16(i16::from(scales[group] as i8)),
                        );
                        accumulators[row] = _mm256_add_epi32(
                            accumulators[row],
                            _mm256_madd_epi16(_mm256_maddubs_epi16(quant, codes[quarter]), scale),
                        );
                    }
                }
            }
            for row in 0..TILE {
                let scaled = unsafe { horizontal_sum(accumulators[row]) }
                    - q6_k_offset(blocks[row], activation);
                sums[row] += q6_k_combine(blocks[row], activation, scaled);
            }
        }
        sums
    }

    /// Vectorized 256-element Q8_K block quantization, 0-ULP bit-identical to
    /// the scalar `nearest_int(iscale * value).min(127)` loop and 16-byte sums.
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn quantize_block_256(
        values: &[f32],
        iscale: f32,
        codes: &mut [u8],
        sums: &mut [u8],
    ) {
        debug_assert_eq!(values.len(), QK_K);
        debug_assert_eq!(codes.len(), QK_K);
        debug_assert_eq!(sums.len(), 32);
        let v_iscale = _mm256_set1_ps(iscale);
        let v_magic = _mm256_set1_ps(12_582_912.0f32);
        let v_mask = _mm256_set1_epi32(0x007f_ffff);
        let v_bias = _mm256_set1_epi32(0x0040_0000);
        let v_max = _mm256_set1_epi32(127);
        let ones128 = _mm_set1_epi8(1);
        let ones16 = _mm_set1_epi16(1);
        for group in 0..16 {
            let base = group * 16;
            let f0 = unsafe { _mm256_loadu_ps(values.as_ptr().add(base)) };
            let f1 = unsafe { _mm256_loadu_ps(values.as_ptr().add(base + 8)) };
            let r0 = _mm256_castps_si256(_mm256_add_ps(_mm256_mul_ps(f0, v_iscale), v_magic));
            let r1 = _mm256_castps_si256(_mm256_add_ps(_mm256_mul_ps(f1, v_iscale), v_magic));
            let q0 = _mm256_min_epi32(
                _mm256_sub_epi32(_mm256_and_si256(r0, v_mask), v_bias),
                v_max,
            );
            let q1 = _mm256_min_epi32(
                _mm256_sub_epi32(_mm256_and_si256(r1, v_mask), v_bias),
                v_max,
            );
            let p16_lo = _mm_packs_epi32(
                _mm256_castsi256_si128(q0),
                _mm256_extracti128_si256::<1>(q0),
            );
            let p16_hi = _mm_packs_epi32(
                _mm256_castsi256_si128(q1),
                _mm256_extracti128_si256::<1>(q1),
            );
            let p8 = _mm_packs_epi16(p16_lo, p16_hi);
            unsafe { _mm_storeu_si128(codes.as_mut_ptr().add(base).cast(), p8) };
            let s16 = _mm_maddubs_epi16(ones128, p8);
            let s32 = _mm_madd_epi16(s16, ones16);
            let s32 = _mm_add_epi32(s32, _mm_shuffle_epi32::<0b0100_1110>(s32));
            let s32 = _mm_add_epi32(s32, _mm_shuffle_epi32::<0b1011_0001>(s32));
            let total = _mm_cvtsi128_si32(s32) as i16;
            sums[2 * group..2 * group + 2].copy_from_slice(&total.to_le_bytes());
        }
    }

    /// Four activation rows against four Q6_K weight rows (AVX2 fallback).
    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn q6_k_tile_gemm4(
        weights: [&[u8]; TILE],
        activations: [&[u8]; GEMM_ROWS],
    ) -> [[f32; TILE]; GEMM_ROWS] {
        let mut sums = [[0f32; TILE]; GEMM_ROWS];
        let nibbles = _mm256_set1_epi8(0x0f);
        let pairs = _mm256_set1_epi8(3);
        let blocks = activations[0].len() / ACTIVATION_BYTES;
        for block in 0..blocks {
            let act_blocks: [&[u8]; GEMM_ROWS] = std::array::from_fn(|r| {
                &activations[r][block * ACTIVATION_BYTES..(block + 1) * ACTIVATION_BYTES]
            });
            let w_blocks: [&[u8]; TILE] = std::array::from_fn(|row| {
                &weights[row][block * Q6_K_BYTES..(block + 1) * Q6_K_BYTES]
            });
            for row in 0..TILE {
                let weight = w_blocks[row];
                let scales = &weight[192..208];
                let mut accs = [_mm256_setzero_si256(); GEMM_ROWS];
                for half in 0..2 {
                    let low0 = unsafe { load(weight, 64 * half) };
                    let low1 = unsafe { load(weight, 64 * half + 32) };
                    let high = unsafe { load(weight, 128 + 32 * half) };
                    let quants = [
                        _mm256_or_si256(
                            _mm256_and_si256(low0, nibbles),
                            _mm256_slli_epi16::<4>(_mm256_and_si256(high, pairs)),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(low1, nibbles),
                            _mm256_slli_epi16::<4>(_mm256_and_si256(
                                _mm256_srli_epi16::<2>(high),
                                pairs,
                            )),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(low0), nibbles),
                            _mm256_slli_epi16::<4>(_mm256_and_si256(
                                _mm256_srli_epi16::<4>(high),
                                pairs,
                            )),
                        ),
                        _mm256_or_si256(
                            _mm256_and_si256(_mm256_srli_epi16::<4>(low1), nibbles),
                            _mm256_slli_epi16::<4>(_mm256_and_si256(
                                _mm256_srli_epi16::<6>(high),
                                pairs,
                            )),
                        ),
                    ];
                    for (quarter, quant) in quants.into_iter().enumerate() {
                        let group = 8 * half + 2 * quarter;
                        let scale = _mm256_set_m128i(
                            _mm_set1_epi16(i16::from(scales[group + 1] as i8)),
                            _mm_set1_epi16(i16::from(scales[group] as i8)),
                        );
                        for (acc, act) in accs.iter_mut().zip(act_blocks) {
                            let codes = unsafe { load(act, 4 + 128 * half + 32 * quarter) };
                            *acc = _mm256_add_epi32(
                                *acc,
                                _mm256_madd_epi16(_mm256_maddubs_epi16(quant, codes), scale),
                            );
                        }
                    }
                }
                for r in 0..GEMM_ROWS {
                    let scaled =
                        unsafe { horizontal_sum(accs[r]) } - q6_k_offset(weight, act_blocks[r]);
                    sums[r][row] += q6_k_combine(weight, act_blocks[r], scaled);
                }
            }
        }
        sums
    }

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn q6_k_row(weights: &[u8], activations: &[u8]) -> f32 {
        let mut sum = 0f32;
        let nibbles = _mm256_set1_epi8(0x0f);
        let pairs = _mm256_set1_epi8(3);
        for (weight, activation) in weights
            .chunks_exact(Q6_K_BYTES)
            .zip(activations.chunks_exact(ACTIVATION_BYTES))
        {
            let scales = &weight[192..208];
            let mut accumulator = _mm256_setzero_si256();
            for half in 0..2 {
                // SAFETY: the 210-byte Q6_K block holds 128 low bytes, then 64
                // high-bit bytes; activation codes occupy bytes 4..260.
                let low0 = unsafe { load(weight, 64 * half) };
                let low1 = unsafe { load(weight, 64 * half + 32) };
                let high = unsafe { load(weight, 128 + 32 * half) };
                let quants = [
                    _mm256_or_si256(
                        _mm256_and_si256(low0, nibbles),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(high, pairs)),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(low1, nibbles),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(
                            _mm256_srli_epi16::<2>(high),
                            pairs,
                        )),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(low0), nibbles),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(
                            _mm256_srli_epi16::<4>(high),
                            pairs,
                        )),
                    ),
                    _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(low1), nibbles),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(
                            _mm256_srli_epi16::<6>(high),
                            pairs,
                        )),
                    ),
                ];
                for (quarter, quant) in quants.into_iter().enumerate() {
                    let codes = unsafe { load(activation, 4 + 128 * half + 32 * quarter) };
                    let group = 8 * half + 2 * quarter;
                    let scale = _mm256_set_m128i(
                        _mm_set1_epi16(i16::from(scales[group + 1] as i8)),
                        _mm_set1_epi16(i16::from(scales[group] as i8)),
                    );
                    accumulator = _mm256_add_epi32(
                        accumulator,
                        _mm256_madd_epi16(_mm256_maddubs_epi16(quant, codes), scale),
                    );
                }
            }
            let scaled = unsafe { horizontal_sum(accumulator) } - q6_k_offset(weight, activation);
            sum += q6_k_combine(weight, activation, scaled);
        }
        sum
    }
}

#[cfg(target_arch = "x86_64")]
mod avx512_vnni {
    use super::*;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx512f")]
    unsafe fn load512(bytes: &[u8], at: usize) -> __m512i {
        debug_assert!(at + 64 <= bytes.len());
        unsafe { _mm512_loadu_si512(bytes.as_ptr().add(at).cast()) }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load256(bytes: &[u8], at: usize) -> __m256i {
        debug_assert!(at + 32 <= bytes.len());
        unsafe { _mm256_loadu_si256(bytes.as_ptr().add(at).cast()) }
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn pack_scales_pair_i16(s_lo: u8, s_hi: u8) -> __m512i {
        _mm512_inserti64x4::<1>(
            _mm512_castsi256_si512(_mm256_set1_epi16(i16::from(s_lo))),
            _mm256_set1_epi16(i16::from(s_hi)),
        )
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn pack_q6_scales4_i16(scales: &[u8], base: usize) -> __m512i {
        let s0 = _mm_set1_epi16(i16::from(scales[base] as i8));
        let s1 = _mm_set1_epi16(i16::from(scales[base + 1] as i8));
        let s2 = _mm_set1_epi16(i16::from(scales[base + 2] as i8));
        let s3 = _mm_set1_epi16(i16::from(scales[base + 3] as i8));
        let lo = _mm256_set_m128i(s1, s0);
        let hi = _mm256_set_m128i(s3, s2);
        _mm512_inserti64x4::<1>(_mm512_castsi256_si512(lo), hi)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl")]
    unsafe fn fold512_to_256(v: __m512i) -> __m256i {
        _mm256_add_epi32(_mm512_castsi512_si256(v), _mm512_extracti64x4_epi64::<1>(v))
    }

    /// Horizontally sum four 8-lane `i32` vectors into one 4-lane `i32` vector
    /// using 1-uop `unpack`/`add` ops (avoiding 3-uop `hadd_epi32`).
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn hsum4_256_to_128(a0: __m256i, a1: __m256i, a2: __m256i, a3: __m256i) -> __m128i {
        let s01 = _mm256_add_epi32(_mm256_unpacklo_epi32(a0, a1), _mm256_unpackhi_epi32(a0, a1));
        let s23 = _mm256_add_epi32(_mm256_unpacklo_epi32(a2, a3), _mm256_unpackhi_epi32(a2, a3));
        let sum256 = _mm256_add_epi32(
            _mm256_unpacklo_epi64(s01, s23),
            _mm256_unpackhi_epi64(s01, s23),
        );
        _mm_add_epi32(
            _mm256_castsi256_si128(sum256),
            _mm256_extracti128_si256::<1>(sum256),
        )
    }

    /// Load a Q4_K rows8 block's 8×8 `mins` matrix as 4 `[__m256i]` pairs,
    /// where `mins_pairs[p]` holds `16 × i16` interleaved
    /// `[mins[2p][lane], mins[2p+1][lane]]` for `lane = 0..8`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn load_rows8_mins_pairs(block: &[u8]) -> [__m256i; 4] {
        std::array::from_fn(|p| {
            let m0 = unsafe { _mm_loadl_epi64(block.as_ptr().add(ROWS8_MINS + 16 * p).cast()) };
            let m1 = unsafe { _mm_loadl_epi64(block.as_ptr().add(ROWS8_MINS + 16 * p + 8).cast()) };
            _mm256_cvtepu8_epi16(_mm_unpacklo_epi8(m0, m1))
        })
    }

    /// Compute 8-lane Q4_K `minimum` sums via 4 `vpdpwssd` instructions.
    #[inline]
    #[target_feature(enable = "avx512bw,avx512vl,avx512vnni")]
    unsafe fn rows8_minimum_vnni(
        mins_pairs: &[__m256i; 4],
        activation: &[u8],
        ones: __m256i,
    ) -> __m256i {
        let pair_sums = _mm256_madd_epi16(unsafe { load256(activation, 4 + QK_K) }, ones);
        let ps16 = _mm_packs_epi32(
            _mm256_castsi256_si128(pair_sums),
            _mm256_extracti128_si256::<1>(pair_sums),
        );
        let p0 = _mm256_set1_epi32(_mm_cvtsi128_si32(ps16));
        let p1 = _mm256_set1_epi32(_mm_extract_epi32::<1>(ps16));
        let p2 = _mm256_set1_epi32(_mm_extract_epi32::<2>(ps16));
        let p3 = _mm256_set1_epi32(_mm_extract_epi32::<3>(ps16));
        let mut minimum = _mm256_dpwssd_epi32(_mm256_setzero_si256(), mins_pairs[0], p0);
        minimum = _mm256_dpwssd_epi32(minimum, mins_pairs[1], p1);
        minimum = _mm256_dpwssd_epi32(minimum, mins_pairs[2], p2);
        _mm256_dpwssd_epi32(minimum, mins_pairs[3], p3)
    }

    /// Vectorized `32 * sum_{g=0..15} (scales[g] as i8) * bsums[g]`, bit-identical
    /// to `q6_k_offset`.
    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn q6_k_offset_avx2(scales: &[u8], activation: &[u8]) -> i32 {
        let s16 = _mm256_cvtepi8_epi16(unsafe { _mm_loadu_si128(scales.as_ptr().cast()) });
        let bsums = unsafe { load256(activation, 4 + QK_K) };
        let prod = _mm256_madd_epi16(s16, bsums);
        let lo = _mm256_castsi256_si128(prod);
        let hi = _mm256_extracti128_si256::<1>(prod);
        let s = _mm_add_epi32(lo, hi);
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b0100_1110>(s));
        let s = _mm_add_epi32(s, _mm_shuffle_epi32::<0b1011_0001>(s));
        32 * _mm_cvtsi128_si32(s)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn q4_k_row(weights: &[u8], activations: &[u8]) -> f32 {
        let mut sum = 0f32;
        let nibbles = _mm256_set1_epi8(0x0f);
        let zero = _mm512_setzero_si512();
        for (weight, activation) in weights
            .chunks_exact(Q4_K_BYTES)
            .zip(activations.chunks_exact(ACTIVATION_BYTES))
        {
            let (scales, mins) = q4_k_scales(weight);
            let mut acc = zero;
            for pair in 0..4 {
                let packed = unsafe { load256(weight, 16 + 32 * pair) };
                let low = _mm256_and_si256(packed, nibbles);
                let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                let q4_64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high);
                let act_64 = unsafe { load512(activation, 4 + 64 * pair) };
                let sv = unsafe { pack_scales_pair_i16(scales[2 * pair], scales[2 * pair + 1]) };
                acc = _mm512_dpwssd_epi32(acc, _mm512_maddubs_epi16(q4_64, act_64), sv);
            }
            let scaled = _mm512_reduce_add_epi32(acc);
            let minimum = q4_k_minimum_sum(activation, &mins);
            sum += q4_k_combine(weight, activation, scaled, minimum);
        }
        sum
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn q4_k_rows8(group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
        let nibbles = _mm256_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let zero = _mm512_setzero_si512();
        let idx: [__m512i; 8] = std::array::from_fn(|t| {
            let t = t as i32;
            _mm512_setr_epi32(
                t,
                t,
                t,
                t,
                t,
                t,
                t,
                t,
                t + 8,
                t + 8,
                t + 8,
                t + 8,
                t + 8,
                t + 8,
                t + 8,
                t + 8,
            )
        });
        let mut sums = _mm256_setzero_ps();
        for (block, activation) in group
            .chunks_exact(Q4_K_ROWS8_BYTES)
            .zip(activations.chunks_exact(ACTIVATION_BYTES))
        {
            let mut scaled512 = zero;
            for pair in 0..4 {
                let mut acc = zero;
                let a_raw = unsafe { load512(activation, 4 + 64 * pair) };
                for (t, &perm) in idx.iter().enumerate() {
                    let packed = unsafe { load256(block, ROWS8_QUANTS + (pair * 8 + t) * 32) };
                    let low = _mm256_and_si256(packed, nibbles);
                    let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                    let q = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high);
                    let a = _mm512_permutexvar_epi32(perm, a_raw);
                    acc = _mm512_dpbusd_epi32(acc, q, a);
                }
                let s_pair = _mm512_cvtepu8_epi32(unsafe {
                    _mm_loadu_si128(block.as_ptr().add(ROWS8_SCALES + 16 * pair).cast())
                });
                scaled512 = _mm512_add_epi32(scaled512, _mm512_mullo_epi32(acc, s_pair));
            }
            let scaled = unsafe { fold512_to_256(scaled512) };
            let mins_pairs = unsafe { load_rows8_mins_pairs(block) };
            let minimum = unsafe { rows8_minimum_vnni(&mins_pairs, activation, ones) };
            let d_act = _mm256_set1_ps(activation_scale(activation));
            let (d, dmin) = unsafe {
                (
                    _mm256_loadu_ps(block.as_ptr().cast()),
                    _mm256_loadu_ps(block.as_ptr().add(32).cast()),
                )
            };
            let term = _mm256_sub_ps(
                _mm256_mul_ps(_mm256_mul_ps(d_act, d), _mm256_cvtepi32_ps(scaled)),
                _mm256_mul_ps(_mm256_mul_ps(d_act, dmin), _mm256_cvtepi32_ps(minimum)),
            );
            sums = _mm256_add_ps(sums, term);
        }
        let mut out = [0f32; ROWS8];
        unsafe { _mm256_storeu_ps(out.as_mut_ptr(), sums) };
        out
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn q4_k_rows16(
        g0: &[u8],
        g1: &[u8],
        activations: &[u8],
    ) -> ([f32; ROWS8], [f32; ROWS8]) {
        let nibbles = _mm256_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let zero = _mm512_setzero_si512();
        let idx: [__m512i; 8] = std::array::from_fn(|t| {
            let t = t as i32;
            _mm512_setr_epi32(
                t,
                t,
                t,
                t,
                t,
                t,
                t,
                t,
                t + 8,
                t + 8,
                t + 8,
                t + 8,
                t + 8,
                t + 8,
                t + 8,
                t + 8,
            )
        });
        let mut sums0 = _mm256_setzero_ps();
        let mut sums1 = _mm256_setzero_ps();
        for ((b0, b1), activation) in g0
            .chunks_exact(Q4_K_ROWS8_BYTES)
            .zip(g1.chunks_exact(Q4_K_ROWS8_BYTES))
            .zip(activations.chunks_exact(ACTIVATION_BYTES))
        {
            let mut scaled0 = zero;
            let mut scaled1 = zero;
            for pair in 0..4 {
                let mut acc0 = zero;
                let mut acc1 = zero;
                let a_raw = unsafe { load512(activation, 4 + 64 * pair) };
                for (t, &perm) in idx.iter().enumerate() {
                    let a = _mm512_permutexvar_epi32(perm, a_raw);
                    let off = ROWS8_QUANTS + (pair * 8 + t) * 32;
                    let p0 = unsafe { load256(b0, off) };
                    let q0 = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_and_si256(p0, nibbles)),
                        _mm256_and_si256(_mm256_srli_epi16::<4>(p0), nibbles),
                    );
                    acc0 = _mm512_dpbusd_epi32(acc0, q0, a);
                    let p1 = unsafe { load256(b1, off) };
                    let q1 = _mm512_inserti64x4::<1>(
                        _mm512_castsi256_si512(_mm256_and_si256(p1, nibbles)),
                        _mm256_and_si256(_mm256_srli_epi16::<4>(p1), nibbles),
                    );
                    acc1 = _mm512_dpbusd_epi32(acc1, q1, a);
                }
                let s0 = _mm512_cvtepu8_epi32(unsafe {
                    _mm_loadu_si128(b0.as_ptr().add(ROWS8_SCALES + 16 * pair).cast())
                });
                let s1 = _mm512_cvtepu8_epi32(unsafe {
                    _mm_loadu_si128(b1.as_ptr().add(ROWS8_SCALES + 16 * pair).cast())
                });
                scaled0 = _mm512_add_epi32(scaled0, _mm512_mullo_epi32(acc0, s0));
                scaled1 = _mm512_add_epi32(scaled1, _mm512_mullo_epi32(acc1, s1));
            }
            let sc0 = unsafe { fold512_to_256(scaled0) };
            let sc1 = unsafe { fold512_to_256(scaled1) };
            let min0 = unsafe {
                let mp = load_rows8_mins_pairs(b0);
                rows8_minimum_vnni(&mp, activation, ones)
            };
            let min1 = unsafe {
                let mp = load_rows8_mins_pairs(b1);
                rows8_minimum_vnni(&mp, activation, ones)
            };
            let d_act = _mm256_set1_ps(activation_scale(activation));
            let d0 = unsafe { _mm256_loadu_ps(b0.as_ptr().cast()) };
            let dmin0 = unsafe { _mm256_loadu_ps(b0.as_ptr().add(32).cast()) };
            let d1 = unsafe { _mm256_loadu_ps(b1.as_ptr().cast()) };
            let dmin1 = unsafe { _mm256_loadu_ps(b1.as_ptr().add(32).cast()) };
            sums0 = _mm256_add_ps(
                sums0,
                _mm256_sub_ps(
                    _mm256_mul_ps(_mm256_mul_ps(d_act, d0), _mm256_cvtepi32_ps(sc0)),
                    _mm256_mul_ps(_mm256_mul_ps(d_act, dmin0), _mm256_cvtepi32_ps(min0)),
                ),
            );
            sums1 = _mm256_add_ps(
                sums1,
                _mm256_sub_ps(
                    _mm256_mul_ps(_mm256_mul_ps(d_act, d1), _mm256_cvtepi32_ps(sc1)),
                    _mm256_mul_ps(_mm256_mul_ps(d_act, dmin1), _mm256_cvtepi32_ps(min1)),
                ),
            );
        }
        let mut out0 = [0f32; ROWS8];
        let mut out1 = [0f32; ROWS8];
        unsafe {
            _mm256_storeu_ps(out0.as_mut_ptr(), sums0);
            _mm256_storeu_ps(out1.as_mut_ptr(), sums1);
        }
        (out0, out1)
    }

    #[inline]
    #[target_feature(enable = "avx512f,avx512vl,avx2")]
    unsafe fn hsum4_512_to_128(a0: __m512i, a1: __m512i, a2: __m512i, a3: __m512i) -> __m128i {
        unsafe {
            hsum4_256_to_128(
                fold512_to_256(a0),
                fold512_to_256(a1),
                fold512_to_256(a2),
                fold512_to_256(a3),
            )
        }
    }

    /// 4-row AVX-512 VNNI `vpdpbusd` prefill microkernel for 8 repacked Q4_K
    /// weight rows with zero horizontal reductions.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn q4_k_rows8_gemm(
        group: &[u8],
        activations: [&[u8]; GEMM_ROWS],
    ) -> [[f32; ROWS8]; GEMM_ROWS] {
        unsafe { q4_k_rows8_gemm_m::<GEMM_ROWS>(group, activations) }
    }

    /// Zero-spill 4x4 register-blocked AVX-512 VNNI prefill microkernel for 4
    /// activation rows x 4 non-repacked Q4_K weight rows.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn q4_k_tile_gemm4(
        weights: [&[u8]; TILE],
        activations: [&[u8]; GEMM_ROWS],
    ) -> [[f32; TILE]; GEMM_ROWS] {
        let mut sums = [[0f32; TILE]; GEMM_ROWS];
        let nibbles = _mm256_set1_epi8(0x0f);
        let zero = _mm512_setzero_si512();
        let blocks = activations[0].len() / ACTIVATION_BYTES;
        for block in 0..blocks {
            let rows: [&[u8]; GEMM_ROWS] = std::array::from_fn(|r| {
                &activations[r][block * ACTIVATION_BYTES..(block + 1) * ACTIVATION_BYTES]
            });
            let w_blocks: [&[u8]; TILE] =
                std::array::from_fn(|w| &weights[w][block * Q4_K_BYTES..(block + 1) * Q4_K_BYTES]);
            let unpacked: [([u8; 8], [u8; 8]); TILE] =
                std::array::from_fn(|w| q4_k_scales(w_blocks[w]));
            let mut accs = [[zero; TILE]; GEMM_ROWS];
            for pair in 0..4 {
                let a0 = unsafe { load512(rows[0], 4 + 64 * pair) };
                let a1 = unsafe { load512(rows[1], 4 + 64 * pair) };
                let a2 = unsafe { load512(rows[2], 4 + 64 * pair) };
                let a3 = unsafe { load512(rows[3], 4 + 64 * pair) };
                for w in 0..TILE {
                    let packed = unsafe { load256(w_blocks[w], 16 + 32 * pair) };
                    let low = _mm256_and_si256(packed, nibbles);
                    let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                    let q4_64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high);
                    let sv = unsafe {
                        pack_scales_pair_i16(unpacked[w].0[2 * pair], unpacked[w].0[2 * pair + 1])
                    };
                    accs[0][w] =
                        _mm512_dpwssd_epi32(accs[0][w], _mm512_maddubs_epi16(q4_64, a0), sv);
                    accs[1][w] =
                        _mm512_dpwssd_epi32(accs[1][w], _mm512_maddubs_epi16(q4_64, a1), sv);
                    accs[2][w] =
                        _mm512_dpwssd_epi32(accs[2][w], _mm512_maddubs_epi16(q4_64, a2), sv);
                    accs[3][w] =
                        _mm512_dpwssd_epi32(accs[3][w], _mm512_maddubs_epi16(q4_64, a3), sv);
                }
            }
            for r in 0..GEMM_ROWS {
                let mut scaled = [0i32; TILE];
                let reduced =
                    unsafe { hsum4_512_to_128(accs[r][0], accs[r][1], accs[r][2], accs[r][3]) };
                unsafe { _mm_storeu_si128(scaled.as_mut_ptr().cast(), reduced) };
                for w in 0..TILE {
                    let minimum = q4_k_minimum_sum(rows[r], &unpacked[w].1);
                    sums[r][w] += q4_k_combine(w_blocks[w], rows[r], scaled[w], minimum);
                }
            }
        }
        sums
    }

    /// Zero-spill 4x4 register-blocked AVX-512 VNNI prefill microkernel for 4
    /// activation rows x 4 Q6_K weight rows: loads each activation half once
    /// across all 4 weight rows, fuses scale MAC via `vpdpwssd`, and uses
    /// 4-lane `hsum4_512_to_128` + vectorized `q6_k_offset_avx2`.
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn q6_k_tile_gemm4(
        weights: [&[u8]; TILE],
        activations: [&[u8]; GEMM_ROWS],
    ) -> [[f32; TILE]; GEMM_ROWS] {
        let mut sums = [[0f32; TILE]; GEMM_ROWS];
        let nibbles512 = _mm512_set1_epi8(0x0f);
        let pairs256 = _mm256_set1_epi8(3);
        let zero = _mm512_setzero_si512();
        let blocks = activations[0].len() / ACTIVATION_BYTES;
        for block in 0..blocks {
            let rows: [&[u8]; GEMM_ROWS] = std::array::from_fn(|r| {
                &activations[r][block * ACTIVATION_BYTES..(block + 1) * ACTIVATION_BYTES]
            });
            let w_blocks: [&[u8]; TILE] =
                std::array::from_fn(|w| &weights[w][block * Q6_K_BYTES..(block + 1) * Q6_K_BYTES]);
            let mut accs = [[zero; TILE]; GEMM_ROWS];
            for half in 0..2 {
                let a0_01 = unsafe { load512(rows[0], 4 + 128 * half) };
                let a1_01 = unsafe { load512(rows[1], 4 + 128 * half) };
                let a2_01 = unsafe { load512(rows[2], 4 + 128 * half) };
                let a3_01 = unsafe { load512(rows[3], 4 + 128 * half) };
                for w in 0..TILE {
                    let weight = w_blocks[w];
                    let scales = &weight[192..208];
                    let low_64 = unsafe { load512(weight, 64 * half) };
                    let high = unsafe { load256(weight, 128 + 32 * half) };
                    let h0 = _mm256_slli_epi16::<4>(_mm256_and_si256(high, pairs256));
                    let h1 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                        _mm256_srli_epi16::<2>(high),
                        pairs256,
                    ));
                    let h01 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(h0), h1);
                    let q01 = _mm512_or_si512(_mm512_and_si512(low_64, nibbles512), h01);
                    let s01 = unsafe { pack_q6_scales4_i16(scales, 8 * half) };
                    accs[0][w] =
                        _mm512_dpwssd_epi32(accs[0][w], _mm512_maddubs_epi16(q01, a0_01), s01);
                    accs[1][w] =
                        _mm512_dpwssd_epi32(accs[1][w], _mm512_maddubs_epi16(q01, a1_01), s01);
                    accs[2][w] =
                        _mm512_dpwssd_epi32(accs[2][w], _mm512_maddubs_epi16(q01, a2_01), s01);
                    accs[3][w] =
                        _mm512_dpwssd_epi32(accs[3][w], _mm512_maddubs_epi16(q01, a3_01), s01);
                }

                let a0_23 = unsafe { load512(rows[0], 4 + 128 * half + 64) };
                let a1_23 = unsafe { load512(rows[1], 4 + 128 * half + 64) };
                let a2_23 = unsafe { load512(rows[2], 4 + 128 * half + 64) };
                let a3_23 = unsafe { load512(rows[3], 4 + 128 * half + 64) };
                for w in 0..TILE {
                    let weight = w_blocks[w];
                    let scales = &weight[192..208];
                    let low_64 = unsafe { load512(weight, 64 * half) };
                    let high = unsafe { load256(weight, 128 + 32 * half) };
                    let h2 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                        _mm256_srli_epi16::<4>(high),
                        pairs256,
                    ));
                    let h3 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                        _mm256_srli_epi16::<6>(high),
                        pairs256,
                    ));
                    let h23 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(h2), h3);
                    let q23 = _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi16::<4>(low_64), nibbles512),
                        h23,
                    );
                    let s23 = unsafe { pack_q6_scales4_i16(scales, 8 * half + 4) };
                    accs[0][w] =
                        _mm512_dpwssd_epi32(accs[0][w], _mm512_maddubs_epi16(q23, a0_23), s23);
                    accs[1][w] =
                        _mm512_dpwssd_epi32(accs[1][w], _mm512_maddubs_epi16(q23, a1_23), s23);
                    accs[2][w] =
                        _mm512_dpwssd_epi32(accs[2][w], _mm512_maddubs_epi16(q23, a2_23), s23);
                    accs[3][w] =
                        _mm512_dpwssd_epi32(accs[3][w], _mm512_maddubs_epi16(q23, a3_23), s23);
                }
            }
            for r in 0..GEMM_ROWS {
                let mut scaled = [0i32; TILE];
                let reduced =
                    unsafe { hsum4_512_to_128(accs[r][0], accs[r][1], accs[r][2], accs[r][3]) };
                unsafe { _mm_storeu_si128(scaled.as_mut_ptr().cast(), reduced) };
                for w in 0..TILE {
                    let weight = w_blocks[w];
                    let s = scaled[w] - unsafe { q6_k_offset_avx2(&weight[192..208], rows[r]) };
                    sums[r][w] += q6_k_combine(weight, rows[r], s);
                }
            }
        }
        sums
    }

    /// Wide `M`-row AVX-512 VNNI `vpdpbusd` prefill microkernel for 8 repacked
    /// Q4_K weight rows (4-byte interleaved layout, zero horizontal reductions).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn q4_k_rows8_gemm_m<const M: usize>(
        group: &[u8],
        activations: [&[u8]; M],
    ) -> [[f32; ROWS8]; M] {
        let nibbles = _mm256_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let zero = _mm512_setzero_si512();
        let idx: [__m512i; 8] = std::array::from_fn(|t| {
            let t = t as i32;
            _mm512_setr_epi32(
                t,
                t,
                t,
                t,
                t,
                t,
                t,
                t,
                t + 8,
                t + 8,
                t + 8,
                t + 8,
                t + 8,
                t + 8,
                t + 8,
                t + 8,
            )
        });
        let mut out = [[0f32; ROWS8]; M];
        for (index, block) in group.chunks_exact(Q4_K_ROWS8_BYTES).enumerate() {
            let rows: [&[u8]; M] = std::array::from_fn(|row| {
                &activations[row][index * ACTIVATION_BYTES..][..ACTIVATION_BYTES]
            });
            let mut scaled512 = [zero; M];
            for pair in 0..4 {
                let mut acc = [zero; M];
                let a_raw: [__m512i; M] =
                    std::array::from_fn(|r| unsafe { load512(rows[r], 4 + 64 * pair) });
                for (t, &perm) in idx.iter().enumerate() {
                    let packed = unsafe { load256(block, ROWS8_QUANTS + (pair * 8 + t) * 32) };
                    let low = _mm256_and_si256(packed, nibbles);
                    let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                    let q = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high);
                    for r in 0..M {
                        let a = _mm512_permutexvar_epi32(perm, a_raw[r]);
                        acc[r] = _mm512_dpbusd_epi32(acc[r], q, a);
                    }
                }
                let s_pair = _mm512_cvtepu8_epi32(unsafe {
                    _mm_loadu_si128(block.as_ptr().add(ROWS8_SCALES + 16 * pair).cast())
                });
                for r in 0..M {
                    scaled512[r] =
                        _mm512_add_epi32(scaled512[r], _mm512_mullo_epi32(acc[r], s_pair));
                }
            }
            let (d, dmin) = unsafe {
                (
                    _mm256_loadu_ps(block.as_ptr().cast()),
                    _mm256_loadu_ps(block.as_ptr().add(32).cast()),
                )
            };
            let mins_pairs = unsafe { load_rows8_mins_pairs(block) };
            for ((target, sc512), activation) in out.iter_mut().zip(scaled512).zip(rows) {
                let scaled = unsafe { fold512_to_256(sc512) };
                let minimum = unsafe { rows8_minimum_vnni(&mins_pairs, activation, ones) };
                let d_act = _mm256_set1_ps(activation_scale(activation));
                let term = _mm256_sub_ps(
                    _mm256_mul_ps(_mm256_mul_ps(d_act, d), _mm256_cvtepi32_ps(scaled)),
                    _mm256_mul_ps(_mm256_mul_ps(d_act, dmin), _mm256_cvtepi32_ps(minimum)),
                );
                let prev = unsafe { _mm256_loadu_ps(target.as_ptr()) };
                unsafe { _mm256_storeu_ps(target.as_mut_ptr(), _mm256_add_ps(prev, term)) };
            }
        }
        out
    }

    /// Dual-group (16 output rows) × `M` activation rows AVX-512 VNNI `vpdpbusd`
    /// prefill microkernel: combines two adjacent 8-row Q4_K groups so each
    /// 4-byte activation chunk broadcasts uniformly across all 16 `i32` lanes
    /// (zero `vpermd`, zero horizontal reductions, peak Port 0+5 `vpdpbusd`
    /// throughput).
    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn q4_k_rows16_gemm_m<const M: usize>(
        group0: &[u8],
        group1: &[u8],
        activations: [&[u8]; M],
    ) -> [[f32; 2 * ROWS8]; M] {
        let nibbles = _mm512_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let zero = _mm512_setzero_si512();
        let mut out = [[0f32; 2 * ROWS8]; M];
        for (index, (block0, block1)) in group0
            .chunks_exact(Q4_K_ROWS8_BYTES)
            .zip(group1.chunks_exact(Q4_K_ROWS8_BYTES))
            .enumerate()
        {
            let rows: [&[u8]; M] = std::array::from_fn(|row| {
                &activations[row][index * ACTIVATION_BYTES..][..ACTIVATION_BYTES]
            });
            let mut scaled = [zero; M];
            for pair in 0..4 {
                let mut acc_lo = [zero; M];
                let mut acc_hi = [zero; M];
                let off = 4 + 64 * pair;
                for t in 0..8 {
                    let q_off = ROWS8_QUANTS + (pair * 8 + t) * 32;
                    let p0 = unsafe { load256(block0, q_off) };
                    let p1 = unsafe { load256(block1, q_off) };
                    let p = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(p0), p1);
                    let q_lo = _mm512_and_si512(p, nibbles);
                    let q_hi = _mm512_and_si512(_mm512_srli_epi16::<4>(p), nibbles);
                    for r in 0..M {
                        let a_lo = _mm512_set1_epi32(unsafe {
                            std::ptr::read_unaligned(rows[r].as_ptr().add(off + 4 * t).cast())
                        });
                        let a_hi = _mm512_set1_epi32(unsafe {
                            std::ptr::read_unaligned(rows[r].as_ptr().add(off + 32 + 4 * t).cast())
                        });
                        acc_lo[r] = _mm512_dpbusd_epi32(acc_lo[r], q_lo, a_lo);
                        acc_hi[r] = _mm512_dpbusd_epi32(acc_hi[r], q_hi, a_hi);
                    }
                }
                let s0_lo = unsafe {
                    _mm_loadl_epi64(block0.as_ptr().add(ROWS8_SCALES + 16 * pair).cast())
                };
                let s1_lo = unsafe {
                    _mm_loadl_epi64(block1.as_ptr().add(ROWS8_SCALES + 16 * pair).cast())
                };
                let s_lo = _mm512_cvtepu8_epi32(_mm_unpacklo_epi64(s0_lo, s1_lo));
                let s0_hi = unsafe {
                    _mm_loadl_epi64(block0.as_ptr().add(ROWS8_SCALES + 16 * pair + 8).cast())
                };
                let s1_hi = unsafe {
                    _mm_loadl_epi64(block1.as_ptr().add(ROWS8_SCALES + 16 * pair + 8).cast())
                };
                let s_hi = _mm512_cvtepu8_epi32(_mm_unpacklo_epi64(s0_hi, s1_hi));
                for r in 0..M {
                    scaled[r] = _mm512_add_epi32(scaled[r], _mm512_mullo_epi32(acc_lo[r], s_lo));
                    scaled[r] = _mm512_add_epi32(scaled[r], _mm512_mullo_epi32(acc_hi[r], s_hi));
                }
            }
            let (d0, dmin0) = unsafe {
                (
                    _mm256_loadu_ps(block0.as_ptr().cast()),
                    _mm256_loadu_ps(block0.as_ptr().add(32).cast()),
                )
            };
            let (d1, dmin1) = unsafe {
                (
                    _mm256_loadu_ps(block1.as_ptr().cast()),
                    _mm256_loadu_ps(block1.as_ptr().add(32).cast()),
                )
            };
            let mp0 = unsafe { load_rows8_mins_pairs(block0) };
            let mp1 = unsafe { load_rows8_mins_pairs(block1) };
            for ((target, sc), activation) in out.iter_mut().zip(scaled).zip(rows) {
                let d_act = _mm256_set1_ps(activation_scale(activation));
                let sc0 = _mm512_castsi512_si256(sc);
                let sc1 = _mm512_extracti64x4_epi64::<1>(sc);
                let mn0 = unsafe { rows8_minimum_vnni(&mp0, activation, ones) };
                let mn1 = unsafe { rows8_minimum_vnni(&mp1, activation, ones) };
                let t0 = _mm256_sub_ps(
                    _mm256_mul_ps(_mm256_mul_ps(d_act, d0), _mm256_cvtepi32_ps(sc0)),
                    _mm256_mul_ps(_mm256_mul_ps(d_act, dmin0), _mm256_cvtepi32_ps(mn0)),
                );
                let t1 = _mm256_sub_ps(
                    _mm256_mul_ps(_mm256_mul_ps(d_act, d1), _mm256_cvtepi32_ps(sc1)),
                    _mm256_mul_ps(_mm256_mul_ps(d_act, dmin1), _mm256_cvtepi32_ps(mn1)),
                );
                unsafe {
                    let prev0 = _mm256_loadu_ps(target.as_ptr());
                    let prev1 = _mm256_loadu_ps(target.as_ptr().add(ROWS8));
                    _mm256_storeu_ps(target.as_mut_ptr(), _mm256_add_ps(prev0, t0));
                    _mm256_storeu_ps(target.as_mut_ptr().add(ROWS8), _mm256_add_ps(prev1, t1));
                }
            }
        }
        out
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn q4_k_tile_gemm_m<const M: usize>(
        weights: [&[u8]; TILE],
        activations: [&[u8]; M],
    ) -> [[f32; TILE]; M] {
        let mut sums = [[0f32; TILE]; M];
        let nibbles = _mm256_set1_epi8(0x0f);
        let zero = _mm512_setzero_si512();
        let blocks = activations[0].len() / ACTIVATION_BYTES;
        for block in 0..blocks {
            let rows: [&[u8]; M] = std::array::from_fn(|r| {
                &activations[r][block * ACTIVATION_BYTES..(block + 1) * ACTIVATION_BYTES]
            });
            for row in 0..TILE {
                let w_block = &weights[row][block * Q4_K_BYTES..(block + 1) * Q4_K_BYTES];
                let (scales, mins) = q4_k_scales(w_block);
                let mut accs = [zero; M];
                for pair in 0..4 {
                    let packed = unsafe { load256(w_block, 16 + 32 * pair) };
                    let low = _mm256_and_si256(packed, nibbles);
                    let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                    let q4_64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high);
                    let sv =
                        unsafe { pack_scales_pair_i16(scales[2 * pair], scales[2 * pair + 1]) };
                    for (acc, act) in accs.iter_mut().zip(rows) {
                        let act_64 = unsafe { load512(act, 4 + 64 * pair) };
                        *acc = _mm512_dpwssd_epi32(*acc, _mm512_maddubs_epi16(q4_64, act_64), sv);
                    }
                }
                for r in 0..M {
                    let scaled = _mm512_reduce_add_epi32(accs[r]);
                    let minimum = q4_k_minimum_sum(rows[r], &mins);
                    sums[r][row] += q4_k_combine(w_block, rows[r], scaled, minimum);
                }
            }
        }
        sums
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn q6_k_tile_gemm_m<const M: usize>(
        weights: [&[u8]; TILE],
        activations: [&[u8]; M],
    ) -> [[f32; TILE]; M] {
        let mut sums = [[0f32; TILE]; M];
        let nibbles512 = _mm512_set1_epi8(0x0f);
        let pairs256 = _mm256_set1_epi8(3);
        let zero = _mm512_setzero_si512();
        let blocks = activations[0].len() / ACTIVATION_BYTES;
        for block in 0..blocks {
            let rows: [&[u8]; M] = std::array::from_fn(|r| {
                &activations[r][block * ACTIVATION_BYTES..(block + 1) * ACTIVATION_BYTES]
            });
            for row in 0..TILE {
                let weight = &weights[row][block * Q6_K_BYTES..(block + 1) * Q6_K_BYTES];
                let scales = &weight[192..208];
                let mut accs = [zero; M];
                for half in 0..2 {
                    let low_64 = unsafe { load512(weight, 64 * half) };
                    let high = unsafe { load256(weight, 128 + 32 * half) };
                    let h0 = _mm256_slli_epi16::<4>(_mm256_and_si256(high, pairs256));
                    let h1 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                        _mm256_srli_epi16::<2>(high),
                        pairs256,
                    ));
                    let h2 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                        _mm256_srli_epi16::<4>(high),
                        pairs256,
                    ));
                    let h3 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                        _mm256_srli_epi16::<6>(high),
                        pairs256,
                    ));
                    let h01 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(h0), h1);
                    let h23 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(h2), h3);
                    let q01 = _mm512_or_si512(_mm512_and_si512(low_64, nibbles512), h01);
                    let q23 = _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi16::<4>(low_64), nibbles512),
                        h23,
                    );
                    let s01 = unsafe { pack_q6_scales4_i16(scales, 8 * half) };
                    let s23 = unsafe { pack_q6_scales4_i16(scales, 8 * half + 4) };
                    for (acc, act) in accs.iter_mut().zip(rows) {
                        let act_01 = unsafe { load512(act, 4 + 128 * half) };
                        let act_23 = unsafe { load512(act, 4 + 128 * half + 64) };
                        let a = _mm512_dpwssd_epi32(*acc, _mm512_maddubs_epi16(q01, act_01), s01);
                        *acc = _mm512_dpwssd_epi32(a, _mm512_maddubs_epi16(q23, act_23), s23);
                    }
                }
                let d_w = f16(weight, 208);
                let scales_16 =
                    _mm256_cvtepi8_epi16(unsafe { _mm_loadu_si128(scales.as_ptr().cast()) });
                let mut r = 0usize;
                while r + 4 <= M {
                    let dots =
                        unsafe { hsum4_512_to_128(accs[r], accs[r + 1], accs[r + 2], accs[r + 3]) };
                    let offs = _mm_slli_epi32::<5>(unsafe {
                        hsum4_256_to_128(
                            _mm256_madd_epi16(scales_16, load256(rows[r], 4 + QK_K)),
                            _mm256_madd_epi16(scales_16, load256(rows[r + 1], 4 + QK_K)),
                            _mm256_madd_epi16(scales_16, load256(rows[r + 2], 4 + QK_K)),
                            _mm256_madd_epi16(scales_16, load256(rows[r + 3], 4 + QK_K)),
                        )
                    });
                    let mut scaled4 = [0i32; 4];
                    unsafe {
                        _mm_storeu_si128(scaled4.as_mut_ptr().cast(), _mm_sub_epi32(dots, offs))
                    };
                    for i in 0..4 {
                        sums[r + i][row] +=
                            (activation_scale(rows[r + i]) * d_w) * scaled4[i] as f32;
                    }
                    r += 4;
                }
                while r < M {
                    let scaled = _mm512_reduce_add_epi32(accs[r])
                        - unsafe { q6_k_offset_avx2(scales, rows[r]) };
                    sums[r][row] += (activation_scale(rows[r]) * d_w) * scaled as f32;
                    r += 1;
                }
            }
        }
        sums
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn q4_k_tile(weights: [&[u8]; TILE], activations: &[u8]) -> [f32; TILE] {
        let mut sums = [0f32; TILE];
        let nibbles = _mm256_set1_epi8(0x0f);
        let zero = _mm512_setzero_si512();
        for (block, activation) in activations.chunks_exact(ACTIVATION_BYTES).enumerate() {
            let blocks: [&[u8]; TILE] = std::array::from_fn(|row| {
                &weights[row][block * Q4_K_BYTES..(block + 1) * Q4_K_BYTES]
            });
            let unpacked: [([u8; 8], [u8; 8]); TILE] =
                std::array::from_fn(|row| q4_k_scales(blocks[row]));
            let mut accs = [zero; TILE];
            for pair in 0..4 {
                let act_64 = unsafe { load512(activation, 4 + 64 * pair) };
                for row in 0..TILE {
                    let packed = unsafe { load256(blocks[row], 16 + 32 * pair) };
                    let low = _mm256_and_si256(packed, nibbles);
                    let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                    let q4_64 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high);
                    let scales = &unpacked[row].0;
                    let sv =
                        unsafe { pack_scales_pair_i16(scales[2 * pair], scales[2 * pair + 1]) };
                    accs[row] =
                        _mm512_dpwssd_epi32(accs[row], _mm512_maddubs_epi16(q4_64, act_64), sv);
                }
            }
            for row in 0..TILE {
                let scaled = _mm512_reduce_add_epi32(accs[row]);
                let minimum = q4_k_minimum_sum(activation, &unpacked[row].1);
                sums[row] += q4_k_combine(blocks[row], activation, scaled, minimum);
            }
        }
        sums
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn q6_k_tile(weights: [&[u8]; TILE], activations: &[u8]) -> [f32; TILE] {
        let mut sums = [0f32; TILE];
        let nibbles512 = _mm512_set1_epi8(0x0f);
        let pairs256 = _mm256_set1_epi8(3);
        let zero = _mm512_setzero_si512();
        for (block, activation) in activations.chunks_exact(ACTIVATION_BYTES).enumerate() {
            let blocks: [&[u8]; TILE] = std::array::from_fn(|row| {
                &weights[row][block * Q6_K_BYTES..(block + 1) * Q6_K_BYTES]
            });
            let mut accs = [zero; TILE];
            for half in 0..2 {
                let act_01 = unsafe { load512(activation, 4 + 128 * half) };
                let act_23 = unsafe { load512(activation, 4 + 128 * half + 64) };
                for row in 0..TILE {
                    let weight = blocks[row];
                    let scales = &weight[192..208];
                    let low_64 = unsafe { load512(weight, 64 * half) };
                    let high = unsafe { load256(weight, 128 + 32 * half) };

                    let h0 = _mm256_slli_epi16::<4>(_mm256_and_si256(high, pairs256));
                    let h1 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                        _mm256_srli_epi16::<2>(high),
                        pairs256,
                    ));
                    let h2 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                        _mm256_srli_epi16::<4>(high),
                        pairs256,
                    ));
                    let h3 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                        _mm256_srli_epi16::<6>(high),
                        pairs256,
                    ));
                    let h01 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(h0), h1);
                    let h23 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(h2), h3);

                    let q01 = _mm512_or_si512(_mm512_and_si512(low_64, nibbles512), h01);
                    let q23 = _mm512_or_si512(
                        _mm512_and_si512(_mm512_srli_epi16::<4>(low_64), nibbles512),
                        h23,
                    );

                    let s01 = unsafe { pack_q6_scales4_i16(scales, 8 * half) };
                    let s23 = unsafe { pack_q6_scales4_i16(scales, 8 * half + 4) };
                    let a = _mm512_dpwssd_epi32(accs[row], _mm512_maddubs_epi16(q01, act_01), s01);
                    accs[row] = _mm512_dpwssd_epi32(a, _mm512_maddubs_epi16(q23, act_23), s23);
                }
            }
            for row in 0..TILE {
                let scaled = _mm512_reduce_add_epi32(accs[row])
                    - unsafe { q6_k_offset_avx2(&blocks[row][192..208], activation) };
                sums[row] += q6_k_combine(blocks[row], activation, scaled);
            }
        }
        sums
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx512vnni")]
    pub(super) unsafe fn q6_k_row(weights: &[u8], activations: &[u8]) -> f32 {
        let mut sum = 0f32;
        let nibbles512 = _mm512_set1_epi8(0x0f);
        let pairs256 = _mm256_set1_epi8(3);
        let zero = _mm512_setzero_si512();
        for (weight, activation) in weights
            .chunks_exact(Q6_K_BYTES)
            .zip(activations.chunks_exact(ACTIVATION_BYTES))
        {
            let scales = &weight[192..208];
            let mut acc = zero;
            for half in 0..2 {
                let act_01 = unsafe { load512(activation, 4 + 128 * half) };
                let act_23 = unsafe { load512(activation, 4 + 128 * half + 64) };
                let low_64 = unsafe { load512(weight, 64 * half) };
                let high = unsafe { load256(weight, 128 + 32 * half) };

                let h0 = _mm256_slli_epi16::<4>(_mm256_and_si256(high, pairs256));
                let h1 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                    _mm256_srli_epi16::<2>(high),
                    pairs256,
                ));
                let h2 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                    _mm256_srli_epi16::<4>(high),
                    pairs256,
                ));
                let h3 = _mm256_slli_epi16::<4>(_mm256_and_si256(
                    _mm256_srli_epi16::<6>(high),
                    pairs256,
                ));
                let h01 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(h0), h1);
                let h23 = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(h2), h3);

                let q01 = _mm512_or_si512(_mm512_and_si512(low_64, nibbles512), h01);
                let q23 = _mm512_or_si512(
                    _mm512_and_si512(_mm512_srli_epi16::<4>(low_64), nibbles512),
                    h23,
                );

                let s01 = unsafe { pack_q6_scales4_i16(scales, 8 * half) };
                let s23 = unsafe { pack_q6_scales4_i16(scales, 8 * half + 4) };
                let a = _mm512_dpwssd_epi32(acc, _mm512_maddubs_epi16(q01, act_01), s01);
                acc = _mm512_dpwssd_epi32(a, _mm512_maddubs_epi16(q23, act_23), s23);
            }
            let scaled =
                _mm512_reduce_add_epi32(acc) - unsafe { q6_k_offset_avx2(scales, activation) };
            sum += q6_k_combine(weight, activation, scaled);
        }
        sum
    }
}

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
    if rows >= 8 && rows.saturating_mul(k) >= 32 * 1024 {
        let base_ptr = bytes.as_mut_ptr() as usize;
        let err_slot = std::sync::Mutex::new(None::<onnx_runtime_ep_api::EpError>);
        let run_range = |start: usize, end: usize| {
            for row in start..end {
                // SAFETY: `[start..end]` are strictly disjoint across tasks and
                // each row occupies `stride` bytes inside `bytes`.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut((base_ptr as *mut u8).add(row * stride), stride)
                };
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
            (0..tasks).into_par_iter().for_each(|task| {
                let start = task * rows / tasks;
                let end = (task + 1) * rows / tasks;
                if start < end {
                    run_range(start, end);
                }
            });
        } else {
            crate::task_runtime::for_each_range(rows, 1, run_range);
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
        onnx_runtime_ep_api::record_kernel_variant!(
            "packed_projection.q8_k.rows8",
            "Q8_K activations against persistent 8-row Q4_K repack (4-row prefill tiles, row tails): rows={rows}, K={k}, N={n}"
        );
    } else {
        onnx_runtime_ep_api::record_kernel_variant!(
            "packed_projection.q8_k",
            "Q8_K activation integer super-block dots: format={format:?}, rows={rows}, K={k}, N={n}"
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::block_quantized_matmul::BlockFormat;
    use onnx_runtime_ir::dequantize_packed::Format;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u32 {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (self.0 >> 33) as u32
        }
        fn unit(&mut self) -> f32 {
            self.next() as f32 / (1u64 << 31) as f32 - 1.
        }
    }

    fn weight_blocks(format: KFormat, blocks: usize, seed: u64) -> Vec<u8> {
        let mut rng = Lcg(seed);
        let mut bytes: Vec<u8> = (0..blocks * format.bytes())
            .map(|_| rng.next() as u8)
            .collect();
        for block in bytes.chunks_exact_mut(format.bytes()) {
            let mut put = |at: usize, value: f32| {
                block[at..at + 2].copy_from_slice(&half::f16::from_f32(value).to_le_bytes())
            };
            match format {
                KFormat::Q4K | KFormat::Q5K => {
                    put(0, 0.003 + 0.01 * rng.unit().abs());
                    put(2, 0.002 + 0.01 * rng.unit().abs());
                }
                KFormat::Q6K => put(208, 0.001 + 0.01 * rng.unit().abs()),
            }
        }
        bytes
    }

    fn decoded(format: KFormat, weights: &[u8]) -> Vec<f32> {
        let block_format = match format {
            KFormat::Q4K => BlockFormat::Onnx(Format::Q4K),
            KFormat::Q5K => BlockFormat::Q5K,
            KFormat::Q6K => BlockFormat::Q6K,
        };
        let decode = block_format.scalar_decoder();
        let mut values = vec![0.; weights.len() / format.bytes() * QK_K];
        for (block, out) in weights
            .chunks_exact(format.bytes())
            .zip(values.chunks_exact_mut(QK_K))
        {
            decode(block, out);
        }
        values
    }

    fn quantized(values: &[f32]) -> Vec<u8> {
        let blocks = values.len().div_ceil(QK_K);
        let mut bytes = vec![0xa5; blocks * ACTIVATION_BYTES];
        for (chunk, target) in values
            .chunks(QK_K)
            .zip(bytes.chunks_exact_mut(ACTIVATION_BYTES))
        {
            quantize_block(chunk, target);
        }
        bytes
    }

    #[test]
    fn packed_scale_unpack_matches_per_index_reference() {
        let reference = |scales: &[u8], index: usize| -> (u8, u8) {
            if index < 4 {
                (scales[index] & 63, scales[index + 4] & 63)
            } else {
                (
                    (scales[index + 4] & 0x0f) | ((scales[index - 4] >> 6) << 4),
                    (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4),
                )
            }
        };
        let mut rng = Lcg(42);
        for _ in 0..256 {
            let block: Vec<u8> = (0..Q4_K_BYTES).map(|_| rng.next() as u8).collect();
            let (scales, mins) = q4_k_scales(&block);
            for sub in 0..8 {
                assert_eq!((scales[sub], mins[sub]), reference(&block[4..16], sub));
            }
        }
    }

    /// Independent ggml-layout encoders: quant values, scales and minimums are
    /// chosen directly, so the oracle never consults the kernel's decoders.
    fn encode_q4_k(d: f32, dmin: f32, scales: [u8; 8], mins: [u8; 8], q: &[u8]) -> Vec<u8> {
        let mut block = vec![0u8; Q4_K_BYTES];
        block[0..2].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
        block[2..4].copy_from_slice(&half::f16::from_f32(dmin).to_le_bytes());
        let packed = &mut block[4..16];
        for j in 0..4 {
            packed[j] = scales[j] | ((scales[j + 4] >> 4) << 6);
            packed[j + 4] = mins[j] | ((mins[j + 4] >> 4) << 6);
            packed[j + 8] = (scales[j + 4] & 15) | ((mins[j + 4] & 15) << 4);
        }
        for (index, &value) in q.iter().enumerate() {
            let (sub, lane) = (index / 32, index % 32);
            block[16 + sub / 2 * 32 + lane] |= value << (4 * (sub % 2));
        }
        block
    }

    fn encode_q6_k(d: f32, scales: [i8; 16], q: &[u8]) -> Vec<u8> {
        let mut block = vec![0u8; Q6_K_BYTES];
        for (index, &value) in q.iter().enumerate() {
            let (half, quarter, lane) = (index / 128, index % 128 / 32, index % 32);
            block[64 * half + 32 * (quarter & 1) + lane] |= (value & 15) << (4 * (quarter / 2));
            block[128 + 32 * half + lane] |= (value >> 4) << (2 * quarter);
        }
        for (target, scale) in block[192..208].iter_mut().zip(scales) {
            *target = scale as u8;
        }
        block[208..210].copy_from_slice(&half::f16::from_f32(d).to_le_bytes());
        block
    }

    /// ggml dot semantics computed per element in exact integers, combined
    /// with the documented f32 order (row sums start from +0).
    fn oracle(format: KFormat, weight: &[u8], q: &[u8], params: &[i32], activation: &[u8]) -> f32 {
        let codes = |i: usize| i64::from(activation[4 + i] as i8);
        match format {
            KFormat::Q4K | KFormat::Q5K => {
                let (scales, mins) = (&params[..8], &params[8..]);
                let scaled: i64 = (0..QK_K)
                    .map(|i| i64::from(scales[i / 32]) * i64::from(q[i]) * codes(i))
                    .sum();
                let minimum: i64 = (0..QK_K).map(|i| i64::from(mins[i / 32]) * codes(i)).sum();
                0f32 + q4_k_combine(weight, activation, scaled as i32, minimum as i32)
            }
            KFormat::Q6K => {
                let scaled: i64 = (0..QK_K)
                    .map(|i| i64::from(params[i / 16]) * (i64::from(q[i]) - 32) * codes(i))
                    .sum();
                0f32 + q6_k_combine(weight, activation, scaled as i32)
            }
        }
    }

    #[test]
    fn extreme_blocks_match_independent_integer_oracle_on_every_dispatch() {
        let mut rng = Lcg(9);
        let saturated_activation = |sign: f32| {
            let mut x = vec![sign * 1e30f32; QK_K];
            x[0] = -sign * 1e30;
            x
        };
        let activations = [
            saturated_activation(1.),
            saturated_activation(-1.),
            (0..QK_K)
                .map(|i| if i % 2 == 0 { 2.5e-38 } else { -2.5e-38 })
                .collect(),
            (0..QK_K).map(|_| 1e3 * rng.unit()).collect::<Vec<f32>>(),
        ];
        let q4_cases: [(Vec<u8>, [u8; 8], [u8; 8]); 3] = [
            (vec![15; QK_K], [63; 8], [63; 8]),
            (vec![0; QK_K], [0; 8], [63; 8]),
            (
                (0..QK_K).map(|_| (rng.next() % 16) as u8).collect(),
                [1, 63, 17, 32, 5, 48, 63, 0],
                [63, 0, 9, 40, 63, 1, 22, 33],
            ),
        ];
        let q6_cases: [(Vec<u8>, [i8; 16]); 3] = [
            (vec![63; QK_K], [127; 16]),
            (vec![0; QK_K], [-128; 16]),
            (
                (0..QK_K).map(|_| (rng.next() % 64) as u8).collect(),
                core::array::from_fn(|i| if i % 2 == 0 { -128 } else { 127 - i as i8 }),
            ),
        ];
        for x in &activations {
            let activation = quantized(x);
            let check = |format: KFormat, weight: &[u8], expected: f32| {
                let scalar = format.scalar_row_dot()(weight, &activation);
                assert!(scalar.is_finite());
                assert_eq!(
                    scalar.to_bits(),
                    expected.to_bits(),
                    "{format:?} scalar vs oracle"
                );
                assert_eq!(
                    format.row_dot()(weight, &activation).to_bits(),
                    expected.to_bits(),
                    "{format:?} dispatch vs oracle"
                );
            };
            for (q, scales, mins) in &q4_cases {
                let weight = encode_q4_k(0.75, 0.375, *scales, *mins, q);
                let params: Vec<i32> = scales.iter().chain(mins).map(|&v| i32::from(v)).collect();
                check(
                    KFormat::Q4K,
                    &weight,
                    oracle(KFormat::Q4K, &weight, q, &params, &activation),
                );
            }
            for (q, scales) in &q6_cases {
                let weight = encode_q6_k(0.5, *scales, q);
                let params: Vec<i32> = scales.iter().map(|&v| i32::from(v)).collect();
                check(
                    KFormat::Q6K,
                    &weight,
                    oracle(KFormat::Q6K, &weight, q, &params, &activation),
                );
            }
        }
    }

    #[test]
    fn activation_scale_follows_first_signed_maximum_and_extremes() {
        let first_negative = quantized(&[-2., 2., 1.]);
        assert_eq!(activation_scale(&first_negative), 1. / (-127f32 / -2.));
        assert_eq!(first_negative[4] as i8, -127);
        assert_eq!(first_negative[5] as i8, 127);
        let first_positive = quantized(&[2., -2., 1.]);
        assert_eq!(activation_scale(&first_positive), 1. / (-127. / 2.));
        assert_eq!(first_positive[4] as i8, -127);
        assert_eq!(first_positive[5] as i8, 127);
        assert_eq!(first_positive[6] as i8, nearest_int(-63.5) as i8);
        let huge = quantized(&[f32::MAX, -f32::MAX / 2.]);
        assert!(activation_scale(&huge).is_finite());
        assert_eq!(huge[4] as i8, -127);
        assert_eq!(huge[5] as i8, nearest_int(63.5) as i8);
        // Outside ggml's nearest_int range: a maximum below 127/f32::MAX
        // overflows iscale, and q8_k explicitly stores the all-zero block.
        let tiny = quantized(&[f32::MIN_POSITIVE, -f32::MIN_POSITIVE, 0.]);
        assert_eq!(activation_scale(&tiny), 0.);
        assert!(tiny[4..4 + QK_K + 32].iter().all(|&b| b == 0));
    }

    #[test]
    fn quantization_matches_ggml_q8_k_reference() {
        let mut values = vec![0f32; QK_K];
        values[3] = -2.;
        values[7] = 2.;
        values[8] = 1.;
        values[9] = 0.5 * 2. / 127.;
        values[10] = 1.5 * 2. / 127.;
        values[20] = -1.;
        let block = quantized(&values);
        let d = f32::from_le_bytes(block[..4].try_into().unwrap());
        assert_eq!(d, 1. / (-127f32 / -2.));
        let codes: Vec<i8> = block[4..4 + QK_K].iter().map(|&b| b as i8).collect();
        assert_eq!(codes[3], -127);
        assert_eq!(codes[7], 127);
        assert_eq!(codes[8], nearest_int(63.5f32) as i8);
        assert_eq!(nearest_int(63.5), 64);
        assert_eq!(nearest_int(62.5), 62);
        assert_eq!(nearest_int(-0.5), 0);
        assert_eq!(codes[20], nearest_int(-63.5) as i8);
        let first_sum: i32 = codes[..16].iter().map(|&c| i32::from(c)).sum();
        assert_eq!(activation_sum(&block, 0), first_sum);
        assert_eq!(activation_sum(&block, 1), i32::from(codes[20]));
        let zero = quantized(&[0.; 40]);
        assert!(zero.iter().all(|&b| b == 0), "zero and padded lanes clear");
    }

    #[test]
    fn integer_dots_match_decoded_reference_and_avx2_is_bit_identical() {
        for format in [KFormat::Q4K, KFormat::Q5K, KFormat::Q6K] {
            for (seed, blocks) in [(1, 1), (2, 3), (3, 8)] {
                let weights = weight_blocks(format, blocks, seed);
                let mut rng = Lcg(seed + 100);
                let x: Vec<f32> = (0..blocks * QK_K).map(|_| 3. * rng.unit()).collect();
                let activations = quantized(&x);
                let scalar = format.scalar_row_dot()(&weights, &activations);
                assert_eq!(
                    scalar.to_bits(),
                    format.row_dot()(&weights, &activations).to_bits(),
                    "{format:?} dispatch must be bit-identical to scalar"
                );
                let weight = decoded(format, &weights);
                let mut expected = 0f64;
                let mut magnitude = 0f64;
                for (index, &w) in weight.iter().enumerate() {
                    let block = &activations[index / QK_K * ACTIVATION_BYTES..];
                    let a = f64::from(activation_scale(block))
                        * f64::from(block[4 + index % QK_K] as i8);
                    expected += f64::from(w) * a;
                    magnitude += (f64::from(w) * a).abs();
                }
                let bound = 64. * f64::from(f32::EPSILON) * magnitude + 1e-6;
                assert!(
                    (f64::from(scalar) - expected).abs() <= bound,
                    "{format:?} blocks={blocks}: {scalar} vs {expected} (bound {bound})"
                );
            }
        }
    }

    #[test]
    fn projection_handles_rows_bias_partial_k_and_rejects_non_finite() {
        // Two shards of N=11 features: tiled features plus per-row tails at
        // both a zero and a non-zero shard offset.
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build()
            .unwrap()
            .install(projection_handles_rows_bias_partial_k_and_rejects_non_finite_body);
    }

    #[test]
    fn tiled_dots_are_bit_identical_to_single_row_dots() {
        for format in [KFormat::Q4K, KFormat::Q6K] {
            for (seed, blocks) in [(11, 1), (12, 3), (13, 8)] {
                let stride = blocks * format.bytes();
                let weights = weight_blocks(format, TILE * blocks, seed);
                let mut rng = Lcg(seed + 7);
                let x: Vec<f32> = (0..blocks * QK_K)
                    .map(|i| if i % 97 == 0 { -1e4 } else { 5. * rng.unit() })
                    .collect();
                let activations = quantized(&x);
                let rows: [&[u8]; TILE] =
                    std::array::from_fn(|lane| &weights[lane * stride..(lane + 1) * stride]);
                for tile in [format.tile_dot(), format.scalar_tile_dot()] {
                    let dots = tile(rows, &activations);
                    for lane in 0..TILE {
                        assert_eq!(
                            dots[lane].to_bits(),
                            format.scalar_row_dot()(rows[lane], &activations).to_bits(),
                            "{format:?} blocks={blocks} lane={lane}"
                        );
                    }
                }
            }
        }
    }

    fn projection_handles_rows_bias_partial_k_and_rejects_non_finite_body() {
        use super::super::{ActivationArithmetic, PackedProjectionPlan};
        let (rows, k, n) = (3usize, 300usize, 11usize);
        let blocks = k.div_ceil(QK_K);
        for format in [KFormat::Q4K, KFormat::Q5K, KFormat::Q6K] {
            let block_format = match format {
                KFormat::Q4K => BlockFormat::Onnx(Format::Q4K),
                KFormat::Q5K => BlockFormat::Q5K,
                KFormat::Q6K => BlockFormat::Q6K,
            };
            let packed = weight_blocks(format, n * blocks, 7);
            let x: Vec<f32> = (0..rows * k)
                .map(|i| ((i * 37 % 101) as f32 - 50.) / 17.)
                .collect();
            let bias: Vec<f32> = (0..n).map(|i| i as f32 - 2.).collect();
            let plan = PackedProjectionPlan::for_current_pool(ActivationArithmetic::Q8K);
            let layout = plan.layout(rows, k, n).unwrap();
            let mut backing = vec![91f32; layout.bytes() / 4];
            let mut actual = vec![37f32; rows * n];
            let mut scratch =
                super::super::super::decoded_projection::ProjectionScratch::test_binding(
                    &mut backing,
                );
            plan.project(
                block_format,
                &packed,
                &x,
                rows,
                k,
                n,
                Some(&bias),
                &mut scratch,
                &mut actual,
            )
            .unwrap();
            let stride = blocks * format.bytes();
            for row in 0..rows {
                let mut padded = x[row * k..(row + 1) * k].to_vec();
                padded.resize(blocks * QK_K, 0.);
                let activations = quantized(&padded);
                for feature in 0..n {
                    let expected = format.scalar_row_dot()(
                        &packed[feature * stride..(feature + 1) * stride],
                        &activations,
                    ) + bias[feature];
                    assert_eq!(actual[row * n + feature].to_bits(), expected.to_bits());
                }
            }
            let mut bad = x.clone();
            bad[k + 4] = f32::NAN;
            let error = plan
                .project(
                    block_format,
                    &packed,
                    &bad,
                    rows,
                    k,
                    n,
                    None,
                    &mut scratch,
                    &mut actual,
                )
                .unwrap_err()
                .to_string();
            assert!(
                error.contains("row 1 column 4") && error.contains("float32"),
                "{error}"
            );
        }
        assert!(
            KFormat::from_format(BlockFormat::Onnx(Format::Q4_0))
                .unwrap_err()
                .to_string()
                .contains("gguf:q4_k")
        );
    }

    #[test]
    fn rows8_repack_dots_are_bit_identical_to_original_rows() {
        let mut rng = Lcg(77);
        for blocks in [1usize, 2, 3] {
            let n = 16;
            let weights = weight_blocks(KFormat::Q4K, n * blocks, 100 + blocks as u64);
            let k = blocks * QK_K;
            let mut repacked = vec![0xcd; q4_k_rows8_bytes(k, n).unwrap()];
            repack_q4_k_rows8(&weights, k, n, &mut repacked).unwrap();
            let x: Vec<f32> = (0..k)
                .map(|i| if i % 89 == 0 { -3e3 } else { 7. * rng.unit() })
                .collect();
            let activations = quantized(&x);
            let tile: Vec<Vec<u8>> = (0..GEMM_ROWS)
                .map(|row| {
                    let x: Vec<f32> = (0..k)
                        .map(|i| {
                            if (i + row) % 61 == 0 {
                                2e3
                            } else {
                                5. * rng.unit()
                            }
                        })
                        .collect();
                    quantized(&x)
                })
                .collect();
            let tile: [&[u8]; GEMM_ROWS] = std::array::from_fn(|row| tile[row].as_slice());
            let stride = blocks * Q4_K_BYTES;
            let group_stride = blocks * Q4_K_ROWS8_BYTES;
            for group in 0..n / ROWS8 {
                let packed_group = &repacked[group * group_stride..][..group_stride];
                for gemm in [rows8_gemm_dot(), q4_k_rows8_gemm_scalar as Rows8GemmDot] {
                    for (activation, dots) in tile.iter().zip(gemm(packed_group, tile)) {
                        for (lane, dot) in dots.iter().enumerate() {
                            let row = group * ROWS8 + lane;
                            assert_eq!(
                                dot.to_bits(),
                                q4_k_row_scalar(&weights[row * stride..][..stride], activation)
                                    .to_bits(),
                                "gemm blocks={blocks} row={row}"
                            );
                        }
                    }
                }
                for dot in [rows8_dot(), q4_k_rows8_scalar as Rows8Dot] {
                    let dots = dot(packed_group, &activations);
                    for (lane, dot) in dots.iter().enumerate() {
                        let row = group * ROWS8 + lane;
                        assert_eq!(
                            dot.to_bits(),
                            q4_k_row_scalar(&weights[row * stride..][..stride], &activations)
                                .to_bits(),
                            "blocks={blocks} row={row}"
                        );
                    }
                }
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("avx2") {
                    for (lane, dot) in q4_k_rows8_avx2_dispatch(packed_group, &activations)
                        .iter()
                        .enumerate()
                    {
                        let row = group * ROWS8 + lane;
                        assert_eq!(
                            dot.to_bits(),
                            q4_k_row_scalar(&weights[row * stride..][..stride], &activations)
                                .to_bits(),
                            "avx2 rows8 blocks={blocks} row={row}"
                        );
                    }
                    for (activation, dots) in tile
                        .iter()
                        .zip(q4_k_rows8_gemm_avx2_dispatch(packed_group, tile))
                    {
                        for (lane, dot) in dots.iter().enumerate() {
                            let row = group * ROWS8 + lane;
                            assert_eq!(
                                dot.to_bits(),
                                q4_k_row_scalar(&weights[row * stride..][..stride], activation)
                                    .to_bits(),
                                "avx2 rows8 gemm blocks={blocks} row={row}"
                            );
                        }
                    }
                }
            }
            if let Some(gemm16_4) = rows16_gemm4_dot() {
                let g0 = &repacked[..group_stride];
                let g1 = &repacked[group_stride..2 * group_stride];
                for (activation, dots) in tile.iter().zip(gemm16_4(g0, g1, tile)) {
                    for (lane, dot) in dots.iter().enumerate() {
                        assert_eq!(
                            dot.to_bits(),
                            q4_k_row_scalar(&weights[lane * stride..][..stride], activation)
                                .to_bits(),
                            "rows16 gemm4 blocks={blocks} row={lane}"
                        );
                    }
                }
            }
            if let Some(gemm16_8) = rows16_gemm8_dot() {
                let g0 = &repacked[..group_stride];
                let g1 = &repacked[group_stride..2 * group_stride];
                let tile8: [&[u8]; GEMM_ROWS8] = std::array::from_fn(|r| tile[r % GEMM_ROWS]);
                for (activation, dots) in tile8.iter().zip(gemm16_8(g0, g1, tile8)) {
                    for (lane, dot) in dots.iter().enumerate() {
                        assert_eq!(
                            dot.to_bits(),
                            q4_k_row_scalar(&weights[lane * stride..][..stride], activation)
                                .to_bits(),
                            "rows16 gemm8 blocks={blocks} row={lane}"
                        );
                    }
                }
            }
        }
        let error = repack_q4_k_rows8(&[0; Q4_K_BYTES], QK_K, 1, &mut [0; 1])
            .unwrap_err()
            .to_string();
        assert!(error.contains("rows8 repack storage"), "{error}");
    }

    #[test]
    fn rows8_projection_matches_original_layout_across_shards_and_tails() {
        let (rows, k, n) = (3usize, 300usize, 29usize);
        let blocks = k.div_ceil(QK_K);
        let format = BlockFormat::Onnx(Format::Q4K);
        let packed = weight_blocks(KFormat::Q4K, n * blocks, 5);
        let mut repacked = vec![0; q4_k_rows8_bytes(k, n).unwrap()];
        repack_q4_k_rows8(&packed, k, n, &mut repacked).unwrap();
        let bias: Vec<f32> = (0..n).map(|i| i as f32 * 0.25 - 3.).collect();
        for threads in [0usize, 1, 3, 5] {
            let run = || {
                for rows in [1usize, rows, GEMM_ROWS, 2 * GEMM_ROWS + 1] {
                    let x: Vec<f32> = (0..rows * k)
                        .map(|i| ((i * 53 % 97) as f32 - 48.) / 13.)
                        .collect();
                    let run = |rows8: Option<&[u8]>| {
                        let mut backing = vec![
                            0f32;
                            super::super::PackedProjectionPlan::Q8K
                                .layout(rows, k, n)
                                .unwrap()
                                .bytes()
                                / 4
                        ];
                        let mut scratch =
                                super::super::super::decoded_projection::ProjectionScratch::test_binding(
                                    &mut backing,
                                );
                        let mut output = vec![f32::NAN; rows * n];
                        match rows8 {
                            Some(rows8) => project_rows8(
                                format,
                                &packed,
                                rows8,
                                &x,
                                rows,
                                k,
                                n,
                                Some(&bias),
                                &mut scratch,
                                &mut output,
                            ),
                            None => project(
                                format,
                                &packed,
                                &x,
                                rows,
                                k,
                                n,
                                Some(&bias),
                                &mut scratch,
                                &mut output,
                            ),
                        }
                        .unwrap();
                        output.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                    };
                    assert_eq!(
                        run(Some(&repacked)),
                        run(None),
                        "threads={threads} rows={rows}"
                    );
                }
            };
            if threads == 0 {
                run();
            } else {
                rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap()
                    .install(run);
            }
        }
        let mut backing = vec![
            0f32;
            super::super::PackedProjectionPlan::Q8K
                .layout(rows, k, n)
                .unwrap()
                .bytes()
                / 4
        ];
        let mut scratch =
            super::super::super::decoded_projection::ProjectionScratch::test_binding(&mut backing);
        let error = project_rows8(
            BlockFormat::Q6K,
            &weight_blocks(KFormat::Q6K, n * blocks, 1),
            &repacked,
            &vec![0.; rows * k],
            rows,
            k,
            n,
            None,
            &mut scratch,
            &mut vec![0.; rows * n],
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("gguf:q4_k"), "{error}");
    }

    #[test]
    fn q6_k_tile_gemm_m_is_bit_identical_to_scalar() {
        let mut rng = Lcg(91);
        for blocks in [1usize, 2, 3] {
            let k = blocks * QK_K;
            let weights = weight_blocks(KFormat::Q6K, TILE * blocks, 200 + blocks as u64);
            let stride = blocks * Q6_K_BYTES;
            let tile_w: [&[u8]; TILE] =
                std::array::from_fn(|lane| &weights[lane * stride..][..stride]);
            let act_rows: Vec<Vec<u8>> = (0..GEMM_ROWS16)
                .map(|row| {
                    let x: Vec<f32> = (0..k)
                        .map(|i| {
                            if (i + row) % 71 == 0 {
                                -2.5e3
                            } else {
                                6. * rng.unit()
                            }
                        })
                        .collect();
                    quantized(&x)
                })
                .collect();
            if let Some(gemm4) = KFormat::Q6K.tile_gemm4_dot() {
                let a4: [&[u8]; GEMM_ROWS] = std::array::from_fn(|r| act_rows[r].as_slice());
                for (r, dots) in gemm4(tile_w, a4).into_iter().enumerate() {
                    for (lane, dot) in dots.into_iter().enumerate() {
                        assert_eq!(
                            dot.to_bits(),
                            q6_k_row_scalar(tile_w[lane], a4[r]).to_bits(),
                            "q6_k gemm4 blocks={blocks} r={r} lane={lane}"
                        );
                    }
                }
            }
            if let Some(gemm8) = KFormat::Q6K.tile_gemm8_dot() {
                let a8: [&[u8]; GEMM_ROWS8] = std::array::from_fn(|r| act_rows[r].as_slice());
                for (r, dots) in gemm8(tile_w, a8).into_iter().enumerate() {
                    for (lane, dot) in dots.into_iter().enumerate() {
                        assert_eq!(
                            dot.to_bits(),
                            q6_k_row_scalar(tile_w[lane], a8[r]).to_bits(),
                            "q6_k gemm8 blocks={blocks} r={r} lane={lane}"
                        );
                    }
                }
            }
            if let Some(gemm16) = KFormat::Q6K.tile_gemm16_dot() {
                let a16: [&[u8]; GEMM_ROWS16] = std::array::from_fn(|r| act_rows[r].as_slice());
                for (r, dots) in gemm16(tile_w, a16).into_iter().enumerate() {
                    for (lane, dot) in dots.into_iter().enumerate() {
                        assert_eq!(
                            dot.to_bits(),
                            q6_k_row_scalar(tile_w[lane], a16[r]).to_bits(),
                            "q6_k gemm16 blocks={blocks} r={r} lane={lane}"
                        );
                    }
                }
            }
        }
    }
}
