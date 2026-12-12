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
use super::super::decoded_projection::{ProjectionScratch, dispatch_decoded_columns};
use super::error;
use onnx_runtime_ep_api::Result;

pub(super) const QK_K: usize = 256;
pub(super) const ACTIVATION_BYTES: usize = 4 + QK_K + 32;
const Q4_K_BYTES: usize = 144;
const Q6_K_BYTES: usize = 210;
/// Output rows sharing each activation load in the tiled dot.
pub(super) const TILE: usize = 4;

pub(super) type TileDot = fn([&[u8]; TILE], &[u8]) -> [f32; TILE];

/// Output rows in one persistent Q4_K group (see [`repack_q4_k_rows8`]).
pub(super) const ROWS8: usize = 8;
/// Activation rows sharing each rows8 weight decode in the prefill GEMM tile.
pub(super) const GEMM_ROWS: usize = 4;

pub(super) type Rows8GemmDot = fn(&[u8], [&[u8]; GEMM_ROWS]) -> [[f32; ROWS8]; GEMM_ROWS];
/// One 8-row Q4_K super-block group: `d: f32[8]`, `dmin: f32[8]` (exact f16
/// widening), unpacked 6-bit `scales: u8[8 sub][8 row]`, `mins: u8[8 sub][8 row]`,
/// then each row's 128 original quant bytes.
pub(super) const Q4_K_ROWS8_BYTES: usize = 64 + 128 + ROWS8 * 128;
const ROWS8_SCALES: usize = 64;
const ROWS8_MINS: usize = 128;
const ROWS8_QUANTS: usize = 192;

pub(super) type Rows8Dot = fn(&[u8], &[u8]) -> [f32; ROWS8];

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
    for (group_index, group) in target
        .chunks_exact_mut(blocks * Q4_K_ROWS8_BYTES)
        .enumerate()
    {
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
                out[ROWS8_QUANTS + 128 * lane..][..128].copy_from_slice(&weight[16..Q4_K_BYTES]);
            }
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
            let quants = &block[ROWS8_QUANTS + 128 * lane..][..128];
            let (mut scaled, mut minimum) = (0i32, 0i32);
            for sub in 0..8 {
                let shift = 4 * (sub % 2);
                let dot: i32 = quants[sub / 2 * 32..][..32]
                    .iter()
                    .zip(&codes[32 * sub..32 * sub + 32])
                    .map(|(&packed, &code)| {
                        i32::from((packed >> shift) & 15) * i32::from(code as i8)
                    })
                    .sum();
                scaled += i32::from(block[ROWS8_SCALES + 8 * sub + lane]) * dot;
                minimum += i32::from(block[ROWS8_MINS + 8 * sub + lane])
                    * (activation_sum(activation, 2 * sub)
                        + activation_sum(activation, 2 * sub + 1));
            }
            *sum += (d * rows8_f32(block, 4 * lane)) * scaled as f32
                - (d * rows8_f32(block, 32 + 4 * lane)) * minimum as f32;
        }
    }
    sums
}

pub(super) fn rows8_dot() -> Rows8Dot {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        return q4_k_rows8_avx2_dispatch;
    }
    q4_k_rows8_scalar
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
    if std::arch::is_x86_feature_detected!("avx2") {
        return q4_k_rows8_gemm_avx2_dispatch;
    }
    q4_k_rows8_gemm_scalar
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum KFormat {
    Q4K,
    Q6K,
}

impl KFormat {
    pub(super) fn from_format(format: BlockFormat) -> Result<Self> {
        use onnx_runtime_ir::dequantize_packed::Format;
        match format {
            BlockFormat::Onnx(Format::Q4K) => Ok(Self::Q4K),
            BlockFormat::Q6K | BlockFormat::Onnx(Format::Q6K) => Ok(Self::Q6K),
            _ => Err(error(format!(
                "activation_arithmetic='q8_k' does not implement weight format {format:?}; use gguf:q4_k or gguf:q6_k weights, or select activation_arithmetic='float32' with block_layout_version=1"
            ))),
        }
    }

    fn bytes(self) -> usize {
        match self {
            Self::Q4K => Q4_K_BYTES,
            Self::Q6K => Q6_K_BYTES,
        }
    }

    pub(super) fn row_dot(self) -> fn(&[u8], &[u8]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return match self {
                Self::Q4K => q4_k_row_avx2_dispatch,
                Self::Q6K => q6_k_row_avx2_dispatch,
            };
        }
        self.scalar_row_dot()
    }

    pub(super) fn scalar_row_dot(self) -> fn(&[u8], &[u8]) -> f32 {
        match self {
            Self::Q4K => q4_k_row_scalar,
            Self::Q6K => q6_k_row_scalar,
        }
    }

    pub(super) fn tile_dot(self) -> TileDot {
        #[cfg(target_arch = "x86_64")]
        if std::arch::is_x86_feature_detected!("avx2") {
            return match self {
                Self::Q4K => q4_k_tile_avx2_dispatch,
                Self::Q6K => q6_k_tile_avx2_dispatch,
            };
        }
        self.scalar_tile_dot()
    }

    pub(super) fn scalar_tile_dot(self) -> TileDot {
        match self {
            Self::Q4K => {
                |weights, activations| weights.map(|weights| q4_k_row_scalar(weights, activations))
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
    let columns = if rows > 1 && n > 1 {
        rows.checked_mul(n).ok_or_else(invalid)?
    } else {
        0
    };
    let bytes = rows
        .checked_mul(k.div_ceil(QK_K))
        .and_then(|n| n.checked_mul(ACTIVATION_BYTES))
        .ok_or_else(invalid)?;
    Ok((columns, bytes))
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
    target.fill(0);
    if amax == 0. {
        return;
    }
    let iscale = -127. / max;
    // ggml asserts |iscale * x| <= 2^22 - 1 in nearest_int, so it leaves a
    // finite maximum below 127 / f32::MAX (iscale overflows) undefined. q8_k
    // defines such a block as ggml's all-zero block: every magnitude is below
    // 4e-37, so its exact contribution is below any representable product.
    if !iscale.is_finite() {
        return;
    }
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
            let mut accumulators = [_mm256_setzero_si256(); ROWS8];
            for pair in 0..4 {
                // SAFETY: a 1216-byte rows8 group holds 8x128 quant bytes at
                // 192 and the 292-byte activation block 256 codes at 4.
                let first = unsafe { load(activation, 4 + 64 * pair) };
                let second = unsafe { load(activation, 4 + 64 * pair + 32) };
                for (lane, accumulator) in accumulators.iter_mut().enumerate() {
                    let packed = unsafe { load(block, ROWS8_QUANTS + 128 * lane + 32 * pair) };
                    let low = _mm256_and_si256(packed, nibbles);
                    let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                    let first = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(low, first),
                        _mm256_set1_epi16(i16::from(block[ROWS8_SCALES + 16 * pair + lane])),
                    );
                    let second = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(high, second),
                        _mm256_set1_epi16(i16::from(block[ROWS8_SCALES + 16 * pair + 8 + lane])),
                    );
                    *accumulator = _mm256_add_epi32(*accumulator, _mm256_add_epi32(first, second));
                }
            }
            let [a0, a1, a2, a3, a4, a5, a6, a7] = accumulators;
            // hadd tree: u0 = [r0..r3 low halves | r0..r3 high halves].
            let u0 = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
            let u1 = _mm256_hadd_epi32(_mm256_hadd_epi32(a4, a5), _mm256_hadd_epi32(a6, a7));
            let scaled = _mm256_add_epi32(
                _mm256_permute2x128_si256::<0x20>(u0, u1),
                _mm256_permute2x128_si256::<0x31>(u0, u1),
            );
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

    /// One rows8 group against `GEMM_ROWS` activation rows (the llama.cpp
    /// `gemm_q4_K_8x8_q8_K` structure): each weight row's nibbles are loaded
    /// and split once per block and feed every activation row. Per
    /// (activation row, weight row) the integer sums and f32 combine sequence
    /// equal [`q4_k_rows8`]'s, so results are bit-identical.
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
            let mut accumulators = [[_mm256_setzero_si256(); ROWS8]; GEMM_ROWS];
            for lane in 0..ROWS8 {
                let mut lane_sums = [_mm256_setzero_si256(); GEMM_ROWS];
                for pair in 0..4 {
                    // SAFETY: a 1216-byte rows8 group holds 8x128 quant bytes
                    // at 192; each 292-byte activation block 256 codes at 4.
                    let packed = unsafe { load(block, ROWS8_QUANTS + 128 * lane + 32 * pair) };
                    let low = _mm256_and_si256(packed, nibbles);
                    let high = _mm256_and_si256(_mm256_srli_epi16::<4>(packed), nibbles);
                    let low_scale =
                        _mm256_set1_epi16(i16::from(block[ROWS8_SCALES + 16 * pair + lane]));
                    let high_scale =
                        _mm256_set1_epi16(i16::from(block[ROWS8_SCALES + 16 * pair + 8 + lane]));
                    for (sum, activation) in lane_sums.iter_mut().zip(rows) {
                        let first = unsafe { load(activation, 4 + 64 * pair) };
                        let second = unsafe { load(activation, 4 + 64 * pair + 32) };
                        let first = _mm256_madd_epi16(_mm256_maddubs_epi16(low, first), low_scale);
                        let second =
                            _mm256_madd_epi16(_mm256_maddubs_epi16(high, second), high_scale);
                        *sum = _mm256_add_epi32(*sum, _mm256_add_epi32(first, second));
                    }
                }
                for (row, sum) in lane_sums.into_iter().enumerate() {
                    accumulators[row][lane] = sum;
                }
            }
            for ((total, accumulators), activation) in sums.iter_mut().zip(accumulators).zip(rows) {
                let [a0, a1, a2, a3, a4, a5, a6, a7] = accumulators;
                let u0 = _mm256_hadd_epi32(_mm256_hadd_epi32(a0, a1), _mm256_hadd_epi32(a2, a3));
                let u1 = _mm256_hadd_epi32(_mm256_hadd_epi32(a4, a5), _mm256_hadd_epi32(a6, a7));
                let scaled = _mm256_add_epi32(
                    _mm256_permute2x128_si256::<0x20>(u0, u1),
                    _mm256_permute2x128_si256::<0x31>(u0, u1),
                );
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
/// including partial-K padding.
fn prepare_activations<'a>(
    input: &[f32],
    rows: usize,
    k: usize,
    bytes: &'a mut [u8],
) -> Result<&'a [u8]> {
    let stride = k.div_ceil(QK_K) * ACTIVATION_BYTES;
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
    if KFormat::from_format(format)? != KFormat::Q4K || q4_k_rows8_bytes(k, n) != Some(rows8.len())
    {
        return Err(error(format!(
            "q8_k rows8 projection requires a gguf:q4_k weight and its {}-byte repack for K={k}, N={n}, got format {format:?} and {} bytes; repack with repack_q4_k_rows8 or use the original layout",
            q4_k_rows8_bytes(k, n).unwrap_or(0),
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
    let (column_count, activation_bytes) = geometry(rows, k, n)?;
    let (column_major, activation_storage) =
        scratch.split_initialized_bytes(column_count, activation_bytes)?;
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
    let row_dot = format.row_dot();
    let tile_dot = format.tile_dot();
    let transpose = rows > 1 && n > 1;
    let columns = if transpose {
        &mut *column_major
    } else {
        &mut *output
    };
    let weights = |feature: usize| &packed[feature * stride..(feature + 1) * stride];
    let bias_of = |feature: usize| bias.map_or(0., |bias| bias[feature]);
    let rows8_dot = rows8_dot();
    let rows8_gemm_dot = rows8_gemm_dot();
    let group_stride = blocks * Q4_K_ROWS8_BYTES;
    let grouped = n / ROWS8 * ROWS8;
    dispatch_decoded_columns(columns, rows, &|first, columns| {
        // Full 8-aligned rows8 groups first; otherwise tiles of TILE features
        // share every activation load (stopping at the next group boundary so
        // later groups stay aligned) and the rest use the single-row dot. All
        // three are bit-identical per feature.
        let end = first + columns.len() / rows;
        let mut feature = first;
        while feature < end {
            let local = &mut columns[(feature - first) * rows..];
            if let Some(rows8) = rows8
                && feature.is_multiple_of(ROWS8)
                && feature + ROWS8 <= end.min(grouped)
            {
                let group = &rows8[feature / ROWS8 * group_stride..][..group_stride];
                let mut row = 0;
                while row + GEMM_ROWS <= rows {
                    let tile = std::array::from_fn(|offset| {
                        &activations[(row + offset) * activation_stride..][..activation_stride]
                    });
                    for (offset, dots) in rows8_gemm_dot(group, tile).into_iter().enumerate() {
                        for (lane, dot) in dots.into_iter().enumerate() {
                            local[lane * rows + row + offset] = dot + bias_of(feature + lane);
                        }
                    }
                    row += GEMM_ROWS;
                }
                for (row, activation) in activations
                    .chunks_exact(activation_stride)
                    .enumerate()
                    .skip(row)
                {
                    for (lane, dot) in rows8_dot(group, activation).into_iter().enumerate() {
                        local[lane * rows + row] = dot + bias_of(feature + lane);
                    }
                }
                feature += ROWS8;
                continue;
            }
            let stop = if rows8.is_some() {
                end.min((feature / ROWS8 + 1) * ROWS8)
            } else {
                end
            };
            if feature + TILE <= stop {
                let tile_weights = std::array::from_fn(|lane| weights(feature + lane));
                for (row, activation) in activations.chunks_exact(activation_stride).enumerate() {
                    for (lane, dot) in tile_dot(tile_weights, activation).into_iter().enumerate() {
                        local[lane * rows + row] = dot + bias_of(feature + lane);
                    }
                }
                feature += TILE;
            } else {
                for (value, activation) in local[..rows]
                    .iter_mut()
                    .zip(activations.chunks_exact(activation_stride))
                {
                    *value = row_dot(weights(feature), activation) + bias_of(feature);
                }
                feature += 1;
            }
        }
        Ok(())
    })?;
    if transpose {
        for (row, target) in output.chunks_exact_mut(n).enumerate() {
            for (feature, value) in target.iter_mut().enumerate() {
                *value = column_major[feature * rows + row];
            }
        }
    }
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
                KFormat::Q4K => {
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
            KFormat::Q4K => {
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
        for format in [KFormat::Q4K, KFormat::Q6K] {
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
        for format in [KFormat::Q4K, KFormat::Q6K] {
            let block_format = match format {
                KFormat::Q4K => BlockFormat::Onnx(Format::Q4K),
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
}
