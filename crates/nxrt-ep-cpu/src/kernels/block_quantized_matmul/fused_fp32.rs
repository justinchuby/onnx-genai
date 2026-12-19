//! Arithmetic-preserving FP32 packed-weight projection kernels (AVX2 + FMA).
//!
//! Preserves exact IEEE-754 rounding and accumulation order of the canonical
//! row-decoded `gemm_bt_avx2::dot` path (`0 ULP` difference across all finite
//! inputs, scales, minima, tails, and biases):
//! 1. Each weight element is dequantized with the exact wire equation and
//!    operation order of `nxrt_quantization::dequantize_gguf_block`
//!    (`(d * scale) * quant - (dmin * min)` as separate `mul` then `sub` for
//!    `Q4_K`/`Q5_K`, `(d * scale_i8) * quant` for `Q6_K`, `d * quant` for
//!    `Q8_0`/`Q4_0`, and canonical block decoder for remaining formats).
//! 2. Along `K`, products accumulate into four 8-lane `__m256` vectors
//!    (`acc0..acc3`) in 32-element steps, followed by remaining 8-element steps
//!    into `acc0`, tree reduction `(acc0 + acc1) + (acc2 + acc3)`, horizontal
//!    reduction `hsum`, scalar `k % 8` tail, and optional `+ bias[col]`.
//! 3. Decode (`rows == 1`) runs a `1x2` fused packed-to-register microkernel
//!    sharing activation loads across column pairs; `rows == 2` runs a `2x1`
//!    fused microkernel sharing unpacked weights across both rows; multi-row
//!    (`rows >= 3`) runs an L1-resident `MR=16 x NC=8 x KC=256` superblock-tiled
//!    engine directly into row-major `output` without intermediate column-major
//!    staging or single-threaded transpose.

use nxrt_ep_api::Result;

use super::{BlockFormat, PackedProjectionRows, error};
use crate::kernels::decoded_projection::{DecodedProjectionPlan, ProjectionScratch};

#[inline]
pub(super) fn available() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        !crate::kernels::matmul::serial_projection_is_portable()
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        false
    }
}

#[inline]
pub(super) fn supports_format(format: BlockFormat) -> bool {
    let qk = format.qk();
    qk > 0 && super::IQ_SUPER_QK.is_multiple_of(qk) && (qk >= 32 || 32_usize.is_multiple_of(qk))
}

#[inline]
pub(super) fn available_for(format: BlockFormat) -> bool {
    available() && supports_format(format)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn linear_packed_prepared_fused(
    format: BlockFormat,
    packed: &[u8],
    input: &[f32],
    rows: usize,
    in_features: usize,
    out_features: usize,
    bias: Option<&[f32]>,
    plan: DecodedProjectionPlan,
    scratch: &ProjectionScratch<'_>,
    output: &mut [f32],
) -> Result<()> {
    let rows_meta =
        PackedProjectionRows::new(format, packed, input, rows, in_features, out_features, bias)?;
    let expected_out = rows.checked_mul(out_features).ok_or_else(|| {
        error(format!(
            "streamed projection [{rows},{in_features}] -> [{rows},{out_features}] output element count overflow"
        ))
    })?;
    if output.len() != expected_out {
        return Err(error(format!(
            "streamed projection destination geometry mismatch: has {} elements, expected {expected_out} for [{rows},{out_features}]",
            output.len()
        )));
    }
    plan.validate_scratch_capacity(rows, in_features, out_features, scratch)?;
    if expected_out == 0 {
        return Ok(());
    }
    if in_features == 0 {
        for out_row in output.chunks_exact_mut(out_features) {
            if let Some(bias) = bias {
                out_row.copy_from_slice(bias);
            } else {
                out_row.fill(0.0);
            }
        }
        return Ok(());
    }

    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        debug_assert!(available_for(format));
        // SAFETY: `available_for(format)` verified runtime `avx2` + `fma` support
        // and block-width divisibility, and `PackedProjectionRows::new` + `expected_out`
        // proved all slice bounds.
        unsafe {
            avx2::dispatch_projection(
                format,
                rows_meta,
                input,
                rows,
                in_features,
                out_features,
                bias,
                plan.shard_limit(),
                output,
            );
        }
        Ok(())
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = rows_meta;
        unreachable!("fused_fp32::available() is false on non-x86 targets")
    }
}

#[cfg(test)]
pub(crate) struct ShardObserver {
    active: std::sync::atomic::AtomicUsize,
    peak: std::sync::atomic::AtomicUsize,
    shards_entered: std::sync::atomic::AtomicUsize,
    tiles_claimed: std::sync::atomic::AtomicUsize,
    hold_ms: u64,
}

#[cfg(test)]
pub(crate) struct ShardGuard<'a>(&'a ShardObserver);

#[cfg(test)]
impl Drop for ShardGuard<'_> {
    fn drop(&mut self) {
        self.0
            .active
            .fetch_sub(1, std::sync::atomic::Ordering::AcqRel);
    }
}

#[cfg(test)]
impl ShardObserver {
    pub(crate) fn new(hold_ms: u64) -> Self {
        Self {
            active: std::sync::atomic::AtomicUsize::new(0),
            peak: std::sync::atomic::AtomicUsize::new(0),
            shards_entered: std::sync::atomic::AtomicUsize::new(0),
            tiles_claimed: std::sync::atomic::AtomicUsize::new(0),
            hold_ms,
        }
    }

    fn enter_shard(&self) -> ShardGuard<'_> {
        let cur = self
            .active
            .fetch_add(1, std::sync::atomic::Ordering::AcqRel)
            + 1;
        self.peak
            .fetch_max(cur, std::sync::atomic::Ordering::AcqRel);
        self.shards_entered
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if self.hold_ms > 0 {
            std::thread::sleep(std::time::Duration::from_millis(self.hold_ms));
        }
        ShardGuard(self)
    }

    fn record_tile(&self) {
        self.tiles_claimed
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn peak_active(&self) -> usize {
        self.peak.load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn shards_entered(&self) -> usize {
        self.shards_entered
            .load(std::sync::atomic::Ordering::Acquire)
    }

    pub(crate) fn tiles_claimed(&self) -> usize {
        self.tiles_claimed
            .load(std::sync::atomic::Ordering::Acquire)
    }
}

#[cfg(test)]
thread_local! {
    static TEST_SHARD_OBSERVER: std::cell::Cell<Option<*const ShardObserver>> =
        const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn with_shard_observer<R>(obs: &ShardObserver, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<*const ShardObserver>);
    impl Drop for Reset {
        fn drop(&mut self) {
            TEST_SHARD_OBSERVER.with(|cell| cell.set(self.0));
        }
    }
    let prev = TEST_SHARD_OBSERVER.with(|cell| {
        let prev = cell.get();
        cell.set(Some(std::ptr::from_ref(obs)));
        prev
    });
    let _reset = Reset(prev);
    f()
}

/// Execute `0..num_tiles` independent work tiles using at most `shard_limit`
/// concurrently active logical shards, while allowing each active shard to
/// dynamically claim multiple tiles via `AtomicUsize::fetch_add`.
///
/// Routes production inference onto [`crate::task_runtime`]'s persistent
/// adaptive-spin worker pool (avoiding Rayon park/wake latency and dual-pool
/// core contention), while honoring caller-installed `rayon::ThreadPool`s in tests.
pub(crate) fn run_bounded_tiles<F>(shard_limit: usize, num_tiles: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    run_indexed_tiles(shard_limit, num_tiles, |_, tile| f(tile));
}

/// A logical shard drains tiles sequentially. Its index is exclusive until
/// the synchronous dispatch joins, even if other workers steal later tiles.
pub(in crate::kernels) fn run_indexed_tiles(
    shard_limit: usize,
    num_tiles: usize,
    f: impl Fn(usize, usize) + Sync,
) {
    if num_tiles == 0 {
        return;
    }
    let use_rayon = crate::kernels::decoded_projection::in_explicit_rayon_pool();
    let pool_width = crate::kernels::decoded_projection::active_projection_pool_width();
    let active_shards = pool_width.min(shard_limit.max(1)).min(num_tiles);
    if active_shards <= 1 {
        #[cfg(test)]
        let _guard = TEST_SHARD_OBSERVER.with(|cell| {
            cell.get().map(|ptr| {
                // SAFETY: `with_shard_observer` keeps `ShardObserver` live across `run_bounded_tiles`.
                unsafe { (*ptr).enter_shard() }
            })
        });
        for tile_idx in 0..num_tiles {
            #[cfg(test)]
            if let Some(ref g) = _guard {
                g.0.record_tile();
            }
            f(0, tile_idx);
        }
        return;
    }
    let next_tile = std::sync::atomic::AtomicUsize::new(0);
    #[cfg(test)]
    let observer_addr = TEST_SHARD_OBSERVER.with(|cell| cell.get().map(|p| p as usize));
    let drain_tiles = |shard| {
        #[cfg(test)]
        let _guard = observer_addr.map(|addr| {
            // SAFETY: `with_shard_observer` keeps `ShardObserver` alive across the
            // synchronous parallel dispatch scope.
            unsafe { (*(addr as *const ShardObserver)).enter_shard() }
        });
        loop {
            let tile_idx = next_tile.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if tile_idx >= num_tiles {
                break;
            }
            #[cfg(test)]
            if let Some(ref g) = _guard {
                g.0.record_tile();
            }
            f(shard, tile_idx);
        }
    };
    if use_rayon {
        use rayon::prelude::*;
        (0..active_shards).into_par_iter().for_each(drain_tiles);
    } else {
        // `for_each_range(active_shards, 1, ...)` publishes at most `active_shards <= shard_limit`
        // tasks (`by_grain = active_shards`), and every published task receives a non-empty
        // subrange `start < end`. If native pool slots are busy or width == 1, `for_each_range`
        // runs `(0, active_shards)` inline and `drain_tiles` completes all `0..num_tiles`.
        crate::task_runtime::for_each_range(active_shards, 1, |start, end| {
            if start < end {
                drain_tiles(start);
            }
        });
    }
}

/// Choose a 16-column-aligned (64-byte cache-line) work-stealing column chunk size
/// when `fused_fp32::available()` and total MAC work warrants parallel dispatch.
#[inline]
pub(super) fn choose_col_chunk(
    out_features: usize,
    rows: usize,
    in_features: usize,
    shard_limit: usize,
) -> Option<usize> {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        avx2::choose_col_chunk_pub(out_features, rows, in_features, shard_limit)
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = (out_features, rows, in_features, shard_limit);
        None
    }
}

/// Project columns `col_start..col_start + col_len` for `rows` tokens into a
/// caller-owned destination buffer (`dst_ptr`) with row stride `dst_stride`
/// starting at column `dst_col_offset`, on the current thread without nested
/// Rayon dispatch.
///
/// # Safety
/// - `fused_fp32::available_for(format)` must be `true`.
/// - `dst_ptr` must be valid for exclusive writes at
///   `row * dst_stride + (dst_col_offset..dst_col_offset + col_len)` for every
///   `row in 0..rows`, with `dst_col_offset + col_len <= dst_stride`.
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn project_col_strip_avx2(
    format: BlockFormat,
    rows_meta: PackedProjectionRows<'_>,
    input: &[f32],
    rows: usize,
    force_multirow: bool,
    in_features: usize,
    bias: Option<&[f32]>,
    col_start: usize,
    col_len: usize,
    dst_stride: usize,
    dst_col_offset: usize,
    dst_ptr: *mut f32,
) {
    if rows == 0 || col_len == 0 {
        return;
    }
    if in_features == 0 {
        let bias_strip = bias.map(|b| &b[col_start..col_start + col_len]);
        for r in 0..rows {
            // SAFETY: caller guarantees `dst_ptr` owns `dst_col_offset..+col_len` per row;
            // `bias_strip` is bounds-checked above and raw-pointer writes keep uninit destinations sound.
            unsafe {
                let row_ptr = dst_ptr.add(r * dst_stride + dst_col_offset);
                if let Some(strip) = bias_strip {
                    std::ptr::copy_nonoverlapping(strip.as_ptr(), row_ptr, col_len);
                } else {
                    for c in 0..col_len {
                        row_ptr.add(c).write(0.0);
                    }
                }
            }
        }
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        debug_assert!(available_for(format));
        // SAFETY: caller verified `fused_fp32::available_for(format)` and `dst_ptr` bounds.
        unsafe {
            avx2::project_col_strip(
                format,
                rows_meta,
                input,
                rows,
                force_multirow,
                in_features,
                bias,
                col_start,
                col_len,
                dst_stride,
                dst_col_offset,
                dst_ptr,
            );
        }
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    {
        let _ = (
            format,
            rows_meta,
            input,
            force_multirow,
            bias,
            col_start,
            dst_stride,
            dst_col_offset,
            dst_ptr,
        );
        unreachable!("fused_fp32::available() is false on non-x86 targets")
    }
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2 {
    #[cfg(target_arch = "x86")]
    use std::arch::x86::*;
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    use nxrt_ir::dequantize_packed::Format;

    use super::super::IQ_SUPER_QK;
    use super::{BlockFormat, PackedProjectionRows};

    /// Row tile height for multi-row (`rows >= 3`) L1-blocked execution.
    /// `16 * 8 * 4 * 32B = 16 KiB` of `__m256` accumulators on stack.
    const MR: usize = 16;
    /// Column tile width for multi-row (`rows >= 3`) L1-blocked execution.
    /// `8 * 256 * 4B = 8 KiB` of decoded superblock weights in L1d.
    const NC: usize = 8;
    /// K superblock step (`256` floats = 1 K-quant superblock or 8 32-wide blocks).
    const KC: usize = IQ_SUPER_QK;
    /// Cache-line-aligned column granularity (`16 * 4B = 64B`) preventing false sharing.
    const COL_ALIGN: usize = 16;
    /// Minimum total MACs before spawning Rayon tasks.
    const PAR_MIN_WORK: usize = 16_384;

    #[derive(Clone, Copy)]
    struct SendMutPtr(*mut f32);
    // SAFETY: Each parallel task writes exclusively to disjoint `col_start..col_end`
    // column ranges across rows (`row * out_features + col`), aligned to `COL_ALIGN`
    // (64-byte cache lines) except the final bounded tail chunk.
    unsafe impl Send for SendMutPtr {}
    unsafe impl Sync for SendMutPtr {}

    #[derive(Clone, Copy, PartialEq, Eq)]
    enum FastFormat {
        Q4K,
        Q6K,
        Q5K,
        Q8_0,
        Q4_0,
        Q5_0,
        Generic,
    }

    impl FastFormat {
        #[inline]
        fn classify(format: BlockFormat) -> Self {
            match format {
                BlockFormat::Onnx(Format::Q4K) => Self::Q4K,
                BlockFormat::Q6K | BlockFormat::Onnx(Format::Q6K) => Self::Q6K,
                BlockFormat::Q5K | BlockFormat::Onnx(Format::Q5K) => Self::Q5K,
                BlockFormat::Q8_0 | BlockFormat::Onnx(Format::Q8_0) => Self::Q8_0,
                BlockFormat::Onnx(Format::Q4_0) => Self::Q4_0,
                BlockFormat::Onnx(Format::Q5_0) => Self::Q5_0,
                _ => Self::Generic,
            }
        }
    }

    /// Choose 16-column-aligned work-stealing chunk size so SMT-contended workers
    /// never stall the entire barrier while keeping scheduling overhead negligible.
    #[inline]
    pub(super) fn choose_col_chunk_pub(
        out_features: usize,
        rows: usize,
        in_features: usize,
        shard_limit: usize,
    ) -> Option<usize> {
        choose_col_chunk(out_features, rows, in_features, shard_limit)
    }

    #[inline]
    fn choose_col_chunk(
        out_features: usize,
        rows: usize,
        in_features: usize,
        shard_limit: usize,
    ) -> Option<usize> {
        let pool_threads =
            crate::kernels::decoded_projection::active_projection_pool_width().min(shard_limit);
        if pool_threads <= 1 || out_features <= COL_ALIGN {
            return None;
        }
        let work = rows
            .saturating_mul(in_features)
            .saturating_mul(out_features);
        if work < PAR_MIN_WORK {
            return None;
        }
        let target_tasks = if out_features >= 32_768 {
            pool_threads.saturating_mul(8)
        } else {
            pool_threads.saturating_mul(4)
        };
        let raw = out_features.div_ceil(target_tasks).max(COL_ALIGN);
        let aligned = raw.div_ceil(COL_ALIGN) * COL_ALIGN;
        if aligned >= out_features {
            None
        } else {
            Some(aligned)
        }
    }

    #[inline]
    fn q4_k_scale_min(scales: &[u8], index: usize) -> (u8, u8) {
        if index < 4 {
            (scales[index] & 63, scales[index + 4] & 63)
        } else {
            (
                (scales[index + 4] & 0x0f) | ((scales[index - 4] >> 6) << 4),
                (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4),
            )
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn hsum(v: __m256) -> f32 {
        let hi = _mm256_extractf128_ps::<1>(v);
        let lo = _mm256_castps256_ps128(v);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        _mm_cvtss_f32(s)
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn reduce_4acc(acc: [__m256; 4]) -> f32 {
        unsafe {
            let sum_vec =
                _mm256_add_ps(_mm256_add_ps(acc[0], acc[1]), _mm256_add_ps(acc[2], acc[3]));
            hsum(sum_vec)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn cvt_u8x32_to_4xf32(bytes: __m256i) -> [__m256; 4] {
        let lo128 = _mm256_castsi256_si128(bytes);
        let hi128 = _mm256_extracti128_si256::<1>(bytes);
        [
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo128)),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(lo128))),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi128)),
            _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_srli_si128::<8>(hi128))),
        ]
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn cvt_i8x32_to_4xf32(bytes: __m256i) -> [__m256; 4] {
        let lo128 = _mm256_castsi256_si128(bytes);
        let hi128 = _mm256_extracti128_si256::<1>(bytes);
        [
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo128)),
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo128))),
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi128)),
            _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi128))),
        ]
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn load_4xf32(ptr: *const f32) -> [__m256; 4] {
        unsafe {
            [
                _mm256_loadu_ps(ptr),
                _mm256_loadu_ps(ptr.add(8)),
                _mm256_loadu_ps(ptr.add(16)),
                _mm256_loadu_ps(ptr.add(24)),
            ]
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn fmadd_4x(va: [__m256; 4], vw: [__m256; 4], acc: &mut [__m256; 4]) {
        acc[0] = _mm256_fmadd_ps(va[0], vw[0], acc[0]);
        acc[1] = _mm256_fmadd_ps(va[1], vw[1], acc[1]);
        acc[2] = _mm256_fmadd_ps(va[2], vw[2], acc[2]);
        acc[3] = _mm256_fmadd_ps(va[3], vw[3], acc[3]);
    }

    #[inline]
    fn apply_opt_bias(sum: f32, bias: Option<f32>) -> f32 {
        if let Some(b) = bias { sum + b } else { sum }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn finish_tail_1m(
        mut acc: [__m256; 4],
        a_tail: *const f32,
        w_tail: &[f32],
        tail_len: usize,
        bias: Option<f32>,
    ) -> f32 {
        unsafe {
            let w_ptr = w_tail.as_ptr();
            let mut t = 0usize;
            while t + 32 <= tail_len {
                let va = load_4xf32(a_tail.add(t));
                let vw = load_4xf32(w_ptr.add(t));
                fmadd_4x(va, vw, &mut acc);
                t += 32;
            }
            while t + 8 <= tail_len {
                acc[0] = _mm256_fmadd_ps(
                    _mm256_loadu_ps(a_tail.add(t)),
                    _mm256_loadu_ps(w_ptr.add(t)),
                    acc[0],
                );
                t += 8;
            }
            let mut sum = reduce_4acc(acc);
            while t < tail_len {
                sum += *a_tail.add(t) * *w_ptr.add(t);
                t += 1;
            }
            apply_opt_bias(sum, bias)
        }
    }

    // ─── Unpack 32 dequantized floats in registers (0-ULP wire-exact) ───────

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn dequant_affine_u8x32(quants: __m256i, scale: f32, minimum: f32) -> [__m256; 4] {
        unsafe {
            let q = cvt_u8x32_to_4xf32(quants);
            let vs = _mm256_set1_ps(scale);
            let vm = _mm256_set1_ps(minimum);
            // Separate mul then sub matches `scale * f32::from(quant) - minimum` bit-for-bit.
            [
                _mm256_sub_ps(_mm256_mul_ps(vs, q[0]), vm),
                _mm256_sub_ps(_mm256_mul_ps(vs, q[1]), vm),
                _mm256_sub_ps(_mm256_mul_ps(vs, q[2]), vm),
                _mm256_sub_ps(_mm256_mul_ps(vs, q[3]), vm),
            ]
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn dequant_q6_quarter(quants_u6: __m256i, sc_lo: f32, sc_hi: f32) -> [__m256; 4] {
        unsafe {
            let signed = _mm256_sub_epi8(quants_u6, _mm256_set1_epi8(32));
            let q = cvt_i8x32_to_4xf32(signed);
            let vlo = _mm256_set1_ps(sc_lo);
            let vhi = _mm256_set1_ps(sc_hi);
            [
                _mm256_mul_ps(vlo, q[0]),
                _mm256_mul_ps(vlo, q[1]),
                _mm256_mul_ps(vhi, q[2]),
                _mm256_mul_ps(vhi, q[3]),
            ]
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn unpack_q8_0_32(block: &[u8]) -> [__m256; 4] {
        debug_assert_eq!(block.len(), 34);
        unsafe {
            let scale = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
            let vs = _mm256_set1_ps(scale);
            let raw = _mm256_loadu_si256(block.as_ptr().add(2).cast());
            let q = cvt_i8x32_to_4xf32(raw);
            [
                _mm256_mul_ps(vs, q[0]),
                _mm256_mul_ps(vs, q[1]),
                _mm256_mul_ps(vs, q[2]),
                _mm256_mul_ps(vs, q[3]),
            ]
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn unpack_q4_0_32(block: &[u8]) -> [__m256; 4] {
        debug_assert_eq!(block.len(), 18);
        unsafe {
            let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
            let vd = _mm256_set1_ps(d);
            let raw = _mm_loadu_si128(block.as_ptr().add(2).cast());
            let mask_0f = _mm_set1_epi8(0x0f);
            let eight = _mm_set1_epi8(8);
            let lo = _mm_sub_epi8(_mm_and_si128(raw, mask_0f), eight);
            let hi = _mm_sub_epi8(_mm_and_si128(_mm_srli_epi16::<4>(raw), mask_0f), eight);
            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo)));
            let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi)));
            [
                _mm256_mul_ps(vd, q0),
                _mm256_mul_ps(vd, q1),
                _mm256_mul_ps(vd, q2),
                _mm256_mul_ps(vd, q3),
            ]
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn unpack_q5_0_32(block: &[u8]) -> [__m256; 4] {
        debug_assert_eq!(block.len(), 22);
        unsafe {
            let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
            let vd = _mm256_set1_ps(d);
            let raw = _mm_loadu_si128(block.as_ptr().add(6).cast());
            let nibbles = _mm256_and_si256(
                _mm256_set_m128i(_mm_srli_epi16::<4>(raw), raw),
                _mm256_set1_epi8(0x0f),
            );
            let qh = i32::from_le_bytes([block[2], block[3], block[4], block[5]]);
            let qh_vec = _mm256_set1_epi32(qh);
            let byte_sel = _mm256_setr_epi8(
                0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3,
                3, 3, 3, 3,
            );
            let bit_mask = _mm256_set1_epi64x(0x8040_2010_0804_0201u64 as i64);
            let hi_bits = _mm256_and_si256(
                _mm256_cmpeq_epi8(
                    _mm256_and_si256(_mm256_shuffle_epi8(qh_vec, byte_sel), bit_mask),
                    bit_mask,
                ),
                _mm256_set1_epi8(0x10),
            );
            let signed = _mm256_sub_epi8(_mm256_or_si256(nibbles, hi_bits), _mm256_set1_epi8(16));
            let lo = _mm256_castsi256_si128(signed);
            let hi = _mm256_extracti128_si256::<1>(signed);
            let q0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo));
            let q1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(lo)));
            let q2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi));
            let q3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128::<8>(hi)));
            [
                _mm256_mul_ps(vd, q0),
                _mm256_mul_ps(vd, q1),
                _mm256_mul_ps(vd, q2),
                _mm256_mul_ps(vd, q3),
            ]
        }
    }

    // ─── Fast AVX2 block decoders into L1 stack buffer (for rows >= 3) ──────

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn store_4xf32(dst: *mut f32, vals: [__m256; 4]) {
        unsafe {
            _mm256_storeu_ps(dst, vals[0]);
            _mm256_storeu_ps(dst.add(8), vals[1]);
            _mm256_storeu_ps(dst.add(16), vals[2]);
            _mm256_storeu_ps(dst.add(24), vals[3]);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn decode_q4_k_avx2(block: &[u8], out: &mut [f32; 256]) {
        debug_assert_eq!(block.len(), 144);
        unsafe {
            let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
            let dmin = half::f16::from_le_bytes([block[2], block[3]]).to_f32();
            let scales = &block[4..16];
            let mask_0f = _mm256_set1_epi8(0x0f);
            let out_ptr = out.as_mut_ptr();
            for pair in 0..4 {
                let (sc0, m0) = q4_k_scale_min(scales, 2 * pair);
                let (sc1, m1) = q4_k_scale_min(scales, 2 * pair + 1);
                let raw = _mm256_loadu_si256(block.as_ptr().add(16 + 32 * pair).cast());
                let lo = _mm256_and_si256(raw, mask_0f);
                let hi = _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask_0f);
                store_4xf32(
                    out_ptr.add(64 * pair),
                    dequant_affine_u8x32(lo, d * f32::from(sc0), dmin * f32::from(m0)),
                );
                store_4xf32(
                    out_ptr.add(64 * pair + 32),
                    dequant_affine_u8x32(hi, d * f32::from(sc1), dmin * f32::from(m1)),
                );
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn decode_q6_k_avx2(block: &[u8], out: &mut [f32; 256]) {
        debug_assert_eq!(block.len(), 210);
        unsafe {
            let scales = &block[192..208];
            let d = half::f16::from_le_bytes([block[208], block[209]]).to_f32();
            let mask_0f = _mm256_set1_epi8(0x0f);
            let mask_03 = _mm256_set1_epi8(0x03);
            let mask_0c = _mm256_set1_epi8(0x0c);
            let mask_30 = _mm256_set1_epi8(0x30);
            let out_ptr = out.as_mut_ptr();
            for half_idx in 0..2 {
                let low0 = _mm256_loadu_si256(block.as_ptr().add(64 * half_idx).cast());
                let low1 = _mm256_loadu_si256(block.as_ptr().add(64 * half_idx + 32).cast());
                let qh = _mm256_loadu_si256(block.as_ptr().add(128 + 32 * half_idx).cast());
                let sb = 8 * half_idx;

                let q0 = _mm256_or_si256(
                    _mm256_and_si256(low0, mask_0f),
                    _mm256_slli_epi16::<4>(_mm256_and_si256(qh, mask_03)),
                );
                let q1 = _mm256_or_si256(
                    _mm256_and_si256(low1, mask_0f),
                    _mm256_slli_epi16::<2>(_mm256_and_si256(qh, mask_0c)),
                );
                let q2 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(low0), mask_0f),
                    _mm256_and_si256(qh, mask_30),
                );
                let q3 = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(low1), mask_0f),
                    _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_30),
                );

                let base = out_ptr.add(128 * half_idx);
                store_4xf32(
                    base,
                    dequant_q6_quarter(
                        q0,
                        d * f32::from(scales[sb] as i8),
                        d * f32::from(scales[sb + 1] as i8),
                    ),
                );
                store_4xf32(
                    base.add(32),
                    dequant_q6_quarter(
                        q1,
                        d * f32::from(scales[sb + 2] as i8),
                        d * f32::from(scales[sb + 3] as i8),
                    ),
                );
                store_4xf32(
                    base.add(64),
                    dequant_q6_quarter(
                        q2,
                        d * f32::from(scales[sb + 4] as i8),
                        d * f32::from(scales[sb + 5] as i8),
                    ),
                );
                store_4xf32(
                    base.add(96),
                    dequant_q6_quarter(
                        q3,
                        d * f32::from(scales[sb + 6] as i8),
                        d * f32::from(scales[sb + 7] as i8),
                    ),
                );
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn decode_q5_k_avx2(block: &[u8], out: &mut [f32; 256]) {
        debug_assert_eq!(block.len(), 176);
        unsafe {
            let d = half::f16::from_le_bytes([block[0], block[1]]).to_f32();
            let dmin = half::f16::from_le_bytes([block[2], block[3]]).to_f32();
            let scales = &block[4..16];
            let qh = _mm256_loadu_si256(block.as_ptr().add(16).cast());
            let mask_0f = _mm256_set1_epi8(0x0f);
            let mask_10 = _mm256_set1_epi8(0x10);
            let out_ptr = out.as_mut_ptr();

            let qh_even = [
                _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_10),
                _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_10),
                _mm256_and_si256(qh, mask_10),
                _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_10),
            ];
            let qh_odd = [
                _mm256_and_si256(_mm256_slli_epi16::<3>(qh), mask_10),
                _mm256_and_si256(_mm256_slli_epi16::<1>(qh), mask_10),
                _mm256_and_si256(_mm256_srli_epi16::<1>(qh), mask_10),
                _mm256_and_si256(_mm256_srli_epi16::<3>(qh), mask_10),
            ];

            for quarter in 0..4 {
                let (sc0, m0) = q4_k_scale_min(scales, 2 * quarter);
                let (sc1, m1) = q4_k_scale_min(scales, 2 * quarter + 1);
                let raw = _mm256_loadu_si256(block.as_ptr().add(48 + 32 * quarter).cast());
                let lo = _mm256_or_si256(_mm256_and_si256(raw, mask_0f), qh_even[quarter]);
                let hi = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask_0f),
                    qh_odd[quarter],
                );
                store_4xf32(
                    out_ptr.add(64 * quarter),
                    dequant_affine_u8x32(lo, d * f32::from(sc0), dmin * f32::from(m0)),
                );
                store_4xf32(
                    out_ptr.add(64 * quarter + 32),
                    dequant_affine_u8x32(hi, d * f32::from(sc1), dmin * f32::from(m1)),
                );
            }
        }
    }

    // ─── Decode (`rows == 1`): Fused `1x2` & `1x1` Packed-to-Register GEMV ──

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_1m_2n_q4_k(
        a: *const f32,
        w0: &[u8],
        w1: &[u8],
        full_blocks: usize,
    ) -> ([__m256; 4], [__m256; 4]) {
        unsafe {
            let mut acc0 = [_mm256_setzero_ps(); 4];
            let mut acc1 = [_mm256_setzero_ps(); 4];
            let mask_0f = _mm256_set1_epi8(0x0f);
            for blk in 0..full_blocks {
                let b0 = &w0[blk * 144..(blk + 1) * 144];
                let b1 = &w1[blk * 144..(blk + 1) * 144];
                let d0 = half::f16::from_le_bytes([b0[0], b0[1]]).to_f32();
                let dm0 = half::f16::from_le_bytes([b0[2], b0[3]]).to_f32();
                let d1 = half::f16::from_le_bytes([b1[0], b1[1]]).to_f32();
                let dm1 = half::f16::from_le_bytes([b1[2], b1[3]]).to_f32();
                let sc0_bytes = &b0[4..16];
                let sc1_bytes = &b1[4..16];
                let ap_blk = a.add(blk * 256);

                for pair in 0..4 {
                    let raw0 = _mm256_loadu_si256(b0.as_ptr().add(16 + 32 * pair).cast());
                    let raw1 = _mm256_loadu_si256(b1.as_ptr().add(16 + 32 * pair).cast());

                    let va_lo = load_4xf32(ap_blk.add(64 * pair));
                    let (s00, m00) = q4_k_scale_min(sc0_bytes, 2 * pair);
                    let (s10, m10) = q4_k_scale_min(sc1_bytes, 2 * pair);
                    let vw0_lo = dequant_affine_u8x32(
                        _mm256_and_si256(raw0, mask_0f),
                        d0 * f32::from(s00),
                        dm0 * f32::from(m00),
                    );
                    let vw1_lo = dequant_affine_u8x32(
                        _mm256_and_si256(raw1, mask_0f),
                        d1 * f32::from(s10),
                        dm1 * f32::from(m10),
                    );
                    fmadd_4x(va_lo, vw0_lo, &mut acc0);
                    fmadd_4x(va_lo, vw1_lo, &mut acc1);

                    let va_hi = load_4xf32(ap_blk.add(64 * pair + 32));
                    let (s01, m01) = q4_k_scale_min(sc0_bytes, 2 * pair + 1);
                    let (s11, m11) = q4_k_scale_min(sc1_bytes, 2 * pair + 1);
                    let vw0_hi = dequant_affine_u8x32(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(raw0), mask_0f),
                        d0 * f32::from(s01),
                        dm0 * f32::from(m01),
                    );
                    let vw1_hi = dequant_affine_u8x32(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(raw1), mask_0f),
                        d1 * f32::from(s11),
                        dm1 * f32::from(m11),
                    );
                    fmadd_4x(va_hi, vw0_hi, &mut acc0);
                    fmadd_4x(va_hi, vw1_hi, &mut acc1);
                }
            }
            (acc0, acc1)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_1m_1n_q4_k(a: *const f32, w0: &[u8], full_blocks: usize) -> [__m256; 4] {
        unsafe {
            let mut acc0 = [_mm256_setzero_ps(); 4];
            let mask_0f = _mm256_set1_epi8(0x0f);
            for blk in 0..full_blocks {
                let b0 = &w0[blk * 144..(blk + 1) * 144];
                let d0 = half::f16::from_le_bytes([b0[0], b0[1]]).to_f32();
                let dm0 = half::f16::from_le_bytes([b0[2], b0[3]]).to_f32();
                let sc0_bytes = &b0[4..16];
                let ap_blk = a.add(blk * 256);

                for pair in 0..4 {
                    let raw0 = _mm256_loadu_si256(b0.as_ptr().add(16 + 32 * pair).cast());
                    let (s00, m00) = q4_k_scale_min(sc0_bytes, 2 * pair);
                    let (s01, m01) = q4_k_scale_min(sc0_bytes, 2 * pair + 1);
                    let vw0_lo = dequant_affine_u8x32(
                        _mm256_and_si256(raw0, mask_0f),
                        d0 * f32::from(s00),
                        dm0 * f32::from(m00),
                    );
                    fmadd_4x(load_4xf32(ap_blk.add(64 * pair)), vw0_lo, &mut acc0);
                    let vw0_hi = dequant_affine_u8x32(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(raw0), mask_0f),
                        d0 * f32::from(s01),
                        dm0 * f32::from(m01),
                    );
                    fmadd_4x(load_4xf32(ap_blk.add(64 * pair + 32)), vw0_hi, &mut acc0);
                }
            }
            acc0
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_1m_2n_q6_k(
        a: *const f32,
        w0: &[u8],
        w1: &[u8],
        full_blocks: usize,
    ) -> ([__m256; 4], [__m256; 4]) {
        unsafe {
            let mut acc0 = [_mm256_setzero_ps(); 4];
            let mut acc1 = [_mm256_setzero_ps(); 4];
            let mask_0f = _mm256_set1_epi8(0x0f);
            let mask_03 = _mm256_set1_epi8(0x03);
            let mask_0c = _mm256_set1_epi8(0x0c);
            let mask_30 = _mm256_set1_epi8(0x30);

            for blk in 0..full_blocks {
                let b0 = &w0[blk * 210..(blk + 1) * 210];
                let b1 = &w1[blk * 210..(blk + 1) * 210];
                let sc0 = &b0[192..208];
                let sc1 = &b1[192..208];
                let d0 = half::f16::from_le_bytes([b0[208], b0[209]]).to_f32();
                let d1 = half::f16::from_le_bytes([b1[208], b1[209]]).to_f32();
                let ap_blk = a.add(blk * 256);

                for half_idx in 0..2 {
                    let low0_0 = _mm256_loadu_si256(b0.as_ptr().add(64 * half_idx).cast());
                    let low0_1 = _mm256_loadu_si256(b0.as_ptr().add(64 * half_idx + 32).cast());
                    let qh0 = _mm256_loadu_si256(b0.as_ptr().add(128 + 32 * half_idx).cast());

                    let low1_0 = _mm256_loadu_si256(b1.as_ptr().add(64 * half_idx).cast());
                    let low1_1 = _mm256_loadu_si256(b1.as_ptr().add(64 * half_idx + 32).cast());
                    let qh1 = _mm256_loadu_si256(b1.as_ptr().add(128 + 32 * half_idx).cast());

                    let sb = 8 * half_idx;
                    let ap_half = ap_blk.add(128 * half_idx);

                    let va0 = load_4xf32(ap_half);
                    let q0_0 = _mm256_or_si256(
                        _mm256_and_si256(low0_0, mask_0f),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(qh0, mask_03)),
                    );
                    let q1_0 = _mm256_or_si256(
                        _mm256_and_si256(low1_0, mask_0f),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(qh1, mask_03)),
                    );
                    fmadd_4x(
                        va0,
                        dequant_q6_quarter(
                            q0_0,
                            d0 * f32::from(sc0[sb] as i8),
                            d0 * f32::from(sc0[sb + 1] as i8),
                        ),
                        &mut acc0,
                    );
                    fmadd_4x(
                        va0,
                        dequant_q6_quarter(
                            q1_0,
                            d1 * f32::from(sc1[sb] as i8),
                            d1 * f32::from(sc1[sb + 1] as i8),
                        ),
                        &mut acc1,
                    );

                    let va1 = load_4xf32(ap_half.add(32));
                    let q0_1 = _mm256_or_si256(
                        _mm256_and_si256(low0_1, mask_0f),
                        _mm256_slli_epi16::<2>(_mm256_and_si256(qh0, mask_0c)),
                    );
                    let q1_1 = _mm256_or_si256(
                        _mm256_and_si256(low1_1, mask_0f),
                        _mm256_slli_epi16::<2>(_mm256_and_si256(qh1, mask_0c)),
                    );
                    fmadd_4x(
                        va1,
                        dequant_q6_quarter(
                            q0_1,
                            d0 * f32::from(sc0[sb + 2] as i8),
                            d0 * f32::from(sc0[sb + 3] as i8),
                        ),
                        &mut acc0,
                    );
                    fmadd_4x(
                        va1,
                        dequant_q6_quarter(
                            q1_1,
                            d1 * f32::from(sc1[sb + 2] as i8),
                            d1 * f32::from(sc1[sb + 3] as i8),
                        ),
                        &mut acc1,
                    );

                    let va2 = load_4xf32(ap_half.add(64));
                    let q0_2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(low0_0), mask_0f),
                        _mm256_and_si256(qh0, mask_30),
                    );
                    let q1_2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(low1_0), mask_0f),
                        _mm256_and_si256(qh1, mask_30),
                    );
                    fmadd_4x(
                        va2,
                        dequant_q6_quarter(
                            q0_2,
                            d0 * f32::from(sc0[sb + 4] as i8),
                            d0 * f32::from(sc0[sb + 5] as i8),
                        ),
                        &mut acc0,
                    );
                    fmadd_4x(
                        va2,
                        dequant_q6_quarter(
                            q1_2,
                            d1 * f32::from(sc1[sb + 4] as i8),
                            d1 * f32::from(sc1[sb + 5] as i8),
                        ),
                        &mut acc1,
                    );

                    let va3 = load_4xf32(ap_half.add(96));
                    let q0_3 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(low0_1), mask_0f),
                        _mm256_and_si256(_mm256_srli_epi16::<2>(qh0), mask_30),
                    );
                    let q1_3 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(low1_1), mask_0f),
                        _mm256_and_si256(_mm256_srli_epi16::<2>(qh1), mask_30),
                    );
                    fmadd_4x(
                        va3,
                        dequant_q6_quarter(
                            q0_3,
                            d0 * f32::from(sc0[sb + 6] as i8),
                            d0 * f32::from(sc0[sb + 7] as i8),
                        ),
                        &mut acc0,
                    );
                    fmadd_4x(
                        va3,
                        dequant_q6_quarter(
                            q1_3,
                            d1 * f32::from(sc1[sb + 6] as i8),
                            d1 * f32::from(sc1[sb + 7] as i8),
                        ),
                        &mut acc1,
                    );
                }
            }
            (acc0, acc1)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_1m_1n_q6_k(a: *const f32, w0: &[u8], full_blocks: usize) -> [__m256; 4] {
        unsafe {
            let mut acc0 = [_mm256_setzero_ps(); 4];
            let mask_0f = _mm256_set1_epi8(0x0f);
            let mask_03 = _mm256_set1_epi8(0x03);
            let mask_0c = _mm256_set1_epi8(0x0c);
            let mask_30 = _mm256_set1_epi8(0x30);

            for blk in 0..full_blocks {
                let b0 = &w0[blk * 210..(blk + 1) * 210];
                let sc0 = &b0[192..208];
                let d0 = half::f16::from_le_bytes([b0[208], b0[209]]).to_f32();
                let ap_blk = a.add(blk * 256);

                for half_idx in 0..2 {
                    let low0 = _mm256_loadu_si256(b0.as_ptr().add(64 * half_idx).cast());
                    let low1 = _mm256_loadu_si256(b0.as_ptr().add(64 * half_idx + 32).cast());
                    let qh = _mm256_loadu_si256(b0.as_ptr().add(128 + 32 * half_idx).cast());
                    let sb = 8 * half_idx;
                    let ap_half = ap_blk.add(128 * half_idx);

                    let q0 = _mm256_or_si256(
                        _mm256_and_si256(low0, mask_0f),
                        _mm256_slli_epi16::<4>(_mm256_and_si256(qh, mask_03)),
                    );
                    fmadd_4x(
                        load_4xf32(ap_half),
                        dequant_q6_quarter(
                            q0,
                            d0 * f32::from(sc0[sb] as i8),
                            d0 * f32::from(sc0[sb + 1] as i8),
                        ),
                        &mut acc0,
                    );

                    let q1 = _mm256_or_si256(
                        _mm256_and_si256(low1, mask_0f),
                        _mm256_slli_epi16::<2>(_mm256_and_si256(qh, mask_0c)),
                    );
                    fmadd_4x(
                        load_4xf32(ap_half.add(32)),
                        dequant_q6_quarter(
                            q1,
                            d0 * f32::from(sc0[sb + 2] as i8),
                            d0 * f32::from(sc0[sb + 3] as i8),
                        ),
                        &mut acc0,
                    );

                    let q2 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(low0), mask_0f),
                        _mm256_and_si256(qh, mask_30),
                    );
                    fmadd_4x(
                        load_4xf32(ap_half.add(64)),
                        dequant_q6_quarter(
                            q2,
                            d0 * f32::from(sc0[sb + 4] as i8),
                            d0 * f32::from(sc0[sb + 5] as i8),
                        ),
                        &mut acc0,
                    );

                    let q3 = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16::<4>(low1), mask_0f),
                        _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_30),
                    );
                    fmadd_4x(
                        load_4xf32(ap_half.add(96)),
                        dequant_q6_quarter(
                            q3,
                            d0 * f32::from(sc0[sb + 6] as i8),
                            d0 * f32::from(sc0[sb + 7] as i8),
                        ),
                        &mut acc0,
                    );
                }
            }
            acc0
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_1m_2n_q5_k(
        a: *const f32,
        w0: &[u8],
        w1: &[u8],
        full_blocks: usize,
    ) -> ([__m256; 4], [__m256; 4]) {
        unsafe {
            let mut acc0 = [_mm256_setzero_ps(); 4];
            let mut acc1 = [_mm256_setzero_ps(); 4];
            let mask_0f = _mm256_set1_epi8(0x0f);
            let mask_10 = _mm256_set1_epi8(0x10);

            for blk in 0..full_blocks {
                let b0 = &w0[blk * 176..(blk + 1) * 176];
                let b1 = &w1[blk * 176..(blk + 1) * 176];
                let d0 = half::f16::from_le_bytes([b0[0], b0[1]]).to_f32();
                let dm0 = half::f16::from_le_bytes([b0[2], b0[3]]).to_f32();
                let d1 = half::f16::from_le_bytes([b1[0], b1[1]]).to_f32();
                let dm1 = half::f16::from_le_bytes([b1[2], b1[3]]).to_f32();
                let sc0 = &b0[4..16];
                let sc1 = &b1[4..16];
                let qh0 = _mm256_loadu_si256(b0.as_ptr().add(16).cast());
                let qh1 = _mm256_loadu_si256(b1.as_ptr().add(16).cast());
                let ap_blk = a.add(blk * 256);

                let qh0_even = [
                    _mm256_and_si256(_mm256_slli_epi16::<4>(qh0), mask_10),
                    _mm256_and_si256(_mm256_slli_epi16::<2>(qh0), mask_10),
                    _mm256_and_si256(qh0, mask_10),
                    _mm256_and_si256(_mm256_srli_epi16::<2>(qh0), mask_10),
                ];
                let qh0_odd = [
                    _mm256_and_si256(_mm256_slli_epi16::<3>(qh0), mask_10),
                    _mm256_and_si256(_mm256_slli_epi16::<1>(qh0), mask_10),
                    _mm256_and_si256(_mm256_srli_epi16::<1>(qh0), mask_10),
                    _mm256_and_si256(_mm256_srli_epi16::<3>(qh0), mask_10),
                ];
                let qh1_even = [
                    _mm256_and_si256(_mm256_slli_epi16::<4>(qh1), mask_10),
                    _mm256_and_si256(_mm256_slli_epi16::<2>(qh1), mask_10),
                    _mm256_and_si256(qh1, mask_10),
                    _mm256_and_si256(_mm256_srli_epi16::<2>(qh1), mask_10),
                ];
                let qh1_odd = [
                    _mm256_and_si256(_mm256_slli_epi16::<3>(qh1), mask_10),
                    _mm256_and_si256(_mm256_slli_epi16::<1>(qh1), mask_10),
                    _mm256_and_si256(_mm256_srli_epi16::<1>(qh1), mask_10),
                    _mm256_and_si256(_mm256_srli_epi16::<3>(qh1), mask_10),
                ];

                for quarter in 0..4 {
                    let raw0 = _mm256_loadu_si256(b0.as_ptr().add(48 + 32 * quarter).cast());
                    let raw1 = _mm256_loadu_si256(b1.as_ptr().add(48 + 32 * quarter).cast());

                    let va_lo = load_4xf32(ap_blk.add(64 * quarter));
                    let (s00, m00) = q4_k_scale_min(sc0, 2 * quarter);
                    let (s10, m10) = q4_k_scale_min(sc1, 2 * quarter);
                    fmadd_4x(
                        va_lo,
                        dequant_affine_u8x32(
                            _mm256_or_si256(_mm256_and_si256(raw0, mask_0f), qh0_even[quarter]),
                            d0 * f32::from(s00),
                            dm0 * f32::from(m00),
                        ),
                        &mut acc0,
                    );
                    fmadd_4x(
                        va_lo,
                        dequant_affine_u8x32(
                            _mm256_or_si256(_mm256_and_si256(raw1, mask_0f), qh1_even[quarter]),
                            d1 * f32::from(s10),
                            dm1 * f32::from(m10),
                        ),
                        &mut acc1,
                    );

                    let va_hi = load_4xf32(ap_blk.add(64 * quarter + 32));
                    let (s01, m01) = q4_k_scale_min(sc0, 2 * quarter + 1);
                    let (s11, m11) = q4_k_scale_min(sc1, 2 * quarter + 1);
                    fmadd_4x(
                        va_hi,
                        dequant_affine_u8x32(
                            _mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(raw0), mask_0f),
                                qh0_odd[quarter],
                            ),
                            d0 * f32::from(s01),
                            dm0 * f32::from(m01),
                        ),
                        &mut acc0,
                    );
                    fmadd_4x(
                        va_hi,
                        dequant_affine_u8x32(
                            _mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(raw1), mask_0f),
                                qh1_odd[quarter],
                            ),
                            d1 * f32::from(s11),
                            dm1 * f32::from(m11),
                        ),
                        &mut acc1,
                    );
                }
            }
            (acc0, acc1)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_1m_1n_q5_k(a: *const f32, w0: &[u8], full_blocks: usize) -> [__m256; 4] {
        unsafe {
            let mut acc0 = [_mm256_setzero_ps(); 4];
            let mask_0f = _mm256_set1_epi8(0x0f);
            let mask_10 = _mm256_set1_epi8(0x10);

            for blk in 0..full_blocks {
                let b0 = &w0[blk * 176..(blk + 1) * 176];
                let d0 = half::f16::from_le_bytes([b0[0], b0[1]]).to_f32();
                let dm0 = half::f16::from_le_bytes([b0[2], b0[3]]).to_f32();
                let sc0 = &b0[4..16];
                let qh0 = _mm256_loadu_si256(b0.as_ptr().add(16).cast());
                let ap_blk = a.add(blk * 256);

                let qh0_even = [
                    _mm256_and_si256(_mm256_slli_epi16::<4>(qh0), mask_10),
                    _mm256_and_si256(_mm256_slli_epi16::<2>(qh0), mask_10),
                    _mm256_and_si256(qh0, mask_10),
                    _mm256_and_si256(_mm256_srli_epi16::<2>(qh0), mask_10),
                ];
                let qh0_odd = [
                    _mm256_and_si256(_mm256_slli_epi16::<3>(qh0), mask_10),
                    _mm256_and_si256(_mm256_slli_epi16::<1>(qh0), mask_10),
                    _mm256_and_si256(_mm256_srli_epi16::<1>(qh0), mask_10),
                    _mm256_and_si256(_mm256_srli_epi16::<3>(qh0), mask_10),
                ];

                for quarter in 0..4 {
                    let raw0 = _mm256_loadu_si256(b0.as_ptr().add(48 + 32 * quarter).cast());
                    let (s00, m00) = q4_k_scale_min(sc0, 2 * quarter);
                    let (s01, m01) = q4_k_scale_min(sc0, 2 * quarter + 1);
                    fmadd_4x(
                        load_4xf32(ap_blk.add(64 * quarter)),
                        dequant_affine_u8x32(
                            _mm256_or_si256(_mm256_and_si256(raw0, mask_0f), qh0_even[quarter]),
                            d0 * f32::from(s00),
                            dm0 * f32::from(m00),
                        ),
                        &mut acc0,
                    );
                    fmadd_4x(
                        load_4xf32(ap_blk.add(64 * quarter + 32)),
                        dequant_affine_u8x32(
                            _mm256_or_si256(
                                _mm256_and_si256(_mm256_srli_epi16::<4>(raw0), mask_0f),
                                qh0_odd[quarter],
                            ),
                            d0 * f32::from(s01),
                            dm0 * f32::from(m01),
                        ),
                        &mut acc0,
                    );
                }
            }
            acc0
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_1m_2n_q8_0(
        a: *const f32,
        w0: &[u8],
        w1: &[u8],
        full_blocks: usize,
    ) -> ([__m256; 4], [__m256; 4]) {
        unsafe {
            let mut acc0 = [_mm256_setzero_ps(); 4];
            let mut acc1 = [_mm256_setzero_ps(); 4];
            for blk in 0..full_blocks {
                let va = load_4xf32(a.add(blk * 32));
                fmadd_4x(va, unpack_q8_0_32(&w0[blk * 34..(blk + 1) * 34]), &mut acc0);
                fmadd_4x(va, unpack_q8_0_32(&w1[blk * 34..(blk + 1) * 34]), &mut acc1);
            }
            (acc0, acc1)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_1m_1n_q8_0(a: *const f32, w0: &[u8], full_blocks: usize) -> [__m256; 4] {
        unsafe {
            let mut acc0 = [_mm256_setzero_ps(); 4];
            for blk in 0..full_blocks {
                let va = load_4xf32(a.add(blk * 32));
                fmadd_4x(va, unpack_q8_0_32(&w0[blk * 34..(blk + 1) * 34]), &mut acc0);
            }
            acc0
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_1m_2n_q4_0(
        a: *const f32,
        w0: &[u8],
        w1: &[u8],
        full_blocks: usize,
    ) -> ([__m256; 4], [__m256; 4]) {
        unsafe {
            let mut acc0 = [_mm256_setzero_ps(); 4];
            let mut acc1 = [_mm256_setzero_ps(); 4];
            for blk in 0..full_blocks {
                let va = load_4xf32(a.add(blk * 32));
                fmadd_4x(va, unpack_q4_0_32(&w0[blk * 18..(blk + 1) * 18]), &mut acc0);
                fmadd_4x(va, unpack_q4_0_32(&w1[blk * 18..(blk + 1) * 18]), &mut acc1);
            }
            (acc0, acc1)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_1m_1n_q4_0(a: *const f32, w0: &[u8], full_blocks: usize) -> [__m256; 4] {
        unsafe {
            let mut acc0 = [_mm256_setzero_ps(); 4];
            for blk in 0..full_blocks {
                let va = load_4xf32(a.add(blk * 32));
                fmadd_4x(va, unpack_q4_0_32(&w0[blk * 18..(blk + 1) * 18]), &mut acc0);
            }
            acc0
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_1m_2n_q5_0(
        a: *const f32,
        w0: &[u8],
        w1: &[u8],
        full_blocks: usize,
    ) -> ([__m256; 4], [__m256; 4]) {
        unsafe {
            let mut acc0 = [_mm256_setzero_ps(); 4];
            let mut acc1 = [_mm256_setzero_ps(); 4];
            for blk in 0..full_blocks {
                let va = load_4xf32(a.add(blk * 32));
                fmadd_4x(va, unpack_q5_0_32(&w0[blk * 22..(blk + 1) * 22]), &mut acc0);
                fmadd_4x(va, unpack_q5_0_32(&w1[blk * 22..(blk + 1) * 22]), &mut acc1);
            }
            (acc0, acc1)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_1m_1n_q5_0(a: *const f32, w0: &[u8], full_blocks: usize) -> [__m256; 4] {
        unsafe {
            let mut acc0 = [_mm256_setzero_ps(); 4];
            for blk in 0..full_blocks {
                let va = load_4xf32(a.add(blk * 32));
                fmadd_4x(va, unpack_q5_0_32(&w0[blk * 22..(blk + 1) * 22]), &mut acc0);
            }
            acc0
        }
    }

    #[inline]
    fn decode_generic_blocks(
        w_row: &[u8],
        first_blk: usize,
        num_blks: usize,
        qk: usize,
        block_bytes: usize,
        decode: fn(&[u8], &mut [f32]),
        dst: &mut [f32],
    ) {
        debug_assert!(num_blks * qk <= dst.len());
        for b in 0..num_blks {
            let blk = first_blk + b;
            decode(
                &w_row[blk * block_bytes..(blk + 1) * block_bytes],
                &mut dst[b * qk..(b + 1) * qk],
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_1m_2n_generic(
        a: *const f32,
        w0: &[u8],
        w1: &[u8],
        full_steps: usize,
        qk: usize,
        block_bytes: usize,
        decode: fn(&[u8], &mut [f32]),
    ) -> ([__m256; 4], [__m256; 4]) {
        let step = qk.max(32);
        let blocks_per_step = step / qk;
        debug_assert!(step.is_multiple_of(32) && step.is_multiple_of(qk) && step <= KC);
        unsafe {
            let mut acc0 = [_mm256_setzero_ps(); 4];
            let mut acc1 = [_mm256_setzero_ps(); 4];
            let mut buf0 = [0.0f32; KC];
            let mut buf1 = [0.0f32; KC];
            for s in 0..full_steps {
                let first_blk = s * blocks_per_step;
                decode_generic_blocks(
                    w0,
                    first_blk,
                    blocks_per_step,
                    qk,
                    block_bytes,
                    decode,
                    &mut buf0[..step],
                );
                decode_generic_blocks(
                    w1,
                    first_blk,
                    blocks_per_step,
                    qk,
                    block_bytes,
                    decode,
                    &mut buf1[..step],
                );
                let ap = a.add(s * step);
                let mut t = 0usize;
                while t < step {
                    let va = load_4xf32(ap.add(t));
                    fmadd_4x(va, load_4xf32(buf0.as_ptr().add(t)), &mut acc0);
                    fmadd_4x(va, load_4xf32(buf1.as_ptr().add(t)), &mut acc1);
                    t += 32;
                }
            }
            (acc0, acc1)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_1m_1n_generic(
        a: *const f32,
        w0: &[u8],
        full_steps: usize,
        qk: usize,
        block_bytes: usize,
        decode: fn(&[u8], &mut [f32]),
    ) -> [__m256; 4] {
        let step = qk.max(32);
        let blocks_per_step = step / qk;
        debug_assert!(step.is_multiple_of(32) && step.is_multiple_of(qk) && step <= KC);
        unsafe {
            let mut acc0 = [_mm256_setzero_ps(); 4];
            let mut buf0 = [0.0f32; KC];
            for s in 0..full_steps {
                let first_blk = s * blocks_per_step;
                decode_generic_blocks(
                    w0,
                    first_blk,
                    blocks_per_step,
                    qk,
                    block_bytes,
                    decode,
                    &mut buf0[..step],
                );
                let ap = a.add(s * step);
                let mut t = 0usize;
                while t < step {
                    fmadd_4x(
                        load_4xf32(ap.add(t)),
                        load_4xf32(buf0.as_ptr().add(t)),
                        &mut acc0,
                    );
                    t += 32;
                }
            }
            acc0
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn project_1row_range(
        fast: FastFormat,
        rows_meta: PackedProjectionRows<'_>,
        input: &[f32],
        in_features: usize,
        bias: Option<&[f32]>,
        col_start: usize,
        col_len: usize,
        out_ptr: *mut f32,
    ) {
        unsafe {
            let qk = rows_meta.block_values;
            let block_bytes = rows_meta.block_bytes;
            let stride = rows_meta.stride;
            let step = qk.max(32);
            let full_steps = in_features / step;
            let full_k = full_steps * step;
            let tail_len = in_features - full_k;
            let tail_first_blk = full_k / qk;
            let tail_blks = tail_len.div_ceil(qk);
            let a_ptr = input.as_ptr();
            let mut tail_buf = [0.0f32; KC];

            let mut local_c = 0usize;
            while local_c + 2 <= col_len {
                let c0 = col_start + local_c;
                let c1 = c0 + 1;
                let w0 = &rows_meta.packed[c0 * stride..(c0 + 1) * stride];
                let w1 = &rows_meta.packed[c1 * stride..(c1 + 1) * stride];

                let (acc0, acc1) = match fast {
                    FastFormat::Q4K => dot_1m_2n_q4_k(a_ptr, w0, w1, full_steps),
                    FastFormat::Q6K => dot_1m_2n_q6_k(a_ptr, w0, w1, full_steps),
                    FastFormat::Q5K => dot_1m_2n_q5_k(a_ptr, w0, w1, full_steps),
                    FastFormat::Q8_0 => dot_1m_2n_q8_0(a_ptr, w0, w1, full_steps),
                    FastFormat::Q4_0 => dot_1m_2n_q4_0(a_ptr, w0, w1, full_steps),
                    FastFormat::Q5_0 => dot_1m_2n_q5_0(a_ptr, w0, w1, full_steps),
                    FastFormat::Generic => dot_1m_2n_generic(
                        a_ptr,
                        w0,
                        w1,
                        full_steps,
                        qk,
                        block_bytes,
                        rows_meta.decode,
                    ),
                };

                let b0 = bias.map(|b| b[c0]);
                let b1 = bias.map(|b| b[c1]);
                if tail_len == 0 {
                    out_ptr
                        .add(local_c)
                        .write(apply_opt_bias(reduce_4acc(acc0), b0));
                    out_ptr
                        .add(local_c + 1)
                        .write(apply_opt_bias(reduce_4acc(acc1), b1));
                } else {
                    decode_generic_blocks(
                        w0,
                        tail_first_blk,
                        tail_blks,
                        qk,
                        block_bytes,
                        rows_meta.decode,
                        &mut tail_buf,
                    );
                    out_ptr.add(local_c).write(finish_tail_1m(
                        acc0,
                        a_ptr.add(full_k),
                        &tail_buf[..tail_len],
                        tail_len,
                        b0,
                    ));
                    decode_generic_blocks(
                        w1,
                        tail_first_blk,
                        tail_blks,
                        qk,
                        block_bytes,
                        rows_meta.decode,
                        &mut tail_buf,
                    );
                    out_ptr.add(local_c + 1).write(finish_tail_1m(
                        acc1,
                        a_ptr.add(full_k),
                        &tail_buf[..tail_len],
                        tail_len,
                        b1,
                    ));
                }
                local_c += 2;
            }

            if local_c < col_len {
                let c0 = col_start + local_c;
                let w0 = &rows_meta.packed[c0 * stride..(c0 + 1) * stride];
                let acc0 = match fast {
                    FastFormat::Q4K => dot_1m_1n_q4_k(a_ptr, w0, full_steps),
                    FastFormat::Q6K => dot_1m_1n_q6_k(a_ptr, w0, full_steps),
                    FastFormat::Q5K => dot_1m_1n_q5_k(a_ptr, w0, full_steps),
                    FastFormat::Q8_0 => dot_1m_1n_q8_0(a_ptr, w0, full_steps),
                    FastFormat::Q4_0 => dot_1m_1n_q4_0(a_ptr, w0, full_steps),
                    FastFormat::Q5_0 => dot_1m_1n_q5_0(a_ptr, w0, full_steps),
                    FastFormat::Generic => {
                        dot_1m_1n_generic(a_ptr, w0, full_steps, qk, block_bytes, rows_meta.decode)
                    }
                };
                let b0 = bias.map(|b| b[c0]);
                if tail_len == 0 {
                    out_ptr
                        .add(local_c)
                        .write(apply_opt_bias(reduce_4acc(acc0), b0));
                } else {
                    decode_generic_blocks(
                        w0,
                        tail_first_blk,
                        tail_blks,
                        qk,
                        block_bytes,
                        rows_meta.decode,
                        &mut tail_buf,
                    );
                    out_ptr.add(local_c).write(finish_tail_1m(
                        acc0,
                        a_ptr.add(full_k),
                        &tail_buf[..tail_len],
                        tail_len,
                        b0,
                    ));
                }
            }
        }
    }

    // ─── Two-Row (`rows == 2`): Fused `2x1` Sharing Unpacked Weights ─────────

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn project_2rows_range(
        fast: FastFormat,
        rows_meta: PackedProjectionRows<'_>,
        input: &[f32],
        in_features: usize,
        dst_stride: usize,
        dst_col_offset: usize,
        bias: Option<&[f32]>,
        col_start: usize,
        col_len: usize,
        out_ptr: *mut f32,
    ) {
        unsafe {
            let qk = rows_meta.block_values;
            let block_bytes = rows_meta.block_bytes;
            let stride = rows_meta.stride;
            let step = qk.max(32);
            let blocks_per_step = step / qk;
            let full_blocks = in_features / step;
            let full_k = full_blocks * step;
            let tail_len = in_features - full_k;
            let tail_first_blk = full_k / qk;
            let tail_blks = tail_len.div_ceil(qk);
            let a0 = input.as_ptr();
            let a1 = a0.add(in_features);
            let mask_0f = _mm256_set1_epi8(0x0f);
            let mask_03 = _mm256_set1_epi8(0x03);
            let mask_0c = _mm256_set1_epi8(0x0c);
            let mask_30 = _mm256_set1_epi8(0x30);
            let mask_10 = _mm256_set1_epi8(0x10);
            let mut block_buf = [0.0f32; KC];

            for local_c in 0..col_len {
                let col = col_start + local_c;
                let w = &rows_meta.packed[col * stride..(col + 1) * stride];
                let mut acc_r0 = [_mm256_setzero_ps(); 4];
                let mut acc_r1 = [_mm256_setzero_ps(); 4];

                match fast {
                    FastFormat::Q4K => {
                        for blk in 0..full_blocks {
                            let b = &w[blk * 144..(blk + 1) * 144];
                            let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
                            let dm = half::f16::from_le_bytes([b[2], b[3]]).to_f32();
                            let sc = &b[4..16];
                            let p_blk = blk * 256;
                            for pair in 0..4 {
                                let raw = _mm256_loadu_si256(b.as_ptr().add(16 + 32 * pair).cast());
                                let (s0, m0) = q4_k_scale_min(sc, 2 * pair);
                                let (s1, m1) = q4_k_scale_min(sc, 2 * pair + 1);
                                let vw_lo = dequant_affine_u8x32(
                                    _mm256_and_si256(raw, mask_0f),
                                    d * f32::from(s0),
                                    dm * f32::from(m0),
                                );
                                let off_lo = p_blk + 64 * pair;
                                fmadd_4x(load_4xf32(a0.add(off_lo)), vw_lo, &mut acc_r0);
                                fmadd_4x(load_4xf32(a1.add(off_lo)), vw_lo, &mut acc_r1);

                                let vw_hi = dequant_affine_u8x32(
                                    _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask_0f),
                                    d * f32::from(s1),
                                    dm * f32::from(m1),
                                );
                                let off_hi = off_lo + 32;
                                fmadd_4x(load_4xf32(a0.add(off_hi)), vw_hi, &mut acc_r0);
                                fmadd_4x(load_4xf32(a1.add(off_hi)), vw_hi, &mut acc_r1);
                            }
                        }
                    }
                    FastFormat::Q6K => {
                        for blk in 0..full_blocks {
                            let b = &w[blk * 210..(blk + 1) * 210];
                            let sc = &b[192..208];
                            let d = half::f16::from_le_bytes([b[208], b[209]]).to_f32();
                            let p_blk = blk * 256;
                            for half_idx in 0..2 {
                                let low0 = _mm256_loadu_si256(b.as_ptr().add(64 * half_idx).cast());
                                let low1 =
                                    _mm256_loadu_si256(b.as_ptr().add(64 * half_idx + 32).cast());
                                let qh =
                                    _mm256_loadu_si256(b.as_ptr().add(128 + 32 * half_idx).cast());
                                let sb = 8 * half_idx;
                                let p_half = p_blk + 128 * half_idx;

                                let vw0 = dequant_q6_quarter(
                                    _mm256_or_si256(
                                        _mm256_and_si256(low0, mask_0f),
                                        _mm256_slli_epi16::<4>(_mm256_and_si256(qh, mask_03)),
                                    ),
                                    d * f32::from(sc[sb] as i8),
                                    d * f32::from(sc[sb + 1] as i8),
                                );
                                fmadd_4x(load_4xf32(a0.add(p_half)), vw0, &mut acc_r0);
                                fmadd_4x(load_4xf32(a1.add(p_half)), vw0, &mut acc_r1);

                                let vw1 = dequant_q6_quarter(
                                    _mm256_or_si256(
                                        _mm256_and_si256(low1, mask_0f),
                                        _mm256_slli_epi16::<2>(_mm256_and_si256(qh, mask_0c)),
                                    ),
                                    d * f32::from(sc[sb + 2] as i8),
                                    d * f32::from(sc[sb + 3] as i8),
                                );
                                fmadd_4x(load_4xf32(a0.add(p_half + 32)), vw1, &mut acc_r0);
                                fmadd_4x(load_4xf32(a1.add(p_half + 32)), vw1, &mut acc_r1);

                                let vw2 = dequant_q6_quarter(
                                    _mm256_or_si256(
                                        _mm256_and_si256(_mm256_srli_epi16::<4>(low0), mask_0f),
                                        _mm256_and_si256(qh, mask_30),
                                    ),
                                    d * f32::from(sc[sb + 4] as i8),
                                    d * f32::from(sc[sb + 5] as i8),
                                );
                                fmadd_4x(load_4xf32(a0.add(p_half + 64)), vw2, &mut acc_r0);
                                fmadd_4x(load_4xf32(a1.add(p_half + 64)), vw2, &mut acc_r1);

                                let vw3 = dequant_q6_quarter(
                                    _mm256_or_si256(
                                        _mm256_and_si256(_mm256_srli_epi16::<4>(low1), mask_0f),
                                        _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_30),
                                    ),
                                    d * f32::from(sc[sb + 6] as i8),
                                    d * f32::from(sc[sb + 7] as i8),
                                );
                                fmadd_4x(load_4xf32(a0.add(p_half + 96)), vw3, &mut acc_r0);
                                fmadd_4x(load_4xf32(a1.add(p_half + 96)), vw3, &mut acc_r1);
                            }
                        }
                    }
                    FastFormat::Q5K => {
                        for blk in 0..full_blocks {
                            let b = &w[blk * 176..(blk + 1) * 176];
                            let d = half::f16::from_le_bytes([b[0], b[1]]).to_f32();
                            let dm = half::f16::from_le_bytes([b[2], b[3]]).to_f32();
                            let sc = &b[4..16];
                            let qh = _mm256_loadu_si256(b.as_ptr().add(16).cast());
                            let p_blk = blk * 256;
                            let qh_even = [
                                _mm256_and_si256(_mm256_slli_epi16::<4>(qh), mask_10),
                                _mm256_and_si256(_mm256_slli_epi16::<2>(qh), mask_10),
                                _mm256_and_si256(qh, mask_10),
                                _mm256_and_si256(_mm256_srli_epi16::<2>(qh), mask_10),
                            ];
                            let qh_odd = [
                                _mm256_and_si256(_mm256_slli_epi16::<3>(qh), mask_10),
                                _mm256_and_si256(_mm256_slli_epi16::<1>(qh), mask_10),
                                _mm256_and_si256(_mm256_srli_epi16::<1>(qh), mask_10),
                                _mm256_and_si256(_mm256_srli_epi16::<3>(qh), mask_10),
                            ];
                            for quarter in 0..4 {
                                let raw =
                                    _mm256_loadu_si256(b.as_ptr().add(48 + 32 * quarter).cast());
                                let (s0, m0) = q4_k_scale_min(sc, 2 * quarter);
                                let (s1, m1) = q4_k_scale_min(sc, 2 * quarter + 1);
                                let off_lo = p_blk + 64 * quarter;
                                let vw_lo = dequant_affine_u8x32(
                                    _mm256_or_si256(
                                        _mm256_and_si256(raw, mask_0f),
                                        qh_even[quarter],
                                    ),
                                    d * f32::from(s0),
                                    dm * f32::from(m0),
                                );
                                fmadd_4x(load_4xf32(a0.add(off_lo)), vw_lo, &mut acc_r0);
                                fmadd_4x(load_4xf32(a1.add(off_lo)), vw_lo, &mut acc_r1);

                                let off_hi = off_lo + 32;
                                let vw_hi = dequant_affine_u8x32(
                                    _mm256_or_si256(
                                        _mm256_and_si256(_mm256_srli_epi16::<4>(raw), mask_0f),
                                        qh_odd[quarter],
                                    ),
                                    d * f32::from(s1),
                                    dm * f32::from(m1),
                                );
                                fmadd_4x(load_4xf32(a0.add(off_hi)), vw_hi, &mut acc_r0);
                                fmadd_4x(load_4xf32(a1.add(off_hi)), vw_hi, &mut acc_r1);
                            }
                        }
                    }
                    FastFormat::Q8_0 => {
                        for blk in 0..full_blocks {
                            let vw = unpack_q8_0_32(&w[blk * 34..(blk + 1) * 34]);
                            let off = blk * 32;
                            fmadd_4x(load_4xf32(a0.add(off)), vw, &mut acc_r0);
                            fmadd_4x(load_4xf32(a1.add(off)), vw, &mut acc_r1);
                        }
                    }
                    FastFormat::Q4_0 => {
                        for blk in 0..full_blocks {
                            let vw = unpack_q4_0_32(&w[blk * 18..(blk + 1) * 18]);
                            let off = blk * 32;
                            fmadd_4x(load_4xf32(a0.add(off)), vw, &mut acc_r0);
                            fmadd_4x(load_4xf32(a1.add(off)), vw, &mut acc_r1);
                        }
                    }
                    FastFormat::Q5_0 => {
                        for blk in 0..full_blocks {
                            let vw = unpack_q5_0_32(&w[blk * 22..(blk + 1) * 22]);
                            let off = blk * 32;
                            fmadd_4x(load_4xf32(a0.add(off)), vw, &mut acc_r0);
                            fmadd_4x(load_4xf32(a1.add(off)), vw, &mut acc_r1);
                        }
                    }
                    FastFormat::Generic => {
                        for s in 0..full_blocks {
                            decode_generic_blocks(
                                w,
                                s * blocks_per_step,
                                blocks_per_step,
                                qk,
                                block_bytes,
                                rows_meta.decode,
                                &mut block_buf[..step],
                            );
                            let off_step = s * step;
                            let mut t = 0usize;
                            while t < step {
                                let vw = load_4xf32(block_buf.as_ptr().add(t));
                                fmadd_4x(load_4xf32(a0.add(off_step + t)), vw, &mut acc_r0);
                                fmadd_4x(load_4xf32(a1.add(off_step + t)), vw, &mut acc_r1);
                                t += 32;
                            }
                        }
                    }
                }

                let b_val = bias.map(|b| b[col]);
                let dst_c = dst_col_offset + (col - col_start);
                if tail_len == 0 {
                    out_ptr
                        .add(dst_c)
                        .write(apply_opt_bias(reduce_4acc(acc_r0), b_val));
                    out_ptr
                        .add(dst_stride + dst_c)
                        .write(apply_opt_bias(reduce_4acc(acc_r1), b_val));
                } else {
                    decode_generic_blocks(
                        w,
                        tail_first_blk,
                        tail_blks,
                        qk,
                        block_bytes,
                        rows_meta.decode,
                        &mut block_buf,
                    );
                    out_ptr.add(dst_c).write(finish_tail_1m(
                        acc_r0,
                        a0.add(full_k),
                        &block_buf[..tail_len],
                        tail_len,
                        b_val,
                    ));
                    out_ptr.add(dst_stride + dst_c).write(finish_tail_1m(
                        acc_r1,
                        a1.add(full_k),
                        &block_buf[..tail_len],
                        tail_len,
                        b_val,
                    ));
                }
            }
        }
    }

    // ─── Multi-Row (`rows >= 3`): L1-Resident `16 x 8 x 256` Direct Engine ──

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn decode_superchunk_avx2(
        fast: FastFormat,
        rows_meta: PackedProjectionRows<'_>,
        col: usize,
        p_base: usize,
        chunk_len: usize,
        dst: &mut [f32; KC],
    ) {
        debug_assert!(p_base.is_multiple_of(KC));
        debug_assert!(chunk_len <= KC);
        unsafe {
            let qk = rows_meta.block_values;
            let block_bytes = rows_meta.block_bytes;
            let w_row = &rows_meta.packed[col * rows_meta.stride..(col + 1) * rows_meta.stride];
            match fast {
                FastFormat::Q4K => {
                    let blk = p_base / KC;
                    decode_q4_k_avx2(&w_row[blk * block_bytes..(blk + 1) * block_bytes], dst);
                }
                FastFormat::Q6K => {
                    let blk = p_base / KC;
                    decode_q6_k_avx2(&w_row[blk * block_bytes..(blk + 1) * block_bytes], dst);
                }
                FastFormat::Q5K => {
                    let blk = p_base / KC;
                    decode_q5_k_avx2(&w_row[blk * block_bytes..(blk + 1) * block_bytes], dst);
                }
                FastFormat::Q8_0 => {
                    let first_blk = p_base / 32;
                    let num_blks = chunk_len.div_ceil(32);
                    let dst_ptr = dst.as_mut_ptr();
                    for b in 0..num_blks {
                        let blk = first_blk + b;
                        store_4xf32(
                            dst_ptr.add(b * 32),
                            unpack_q8_0_32(&w_row[blk * 34..(blk + 1) * 34]),
                        );
                    }
                }
                FastFormat::Q4_0 => {
                    let first_blk = p_base / 32;
                    let num_blks = chunk_len.div_ceil(32);
                    let dst_ptr = dst.as_mut_ptr();
                    for b in 0..num_blks {
                        let blk = first_blk + b;
                        store_4xf32(
                            dst_ptr.add(b * 32),
                            unpack_q4_0_32(&w_row[blk * 18..(blk + 1) * 18]),
                        );
                    }
                }
                FastFormat::Q5_0 => {
                    let first_blk = p_base / 32;
                    let num_blks = chunk_len.div_ceil(32);
                    let dst_ptr = dst.as_mut_ptr();
                    for b in 0..num_blks {
                        let blk = first_blk + b;
                        store_4xf32(
                            dst_ptr.add(b * 32),
                            unpack_q5_0_32(&w_row[blk * 22..(blk + 1) * 22]),
                        );
                    }
                }
                FastFormat::Generic => {
                    debug_assert!(qk > 0 && KC.is_multiple_of(qk));
                    let first_blk = p_base / qk;
                    let num_blks = chunk_len.div_ceil(qk);
                    decode_generic_blocks(
                        w_row,
                        first_blk,
                        num_blks,
                        qk,
                        block_bytes,
                        rows_meta.decode,
                        dst,
                    );
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    unsafe fn project_multirow_l1_tiled_range(
        fast: FastFormat,
        rows_meta: PackedProjectionRows<'_>,
        input: &[f32],
        rows: usize,
        in_features: usize,
        dst_stride: usize,
        dst_col_offset: usize,
        bias: Option<&[f32]>,
        col_start: usize,
        col_len: usize,
        out_ptr: *mut f32,
    ) {
        unsafe {
            let mut w_tile = [[0.0f32; KC]; NC];
            let a_base_ptr = input.as_ptr();
            let col_end = col_start + col_len;

            for row_base in (0..rows).step_by(MR) {
                let mr = (rows - row_base).min(MR);
                let mut col_base = col_start;
                while col_base < col_end {
                    let nc = (col_end - col_base).min(NC);
                    let mut accs = [[[_mm256_setzero_ps(); 4]; NC]; MR];

                    let mut p_base = 0usize;
                    while p_base + KC <= in_features {
                        // Decode `nc <= 8` superblocks (`<= 8 KiB` in L1d) ONCE for all `mr <= 16` rows.
                        for (c, w_col) in w_tile.iter_mut().take(nc).enumerate() {
                            decode_superchunk_avx2(
                                fast,
                                rows_meta,
                                col_base + c,
                                p_base,
                                KC,
                                w_col,
                            );
                        }
                        for (r, row_accs) in accs.iter_mut().take(mr).enumerate() {
                            let a_row = a_base_ptr.add((row_base + r) * in_features + p_base);
                            let mut c = 0usize;
                            while c + 2 <= nc {
                                let w0 = w_tile[c].as_ptr();
                                let w1 = w_tile[c + 1].as_ptr();
                                let [acc_c0, acc_c1] = &mut row_accs[c..c + 2] else {
                                    unreachable!()
                                };
                                let mut t = 0usize;
                                while t < KC {
                                    let va = load_4xf32(a_row.add(t));
                                    fmadd_4x(va, load_4xf32(w0.add(t)), acc_c0);
                                    fmadd_4x(va, load_4xf32(w1.add(t)), acc_c1);
                                    t += 32;
                                }
                                c += 2;
                            }
                            if c < nc {
                                let w0 = w_tile[c].as_ptr();
                                let acc_c0 = &mut row_accs[c];
                                let mut t = 0usize;
                                while t < KC {
                                    fmadd_4x(
                                        load_4xf32(a_row.add(t)),
                                        load_4xf32(w0.add(t)),
                                        acc_c0,
                                    );
                                    t += 32;
                                }
                            }
                        }
                        p_base += KC;
                    }

                    let dst_col_base = dst_col_offset + (col_base - col_start);
                    let rem = in_features - p_base;
                    if rem == 0 {
                        for (r, row_accs) in accs.iter().take(mr).enumerate() {
                            let out_row = out_ptr.add((row_base + r) * dst_stride + dst_col_base);
                            for (c, acc_rc) in row_accs.iter().take(nc).enumerate() {
                                let b_val = bias.map(|b| b[col_base + c]);
                                out_row
                                    .add(c)
                                    .write(apply_opt_bias(reduce_4acc(*acc_rc), b_val));
                            }
                        }
                    } else {
                        for (c, w_col) in w_tile.iter_mut().take(nc).enumerate() {
                            decode_superchunk_avx2(
                                fast,
                                rows_meta,
                                col_base + c,
                                p_base,
                                rem,
                                w_col,
                            );
                        }
                        for (r, row_accs) in accs.iter().take(mr).enumerate() {
                            let a_tail = a_base_ptr.add((row_base + r) * in_features + p_base);
                            let out_row = out_ptr.add((row_base + r) * dst_stride + dst_col_base);
                            for (c, acc_rc) in row_accs.iter().take(nc).enumerate() {
                                let b_val = bias.map(|b| b[col_base + c]);
                                out_row.add(c).write(finish_tail_1m(
                                    *acc_rc,
                                    a_tail,
                                    &w_tile[c][..rem],
                                    rem,
                                    b_val,
                                ));
                            }
                        }
                    }

                    col_base += nc;
                }
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn project_col_strip(
        format: BlockFormat,
        rows_meta: PackedProjectionRows<'_>,
        input: &[f32],
        rows: usize,
        force_multirow: bool,
        in_features: usize,
        bias: Option<&[f32]>,
        col_start: usize,
        col_len: usize,
        dst_stride: usize,
        dst_col_offset: usize,
        dst_ptr: *mut f32,
    ) {
        let fast = FastFormat::classify(format);
        unsafe {
            if !force_multirow && rows == 1 {
                project_1row_range(
                    fast,
                    rows_meta,
                    input,
                    in_features,
                    bias,
                    col_start,
                    col_len,
                    dst_ptr.add(dst_col_offset),
                );
            } else if !force_multirow && rows == 2 {
                project_2rows_range(
                    fast,
                    rows_meta,
                    input,
                    in_features,
                    dst_stride,
                    dst_col_offset,
                    bias,
                    col_start,
                    col_len,
                    dst_ptr,
                );
            } else {
                project_multirow_l1_tiled_range(
                    fast,
                    rows_meta,
                    input,
                    rows,
                    in_features,
                    dst_stride,
                    dst_col_offset,
                    bias,
                    col_start,
                    col_len,
                    dst_ptr,
                );
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn dispatch_projection(
        format: BlockFormat,
        rows_meta: PackedProjectionRows<'_>,
        input: &[f32],
        rows: usize,
        in_features: usize,
        out_features: usize,
        bias: Option<&[f32]>,
        shard_limit: usize,
        output: &mut [f32],
    ) {
        let par_chunk = choose_col_chunk(out_features, rows, in_features, shard_limit);

        if let Some(chunk_cols) = par_chunk {
            let num_chunks = out_features.div_ceil(chunk_cols);
            let out_send = SendMutPtr(output.as_mut_ptr());
            super::run_bounded_tiles(shard_limit, num_chunks, |idx| {
                let ptr = out_send;
                let col_start = idx * chunk_cols;
                let col_len = (out_features - col_start).min(chunk_cols);
                // SAFETY: Each `idx` owns disjoint column strip `col_start..col_start + col_len`
                // across `0..rows`, with interior strips 64-byte aligned (`COL_ALIGN = 16`),
                // and `run_bounded_tiles` caps active logical shards to `shard_limit`.
                unsafe {
                    project_col_strip(
                        format,
                        rows_meta,
                        input,
                        rows,
                        false,
                        in_features,
                        bias,
                        col_start,
                        col_len,
                        out_features,
                        col_start,
                        ptr.0,
                    );
                }
            });
        } else {
            unsafe {
                project_col_strip(
                    format,
                    rows_meta,
                    input,
                    rows,
                    false,
                    in_features,
                    bias,
                    0,
                    out_features,
                    out_features,
                    0,
                    output.as_mut_ptr(),
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use nxrt_ir::dequantize_packed::Format;

    use super::*;
    use crate::kernels::block_quantized_matmul::linear_packed_prepared_tiled;

    fn pseudo_bytes(seed: u64, len: usize, format: BlockFormat) -> Vec<u8> {
        let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut bytes = vec![0u8; len];
        for b in &mut bytes {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            *b = (state.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 56) as u8;
        }
        // Keep embedded f16 scale headers finite across arbitrary random seeds so
        // every element compares finite bit-for-bit (`to_bits()`).
        let finite_scales: [u16; 8] = [
            0x0000, // +0.0
            0x8000, // -0.0
            0x0001, // smallest positive subnormal
            0x3400, // 0.25
            0x3800, // 0.5
            0xbc00, // -1.0
            0x4200, // 3.0
            0xc500, // -5.0
        ];
        let bbytes = format.block_bytes();
        for (idx, block) in bytes.chunks_exact_mut(bbytes).enumerate() {
            let s0 = finite_scales[(idx + seed as usize) % finite_scales.len()].to_le_bytes();
            let s1 =
                finite_scales[(idx * 3 + 1 + seed as usize) % finite_scales.len()].to_le_bytes();
            match format {
                BlockFormat::Onnx(Format::Q4K)
                | BlockFormat::Q5K
                | BlockFormat::Onnx(Format::Q5K)
                | BlockFormat::Onnx(Format::Q4_1)
                | BlockFormat::Onnx(Format::Q5_1) => {
                    block[0..2].copy_from_slice(&s0);
                    block[2..4].copy_from_slice(&s1);
                }
                BlockFormat::Q6K | BlockFormat::Onnx(Format::Q6K) => {
                    block[208..210].copy_from_slice(&s0);
                }
                BlockFormat::Q2K | BlockFormat::Onnx(Format::Q2K) => {
                    block[80..82].copy_from_slice(&s0);
                    block[82..84].copy_from_slice(&s1);
                }
                BlockFormat::Q3K | BlockFormat::Onnx(Format::Q3K) => {
                    block[108..110].copy_from_slice(&s0);
                }
                BlockFormat::Onnx(Format::Q8K) => {
                    let f = half::f16::from_le_bytes(s0).to_f32();
                    block[0..4].copy_from_slice(&f.to_le_bytes());
                }
                BlockFormat::Onnx(Format::Tq1_0) => {
                    block[52..54].copy_from_slice(&s0);
                }
                BlockFormat::Onnx(Format::Tq2_0) => {
                    block[64..66].copy_from_slice(&s0);
                }
                BlockFormat::Iq1M | BlockFormat::Onnx(Format::Iq1M) => {
                    let bits = u16::from_le_bytes(s0);
                    for g in 0..4 {
                        let off = 48 + g * 2;
                        let low12 = u16::from_le_bytes([block[off], block[off + 1]]) & 0x0fff;
                        let nibble = (bits >> (g * 4)) & 0x000f;
                        let packed = low12 | (nibble << 12);
                        block[off..off + 2].copy_from_slice(&packed.to_le_bytes());
                    }
                }
                BlockFormat::Onnx(Format::F8E4M3) => {
                    if (block[0] & 0x7f) == 0x7f {
                        block[0] &= 0xfe;
                    }
                }
                BlockFormat::Q8_0
                | BlockFormat::Onnx(Format::Q8_0)
                | BlockFormat::Onnx(Format::Q8_1)
                | BlockFormat::Onnx(Format::Q4_0)
                | BlockFormat::Onnx(Format::Q5_0)
                | BlockFormat::Onnx(Format::Q1_0)
                | BlockFormat::Onnx(Format::Q2_0)
                | BlockFormat::Iq4Nl
                | BlockFormat::Onnx(Format::Iq4Nl)
                | BlockFormat::Iq4Xs
                | BlockFormat::Onnx(Format::Iq4Xs)
                | BlockFormat::Iq3S
                | BlockFormat::Onnx(Format::Iq3S)
                | BlockFormat::Iq3Xxs
                | BlockFormat::Onnx(Format::Iq3Xxs)
                | BlockFormat::Iq2S
                | BlockFormat::Onnx(Format::Iq2S)
                | BlockFormat::Iq2Xs
                | BlockFormat::Onnx(Format::Iq2Xs)
                | BlockFormat::Iq2Xxs
                | BlockFormat::Onnx(Format::Iq2Xxs)
                | BlockFormat::Iq1S
                | BlockFormat::Onnx(Format::Iq1S) => {
                    block[0..2].copy_from_slice(&s0);
                }
                BlockFormat::Mxfp4
                | BlockFormat::Onnx(Format::Mxfp4)
                | BlockFormat::Onnx(Format::Nvfp4) => {}
            }
        }
        bytes
    }

    fn pseudo_f32(seed: u64, len: usize) -> Vec<f32> {
        let mut state = seed.wrapping_add(0x517c_c1b7_2722_0a95);
        (0..len)
            .map(|i| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                let raw = ((state >> 40) as i32 - (1 << 23)) as f32 * (1.0 / (1 << 21) as f32);
                if i % 37 == 0 { -0.0 } else { raw }
            })
            .collect()
    }

    fn assert_bit_identical(
        format: BlockFormat,
        rows: usize,
        in_features: usize,
        out_features: usize,
        with_bias: bool,
        threads: usize,
    ) {
        if !available() {
            return;
        }
        let stride = in_features.div_ceil(format.qk()) * format.block_bytes();
        let packed = pseudo_bytes(
            (rows as u64) * 131 + (in_features as u64) * 17 + out_features as u64,
            out_features * stride,
            format,
        );
        let input = pseudo_f32(
            (rows as u64) * 977 + (in_features as u64) * 31,
            rows * in_features,
        );
        let bias_vec =
            with_bias.then(|| pseudo_f32(0xbeef_cafe + out_features as u64, out_features));
        let bias = bias_vec.as_deref();

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            let plan = DecodedProjectionPlan::for_current_pool(NonZeroUsize::new(1).unwrap());
            let [cols, dec] = plan
                .workspace_elements(rows, in_features, out_features)
                .unwrap();
            let scratch_len = cols + dec;

            let mut ref_backing = vec![0.0f32; scratch_len];
            let mut ref_out = vec![-999.0f32; rows * out_features];
            let mut ref_scratch = ProjectionScratch::test_binding(&mut ref_backing);
            linear_packed_prepared_tiled::<1>(
                format,
                &packed,
                &input,
                rows,
                in_features,
                out_features,
                bias,
                plan,
                &mut ref_scratch,
                &mut ref_out,
            )
            .unwrap();

            // Poison scratch with signaling sentinel bits and verify fused path
            // neither requires pre-zeroing nor writes into scratch.
            let canary = f32::from_bits(0x7fc0_beef);
            let mut fused_backing = vec![canary; scratch_len];
            let mut fused_out = vec![777.0f32; rows * out_features];
            let fused_scratch = ProjectionScratch::test_binding(&mut fused_backing);
            linear_packed_prepared_fused(
                format,
                &packed,
                &input,
                rows,
                in_features,
                out_features,
                bias,
                plan,
                &fused_scratch,
                &mut fused_out,
            )
            .unwrap();

            for (idx, (&actual, &expected)) in fused_out.iter().zip(&ref_out).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    expected.to_bits(),
                    "bit mismatch at idx={idx} (row={}, col={}) for format={format:?} [{rows},{in_features}]->[{rows},{out_features}] bias={with_bias} threads={threads}: actual={actual} ({:#010x}) != expected={expected} ({:#010x})",
                    idx / out_features,
                    idx % out_features,
                    actual.to_bits(),
                    expected.to_bits(),
                );
            }
            for &val in &fused_backing {
                assert_eq!(val.to_bits(), canary.to_bits(), "fused path must leave scratch untouched");
            }
        });
    }

    #[test]
    fn fused_kernels_are_zero_ulp_bit_identical_across_formats_tails_rows_and_threads() {
        let mut formats: Vec<BlockFormat> =
            Format::ALL.iter().copied().map(BlockFormat::Onnx).collect();
        formats.extend([
            BlockFormat::Mxfp4,
            BlockFormat::Iq4Nl,
            BlockFormat::Iq4Xs,
            BlockFormat::Iq3S,
            BlockFormat::Iq3Xxs,
            BlockFormat::Iq2S,
            BlockFormat::Iq2Xs,
            BlockFormat::Iq2Xxs,
            BlockFormat::Iq1S,
            BlockFormat::Iq1M,
            BlockFormat::Q2K,
            BlockFormat::Q3K,
            BlockFormat::Q5K,
            BlockFormat::Q6K,
            BlockFormat::Q8_0,
        ]);
        for format in formats {
            assert!(
                supports_format(format),
                "expected fused_fp32 to support {format:?} (qk={})",
                format.qk()
            );
            for &(rows, k, n, with_bias) in &[
                (1, 256, 1, false),
                (1, 256, 2, true),
                (1, 257, 3, true),
                (1, 523, 19, false),
                (1, 31, 5, true),
                (1, 40, 9, false),
                (2, 256, 7, true),
                (2, 263, 16, false),
                (2, 31, 5, true),
                (3, 256, 9, true),
                (3, 128, 5, false),
                (5, 295, 17, true),
                (17, 256, 19, true),
                (17, 71, 11, false),
            ] {
                assert_bit_identical(format, rows, k, n, with_bias, 1);
            }
        }

        // Exercise multi-threaded work-stealing dispatch across 16-aligned and odd column counts,
        // including 1/64/128-element block widths (F8E4M3, Nvfp4, Q2_0, Q1_0).
        for format in [
            BlockFormat::Onnx(Format::Q4K),
            BlockFormat::Q6K,
            BlockFormat::Q5K,
            BlockFormat::Q8_0,
            BlockFormat::Onnx(Format::Q4_0),
            BlockFormat::Onnx(Format::Nvfp4),
            BlockFormat::Onnx(Format::Q2_0),
            BlockFormat::Onnx(Format::Q1_0),
            BlockFormat::Onnx(Format::F8E4M3),
            BlockFormat::Mxfp4,
        ] {
            for &(rows, k, n) in &[(1, 512, 67), (2, 512, 51), (19, 520, 53)] {
                assert_bit_identical(format, rows, k, n, true, 4);
            }
        }
    }

    #[test]
    fn bias_free_projection_preserves_negative_zero_and_accepts_uninit_strip_destination() {
        let format = BlockFormat::Onnx(Format::F8E4M3);
        let neg_subnormal = f32::from_bits(0x8000_0001);
        let bias_vals = [0.25f32, -0.5, 1.0];
        for &rows in &[1usize, 2, 3] {
            for &k in &[0usize, 1, 32, 33] {
                for &with_bias in &[false, true] {
                    let n = bias_vals.len();
                    let packed = vec![0x01u8; n * k];
                    let input = vec![neg_subnormal; rows * k];
                    let bias = with_bias.then_some(bias_vals.as_slice());
                    let rows_meta =
                        PackedProjectionRows::new(format, &packed, &input, rows, k, n, bias)
                            .unwrap();

                    let mut uninit_dst = vec![std::mem::MaybeUninit::<f32>::uninit(); rows * n];
                    // SAFETY: `uninit_dst` has exclusive writable space for `rows * n` f32 elements.
                    unsafe {
                        crate::kernels::block_quantized_matmul::project_col_strip_serial(
                            format,
                            rows_meta,
                            &input,
                            rows,
                            false,
                            &mut [],
                            bias,
                            0,
                            n,
                            n,
                            0,
                            uninit_dst.as_mut_ptr().cast::<f32>(),
                        )
                        .unwrap();
                    }
                    let actual: Vec<f32> = uninit_dst
                        .into_iter()
                        .map(|v| unsafe { v.assume_init() })
                        .collect();

                    if k == 0 {
                        for r in 0..rows {
                            for c in 0..n {
                                let expected = bias.map_or(0.0f32, |b| b[c]);
                                assert_eq!(actual[r * n + c].to_bits(), expected.to_bits());
                            }
                        }
                    } else {
                        let plan = DecodedProjectionPlan::new(
                            NonZeroUsize::new(1).unwrap(),
                            NonZeroUsize::new(1).unwrap(),
                        );
                        let [cols, dec] = plan.workspace_elements(rows, k, n).unwrap();
                        let mut ref_backing = vec![0.0f32; cols + dec];
                        let mut ref_out = vec![1.0f32; rows * n];
                        let mut ref_scratch = ProjectionScratch::test_binding(&mut ref_backing);
                        linear_packed_prepared_tiled::<1>(
                            format,
                            &packed,
                            &input,
                            rows,
                            k,
                            n,
                            bias,
                            plan,
                            &mut ref_scratch,
                            &mut ref_out,
                        )
                        .unwrap();
                        for (idx, (&a, &e)) in actual.iter().zip(&ref_out).enumerate() {
                            assert_eq!(
                                a.to_bits(),
                                e.to_bits(),
                                "rows={rows} k={k} bias={with_bias} idx={idx}: actual={:#010x} != expected={:#010x}",
                                a.to_bits(),
                                e.to_bits(),
                            );
                        }
                        if !with_bias && k == 32 && available_for(format) {
                            assert!(
                                actual.iter().all(|&v| v.to_bits() == (-0.0f32).to_bits()),
                                "bias-free underflow to -0.0 must preserve sign bit"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn bounded_shard_limit_caps_peak_active_workers_in_larger_pool() {
        if !available() {
            return;
        }
        // Construct a 12-thread Rayon pool strictly larger than the plan's
        // logical concurrency cap (`shard_limit = 2` and `shard_limit = 3`) so
        // an unbounded `par_iter` over `4x`/`8x` tiles would wake up to 12
        // concurrent workers and fail deterministically.
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(12)
            .build()
            .expect("12-thread test pool");

        let format = BlockFormat::Onnx(Format::Q4K);
        let k = 512usize;
        let n = 512usize;
        let stride = k.div_ceil(format.qk()) * format.block_bytes();
        let packed = pseudo_bytes(0x9E37_79B9_7F4A_7C15, n * stride, format);

        for &(rows, cap) in &[(1usize, 2usize), (2usize, 2usize), (5usize, 3usize)] {
            let input = pseudo_f32(0xA24B_AED4_963E_E407 ^ (rows as u64), rows * k);
            let bias = pseudo_f32(0x9FB2_1C65_1E98_DF25, n);
            let plan = DecodedProjectionPlan::new(
                NonZeroUsize::new(cap).unwrap(),
                NonZeroUsize::new(1).unwrap(),
            );
            let [cols, dec] = plan.workspace_elements(rows, k, n).expect("workspace");
            let mut ref_backing = vec![0.0f32; cols + dec];
            let mut fused_backing = vec![0.0f32; cols + dec];
            let mut ref_scratch = ProjectionScratch::test_binding(&mut ref_backing);
            let fused_scratch = ProjectionScratch::test_binding(&mut fused_backing);

            let mut expected = vec![0.0f32; rows * n];
            let mut actual = vec![-1.0f32; rows * n];

            let observer = ShardObserver::new(15);
            pool.install(|| {
                linear_packed_prepared_tiled::<1>(
                    format,
                    &packed,
                    &input,
                    rows,
                    k,
                    n,
                    Some(&bias),
                    plan,
                    &mut ref_scratch,
                    &mut expected,
                )
                .expect("reference projection");
                with_shard_observer(&observer, || {
                    linear_packed_prepared_fused(
                        format,
                        &packed,
                        &input,
                        rows,
                        k,
                        n,
                        Some(&bias),
                        plan,
                        &fused_scratch,
                        &mut actual,
                    )
                    .expect("fused projection");
                });
            });

            assert_eq!(
                observer.peak_active(),
                cap,
                "rows={rows}: peak active shards ({}) must equal bounded shard_limit={cap} in 12-thread pool",
                observer.peak_active()
            );
            assert_eq!(
                observer.shards_entered(),
                cap,
                "rows={rows}: exactly {cap} logical shards may enter"
            );
            assert!(
                observer.tiles_claimed() > cap,
                "rows={rows}: bounded shards must dynamically process multiple tiles ({} <= {cap})",
                observer.tiles_claimed()
            );
            for (idx, (&exp, &got)) in expected.iter().zip(&actual).enumerate() {
                assert_eq!(
                    exp.to_bits(),
                    got.to_bits(),
                    "rows={rows} idx={idx}: bit mismatch under bounded shard_limit={cap}"
                );
            }
        }
    }

    #[test]
    fn task_runtime_dispatch_respects_shard_limit_outside_rayon_pool() {
        // Verify production non-Rayon path uses `crate::task_runtime` while enforcing
        // `peak_active <= shard_limit` and executing every tile exactly once.
        assert!(
            rayon::current_thread_index().is_none(),
            "test must run outside an explicit Rayon pool"
        );
        let num_tiles = 16usize;
        let cap = 2usize;
        let observer = ShardObserver::new(15);
        let visited = std::sync::atomic::AtomicU32::new(0);
        let saw_task_runtime = std::sync::atomic::AtomicBool::new(false);
        with_shard_observer(&observer, || {
            run_bounded_tiles(cap, num_tiles, |tile_idx| {
                if crate::task_runtime::in_task() {
                    saw_task_runtime.store(true, std::sync::atomic::Ordering::Relaxed);
                }
                visited.fetch_or(1u32 << tile_idx, std::sync::atomic::Ordering::Relaxed);
            });
        });
        assert_eq!(visited.load(std::sync::atomic::Ordering::Relaxed), 0xFFFF);
        assert_eq!(observer.tiles_claimed(), num_tiles);
        assert!(
            observer.peak_active() <= cap,
            "peak active shards ({}) exceeded cap={cap}",
            observer.peak_active()
        );
        if crate::task_runtime::width() >= 2 {
            assert!(
                saw_task_runtime.load(std::sync::atomic::Ordering::Relaxed),
                "expected multi-thread task_runtime execution outside Rayon"
            );
        }
    }
}
