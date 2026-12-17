//! Governed persistent `rows8` repacking and AVX-512/AVX2/scalar kernels for
//! explicit `activation_arithmetic='q8_0'` (`Q8_0`, `Q5_0`, `Q4_0`).
//!
//! Interleaves 8 output rows per 32-element block into contiguous cache lines
//! (`288 B` for `Q8_0`, `192 B` = 3 cache lines for `Q5_0`, `160 B` for `Q4_0`)
//! with pre-widened `f32` scales and 4-byte-interleaved quants so AVX-512 VNNI
//! executes 512-bit `vpdpbusd` directly across all 8 output rows with zero
//! horizontal reductions and a single sequential hardware prefetch stream.
//!
//! Every block computes the exact same `i32` integer dot and the exact same
//! `f32` accumulation order as [`super::q8_0_row_dot_scalar`], so outputs are
//! bit-identical (0 ULP) to the scalar reference.
use super::super::block_quantized_matmul::BlockFormat;
use super::super::decoded_projection::ProjectionScratch;
#[cfg(target_arch = "x86_64")]
use super::rows8_common::{GEMM_ROWS4, GEMM_ROWS8};
use super::rows8_common::{f32_le as read_f32_le, parallel_repack_groups, u32_le as read_u32_le};
use super::{
    ACTIVATION_BYTES, DotFormat, QK, dispatch_row_major_columns, error, prepare_activations,
    q8_0_row_dot_scalar, q8_geometry,
};
use onnx_runtime_ep_api::Result;

pub(super) const ROWS8: usize = 8;

/// `scales: [f32; 8]` (32 B) + 4-byte-interleaved `(w ^ 0x80)` quants (256 B).
pub(super) const Q8_0_ROWS8_BYTES: usize = 32 + 256;
/// `scales: [f32; 8]` (32 B) + 4-byte-interleaved `ql` (128 B) +
/// 4-byte-aligned `qh_lo[4]` (16 B) + `qh_hi[4]` (16 B) = 192 B (3 cache lines).
pub(super) const Q5_0_ROWS8_BYTES: usize = 32 + 128 + 32;
/// `scales: [f32; 8]` (32 B) + 4-byte-interleaved `ql` (128 B) = 160 B.
pub(super) const Q4_0_ROWS8_BYTES: usize = 32 + 128;

#[inline]
pub(super) const fn group_block_bytes(format: DotFormat) -> usize {
    match format {
        DotFormat::Q8_0 => Q8_0_ROWS8_BYTES,
        DotFormat::Q5_0 => Q5_0_ROWS8_BYTES,
        DotFormat::Q4_0 => Q4_0_ROWS8_BYTES,
    }
}

/// Repacked byte count for `floor(N / 8) * 8` leading rows; `None` when `N < 8`
/// or `K == 0` or dimensions overflow.
pub(super) fn rows8_bytes(format: DotFormat, k: usize, n: usize) -> Option<usize> {
    if n < ROWS8 || k == 0 {
        return None;
    }
    (n / ROWS8)
        .checked_mul(k.div_ceil(QK))?
        .checked_mul(group_block_bytes(format))
}

#[inline]
fn repack_one_group(
    format: DotFormat,
    packed: &[u8],
    row_stride: usize,
    group_index: usize,
    group_out: &mut [u8],
) {
    let w_bytes = format.bytes();
    let g_bytes = group_block_bytes(format);
    for (block, out) in group_out.chunks_exact_mut(g_bytes).enumerate() {
        for lane in 0..ROWS8 {
            let row = group_index * ROWS8 + lane;
            let w = &packed[row * row_stride + block * w_bytes..][..w_bytes];
            let scale = half::f16::from_le_bytes([w[0], w[1]]).to_f32();
            out[4 * lane..4 * lane + 4].copy_from_slice(&scale.to_le_bytes());
        }
        match format {
            DotFormat::Q8_0 => {
                for t in 0..8 {
                    let dst_base = 32 + t * 32;
                    for lane in 0..ROWS8 {
                        let row = group_index * ROWS8 + lane;
                        let w = &packed[row * row_stride + block * w_bytes..][..w_bytes];
                        let src = &w[2 + 4 * t..2 + 4 * t + 4];
                        let dst = &mut out[dst_base + 4 * lane..dst_base + 4 * lane + 4];
                        dst[0] = src[0] ^ 0x80;
                        dst[1] = src[1] ^ 0x80;
                        dst[2] = src[2] ^ 0x80;
                        dst[3] = src[3] ^ 0x80;
                    }
                }
            }
            DotFormat::Q4_0 => {
                for t in 0..4 {
                    let dst_base = 32 + t * 32;
                    for lane in 0..ROWS8 {
                        let row = group_index * ROWS8 + lane;
                        let w = &packed[row * row_stride + block * w_bytes..][..w_bytes];
                        out[dst_base + 4 * lane..dst_base + 4 * lane + 4]
                            .copy_from_slice(&w[2 + 4 * t..2 + 4 * t + 4]);
                    }
                }
            }
            DotFormat::Q5_0 => {
                let mut qh_rows = [0u32; ROWS8];
                for (lane, slot) in qh_rows.iter_mut().enumerate() {
                    let row = group_index * ROWS8 + lane;
                    let w = &packed[row * row_stride + block * w_bytes..][..w_bytes];
                    *slot = u32::from_le_bytes([w[2], w[3], w[4], w[5]]);
                }
                for t in 0..4 {
                    let dst_base = 32 + t * 32;
                    let mut mask_lo = 0u32;
                    let mut mask_hi = 0u32;
                    for (lane, &qh) in qh_rows.iter().enumerate() {
                        let row = group_index * ROWS8 + lane;
                        let w = &packed[row * row_stride + block * w_bytes..][..w_bytes];
                        out[dst_base + 4 * lane..dst_base + 4 * lane + 4]
                            .copy_from_slice(&w[6 + 4 * t..6 + 4 * t + 4]);
                        let bits_lo = (qh >> (4 * t)) & 0x0f;
                        let bits_hi = (qh >> (16 + 4 * t)) & 0x0f;
                        mask_lo |= bits_lo << (4 * lane);
                        mask_hi |= bits_hi << (4 * lane);
                    }
                    out[160 + 4 * t..164 + 4 * t].copy_from_slice(&mask_lo.to_le_bytes());
                    out[176 + 4 * t..180 + 4 * t].copy_from_slice(&mask_hi.to_le_bytes());
                }
            }
        }
    }
}

/// One-time governed repack of `Q8_0`/`Q5_0`/`Q4_0` rows into 8-row interleaved
/// groups. Parallelized across groups when `N / 8 >= 16`.
pub(super) fn repack(
    format: DotFormat,
    packed: &[u8],
    k: usize,
    n: usize,
    target: &mut [u8],
) -> Result<()> {
    let blocks = k.div_ceil(QK);
    let row_stride = blocks.checked_mul(format.bytes());
    if row_stride.and_then(|s| s.checked_mul(n)) != Some(packed.len())
        || rows8_bytes(format, k, n) != Some(target.len())
    {
        return Err(error(format!(
            "q8_0 rows8 repack storage does not match {format:?} K={k}, N={n}: packed {} bytes, target {} bytes; supply the exact weight and rows8_bytes target",
            packed.len(),
            target.len()
        )));
    }
    if blocks == 0 {
        return Ok(());
    }
    let row_stride = blocks * format.bytes();
    let num_groups = n / ROWS8;
    let group_stride = blocks * group_block_bytes(format);
    parallel_repack_groups(
        target,
        group_stride,
        num_groups,
        |group_index, group_out| {
            repack_one_group(format, packed, row_stride, group_index, group_out);
        },
    );
    Ok(())
}

/// Scalar reference over one repacked `rows8` group, bit-identical to
/// [`q8_0_row_dot_scalar`] for every lane.
fn rows8_dot_scalar(format: DotFormat, group: &[u8], activations: &[u8]) -> [f32; ROWS8] {
    let g_bytes = group_block_bytes(format);
    let mut sums = [0.0f32; ROWS8];
    for (block, activation) in group
        .chunks_exact(g_bytes)
        .zip(activations.chunks_exact(ACTIVATION_BYTES))
    {
        let a_scale = half::f16::from_le_bytes([activation[0], activation[1]]).to_f32();
        let a = &activation[2..];
        let a_sum: i32 = a.iter().map(|&b| i32::from(b as i8)).sum();
        let mut dots = [0i32; ROWS8];
        match format {
            DotFormat::Q8_0 => {
                for t in 0..8 {
                    let base = 32 + t * 32;
                    for lane in 0..ROWS8 {
                        let q = &block[base + 4 * lane..base + 4 * lane + 4];
                        let mut s = 0i32;
                        for j in 0..4 {
                            s += i32::from(q[j]) * i32::from(a[4 * t + j] as i8);
                        }
                        dots[lane] += s;
                    }
                }
                for dot in &mut dots {
                    *dot -= a_sum << 7;
                }
            }
            DotFormat::Q4_0 => {
                for t in 0..4 {
                    let base = 32 + t * 32;
                    for lane in 0..ROWS8 {
                        let q = &block[base + 4 * lane..base + 4 * lane + 4];
                        let mut s = 0i32;
                        for j in 0..4 {
                            s += i32::from(q[j] & 0x0f) * i32::from(a[4 * t + j] as i8)
                                + i32::from(q[j] >> 4) * i32::from(a[16 + 4 * t + j] as i8);
                        }
                        dots[lane] += s;
                    }
                }
                for dot in &mut dots {
                    *dot -= a_sum << 3;
                }
            }
            DotFormat::Q5_0 => {
                for t in 0..4 {
                    let base = 32 + t * 32;
                    let mask_lo = read_u32_le(block, 160 + 4 * t);
                    let mask_hi = read_u32_le(block, 176 + 4 * t);
                    for lane in 0..ROWS8 {
                        let q = &block[base + 4 * lane..base + 4 * lane + 4];
                        let mut s = 0i32;
                        for j in 0..4 {
                            let bit_idx = 4 * lane + j;
                            let lo =
                                i32::from(q[j] & 0x0f) + (((mask_lo >> bit_idx) & 1) as i32 * 16);
                            let hi =
                                i32::from(q[j] >> 4) + (((mask_hi >> bit_idx) & 1) as i32 * 16);
                            s += lo * i32::from(a[4 * t + j] as i8)
                                + hi * i32::from(a[16 + 4 * t + j] as i8);
                        }
                        dots[lane] += s;
                    }
                }
                for dot in &mut dots {
                    *dot -= a_sum << 4;
                }
            }
        }
        for lane in 0..ROWS8 {
            let w_scale = read_f32_le(block, 4 * lane);
            sums[lane] += dots[lane] as f32 * (w_scale * a_scale);
        }
    }
    sums
}

/// Cold-path verification when any lane in `sums` is non-finite: re-evaluates
/// via `q8_0_row_dot_scalar` so non-finite weight scales produce the exact same
/// actionable error while finite-weight overflow preserves the exact result.
#[cold]
#[inline(never)]
fn verify_nonfinite_group(
    format: DotFormat,
    first_feature: usize,
    packed: &[u8],
    row_stride: usize,
    activations: &[u8],
) -> Result<[f32; ROWS8]> {
    let mut out = [0.0f32; ROWS8];
    for (lane, slot) in out.iter_mut().enumerate() {
        let feature = first_feature + lane;
        let w = &packed[feature * row_stride..(feature + 1) * row_stride];
        *slot = q8_0_row_dot_scalar(format, feature, w, activations)?;
    }
    Ok(out)
}

#[cfg(target_arch = "x86_64")]
mod simd;

#[inline]
fn eval_group_m1(
    format: DotFormat,
    first_feature: usize,
    packed: &[u8],
    row_stride: usize,
    group: &[u8],
    activation: &[u8],
) -> Result<[f32; ROWS8]> {
    let dots = {
        #[cfg(target_arch = "x86_64")]
        {
            if simd::has_avx512_vnni_f16c() {
                // SAFETY: runtime detected avx512f/bw/vl/vnni + avx2 + f16c.
                unsafe { simd::rows8_dot_vnni(format, group, activation) }
            } else if simd::has_avx_vnni_f16c() {
                // SAFETY: runtime detected avx2 + avxvnni + f16c.
                unsafe { simd::rows8_dot_avx_vnni(format, group, activation) }
            } else if simd::has_avx2_f16c() {
                // SAFETY: runtime detected avx2 + f16c.
                unsafe { simd::rows8_dot_avx2(format, group, activation) }
            } else {
                rows8_dot_scalar(format, group, activation)
            }
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            rows8_dot_scalar(format, group, activation)
        }
    };
    if dots.iter().all(|v| v.is_finite()) {
        Ok(dots)
    } else {
        verify_nonfinite_group(format, first_feature, packed, row_stride, activation)
    }
}

#[cfg(target_arch = "x86_64")]
#[inline]
fn eval_group_gemm<const M: usize>(
    format: DotFormat,
    first_feature: usize,
    packed: &[u8],
    row_stride: usize,
    group: &[u8],
    activations: [&[u8]; M],
    use_avx512: bool,
) -> Result<[[f32; ROWS8]; M]> {
    // SAFETY: caller verified `has_avx512_vnni_f16c()` when `use_avx512`, else `has_avx_vnni_f16c()`.
    let mut tile = if use_avx512 {
        unsafe { simd::rows8_gemm_vnni::<M>(format, group, activations) }
    } else {
        unsafe { simd::rows8_gemm_avx_vnni::<M>(format, group, activations) }
    };
    for r in 0..M {
        if !tile[r].iter().all(|v| v.is_finite()) {
            tile[r] =
                verify_nonfinite_group(format, first_feature, packed, row_stride, activations[r])?;
        }
    }
    Ok(tile)
}

/// Fused M=1 `gate` + `up` + `SiLU(gate) * up` over a contiguous column strip
/// when both banks use the same `q8_0` `DotFormat` with persistent `rows8`
/// repacks: computes `(gate[0..8], up[0..8])` together via `rows16_dot_vnni_precomp`
/// (precomputing activation scales/sums once per strip and sharing activation
/// loads across gate & up), then applies `silu(gate) * up` and writes directly
/// into `dst`.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
pub(super) fn try_swiglu_strip_m1_rows8(
    dot_gate: super::IntegerRowDot,
    dot_up: super::IntegerRowDot,
    packed_gate: &[u8],
    rows8_gate: &[u8],
    packed_up: &[u8],
    rows8_up: &[u8],
    row_bytes: usize,
    n_ff: usize,
    bias_gate: Option<&[f32]>,
    bias_up: Option<&[f32]>,
    activation: &[u8],
    activation_stride: usize,
    col_start: usize,
    col_len: usize,
    dst: *mut f32,
) -> Result<bool> {
    let (super::IntegerKind::Q8_0(fmt_g), super::IntegerKind::Q8_0(fmt_u)) =
        (dot_gate.kind, dot_up.kind)
    else {
        return Ok(false);
    };
    if std::mem::discriminant(&fmt_g) != std::mem::discriminant(&fmt_u)
        || !simd::has_avx512_vnni_f16c()
    {
        return Ok(false);
    }
    let blocks = activation_stride / ACTIVATION_BYTES;
    let group_stride = blocks * group_block_bytes(fmt_g);
    let grouped = n_ff / ROWS8 * ROWS8;
    let col_end = col_start + col_len;
    if blocks == 0
        || activation_stride != blocks * ACTIVATION_BYTES
        || !col_start.is_multiple_of(ROWS8)
        || !col_end.is_multiple_of(ROWS8)
        || col_end > grouped
        || (n_ff / ROWS8).checked_mul(group_stride) != Some(rows8_gate.len())
        || rows8_gate.len() != rows8_up.len()
    {
        return Ok(false);
    }
    let mut scale_stack = [0.0f32; 256];
    let mut bias_stack = [0i32; 256];
    let mut scale_heap = Vec::new();
    let mut bias_heap = Vec::new();
    let (a_scales, a_bias): (&mut [f32], &mut [i32]) = if blocks <= scale_stack.len() {
        (&mut scale_stack[..blocks], &mut bias_stack[..blocks])
    } else {
        scale_heap.resize(blocks, 0.0);
        bias_heap.resize(blocks, 0);
        (&mut scale_heap, &mut bias_heap)
    };
    // SAFETY: `has_avx512_vnni_f16c()` verified above.
    unsafe { simd::precompute_m1_activation(fmt_g, activation, a_scales, a_bias) };

    const BATCH: usize = 128;
    let mut gate_buf = [0.0f32; BATCH];
    let mut up_buf = [0.0f32; BATCH];
    let mut silu_buf = [0.0f32; BATCH];
    let mut chunk_start = col_start;
    while chunk_start < col_end {
        let chunk_len = (col_end - chunk_start).min(BATCH);
        let mut off = 0usize;
        while off < chunk_len {
            let feature = chunk_start + off;
            let g_idx = feature / ROWS8;
            let g_gate = &rows8_gate[g_idx * group_stride..][..group_stride];
            let g_up = &rows8_up[g_idx * group_stride..][..group_stride];
            // SAFETY: `has_avx512_vnni_f16c()` verified above.
            let (mut gate_vals, mut up_vals) = unsafe {
                simd::rows16_dot_vnni_precomp(fmt_g, g_gate, g_up, activation, a_scales, a_bias)
            };
            if !gate_vals.iter().all(|v| v.is_finite()) {
                gate_vals =
                    verify_nonfinite_group(fmt_g, feature, packed_gate, row_bytes, activation)?;
            }
            if !up_vals.iter().all(|v| v.is_finite()) {
                up_vals = verify_nonfinite_group(fmt_u, feature, packed_up, row_bytes, activation)?;
            }
            if let Some(bg) = bias_gate {
                for i in 0..ROWS8 {
                    gate_vals[i] += bg[feature + i];
                }
            }
            if let Some(bu) = bias_up {
                for i in 0..ROWS8 {
                    up_vals[i] += bu[feature + i];
                }
            }
            gate_buf[off..off + ROWS8].copy_from_slice(&gate_vals);
            up_buf[off..off + ROWS8].copy_from_slice(&up_vals);
            off += ROWS8;
        }
        crate::kernels::activations::silu_f32_chunk(
            &gate_buf[..chunk_len],
            &mut silu_buf[..chunk_len],
        );
        // SAFETY: caller owns disjoint columns `col_start..col_end` in `dst`.
        unsafe {
            let out = dst.add(chunk_start);
            for i in 0..chunk_len {
                out.add(i).write(silu_buf[i] * up_buf[i]);
            }
        }
        chunk_start += chunk_len;
    }
    Ok(true)
}

/// Evaluate `features` over `rows` quantized `q8_0` activations using a
/// governed `rows8` repack for aligned 8-row groups and `IntegerRowDot::strip`
/// for any leading/trailing tail features.
#[allow(clippy::too_many_arguments)]
pub(super) fn strip_rows8(
    dot: super::IntegerRowDot,
    format: DotFormat,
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
    let group_stride = blocks * group_block_bytes(format);
    if blocks == 0
        || activation_stride != blocks * ACTIVATION_BYTES
        || (n / ROWS8).checked_mul(group_stride) != Some(rows8.len())
        || features.end > n
    {
        return Err(error(format!(
            "q8_0 rows8 strip requires {}-byte repack for {format:?} N={n}, features {features:?}; got {} repacked bytes with activation stride {activation_stride}",
            (n / ROWS8).saturating_mul(group_stride),
            rows8.len()
        )));
    }
    let grouped = n / ROWS8 * ROWS8;
    let activation =
        |row: usize| &activations[row * activation_stride..(row + 1) * activation_stride];
    #[cfg(target_arch = "x86_64")]
    let use_gemm = simd::has_avx512_vnni_f16c();
    #[cfg(target_arch = "x86_64")]
    let use_avx_vnni = !use_gemm && simd::has_avx_vnni_f16c();

    #[cfg(target_arch = "x86_64")]
    if rows == 1 && use_gemm {
        let act = activation(0);
        let mut scale_stack = [0.0f32; 256];
        let mut bias_stack = [0i32; 256];
        let mut scale_heap = Vec::new();
        let mut bias_heap = Vec::new();
        let (a_scales, a_bias): (&mut [f32], &mut [i32]) = if blocks <= scale_stack.len() {
            (&mut scale_stack[..blocks], &mut bias_stack[..blocks])
        } else {
            scale_heap.resize(blocks, 0.0);
            bias_heap.resize(blocks, 0);
            (&mut scale_heap, &mut bias_heap)
        };
        // SAFETY: `use_gemm` verified avx512f/bw/vl/vnni + avx2 + f16c.
        unsafe { simd::precompute_m1_activation(format, act, a_scales, a_bias) };

        let mut feature = features.start;
        while feature < features.end {
            if feature.is_multiple_of(ROWS8) && feature + 2 * ROWS8 <= features.end.min(grouped) {
                let g0 = &rows8[feature / ROWS8 * group_stride..][..group_stride];
                let g1 = &rows8[(feature / ROWS8 + 1) * group_stride..][..group_stride];
                // SAFETY: `use_gemm` verified avx512f/bw/vl/vnni + avx2 + f16c.
                let (mut d0, mut d1) =
                    unsafe { simd::rows16_dot_vnni_precomp(format, g0, g1, act, a_scales, a_bias) };
                if !d0.iter().all(|v| v.is_finite()) {
                    d0 = verify_nonfinite_group(format, feature, packed, row_bytes, act)?;
                }
                if !d1.iter().all(|v| v.is_finite()) {
                    d1 = verify_nonfinite_group(format, feature + ROWS8, packed, row_bytes, act)?;
                }
                for (lane, val) in d0.into_iter().enumerate() {
                    emit(0, feature + lane, val);
                }
                for (lane, val) in d1.into_iter().enumerate() {
                    emit(0, feature + ROWS8 + lane, val);
                }
                feature += 2 * ROWS8;
                continue;
            }
            if feature.is_multiple_of(ROWS8) && feature + ROWS8 <= features.end.min(grouped) {
                let group = &rows8[feature / ROWS8 * group_stride..][..group_stride];
                // SAFETY: `use_gemm` verified avx512f/bw/vl/vnni + avx2 + f16c.
                let mut d0 =
                    unsafe { simd::rows8_dot_vnni_precomp(format, group, act, a_scales, a_bias) };
                if !d0.iter().all(|v| v.is_finite()) {
                    d0 = verify_nonfinite_group(format, feature, packed, row_bytes, act)?;
                }
                for (lane, val) in d0.into_iter().enumerate() {
                    emit(0, feature + lane, val);
                }
                feature += ROWS8;
                continue;
            }
            let stop = features.end.min((feature / ROWS8 + 1) * ROWS8);
            dot.strip(
                packed,
                row_bytes,
                act,
                activation_stride,
                1,
                feature..stop,
                &mut emit,
            )?;
            feature = stop;
        }
        return Ok(());
    }

    const ROW_TILE: usize = 64;
    for row_start in (0..rows).step_by(ROW_TILE) {
        let row_end = (row_start + ROW_TILE).min(rows);
        let mut feature = features.start;
        while feature < features.end {
            if feature.is_multiple_of(ROWS8) && feature + ROWS8 <= features.end.min(grouped) {
                let group = &rows8[feature / ROWS8 * group_stride..][..group_stride];
                #[cfg(target_arch = "x86_64")]
                let mut row = row_start;
                #[cfg(not(target_arch = "x86_64"))]
                let row = row_start;
                #[cfg(target_arch = "x86_64")]
                if use_gemm {
                    while row + GEMM_ROWS8 <= row_end {
                        let a8 = std::array::from_fn(|offset| activation(row + offset));
                        let tile = eval_group_gemm::<GEMM_ROWS8>(
                            format, feature, packed, row_bytes, group, a8, true,
                        )?;
                        for (offset, row_dots) in tile.into_iter().enumerate() {
                            for (lane, val) in row_dots.into_iter().enumerate() {
                                emit(row + offset, feature + lane, val);
                            }
                        }
                        row += GEMM_ROWS8;
                    }
                    while row + GEMM_ROWS4 <= row_end {
                        let a4 = std::array::from_fn(|offset| activation(row + offset));
                        let tile = eval_group_gemm::<GEMM_ROWS4>(
                            format, feature, packed, row_bytes, group, a4, true,
                        )?;
                        for (offset, row_dots) in tile.into_iter().enumerate() {
                            for (lane, val) in row_dots.into_iter().enumerate() {
                                emit(row + offset, feature + lane, val);
                            }
                        }
                        row += GEMM_ROWS4;
                    }
                } else if use_avx_vnni {
                    while row + GEMM_ROWS4 <= row_end {
                        let a4 = std::array::from_fn(|offset| activation(row + offset));
                        let tile = eval_group_gemm::<GEMM_ROWS4>(
                            format, feature, packed, row_bytes, group, a4, false,
                        )?;
                        for (offset, row_dots) in tile.into_iter().enumerate() {
                            for (lane, val) in row_dots.into_iter().enumerate() {
                                emit(row + offset, feature + lane, val);
                            }
                        }
                        row += GEMM_ROWS4;
                    }
                }
                for r in row..row_end {
                    let dots =
                        eval_group_m1(format, feature, packed, row_bytes, group, activation(r))?;
                    for (lane, val) in dots.into_iter().enumerate() {
                        emit(r, feature + lane, val);
                    }
                }
                feature += ROWS8;
                continue;
            }
            let stop = features.end.min((feature / ROWS8 + 1) * ROWS8);
            let sub_acts = &activations[row_start * activation_stride..row_end * activation_stride];
            dot.strip(
                packed,
                row_bytes,
                sub_acts,
                activation_stride,
                row_end - row_start,
                feature..stop,
                |r, f, v| emit(row_start + r, f, v),
            )?;
            feature = stop;
        }
    }
    Ok(())
}

/// Standalone `BlockQuantizedMatMul` `q8_0` projection using a persistent
/// governed `rows8` repack.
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
    let dot_fmt = DotFormat::from_format(format)?;
    let blocks = k.div_ceil(QK);
    let stride = blocks
        .checked_mul(dot_fmt.bytes())
        .ok_or_else(|| error("q8_0 packed weight row byte count overflows; reduce K"))?;
    if rows.checked_mul(k) != Some(input.len())
        || n.checked_mul(stride) != Some(packed.len())
        || rows.checked_mul(n) != Some(output.len())
        || bias.is_some_and(|b| b.len() != n)
        || rows8_bytes(dot_fmt, k, n) != Some(rows8.len())
    {
        return Err(error(format!(
            "q8_0 rows8 projection storage does not match rows={rows}, K={k}, N={n}; supply exact activation, packed weight, rows8 repack, output and bias lengths"
        )));
    }
    let (_, activation_bytes) = q8_geometry(rows, k, n)?;
    let (_, activation_storage) = scratch.split_initialized_bytes(0, activation_bytes)?;
    if output.is_empty() {
        return Ok(());
    }
    let activations = prepare_activations(input, rows, k, activation_storage)?;
    let activation_stride = blocks * ACTIVATION_BYTES;
    let dot = super::IntegerRowDot {
        kind: super::IntegerKind::Q8_0(dot_fmt),
    };
    dispatch_row_major_columns(output, rows, n, &|first, count, out_ptr| {
        strip_rows8(
            dot,
            dot_fmt,
            packed,
            rows8,
            stride,
            n,
            activations,
            activation_stride,
            rows,
            first..first + count,
            |row, feature, val| {
                let b = bias.map_or(0., |b| b[feature]);
                // SAFETY: disjoint columns `first..first+count` across `0..rows`.
                unsafe {
                    *out_ptr.add(row * n + feature) = val + b;
                }
            },
        )
    })?;
    onnx_runtime_ep_api::record_kernel_variant!(
        "packed_projection.q8_0.rows8",
        "grouped Q8 activation integer dots over persistent rows8 repack: format={dot_fmt:?}, rows={rows}, K={k}, N={n}"
    );
    Ok(())
}

#[cfg(test)]
mod tests;
