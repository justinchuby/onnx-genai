//! x86_64 AVX-512+FMA+F16C split-KV flash-decoding and GQA prefill kernels.
use super::avx512::{
    axpy_f32_f16_avx512, axpy4_f32_f16_avx512, dot_f32_f16_scaled_avx512,
    dot4_f32_f16_scaled_avx512, exp_sub_max_sum_avx512,
};
use super::{SoftmaxExp, StorageTensors, dispatch_parallel_tasks, softmax_in_place};
use crate::kernels::sdpa::{AttnBias, ScaleMode, SdpaConfig};
use onnx_runtime_ep_api::WorkspaceView;

/// One Split-KV Flash-Decoding task: runs with `avx512f,avx2,fma,f16c` enabled
/// so per-key `dot4`/`axpy4`/`exp_sub_max_sum_avx512` inline completely with
/// zero `vzeroupper` transitions and zero per-task heap allocations up to
/// `sub_span <= 2048`.
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_f16_decode_split_kv_task_avx512(
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    bounds: &[(usize, usize)],
    splits: usize,
    task: usize,
    task_buf: &mut [f32],
) {
    let [_, kv_heads, kv_seq, head_size] = t.k.shape();
    let v_head_size = t.v.shape()[3];
    let group = t.num_heads / kv_heads;
    let stride_head = v_head_size + 2;
    let (post_scale, operand_scale) = match cfg.scale {
        ScaleMode::PostDot(scale) => (scale, 1.0f32),
        ScaleMode::SplitSqrt(scale) => (1.0f32, scale.sqrt()),
    };
    let has_bias = !bias.is_identity();
    let has_softcap = cfg.softcap.is_some();
    let simple_score = !has_bias && !has_softcap && !cfg.causal && post_scale == 1.0;

    let kv_idx = task / splits;
    let split = task % splits;
    let batch = kv_idx / kv_heads;
    let kv_head = kv_idx % kv_heads;
    let (g_lo, g_hi) = if bounds.is_empty() {
        (0, kv_seq)
    } else {
        bounds[batch]
    };
    let span = g_hi.saturating_sub(g_lo);
    let lo = g_lo + split * span / splits;
    let hi = g_lo + (split + 1) * span / splits;
    let sub_span = hi.saturating_sub(lo);

    for g in 0..group {
        task_buf[g * stride_head] = f32::NEG_INFINITY;
        task_buf[g * stride_head + 1] = 0.0;
    }
    if sub_span == 0 {
        return;
    }

    let mut q_buf = [0.0f32; 4 * 256];
    let mut scores_heap = Vec::new();

    let mut g = 0usize;
    while g + 4 <= group {
        let heads = [
            kv_head * group + g,
            kv_head * group + g + 1,
            kv_head * group + g + 2,
            kv_head * group + g + 3,
        ];
        for i in 0..4 {
            let q_off = (batch * t.num_heads + heads[i]) * head_size;
            let dst = &mut q_buf[i * head_size..(i + 1) * head_size];
            for col in 0..head_size {
                dst[col] = t.q[q_off + col] * operand_scale;
            }
        }
        let q0 = &q_buf[0..head_size];
        let q1 = &q_buf[head_size..2 * head_size];
        let q2 = &q_buf[2 * head_size..3 * head_size];
        let q3 = &q_buf[3 * head_size..4 * head_size];

        // Tiled BK=64 register-resident online Flash-Decoding fast path for
        // `v_head_size == 128`: zero 32 KB stack zero-fill, zero per-key O
        // stores (all 4 heads × 64 cols = 16 ZMMs stay in registers across
        // each 64-key tile), with exact two-pass fallback on any non-finite V.
        if v_head_size == 128 {
            use std::arch::x86_64::*;
            const BK: usize = 64;
            let mut m_vec = [f32::NEG_INFINITY; 4];
            let mut l_vec = [0.0f32; 4];
            let mut o_acc = [[0.0f32; 128]; 4];
            let mut s_tile = [[0.0f32; BK]; 4];
            let mut fell_back = false;
            let mut k_start = lo;
            while k_start < hi {
                let tk = (hi - k_start).min(BK);
                if simple_score {
                    for ki in 0..tk {
                        let k_f16 =
                            t.k.f16_row(batch, kv_head, k_start + ki)
                                .expect("f16 K cache");
                        let dots = unsafe {
                            dot4_f32_f16_scaled_avx512(q0, q1, q2, q3, k_f16, operand_scale)
                        };
                        s_tile[0][ki] = dots[0];
                        s_tile[1][ki] = dots[1];
                        s_tile[2][ki] = dots[2];
                        s_tile[3][ki] = dots[3];
                    }
                } else {
                    for ki in 0..tk {
                        let key = k_start + ki;
                        let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                        let dots = unsafe {
                            dot4_f32_f16_scaled_avx512(q0, q1, q2, q3, k_f16, operand_scale)
                        };
                        for (i, row_s) in s_tile.iter_mut().enumerate() {
                            let mut score = dots[i] * post_scale;
                            if let Some(softcap) = cfg.softcap {
                                score = softcap * (score / softcap).tanh();
                            }
                            if has_bias {
                                score += bias.at(batch, heads[i], 0, key);
                            }
                            if cfg.causal && key > cfg.past_seq {
                                score = cfg.causal_fill;
                            }
                            row_s[ki] = score;
                        }
                    }
                }
                let mut any_nonzero = false;
                for i in 0..4 {
                    let row_s = &mut s_tile[i][..tk];
                    let mut tile_max = f32::NEG_INFINITY;
                    for &v in row_s.iter() {
                        if v.is_nan() {
                            tile_max = f32::NAN;
                            break;
                        }
                        if v > tile_max {
                            tile_max = v;
                        }
                    }
                    if tile_max == f32::NEG_INFINITY {
                        row_s.fill(0.0);
                        continue;
                    }
                    if !tile_max.is_finite() {
                        // Route non-finite scores (+Inf/NaN) through the exact
                        // two-pass fallback so score semantics stay identical
                        // whether or not another key in the tile has non-finite V.
                        fell_back = true;
                        break;
                    }
                    if m_vec[i].is_nan() {
                        row_s.fill(0.0);
                        continue;
                    }
                    let m_prev = m_vec[i];
                    let m_new = m_prev.max(tile_max);
                    if m_prev.is_finite() && m_new > m_prev {
                        let alpha = (m_prev - m_new).exp();
                        l_vec[i] *= alpha;
                        let va = _mm512_set1_ps(alpha);
                        for c in 0..8 {
                            unsafe {
                                let ptr = o_acc[i].as_mut_ptr().add(c * 16);
                                _mm512_storeu_ps(ptr, _mm512_mul_ps(_mm512_loadu_ps(ptr), va));
                            }
                        }
                    }
                    let tile_sum = unsafe { exp_sub_max_sum_avx512(row_s, m_new) };
                    m_vec[i] = m_new;
                    l_vec[i] += tile_sum;
                    if tile_sum != 0.0 {
                        any_nonzero = true;
                    }
                }
                if fell_back {
                    break;
                }
                if any_nonzero {
                    let mut bad = _mm512_setzero_ps();
                    for half in 0..2 {
                        let col_off = half * 64;
                        unsafe {
                            let mut r0 = [
                                _mm512_loadu_ps(o_acc[0].as_ptr().add(col_off)),
                                _mm512_loadu_ps(o_acc[0].as_ptr().add(col_off + 16)),
                                _mm512_loadu_ps(o_acc[0].as_ptr().add(col_off + 32)),
                                _mm512_loadu_ps(o_acc[0].as_ptr().add(col_off + 48)),
                            ];
                            let mut r1 = [
                                _mm512_loadu_ps(o_acc[1].as_ptr().add(col_off)),
                                _mm512_loadu_ps(o_acc[1].as_ptr().add(col_off + 16)),
                                _mm512_loadu_ps(o_acc[1].as_ptr().add(col_off + 32)),
                                _mm512_loadu_ps(o_acc[1].as_ptr().add(col_off + 48)),
                            ];
                            let mut r2 = [
                                _mm512_loadu_ps(o_acc[2].as_ptr().add(col_off)),
                                _mm512_loadu_ps(o_acc[2].as_ptr().add(col_off + 16)),
                                _mm512_loadu_ps(o_acc[2].as_ptr().add(col_off + 32)),
                                _mm512_loadu_ps(o_acc[2].as_ptr().add(col_off + 48)),
                            ];
                            let mut r3 = [
                                _mm512_loadu_ps(o_acc[3].as_ptr().add(col_off)),
                                _mm512_loadu_ps(o_acc[3].as_ptr().add(col_off + 16)),
                                _mm512_loadu_ps(o_acc[3].as_ptr().add(col_off + 32)),
                                _mm512_loadu_ps(o_acc[3].as_ptr().add(col_off + 48)),
                            ];
                            for ki in 0..tk {
                                let p0 = s_tile[0][ki];
                                let p1 = s_tile[1][ki];
                                let p2 = s_tile[2][ki];
                                let p3 = s_tile[3][ki];
                                if p0 == 0.0 && p1 == 0.0 && p2 == 0.0 && p3 == 0.0 {
                                    continue;
                                }
                                let vp0 = _mm512_set1_ps(p0);
                                let vp1 = _mm512_set1_ps(p1);
                                let vp2 = _mm512_set1_ps(p2);
                                let vp3 = _mm512_set1_ps(p3);
                                let v_f16 =
                                    t.v.f16_row(batch, kv_head, k_start + ki)
                                        .expect("f16 V cache");
                                let v_ptr = v_f16.as_ptr().add(col_off);
                                for c in 0..4 {
                                    let vv = _mm512_cvtph_ps(_mm256_loadu_si256(
                                        v_ptr.add(c * 16).cast(),
                                    ));
                                    bad = _mm512_add_ps(bad, _mm512_sub_ps(vv, vv));
                                    r0[c] = _mm512_fmadd_ps(vp0, vv, r0[c]);
                                    r1[c] = _mm512_fmadd_ps(vp1, vv, r1[c]);
                                    r2[c] = _mm512_fmadd_ps(vp2, vv, r2[c]);
                                    r3[c] = _mm512_fmadd_ps(vp3, vv, r3[c]);
                                }
                            }
                            for c in 0..4 {
                                _mm512_storeu_ps(
                                    o_acc[0].as_mut_ptr().add(col_off + c * 16),
                                    r0[c],
                                );
                                _mm512_storeu_ps(
                                    o_acc[1].as_mut_ptr().add(col_off + c * 16),
                                    r1[c],
                                );
                                _mm512_storeu_ps(
                                    o_acc[2].as_mut_ptr().add(col_off + c * 16),
                                    r2[c],
                                );
                                _mm512_storeu_ps(
                                    o_acc[3].as_mut_ptr().add(col_off + c * 16),
                                    r3[c],
                                );
                            }
                        }
                    }
                    if _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(bad, bad) != 0 {
                        fell_back = true;
                        break;
                    }
                }
                k_start += tk;
            }
            if !fell_back {
                for i in 0..4 {
                    let dst = &mut task_buf[(g + i) * stride_head..(g + i + 1) * stride_head];
                    dst[0] = m_vec[i];
                    dst[1] = l_vec[i];
                    dst[2..2 + 128].copy_from_slice(&o_acc[i]);
                }
                g += 4;
                continue;
            }
            // Reset partial output buffer before running exact two-pass fallback.
            for i in 0..4 {
                let dst = &mut task_buf[(g + i) * stride_head..(g + i + 1) * stride_head];
                dst[0] = f32::NEG_INFINITY;
                dst[1] = 0.0;
                dst[2..2 + 128].fill(0.0);
            }
        }

        if scores_heap.len() < 4 * sub_span {
            scores_heap.resize(4 * sub_span, 0.0);
        }
        let scores = &mut scores_heap[..4 * sub_span];
        let (s0, rest) = scores.split_at_mut(sub_span);
        let (s1, rest) = rest.split_at_mut(sub_span);
        let (s2, s3) = rest.split_at_mut(sub_span);
        if simple_score {
            for key in lo..hi {
                let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                let dots =
                    unsafe { dot4_f32_f16_scaled_avx512(q0, q1, q2, q3, k_f16, operand_scale) };
                let idx = key - lo;
                s0[idx] = dots[0];
                s1[idx] = dots[1];
                s2[idx] = dots[2];
                s3[idx] = dots[3];
            }
        } else {
            for key in lo..hi {
                let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                let dots =
                    unsafe { dot4_f32_f16_scaled_avx512(q0, q1, q2, q3, k_f16, operand_scale) };
                let idx = key - lo;
                let rows_s = [&mut *s0, &mut *s1, &mut *s2, &mut *s3];
                for i in 0..4 {
                    let mut score = dots[i] * post_scale;
                    if let Some(softcap) = cfg.softcap {
                        score = softcap * (score / softcap).tanh();
                    }
                    if has_bias {
                        score += bias.at(batch, heads[i], 0, key);
                    }
                    if cfg.causal && key > cfg.past_seq {
                        score = cfg.causal_fill;
                    }
                    rows_s[i][idx] = score;
                }
            }
        }
        let score_rows = [&mut *s0, &mut *s1, &mut *s2, &mut *s3];
        for i in 0..4 {
            let mut m = f32::NEG_INFINITY;
            for &v in score_rows[i].iter() {
                if v.is_nan() {
                    m = f32::NAN;
                    break;
                }
                if v > m {
                    m = v;
                }
            }
            let sum = if m.is_finite() {
                unsafe { exp_sub_max_sum_avx512(score_rows[i], m) }
            } else {
                score_rows[i].fill(0.0);
                0.0
            };
            task_buf[(g + i) * stride_head] = m;
            task_buf[(g + i) * stride_head + 1] = sum;
        }
        let (b0, rest) = task_buf[g * stride_head..].split_at_mut(stride_head);
        let (b1, rest) = rest.split_at_mut(stride_head);
        let (b2, b3) = rest.split_at_mut(stride_head);
        let o0 = &mut b0[2..2 + v_head_size];
        let o1 = &mut b1[2..2 + v_head_size];
        let o2 = &mut b2[2..2 + v_head_size];
        let o3 = &mut b3[2..2 + v_head_size];
        for key in lo..hi {
            let idx = key - lo;
            let p = [s0[idx], s1[idx], s2[idx], s3[idx]];
            if p[0] != 0.0 && p[1] != 0.0 && p[2] != 0.0 && p[3] != 0.0 {
                let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                unsafe { axpy4_f32_f16_avx512(o0, o1, o2, o3, p, v_f16) };
            } else if p[0] != 0.0 || p[1] != 0.0 || p[2] != 0.0 || p[3] != 0.0 {
                let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                if p[0] != 0.0 {
                    unsafe { axpy_f32_f16_avx512(o0, p[0], v_f16) };
                }
                if p[1] != 0.0 {
                    unsafe { axpy_f32_f16_avx512(o1, p[1], v_f16) };
                }
                if p[2] != 0.0 {
                    unsafe { axpy_f32_f16_avx512(o2, p[2], v_f16) };
                }
                if p[3] != 0.0 {
                    unsafe { axpy_f32_f16_avx512(o3, p[3], v_f16) };
                }
            }
        }
        g += 4;
    }
    while g < group {
        let head = kv_head * group + g;
        let q_off = (batch * t.num_heads + head) * head_size;
        for col in 0..head_size {
            q_buf[col] = t.q[q_off + col] * operand_scale;
        }
        let q_row = &q_buf[..head_size];
        if scores_heap.len() < sub_span {
            scores_heap.resize(sub_span, 0.0);
        }
        let s0 = &mut scores_heap[..sub_span];
        let mut m = f32::NEG_INFINITY;
        for key in lo..hi {
            let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
            let mut score =
                unsafe { dot_f32_f16_scaled_avx512(q_row, k_f16, operand_scale) } * post_scale;
            if let Some(softcap) = cfg.softcap {
                score = softcap * (score / softcap).tanh();
            }
            if has_bias {
                score += bias.at(batch, head, 0, key);
            }
            if cfg.causal && key > cfg.past_seq {
                score = cfg.causal_fill;
            }
            s0[key - lo] = score;
            if score.is_nan() {
                m = f32::NAN;
            } else if !m.is_nan() && score > m {
                m = score;
            }
        }
        let sum = if m.is_finite() {
            unsafe { exp_sub_max_sum_avx512(s0, m) }
        } else {
            s0.fill(0.0);
            0.0
        };
        let dst = &mut task_buf[g * stride_head..(g + 1) * stride_head];
        dst[0] = m;
        dst[1] = sum;
        let o = &mut dst[2..2 + v_head_size];
        for key in lo..hi {
            let p = s0[key - lo];
            if p != 0.0 {
                let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                unsafe { axpy_f32_f16_avx512(o, p, v_f16) };
            }
        }
        g += 1;
    }
}

#[target_feature(enable = "avx512f,avx2,fma,f16c")]
pub(super) unsafe fn run_f16_decode_split_kv_avx512(
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    output: &mut [f32],
    bounds: &[(usize, usize)],
    splits: usize,
) {
    let [batch_size, kv_heads, _, _] = t.k.shape();
    let v_head_size = t.v.shape()[3];
    let group = t.num_heads / kv_heads;
    let total_kv_heads = batch_size * kv_heads;
    let total_tasks = total_kv_heads * splits;

    // Per-task partial outputs: `group` heads × (`max`, `sum`, `out[v_head_size]`).
    let stride_head = v_head_size + 2;
    let stride_task = group * stride_head;
    let mut partials_stack = [0.0f32; 16 * 4 * 130];
    let mut partials_heap = Vec::new();
    let partials: &mut [f32] = if total_tasks * stride_task <= partials_stack.len() {
        &mut partials_stack[..total_tasks * stride_task]
    } else {
        partials_heap.resize(total_tasks * stride_task, 0.0);
        &mut partials_heap
    };
    let partials_base = partials.as_mut_ptr() as usize;

    let body = |task: usize| {
        // SAFETY: each `task` owns its disjoint `stride_task` slice of `partials`,
        // and runtime verified `avx512f,avx2,fma,f16c`.
        unsafe {
            let task_buf = std::slice::from_raw_parts_mut(
                (partials_base as *mut f32).add(task * stride_task),
                stride_task,
            );
            run_f16_decode_split_kv_task_avx512(t, cfg, bias, bounds, splits, task, task_buf);
        }
    };

    dispatch_parallel_tasks(total_tasks, body);

    // Merge split-KV partials into `output`.
    output.fill(0.0);
    for kv_idx in 0..total_kv_heads {
        let batch = kv_idx / kv_heads;
        let kv_head = kv_idx % kv_heads;
        for g in 0..group {
            let head = kv_head * group + g;
            let out_row = &mut output[(batch * t.num_heads + head) * v_head_size..][..v_head_size];
            let mut m_all = f32::NEG_INFINITY;
            for split in 0..splits {
                let m = partials[(kv_idx * splits + split) * stride_task + g * stride_head];
                if m.is_nan() {
                    m_all = f32::NAN;
                    break;
                }
                if m > m_all {
                    m_all = m;
                }
            }
            if m_all.is_nan() || m_all == f32::INFINITY {
                out_row.fill(f32::NAN);
                continue;
            }
            if !m_all.is_finite() {
                continue;
            }
            let mut denom = 0.0f32;
            let mut factors = [0.0f32; 8];
            for (split, factor) in factors.iter_mut().enumerate().take(splits) {
                let off = (kv_idx * splits + split) * stride_task + g * stride_head;
                let m = partials[off];
                let s = partials[off + 1];
                if m.is_finite() && s > 0.0 {
                    let f = (m - m_all).exp();
                    *factor = f;
                    denom += s * f;
                }
            }
            if denom == 0.0 || !denom.is_finite() {
                continue;
            }
            let inv_denom = 1.0 / denom;
            for (split, &factor) in factors.iter().enumerate().take(splits) {
                let scale = factor * inv_denom;
                if scale == 0.0 {
                    continue;
                }
                let off = (kv_idx * splits + split) * stride_task + g * stride_head + 2;
                let src = &partials[off..off + v_head_size];
                for j in 0..v_head_size {
                    out_row[j] += scale * src[j];
                }
            }
        }
    }
}

/// Worker-local scratch view for [`run_f16_gqa_prefill_outer_avx512`], carved
/// directly from the executor's governed `WorkspaceView` (no per-thread
/// retained buffers and no per-worker heap allocations).
struct GqaOuterScratch<'a> {
    q_tile: &'a mut [f32],
    o_tile: &'a mut [f32],
    k_tmp: &'a mut [f32],
    k_t: &'a mut [f32],
    v_f32: &'a mut [f32],
    s_tile: &'a mut [f32],
}

impl<'a> GqaOuterScratch<'a> {
    const fn slot_floats(max_bq: usize) -> usize {
        // q_tile + o_tile + k_tmp + k_t + v_f32 + s_tile
        max_bq * 128 + max_bq * 128 + 64 * 128 + 4 * 128 * 16 + 64 * 128 + max_bq * 64
    }

    fn from_slot(slot: &'a mut [f32], max_bq: usize) -> Self {
        let (q_tile, rest) = slot.split_at_mut(max_bq * 128);
        let (o_tile, rest) = rest.split_at_mut(max_bq * 128);
        let (k_tmp, rest) = rest.split_at_mut(64 * 128);
        let (k_t, rest) = rest.split_at_mut(4 * 128 * 16);
        let (v_f32, rest) = rest.split_at_mut(64 * 128);
        let (s_tile, _) = rest.split_at_mut(max_bq * 64);
        Self {
            q_tile,
            o_tile,
            k_tmp,
            k_t,
            v_f32,
            s_tile,
        }
    }
}

/// Process one `(batch, kv_head, q_start..q_end)` GQA prefill tile across all
/// `group` query heads (`head_size == 128, v_head_size == 128`) using
/// transpose-packed `8×16` outer-product AVX-512 `QK^T` (zero horizontal
/// reductions) and `4×64` register-resident `PV`.
///
/// Falls back to exact two-pass softmax + `if p != 0.0` isolation for this
/// tile if any V element in any active K/V block is non-finite.
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_f16_gqa_prefill_tile_avx512(
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    bounds: &[(usize, usize)],
    output_base: *mut f32,
    batch: usize,
    kv_head: usize,
    q_start: usize,
    nq: usize,
    scratch: &mut GqaOuterScratch<'_>,
) {
    use std::arch::x86_64::*;
    const BK: usize = 64;
    const D: usize = 128;

    let [_, kv_heads, kv_seq, _] = t.k.shape();
    let group = t.num_heads / kv_heads;
    let bq = group * nq;
    let (post_scale, operand_scale) = match cfg.scale {
        ScaleMode::PostDot(scale) => (scale, 1.0f32),
        ScaleMode::SplitSqrt(scale) => (1.0f32, scale.sqrt()),
    };
    let has_bias = !bias.is_identity();
    let has_softcap = cfg.softcap.is_some();
    let simple_score = !has_bias && !has_softcap && !cfg.causal && post_scale == 1.0;

    let mut q_bounds = [(0usize, 0usize); 8];
    let mut b_lo = kv_seq;
    let mut b_hi = 0usize;
    for (qi, slot) in q_bounds.iter_mut().enumerate().take(nq) {
        let query = q_start + qi;
        let (lo, hi) = if bounds.is_empty() {
            (0, kv_seq)
        } else {
            bounds[batch * t.q_seq + query]
        };
        *slot = (lo, hi);
        if lo < hi {
            b_lo = b_lo.min(lo);
            b_hi = b_hi.max(hi);
        }
    }
    if b_lo >= b_hi {
        for g in 0..group {
            let head = kv_head * group + g;
            for qi in 0..nq {
                let base = t.y_row_offset(batch, head, q_start + qi, D);
                // SAFETY: this tile owns `(batch, head, q_start + qi)` exclusively.
                unsafe {
                    std::slice::from_raw_parts_mut(output_base.add(base), D).fill(0.0);
                }
            }
        }
        return;
    }

    // Pack `Q[bq, 128]` ordered as `(g in 0..group, qi in 0..nq)` so each head's
    // `nq` queries are contiguous and scaled by `operand_scale`.
    let vscale = _mm512_set1_ps(operand_scale);
    for g in 0..group {
        let head = kv_head * group + g;
        for qi in 0..nq {
            let q_off = t.q_row_offset(batch, head, q_start + qi, D);
            let dst = unsafe { scratch.q_tile.as_mut_ptr().add((g * nq + qi) * D) };
            let src = unsafe { t.q.as_ptr().add(q_off) };
            for d in (0..D).step_by(16) {
                unsafe {
                    _mm512_storeu_ps(
                        dst.add(d),
                        _mm512_mul_ps(_mm512_loadu_ps(src.add(d)), vscale),
                    );
                }
            }
        }
    }

    scratch.o_tile[..bq * D].fill(0.0);
    let mut m_vec = [f32::NEG_INFINITY; 64];
    let mut l_vec = [0.0f32; 64];
    let mut fell_back = false;

    let mut k_start = b_lo;
    while k_start < b_hi {
        let tk = (b_hi - k_start).min(BK);
        let n_panels = tk.div_ceil(16);

        // 1) Widen F16 K tile once for all `bq` queries across all `group` heads.
        for ki in 0..tk {
            let k_f16 =
                t.k.f16_row(batch, kv_head, k_start + ki)
                    .expect("f16 K cache");
            let dst = unsafe { scratch.k_tmp.as_mut_ptr().add(ki * D) };
            for d in (0..D).step_by(16) {
                unsafe {
                    let kv = _mm512_mul_ps(
                        _mm512_cvtph_ps(_mm256_loadu_si256(k_f16.as_ptr().add(d).cast())),
                        vscale,
                    );
                    _mm512_storeu_ps(dst.add(d), kv);
                }
            }
        }
        // Zero-pad any partial final 16-key panel so outer-product FMAs never read stale values.
        let padded_tk = n_panels * 16;
        if tk < padded_tk {
            scratch.k_tmp[tk * D..padded_tk * D].fill(0.0);
        }
        // Pack `k_tmp[padded_tk, 128]` into `k_t[n_panels][128][16]`.
        for p in 0..n_panels {
            let base_k = p * 16;
            let dst_p = unsafe { scratch.k_t.as_mut_ptr().add(p * D * 16) };
            for d in 0..D {
                let row = unsafe { dst_p.add(d * 16) };
                for lane in 0..16 {
                    unsafe {
                        *row.add(lane) = *scratch.k_tmp.get_unchecked((base_k + lane) * D + d);
                    }
                }
            }
        }

        // 2) Outer-product AVX-512 `QK^T`: 8 queries × 16 keys per inner loop,
        // zero horizontal reductions.
        let mut qb = 0usize;
        while qb + 8 <= bq {
            let qp = unsafe { scratch.q_tile.as_ptr().add(qb * D) };
            for p in 0..n_panels {
                let kp = unsafe { scratch.k_t.as_ptr().add(p * D * 16) };
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                let mut a2 = _mm512_setzero_ps();
                let mut a3 = _mm512_setzero_ps();
                let mut a4 = _mm512_setzero_ps();
                let mut a5 = _mm512_setzero_ps();
                let mut a6 = _mm512_setzero_ps();
                let mut a7 = _mm512_setzero_ps();
                for d in 0..D {
                    unsafe {
                        let kv = _mm512_loadu_ps(kp.add(d * 16));
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(d)), kv, a0);
                        a1 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(D + d)), kv, a1);
                        a2 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(2 * D + d)), kv, a2);
                        a3 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(3 * D + d)), kv, a3);
                        a4 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(4 * D + d)), kv, a4);
                        a5 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(5 * D + d)), kv, a5);
                        a6 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(6 * D + d)), kv, a6);
                        a7 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(7 * D + d)), kv, a7);
                    }
                }
                let s_base = unsafe { scratch.s_tile.as_mut_ptr().add(qb * BK + p * 16) };
                unsafe {
                    _mm512_storeu_ps(s_base, a0);
                    _mm512_storeu_ps(s_base.add(BK), a1);
                    _mm512_storeu_ps(s_base.add(2 * BK), a2);
                    _mm512_storeu_ps(s_base.add(3 * BK), a3);
                    _mm512_storeu_ps(s_base.add(4 * BK), a4);
                    _mm512_storeu_ps(s_base.add(5 * BK), a5);
                    _mm512_storeu_ps(s_base.add(6 * BK), a6);
                    _mm512_storeu_ps(s_base.add(7 * BK), a7);
                }
            }
            qb += 8;
        }
        while qb < bq {
            let qp = unsafe { scratch.q_tile.as_ptr().add(qb * D) };
            for p in 0..n_panels {
                let kp = unsafe { scratch.k_t.as_ptr().add(p * D * 16) };
                let mut a0 = _mm512_setzero_ps();
                for d in 0..D {
                    unsafe {
                        let kv = _mm512_loadu_ps(kp.add(d * 16));
                        a0 = _mm512_fmadd_ps(_mm512_set1_ps(*qp.add(d)), kv, a0);
                    }
                }
                unsafe {
                    _mm512_storeu_ps(scratch.s_tile.as_mut_ptr().add(qb * BK + p * 16), a0);
                }
            }
            qb += 1;
        }

        // 3) Online softmax across `0..tk` for each query in the tile.
        let mut any_nonzero = false;
        for row_idx in 0..bq {
            let g = row_idx / nq;
            let qi = row_idx % nq;
            let head = kv_head * group + g;
            let query = q_start + qi;
            let (lo, hi) = q_bounds[qi];
            let row_s = &mut scratch.s_tile[row_idx * BK..row_idx * BK + tk];
            let mut tile_max = f32::NEG_INFINITY;
            let causal_limit = cfg.past_seq.saturating_add(query);
            for (ki, slot) in row_s.iter_mut().enumerate().take(tk) {
                let key = k_start + ki;
                if key < lo || key >= hi {
                    *slot = f32::NEG_INFINITY;
                    continue;
                }
                let score = if simple_score {
                    *slot
                } else {
                    let mut sc = *slot * post_scale;
                    if let Some(softcap) = cfg.softcap {
                        sc = softcap * (sc / softcap).tanh();
                    }
                    if has_bias {
                        sc += bias.at(batch, head, query, key);
                    }
                    if cfg.causal && key > causal_limit {
                        sc = cfg.causal_fill;
                    }
                    sc
                };
                if score.is_nan() {
                    tile_max = f32::NAN;
                    *slot = score;
                    continue;
                }
                if !tile_max.is_nan() && score > tile_max {
                    tile_max = score;
                }
                *slot = score;
            }
            if tile_max == f32::NEG_INFINITY {
                row_s.fill(0.0);
                continue;
            }
            if !tile_max.is_finite() {
                // Route non-finite scores (+Inf/NaN) through the exact two-pass
                // fallback (`softmax_in_place`) so output never depends on
                // whether another query in this tile saw a non-finite V value.
                fell_back = true;
                break;
            }
            if m_vec[row_idx].is_nan() {
                row_s.fill(0.0);
                continue;
            }
            let m_prev = m_vec[row_idx];
            let m_new = m_prev.max(tile_max);
            if m_prev.is_finite() && m_new > m_prev {
                let alpha = (m_prev - m_new).exp();
                l_vec[row_idx] *= alpha;
                let va = _mm512_set1_ps(alpha);
                let o_ptr = unsafe { scratch.o_tile.as_mut_ptr().add(row_idx * D) };
                for c in 0..8 {
                    unsafe {
                        let p = o_ptr.add(c * 16);
                        _mm512_storeu_ps(p, _mm512_mul_ps(_mm512_loadu_ps(p), va));
                    }
                }
            }
            let tile_sum = unsafe { exp_sub_max_sum_avx512(row_s, m_new) };
            m_vec[row_idx] = m_new;
            l_vec[row_idx] += tile_sum;
            if tile_sum != 0.0 {
                any_nonzero = true;
            }
        }

        if fell_back {
            break;
        }
        // 4) Widen V once + register-resident `4×64` AVX-512 `PV` update.
        if any_nonzero {
            let mut bad = _mm512_setzero_ps();
            for ki in 0..tk {
                let v_f16 =
                    t.v.f16_row(batch, kv_head, k_start + ki)
                        .expect("f16 V cache");
                let dst = unsafe { scratch.v_f32.as_mut_ptr().add(ki * D) };
                for d in (0..D).step_by(16) {
                    unsafe {
                        let vv = _mm512_cvtph_ps(_mm256_loadu_si256(v_f16.as_ptr().add(d).cast()));
                        bad = _mm512_add_ps(bad, _mm512_sub_ps(vv, vv));
                        _mm512_storeu_ps(dst.add(d), vv);
                    }
                }
            }
            if _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(bad, bad) != 0 {
                fell_back = true;
                break;
            }
            for half in 0..2 {
                let col_off = half * 64;
                let mut qb = 0usize;
                while qb + 4 <= bq {
                    unsafe {
                        let o0 = scratch.o_tile.as_mut_ptr().add(qb * D + col_off);
                        let o1 = scratch.o_tile.as_mut_ptr().add((qb + 1) * D + col_off);
                        let o2 = scratch.o_tile.as_mut_ptr().add((qb + 2) * D + col_off);
                        let o3 = scratch.o_tile.as_mut_ptr().add((qb + 3) * D + col_off);
                        let mut r0 = [
                            _mm512_loadu_ps(o0),
                            _mm512_loadu_ps(o0.add(16)),
                            _mm512_loadu_ps(o0.add(32)),
                            _mm512_loadu_ps(o0.add(48)),
                        ];
                        let mut r1 = [
                            _mm512_loadu_ps(o1),
                            _mm512_loadu_ps(o1.add(16)),
                            _mm512_loadu_ps(o1.add(32)),
                            _mm512_loadu_ps(o1.add(48)),
                        ];
                        let mut r2 = [
                            _mm512_loadu_ps(o2),
                            _mm512_loadu_ps(o2.add(16)),
                            _mm512_loadu_ps(o2.add(32)),
                            _mm512_loadu_ps(o2.add(48)),
                        ];
                        let mut r3 = [
                            _mm512_loadu_ps(o3),
                            _mm512_loadu_ps(o3.add(16)),
                            _mm512_loadu_ps(o3.add(32)),
                            _mm512_loadu_ps(o3.add(48)),
                        ];
                        let s0 = scratch.s_tile.as_ptr().add(qb * BK);
                        let s1 = scratch.s_tile.as_ptr().add((qb + 1) * BK);
                        let s2 = scratch.s_tile.as_ptr().add((qb + 2) * BK);
                        let s3 = scratch.s_tile.as_ptr().add((qb + 3) * BK);
                        let v_base = scratch.v_f32.as_ptr().add(col_off);
                        for ki in 0..tk {
                            let w0 = *s0.add(ki);
                            let w1 = *s1.add(ki);
                            let w2 = *s2.add(ki);
                            let w3 = *s3.add(ki);
                            if w0 == 0.0 && w1 == 0.0 && w2 == 0.0 && w3 == 0.0 {
                                continue;
                            }
                            let vp0 = _mm512_set1_ps(w0);
                            let vp1 = _mm512_set1_ps(w1);
                            let vp2 = _mm512_set1_ps(w2);
                            let vp3 = _mm512_set1_ps(w3);
                            let vr = v_base.add(ki * D);
                            for c in 0..4 {
                                let vv = _mm512_loadu_ps(vr.add(c * 16));
                                r0[c] = _mm512_fmadd_ps(vp0, vv, r0[c]);
                                r1[c] = _mm512_fmadd_ps(vp1, vv, r1[c]);
                                r2[c] = _mm512_fmadd_ps(vp2, vv, r2[c]);
                                r3[c] = _mm512_fmadd_ps(vp3, vv, r3[c]);
                            }
                        }
                        for c in 0..4 {
                            _mm512_storeu_ps(o0.add(c * 16), r0[c]);
                            _mm512_storeu_ps(o1.add(c * 16), r1[c]);
                            _mm512_storeu_ps(o2.add(c * 16), r2[c]);
                            _mm512_storeu_ps(o3.add(c * 16), r3[c]);
                        }
                    }
                    qb += 4;
                }
                while qb < bq {
                    unsafe {
                        let o0 = scratch.o_tile.as_mut_ptr().add(qb * D + col_off);
                        let mut r0 = [
                            _mm512_loadu_ps(o0),
                            _mm512_loadu_ps(o0.add(16)),
                            _mm512_loadu_ps(o0.add(32)),
                            _mm512_loadu_ps(o0.add(48)),
                        ];
                        let s0 = scratch.s_tile.as_ptr().add(qb * BK);
                        let v_base = scratch.v_f32.as_ptr().add(col_off);
                        for ki in 0..tk {
                            let w0 = *s0.add(ki);
                            if w0 == 0.0 {
                                continue;
                            }
                            let vp0 = _mm512_set1_ps(w0);
                            let vr = v_base.add(ki * D);
                            for (c, acc) in r0.iter_mut().enumerate() {
                                *acc = _mm512_fmadd_ps(vp0, _mm512_loadu_ps(vr.add(c * 16)), *acc);
                            }
                        }
                        for (c, &acc) in r0.iter().enumerate() {
                            _mm512_storeu_ps(o0.add(c * 16), acc);
                        }
                    }
                    qb += 1;
                }
            }
        }

        k_start += tk;
    }

    if fell_back {
        // Exact two-pass global-softmax fallback for tiles with non-finite V.
        let mut exact_scores = Vec::new();
        for g in 0..group {
            let head = kv_head * group + g;
            for qi in 0..nq {
                let query = q_start + qi;
                let (lo, hi) = q_bounds[qi];
                let out_off = t.y_row_offset(batch, head, query, D);
                // SAFETY: disjoint query row owned exclusively by this tile.
                let out_row =
                    unsafe { std::slice::from_raw_parts_mut(output_base.add(out_off), D) };
                out_row.fill(0.0);
                let span = hi.saturating_sub(lo);
                if span == 0 {
                    continue;
                }
                let q_row = &scratch.q_tile[(g * nq + qi) * D..(g * nq + qi + 1) * D];
                exact_scores.resize(span, 0.0);
                for key in lo..hi {
                    let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                    let mut score =
                        unsafe { dot_f32_f16_scaled_avx512(q_row, k_f16, operand_scale) }
                            * post_scale;
                    if let Some(softcap) = cfg.softcap {
                        score = softcap * (score / softcap).tanh();
                    }
                    if has_bias {
                        score += bias.at(batch, head, query, key);
                    }
                    if cfg.causal && key > cfg.past_seq.saturating_add(query) {
                        score = cfg.causal_fill;
                    }
                    exact_scores[key - lo] = score;
                }
                softmax_in_place(&mut exact_scores[..span], SoftmaxExp::F32);
                for key in lo..hi {
                    let prob = exact_scores[key - lo];
                    if prob != 0.0 {
                        let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                        unsafe { axpy_f32_f16_avx512(out_row, prob, v_f16) };
                    }
                }
            }
        }
        return;
    }

    // 5) Finalize `O / l` directly into `output`.
    for row_idx in 0..bq {
        let g = row_idx / nq;
        let qi = row_idx % nq;
        let head = kv_head * group + g;
        let query = q_start + qi;
        let out_off = t.y_row_offset(batch, head, query, D);
        // SAFETY: disjoint query row owned exclusively by this tile.
        let dst = unsafe { std::slice::from_raw_parts_mut(output_base.add(out_off), D) };
        if m_vec[row_idx].is_nan() {
            dst.fill(f32::NAN);
        } else if l_vec[row_idx] > 0.0 && l_vec[row_idx].is_finite() {
            let inv_l = _mm512_set1_ps(1.0 / l_vec[row_idx]);
            let src = unsafe { scratch.o_tile.as_ptr().add(row_idx * D) };
            for c in 0..8 {
                unsafe {
                    _mm512_storeu_ps(
                        dst.as_mut_ptr().add(c * 16),
                        _mm512_mul_ps(_mm512_loadu_ps(src.add(c * 16)), inv_l),
                    );
                }
            }
        } else {
            dst.fill(0.0);
        }
    }
}

#[target_feature(enable = "avx512f,avx2,fma,f16c")]
pub(super) unsafe fn run_f16_gqa_prefill_outer_avx512(
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    output: &mut [f32],
    bounds: &[(usize, usize)],
    max_workers: usize,
    workspace: Option<WorkspaceView>,
) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    const Q_BLOCK: usize = 8;

    let [batch_size, kv_heads, _, _] = t.k.shape();
    let group = t.num_heads / kv_heads;
    let q_blocks = t.q_seq.div_ceil(Q_BLOCK);
    let total_tiles = batch_size * kv_heads * q_blocks;
    if total_tiles == 0 {
        return;
    }
    let active_workers = max_workers.max(1).min(total_tiles);
    let max_bq = group * Q_BLOCK;
    let slot_floats = GqaOuterScratch::slot_floats(max_bq);
    let total_floats = active_workers * slot_floats;
    let total_bytes = total_floats * size_of::<f32>();

    let mut fallback_backing = Vec::new();
    let (scratch_base, needs_zero_init): (usize, bool) = match workspace {
        Some(ws)
            if ws.bytes() >= total_bytes
                && (ws.ptr().0 as usize).is_multiple_of(align_of::<f32>()) =>
        {
            (ws.ptr().0 as usize, true)
        }
        _ => {
            fallback_backing.resize(total_floats, 0.0f32);
            (fallback_backing.as_mut_ptr() as usize, false)
        }
    };

    let next_tile = AtomicUsize::new(0);
    let out_base = output.as_mut_ptr() as usize;

    dispatch_parallel_tasks(active_workers, |worker| {
        // SAFETY: each `worker` in `0..active_workers` owns a strictly disjoint
        // `slot_floats` slice of the exclusively bound `workspace` (or local
        // `fallback_backing`), aligned to `f32`, and initializes it before
        // forming `&mut [f32]`.
        let slot = unsafe {
            let ptr = (scratch_base as *mut f32).add(worker * slot_floats);
            if needs_zero_init {
                std::ptr::write_bytes(ptr, 0, slot_floats);
            }
            std::slice::from_raw_parts_mut(ptr, slot_floats)
        };
        let mut scratch = GqaOuterScratch::from_slot(slot, max_bq);
        loop {
            let tile = next_tile.fetch_add(1, Ordering::Relaxed);
            if tile >= total_tiles {
                break;
            }
            let qb_idx = tile % q_blocks;
            let kv_idx = tile / q_blocks;
            let batch = kv_idx / kv_heads;
            let kv_head = kv_idx % kv_heads;
            let q_start = qb_idx * Q_BLOCK;
            let nq = (t.q_seq - q_start).min(Q_BLOCK);
            // SAFETY: runtime detected `avx512f,avx2,fma,f16c` and each `tile`
            // owns strictly disjoint `(batch, kv_head*group..+group, q_start..+nq)` rows.
            unsafe {
                run_f16_gqa_prefill_tile_avx512(
                    t,
                    cfg,
                    bias,
                    bounds,
                    out_base as *mut f32,
                    batch,
                    kv_head,
                    q_start,
                    nq,
                    &mut scratch,
                );
            }
        }
    });
}
