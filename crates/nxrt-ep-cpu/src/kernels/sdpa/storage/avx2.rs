//! x86_64 AVX2+FMA+F16C direct FP16 storage-SDPA kernels.
use super::{SoftmaxExp, StorageTensors, softmax_in_place};
use crate::kernels::sdpa::{AttnBias, ScaleMode, SdpaConfig};

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot_f32_f16_scaled(q: &[f32], k_f16: &[u16], k_scale: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = q.len();
    let v_scale = _mm256_set1_ps(k_scale);
    let mut acc0 = _mm256_setzero_ps();
    let mut acc1 = _mm256_setzero_ps();
    let mut acc2 = _mm256_setzero_ps();
    let mut acc3 = _mm256_setzero_ps();
    let mut j = 0usize;
    unsafe {
        while j + 32 <= n {
            let k0 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(k_f16.as_ptr().add(j).cast())),
                v_scale,
            );
            let k1 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(k_f16.as_ptr().add(j + 8).cast())),
                v_scale,
            );
            let k2 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(k_f16.as_ptr().add(j + 16).cast())),
                v_scale,
            );
            let k3 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(k_f16.as_ptr().add(j + 24).cast())),
                v_scale,
            );
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(j)), k0, acc0);
            acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(j + 8)), k1, acc1);
            acc2 = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(j + 16)), k2, acc2);
            acc3 = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(j + 24)), k3, acc3);
            j += 32;
        }
        while j + 8 <= n {
            let kv = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(k_f16.as_ptr().add(j).cast())),
                v_scale,
            );
            acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q.as_ptr().add(j)), kv, acc0);
            j += 8;
        }
        let sum256 = _mm256_add_ps(_mm256_add_ps(acc0, acc1), _mm256_add_ps(acc2, acc3));
        let lo = _mm256_castps256_ps128(sum256);
        let hi = _mm256_extractf128_ps::<1>(sum256);
        let s = _mm_add_ps(lo, hi);
        let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
        let mut total = _mm_cvtss_f32(s);
        while j < n {
            let kv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(
                *k_f16.get_unchecked(j),
            )))) * k_scale;
            total += *q.get_unchecked(j) * kv;
            j += 1;
        }
        total
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy_f32_f16(out: &mut [f32], prob: f32, v_f16: &[u16]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let vp = _mm256_set1_ps(prob);
    let mut j = 0usize;
    unsafe {
        while j + 32 <= n {
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(v_f16.as_ptr().add(j).cast()));
            let v1 = _mm256_cvtph_ps(_mm_loadu_si128(v_f16.as_ptr().add(j + 8).cast()));
            let v2 = _mm256_cvtph_ps(_mm_loadu_si128(v_f16.as_ptr().add(j + 16).cast()));
            let v3 = _mm256_cvtph_ps(_mm_loadu_si128(v_f16.as_ptr().add(j + 24).cast()));
            let o0 = _mm256_fmadd_ps(vp, v0, _mm256_loadu_ps(out.as_ptr().add(j)));
            let o1 = _mm256_fmadd_ps(vp, v1, _mm256_loadu_ps(out.as_ptr().add(j + 8)));
            let o2 = _mm256_fmadd_ps(vp, v2, _mm256_loadu_ps(out.as_ptr().add(j + 16)));
            let o3 = _mm256_fmadd_ps(vp, v3, _mm256_loadu_ps(out.as_ptr().add(j + 24)));
            _mm256_storeu_ps(out.as_mut_ptr().add(j), o0);
            _mm256_storeu_ps(out.as_mut_ptr().add(j + 8), o1);
            _mm256_storeu_ps(out.as_mut_ptr().add(j + 16), o2);
            _mm256_storeu_ps(out.as_mut_ptr().add(j + 24), o3);
            j += 32;
        }
        while j + 8 <= n {
            let vv = _mm256_cvtph_ps(_mm_loadu_si128(v_f16.as_ptr().add(j).cast()));
            let ov = _mm256_fmadd_ps(vp, vv, _mm256_loadu_ps(out.as_ptr().add(j)));
            _mm256_storeu_ps(out.as_mut_ptr().add(j), ov);
            j += 8;
        }
        while j < n {
            let vv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(
                *v_f16.get_unchecked(j),
            ))));
            *out.get_unchecked_mut(j) += prob * vv;
            j += 1;
        }
    }
}

#[inline]
#[target_feature(enable = "avx2,fma")]
unsafe fn hsum256_ps(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castps256_ps128(v);
    let hi = _mm256_extractf128_ps::<1>(v);
    let s = _mm_add_ps(lo, hi);
    let s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    let s = _mm_add_ss(s, _mm_shuffle_ps::<0x55>(s, s));
    _mm_cvtss_f32(s)
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn dot4_f32_f16_scaled(
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    k_f16: &[u16],
    k_scale: f32,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = k_f16.len();
    let vs = _mm256_set1_ps(k_scale);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut b0 = _mm256_setzero_ps();
    let mut b1 = _mm256_setzero_ps();
    let mut b2 = _mm256_setzero_ps();
    let mut b3 = _mm256_setzero_ps();
    let mut j = 0usize;
    unsafe {
        while j + 16 <= n {
            let k0 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(k_f16.as_ptr().add(j).cast())),
                vs,
            );
            let k1 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(k_f16.as_ptr().add(j + 8).cast())),
                vs,
            );
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.as_ptr().add(j)), k0, a0);
            b0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.as_ptr().add(j + 8)), k1, b0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.as_ptr().add(j)), k0, a1);
            b1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.as_ptr().add(j + 8)), k1, b1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2.as_ptr().add(j)), k0, a2);
            b2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2.as_ptr().add(j + 8)), k1, b2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3.as_ptr().add(j)), k0, a3);
            b3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3.as_ptr().add(j + 8)), k1, b3);
            j += 16;
        }
        while j + 8 <= n {
            let k0 = _mm256_mul_ps(
                _mm256_cvtph_ps(_mm_loadu_si128(k_f16.as_ptr().add(j).cast())),
                vs,
            );
            a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q0.as_ptr().add(j)), k0, a0);
            a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q1.as_ptr().add(j)), k0, a1);
            a2 = _mm256_fmadd_ps(_mm256_loadu_ps(q2.as_ptr().add(j)), k0, a2);
            a3 = _mm256_fmadd_ps(_mm256_loadu_ps(q3.as_ptr().add(j)), k0, a3);
            j += 8;
        }
        let mut out = [
            hsum256_ps(_mm256_add_ps(a0, b0)),
            hsum256_ps(_mm256_add_ps(a1, b1)),
            hsum256_ps(_mm256_add_ps(a2, b2)),
            hsum256_ps(_mm256_add_ps(a3, b3)),
        ];
        while j < n {
            let kv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(
                *k_f16.get_unchecked(j),
            )))) * k_scale;
            out[0] += *q0.get_unchecked(j) * kv;
            out[1] += *q1.get_unchecked(j) * kv;
            out[2] += *q2.get_unchecked(j) * kv;
            out[3] += *q3.get_unchecked(j) * kv;
            j += 1;
        }
        out
    }
}

#[inline]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn axpy4_f32_f16(
    o0: &mut [f32],
    o1: &mut [f32],
    o2: &mut [f32],
    o3: &mut [f32],
    p: [f32; 4],
    v_f16: &[u16],
) {
    use std::arch::x86_64::*;
    let n = v_f16.len();
    let p0 = _mm256_set1_ps(p[0]);
    let p1 = _mm256_set1_ps(p[1]);
    let p2 = _mm256_set1_ps(p[2]);
    let p3 = _mm256_set1_ps(p[3]);
    let mut j = 0usize;
    unsafe {
        while j + 16 <= n {
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(v_f16.as_ptr().add(j).cast()));
            let v1 = _mm256_cvtph_ps(_mm_loadu_si128(v_f16.as_ptr().add(j + 8).cast()));
            _mm256_storeu_ps(
                o0.as_mut_ptr().add(j),
                _mm256_fmadd_ps(p0, v0, _mm256_loadu_ps(o0.as_ptr().add(j))),
            );
            _mm256_storeu_ps(
                o0.as_mut_ptr().add(j + 8),
                _mm256_fmadd_ps(p0, v1, _mm256_loadu_ps(o0.as_ptr().add(j + 8))),
            );
            _mm256_storeu_ps(
                o1.as_mut_ptr().add(j),
                _mm256_fmadd_ps(p1, v0, _mm256_loadu_ps(o1.as_ptr().add(j))),
            );
            _mm256_storeu_ps(
                o1.as_mut_ptr().add(j + 8),
                _mm256_fmadd_ps(p1, v1, _mm256_loadu_ps(o1.as_ptr().add(j + 8))),
            );
            _mm256_storeu_ps(
                o2.as_mut_ptr().add(j),
                _mm256_fmadd_ps(p2, v0, _mm256_loadu_ps(o2.as_ptr().add(j))),
            );
            _mm256_storeu_ps(
                o2.as_mut_ptr().add(j + 8),
                _mm256_fmadd_ps(p2, v1, _mm256_loadu_ps(o2.as_ptr().add(j + 8))),
            );
            _mm256_storeu_ps(
                o3.as_mut_ptr().add(j),
                _mm256_fmadd_ps(p3, v0, _mm256_loadu_ps(o3.as_ptr().add(j))),
            );
            _mm256_storeu_ps(
                o3.as_mut_ptr().add(j + 8),
                _mm256_fmadd_ps(p3, v1, _mm256_loadu_ps(o3.as_ptr().add(j + 8))),
            );
            j += 16;
        }
        while j + 8 <= n {
            let v0 = _mm256_cvtph_ps(_mm_loadu_si128(v_f16.as_ptr().add(j).cast()));
            _mm256_storeu_ps(
                o0.as_mut_ptr().add(j),
                _mm256_fmadd_ps(p0, v0, _mm256_loadu_ps(o0.as_ptr().add(j))),
            );
            _mm256_storeu_ps(
                o1.as_mut_ptr().add(j),
                _mm256_fmadd_ps(p1, v0, _mm256_loadu_ps(o1.as_ptr().add(j))),
            );
            _mm256_storeu_ps(
                o2.as_mut_ptr().add(j),
                _mm256_fmadd_ps(p2, v0, _mm256_loadu_ps(o2.as_ptr().add(j))),
            );
            _mm256_storeu_ps(
                o3.as_mut_ptr().add(j),
                _mm256_fmadd_ps(p3, v0, _mm256_loadu_ps(o3.as_ptr().add(j))),
            );
            j += 8;
        }
        while j < n {
            let vv = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(i32::from(
                *v_f16.get_unchecked(j),
            ))));
            *o0.get_unchecked_mut(j) += p[0] * vv;
            *o1.get_unchecked_mut(j) += p[1] * vv;
            *o2.get_unchecked_mut(j) += p[2] * vv;
            *o3.get_unchecked_mut(j) += p[3] * vv;
            j += 1;
        }
    }
}

#[target_feature(enable = "avx2,fma,f16c")]
pub(super) unsafe fn run_range_f16_direct(
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    range: std::ops::Range<usize>,
    output: &mut [f32],
    bounds: &[(usize, usize)],
) {
    let [_, kv_heads, kv_seq, head_size] = t.k.shape();
    let v_head_size = t.v.shape()[3];
    let group = t.num_heads / kv_heads;
    let group_rows = group * t.q_seq;
    let (post_scale, operand_scale) = match cfg.scale {
        ScaleMode::PostDot(scale) => (scale, 1.0f32),
        ScaleMode::SplitSqrt(scale) => (1.0f32, scale.sqrt()),
    };
    let has_bias = !bias.is_identity();
    let has_softcap = cfg.softcap.is_some();
    let simple_score = !has_bias && !has_softcap && !cfg.causal && post_scale == 1.0;
    output.fill(0.0);

    let mut q_stack = [0.0f32; 4 * 256];
    let mut q_heap = Vec::new();
    let q_scaled: &mut [f32] = if 4 * head_size <= q_stack.len() {
        &mut q_stack[..4 * head_size]
    } else {
        q_heap.resize(4 * head_size, 0.0);
        &mut q_heap
    };
    let mut scores = Vec::with_capacity(4 * kv_seq);

    // Process each contiguous `(batch, kv_head)` group segment with zero K/V
    // staging allocations, pairing 4 query rows per F16C K/V row load when
    // `seg_len >= 4` (both prefill and GQA decode).
    let mut seg_start = range.start;
    while seg_start < range.end {
        let index = seg_start / group_rows;
        let seg_end = range.end.min((index + 1) * group_rows);
        let batch = index / kv_heads;
        let kv_head = index % kv_heads;

        let mut r = seg_start;
        while r + 4 <= seg_end {
            let mut r_bounds = [(0usize, 0usize); 4];
            let mut r_heads = [0usize; 4];
            let mut r_queries = [0usize; 4];
            let mut b_lo = kv_seq;
            let mut b_hi = 0usize;
            for i in 0..4 {
                let in_group = (r + i) % group_rows;
                let head = kv_head * group + in_group / t.q_seq;
                let query = in_group % t.q_seq;
                r_heads[i] = head;
                r_queries[i] = query;
                let (lo, hi) = if bounds.is_empty() {
                    (0, kv_seq)
                } else {
                    bounds[batch * t.q_seq + query]
                };
                r_bounds[i] = (lo, hi);
                if lo < hi {
                    b_lo = b_lo.min(lo);
                    b_hi = b_hi.max(hi);
                }
                let q_off = ((batch * t.num_heads + head) * t.q_seq + query) * head_size;
                let dst = &mut q_scaled[i * head_size..(i + 1) * head_size];
                for col in 0..head_size {
                    dst[col] = t.q[q_off + col] * operand_scale;
                }
            }
            let b_span = b_hi.saturating_sub(b_lo);
            if b_span == 0 {
                r += 4;
                continue;
            }
            scores.resize(4 * b_span, 0.0);
            let q0 = &q_scaled[0..head_size];
            let q1 = &q_scaled[head_size..2 * head_size];
            let q2 = &q_scaled[2 * head_size..3 * head_size];
            let q3 = &q_scaled[3 * head_size..4 * head_size];
            let (s0, rest) = scores.split_at_mut(b_span);
            let (s1, rest) = rest.split_at_mut(b_span);
            let (s2, s3) = rest.split_at_mut(b_span);
            if simple_score {
                for key in b_lo..b_hi {
                    let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                    let dots = unsafe { dot4_f32_f16_scaled(q0, q1, q2, q3, k_f16, operand_scale) };
                    let idx = key - b_lo;
                    s0[idx] = dots[0];
                    s1[idx] = dots[1];
                    s2[idx] = dots[2];
                    s3[idx] = dots[3];
                }
            } else {
                for key in b_lo..b_hi {
                    let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                    let dots = unsafe { dot4_f32_f16_scaled(q0, q1, q2, q3, k_f16, operand_scale) };
                    let idx = key - b_lo;
                    let rows_s = [&mut *s0, &mut *s1, &mut *s2, &mut *s3];
                    for i in 0..4 {
                        let mut score = dots[i] * post_scale;
                        if let Some(softcap) = cfg.softcap {
                            score = softcap * (score / softcap).tanh();
                        }
                        if has_bias {
                            score += bias.at(batch, r_heads[i], r_queries[i], key);
                        }
                        if cfg.causal && key > cfg.past_seq.saturating_add(r_queries[i]) {
                            score = cfg.causal_fill;
                        }
                        rows_s[i][idx] = score;
                    }
                }
            }
            let score_rows = [&mut *s0, &mut *s1, &mut *s2, &mut *s3];
            for i in 0..4 {
                let (lo, hi) = r_bounds[i];
                if lo < hi {
                    softmax_in_place(&mut score_rows[i][lo - b_lo..hi - b_lo], SoftmaxExp::F32);
                    if b_lo < lo {
                        score_rows[i][0..lo - b_lo].fill(0.0);
                    }
                    if hi < b_hi {
                        score_rows[i][hi - b_lo..b_span].fill(0.0);
                    }
                } else {
                    score_rows[i][..b_span].fill(0.0);
                }
            }
            let out_off = (r - range.start) * v_head_size;
            let (o0, rest) = output[out_off..out_off + 4 * v_head_size].split_at_mut(v_head_size);
            let (o1, rest) = rest.split_at_mut(v_head_size);
            let (o2, o3) = rest.split_at_mut(v_head_size);
            for key in b_lo..b_hi {
                let idx = key - b_lo;
                let p = [s0[idx], s1[idx], s2[idx], s3[idx]];
                if p[0] != 0.0 && p[1] != 0.0 && p[2] != 0.0 && p[3] != 0.0 {
                    let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                    unsafe { axpy4_f32_f16(o0, o1, o2, o3, p, v_f16) };
                } else if p[0] != 0.0 || p[1] != 0.0 || p[2] != 0.0 || p[3] != 0.0 {
                    // Never evaluate `0.0 * V` for a masked row so non-finite V values
                    // visible only to other queries cannot poison masked rows with NaN.
                    let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                    if p[0] != 0.0 {
                        unsafe { axpy_f32_f16(o0, p[0], v_f16) };
                    }
                    if p[1] != 0.0 {
                        unsafe { axpy_f32_f16(o1, p[1], v_f16) };
                    }
                    if p[2] != 0.0 {
                        unsafe { axpy_f32_f16(o2, p[2], v_f16) };
                    }
                    if p[3] != 0.0 {
                        unsafe { axpy_f32_f16(o3, p[3], v_f16) };
                    }
                }
            }
            r += 4;
        }

        for r in r..seg_end {
            let in_group = r % group_rows;
            let head = kv_head * group + in_group / t.q_seq;
            let query = in_group % t.q_seq;
            let (lo, hi) = if bounds.is_empty() {
                (0, kv_seq)
            } else {
                bounds[batch * t.q_seq + query]
            };
            let span = hi.saturating_sub(lo);
            if span == 0 {
                continue;
            }
            let q_off = ((batch * t.num_heads + head) * t.q_seq + query) * head_size;
            for col in 0..head_size {
                q_scaled[col] = t.q[q_off + col] * operand_scale;
            }
            let q_row = &q_scaled[..head_size];
            scores.resize(span, 0.0);
            if simple_score {
                for key in lo..hi {
                    let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                    scores[key - lo] = unsafe { dot_f32_f16_scaled(q_row, k_f16, operand_scale) };
                }
            } else {
                for key in lo..hi {
                    let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                    let mut score =
                        unsafe { dot_f32_f16_scaled(q_row, k_f16, operand_scale) } * post_scale;
                    if let Some(softcap) = cfg.softcap {
                        score = softcap * (score / softcap).tanh();
                    }
                    if has_bias {
                        score += bias.at(batch, head, query, key);
                    }
                    if cfg.causal && key > cfg.past_seq.saturating_add(query) {
                        score = cfg.causal_fill;
                    }
                    scores[key - lo] = score;
                }
            }
            softmax_in_place(&mut scores[..span], SoftmaxExp::F32);
            let out_off = (r - range.start) * v_head_size;
            let out_row = &mut output[out_off..out_off + v_head_size];
            for key in lo..hi {
                let prob = scores[key - lo];
                if prob != 0.0 {
                    let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                    unsafe { axpy_f32_f16(out_row, prob, v_f16) };
                }
            }
        }
        seg_start = seg_end;
    }
}
