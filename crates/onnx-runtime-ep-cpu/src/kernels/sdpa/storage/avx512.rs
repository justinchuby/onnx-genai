//! x86_64 AVX-512+FMA+F16C storage-SDPA primitives, GQA decode, flash tiles,
//! and direct range kernels.
use super::avx512_gqa_decode::run_gqa_decode_f16_avx512;
use super::{SoftmaxExp, StorageTensors, softmax_in_place};
use crate::kernels::sdpa::{AttnBias, ScaleMode, SdpaConfig};

#[inline]
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
pub(super) unsafe fn dot_f32_f16_scaled_avx512(q: &[f32], k_f16: &[u16], k_scale: f32) -> f32 {
    use std::arch::x86_64::*;
    let n = q.len();
    let vs = _mm512_set1_ps(k_scale);
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut j = 0usize;
    unsafe {
        while j + 32 <= n {
            let k0 = _mm512_mul_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(k_f16.as_ptr().add(j).cast())),
                vs,
            );
            let k1 = _mm512_mul_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(k_f16.as_ptr().add(j + 16).cast())),
                vs,
            );
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q.as_ptr().add(j)), k0, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q.as_ptr().add(j + 16)), k1, a1);
            j += 32;
        }
        while j + 16 <= n {
            let k0 = _mm512_mul_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(k_f16.as_ptr().add(j).cast())),
                vs,
            );
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q.as_ptr().add(j)), k0, a0);
            j += 16;
        }
        let mut total = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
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
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
pub(super) unsafe fn axpy_f32_f16_avx512(out: &mut [f32], prob: f32, v_f16: &[u16]) {
    use std::arch::x86_64::*;
    let n = out.len();
    let vp = _mm512_set1_ps(prob);
    let mut j = 0usize;
    unsafe {
        while j + 32 <= n {
            let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(v_f16.as_ptr().add(j).cast()));
            let v1 = _mm512_cvtph_ps(_mm256_loadu_si256(v_f16.as_ptr().add(j + 16).cast()));
            let o0 = _mm512_fmadd_ps(vp, v0, _mm512_loadu_ps(out.as_ptr().add(j)));
            let o1 = _mm512_fmadd_ps(vp, v1, _mm512_loadu_ps(out.as_ptr().add(j + 16)));
            _mm512_storeu_ps(out.as_mut_ptr().add(j), o0);
            _mm512_storeu_ps(out.as_mut_ptr().add(j + 16), o1);
            j += 32;
        }
        while j + 16 <= n {
            let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(v_f16.as_ptr().add(j).cast()));
            let o0 = _mm512_fmadd_ps(vp, v0, _mm512_loadu_ps(out.as_ptr().add(j)));
            _mm512_storeu_ps(out.as_mut_ptr().add(j), o0);
            j += 16;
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
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
pub(super) unsafe fn dot4_f32_f16_scaled_avx512(
    q0: &[f32],
    q1: &[f32],
    q2: &[f32],
    q3: &[f32],
    k_f16: &[u16],
    k_scale: f32,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let n = k_f16.len();
    let vs = _mm512_set1_ps(k_scale);
    let mut a0 = _mm512_setzero_ps();
    let mut a1 = _mm512_setzero_ps();
    let mut a2 = _mm512_setzero_ps();
    let mut a3 = _mm512_setzero_ps();
    let mut b0 = _mm512_setzero_ps();
    let mut b1 = _mm512_setzero_ps();
    let mut b2 = _mm512_setzero_ps();
    let mut b3 = _mm512_setzero_ps();
    let mut j = 0usize;
    unsafe {
        while j + 32 <= n {
            let k0 = _mm512_mul_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(k_f16.as_ptr().add(j).cast())),
                vs,
            );
            let k1 = _mm512_mul_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(k_f16.as_ptr().add(j + 16).cast())),
                vs,
            );
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0.as_ptr().add(j)), k0, a0);
            b0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0.as_ptr().add(j + 16)), k1, b0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1.as_ptr().add(j)), k0, a1);
            b1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1.as_ptr().add(j + 16)), k1, b1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2.as_ptr().add(j)), k0, a2);
            b2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2.as_ptr().add(j + 16)), k1, b2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3.as_ptr().add(j)), k0, a3);
            b3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3.as_ptr().add(j + 16)), k1, b3);
            j += 32;
        }
        while j + 16 <= n {
            let k0 = _mm512_mul_ps(
                _mm512_cvtph_ps(_mm256_loadu_si256(k_f16.as_ptr().add(j).cast())),
                vs,
            );
            a0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0.as_ptr().add(j)), k0, a0);
            a1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1.as_ptr().add(j)), k0, a1);
            a2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2.as_ptr().add(j)), k0, a2);
            a3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3.as_ptr().add(j)), k0, a3);
            j += 16;
        }
        let mut out = hsum4_512_to_f32x4(
            _mm512_add_ps(a0, b0),
            _mm512_add_ps(a1, b1),
            _mm512_add_ps(a2, b2),
            _mm512_add_ps(a3, b3),
        );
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
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
pub(super) unsafe fn axpy4_f32_f16_avx512(
    o0: &mut [f32],
    o1: &mut [f32],
    o2: &mut [f32],
    o3: &mut [f32],
    p: [f32; 4],
    v_f16: &[u16],
) {
    use std::arch::x86_64::*;
    let n = v_f16.len();
    let p0 = _mm512_set1_ps(p[0]);
    let p1 = _mm512_set1_ps(p[1]);
    let p2 = _mm512_set1_ps(p[2]);
    let p3 = _mm512_set1_ps(p[3]);
    let mut j = 0usize;
    unsafe {
        while j + 32 <= n {
            let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(v_f16.as_ptr().add(j).cast()));
            let v1 = _mm512_cvtph_ps(_mm256_loadu_si256(v_f16.as_ptr().add(j + 16).cast()));
            _mm512_storeu_ps(
                o0.as_mut_ptr().add(j),
                _mm512_fmadd_ps(p0, v0, _mm512_loadu_ps(o0.as_ptr().add(j))),
            );
            _mm512_storeu_ps(
                o0.as_mut_ptr().add(j + 16),
                _mm512_fmadd_ps(p0, v1, _mm512_loadu_ps(o0.as_ptr().add(j + 16))),
            );
            _mm512_storeu_ps(
                o1.as_mut_ptr().add(j),
                _mm512_fmadd_ps(p1, v0, _mm512_loadu_ps(o1.as_ptr().add(j))),
            );
            _mm512_storeu_ps(
                o1.as_mut_ptr().add(j + 16),
                _mm512_fmadd_ps(p1, v1, _mm512_loadu_ps(o1.as_ptr().add(j + 16))),
            );
            _mm512_storeu_ps(
                o2.as_mut_ptr().add(j),
                _mm512_fmadd_ps(p2, v0, _mm512_loadu_ps(o2.as_ptr().add(j))),
            );
            _mm512_storeu_ps(
                o2.as_mut_ptr().add(j + 16),
                _mm512_fmadd_ps(p2, v1, _mm512_loadu_ps(o2.as_ptr().add(j + 16))),
            );
            _mm512_storeu_ps(
                o3.as_mut_ptr().add(j),
                _mm512_fmadd_ps(p3, v0, _mm512_loadu_ps(o3.as_ptr().add(j))),
            );
            _mm512_storeu_ps(
                o3.as_mut_ptr().add(j + 16),
                _mm512_fmadd_ps(p3, v1, _mm512_loadu_ps(o3.as_ptr().add(j + 16))),
            );
            j += 32;
        }
        while j + 16 <= n {
            let v0 = _mm512_cvtph_ps(_mm256_loadu_si256(v_f16.as_ptr().add(j).cast()));
            _mm512_storeu_ps(
                o0.as_mut_ptr().add(j),
                _mm512_fmadd_ps(p0, v0, _mm512_loadu_ps(o0.as_ptr().add(j))),
            );
            _mm512_storeu_ps(
                o1.as_mut_ptr().add(j),
                _mm512_fmadd_ps(p1, v0, _mm512_loadu_ps(o1.as_ptr().add(j))),
            );
            _mm512_storeu_ps(
                o2.as_mut_ptr().add(j),
                _mm512_fmadd_ps(p2, v0, _mm512_loadu_ps(o2.as_ptr().add(j))),
            );
            _mm512_storeu_ps(
                o3.as_mut_ptr().add(j),
                _mm512_fmadd_ps(p3, v0, _mm512_loadu_ps(o3.as_ptr().add(j))),
            );
            j += 16;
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

/// 16-wide AVX-512 `exp(x)` for non-positive inputs `x <= 0` (softmax inputs
/// `s - max`), returning `0.0` for `x <= -87.3365` (including `-inf`) and
/// matching `f32::exp` to ~1–2 ULP across `(-87.3365, 0.0]`.
#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn fast_exp_nonpos_avx512(x: std::arch::x86_64::__m512) -> std::arch::x86_64::__m512 {
    use std::arch::x86_64::*;
    let min_x = _mm512_set1_ps(-87.336_54);
    let mask = _mm512_cmp_ps_mask::<_CMP_GT_OQ>(x, min_x);
    let xc = _mm512_max_ps(x, min_x);
    let log2e = _mm512_set1_ps(std::f32::consts::LOG2_E);
    // Round to nearest integer (`_MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC = 0x08`).
    let z = _mm512_roundscale_ps::<0x08>(_mm512_mul_ps(xc, log2e));
    let ln2_hi = _mm512_set1_ps(0.693_359_4);
    let ln2_lo = _mm512_set1_ps(-2.121_944_4e-4);
    let r = _mm512_fnmadd_ps(z, ln2_lo, _mm512_fnmadd_ps(z, ln2_hi, xc));
    let r2 = _mm512_mul_ps(r, r);
    let p = _mm512_fmadd_ps(
        _mm512_set1_ps(1.987_569_1e-4),
        r,
        _mm512_set1_ps(1.398_199_9e-3),
    );
    let p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(8.333_452e-3));
    let p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(4.166_579_6e-2));
    let p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.666_666_6e-1));
    let p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(0.5));
    let y = _mm512_add_ps(_mm512_fmadd_ps(p, r2, r), _mm512_set1_ps(1.0));
    let n = _mm512_cvtps_epi32(z);
    let pow2n = _mm512_castsi512_ps(_mm512_slli_epi32::<23>(_mm512_add_epi32(
        n,
        _mm512_set1_epi32(127),
    )));
    _mm512_maskz_mul_ps(mask, y, pow2n)
}

/// Vectorized in-place `row[i] = exp(row[i] - max)` returning `sum(row)` for
/// finite `max` and all elements `<= max`, preserving exact representable
/// subnormal probabilities in `(-104.0, -87.33654]` via a rare-path refinement.
#[inline]
#[target_feature(enable = "avx512f,fma")]
pub(super) unsafe fn exp_sub_max_sum_avx512(row: &mut [f32], max: f32) -> f32 {
    use std::arch::x86_64::*;
    let vmax = _mm512_set1_ps(max);
    let min_norm = _mm512_set1_ps(-87.336_54);
    let min_sub = _mm512_set1_ps(-104.0);
    let mut vsum = _mm512_setzero_ps();
    let n = row.len();
    let mut i = 0usize;
    unsafe {
        while i + 16 <= n {
            let v = _mm512_loadu_ps(row.as_ptr().add(i));
            let dx = _mm512_sub_ps(v, vmax);
            let sub_mask = _mm512_cmp_ps_mask::<_CMP_LE_OQ>(dx, min_norm)
                & _mm512_cmp_ps_mask::<_CMP_GT_OQ>(dx, min_sub);
            if sub_mask == 0 {
                let e = fast_exp_nonpos_avx512(dx);
                _mm512_storeu_ps(row.as_mut_ptr().add(i), e);
                vsum = _mm512_add_ps(vsum, e);
            } else {
                let mut e_arr = [0.0f32; 16];
                _mm512_storeu_ps(e_arr.as_mut_ptr(), fast_exp_nonpos_avx512(dx));
                for (lane, slot) in e_arr.iter_mut().enumerate() {
                    if (sub_mask & (1u16 << lane)) != 0 {
                        *slot = (row[i + lane] - max).exp();
                    }
                }
                let e = _mm512_loadu_ps(e_arr.as_ptr());
                _mm512_storeu_ps(row.as_mut_ptr().add(i), e);
                vsum = _mm512_add_ps(vsum, e);
            }
            i += 16;
        }
    }
    let mut sum = _mm512_reduce_add_ps(vsum);
    while i < n {
        let e = (row[i] - max).exp();
        row[i] = e;
        sum += e;
        i += 1;
    }
    sum
}

/// Horizontally sum four 16-lane `f32` ZMM vectors into `[f32; 4]` using
/// 1-uop `unpack`/`add` ops instead of four sequential `_mm512_reduce_add_ps`.
#[inline]
#[target_feature(enable = "avx512f,avx2")]
unsafe fn hsum4_512_to_f32x4(
    a0: std::arch::x86_64::__m512,
    a1: std::arch::x86_64::__m512,
    a2: std::arch::x86_64::__m512,
    a3: std::arch::x86_64::__m512,
) -> [f32; 4] {
    use std::arch::x86_64::*;
    let f0 = _mm256_add_ps(
        _mm512_castps512_ps256(a0),
        _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(a0))),
    );
    let f1 = _mm256_add_ps(
        _mm512_castps512_ps256(a1),
        _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(a1))),
    );
    let f2 = _mm256_add_ps(
        _mm512_castps512_ps256(a2),
        _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(a2))),
    );
    let f3 = _mm256_add_ps(
        _mm512_castps512_ps256(a3),
        _mm256_castpd_ps(_mm512_extractf64x4_pd::<1>(_mm512_castps_pd(a3))),
    );
    let s01 = _mm256_add_ps(_mm256_unpacklo_ps(f0, f1), _mm256_unpackhi_ps(f0, f1));
    let s23 = _mm256_add_ps(_mm256_unpacklo_ps(f2, f3), _mm256_unpackhi_ps(f2, f3));
    let p0 = _mm256_castpd_ps(_mm256_unpacklo_pd(
        _mm256_castps_pd(s01),
        _mm256_castps_pd(s23),
    ));
    let p1 = _mm256_castpd_ps(_mm256_unpackhi_pd(
        _mm256_castps_pd(s01),
        _mm256_castps_pd(s23),
    ));
    let sum256 = _mm256_add_ps(p0, p1);
    let sum128 = _mm_add_ps(
        _mm256_castps256_ps128(sum256),
        _mm256_extractf128_ps::<1>(sum256),
    );
    let mut out = [0.0f32; 4];
    unsafe { _mm_storeu_ps(out.as_mut_ptr(), sum128) };
    out
}

#[inline]
#[target_feature(enable = "avx512f,avx2,fma")]
pub(super) unsafe fn softmax_in_place_avx512(scores: &mut [f32]) {
    use std::arch::x86_64::*;
    let n = scores.len();
    if n == 0 {
        return;
    }
    let mut max = f32::NEG_INFINITY;
    let mut has_nan = false;
    let mut i = 0usize;
    let mut vmax = _mm512_set1_ps(f32::NEG_INFINITY);
    let mut nan_acc = _mm512_setzero_ps();
    unsafe {
        while i + 16 <= n {
            let v = _mm512_loadu_ps(scores.as_ptr().add(i));
            vmax = _mm512_max_ps(vmax, v);
            nan_acc = _mm512_add_ps(nan_acc, _mm512_sub_ps(v, v));
            i += 16;
        }
    }
    if _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(nan_acc, nan_acc) != 0 {
        has_nan = true;
    }
    max = max.max(_mm512_reduce_max_ps(vmax));
    while i < n {
        let s = scores[i];
        if s.is_nan() {
            has_nan = true;
            break;
        }
        if s > max {
            max = s;
        }
        i += 1;
    }
    if has_nan || !max.is_finite() {
        softmax_in_place(scores, SoftmaxExp::F32);
        return;
    }
    let sum = unsafe { exp_sub_max_sum_avx512(scores, max) };
    let inv = 1.0 / sum;
    let vinv = _mm512_set1_ps(inv);
    let mut j = 0usize;
    unsafe {
        while j + 16 <= n {
            let p = _mm512_mul_ps(_mm512_loadu_ps(scores.as_ptr().add(j)), vinv);
            _mm512_storeu_ps(scores.as_mut_ptr().add(j), p);
            j += 16;
        }
    }
    while j < n {
        scores[j] *= inv;
        j += 1;
    }
}

#[inline(never)]
#[target_feature(enable = "avx512f,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_flash_tiles_f16_avx512(
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    batch: usize,
    kv_head: usize,
    group: usize,
    group_rows: usize,
    mut r: usize,
    seg_end: usize,
    out_base: *mut f32,
    bounds: &[(usize, usize)],
    post_scale: f32,
    operand_scale: f32,
    has_bias: bool,
    simple_score: bool,
) -> usize {
    use std::arch::x86_64::*;
    const BQ: usize = 16;
    const BK: usize = 64;
    let [_, _, kv_seq, head_size] = t.k.shape();
    let v_head_size = t.v.shape()[3];
    let out_row_mut = |batch: usize, head: usize, query: usize| -> &mut [f32] {
        let off = t.y_row_offset(batch, head, query, v_head_size);
        // SAFETY: `r..seg_end` owns strictly disjoint `(batch, head, query)` rows in `out_base`.
        unsafe { std::slice::from_raw_parts_mut(out_base.add(off), v_head_size) }
    };

    let mut flash_q_stack = [0.0f32; BQ * 128];
    let mut flash_k_stack = [0.0f32; BK * 128];
    let mut flash_v_stack = [0.0f32; BK * 128];
    let mut flash_o_stack = [0.0f32; BQ * 128];
    let mut flash_q_heap = Vec::new();
    let mut flash_k_heap = Vec::new();
    let mut flash_v_heap = Vec::new();
    let mut flash_o_heap = Vec::new();
    let flash_q: &mut [f32] = if BQ * head_size <= flash_q_stack.len() {
        &mut flash_q_stack[..BQ * head_size]
    } else {
        flash_q_heap.resize(BQ * head_size, 0.0);
        &mut flash_q_heap
    };
    let flash_k: &mut [f32] = if BK * head_size <= flash_k_stack.len() {
        &mut flash_k_stack[..BK * head_size]
    } else {
        flash_k_heap.resize(BK * head_size, 0.0);
        &mut flash_k_heap
    };
    let flash_v: &mut [f32] = if BK * v_head_size <= flash_v_stack.len() {
        &mut flash_v_stack[..BK * v_head_size]
    } else {
        flash_v_heap.resize(BK * v_head_size, 0.0);
        &mut flash_v_heap
    };
    let flash_o: &mut [f32] = if BQ * v_head_size <= flash_o_stack.len() {
        &mut flash_o_stack[..BQ * v_head_size]
    } else {
        flash_o_heap.resize(BQ * v_head_size, 0.0);
        &mut flash_o_heap
    };

    let vscale = _mm512_set1_ps(operand_scale);
    while r + BQ <= seg_end {
        let mut r_bounds = [(0usize, 0usize); BQ];
        let mut r_heads = [0usize; BQ];
        let mut r_queries = [0usize; BQ];
        let mut b_lo = kv_seq;
        let mut b_hi = 0usize;
        for qi in 0..BQ {
            let in_group = (r + qi) % group_rows;
            let head = kv_head * group + in_group / t.q_seq;
            let query = in_group % t.q_seq;
            r_heads[qi] = head;
            r_queries[qi] = query;
            let (lo, hi) = if bounds.is_empty() {
                (0, kv_seq)
            } else {
                bounds[batch * t.q_seq + query]
            };
            r_bounds[qi] = (lo, hi);
            if lo < hi {
                b_lo = b_lo.min(lo);
                b_hi = b_hi.max(hi);
            }
            let q_off = t.q_row_offset(batch, head, query, head_size);
            let dst = &mut flash_q[qi * head_size..(qi + 1) * head_size];
            for col in 0..head_size {
                dst[col] = t.q[q_off + col] * operand_scale;
            }
        }
        if b_lo >= b_hi {
            for qi in 0..BQ {
                out_row_mut(batch, r_heads[qi], r_queries[qi]).fill(0.0);
            }
            r += BQ;
            continue;
        }
        flash_o.fill(0.0);
        let mut m_vec = [f32::NEG_INFINITY; BQ];
        let mut l_vec = [0.0f32; BQ];
        let mut s_tile = [[0.0f32; BK]; BQ];

        let mut k_start = b_lo;
        let mut fell_back_nonfinite_v = false;
        while k_start < b_hi {
            let tk = (b_hi - k_start).min(BK);
            // Widen K tile F16 -> F32 (scaled) once for all 16 queries.
            for ki in 0..tk {
                let k_f16 =
                    t.k.f16_row(batch, kv_head, k_start + ki)
                        .expect("f16 K cache");
                let dst = unsafe { flash_k.as_mut_ptr().add(ki * head_size) };
                let mut d = 0usize;
                while d < head_size {
                    unsafe {
                        let kv = _mm512_mul_ps(
                            _mm512_cvtph_ps(_mm256_loadu_si256(k_f16.as_ptr().add(d).cast())),
                            vscale,
                        );
                        _mm512_storeu_ps(dst.add(d), kv);
                    }
                    d += 16;
                }
            }

            // 4×4 AVX-512 FMA QK^T over `flash_q[16 × D] × flash_k[tk × D]^T`.
            for qb in (0..BQ).step_by(4) {
                let q_ptr = unsafe { flash_q.as_ptr().add(qb * head_size) };
                let mut kb = 0usize;
                while kb + 4 <= tk {
                    let k_ptr = unsafe { flash_k.as_ptr().add(kb * head_size) };
                    let blk = unsafe { qk_4x4_f32_avx512(q_ptr, k_ptr, head_size) };
                    for qi in 0..4 {
                        s_tile[qb + qi][kb] = blk[qi][0];
                        s_tile[qb + qi][kb + 1] = blk[qi][1];
                        s_tile[qb + qi][kb + 2] = blk[qi][2];
                        s_tile[qb + qi][kb + 3] = blk[qi][3];
                    }
                    kb += 4;
                }
                while kb < tk {
                    let k_ptr = unsafe { flash_k.as_ptr().add(kb * head_size) };
                    for qi in 0..4 {
                        let qp = unsafe { q_ptr.add(qi * head_size) };
                        let mut acc = _mm512_setzero_ps();
                        let mut d = 0usize;
                        while d < head_size {
                            unsafe {
                                acc = _mm512_fmadd_ps(
                                    _mm512_loadu_ps(qp.add(d)),
                                    _mm512_loadu_ps(k_ptr.add(d)),
                                    acc,
                                );
                            }
                            d += 16;
                        }
                        s_tile[qb + qi][kb] = _mm512_reduce_add_ps(acc);
                    }
                    kb += 1;
                }
            }

            // Online softmax over `0..tk` per query.
            let mut any_nonzero = false;
            for qi in 0..BQ {
                let (lo, hi) = r_bounds[qi];
                let row_s = &mut s_tile[qi][..tk];
                let mut tile_max = f32::NEG_INFINITY;
                let causal_limit = cfg.past_seq.saturating_add(r_queries[qi]);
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
                            sc += bias.at(batch, r_heads[qi], r_queries[qi], key);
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
                    m_vec[qi] = f32::NAN;
                    row_s.fill(0.0);
                    continue;
                }
                if m_vec[qi].is_nan() {
                    row_s.fill(0.0);
                    continue;
                }
                let m_prev = m_vec[qi];
                let m_new = m_prev.max(tile_max);
                if m_prev.is_finite() && m_new > m_prev {
                    let alpha = (m_prev - m_new).exp();
                    l_vec[qi] *= alpha;
                    let o_row = &mut flash_o[qi * v_head_size..(qi + 1) * v_head_size];
                    let va = _mm512_set1_ps(alpha);
                    let mut d = 0usize;
                    while d < v_head_size {
                        unsafe {
                            let ov = _mm512_mul_ps(_mm512_loadu_ps(o_row.as_ptr().add(d)), va);
                            _mm512_storeu_ps(o_row.as_mut_ptr().add(d), ov);
                        }
                        d += 16;
                    }
                }
                let tile_sum = unsafe { exp_sub_max_sum_avx512(row_s, m_new) };
                m_vec[qi] = m_new;
                l_vec[qi] += tile_sum;
                if tile_sum != 0.0 {
                    any_nonzero = true;
                }
            }

            if any_nonzero {
                // Widen V tile F16 -> F32 once for all 16 queries, while
                // checking for any NaN/Inf (`v - v` is NaN iff non-finite).
                let mut bad = _mm512_setzero_ps();
                for ki in 0..tk {
                    let v_f16 =
                        t.v.f16_row(batch, kv_head, k_start + ki)
                            .expect("f16 V cache");
                    let dst = unsafe { flash_v.as_mut_ptr().add(ki * v_head_size) };
                    let mut d = 0usize;
                    while d < v_head_size {
                        unsafe {
                            let vv =
                                _mm512_cvtph_ps(_mm256_loadu_si256(v_f16.as_ptr().add(d).cast()));
                            bad = _mm512_add_ps(bad, _mm512_sub_ps(vv, vv));
                            _mm512_storeu_ps(dst.add(d), vv);
                        }
                        d += 16;
                    }
                }
                let has_non_finite_v = _mm512_cmp_ps_mask::<_CMP_UNORD_Q>(bad, bad) != 0;

                if has_non_finite_v {
                    // Fall back to exact two-pass softmax + `if p != 0.0`
                    // isolation for this 16-query block so neither
                    // within-tile nor cross-tile `0 * Inf` rescaling can
                    // diverge from the global-softmax reference.
                    fell_back_nonfinite_v = true;
                    break;
                }
                if v_head_size == 128 {
                    for qb in (0..BQ).step_by(2) {
                        let (o0, o1) = flash_o[qb * 128..(qb + 2) * 128].split_at_mut(128);
                        unsafe {
                            pv_2x128_f32_avx512(
                                o0,
                                o1,
                                &s_tile[qb][..tk],
                                &s_tile[qb + 1][..tk],
                                flash_v,
                                tk,
                            );
                        }
                    }
                } else if v_head_size == 64 {
                    for qb in (0..BQ).step_by(4) {
                        unsafe {
                            pv_4x64_f32_avx512(
                                &mut flash_o[qb * 64..(qb + 4) * 64],
                                &s_tile[qb][..tk],
                                &s_tile[qb + 1][..tk],
                                &s_tile[qb + 2][..tk],
                                &s_tile[qb + 3][..tk],
                                flash_v,
                                tk,
                            );
                        }
                    }
                } else {
                    for qi in 0..BQ {
                        let o_row = &mut flash_o[qi * v_head_size..(qi + 1) * v_head_size];
                        for (ki, &p) in s_tile[qi].iter().enumerate().take(tk) {
                            if p != 0.0 {
                                let vp = _mm512_set1_ps(p);
                                let v_row = unsafe { flash_v.as_ptr().add(ki * v_head_size) };
                                let mut d = 0usize;
                                while d < v_head_size {
                                    unsafe {
                                        let ov = _mm512_fmadd_ps(
                                            vp,
                                            _mm512_loadu_ps(v_row.add(d)),
                                            _mm512_loadu_ps(o_row.as_ptr().add(d)),
                                        );
                                        _mm512_storeu_ps(o_row.as_mut_ptr().add(d), ov);
                                    }
                                    d += 16;
                                }
                            }
                        }
                    }
                }
            }

            k_start += tk;
        }

        if fell_back_nonfinite_v {
            // Leave `r` unchanged so the exact two-pass 4-row loop computes
            // this 16-query block with global normalization.
            break;
        }

        // Finalize `O / l` into `output`.
        for qi in 0..BQ {
            let dst = out_row_mut(batch, r_heads[qi], r_queries[qi]);
            if m_vec[qi].is_nan() {
                dst.fill(f32::NAN);
            } else if l_vec[qi] > 0.0 && l_vec[qi].is_finite() {
                let inv_l = _mm512_set1_ps(1.0 / l_vec[qi]);
                let src = &flash_o[qi * v_head_size..(qi + 1) * v_head_size];
                let mut d = 0usize;
                while d < v_head_size {
                    unsafe {
                        _mm512_storeu_ps(
                            dst.as_mut_ptr().add(d),
                            _mm512_mul_ps(_mm512_loadu_ps(src.as_ptr().add(d)), inv_l),
                        );
                    }
                    d += 16;
                }
            } else {
                dst.fill(0.0);
            }
        }
        r += BQ;
    }
    r
}

#[target_feature(enable = "avx512f,avx2,fma,f16c")]
pub(super) unsafe fn run_range_f16_direct_avx512(
    t: &StorageTensors<'_>,
    cfg: &SdpaConfig,
    bias: &dyn AttnBias,
    range: std::ops::Range<usize>,
    out_base: *mut f32,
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
    let out_row_mut = |batch: usize, head: usize, query: usize| -> &mut [f32] {
        let off = t.y_row_offset(batch, head, query, v_head_size);
        // SAFETY: `range` owns strictly disjoint `(batch, head, query)` rows in `out_base`.
        unsafe { std::slice::from_raw_parts_mut(out_base.add(off), v_head_size) }
    };

    const BQ: usize = 16;
    let can_flash_tile = head_size > 0
        && v_head_size > 0
        && head_size <= 256
        && v_head_size <= 256
        && head_size.is_multiple_of(16)
        && v_head_size.is_multiple_of(16)
        && kv_seq >= 32;

    let mut q_stack = [0.0f32; 4 * 128];
    let mut q_heap = Vec::new();
    let q_scaled: &mut [f32] = if 4 * head_size <= q_stack.len() {
        &mut q_stack[..4 * head_size]
    } else {
        q_heap.resize(4 * head_size, 0.0);
        &mut q_heap
    };
    let mut scores_stack = [0.0f32; 4 * 256];
    let mut scores_heap = Vec::new();

    let mut seg_start = range.start;
    while seg_start < range.end {
        let index = seg_start / group_rows;
        let seg_end = range.end.min((index + 1) * group_rows);
        let batch = index / kv_heads;
        let kv_head = index % kv_heads;

        let mut r = seg_start;
        if t.q_seq == 1
            && simple_score
            && seg_start == index * group_rows
            && seg_end == (index + 1) * group_rows
            && (2..=8).contains(&group)
        {
            let (lo, hi) = if bounds.is_empty() {
                (0, kv_seq)
            } else {
                bounds[batch]
            };
            if unsafe {
                run_gqa_decode_f16_avx512(t, batch, kv_head, group, lo, hi, operand_scale, out_base)
            } {
                seg_start = seg_end;
                continue;
            }
        }
        if can_flash_tile && r + BQ <= seg_end {
            r = unsafe {
                run_flash_tiles_f16_avx512(
                    t,
                    cfg,
                    bias,
                    batch,
                    kv_head,
                    group,
                    group_rows,
                    r,
                    seg_end,
                    out_base,
                    bounds,
                    post_scale,
                    operand_scale,
                    has_bias,
                    simple_score,
                )
            };
        }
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
                let q_off = t.q_row_offset(batch, head, query, head_size);
                let dst = &mut q_scaled[i * head_size..(i + 1) * head_size];
                for col in 0..head_size {
                    dst[col] = t.q[q_off + col] * operand_scale;
                }
            }
            let b_span = b_hi.saturating_sub(b_lo);
            if b_span == 0 {
                for i in 0..4 {
                    out_row_mut(batch, r_heads[i], r_queries[i]).fill(0.0);
                }
                r += 4;
                continue;
            }
            let scores: &mut [f32] = if 4 * b_span <= scores_stack.len() {
                &mut scores_stack[..4 * b_span]
            } else {
                scores_heap.resize(4 * b_span, 0.0);
                &mut scores_heap
            };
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
                    let dots =
                        unsafe { dot4_f32_f16_scaled_avx512(q0, q1, q2, q3, k_f16, operand_scale) };
                    let idx = key - b_lo;
                    s0[idx] = dots[0];
                    s1[idx] = dots[1];
                    s2[idx] = dots[2];
                    s3[idx] = dots[3];
                }
            } else {
                for key in b_lo..b_hi {
                    let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                    let dots =
                        unsafe { dot4_f32_f16_scaled_avx512(q0, q1, q2, q3, k_f16, operand_scale) };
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
                    unsafe { softmax_in_place_avx512(&mut score_rows[i][lo - b_lo..hi - b_lo]) };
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
            // SAFETY: the 4 `(batch, r_heads[i], r_queries[i])` rows are strictly distinct
            // consecutive entries in `range`, so their output slices do not alias.
            let (o0, o1, o2, o3) = unsafe {
                (
                    std::slice::from_raw_parts_mut(
                        out_base.add(t.y_row_offset(batch, r_heads[0], r_queries[0], v_head_size)),
                        v_head_size,
                    ),
                    std::slice::from_raw_parts_mut(
                        out_base.add(t.y_row_offset(batch, r_heads[1], r_queries[1], v_head_size)),
                        v_head_size,
                    ),
                    std::slice::from_raw_parts_mut(
                        out_base.add(t.y_row_offset(batch, r_heads[2], r_queries[2], v_head_size)),
                        v_head_size,
                    ),
                    std::slice::from_raw_parts_mut(
                        out_base.add(t.y_row_offset(batch, r_heads[3], r_queries[3], v_head_size)),
                        v_head_size,
                    ),
                )
            };
            o0.fill(0.0);
            o1.fill(0.0);
            o2.fill(0.0);
            o3.fill(0.0);
            for key in b_lo..b_hi {
                let idx = key - b_lo;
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
            let out_row = out_row_mut(batch, head, query);
            out_row.fill(0.0);
            if span == 0 {
                continue;
            }
            let q_off = t.q_row_offset(batch, head, query, head_size);
            for col in 0..head_size {
                q_scaled[col] = t.q[q_off + col] * operand_scale;
            }
            let q_row = &q_scaled[..head_size];
            let scores: &mut [f32] = if span <= scores_stack.len() {
                &mut scores_stack[..span]
            } else {
                scores_heap.resize(span, 0.0);
                &mut scores_heap
            };
            if simple_score {
                for key in lo..hi {
                    let k_f16 = t.k.f16_row(batch, kv_head, key).expect("f16 K cache");
                    scores[key - lo] =
                        unsafe { dot_f32_f16_scaled_avx512(q_row, k_f16, operand_scale) };
                }
            } else {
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
                    scores[key - lo] = score;
                }
            }
            unsafe { softmax_in_place_avx512(&mut scores[..span]) };
            for key in lo..hi {
                let prob = scores[key - lo];
                if prob != 0.0 {
                    let v_f16 = t.v.f16_row(batch, kv_head, key).expect("f16 V cache");
                    unsafe { axpy_f32_f16_avx512(out_row, prob, v_f16) };
                }
            }
        }
        seg_start = seg_end;
    }
}

/// AVX-512 4×4 `QK^T` microkernel over pre-widened F32 `Q` and `K` tiles
/// (`head_size` multiple of 16): 16 ZMM accumulators, 4 Q loads + 4 K loads
/// per 16 FMAs, zero F16 conversions inside the inner loop.
#[inline]
#[target_feature(enable = "avx512f,avx2,fma")]
unsafe fn qk_4x4_f32_avx512(
    q_base: *const f32,
    k_base: *const f32,
    head_size: usize,
) -> [[f32; 4]; 4] {
    use std::arch::x86_64::*;
    let zero = _mm512_setzero_ps();
    let mut a = [[zero; 4]; 4];
    let mut d = 0usize;
    unsafe {
        while d + 16 <= head_size {
            let k0 = _mm512_loadu_ps(k_base.add(d));
            let k1 = _mm512_loadu_ps(k_base.add(head_size + d));
            let k2 = _mm512_loadu_ps(k_base.add(2 * head_size + d));
            let k3 = _mm512_loadu_ps(k_base.add(3 * head_size + d));

            let q0 = _mm512_loadu_ps(q_base.add(d));
            a[0][0] = _mm512_fmadd_ps(q0, k0, a[0][0]);
            a[0][1] = _mm512_fmadd_ps(q0, k1, a[0][1]);
            a[0][2] = _mm512_fmadd_ps(q0, k2, a[0][2]);
            a[0][3] = _mm512_fmadd_ps(q0, k3, a[0][3]);

            let q1 = _mm512_loadu_ps(q_base.add(head_size + d));
            a[1][0] = _mm512_fmadd_ps(q1, k0, a[1][0]);
            a[1][1] = _mm512_fmadd_ps(q1, k1, a[1][1]);
            a[1][2] = _mm512_fmadd_ps(q1, k2, a[1][2]);
            a[1][3] = _mm512_fmadd_ps(q1, k3, a[1][3]);

            let q2 = _mm512_loadu_ps(q_base.add(2 * head_size + d));
            a[2][0] = _mm512_fmadd_ps(q2, k0, a[2][0]);
            a[2][1] = _mm512_fmadd_ps(q2, k1, a[2][1]);
            a[2][2] = _mm512_fmadd_ps(q2, k2, a[2][2]);
            a[2][3] = _mm512_fmadd_ps(q2, k3, a[2][3]);

            let q3 = _mm512_loadu_ps(q_base.add(3 * head_size + d));
            a[3][0] = _mm512_fmadd_ps(q3, k0, a[3][0]);
            a[3][1] = _mm512_fmadd_ps(q3, k1, a[3][1]);
            a[3][2] = _mm512_fmadd_ps(q3, k2, a[3][2]);
            a[3][3] = _mm512_fmadd_ps(q3, k3, a[3][3]);
            d += 16;
        }
    }
    let mut out = [[0.0f32; 4]; 4];
    for qi in 0..4 {
        out[qi] = unsafe { hsum4_512_to_f32x4(a[qi][0], a[qi][1], a[qi][2], a[qi][3]) };
    }
    out
}

/// AVX-512 register-resident `PV` update for 2 queries over a `tk`-key F32 `V`
/// tile when `v_head_size == 128` (16 ZMM accumulators stay in registers across
/// all `tk` keys, zero L1 writes in the inner loop).
#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn pv_2x128_f32_avx512(
    o0: &mut [f32],
    o1: &mut [f32],
    p0: &[f32],
    p1: &[f32],
    v_tile: &[f32],
    tk: usize,
) {
    use std::arch::x86_64::*;
    unsafe {
        let mut r0 = [
            _mm512_loadu_ps(o0.as_ptr()),
            _mm512_loadu_ps(o0.as_ptr().add(16)),
            _mm512_loadu_ps(o0.as_ptr().add(32)),
            _mm512_loadu_ps(o0.as_ptr().add(48)),
            _mm512_loadu_ps(o0.as_ptr().add(64)),
            _mm512_loadu_ps(o0.as_ptr().add(80)),
            _mm512_loadu_ps(o0.as_ptr().add(96)),
            _mm512_loadu_ps(o0.as_ptr().add(112)),
        ];
        let mut r1 = [
            _mm512_loadu_ps(o1.as_ptr()),
            _mm512_loadu_ps(o1.as_ptr().add(16)),
            _mm512_loadu_ps(o1.as_ptr().add(32)),
            _mm512_loadu_ps(o1.as_ptr().add(48)),
            _mm512_loadu_ps(o1.as_ptr().add(64)),
            _mm512_loadu_ps(o1.as_ptr().add(80)),
            _mm512_loadu_ps(o1.as_ptr().add(96)),
            _mm512_loadu_ps(o1.as_ptr().add(112)),
        ];
        let v_ptr = v_tile.as_ptr();
        for ki in 0..tk {
            let w0 = *p0.get_unchecked(ki);
            let w1 = *p1.get_unchecked(ki);
            if w0 == 0.0 && w1 == 0.0 {
                continue;
            }
            let vp0 = _mm512_set1_ps(w0);
            let vp1 = _mm512_set1_ps(w1);
            let row = v_ptr.add(ki * 128);
            for c in 0..8 {
                let vv = _mm512_loadu_ps(row.add(c * 16));
                r0[c] = _mm512_fmadd_ps(vp0, vv, r0[c]);
                r1[c] = _mm512_fmadd_ps(vp1, vv, r1[c]);
            }
        }
        for c in 0..8 {
            _mm512_storeu_ps(o0.as_mut_ptr().add(c * 16), r0[c]);
            _mm512_storeu_ps(o1.as_mut_ptr().add(c * 16), r1[c]);
        }
    }
}

#[inline]
#[target_feature(enable = "avx512f,fma")]
unsafe fn pv_4x64_f32_avx512(
    o_tile: &mut [f32],
    p0: &[f32],
    p1: &[f32],
    p2: &[f32],
    p3: &[f32],
    v_tile: &[f32],
    tk: usize,
) {
    use std::arch::x86_64::*;
    debug_assert!(o_tile.len() >= 4 * 64);
    unsafe {
        let mut r = [[_mm512_setzero_ps(); 4]; 4];
        for (qi, row) in r.iter_mut().enumerate() {
            let op = o_tile.as_ptr().add(qi * 64);
            *row = [
                _mm512_loadu_ps(op),
                _mm512_loadu_ps(op.add(16)),
                _mm512_loadu_ps(op.add(32)),
                _mm512_loadu_ps(op.add(48)),
            ];
        }
        let v_ptr = v_tile.as_ptr();
        for ki in 0..tk {
            let w0 = *p0.get_unchecked(ki);
            let w1 = *p1.get_unchecked(ki);
            let w2 = *p2.get_unchecked(ki);
            let w3 = *p3.get_unchecked(ki);
            if w0 == 0.0 && w1 == 0.0 && w2 == 0.0 && w3 == 0.0 {
                continue;
            }
            let vp = v_ptr.add(ki * 64);
            let v0 = _mm512_loadu_ps(vp);
            let v1 = _mm512_loadu_ps(vp.add(16));
            let v2 = _mm512_loadu_ps(vp.add(32));
            let v3 = _mm512_loadu_ps(vp.add(48));
            for (row, w) in r.iter_mut().zip([w0, w1, w2, w3]) {
                if w != 0.0 {
                    let vw = _mm512_set1_ps(w);
                    row[0] = _mm512_fmadd_ps(vw, v0, row[0]);
                    row[1] = _mm512_fmadd_ps(vw, v1, row[1]);
                    row[2] = _mm512_fmadd_ps(vw, v2, row[2]);
                    row[3] = _mm512_fmadd_ps(vw, v3, row[3]);
                }
            }
        }
        for (qi, row) in r.iter().enumerate() {
            let op = o_tile.as_mut_ptr().add(qi * 64);
            _mm512_storeu_ps(op, row[0]);
            _mm512_storeu_ps(op.add(16), row[1]);
            _mm512_storeu_ps(op.add(32), row[2]);
            _mm512_storeu_ps(op.add(48), row[3]);
        }
    }
}
