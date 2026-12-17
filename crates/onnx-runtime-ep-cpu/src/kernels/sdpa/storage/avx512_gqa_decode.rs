//! x86_64 AVX-512+FMA+F16C GQA single-token decode kernels (`D=64`, `D=128`,
//! FP16 and FP32 KV caches).
use super::StorageTensors;
use super::avx512::softmax_in_place_avx512;

#[target_feature(enable = "avx512f,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_gqa_decode_d64_f16_avx512(
    t: &StorageTensors<'_>,
    batch: usize,
    kv_head: usize,
    group: usize,
    lo: usize,
    hi: usize,
    operand_scale: f32,
    k_past: Option<&[u16]>,
    k_cur: Option<&[u16]>,
    v_past: Option<&[u16]>,
    v_cur: Option<&[u16]>,
    out_base: *mut f32,
) {
    use std::arch::x86_64::*;
    const D: usize = 64;
    let span = hi.saturating_sub(lo);
    let first_head = kv_head * group;
    if span == 0 {
        for g in 0..group {
            let off = t.y_row_offset(batch, first_head + g, 0, D);
            unsafe { std::slice::from_raw_parts_mut(out_base.add(off), D).fill(0.0) };
        }
        return;
    }
    let past_seq = t.k.past_seq();
    let vscale = _mm512_set1_ps(operand_scale);
    let mut q_scaled = [[0.0f32; D]; 8];
    for (g, q_row) in q_scaled.iter_mut().enumerate().take(group) {
        let q_off = t.q_row_offset(batch, first_head + g, 0, D);
        let qp = unsafe { t.q.as_ptr().add(q_off) };
        let dst = q_row.as_mut_ptr();
        unsafe {
            _mm512_storeu_ps(dst, _mm512_mul_ps(_mm512_loadu_ps(qp), vscale));
            _mm512_storeu_ps(
                dst.add(16),
                _mm512_mul_ps(_mm512_loadu_ps(qp.add(16)), vscale),
            );
            _mm512_storeu_ps(
                dst.add(32),
                _mm512_mul_ps(_mm512_loadu_ps(qp.add(32)), vscale),
            );
            _mm512_storeu_ps(
                dst.add(48),
                _mm512_mul_ps(_mm512_loadu_ps(qp.add(48)), vscale),
            );
        }
    }
    let mut scores_stack = [std::mem::MaybeUninit::<f32>::uninit(); 8 * 512];
    let mut scores_heap = Vec::new();
    let scores_ptr: *mut f32 = if group * span <= scores_stack.len() {
        scores_stack.as_mut_ptr().cast::<f32>()
    } else {
        scores_heap.resize(group * span, 0.0);
        scores_heap.as_mut_ptr()
    };

    let dot_k_segment = |k_slice: &[u16], key_base: usize, count: usize| {
        let k_ptr = k_slice.as_ptr();
        for i in 0..count {
            let rp = unsafe { k_ptr.add(i * D) };
            let k0 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.cast()) }),
                vscale,
            );
            let k1 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(16).cast()) }),
                vscale,
            );
            let k2 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(32).cast()) }),
                vscale,
            );
            let k3 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(48).cast()) }),
                vscale,
            );
            let s_idx = key_base + i - lo;
            for (g, q_row) in q_scaled.iter().enumerate().take(group) {
                let qp = q_row.as_ptr();
                let a0 = _mm512_mul_ps(unsafe { _mm512_loadu_ps(qp) }, k0);
                let a1 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(16)) }, k1, a0);
                let a2 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(32)) }, k2, a1);
                let a3 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(48)) }, k3, a2);
                unsafe {
                    scores_ptr
                        .add(g * span + s_idx)
                        .write(_mm512_reduce_add_ps(a3))
                };
            }
        }
    };
    if let Some(kp) = k_past
        && lo < past_seq
    {
        let p_hi = hi.min(past_seq);
        dot_k_segment(&kp[lo * D..p_hi * D], lo, p_hi - lo);
    }
    if let Some(kc) = k_cur
        && hi > past_seq
    {
        let c_lo = lo.max(past_seq);
        let c_off = c_lo - past_seq;
        dot_k_segment(&kc[c_off * D..(hi - past_seq) * D], c_lo, hi - c_lo);
    }
    // SAFETY: `dot_k_segment` initialized every element in `0..group * span`.
    let scores = unsafe { std::slice::from_raw_parts_mut(scores_ptr, group * span) };

    for g in 0..group {
        unsafe { softmax_in_place_avx512(&mut scores[g * span..(g + 1) * span]) };
    }

    let mut o_buf = [[0.0f32; D]; 8];
    let mut acc_v_segment = |v_slice: &[u16], key_base: usize, count: usize| {
        let v_ptr = v_slice.as_ptr();
        for i in 0..count {
            let s_idx = key_base + i - lo;
            let rp = unsafe { v_ptr.add(i * D) };
            let v0 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.cast()) });
            let v1 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(16).cast()) });
            let v2 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(32).cast()) });
            let v3 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(48).cast()) });
            for g in 0..group {
                let p = scores[g * span + s_idx];
                if p != 0.0 {
                    let vp = _mm512_set1_ps(p);
                    let op = o_buf[g].as_mut_ptr();
                    unsafe {
                        _mm512_storeu_ps(op, _mm512_fmadd_ps(vp, v0, _mm512_loadu_ps(op)));
                        _mm512_storeu_ps(
                            op.add(16),
                            _mm512_fmadd_ps(vp, v1, _mm512_loadu_ps(op.add(16))),
                        );
                        _mm512_storeu_ps(
                            op.add(32),
                            _mm512_fmadd_ps(vp, v2, _mm512_loadu_ps(op.add(32))),
                        );
                        _mm512_storeu_ps(
                            op.add(48),
                            _mm512_fmadd_ps(vp, v3, _mm512_loadu_ps(op.add(48))),
                        );
                    }
                }
            }
        }
    };
    if let Some(vp) = v_past
        && lo < past_seq
    {
        let p_hi = hi.min(past_seq);
        acc_v_segment(&vp[lo * D..p_hi * D], lo, p_hi - lo);
    }
    if let Some(vc) = v_cur
        && hi > past_seq
    {
        let c_lo = lo.max(past_seq);
        let c_off = c_lo - past_seq;
        acc_v_segment(&vc[c_off * D..(hi - past_seq) * D], c_lo, hi - c_lo);
    }

    for (g, o_row) in o_buf.iter().enumerate().take(group) {
        let off = t.y_row_offset(batch, first_head + g, 0, D);
        unsafe { std::ptr::copy_nonoverlapping(o_row.as_ptr(), out_base.add(off), D) };
    }
}

#[target_feature(enable = "avx512f,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
unsafe fn run_gqa_decode_d128_f16_avx512(
    t: &StorageTensors<'_>,
    batch: usize,
    kv_head: usize,
    group: usize,
    lo: usize,
    hi: usize,
    operand_scale: f32,
    k_past: Option<&[u16]>,
    k_cur: Option<&[u16]>,
    v_past: Option<&[u16]>,
    v_cur: Option<&[u16]>,
    out_base: *mut f32,
) {
    use std::arch::x86_64::*;
    const D: usize = 128;
    let span = hi.saturating_sub(lo);
    let first_head = kv_head * group;
    if span == 0 {
        for g in 0..group {
            let off = t.y_row_offset(batch, first_head + g, 0, D);
            unsafe { std::slice::from_raw_parts_mut(out_base.add(off), D).fill(0.0) };
        }
        return;
    }
    let past_seq = t.k.past_seq();
    let vscale = _mm512_set1_ps(operand_scale);
    let mut q_scaled = [[0.0f32; D]; 8];
    for (g, q_row) in q_scaled.iter_mut().enumerate().take(group) {
        let q_off = t.q_row_offset(batch, first_head + g, 0, D);
        let qp = unsafe { t.q.as_ptr().add(q_off) };
        let dst = q_row.as_mut_ptr();
        for c in 0..8 {
            unsafe {
                _mm512_storeu_ps(
                    dst.add(c * 16),
                    _mm512_mul_ps(_mm512_loadu_ps(qp.add(c * 16)), vscale),
                );
            }
        }
    }
    let mut scores_stack = [std::mem::MaybeUninit::<f32>::uninit(); 8 * 512];
    let mut scores_heap = Vec::new();
    let scores_ptr: *mut f32 = if group * span <= scores_stack.len() {
        scores_stack.as_mut_ptr().cast::<f32>()
    } else {
        scores_heap.resize(group * span, 0.0);
        scores_heap.as_mut_ptr()
    };

    let dot_k_segment = |k_slice: &[u16], key_base: usize, count: usize| {
        let k_ptr = k_slice.as_ptr();
        for i in 0..count {
            let rp = unsafe { k_ptr.add(i * D) };
            let k0 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.cast()) }),
                vscale,
            );
            let k1 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(16).cast()) }),
                vscale,
            );
            let k2 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(32).cast()) }),
                vscale,
            );
            let k3 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(48).cast()) }),
                vscale,
            );
            let k4 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(64).cast()) }),
                vscale,
            );
            let k5 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(80).cast()) }),
                vscale,
            );
            let k6 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(96).cast()) }),
                vscale,
            );
            let k7 = _mm512_mul_ps(
                _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(112).cast()) }),
                vscale,
            );
            let s_idx = key_base + i - lo;
            for (g, q_row) in q_scaled.iter().enumerate().take(group) {
                let qp = q_row.as_ptr();
                let mut a0 = _mm512_mul_ps(unsafe { _mm512_loadu_ps(qp) }, k0);
                let mut a1 = _mm512_mul_ps(unsafe { _mm512_loadu_ps(qp.add(16)) }, k1);
                a0 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(32)) }, k2, a0);
                a1 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(48)) }, k3, a1);
                a0 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(64)) }, k4, a0);
                a1 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(80)) }, k5, a1);
                a0 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(96)) }, k6, a0);
                a1 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(112)) }, k7, a1);
                unsafe {
                    scores_ptr
                        .add(g * span + s_idx)
                        .write(_mm512_reduce_add_ps(_mm512_add_ps(a0, a1)));
                }
            }
        }
    };
    if let Some(kp) = k_past
        && lo < past_seq
    {
        let p_hi = hi.min(past_seq);
        dot_k_segment(&kp[lo * D..p_hi * D], lo, p_hi - lo);
    }
    if let Some(kc) = k_cur
        && hi > past_seq
    {
        let c_lo = lo.max(past_seq);
        let c_off = c_lo - past_seq;
        dot_k_segment(&kc[c_off * D..(hi - past_seq) * D], c_lo, hi - c_lo);
    }
    // SAFETY: `dot_k_segment` initialized every element in `0..group * span`.
    let scores = unsafe { std::slice::from_raw_parts_mut(scores_ptr, group * span) };

    for g in 0..group {
        unsafe { softmax_in_place_avx512(&mut scores[g * span..(g + 1) * span]) };
    }

    let mut o_buf = [[0.0f32; D]; 8];
    let mut acc_v_segment = |v_slice: &[u16], key_base: usize, count: usize| {
        let v_ptr = v_slice.as_ptr();
        for i in 0..count {
            let s_idx = key_base + i - lo;
            let rp = unsafe { v_ptr.add(i * D) };
            let v0 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.cast()) });
            let v1 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(16).cast()) });
            let v2 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(32).cast()) });
            let v3 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(48).cast()) });
            let v4 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(64).cast()) });
            let v5 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(80).cast()) });
            let v6 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(96).cast()) });
            let v7 = _mm512_cvtph_ps(unsafe { _mm256_loadu_si256(rp.add(112).cast()) });
            for g in 0..group {
                let p = scores[g * span + s_idx];
                if p != 0.0 {
                    let vp = _mm512_set1_ps(p);
                    let op = o_buf[g].as_mut_ptr();
                    unsafe {
                        _mm512_storeu_ps(op, _mm512_fmadd_ps(vp, v0, _mm512_loadu_ps(op)));
                        _mm512_storeu_ps(
                            op.add(16),
                            _mm512_fmadd_ps(vp, v1, _mm512_loadu_ps(op.add(16))),
                        );
                        _mm512_storeu_ps(
                            op.add(32),
                            _mm512_fmadd_ps(vp, v2, _mm512_loadu_ps(op.add(32))),
                        );
                        _mm512_storeu_ps(
                            op.add(48),
                            _mm512_fmadd_ps(vp, v3, _mm512_loadu_ps(op.add(48))),
                        );
                        _mm512_storeu_ps(
                            op.add(64),
                            _mm512_fmadd_ps(vp, v4, _mm512_loadu_ps(op.add(64))),
                        );
                        _mm512_storeu_ps(
                            op.add(80),
                            _mm512_fmadd_ps(vp, v5, _mm512_loadu_ps(op.add(80))),
                        );
                        _mm512_storeu_ps(
                            op.add(96),
                            _mm512_fmadd_ps(vp, v6, _mm512_loadu_ps(op.add(96))),
                        );
                        _mm512_storeu_ps(
                            op.add(112),
                            _mm512_fmadd_ps(vp, v7, _mm512_loadu_ps(op.add(112))),
                        );
                    }
                }
            }
        }
    };
    if let Some(vp) = v_past
        && lo < past_seq
    {
        let p_hi = hi.min(past_seq);
        acc_v_segment(&vp[lo * D..p_hi * D], lo, p_hi - lo);
    }
    if let Some(vc) = v_cur
        && hi > past_seq
    {
        let c_lo = lo.max(past_seq);
        let c_off = c_lo - past_seq;
        acc_v_segment(&vc[c_off * D..(hi - past_seq) * D], c_lo, hi - c_lo);
    }

    for (g, o_row) in o_buf.iter().enumerate().take(group) {
        let off = t.y_row_offset(batch, first_head + g, 0, D);
        unsafe { std::ptr::copy_nonoverlapping(o_row.as_ptr(), out_base.add(off), D) };
    }
}

#[target_feature(enable = "avx512f,avx2,fma")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn run_gqa_decode_f32_avx512(
    t: &StorageTensors<'_>,
    batch: usize,
    kv_head: usize,
    group: usize,
    lo: usize,
    hi: usize,
    operand_scale: f32,
    out_base: *mut f32,
) {
    use std::arch::x86_64::*;
    let d = t.k.shape()[3];
    debug_assert!(d > 0 && d <= 256 && d.is_multiple_of(16) && (1..=8).contains(&group));
    let span = hi.saturating_sub(lo);
    let first_head = kv_head * group;
    if span == 0 {
        for g in 0..group {
            let off = t.y_row_offset(batch, first_head + g, 0, d);
            unsafe { std::slice::from_raw_parts_mut(out_base.add(off), d).fill(0.0) };
        }
        return;
    }
    let Some(k_slices) = t.k.f32_head_slices(batch, kv_head) else {
        return;
    };
    let Some(v_slices) = t.v.f32_head_slices(batch, kv_head) else {
        return;
    };
    let past_seq = t.k.past_seq();
    let chunks = d / 16;
    let vscale = _mm512_set1_ps(operand_scale);
    let mut q_scaled = [[0.0f32; 256]; 8];
    for (g, q_row) in q_scaled.iter_mut().enumerate().take(group) {
        let q_off = t.q_row_offset(batch, first_head + g, 0, d);
        let qp = unsafe { t.q.as_ptr().add(q_off) };
        let dst = q_row.as_mut_ptr();
        for c in 0..chunks {
            unsafe {
                _mm512_storeu_ps(
                    dst.add(c * 16),
                    _mm512_mul_ps(_mm512_loadu_ps(qp.add(c * 16)), vscale),
                );
            }
        }
    }
    let mut scores_stack = [std::mem::MaybeUninit::<f32>::uninit(); 8 * 512];
    let mut scores_heap = Vec::new();
    let scores_ptr: *mut f32 = if group * span <= scores_stack.len() {
        scores_stack.as_mut_ptr().cast::<f32>()
    } else {
        scores_heap.resize(group * span, 0.0);
        scores_heap.as_mut_ptr()
    };

    let dot_k_segment = |k_slice: &[f32], key_base: usize, count: usize| {
        let k_ptr = k_slice.as_ptr();
        for i in 0..count {
            let rp = unsafe { k_ptr.add(i * d) };
            let s_idx = key_base + i - lo;
            for (g, q_row) in q_scaled.iter().enumerate().take(group) {
                let qp = q_row.as_ptr();
                let mut a0 = _mm512_setzero_ps();
                let mut a1 = _mm512_setzero_ps();
                let mut c = 0usize;
                while c + 2 <= chunks {
                    let k0 = _mm512_mul_ps(unsafe { _mm512_loadu_ps(rp.add(c * 16)) }, vscale);
                    let k1 =
                        _mm512_mul_ps(unsafe { _mm512_loadu_ps(rp.add((c + 1) * 16)) }, vscale);
                    a0 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(c * 16)) }, k0, a0);
                    a1 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add((c + 1) * 16)) }, k1, a1);
                    c += 2;
                }
                if c < chunks {
                    let k0 = _mm512_mul_ps(unsafe { _mm512_loadu_ps(rp.add(c * 16)) }, vscale);
                    a0 = _mm512_fmadd_ps(unsafe { _mm512_loadu_ps(qp.add(c * 16)) }, k0, a0);
                }
                unsafe {
                    scores_ptr
                        .add(g * span + s_idx)
                        .write(_mm512_reduce_add_ps(_mm512_add_ps(a0, a1)));
                }
            }
        }
    };
    if let Some(kp) = k_slices.past
        && lo < past_seq
    {
        let p_hi = hi.min(past_seq);
        dot_k_segment(&kp[lo * d..p_hi * d], lo, p_hi - lo);
    }
    if let Some(kc) = k_slices.cur
        && hi > past_seq
    {
        let c_lo = lo.max(past_seq);
        let c_off = c_lo - past_seq;
        dot_k_segment(&kc[c_off * d..(hi - past_seq) * d], c_lo, hi - c_lo);
    }
    // SAFETY: `dot_k_segment` initialized every element in `0..group * span`.
    let scores = unsafe { std::slice::from_raw_parts_mut(scores_ptr, group * span) };

    for g in 0..group {
        unsafe { softmax_in_place_avx512(&mut scores[g * span..(g + 1) * span]) };
    }

    let mut o_buf = [[0.0f32; 256]; 8];
    let mut acc_v_segment = |v_slice: &[f32], key_base: usize, count: usize| {
        let v_ptr = v_slice.as_ptr();
        for i in 0..count {
            let s_idx = key_base + i - lo;
            let rp = unsafe { v_ptr.add(i * d) };
            for (g, o_row) in o_buf.iter_mut().enumerate().take(group) {
                let p = scores[g * span + s_idx];
                if p != 0.0 {
                    let vp = _mm512_set1_ps(p);
                    let op = o_row.as_mut_ptr();
                    for c in 0..chunks {
                        unsafe {
                            let v_vec = _mm512_loadu_ps(rp.add(c * 16));
                            _mm512_storeu_ps(
                                op.add(c * 16),
                                _mm512_fmadd_ps(vp, v_vec, _mm512_loadu_ps(op.add(c * 16))),
                            );
                        }
                    }
                }
            }
        }
    };
    if let Some(vp) = v_slices.past
        && lo < past_seq
    {
        let p_hi = hi.min(past_seq);
        acc_v_segment(&vp[lo * d..p_hi * d], lo, p_hi - lo);
    }
    if let Some(vc) = v_slices.cur
        && hi > past_seq
    {
        let c_lo = lo.max(past_seq);
        let c_off = c_lo - past_seq;
        acc_v_segment(&vc[c_off * d..(hi - past_seq) * d], c_lo, hi - c_lo);
    }
    for (g, o_row) in o_buf.iter().enumerate().take(group) {
        let off = t.y_row_offset(batch, first_head + g, 0, d);
        unsafe { std::ptr::copy_nonoverlapping(o_row.as_ptr(), out_base.add(off), d) };
    }
}

#[target_feature(enable = "avx512f,avx2,fma,f16c")]
#[allow(clippy::too_many_arguments)]
pub(super) unsafe fn run_gqa_decode_f16_avx512(
    t: &StorageTensors<'_>,
    batch: usize,
    kv_head: usize,
    group: usize,
    lo: usize,
    hi: usize,
    operand_scale: f32,
    out_base: *mut f32,
) -> bool {
    let [_, _, _, head_size] = t.k.shape();
    let v_head_size = t.v.shape()[3];
    if group == 0 || group > 8 || head_size != v_head_size || (head_size != 64 && head_size != 128)
    {
        return false;
    }
    let Some(k_slices) = t.k.f16_head_slices(batch, kv_head) else {
        return false;
    };
    let Some(v_slices) = t.v.f16_head_slices(batch, kv_head) else {
        return false;
    };
    if head_size == 64 {
        unsafe {
            run_gqa_decode_d64_f16_avx512(
                t,
                batch,
                kv_head,
                group,
                lo,
                hi,
                operand_scale,
                k_slices.past,
                k_slices.cur,
                v_slices.past,
                v_slices.cur,
                out_base,
            );
        }
    } else {
        unsafe {
            run_gqa_decode_d128_f16_avx512(
                t,
                batch,
                kv_head,
                group,
                lo,
                hi,
                operand_scale,
                k_slices.past,
                k_slices.cur,
                v_slices.past,
                v_slices.cur,
                out_base,
            );
        }
    }
    true
}
