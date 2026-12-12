//! Four independent encoded rows share one sequential activation traversal.
//! SIMD lanes are outputs, never partial K reductions: the accumulator survives
//! every quantization block and each multiplication/addition rounds separately.
use super::Bank;
use onnx_runtime_ir::dequantize_packed::Format;
use std::arch::aarch64::*;

/// Helper: transpose 4x4 f32 vectors (4 rows x 4 k-elements) and accumulate
/// into `acc` in strict sequential non-FMA order (`acc = acc + col[j] * x[j]`).
#[inline]
#[target_feature(enable = "neon")]
unsafe fn accum_4x4(
    mut acc: float32x4_t,
    w0: float32x4_t,
    w1: float32x4_t,
    w2: float32x4_t,
    w3: float32x4_t,
    values: float32x4_t,
) -> float32x4_t {
    let t0 = vtrn1q_f32(w0, w1);
    let t1 = vtrn2q_f32(w0, w1);
    let t2 = vtrn1q_f32(w2, w3);
    let t3 = vtrn2q_f32(w2, w3);
    let c0 = vcombine_f32(vget_low_f32(t0), vget_low_f32(t2));
    let c1 = vcombine_f32(vget_low_f32(t1), vget_low_f32(t3));
    let c2 = vcombine_f32(vget_high_f32(t0), vget_high_f32(t2));
    let c3 = vcombine_f32(vget_high_f32(t1), vget_high_f32(t3));
    acc = vaddq_f32(acc, vmulq_laneq_f32::<0>(c0, values));
    acc = vaddq_f32(acc, vmulq_laneq_f32::<1>(c1, values));
    acc = vaddq_f32(acc, vmulq_laneq_f32::<2>(c2, values));
    vaddq_f32(acc, vmulq_laneq_f32::<3>(c3, values))
}

/// Extract Q4_K subblock integer scale and min (6-bit each) without re-decoding d/dmin.
#[inline(always)]
unsafe fn q4k_subblock_sm(b: *const u8, j: usize) -> (f32, f32) {
    unsafe {
        let (sc, m) = if j < 4 {
            ((*b.add(4 + j)) & 63, (*b.add(8 + j)) & 63)
        } else {
            let s_lo = *b.add(4 + j - 4);
            let m_lo = *b.add(8 + j - 4);
            let hi = *b.add(12 + j - 4);
            (
                (hi & 15) | ((s_lo >> 6) << 4),
                (hi >> 4) | ((m_lo >> 6) << 4),
            )
        };
        (sc as f32, m as f32)
    }
}

#[inline]
#[target_feature(enable = "neon,fp16")]
unsafe fn decode_f16_pair_hw(b: *const u8) -> (f32, f32) {
    unsafe {
        let bits = [
            u16::from_le_bytes([*b, *b.add(1)]),
            u16::from_le_bytes([*b.add(2), *b.add(3)]),
            0,
            0,
        ];
        let v = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(bits.as_ptr())));
        (vgetq_lane_f32::<0>(v), vgetq_lane_f32::<1>(v))
    }
}

/// Direct NEON+FP16 register-decoded Q4_K 8-row projection (two independent
/// 4-row accumulators sharing each activation vector load), bit-identical to
/// `Bank::dot` (non-FMA IEEE-754 `d_sc * q - dmin_m` and sequential `acc + w * x`).
#[target_feature(enable = "neon,fp16")]
unsafe fn project_q4_k_fp16(bank: &Bank<'_>, first: usize, input: &[f32], output: &mut [f32]) {
    let blocks = bank.depth / 256;
    let row_stride = blocks * 144;
    let full8 = output.len() / 8 * 8;
    let full4 = output.len() / 4 * 4;
    let base = bank.data.as_ptr();
    let mask_lo = vdupq_n_u8(0x0f);
    unsafe {
        for row in (0..full8).step_by(8) {
            let r0 = base.add((first + row) * row_stride);
            let r1 = base.add((first + row + 1) * row_stride);
            let r2 = base.add((first + row + 2) * row_stride);
            let r3 = base.add((first + row + 3) * row_stride);
            let r4 = base.add((first + row + 4) * row_stride);
            let r5 = base.add((first + row + 5) * row_stride);
            let r6 = base.add((first + row + 6) * row_stride);
            let r7 = base.add((first + row + 7) * row_stride);
            let mut acc_a = vdupq_n_f32(0.);
            let mut acc_b = vdupq_n_f32(0.);
            for block in 0..blocks {
                let b0 = r0.add(block * 144);
                let b1 = r1.add(block * 144);
                let b2 = r2.add(block * 144);
                let b3 = r3.add(block * 144);
                let b4 = r4.add(block * 144);
                let b5 = r5.add(block * 144);
                let b6 = r6.add(block * 144);
                let b7 = r7.add(block * 144);
                let (d0, dm0) = decode_f16_pair_hw(b0);
                let (d1, dm1) = decode_f16_pair_hw(b1);
                let (d2, dm2) = decode_f16_pair_hw(b2);
                let (d3, dm3) = decode_f16_pair_hw(b3);
                let (d4, dm4) = decode_f16_pair_hw(b4);
                let (d5, dm5) = decode_f16_pair_hw(b5);
                let (d6, dm6) = decode_f16_pair_hw(b6);
                let (d7, dm7) = decode_f16_pair_hw(b7);
                let xb = input.as_ptr().add(block * 256);
                for pair in 0..4 {
                    let (sc, mn) = q4k_subblock_sm(b0, pair * 2);
                    let (d0_lo, m0_lo) = (d0 * sc, dm0 * mn);
                    let (sc, mn) = q4k_subblock_sm(b1, pair * 2);
                    let (d1_lo, m1_lo) = (d1 * sc, dm1 * mn);
                    let (sc, mn) = q4k_subblock_sm(b2, pair * 2);
                    let (d2_lo, m2_lo) = (d2 * sc, dm2 * mn);
                    let (sc, mn) = q4k_subblock_sm(b3, pair * 2);
                    let (d3_lo, m3_lo) = (d3 * sc, dm3 * mn);
                    let (sc, mn) = q4k_subblock_sm(b4, pair * 2);
                    let (d4_lo, m4_lo) = (d4 * sc, dm4 * mn);
                    let (sc, mn) = q4k_subblock_sm(b5, pair * 2);
                    let (d5_lo, m5_lo) = (d5 * sc, dm5 * mn);
                    let (sc, mn) = q4k_subblock_sm(b6, pair * 2);
                    let (d6_lo, m6_lo) = (d6 * sc, dm6 * mn);
                    let (sc, mn) = q4k_subblock_sm(b7, pair * 2);
                    let (d7_lo, m7_lo) = (d7 * sc, dm7 * mn);

                    let (sc, mn) = q4k_subblock_sm(b0, pair * 2 + 1);
                    let (d0_hi, m0_hi) = (d0 * sc, dm0 * mn);
                    let (sc, mn) = q4k_subblock_sm(b1, pair * 2 + 1);
                    let (d1_hi, m1_hi) = (d1 * sc, dm1 * mn);
                    let (sc, mn) = q4k_subblock_sm(b2, pair * 2 + 1);
                    let (d2_hi, m2_hi) = (d2 * sc, dm2 * mn);
                    let (sc, mn) = q4k_subblock_sm(b3, pair * 2 + 1);
                    let (d3_hi, m3_hi) = (d3 * sc, dm3 * mn);
                    let (sc, mn) = q4k_subblock_sm(b4, pair * 2 + 1);
                    let (d4_hi, m4_hi) = (d4 * sc, dm4 * mn);
                    let (sc, mn) = q4k_subblock_sm(b5, pair * 2 + 1);
                    let (d5_hi, m5_hi) = (d5 * sc, dm5 * mn);
                    let (sc, mn) = q4k_subblock_sm(b6, pair * 2 + 1);
                    let (d6_hi, m6_hi) = (d6 * sc, dm6 * mn);
                    let (sc, mn) = q4k_subblock_sm(b7, pair * 2 + 1);
                    let (d7_hi, m7_hi) = (d7 * sc, dm7 * mn);

                    let qs_off = 16 + pair * 32;
                    let q0a = vld1q_u8(b0.add(qs_off));
                    let q1a = vld1q_u8(b1.add(qs_off));
                    let q2a = vld1q_u8(b2.add(qs_off));
                    let q3a = vld1q_u8(b3.add(qs_off));
                    let q4a = vld1q_u8(b4.add(qs_off));
                    let q5a = vld1q_u8(b5.add(qs_off));
                    let q6a = vld1q_u8(b6.add(qs_off));
                    let q7a = vld1q_u8(b7.add(qs_off));
                    let q0b = vld1q_u8(b0.add(qs_off + 16));
                    let q1b = vld1q_u8(b1.add(qs_off + 16));
                    let q2b = vld1q_u8(b2.add(qs_off + 16));
                    let q3b = vld1q_u8(b3.add(qs_off + 16));
                    let q4b = vld1q_u8(b4.add(qs_off + 16));
                    let q5b = vld1q_u8(b5.add(qs_off + 16));
                    let q6b = vld1q_u8(b6.add(qs_off + 16));
                    let q7b = vld1q_u8(b7.add(qs_off + 16));

                    macro_rules! run_nibble_16_x8 {
                        ($v0:expr, $v1:expr, $v2:expr, $v3:expr,
                         $v4:expr, $v5:expr, $v6:expr, $v7:expr, $xptr:expr,
                         $s0:expr, $n0:expr, $s1:expr, $n1:expr, $s2:expr, $n2:expr, $s3:expr, $n3:expr,
                         $s4:expr, $n4:expr, $s5:expr, $n5:expr, $s6:expr, $n6:expr, $s7:expr, $n7:expr) => {{
                            let vn0 = vdupq_n_f32($n0);
                            let vn1 = vdupq_n_f32($n1);
                            let vn2 = vdupq_n_f32($n2);
                            let vn3 = vdupq_n_f32($n3);
                            let vn4 = vdupq_n_f32($n4);
                            let vn5 = vdupq_n_f32($n5);
                            let vn6 = vdupq_n_f32($n6);
                            let vn7 = vdupq_n_f32($n7);

                            let a0 = vmovl_u8(vget_low_u8($v0));
                            let a1 = vmovl_u8(vget_low_u8($v1));
                            let a2 = vmovl_u8(vget_low_u8($v2));
                            let a3 = vmovl_u8(vget_low_u8($v3));
                            let a4 = vmovl_u8(vget_low_u8($v4));
                            let a5 = vmovl_u8(vget_low_u8($v5));
                            let a6 = vmovl_u8(vget_low_u8($v6));
                            let a7 = vmovl_u8(vget_low_u8($v7));

                            let xv0 = vld1q_f32($xptr);
                            acc_a = accum_4x4(
                                acc_a,
                                vsubq_f32(
                                    vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a0))), $s0),
                                    vn0,
                                ),
                                vsubq_f32(
                                    vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a1))), $s1),
                                    vn1,
                                ),
                                vsubq_f32(
                                    vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a2))), $s2),
                                    vn2,
                                ),
                                vsubq_f32(
                                    vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a3))), $s3),
                                    vn3,
                                ),
                                xv0,
                            );
                            acc_b = accum_4x4(
                                acc_b,
                                vsubq_f32(
                                    vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a4))), $s4),
                                    vn4,
                                ),
                                vsubq_f32(
                                    vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a5))), $s5),
                                    vn5,
                                ),
                                vsubq_f32(
                                    vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a6))), $s6),
                                    vn6,
                                ),
                                vsubq_f32(
                                    vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a7))), $s7),
                                    vn7,
                                ),
                                xv0,
                            );

                            let xv1 = vld1q_f32($xptr.add(4));
                            acc_a = accum_4x4(
                                acc_a,
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(a0)), $s0), vn0),
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(a1)), $s1), vn1),
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(a2)), $s2), vn2),
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(a3)), $s3), vn3),
                                xv1,
                            );
                            acc_b = accum_4x4(
                                acc_b,
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(a4)), $s4), vn4),
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(a5)), $s5), vn5),
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(a6)), $s6), vn6),
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(a7)), $s7), vn7),
                                xv1,
                            );

                            let h0 = vmovl_high_u8($v0);
                            let h1 = vmovl_high_u8($v1);
                            let h2 = vmovl_high_u8($v2);
                            let h3 = vmovl_high_u8($v3);
                            let h4 = vmovl_high_u8($v4);
                            let h5 = vmovl_high_u8($v5);
                            let h6 = vmovl_high_u8($v6);
                            let h7 = vmovl_high_u8($v7);

                            let xv2 = vld1q_f32($xptr.add(8));
                            acc_a = accum_4x4(
                                acc_a,
                                vsubq_f32(
                                    vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(h0))), $s0),
                                    vn0,
                                ),
                                vsubq_f32(
                                    vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(h1))), $s1),
                                    vn1,
                                ),
                                vsubq_f32(
                                    vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(h2))), $s2),
                                    vn2,
                                ),
                                vsubq_f32(
                                    vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(h3))), $s3),
                                    vn3,
                                ),
                                xv2,
                            );
                            acc_b = accum_4x4(
                                acc_b,
                                vsubq_f32(
                                    vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(h4))), $s4),
                                    vn4,
                                ),
                                vsubq_f32(
                                    vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(h5))), $s5),
                                    vn5,
                                ),
                                vsubq_f32(
                                    vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(h6))), $s6),
                                    vn6,
                                ),
                                vsubq_f32(
                                    vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(h7))), $s7),
                                    vn7,
                                ),
                                xv2,
                            );

                            let xv3 = vld1q_f32($xptr.add(12));
                            acc_a = accum_4x4(
                                acc_a,
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(h0)), $s0), vn0),
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(h1)), $s1), vn1),
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(h2)), $s2), vn2),
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(h3)), $s3), vn3),
                                xv3,
                            );
                            acc_b = accum_4x4(
                                acc_b,
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(h4)), $s4), vn4),
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(h5)), $s5), vn5),
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(h6)), $s6), vn6),
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(h7)), $s7), vn7),
                                xv3,
                            );
                        }};
                    }

                    let xp_lo = xb.add(pair * 64);
                    run_nibble_16_x8!(
                        vandq_u8(q0a, mask_lo),
                        vandq_u8(q1a, mask_lo),
                        vandq_u8(q2a, mask_lo),
                        vandq_u8(q3a, mask_lo),
                        vandq_u8(q4a, mask_lo),
                        vandq_u8(q5a, mask_lo),
                        vandq_u8(q6a, mask_lo),
                        vandq_u8(q7a, mask_lo),
                        xp_lo,
                        d0_lo,
                        m0_lo,
                        d1_lo,
                        m1_lo,
                        d2_lo,
                        m2_lo,
                        d3_lo,
                        m3_lo,
                        d4_lo,
                        m4_lo,
                        d5_lo,
                        m5_lo,
                        d6_lo,
                        m6_lo,
                        d7_lo,
                        m7_lo
                    );
                    run_nibble_16_x8!(
                        vandq_u8(q0b, mask_lo),
                        vandq_u8(q1b, mask_lo),
                        vandq_u8(q2b, mask_lo),
                        vandq_u8(q3b, mask_lo),
                        vandq_u8(q4b, mask_lo),
                        vandq_u8(q5b, mask_lo),
                        vandq_u8(q6b, mask_lo),
                        vandq_u8(q7b, mask_lo),
                        xp_lo.add(16),
                        d0_lo,
                        m0_lo,
                        d1_lo,
                        m1_lo,
                        d2_lo,
                        m2_lo,
                        d3_lo,
                        m3_lo,
                        d4_lo,
                        m4_lo,
                        d5_lo,
                        m5_lo,
                        d6_lo,
                        m6_lo,
                        d7_lo,
                        m7_lo
                    );
                    let xp_hi = xp_lo.add(32);
                    run_nibble_16_x8!(
                        vshrq_n_u8::<4>(q0a),
                        vshrq_n_u8::<4>(q1a),
                        vshrq_n_u8::<4>(q2a),
                        vshrq_n_u8::<4>(q3a),
                        vshrq_n_u8::<4>(q4a),
                        vshrq_n_u8::<4>(q5a),
                        vshrq_n_u8::<4>(q6a),
                        vshrq_n_u8::<4>(q7a),
                        xp_hi,
                        d0_hi,
                        m0_hi,
                        d1_hi,
                        m1_hi,
                        d2_hi,
                        m2_hi,
                        d3_hi,
                        m3_hi,
                        d4_hi,
                        m4_hi,
                        d5_hi,
                        m5_hi,
                        d6_hi,
                        m6_hi,
                        d7_hi,
                        m7_hi
                    );
                    run_nibble_16_x8!(
                        vshrq_n_u8::<4>(q0b),
                        vshrq_n_u8::<4>(q1b),
                        vshrq_n_u8::<4>(q2b),
                        vshrq_n_u8::<4>(q3b),
                        vshrq_n_u8::<4>(q4b),
                        vshrq_n_u8::<4>(q5b),
                        vshrq_n_u8::<4>(q6b),
                        vshrq_n_u8::<4>(q7b),
                        xp_hi.add(16),
                        d0_hi,
                        m0_hi,
                        d1_hi,
                        m1_hi,
                        d2_hi,
                        m2_hi,
                        d3_hi,
                        m3_hi,
                        d4_hi,
                        m4_hi,
                        d5_hi,
                        m5_hi,
                        d6_hi,
                        m6_hi,
                        d7_hi,
                        m7_hi
                    );
                }
            }
            vst1q_f32(output.as_mut_ptr().add(row), acc_a);
            vst1q_f32(output.as_mut_ptr().add(row + 4), acc_b);
        }
    }
    if full4 > full8 {
        unsafe { project_q4_k(bank, first + full8, input, &mut output[full8..full4]) };
    }
    let mut scratch = [0.; 256];
    for (column, value) in output[full4..].iter_mut().enumerate() {
        *value = bank.dot(first + full4 + column, input, &mut scratch);
    }
}

/// Direct NEON register-decoded Q4_K 4-row projection, bit-identical to
/// `Bank::dot` (non-FMA IEEE-754 `d_sc * q - dmin_m` and sequential `acc + w * x`).
#[target_feature(enable = "neon")]
unsafe fn project_q4_k(bank: &Bank<'_>, first: usize, input: &[f32], output: &mut [f32]) {
    let blocks = bank.depth / 256;
    let row_stride = blocks * 144;
    let full_rows = output.len() / 4 * 4;
    let base = bank.data.as_ptr();
    let mask_lo = vdupq_n_u8(0x0f);
    let has_fp16 = std::arch::is_aarch64_feature_detected!("fp16");
    unsafe {
        for row in (0..full_rows).step_by(4) {
            let r0 = base.add((first + row) * row_stride);
            let r1 = base.add((first + row + 1) * row_stride);
            let r2 = base.add((first + row + 2) * row_stride);
            let r3 = base.add((first + row + 3) * row_stride);
            let mut acc = vdupq_n_f32(0.);
            for block in 0..blocks {
                let b0 = r0.add(block * 144);
                let b1 = r1.add(block * 144);
                let b2 = r2.add(block * 144);
                let b3 = r3.add(block * 144);
                let ((d0, dm0), (d1, dm1), (d2, dm2), (d3, dm3)) = if has_fp16 {
                    (
                        decode_f16_pair_hw(b0),
                        decode_f16_pair_hw(b1),
                        decode_f16_pair_hw(b2),
                        decode_f16_pair_hw(b3),
                    )
                } else {
                    (
                        (
                            half::f16::from_le_bytes([*b0, *b0.add(1)]).to_f32(),
                            half::f16::from_le_bytes([*b0.add(2), *b0.add(3)]).to_f32(),
                        ),
                        (
                            half::f16::from_le_bytes([*b1, *b1.add(1)]).to_f32(),
                            half::f16::from_le_bytes([*b1.add(2), *b1.add(3)]).to_f32(),
                        ),
                        (
                            half::f16::from_le_bytes([*b2, *b2.add(1)]).to_f32(),
                            half::f16::from_le_bytes([*b2.add(2), *b2.add(3)]).to_f32(),
                        ),
                        (
                            half::f16::from_le_bytes([*b3, *b3.add(1)]).to_f32(),
                            half::f16::from_le_bytes([*b3.add(2), *b3.add(3)]).to_f32(),
                        ),
                    )
                };
                let xb = input.as_ptr().add(block * 256);
                for pair in 0..4 {
                    let (sc, mn) = q4k_subblock_sm(b0, pair * 2);
                    let (d0_lo, m0_lo) = (d0 * sc, dm0 * mn);
                    let (sc, mn) = q4k_subblock_sm(b1, pair * 2);
                    let (d1_lo, m1_lo) = (d1 * sc, dm1 * mn);
                    let (sc, mn) = q4k_subblock_sm(b2, pair * 2);
                    let (d2_lo, m2_lo) = (d2 * sc, dm2 * mn);
                    let (sc, mn) = q4k_subblock_sm(b3, pair * 2);
                    let (d3_lo, m3_lo) = (d3 * sc, dm3 * mn);
                    let (sc, mn) = q4k_subblock_sm(b0, pair * 2 + 1);
                    let (d0_hi, m0_hi) = (d0 * sc, dm0 * mn);
                    let (sc, mn) = q4k_subblock_sm(b1, pair * 2 + 1);
                    let (d1_hi, m1_hi) = (d1 * sc, dm1 * mn);
                    let (sc, mn) = q4k_subblock_sm(b2, pair * 2 + 1);
                    let (d2_hi, m2_hi) = (d2 * sc, dm2 * mn);
                    let (sc, mn) = q4k_subblock_sm(b3, pair * 2 + 1);
                    let (d3_hi, m3_hi) = (d3 * sc, dm3 * mn);

                    let qs_off = 16 + pair * 32;
                    let q0a = vld1q_u8(b0.add(qs_off));
                    let q1a = vld1q_u8(b1.add(qs_off));
                    let q2a = vld1q_u8(b2.add(qs_off));
                    let q3a = vld1q_u8(b3.add(qs_off));
                    let q0b = vld1q_u8(b0.add(qs_off + 16));
                    let q1b = vld1q_u8(b1.add(qs_off + 16));
                    let q2b = vld1q_u8(b2.add(qs_off + 16));
                    let q3b = vld1q_u8(b3.add(qs_off + 16));

                    macro_rules! run_nibble_16 {
                        ($v0:expr, $v1:expr, $v2:expr, $v3:expr, $xptr:expr,
                         $s0:expr, $n0:expr, $s1:expr, $n1:expr, $s2:expr, $n2:expr, $s3:expr, $n3:expr) => {{
                            let vn0 = vdupq_n_f32($n0);
                            let vn1 = vdupq_n_f32($n1);
                            let vn2 = vdupq_n_f32($n2);
                            let vn3 = vdupq_n_f32($n3);
                            let a0 = vmovl_u8(vget_low_u8($v0));
                            let a1 = vmovl_u8(vget_low_u8($v1));
                            let a2 = vmovl_u8(vget_low_u8($v2));
                            let a3 = vmovl_u8(vget_low_u8($v3));
                            let w0 = vsubq_f32(
                                vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a0))), $s0),
                                vn0,
                            );
                            let w1 = vsubq_f32(
                                vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a1))), $s1),
                                vn1,
                            );
                            let w2 = vsubq_f32(
                                vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a2))), $s2),
                                vn2,
                            );
                            let w3 = vsubq_f32(
                                vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(a3))), $s3),
                                vn3,
                            );
                            acc = accum_4x4(acc, w0, w1, w2, w3, vld1q_f32($xptr));

                            let w0 =
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(a0)), $s0), vn0);
                            let w1 =
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(a1)), $s1), vn1);
                            let w2 =
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(a2)), $s2), vn2);
                            let w3 =
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(a3)), $s3), vn3);
                            acc = accum_4x4(acc, w0, w1, w2, w3, vld1q_f32($xptr.add(4)));

                            let h0 = vmovl_high_u8($v0);
                            let h1 = vmovl_high_u8($v1);
                            let h2 = vmovl_high_u8($v2);
                            let h3 = vmovl_high_u8($v3);
                            let w0 = vsubq_f32(
                                vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(h0))), $s0),
                                vn0,
                            );
                            let w1 = vsubq_f32(
                                vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(h1))), $s1),
                                vn1,
                            );
                            let w2 = vsubq_f32(
                                vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(h2))), $s2),
                                vn2,
                            );
                            let w3 = vsubq_f32(
                                vmulq_n_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(h3))), $s3),
                                vn3,
                            );
                            acc = accum_4x4(acc, w0, w1, w2, w3, vld1q_f32($xptr.add(8)));

                            let w0 =
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(h0)), $s0), vn0);
                            let w1 =
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(h1)), $s1), vn1);
                            let w2 =
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(h2)), $s2), vn2);
                            let w3 =
                                vsubq_f32(vmulq_n_f32(vcvtq_f32_u32(vmovl_high_u16(h3)), $s3), vn3);
                            acc = accum_4x4(acc, w0, w1, w2, w3, vld1q_f32($xptr.add(12)));
                        }};
                    }

                    // Low nibbles: elements pair*64 .. pair*64 + 32
                    let xp_lo = xb.add(pair * 64);
                    run_nibble_16!(
                        vandq_u8(q0a, mask_lo),
                        vandq_u8(q1a, mask_lo),
                        vandq_u8(q2a, mask_lo),
                        vandq_u8(q3a, mask_lo),
                        xp_lo,
                        d0_lo,
                        m0_lo,
                        d1_lo,
                        m1_lo,
                        d2_lo,
                        m2_lo,
                        d3_lo,
                        m3_lo
                    );
                    run_nibble_16!(
                        vandq_u8(q0b, mask_lo),
                        vandq_u8(q1b, mask_lo),
                        vandq_u8(q2b, mask_lo),
                        vandq_u8(q3b, mask_lo),
                        xp_lo.add(16),
                        d0_lo,
                        m0_lo,
                        d1_lo,
                        m1_lo,
                        d2_lo,
                        m2_lo,
                        d3_lo,
                        m3_lo
                    );
                    // High nibbles: elements pair*64 + 32 .. pair*64 + 64
                    let xp_hi = xp_lo.add(32);
                    run_nibble_16!(
                        vshrq_n_u8::<4>(q0a),
                        vshrq_n_u8::<4>(q1a),
                        vshrq_n_u8::<4>(q2a),
                        vshrq_n_u8::<4>(q3a),
                        xp_hi,
                        d0_hi,
                        m0_hi,
                        d1_hi,
                        m1_hi,
                        d2_hi,
                        m2_hi,
                        d3_hi,
                        m3_hi
                    );
                    run_nibble_16!(
                        vshrq_n_u8::<4>(q0b),
                        vshrq_n_u8::<4>(q1b),
                        vshrq_n_u8::<4>(q2b),
                        vshrq_n_u8::<4>(q3b),
                        xp_hi.add(16),
                        d0_hi,
                        m0_hi,
                        d1_hi,
                        m1_hi,
                        d2_hi,
                        m2_hi,
                        d3_hi,
                        m3_hi
                    );
                }
            }
            vst1q_f32(output.as_mut_ptr().add(row), acc);
        }
    }
    let mut scratch = [0.; 256];
    for (column, value) in output[full_rows..].iter_mut().enumerate() {
        *value = bank.dot(first + full_rows + column, input, &mut scratch);
    }
}

/// Direct NEON register-decoded Q8_0 4-row projection, bit-identical to `Bank::dot`.
#[target_feature(enable = "neon")]
unsafe fn project_q8_0(bank: &Bank<'_>, first: usize, input: &[f32], output: &mut [f32]) {
    let blocks = bank.depth / 32;
    let row_stride = blocks * 34;
    let full_rows = output.len() / 4 * 4;
    let base = bank.data.as_ptr();
    unsafe {
        for row in (0..full_rows).step_by(4) {
            let r0 = base.add((first + row) * row_stride);
            let r1 = base.add((first + row + 1) * row_stride);
            let r2 = base.add((first + row + 2) * row_stride);
            let r3 = base.add((first + row + 3) * row_stride);
            let mut acc = vdupq_n_f32(0.);
            for block in 0..blocks {
                let b0 = r0.add(block * 34);
                let b1 = r1.add(block * 34);
                let b2 = r2.add(block * 34);
                let b3 = r3.add(block * 34);
                let s0 = half::f16::from_le_bytes([*b0, *b0.add(1)]).to_f32();
                let s1 = half::f16::from_le_bytes([*b1, *b1.add(1)]).to_f32();
                let s2 = half::f16::from_le_bytes([*b2, *b2.add(1)]).to_f32();
                let s3 = half::f16::from_le_bytes([*b3, *b3.add(1)]).to_f32();
                let xb = input.as_ptr().add(block * 32);
                for half_idx in 0..2 {
                    let off = 2 + half_idx * 16;
                    let q0 = vld1q_s8(b0.add(off).cast::<i8>());
                    let q1 = vld1q_s8(b1.add(off).cast::<i8>());
                    let q2 = vld1q_s8(b2.add(off).cast::<i8>());
                    let q3 = vld1q_s8(b3.add(off).cast::<i8>());
                    let xh = xb.add(half_idx * 16);

                    let a0 = vmovl_s8(vget_low_s8(q0));
                    let a1 = vmovl_s8(vget_low_s8(q1));
                    let a2 = vmovl_s8(vget_low_s8(q2));
                    let a3 = vmovl_s8(vget_low_s8(q3));
                    acc = accum_4x4(
                        acc,
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a0))), s0),
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a1))), s1),
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a2))), s2),
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(a3))), s3),
                        vld1q_f32(xh),
                    );
                    acc = accum_4x4(
                        acc,
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(a0)), s0),
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(a1)), s1),
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(a2)), s2),
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(a3)), s3),
                        vld1q_f32(xh.add(4)),
                    );

                    let h0 = vmovl_high_s8(q0);
                    let h1 = vmovl_high_s8(q1);
                    let h2 = vmovl_high_s8(q2);
                    let h3 = vmovl_high_s8(q3);
                    acc = accum_4x4(
                        acc,
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h0))), s0),
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h1))), s1),
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h2))), s2),
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(h3))), s3),
                        vld1q_f32(xh.add(8)),
                    );
                    acc = accum_4x4(
                        acc,
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(h0)), s0),
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(h1)), s1),
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(h2)), s2),
                        vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(h3)), s3),
                        vld1q_f32(xh.add(12)),
                    );
                }
            }
            vst1q_f32(output.as_mut_ptr().add(row), acc);
        }
    }
    let mut scratch = [0.; 256];
    for (column, value) in output[full_rows..].iter_mut().enumerate() {
        *value = bank.dot(first + full_rows + column, input, &mut scratch);
    }
}

/// # Safety
/// NEON must be available. The bank and activation obey the original dot's
/// validated geometry and live immutable backing contract, including <=256
/// decoded values per block. Output is exclusive staging for complete rows.
#[target_feature(enable = "neon")]
pub(super) unsafe fn project(bank: &Bank<'_>, first: usize, input: &[f32], output: &mut [f32]) {
    if bank.format == Some(Format::Q4K) {
        // SAFETY: Q4K has validated width=256 and block_bytes=144.
        if std::arch::is_aarch64_feature_detected!("fp16") {
            unsafe { project_q4_k_fp16(bank, first, input, output) };
        } else {
            unsafe { project_q4_k(bank, first, input, output) };
        }
        return;
    }
    if bank.format == Some(Format::Q8_0) {
        // SAFETY: Q8_0 has validated width=32 and block_bytes=34.
        unsafe { project_q8_0(bank, first, input, output) };
        return;
    }
    let mut decoded = [[0.; 256]; 4];
    let full_rows = output.len() / 4 * 4;
    let full_width = bank.width / 4 * 4;
    // SAFETY: each four-row tile lies within the original validated bank
    // extent. Four-K loads stay inside each decoded block and activation span;
    // scalar tails never read padding. Vector stores write exactly four outputs.
    unsafe {
        for row in (0..full_rows).step_by(4) {
            // Keep this accumulator outside the block loop: restarting each
            // block would regroup floating-point additions and change results.
            let mut acc = vdupq_n_f32(0.);
            for block in 0..bank.depth / bank.width {
                for (lane, scratch) in decoded.iter_mut().enumerate() {
                    bank.decode_block(first + row + lane, block, scratch);
                }
                let x = input.as_ptr().add(block * bank.width);
                for k in (0..full_width).step_by(4) {
                    let w0 = vld1q_f32(decoded[0].as_ptr().add(k));
                    let w1 = vld1q_f32(decoded[1].as_ptr().add(k));
                    let w2 = vld1q_f32(decoded[2].as_ptr().add(k));
                    let w3 = vld1q_f32(decoded[3].as_ptr().add(k));
                    acc = accum_4x4(acc, w0, w1, w2, w3, vld1q_f32(x.add(k)));
                }
                for (tail, &first_weight) in decoded[0][full_width..bank.width].iter().enumerate() {
                    let k = full_width + tail;
                    let weights = [first_weight, decoded[1][k], decoded[2][k], decoded[3][k]];
                    acc = vaddq_f32(acc, vmulq_n_f32(vld1q_f32(weights.as_ptr()), *x.add(k)));
                }
            }
            vst1q_f32(output.as_mut_ptr().add(row), acc);
        }
    }
    for (column, value) in output[full_rows..].iter_mut().enumerate() {
        *value = bank.dot(first + full_rows + column, input, &mut decoded[0]);
    }
}
