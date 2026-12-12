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

/// Transpose 4 rows x 16 u8 values into four `uint8x16_t` vectors where each
/// 4-byte lane group holds `[row0, row1, row2, row3]` for consecutive `k`.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn transpose_4x16_u8(
    v0: uint8x16_t,
    v1: uint8x16_t,
    v2: uint8x16_t,
    v3: uint8x16_t,
) -> [uint8x16_t; 4] {
    let t0 = vzip1q_u8(v0, v1);
    let t1 = vzip2q_u8(v0, v1);
    let t2 = vzip1q_u8(v2, v3);
    let t3 = vzip2q_u8(v2, v3);
    [
        vreinterpretq_u8_u16(vzip1q_u16(
            vreinterpretq_u16_u8(t0),
            vreinterpretq_u16_u8(t2),
        )),
        vreinterpretq_u8_u16(vzip2q_u16(
            vreinterpretq_u16_u8(t0),
            vreinterpretq_u16_u8(t2),
        )),
        vreinterpretq_u8_u16(vzip1q_u16(
            vreinterpretq_u16_u8(t1),
            vreinterpretq_u16_u8(t3),
        )),
        vreinterpretq_u8_u16(vzip2q_u16(
            vreinterpretq_u16_u8(t1),
            vreinterpretq_u16_u8(t3),
        )),
    ]
}

/// Decode one transposed 4-element k-slice (4 rows x 4 consecutive `k`) and
/// accumulate into `acc` in strict non-FMA sequential order.
#[inline]
#[target_feature(enable = "neon")]
unsafe fn accum_4x4_from_u8_col(
    mut acc: float32x4_t,
    c: uint8x16_t,
    s_vec: float32x4_t,
    m_vec: float32x4_t,
    xv: float32x4_t,
) -> float32x4_t {
    let lo16 = vmovl_u8(vget_low_u8(c));
    let hi16 = vmovl_high_u8(c);
    let w0 = vsubq_f32(
        vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16))), s_vec),
        m_vec,
    );
    acc = vaddq_f32(acc, vmulq_laneq_f32::<0>(w0, xv));
    let w1 = vsubq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(lo16)), s_vec), m_vec);
    acc = vaddq_f32(acc, vmulq_laneq_f32::<1>(w1, xv));
    let w2 = vsubq_f32(
        vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16))), s_vec),
        m_vec,
    );
    acc = vaddq_f32(acc, vmulq_laneq_f32::<2>(w2, xv));
    let w3 = vsubq_f32(vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(hi16)), s_vec), m_vec);
    vaddq_f32(acc, vmulq_laneq_f32::<3>(w3, xv))
}

/// Transpose 4 rows x 16 u8 nibbles into four `uint8x16_t` vectors where each
/// 4-byte group holds `[row0, row1, row2, row3]` for consecutive `k`, then
/// decode `w = s_vec * q - m_vec` and accumulate `acc = acc + w * x[k]` in
/// strict non-FMA sequential order (bit-identical to `Bank::dot`).
#[inline]
#[target_feature(enable = "neon")]
unsafe fn accum_q4k_4x16_u8_transposed(
    mut acc: float32x4_t,
    v0: uint8x16_t,
    v1: uint8x16_t,
    v2: uint8x16_t,
    v3: uint8x16_t,
    s_vec: float32x4_t,
    m_vec: float32x4_t,
    xptr: *const f32,
) -> float32x4_t {
    unsafe {
        let cols = transpose_4x16_u8(v0, v1, v2, v3);
        for (grp, &c) in cols.iter().enumerate() {
            let xv = vld1q_f32(xptr.add(grp * 4));
            acc = accum_4x4_from_u8_col(acc, c, s_vec, m_vec, xv);
        }
    }
    acc
}

#[inline]
#[target_feature(enable = "neon,fp16")]
unsafe fn decode_f16_4rows(
    b0: *const u8,
    b1: *const u8,
    b2: *const u8,
    b3: *const u8,
) -> (float32x4_t, float32x4_t) {
    unsafe {
        let d0 = u64::from(u16::from_le_bytes([*b0, *b0.add(1)]));
        let d1 = u64::from(u16::from_le_bytes([*b1, *b1.add(1)]));
        let d2 = u64::from(u16::from_le_bytes([*b2, *b2.add(1)]));
        let d3 = u64::from(u16::from_le_bytes([*b3, *b3.add(1)]));
        let dm0 = u64::from(u16::from_le_bytes([*b0.add(2), *b0.add(3)]));
        let dm1 = u64::from(u16::from_le_bytes([*b1.add(2), *b1.add(3)]));
        let dm2 = u64::from(u16::from_le_bytes([*b2.add(2), *b2.add(3)]));
        let dm3 = u64::from(u16::from_le_bytes([*b3.add(2), *b3.add(3)]));
        let vd = vcvt_f32_f16(vreinterpret_f16_u16(vreinterpret_u16_u64(vdup_n_u64(
            d0 | (d1 << 16) | (d2 << 32) | (d3 << 48),
        ))));
        let vdm = vcvt_f32_f16(vreinterpret_f16_u16(vreinterpret_u16_u64(vdup_n_u64(
            dm0 | (dm1 << 16) | (dm2 << 32) | (dm3 << 48),
        ))));
        (vd, vdm)
    }
}

#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_sm_4rows<const HI: bool>(
    b0: *const u8,
    b1: *const u8,
    b2: *const u8,
    b3: *const u8,
    d_vec: float32x4_t,
    dm_vec: float32x4_t,
    j: usize,
) -> (float32x4_t, float32x4_t) {
    unsafe {
        let (sc, mn) = if !HI {
            (
                [
                    u32::from(*b0.add(4 + j) & 63),
                    u32::from(*b1.add(4 + j) & 63),
                    u32::from(*b2.add(4 + j) & 63),
                    u32::from(*b3.add(4 + j) & 63),
                ],
                [
                    u32::from(*b0.add(8 + j) & 63),
                    u32::from(*b1.add(8 + j) & 63),
                    u32::from(*b2.add(8 + j) & 63),
                    u32::from(*b3.add(8 + j) & 63),
                ],
            )
        } else {
            let k = j - 4;
            let s0 = *b0.add(4 + k);
            let s1 = *b1.add(4 + k);
            let s2 = *b2.add(4 + k);
            let s3 = *b3.add(4 + k);
            let m0 = *b0.add(8 + k);
            let m1 = *b1.add(8 + k);
            let m2 = *b2.add(8 + k);
            let m3 = *b3.add(8 + k);
            let h0 = *b0.add(12 + k);
            let h1 = *b1.add(12 + k);
            let h2 = *b2.add(12 + k);
            let h3 = *b3.add(12 + k);
            (
                [
                    u32::from((h0 & 15) | ((s0 >> 6) << 4)),
                    u32::from((h1 & 15) | ((s1 >> 6) << 4)),
                    u32::from((h2 & 15) | ((s2 >> 6) << 4)),
                    u32::from((h3 & 15) | ((s3 >> 6) << 4)),
                ],
                [
                    u32::from((h0 >> 4) | ((m0 >> 6) << 4)),
                    u32::from((h1 >> 4) | ((m1 >> 6) << 4)),
                    u32::from((h2 >> 4) | ((m2 >> 6) << 4)),
                    u32::from((h3 >> 4) | ((m3 >> 6) << 4)),
                ],
            )
        };
        (
            vmulq_f32(d_vec, vcvtq_f32_u32(vld1q_u32(sc.as_ptr()))),
            vmulq_f32(dm_vec, vcvtq_f32_u32(vld1q_u32(mn.as_ptr()))),
        )
    }
}

/// Interleaved 8-row (2 independent 4-row accumulators) Q4_K step over 16
/// consecutive `k` elements: fits comfortably in ARM64's 32 NEON registers
/// without spilling while remaining bit-identical to `Bank::dot`.
#[inline]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn accum_q4k_8x16_interleaved(
    mut acc_a: float32x4_t,
    mut acc_b: float32x4_t,
    ca: [uint8x16_t; 4],
    cb: [uint8x16_t; 4],
    sa: float32x4_t,
    ma: float32x4_t,
    sb: float32x4_t,
    mb: float32x4_t,
    xptr: *const f32,
) -> (float32x4_t, float32x4_t) {
    macro_rules! step_lane {
        ($lane:literal, $qa:expr, $qb:expr, $xv:expr) => {{
            let wa = vsubq_f32(vmulq_f32(vcvtq_f32_u32($qa), sa), ma);
            let wb = vsubq_f32(vmulq_f32(vcvtq_f32_u32($qb), sb), mb);
            acc_a = vaddq_f32(acc_a, vmulq_laneq_f32::<$lane>(wa, $xv));
            acc_b = vaddq_f32(acc_b, vmulq_laneq_f32::<$lane>(wb, $xv));
        }};
    }
    unsafe {
        for grp in 0..4 {
            let xv = vld1q_f32(xptr.add(grp * 4));
            let la = vmovl_u8(vget_low_u8(ca[grp]));
            let lb = vmovl_u8(vget_low_u8(cb[grp]));
            step_lane!(
                0,
                vmovl_u16(vget_low_u16(la)),
                vmovl_u16(vget_low_u16(lb)),
                xv
            );
            step_lane!(1, vmovl_high_u16(la), vmovl_high_u16(lb), xv);
            let ha = vmovl_high_u8(ca[grp]);
            let hb = vmovl_high_u8(cb[grp]);
            step_lane!(
                2,
                vmovl_u16(vget_low_u16(ha)),
                vmovl_u16(vget_low_u16(hb)),
                xv
            );
            step_lane!(3, vmovl_high_u16(ha), vmovl_high_u16(hb), xv);
        }
    }
    (acc_a, acc_b)
}

/// Direct NEON+FP16 byte-transposed Q4_K 8-row projection (two independent
/// 4-row accumulators, vectorized f16 scale/min decode, zero register spills),
/// bit-identical to `Bank::dot` (non-FMA `d_sc * q - dmin_m` and sequential
/// `acc + w * x`).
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
                if block + 2 < blocks {
                    let pf = (block + 2) * 144;
                    std::arch::asm!(
                        "prfm pldl1strm, [{p0}]",
                        "prfm pldl1strm, [{p0}, #64]",
                        "prfm pldl1strm, [{p1}]",
                        "prfm pldl1strm, [{p1}, #64]",
                        "prfm pldl1strm, [{p2}]",
                        "prfm pldl1strm, [{p2}, #64]",
                        "prfm pldl1strm, [{p3}]",
                        "prfm pldl1strm, [{p3}, #64]",
                        "prfm pldl1strm, [{p4}]",
                        "prfm pldl1strm, [{p4}, #64]",
                        "prfm pldl1strm, [{p5}]",
                        "prfm pldl1strm, [{p5}, #64]",
                        "prfm pldl1strm, [{p6}]",
                        "prfm pldl1strm, [{p6}, #64]",
                        "prfm pldl1strm, [{p7}]",
                        "prfm pldl1strm, [{p7}, #64]",
                        p0 = in(reg) r0.add(pf),
                        p1 = in(reg) r1.add(pf),
                        p2 = in(reg) r2.add(pf),
                        p3 = in(reg) r3.add(pf),
                        p4 = in(reg) r4.add(pf),
                        p5 = in(reg) r5.add(pf),
                        p6 = in(reg) r6.add(pf),
                        p7 = in(reg) r7.add(pf),
                        options(nostack, readonly, preserves_flags),
                    );
                }
                let boff = block * 144;
                let (b0, b1, b2, b3) = (r0.add(boff), r1.add(boff), r2.add(boff), r3.add(boff));
                let (b4, b5, b6, b7) = (r4.add(boff), r5.add(boff), r6.add(boff), r7.add(boff));
                let (da, dma) = decode_f16_4rows(b0, b1, b2, b3);
                let (db, dmb) = decode_f16_4rows(b4, b5, b6, b7);
                let xb = input.as_ptr().add(block * 256);

                macro_rules! run_pair {
                    ($pair:literal, $hi:literal) => {{
                        let qs_off = 16 + $pair * 32;
                        let xp_lo = xb.add($pair * 64);
                        let (sa, ma) = load_sm_4rows::<$hi>(b0, b1, b2, b3, da, dma, $pair * 2);
                        let (sb, mb) = load_sm_4rows::<$hi>(b4, b5, b6, b7, db, dmb, $pair * 2);
                        for half in 0..2 {
                            let off = qs_off + half * 16;
                            let ca = transpose_4x16_u8(
                                vandq_u8(vld1q_u8(b0.add(off)), mask_lo),
                                vandq_u8(vld1q_u8(b1.add(off)), mask_lo),
                                vandq_u8(vld1q_u8(b2.add(off)), mask_lo),
                                vandq_u8(vld1q_u8(b3.add(off)), mask_lo),
                            );
                            let cb = transpose_4x16_u8(
                                vandq_u8(vld1q_u8(b4.add(off)), mask_lo),
                                vandq_u8(vld1q_u8(b5.add(off)), mask_lo),
                                vandq_u8(vld1q_u8(b6.add(off)), mask_lo),
                                vandq_u8(vld1q_u8(b7.add(off)), mask_lo),
                            );
                            (acc_a, acc_b) = accum_q4k_8x16_interleaved(
                                acc_a,
                                acc_b,
                                ca,
                                cb,
                                sa,
                                ma,
                                sb,
                                mb,
                                xp_lo.add(half * 16),
                            );
                        }
                        let xp_hi = xp_lo.add(32);
                        let (sa, ma) = load_sm_4rows::<$hi>(b0, b1, b2, b3, da, dma, $pair * 2 + 1);
                        let (sb, mb) = load_sm_4rows::<$hi>(b4, b5, b6, b7, db, dmb, $pair * 2 + 1);
                        for half in 0..2 {
                            let off = qs_off + half * 16;
                            let ca = transpose_4x16_u8(
                                vshrq_n_u8::<4>(vld1q_u8(b0.add(off))),
                                vshrq_n_u8::<4>(vld1q_u8(b1.add(off))),
                                vshrq_n_u8::<4>(vld1q_u8(b2.add(off))),
                                vshrq_n_u8::<4>(vld1q_u8(b3.add(off))),
                            );
                            let cb = transpose_4x16_u8(
                                vshrq_n_u8::<4>(vld1q_u8(b4.add(off))),
                                vshrq_n_u8::<4>(vld1q_u8(b5.add(off))),
                                vshrq_n_u8::<4>(vld1q_u8(b6.add(off))),
                                vshrq_n_u8::<4>(vld1q_u8(b7.add(off))),
                            );
                            (acc_a, acc_b) = accum_q4k_8x16_interleaved(
                                acc_a,
                                acc_b,
                                ca,
                                cb,
                                sa,
                                ma,
                                sb,
                                mb,
                                xp_hi.add(half * 16),
                            );
                        }
                    }};
                }
                run_pair!(0, false);
                run_pair!(1, false);
                run_pair!(2, true);
                run_pair!(3, true);
            }
            vst1q_f32(output.as_mut_ptr().add(row), acc_a);
            vst1q_f32(output.as_mut_ptr().add(row + 4), acc_b);
        }
        for row in (full8..full4).step_by(4) {
            let r0 = base.add((first + row) * row_stride);
            let r1 = base.add((first + row + 1) * row_stride);
            let r2 = base.add((first + row + 2) * row_stride);
            let r3 = base.add((first + row + 3) * row_stride);
            let mut acc = vdupq_n_f32(0.);
            for block in 0..blocks {
                let boff = block * 144;
                let (b0, b1, b2, b3) = (r0.add(boff), r1.add(boff), r2.add(boff), r3.add(boff));
                let (da, dma) = decode_f16_4rows(b0, b1, b2, b3);
                let xb = input.as_ptr().add(block * 256);
                macro_rules! run_pair4 {
                    ($pair:literal, $hi:literal) => {{
                        let qs_off = 16 + $pair * 32;
                        let xp_lo = xb.add($pair * 64);
                        let (sa, ma) = load_sm_4rows::<$hi>(b0, b1, b2, b3, da, dma, $pair * 2);
                        for half in 0..2 {
                            let off = qs_off + half * 16;
                            acc = accum_q4k_4x16_u8_transposed(
                                acc,
                                vandq_u8(vld1q_u8(b0.add(off)), mask_lo),
                                vandq_u8(vld1q_u8(b1.add(off)), mask_lo),
                                vandq_u8(vld1q_u8(b2.add(off)), mask_lo),
                                vandq_u8(vld1q_u8(b3.add(off)), mask_lo),
                                sa,
                                ma,
                                xp_lo.add(half * 16),
                            );
                        }
                        let xp_hi = xp_lo.add(32);
                        let (sa, ma) = load_sm_4rows::<$hi>(b0, b1, b2, b3, da, dma, $pair * 2 + 1);
                        for half in 0..2 {
                            let off = qs_off + half * 16;
                            acc = accum_q4k_4x16_u8_transposed(
                                acc,
                                vshrq_n_u8::<4>(vld1q_u8(b0.add(off))),
                                vshrq_n_u8::<4>(vld1q_u8(b1.add(off))),
                                vshrq_n_u8::<4>(vld1q_u8(b2.add(off))),
                                vshrq_n_u8::<4>(vld1q_u8(b3.add(off))),
                                sa,
                                ma,
                                xp_hi.add(half * 16),
                            );
                        }
                    }};
                }
                run_pair4!(0, false);
                run_pair4!(1, false);
                run_pair4!(2, true);
                run_pair4!(3, true);
            }
            vst1q_f32(output.as_mut_ptr().add(row), acc);
        }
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

const Q4K_SDOT21_STACK_SUBBLOCKS: usize = 128;

/// Pre-quantized 21-bit radix-128 3-byte split activations for Q4_K `SDOT`:
/// `x_i ≈ scale * ((q2 << 14) + (q1 << 7) + q0)` (`~2.4e-7` relative error,
/// matching `f32` mantissa precision with zero router-tie drift). Keeps all
/// Qwen4 decode batches (`<= 128` subblocks) stack-allocated with zero heap
/// traffic.
pub(crate) struct Split21Q4kBatch {
    stack_scales: std::mem::MaybeUninit<[f32; Q4K_SDOT21_STACK_SUBBLOCKS]>,
    stack_neg_sums: std::mem::MaybeUninit<[f32; Q4K_SDOT21_STACK_SUBBLOCKS]>,
    stack_q2: std::mem::MaybeUninit<[i8; Q4K_SDOT21_STACK_SUBBLOCKS * 32]>,
    stack_q1: std::mem::MaybeUninit<[i8; Q4K_SDOT21_STACK_SUBBLOCKS * 32]>,
    stack_q0: std::mem::MaybeUninit<[i8; Q4K_SDOT21_STACK_SUBBLOCKS * 32]>,
    heap_scales: Vec<f32>,
    heap_neg_sums: Vec<f32>,
    heap_q2: Vec<i8>,
    heap_q1: Vec<i8>,
    heap_q0: Vec<i8>,
    subblocks: usize,
    use_stack: bool,
}

impl Split21Q4kBatch {
    #[inline]
    pub(crate) fn new() -> Self {
        Self {
            stack_scales: std::mem::MaybeUninit::uninit(),
            stack_neg_sums: std::mem::MaybeUninit::uninit(),
            stack_q2: std::mem::MaybeUninit::uninit(),
            stack_q1: std::mem::MaybeUninit::uninit(),
            stack_q0: std::mem::MaybeUninit::uninit(),
            heap_scales: Vec::new(),
            heap_neg_sums: Vec::new(),
            heap_q2: Vec::new(),
            heap_q1: Vec::new(),
            heap_q0: Vec::new(),
            subblocks: 0,
            use_stack: true,
        }
    }

    pub(crate) fn prepare_into(&mut self, activations: &[&[f32]]) -> bool {
        let Some(first) = activations.first() else {
            return false;
        };
        if !first.len().is_multiple_of(256)
            || !std::arch::is_aarch64_feature_detected!("neon")
            || !std::arch::is_aarch64_feature_detected!("fp16")
            || !std::arch::is_aarch64_feature_detected!("dotprod")
        {
            return false;
        }
        let subblocks = first.len() / 32;
        let Some(total) = activations.len().checked_mul(subblocks) else {
            return false;
        };
        let Some(total_elems) = total.checked_mul(32) else {
            return false;
        };
        let use_stack = total <= Q4K_SDOT21_STACK_SUBBLOCKS;
        let (scales_dst, neg_dst, q2_dst, q1_dst, q0_dst) = if use_stack {
            // SAFETY: `quantize_activation_split21_q4k_neon` only writes to
            // these slices before returning `true`, initializing all `total`
            // subblocks / `total_elems` elements prior to any read.
            unsafe {
                (
                    std::slice::from_raw_parts_mut(
                        self.stack_scales.as_mut_ptr().cast::<f32>(),
                        total,
                    ),
                    std::slice::from_raw_parts_mut(
                        self.stack_neg_sums.as_mut_ptr().cast::<f32>(),
                        total,
                    ),
                    std::slice::from_raw_parts_mut(
                        self.stack_q2.as_mut_ptr().cast::<i8>(),
                        total_elems,
                    ),
                    std::slice::from_raw_parts_mut(
                        self.stack_q1.as_mut_ptr().cast::<i8>(),
                        total_elems,
                    ),
                    std::slice::from_raw_parts_mut(
                        self.stack_q0.as_mut_ptr().cast::<i8>(),
                        total_elems,
                    ),
                )
            }
        } else {
            self.heap_scales.resize(total, 0.0f32);
            self.heap_neg_sums.resize(total, 0.0f32);
            self.heap_q2.resize(total_elems, 0i8);
            self.heap_q1.resize(total_elems, 0i8);
            self.heap_q0.resize(total_elems, 0i8);
            (
                &mut self.heap_scales[..],
                &mut self.heap_neg_sums[..],
                &mut self.heap_q2[..],
                &mut self.heap_q1[..],
                &mut self.heap_q0[..],
            )
        };
        for (idx, act) in activations.iter().enumerate() {
            debug_assert_eq!(act.len(), first.len());
            let sb0 = idx * subblocks;
            let e0 = sb0 * 32;
            // SAFETY: NEON detected; slice lengths match `subblocks` and `subblocks * 32`.
            if !unsafe {
                quantize_activation_split21_q4k_neon(
                    act,
                    subblocks,
                    &mut scales_dst[sb0..sb0 + subblocks],
                    &mut neg_dst[sb0..sb0 + subblocks],
                    &mut q2_dst[e0..e0 + subblocks * 32],
                    &mut q1_dst[e0..e0 + subblocks * 32],
                    &mut q0_dst[e0..e0 + subblocks * 32],
                )
            } {
                return false;
            }
        }
        self.subblocks = subblocks;
        self.use_stack = use_stack;
        true
    }

    #[inline(always)]
    fn row_ptrs(&self, row: usize) -> (*const f32, *const f32, *const i8, *const i8, *const i8) {
        let sb_off = row * self.subblocks;
        let el_off = sb_off * 32;
        if self.use_stack {
            unsafe {
                (
                    self.stack_scales.as_ptr().cast::<f32>().add(sb_off),
                    self.stack_neg_sums.as_ptr().cast::<f32>().add(sb_off),
                    self.stack_q2.as_ptr().cast::<i8>().add(el_off),
                    self.stack_q1.as_ptr().cast::<i8>().add(el_off),
                    self.stack_q0.as_ptr().cast::<i8>().add(el_off),
                )
            }
        } else {
            unsafe {
                (
                    self.heap_scales.as_ptr().add(sb_off),
                    self.heap_neg_sums.as_ptr().add(sb_off),
                    self.heap_q2.as_ptr().add(el_off),
                    self.heap_q1.as_ptr().add(el_off),
                    self.heap_q0.as_ptr().add(el_off),
                )
            }
        }
    }
}

#[target_feature(enable = "neon")]
unsafe fn quantize_activation_split21_q4k_neon(
    x: &[f32],
    subblocks: usize,
    x_scales: &mut [f32],
    x_neg_sums: &mut [f32],
    x_q2: &mut [i8],
    x_q1: &mut [i8],
    x_q0: &mut [i8],
) -> bool {
    const MAX_Q21: f32 = 2_080_768.0; // 127 * 16384
    let v_exp_mask = vdupq_n_u32(0x7f80_0000);
    let v_clamp_hi = vdupq_n_f32(MAX_Q21);
    let v_clamp_lo = vdupq_n_f32(-MAX_Q21);
    let v_8192 = vdupq_n_s32(8192);
    let v_64 = vdupq_n_s32(64);
    let xp = x.as_ptr();
    let p2 = x_q2.as_mut_ptr();
    let p1 = x_q1.as_mut_ptr();
    let p0 = x_q0.as_mut_ptr();
    unsafe {
        for s in 0..subblocks {
            let base = xp.add(s * 32);
            let v0 = vld1q_f32(base);
            let v1 = vld1q_f32(base.add(4));
            let v2 = vld1q_f32(base.add(8));
            let v3 = vld1q_f32(base.add(12));
            let v4 = vld1q_f32(base.add(16));
            let v5 = vld1q_f32(base.add(20));
            let v6 = vld1q_f32(base.add(24));
            let v7 = vld1q_f32(base.add(28));
            let nf0 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), v_exp_mask), v_exp_mask);
            let nf1 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v1), v_exp_mask), v_exp_mask);
            let nf2 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v2), v_exp_mask), v_exp_mask);
            let nf3 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v3), v_exp_mask), v_exp_mask);
            let nf4 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v4), v_exp_mask), v_exp_mask);
            let nf5 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v5), v_exp_mask), v_exp_mask);
            let nf6 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v6), v_exp_mask), v_exp_mask);
            let nf7 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v7), v_exp_mask), v_exp_mask);
            let any_nf = vorrq_u32(
                vorrq_u32(vorrq_u32(nf0, nf1), vorrq_u32(nf2, nf3)),
                vorrq_u32(vorrq_u32(nf4, nf5), vorrq_u32(nf6, nf7)),
            );
            if vmaxvq_u32(any_nf) != 0 {
                return false;
            }
            let sum_v = vaddq_f32(
                vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)),
                vaddq_f32(vaddq_f32(v4, v5), vaddq_f32(v6, v7)),
            );
            *x_neg_sums.get_unchecked_mut(s) = -vaddvq_f32(sum_v);
            let m01 = vmaxq_f32(vabsq_f32(v0), vabsq_f32(v1));
            let m23 = vmaxq_f32(vabsq_f32(v2), vabsq_f32(v3));
            let m45 = vmaxq_f32(vabsq_f32(v4), vabsq_f32(v5));
            let m67 = vmaxq_f32(vabsq_f32(v6), vabsq_f32(v7));
            let amax = vmaxvq_f32(vmaxq_f32(vmaxq_f32(m01, m23), vmaxq_f32(m45, m67)));
            let d2 = p2.add(s * 32);
            let d1 = p1.add(s * 32);
            let d0 = p0.add(s * 32);
            if amax == 0.0 {
                *x_scales.get_unchecked_mut(s) = 0.0;
                let z = vdupq_n_s8(0);
                vst1q_s8(d2, z);
                vst1q_s8(d2.add(16), z);
                vst1q_s8(d1, z);
                vst1q_s8(d1.add(16), z);
                vst1q_s8(d0, z);
                vst1q_s8(d0.add(16), z);
            } else {
                *x_scales.get_unchecked_mut(s) = amax / MAX_Q21;
                let inv_scale = vdupq_n_f32(MAX_Q21 / amax);
                macro_rules! q4 {
                    ($v:expr) => {{
                        let clamped =
                            vmaxq_f32(vminq_f32(vmulq_f32($v, inv_scale), v_clamp_hi), v_clamp_lo);
                        let q21 = vcvtnq_s32_f32(clamped);
                        let b2 = vshrq_n_s32::<14>(vaddq_s32(q21, v_8192));
                        let rem1 = vsubq_s32(q21, vshlq_n_s32::<14>(b2));
                        let b1 = vshrq_n_s32::<7>(vaddq_s32(rem1, v_64));
                        let b0 = vsubq_s32(rem1, vshlq_n_s32::<7>(b1));
                        (vmovn_s32(b2), vmovn_s32(b1), vmovn_s32(b0))
                    }};
                }
                let (a0, b0, c0) = q4!(v0);
                let (a1, b1, c1) = q4!(v1);
                let (a2, b2, c2) = q4!(v2);
                let (a3, b3, c3) = q4!(v3);
                let (a4, b4, c4) = q4!(v4);
                let (a5, b5, c5) = q4!(v5);
                let (a6, b6, c6) = q4!(v6);
                let (a7, b7, c7) = q4!(v7);
                vst1q_s8(
                    d2,
                    vcombine_s8(
                        vmovn_s16(vcombine_s16(a0, a1)),
                        vmovn_s16(vcombine_s16(a2, a3)),
                    ),
                );
                vst1q_s8(
                    d2.add(16),
                    vcombine_s8(
                        vmovn_s16(vcombine_s16(a4, a5)),
                        vmovn_s16(vcombine_s16(a6, a7)),
                    ),
                );
                vst1q_s8(
                    d1,
                    vcombine_s8(
                        vmovn_s16(vcombine_s16(b0, b1)),
                        vmovn_s16(vcombine_s16(b2, b3)),
                    ),
                );
                vst1q_s8(
                    d1.add(16),
                    vcombine_s8(
                        vmovn_s16(vcombine_s16(b4, b5)),
                        vmovn_s16(vcombine_s16(b6, b7)),
                    ),
                );
                vst1q_s8(
                    d0,
                    vcombine_s8(
                        vmovn_s16(vcombine_s16(c0, c1)),
                        vmovn_s16(vcombine_s16(c2, c3)),
                    ),
                );
                vst1q_s8(
                    d0.add(16),
                    vcombine_s8(
                        vmovn_s16(vcombine_s16(c4, c5)),
                        vmovn_s16(vcombine_s16(c6, c7)),
                    ),
                );
            }
        }
    }
    true
}

#[inline]
#[target_feature(enable = "neon,dotprod")]
#[allow(clippy::too_many_arguments)]
unsafe fn dot_nibble_sdot21(
    u0: uint8x16_t,
    u1: uint8x16_t,
    a2_0: int8x16_t,
    a2_1: int8x16_t,
    a1_0: int8x16_t,
    a1_1: int8x16_t,
    a0_0: int8x16_t,
    a0_1: int8x16_t,
    zero: int32x4_t,
) -> int32x4_t {
    let q0s = vreinterpretq_s8_u8(u0);
    let q1s = vreinterpretq_s8_u8(u1);
    let d2 = vdotq_s32(vdotq_s32(zero, q0s, a2_0), q1s, a2_1);
    let d1 = vdotq_s32(vdotq_s32(zero, q0s, a1_0), q1s, a1_1);
    let d0 = vdotq_s32(vdotq_s32(zero, q0s, a0_0), q1s, a0_1);
    vaddq_s32(vaddq_s32(vshlq_n_s32::<14>(d2), vshlq_n_s32::<7>(d1)), d0)
}

/// High-throughput 8-row Q4_K projection using ARM64 `SDOT` on 21-bit
/// radix-128 split activations (`~2.4e-7` precision, single `qs` load per
/// pair, next-tile prefetch for `blocks <= 2`).
#[target_feature(enable = "neon,fp16,dotprod")]
pub(super) unsafe fn project_q4_k_sdot21_fp16(
    bank: &Bank<'_>,
    first: usize,
    batch: &Split21Q4kBatch,
    batch_row: usize,
    input: &[f32],
    output: &mut [f32],
) {
    let blocks = bank.depth / 256;
    let row_stride = blocks * 144;
    let full8 = output.len() / 8 * 8;
    let full4 = output.len() / 4 * 4;
    let base = bank.data.as_ptr();
    let (x_scales, x_neg_sums, x_q2, x_q1, x_q0) = batch.row_ptrs(batch_row);
    let mask_lo = vdupq_n_u8(0x0f);
    let zero = vdupq_n_s32(0);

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
            if blocks <= 2 && row + 8 < full8 {
                let pf = 8 * row_stride;
                std::arch::asm!(
                    "prfm pldl1strm, [{p0}]",
                    "prfm pldl1strm, [{p0}, #128]",
                    "prfm pldl1strm, [{p1}]",
                    "prfm pldl1strm, [{p1}, #128]",
                    "prfm pldl1strm, [{p2}]",
                    "prfm pldl1strm, [{p2}, #128]",
                    "prfm pldl1strm, [{p3}]",
                    "prfm pldl1strm, [{p3}, #128]",
                    "prfm pldl1strm, [{p4}]",
                    "prfm pldl1strm, [{p4}, #128]",
                    "prfm pldl1strm, [{p5}]",
                    "prfm pldl1strm, [{p5}, #128]",
                    "prfm pldl1strm, [{p6}]",
                    "prfm pldl1strm, [{p6}, #128]",
                    "prfm pldl1strm, [{p7}]",
                    "prfm pldl1strm, [{p7}, #128]",
                    p0 = in(reg) r0.add(pf),
                    p1 = in(reg) r1.add(pf),
                    p2 = in(reg) r2.add(pf),
                    p3 = in(reg) r3.add(pf),
                    p4 = in(reg) r4.add(pf),
                    p5 = in(reg) r5.add(pf),
                    p6 = in(reg) r6.add(pf),
                    p7 = in(reg) r7.add(pf),
                    options(nostack, readonly, preserves_flags),
                );
            }
            let mut acc_a0 = vdupq_n_f32(0.0);
            let mut acc_a1 = vdupq_n_f32(0.0);
            let mut acc_b0 = vdupq_n_f32(0.0);
            let mut acc_b1 = vdupq_n_f32(0.0);
            for block in 0..blocks {
                if block + 2 < blocks {
                    let pf = (block + 2) * 144;
                    std::arch::asm!(
                        "prfm pldl1strm, [{p0}]",
                        "prfm pldl1strm, [{p0}, #64]",
                        "prfm pldl1strm, [{p1}]",
                        "prfm pldl1strm, [{p1}, #64]",
                        "prfm pldl1strm, [{p2}]",
                        "prfm pldl1strm, [{p2}, #64]",
                        "prfm pldl1strm, [{p3}]",
                        "prfm pldl1strm, [{p3}, #64]",
                        "prfm pldl1strm, [{p4}]",
                        "prfm pldl1strm, [{p4}, #64]",
                        "prfm pldl1strm, [{p5}]",
                        "prfm pldl1strm, [{p5}, #64]",
                        "prfm pldl1strm, [{p6}]",
                        "prfm pldl1strm, [{p6}, #64]",
                        "prfm pldl1strm, [{p7}]",
                        "prfm pldl1strm, [{p7}, #64]",
                        p0 = in(reg) r0.add(pf),
                        p1 = in(reg) r1.add(pf),
                        p2 = in(reg) r2.add(pf),
                        p3 = in(reg) r3.add(pf),
                        p4 = in(reg) r4.add(pf),
                        p5 = in(reg) r5.add(pf),
                        p6 = in(reg) r6.add(pf),
                        p7 = in(reg) r7.add(pf),
                        options(nostack, readonly, preserves_flags),
                    );
                } else if blocks > 2 && row + 8 < full8 {
                    let pf = 8 * row_stride + (block + 2 - blocks) * 144;
                    std::arch::asm!(
                        "prfm pldl1strm, [{p0}]",
                        "prfm pldl1strm, [{p0}, #64]",
                        "prfm pldl1strm, [{p1}]",
                        "prfm pldl1strm, [{p1}, #64]",
                        "prfm pldl1strm, [{p2}]",
                        "prfm pldl1strm, [{p2}, #64]",
                        "prfm pldl1strm, [{p3}]",
                        "prfm pldl1strm, [{p3}, #64]",
                        "prfm pldl1strm, [{p4}]",
                        "prfm pldl1strm, [{p4}, #64]",
                        "prfm pldl1strm, [{p5}]",
                        "prfm pldl1strm, [{p5}, #64]",
                        "prfm pldl1strm, [{p6}]",
                        "prfm pldl1strm, [{p6}, #64]",
                        "prfm pldl1strm, [{p7}]",
                        "prfm pldl1strm, [{p7}, #64]",
                        p0 = in(reg) r0.add(pf),
                        p1 = in(reg) r1.add(pf),
                        p2 = in(reg) r2.add(pf),
                        p3 = in(reg) r3.add(pf),
                        p4 = in(reg) r4.add(pf),
                        p5 = in(reg) r5.add(pf),
                        p6 = in(reg) r6.add(pf),
                        p7 = in(reg) r7.add(pf),
                        options(nostack, readonly, preserves_flags),
                    );
                }
                let boff = block * 144;
                let (b0, b1, b2, b3) = (r0.add(boff), r1.add(boff), r2.add(boff), r3.add(boff));
                let (b4, b5, b6, b7) = (r4.add(boff), r5.add(boff), r6.add(boff), r7.add(boff));
                let (da, dma) = decode_f16_4rows(b0, b1, b2, b3);
                let (db, dmb) = decode_f16_4rows(b4, b5, b6, b7);

                macro_rules! run_pair_sdot21 {
                    ($pair:literal, $hi:literal) => {{
                        let qs_off = 16 + $pair * 32;
                        let sb_lo = block * 8 + $pair * 2;
                        let sb_hi = sb_lo + 1;
                        let xoff_lo = sb_lo * 32;
                        let xoff_hi = sb_hi * 32;

                        // Low nibbles across all 8 rows: 6 activation vectors in registers.
                        let a2_0 = vld1q_s8(x_q2.add(xoff_lo));
                        let a2_1 = vld1q_s8(x_q2.add(xoff_lo + 16));
                        let a1_0 = vld1q_s8(x_q1.add(xoff_lo));
                        let a1_1 = vld1q_s8(x_q1.add(xoff_lo + 16));
                        let a0_0 = vld1q_s8(x_q0.add(xoff_lo));
                        let a0_1 = vld1q_s8(x_q0.add(xoff_lo + 16));
                        let xs_lo = *x_scales.add(sb_lo);
                        let ns_lo = *x_neg_sums.add(sb_lo);

                        let (sa_lo, ma_lo) =
                            load_sm_4rows::<$hi>(b0, b1, b2, b3, da, dma, $pair * 2);
                        let r0_lo = dot_nibble_sdot21(
                            vandq_u8(vld1q_u8(b0.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b0.add(qs_off + 16)), mask_lo),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r1_lo = dot_nibble_sdot21(
                            vandq_u8(vld1q_u8(b1.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b1.add(qs_off + 16)), mask_lo),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r2_lo = dot_nibble_sdot21(
                            vandq_u8(vld1q_u8(b2.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b2.add(qs_off + 16)), mask_lo),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r3_lo = dot_nibble_sdot21(
                            vandq_u8(vld1q_u8(b3.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b3.add(qs_off + 16)), mask_lo),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let dots_a_lo =
                            vpaddq_s32(vpaddq_s32(r0_lo, r1_lo), vpaddq_s32(r2_lo, r3_lo));
                        acc_a0 =
                            vfmaq_f32(acc_a0, vmulq_n_f32(sa_lo, xs_lo), vcvtq_f32_s32(dots_a_lo));
                        acc_a0 = vfmaq_n_f32(acc_a0, ma_lo, ns_lo);

                        let (sb_lo_v, mb_lo_v) =
                            load_sm_4rows::<$hi>(b4, b5, b6, b7, db, dmb, $pair * 2);
                        let r4_lo = dot_nibble_sdot21(
                            vandq_u8(vld1q_u8(b4.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b4.add(qs_off + 16)), mask_lo),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r5_lo = dot_nibble_sdot21(
                            vandq_u8(vld1q_u8(b5.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b5.add(qs_off + 16)), mask_lo),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r6_lo = dot_nibble_sdot21(
                            vandq_u8(vld1q_u8(b6.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b6.add(qs_off + 16)), mask_lo),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r7_lo = dot_nibble_sdot21(
                            vandq_u8(vld1q_u8(b7.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b7.add(qs_off + 16)), mask_lo),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let dots_b_lo =
                            vpaddq_s32(vpaddq_s32(r4_lo, r5_lo), vpaddq_s32(r6_lo, r7_lo));
                        acc_b0 = vfmaq_f32(
                            acc_b0,
                            vmulq_n_f32(sb_lo_v, xs_lo),
                            vcvtq_f32_s32(dots_b_lo),
                        );
                        acc_b0 = vfmaq_n_f32(acc_b0, mb_lo_v, ns_lo);

                        // High nibbles across all 8 rows.
                        let a2_0 = vld1q_s8(x_q2.add(xoff_hi));
                        let a2_1 = vld1q_s8(x_q2.add(xoff_hi + 16));
                        let a1_0 = vld1q_s8(x_q1.add(xoff_hi));
                        let a1_1 = vld1q_s8(x_q1.add(xoff_hi + 16));
                        let a0_0 = vld1q_s8(x_q0.add(xoff_hi));
                        let a0_1 = vld1q_s8(x_q0.add(xoff_hi + 16));
                        let xs_hi = *x_scales.add(sb_hi);
                        let ns_hi = *x_neg_sums.add(sb_hi);

                        let (sa_hi, ma_hi) =
                            load_sm_4rows::<$hi>(b0, b1, b2, b3, da, dma, $pair * 2 + 1);
                        let r0_hi = dot_nibble_sdot21(
                            vshrq_n_u8::<4>(vld1q_u8(b0.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b0.add(qs_off + 16))),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r1_hi = dot_nibble_sdot21(
                            vshrq_n_u8::<4>(vld1q_u8(b1.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b1.add(qs_off + 16))),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r2_hi = dot_nibble_sdot21(
                            vshrq_n_u8::<4>(vld1q_u8(b2.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b2.add(qs_off + 16))),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r3_hi = dot_nibble_sdot21(
                            vshrq_n_u8::<4>(vld1q_u8(b3.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b3.add(qs_off + 16))),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let dots_a_hi =
                            vpaddq_s32(vpaddq_s32(r0_hi, r1_hi), vpaddq_s32(r2_hi, r3_hi));
                        acc_a1 =
                            vfmaq_f32(acc_a1, vmulq_n_f32(sa_hi, xs_hi), vcvtq_f32_s32(dots_a_hi));
                        acc_a1 = vfmaq_n_f32(acc_a1, ma_hi, ns_hi);

                        let (sb_hi_v, mb_hi_v) =
                            load_sm_4rows::<$hi>(b4, b5, b6, b7, db, dmb, $pair * 2 + 1);
                        let r4_hi = dot_nibble_sdot21(
                            vshrq_n_u8::<4>(vld1q_u8(b4.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b4.add(qs_off + 16))),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r5_hi = dot_nibble_sdot21(
                            vshrq_n_u8::<4>(vld1q_u8(b5.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b5.add(qs_off + 16))),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r6_hi = dot_nibble_sdot21(
                            vshrq_n_u8::<4>(vld1q_u8(b6.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b6.add(qs_off + 16))),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r7_hi = dot_nibble_sdot21(
                            vshrq_n_u8::<4>(vld1q_u8(b7.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b7.add(qs_off + 16))),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let dots_b_hi =
                            vpaddq_s32(vpaddq_s32(r4_hi, r5_hi), vpaddq_s32(r6_hi, r7_hi));
                        acc_b1 = vfmaq_f32(
                            acc_b1,
                            vmulq_n_f32(sb_hi_v, xs_hi),
                            vcvtq_f32_s32(dots_b_hi),
                        );
                        acc_b1 = vfmaq_n_f32(acc_b1, mb_hi_v, ns_hi);
                    }};
                }
                run_pair_sdot21!(0, false);
                run_pair_sdot21!(1, false);
                run_pair_sdot21!(2, true);
                run_pair_sdot21!(3, true);
            }
            vst1q_f32(output.as_mut_ptr().add(row), vaddq_f32(acc_a0, acc_a1));
            vst1q_f32(output.as_mut_ptr().add(row + 4), vaddq_f32(acc_b0, acc_b1));
        }

        for row in (full8..full4).step_by(4) {
            let r0 = base.add((first + row) * row_stride);
            let r1 = base.add((first + row + 1) * row_stride);
            let r2 = base.add((first + row + 2) * row_stride);
            let r3 = base.add((first + row + 3) * row_stride);
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            for block in 0..blocks {
                let boff = block * 144;
                let (b0, b1, b2, b3) = (r0.add(boff), r1.add(boff), r2.add(boff), r3.add(boff));
                let (da, dma) = decode_f16_4rows(b0, b1, b2, b3);
                macro_rules! run_pair4_sdot21 {
                    ($pair:literal, $hi:literal) => {{
                        let qs_off = 16 + $pair * 32;
                        let sb_lo = block * 8 + $pair * 2;
                        let sb_hi = sb_lo + 1;
                        let xoff_lo = sb_lo * 32;
                        let xoff_hi = sb_hi * 32;

                        let a2_0 = vld1q_s8(x_q2.add(xoff_lo));
                        let a2_1 = vld1q_s8(x_q2.add(xoff_lo + 16));
                        let a1_0 = vld1q_s8(x_q1.add(xoff_lo));
                        let a1_1 = vld1q_s8(x_q1.add(xoff_lo + 16));
                        let a0_0 = vld1q_s8(x_q0.add(xoff_lo));
                        let a0_1 = vld1q_s8(x_q0.add(xoff_lo + 16));
                        let xs_lo = *x_scales.add(sb_lo);
                        let ns_lo = *x_neg_sums.add(sb_lo);
                        let (sa_lo, ma_lo) =
                            load_sm_4rows::<$hi>(b0, b1, b2, b3, da, dma, $pair * 2);
                        let r0_lo = dot_nibble_sdot21(
                            vandq_u8(vld1q_u8(b0.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b0.add(qs_off + 16)), mask_lo),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r1_lo = dot_nibble_sdot21(
                            vandq_u8(vld1q_u8(b1.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b1.add(qs_off + 16)), mask_lo),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r2_lo = dot_nibble_sdot21(
                            vandq_u8(vld1q_u8(b2.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b2.add(qs_off + 16)), mask_lo),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r3_lo = dot_nibble_sdot21(
                            vandq_u8(vld1q_u8(b3.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b3.add(qs_off + 16)), mask_lo),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let dots_lo =
                            vpaddq_s32(vpaddq_s32(r0_lo, r1_lo), vpaddq_s32(r2_lo, r3_lo));
                        acc0 = vfmaq_f32(acc0, vmulq_n_f32(sa_lo, xs_lo), vcvtq_f32_s32(dots_lo));
                        acc0 = vfmaq_n_f32(acc0, ma_lo, ns_lo);

                        let a2_0 = vld1q_s8(x_q2.add(xoff_hi));
                        let a2_1 = vld1q_s8(x_q2.add(xoff_hi + 16));
                        let a1_0 = vld1q_s8(x_q1.add(xoff_hi));
                        let a1_1 = vld1q_s8(x_q1.add(xoff_hi + 16));
                        let a0_0 = vld1q_s8(x_q0.add(xoff_hi));
                        let a0_1 = vld1q_s8(x_q0.add(xoff_hi + 16));
                        let xs_hi = *x_scales.add(sb_hi);
                        let ns_hi = *x_neg_sums.add(sb_hi);
                        let (sa_hi, ma_hi) =
                            load_sm_4rows::<$hi>(b0, b1, b2, b3, da, dma, $pair * 2 + 1);
                        let r0_hi = dot_nibble_sdot21(
                            vshrq_n_u8::<4>(vld1q_u8(b0.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b0.add(qs_off + 16))),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r1_hi = dot_nibble_sdot21(
                            vshrq_n_u8::<4>(vld1q_u8(b1.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b1.add(qs_off + 16))),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r2_hi = dot_nibble_sdot21(
                            vshrq_n_u8::<4>(vld1q_u8(b2.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b2.add(qs_off + 16))),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let r3_hi = dot_nibble_sdot21(
                            vshrq_n_u8::<4>(vld1q_u8(b3.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b3.add(qs_off + 16))),
                            a2_0,
                            a2_1,
                            a1_0,
                            a1_1,
                            a0_0,
                            a0_1,
                            zero,
                        );
                        let dots_hi =
                            vpaddq_s32(vpaddq_s32(r0_hi, r1_hi), vpaddq_s32(r2_hi, r3_hi));
                        acc1 = vfmaq_f32(acc1, vmulq_n_f32(sa_hi, xs_hi), vcvtq_f32_s32(dots_hi));
                        acc1 = vfmaq_n_f32(acc1, ma_hi, ns_hi);
                    }};
                }
                run_pair4_sdot21!(0, false);
                run_pair4_sdot21!(1, false);
                run_pair4_sdot21!(2, true);
                run_pair4_sdot21!(3, true);
            }
            vst1q_f32(output.as_mut_ptr().add(row), vaddq_f32(acc0, acc1));
        }
    }
    let mut scratch = [0.; 256];
    for (column, value) in output[full4..].iter_mut().enumerate() {
        *value = bank.dot(first + full4 + column, input, &mut scratch);
    }
}

/// Precomputed per-subblock negative sums (`-sum(x[s*32 .. (s+1)*32])`) for a
/// batch of activation rows used by factored exact-FP32 Q4_K projections
/// (`d_sc * dot_f32(q, x) + dmin_m * (-sum_x)`). Keeps decode batches with
/// `rows * (K / 32) <= 512` completely stack-allocated with zero heap traffic.
pub(crate) struct FactoredQ4kBatch {
    stack_neg_sums: [f32; 512],
    heap_neg_sums: Vec<f32>,
    subblocks: usize,
    use_stack: bool,
}

impl FactoredQ4kBatch {
    /// Precompute `-sum(x)` per 32-element subblock for every activation row
    /// when all inputs are finite and NEON + FP16 is available. Returns `None`
    /// on non-finite input so callers fall back to exact sequential `Bank::dot`.
    pub(crate) fn prepare(activations: &[&[f32]]) -> Option<Self> {
        let first = activations.first()?;
        if !first.len().is_multiple_of(256)
            || !std::arch::is_aarch64_feature_detected!("neon")
            || !std::arch::is_aarch64_feature_detected!("fp16")
        {
            return None;
        }
        let subblocks = first.len() / 32;
        let total = activations.len().checked_mul(subblocks)?;
        let mut stack_neg_sums = [0.0f32; 512];
        let mut heap_neg_sums = Vec::new();
        let use_stack = total <= stack_neg_sums.len();
        let dst = if use_stack {
            &mut stack_neg_sums[..total]
        } else {
            heap_neg_sums.resize(total, 0.0f32);
            &mut heap_neg_sums[..]
        };
        for (idx, act) in activations.iter().enumerate() {
            debug_assert_eq!(act.len(), first.len());
            let row_dst = &mut dst[idx * subblocks..(idx + 1) * subblocks];
            // SAFETY: NEON feature detected; `act.len() == subblocks * 32`.
            if !unsafe { prepare_q4k_neg_sums_neon(act, subblocks, row_dst) } {
                return None;
            }
        }
        Some(Self {
            stack_neg_sums,
            heap_neg_sums,
            subblocks,
            use_stack,
        })
    }

    #[inline(always)]
    fn neg_sums_ptr(&self, row: usize) -> *const f32 {
        let base = if self.use_stack {
            self.stack_neg_sums.as_ptr()
        } else {
            self.heap_neg_sums.as_ptr()
        };
        // SAFETY: callers index only rows validated in `prepare`.
        unsafe { base.add(row * self.subblocks) }
    }
}

#[target_feature(enable = "neon")]
unsafe fn prepare_q4k_neg_sums_neon(x: &[f32], subblocks: usize, dst: &mut [f32]) -> bool {
    let v_exp_mask = vdupq_n_u32(0x7f80_0000);
    let xp = x.as_ptr();
    unsafe {
        for s in 0..subblocks {
            let base = xp.add(s * 32);
            let v0 = vld1q_f32(base);
            let v1 = vld1q_f32(base.add(4));
            let v2 = vld1q_f32(base.add(8));
            let v3 = vld1q_f32(base.add(12));
            let v4 = vld1q_f32(base.add(16));
            let v5 = vld1q_f32(base.add(20));
            let v6 = vld1q_f32(base.add(24));
            let v7 = vld1q_f32(base.add(28));
            let nf0 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), v_exp_mask), v_exp_mask);
            let nf1 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v1), v_exp_mask), v_exp_mask);
            let nf2 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v2), v_exp_mask), v_exp_mask);
            let nf3 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v3), v_exp_mask), v_exp_mask);
            let nf4 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v4), v_exp_mask), v_exp_mask);
            let nf5 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v5), v_exp_mask), v_exp_mask);
            let nf6 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v6), v_exp_mask), v_exp_mask);
            let nf7 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v7), v_exp_mask), v_exp_mask);
            let any_nf = vorrq_u32(
                vorrq_u32(vorrq_u32(nf0, nf1), vorrq_u32(nf2, nf3)),
                vorrq_u32(vorrq_u32(nf4, nf5), vorrq_u32(nf6, nf7)),
            );
            if vmaxvq_u32(any_nf) != 0 {
                return false;
            }
            let sum_v = vaddq_f32(
                vaddq_f32(vaddq_f32(v0, v1), vaddq_f32(v2, v3)),
                vaddq_f32(vaddq_f32(v4, v5), vaddq_f32(v6, v7)),
            );
            *dst.get_unchecked_mut(s) = -vaddvq_f32(sum_v);
        }
    }
    true
}

/// High-throughput 8-row exact-FP32 factored Q4_K projection: computes
/// `acc += d_sc * dot_f32(q, x) + dmin_m * (-sum_x)` per 32-element subblock
/// with zero activation quantization error, zero transposes, and streaming
/// prefetch across both multi-block and 2-block (`ffn_down_exps`) tiles.
#[target_feature(enable = "neon,fp16")]
pub(super) unsafe fn project_q4_k_factored_fp16(
    bank: &Bank<'_>,
    first: usize,
    batch: &FactoredQ4kBatch,
    batch_row: usize,
    input: &[f32],
    output: &mut [f32],
) {
    let blocks = bank.depth / 256;
    let row_stride = blocks * 144;
    let full8 = output.len() / 8 * 8;
    let full4 = output.len() / 4 * 4;
    let base = bank.data.as_ptr();
    let xp = input.as_ptr();
    let x_neg_sums = batch.neg_sums_ptr(batch_row);
    let mask_lo = vdupq_n_u8(0x0f);

    macro_rules! dot_nibble32_f32 {
        ($u0:expr, $u1:expr, $x0:expr, $x1:expr, $x2:expr, $x3:expr, $x4:expr, $x5:expr, $x6:expr, $x7:expr) => {{
            let lo0 = vmovl_u8(vget_low_u8($u0));
            let hi0 = vmovl_high_u8($u0);
            let lo1 = vmovl_u8(vget_low_u8($u1));
            let hi1 = vmovl_high_u8($u1);
            let mut s0 = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo0))), $x0);
            let mut s1 = vmulq_f32(vcvtq_f32_u32(vmovl_high_u16(lo0)), $x1);
            s0 = vfmaq_f32(s0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi0))), $x2);
            s1 = vfmaq_f32(s1, vcvtq_f32_u32(vmovl_high_u16(hi0)), $x3);
            s0 = vfmaq_f32(s0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo1))), $x4);
            s1 = vfmaq_f32(s1, vcvtq_f32_u32(vmovl_high_u16(lo1)), $x5);
            s0 = vfmaq_f32(s0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi1))), $x6);
            s1 = vfmaq_f32(s1, vcvtq_f32_u32(vmovl_high_u16(hi1)), $x7);
            vaddq_f32(s0, s1)
        }};
    }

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
            if blocks <= 2 && row + 8 < full8 {
                let pf = 8 * row_stride;
                std::arch::asm!(
                    "prfm pldl1strm, [{p0}]",
                    "prfm pldl1strm, [{p0}, #128]",
                    "prfm pldl1strm, [{p1}]",
                    "prfm pldl1strm, [{p1}, #128]",
                    "prfm pldl1strm, [{p2}]",
                    "prfm pldl1strm, [{p2}, #128]",
                    "prfm pldl1strm, [{p3}]",
                    "prfm pldl1strm, [{p3}, #128]",
                    "prfm pldl1strm, [{p4}]",
                    "prfm pldl1strm, [{p4}, #128]",
                    "prfm pldl1strm, [{p5}]",
                    "prfm pldl1strm, [{p5}, #128]",
                    "prfm pldl1strm, [{p6}]",
                    "prfm pldl1strm, [{p6}, #128]",
                    "prfm pldl1strm, [{p7}]",
                    "prfm pldl1strm, [{p7}, #128]",
                    p0 = in(reg) r0.add(pf),
                    p1 = in(reg) r1.add(pf),
                    p2 = in(reg) r2.add(pf),
                    p3 = in(reg) r3.add(pf),
                    p4 = in(reg) r4.add(pf),
                    p5 = in(reg) r5.add(pf),
                    p6 = in(reg) r6.add(pf),
                    p7 = in(reg) r7.add(pf),
                    options(nostack, readonly, preserves_flags),
                );
            }
            let mut acc_a0 = vdupq_n_f32(0.0);
            let mut acc_a1 = vdupq_n_f32(0.0);
            let mut acc_b0 = vdupq_n_f32(0.0);
            let mut acc_b1 = vdupq_n_f32(0.0);
            for block in 0..blocks {
                if block + 2 < blocks {
                    let pf = (block + 2) * 144;
                    std::arch::asm!(
                        "prfm pldl1strm, [{p0}]",
                        "prfm pldl1strm, [{p0}, #64]",
                        "prfm pldl1strm, [{p1}]",
                        "prfm pldl1strm, [{p1}, #64]",
                        "prfm pldl1strm, [{p2}]",
                        "prfm pldl1strm, [{p2}, #64]",
                        "prfm pldl1strm, [{p3}]",
                        "prfm pldl1strm, [{p3}, #64]",
                        "prfm pldl1strm, [{p4}]",
                        "prfm pldl1strm, [{p4}, #64]",
                        "prfm pldl1strm, [{p5}]",
                        "prfm pldl1strm, [{p5}, #64]",
                        "prfm pldl1strm, [{p6}]",
                        "prfm pldl1strm, [{p6}, #64]",
                        "prfm pldl1strm, [{p7}]",
                        "prfm pldl1strm, [{p7}, #64]",
                        p0 = in(reg) r0.add(pf),
                        p1 = in(reg) r1.add(pf),
                        p2 = in(reg) r2.add(pf),
                        p3 = in(reg) r3.add(pf),
                        p4 = in(reg) r4.add(pf),
                        p5 = in(reg) r5.add(pf),
                        p6 = in(reg) r6.add(pf),
                        p7 = in(reg) r7.add(pf),
                        options(nostack, readonly, preserves_flags),
                    );
                }
                let boff = block * 144;
                let (b0, b1, b2, b3) = (r0.add(boff), r1.add(boff), r2.add(boff), r3.add(boff));
                let (b4, b5, b6, b7) = (r4.add(boff), r5.add(boff), r6.add(boff), r7.add(boff));
                let (da, dma) = decode_f16_4rows(b0, b1, b2, b3);
                let (db, dmb) = decode_f16_4rows(b4, b5, b6, b7);

                macro_rules! run_pair_factored {
                    ($pair:literal, $hi:literal) => {{
                        let qs_off = 16 + $pair * 32;
                        let sb_lo = block * 8 + $pair * 2;
                        let sb_hi = sb_lo + 1;
                        let x_lo = xp.add(sb_lo * 32);
                        let x_hi = xp.add(sb_hi * 32);
                        let ns_lo = *x_neg_sums.add(sb_lo);
                        let ns_hi = *x_neg_sums.add(sb_hi);

                        // Low nibbles across all 8 rows with x_lo[0..32] resident in 8 regs.
                        let x0 = vld1q_f32(x_lo);
                        let x1 = vld1q_f32(x_lo.add(4));
                        let x2 = vld1q_f32(x_lo.add(8));
                        let x3 = vld1q_f32(x_lo.add(12));
                        let x4 = vld1q_f32(x_lo.add(16));
                        let x5 = vld1q_f32(x_lo.add(20));
                        let x6 = vld1q_f32(x_lo.add(24));
                        let x7 = vld1q_f32(x_lo.add(28));
                        let (sa_lo, ma_lo) =
                            load_sm_4rows::<$hi>(b0, b1, b2, b3, da, dma, $pair * 2);
                        let l0 = dot_nibble32_f32!(
                            vandq_u8(vld1q_u8(b0.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b0.add(qs_off + 16)), mask_lo),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let l1 = dot_nibble32_f32!(
                            vandq_u8(vld1q_u8(b1.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b1.add(qs_off + 16)), mask_lo),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let l2 = dot_nibble32_f32!(
                            vandq_u8(vld1q_u8(b2.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b2.add(qs_off + 16)), mask_lo),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let l3 = dot_nibble32_f32!(
                            vandq_u8(vld1q_u8(b3.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b3.add(qs_off + 16)), mask_lo),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let dots_a_lo = vpaddq_f32(vpaddq_f32(l0, l1), vpaddq_f32(l2, l3));
                        acc_a0 = vfmaq_f32(acc_a0, sa_lo, dots_a_lo);
                        acc_a0 = vfmaq_n_f32(acc_a0, ma_lo, ns_lo);

                        let (sb_lo_v, mb_lo_v) =
                            load_sm_4rows::<$hi>(b4, b5, b6, b7, db, dmb, $pair * 2);
                        let l4 = dot_nibble32_f32!(
                            vandq_u8(vld1q_u8(b4.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b4.add(qs_off + 16)), mask_lo),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let l5 = dot_nibble32_f32!(
                            vandq_u8(vld1q_u8(b5.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b5.add(qs_off + 16)), mask_lo),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let l6 = dot_nibble32_f32!(
                            vandq_u8(vld1q_u8(b6.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b6.add(qs_off + 16)), mask_lo),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let l7 = dot_nibble32_f32!(
                            vandq_u8(vld1q_u8(b7.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b7.add(qs_off + 16)), mask_lo),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let dots_b_lo = vpaddq_f32(vpaddq_f32(l4, l5), vpaddq_f32(l6, l7));
                        acc_b0 = vfmaq_f32(acc_b0, sb_lo_v, dots_b_lo);
                        acc_b0 = vfmaq_n_f32(acc_b0, mb_lo_v, ns_lo);

                        // High nibbles across all 8 rows with x_hi[0..32] resident in 8 regs.
                        let x0 = vld1q_f32(x_hi);
                        let x1 = vld1q_f32(x_hi.add(4));
                        let x2 = vld1q_f32(x_hi.add(8));
                        let x3 = vld1q_f32(x_hi.add(12));
                        let x4 = vld1q_f32(x_hi.add(16));
                        let x5 = vld1q_f32(x_hi.add(20));
                        let x6 = vld1q_f32(x_hi.add(24));
                        let x7 = vld1q_f32(x_hi.add(28));
                        let (sa_hi, ma_hi) =
                            load_sm_4rows::<$hi>(b0, b1, b2, b3, da, dma, $pair * 2 + 1);
                        let h0 = dot_nibble32_f32!(
                            vshrq_n_u8::<4>(vld1q_u8(b0.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b0.add(qs_off + 16))),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let h1 = dot_nibble32_f32!(
                            vshrq_n_u8::<4>(vld1q_u8(b1.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b1.add(qs_off + 16))),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let h2 = dot_nibble32_f32!(
                            vshrq_n_u8::<4>(vld1q_u8(b2.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b2.add(qs_off + 16))),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let h3 = dot_nibble32_f32!(
                            vshrq_n_u8::<4>(vld1q_u8(b3.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b3.add(qs_off + 16))),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let dots_a_hi = vpaddq_f32(vpaddq_f32(h0, h1), vpaddq_f32(h2, h3));
                        acc_a1 = vfmaq_f32(acc_a1, sa_hi, dots_a_hi);
                        acc_a1 = vfmaq_n_f32(acc_a1, ma_hi, ns_hi);

                        let (sb_hi_v, mb_hi_v) =
                            load_sm_4rows::<$hi>(b4, b5, b6, b7, db, dmb, $pair * 2 + 1);
                        let h4 = dot_nibble32_f32!(
                            vshrq_n_u8::<4>(vld1q_u8(b4.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b4.add(qs_off + 16))),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let h5 = dot_nibble32_f32!(
                            vshrq_n_u8::<4>(vld1q_u8(b5.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b5.add(qs_off + 16))),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let h6 = dot_nibble32_f32!(
                            vshrq_n_u8::<4>(vld1q_u8(b6.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b6.add(qs_off + 16))),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let h7 = dot_nibble32_f32!(
                            vshrq_n_u8::<4>(vld1q_u8(b7.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b7.add(qs_off + 16))),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let dots_b_hi = vpaddq_f32(vpaddq_f32(h4, h5), vpaddq_f32(h6, h7));
                        acc_b1 = vfmaq_f32(acc_b1, sb_hi_v, dots_b_hi);
                        acc_b1 = vfmaq_n_f32(acc_b1, mb_hi_v, ns_hi);
                    }};
                }
                run_pair_factored!(0, false);
                run_pair_factored!(1, false);
                run_pair_factored!(2, true);
                run_pair_factored!(3, true);
            }
            vst1q_f32(output.as_mut_ptr().add(row), vaddq_f32(acc_a0, acc_a1));
            vst1q_f32(output.as_mut_ptr().add(row + 4), vaddq_f32(acc_b0, acc_b1));
        }

        for row in (full8..full4).step_by(4) {
            let r0 = base.add((first + row) * row_stride);
            let r1 = base.add((first + row + 1) * row_stride);
            let r2 = base.add((first + row + 2) * row_stride);
            let r3 = base.add((first + row + 3) * row_stride);
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            for block in 0..blocks {
                let boff = block * 144;
                let (b0, b1, b2, b3) = (r0.add(boff), r1.add(boff), r2.add(boff), r3.add(boff));
                let (da, dma) = decode_f16_4rows(b0, b1, b2, b3);
                macro_rules! run_pair4_factored {
                    ($pair:literal, $hi:literal) => {{
                        let qs_off = 16 + $pair * 32;
                        let sb_lo = block * 8 + $pair * 2;
                        let sb_hi = sb_lo + 1;
                        let x_lo = xp.add(sb_lo * 32);
                        let x_hi = xp.add(sb_hi * 32);
                        let ns_lo = *x_neg_sums.add(sb_lo);
                        let ns_hi = *x_neg_sums.add(sb_hi);
                        let x0 = vld1q_f32(x_lo);
                        let x1 = vld1q_f32(x_lo.add(4));
                        let x2 = vld1q_f32(x_lo.add(8));
                        let x3 = vld1q_f32(x_lo.add(12));
                        let x4 = vld1q_f32(x_lo.add(16));
                        let x5 = vld1q_f32(x_lo.add(20));
                        let x6 = vld1q_f32(x_lo.add(24));
                        let x7 = vld1q_f32(x_lo.add(28));
                        let (sa_lo, ma_lo) =
                            load_sm_4rows::<$hi>(b0, b1, b2, b3, da, dma, $pair * 2);
                        let l0 = dot_nibble32_f32!(
                            vandq_u8(vld1q_u8(b0.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b0.add(qs_off + 16)), mask_lo),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let l1 = dot_nibble32_f32!(
                            vandq_u8(vld1q_u8(b1.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b1.add(qs_off + 16)), mask_lo),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let l2 = dot_nibble32_f32!(
                            vandq_u8(vld1q_u8(b2.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b2.add(qs_off + 16)), mask_lo),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let l3 = dot_nibble32_f32!(
                            vandq_u8(vld1q_u8(b3.add(qs_off)), mask_lo),
                            vandq_u8(vld1q_u8(b3.add(qs_off + 16)), mask_lo),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        acc0 = vfmaq_f32(
                            acc0,
                            sa_lo,
                            vpaddq_f32(vpaddq_f32(l0, l1), vpaddq_f32(l2, l3)),
                        );
                        acc0 = vfmaq_n_f32(acc0, ma_lo, ns_lo);

                        let x0 = vld1q_f32(x_hi);
                        let x1 = vld1q_f32(x_hi.add(4));
                        let x2 = vld1q_f32(x_hi.add(8));
                        let x3 = vld1q_f32(x_hi.add(12));
                        let x4 = vld1q_f32(x_hi.add(16));
                        let x5 = vld1q_f32(x_hi.add(20));
                        let x6 = vld1q_f32(x_hi.add(24));
                        let x7 = vld1q_f32(x_hi.add(28));
                        let (sa_hi, ma_hi) =
                            load_sm_4rows::<$hi>(b0, b1, b2, b3, da, dma, $pair * 2 + 1);
                        let h0 = dot_nibble32_f32!(
                            vshrq_n_u8::<4>(vld1q_u8(b0.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b0.add(qs_off + 16))),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let h1 = dot_nibble32_f32!(
                            vshrq_n_u8::<4>(vld1q_u8(b1.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b1.add(qs_off + 16))),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let h2 = dot_nibble32_f32!(
                            vshrq_n_u8::<4>(vld1q_u8(b2.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b2.add(qs_off + 16))),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        let h3 = dot_nibble32_f32!(
                            vshrq_n_u8::<4>(vld1q_u8(b3.add(qs_off))),
                            vshrq_n_u8::<4>(vld1q_u8(b3.add(qs_off + 16))),
                            x0,
                            x1,
                            x2,
                            x3,
                            x4,
                            x5,
                            x6,
                            x7
                        );
                        acc1 = vfmaq_f32(
                            acc1,
                            sa_hi,
                            vpaddq_f32(vpaddq_f32(h0, h1), vpaddq_f32(h2, h3)),
                        );
                        acc1 = vfmaq_n_f32(acc1, ma_hi, ns_hi);
                    }};
                }
                run_pair4_factored!(0, false);
                run_pair4_factored!(1, false);
                run_pair4_factored!(2, true);
                run_pair4_factored!(3, true);
            }
            vst1q_f32(output.as_mut_ptr().add(row), vaddq_f32(acc0, acc1));
        }
    }
    let mut scratch = [0.; 256];
    for (column, value) in output[full4..].iter_mut().enumerate() {
        *value = bank.dot(first + full4 + column, input, &mut scratch);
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
