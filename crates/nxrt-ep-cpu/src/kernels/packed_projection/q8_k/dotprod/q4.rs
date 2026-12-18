use super::super::{
    ActivationBlock, Q4_K_BYTES, Q8KBlock, activation_blocks, q4_k_combine, q4_k_row_scalar,
    q4_k_scales,
};
use nxrt_quantization::q8_k::SUMS_OFFSET;
use std::arch::aarch64::*;

#[target_feature(enable = "neon,dotprod")]
unsafe fn integer_parts<const LANES: usize>(
    weights: [&[u8; Q4_K_BYTES]; LANES],
    activation: &ActivationBlock,
) -> [(i32, i32); LANES] {
    let codes = Q8KBlock::from_array(activation).codes();
    let scale_min = weights.map(|w| q4_k_scales(w));
    // SAFETY: all wire blocks have their complete extent; the caller checks
    // dotprod and little-endian support. Widen Q8 sums before adding pairs.
    unsafe {
        let zero = vdupq_n_s32(0);
        let mask = vdupq_n_u8(15);
        let mut scaled = [zero; LANES];
        for pair in 0..4 {
            let a = codes.as_ptr().add(pair * 64);
            let lo = [vld1q_s8(a), vld1q_s8(a.add(16))];
            let hi = [vld1q_s8(a.add(32)), vld1q_s8(a.add(48))];
            for lane in 0..LANES {
                let base = weights[lane].as_ptr().add(16 + pair * 32);
                let q0 = vld1q_u8(base);
                let q1 = vld1q_u8(base.add(16));
                let low = vdotq_s32(
                    vdotq_s32(zero, vreinterpretq_s8_u8(vandq_u8(q0, mask)), lo[0]),
                    vreinterpretq_s8_u8(vandq_u8(q1, mask)),
                    lo[1],
                );
                let high = vdotq_s32(
                    vdotq_s32(zero, vreinterpretq_s8_u8(vshrq_n_u8::<4>(q0)), hi[0]),
                    vreinterpretq_s8_u8(vshrq_n_u8::<4>(q1)),
                    hi[1],
                );
                let (scales, _) = &scale_min[lane];
                let acc = vmlaq_n_s32(scaled[lane], low, i32::from(scales[pair * 2]));
                scaled[lane] = vmlaq_n_s32(acc, high, i32::from(scales[pair * 2 + 1]));
            }
        }
        let sums_at = activation.as_ptr().add(SUMS_OFFSET);
        let sums0 = vpaddlq_s16(vreinterpretq_s16_u8(vld1q_u8(sums_at)));
        let sums1 = vpaddlq_s16(vreinterpretq_s16_u8(vld1q_u8(sums_at.add(16))));
        std::array::from_fn(|lane| {
            let mn = vmovl_u8(vld1_u8(scale_min[lane].1.as_ptr()));
            let m0 = vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(mn)));
            let m1 = vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(mn)));
            let minimum = vmlaq_s32(vmulq_s32(sums0, m0), sums1, m1);
            (vaddvq_s32(scaled[lane]), vaddvq_s32(minimum))
        })
    }
}

fn rows<const LANES: usize>(weights: [&[u8]; LANES], activation: &[u8]) -> [f32; LANES] {
    debug_assert!(std::arch::is_aarch64_feature_detected!("dotprod"));
    let blocks = weights.map(|w| w.as_chunks::<Q4_K_BYTES>().0);
    if blocks.windows(2).any(|p| p[0].len() != p[1].len()) {
        return weights.map(|w| q4_k_row_scalar(w, activation));
    }
    let mut result = [0.; LANES];
    for (b, a) in activation_blocks(activation)
        .iter()
        .take(blocks[0].len())
        .enumerate()
    {
        let w = blocks.map(|w| &w[b]);
        // SAFETY: the selector admitted the ISA and as_chunks checked all block extents.
        let parts = unsafe { integer_parts(w, a) };
        for lane in 0..LANES {
            let (dot, minimum) = parts[lane];
            result[lane] += q4_k_combine(w[lane], a, dot, minimum);
        }
    }
    result
}

pub(super) fn row_dot(weights: &[u8], activation: &[u8]) -> f32 {
    rows([weights], activation)[0]
}

pub(super) fn tile_dot(weights: [&[u8]; 4], activation: &[u8]) -> [f32; 4] {
    rows(weights, activation)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::packed_projection::q8_k::KFormat;
    use nxrt_quantization::q8_k::{
        BLOCK_BYTES, BLOCK_ELEMENTS, CODES_OFFSET, GROUP_ELEMENTS, GROUPS,
    };

    #[test]
    fn q4_k_dotprod_matches_scalar_with_signed_extrema_and_partial_blocks() {
        let format = KFormat::Q4K;
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            assert!(super::super::for_format(format).is_none());
            return;
        }
        let row = format.row_dot();
        let tile = format.tile_dot();
        assert!(std::ptr::fn_addr_eq(row, row_dot as super::super::RowDot));
        assert!(std::ptr::fn_addr_eq(
            tile,
            tile_dot as super::super::TileDot
        ));
        for count in [1, 2, 9] {
            let weight: [Vec<u8>; 4] = std::array::from_fn(|lane| {
                let mut encoded = vec![0xa5];
                for block in 0..count {
                    encoded.extend([0, 60, 0, 56]);
                    encoded.extend((4..Q4_K_BYTES).map(|i| {
                        if lane == 0 {
                            0xff
                        } else {
                            ((i * 43 + block * 53 + lane * 59) & 255) as u8
                        }
                    }));
                }
                encoded.push(0xa5);
                encoded
            });
            let full = weight.each_ref().map(|w| &w[1..]);
            let short = [
                full[0],
                &full[1][..(count - 1) * Q4_K_BYTES + 1],
                &[],
                full[3],
            ];
            for pattern in 0..4 {
                let mut activation = vec![0xa5];
                for b in 0..count {
                    let mut a = [0; BLOCK_BYTES];
                    let scale = if b % 2 == 0 { 0.125f32 } else { 0.00125 };
                    a[..4].copy_from_slice(&scale.to_le_bytes());
                    for j in 0..BLOCK_ELEMENTS {
                        a[CODES_OFFSET + j] = match pattern {
                            0 => 0,
                            1 => 128,
                            2 if j % 2 == 0 => 128,
                            2 => 127,
                            _ => ((j * 17 + j / 16 * 97) & 255) as u8,
                        };
                    }
                    for g in 0..GROUPS {
                        let at = CODES_OFFSET + g * GROUP_ELEMENTS;
                        let sum = if pattern == 3 {
                            if g % 4 < 2 { i16::MIN } else { i16::MAX }
                        } else {
                            a[at..at + GROUP_ELEMENTS]
                                .iter()
                                .map(|&v| i16::from(v as i8))
                                .sum()
                        };
                        let offset = SUMS_OFFSET + g * 2;
                        a[offset..offset + 2].copy_from_slice(&sum.to_le_bytes());
                    }
                    activation.extend(a);
                }
                activation.push(0xa5);
                for w in [full, short] {
                    for a in [
                        &activation[1..],
                        &activation[1..(count - 1) * BLOCK_BYTES + 2],
                    ] {
                        let expected = w.map(|w| q4_k_row_scalar(w, a).to_bits());
                        assert_eq!(tile(w, a).map(f32::to_bits), expected);
                        assert_eq!(w.map(|w| row(w, a).to_bits()), expected);
                    }
                }
            }
        }
    }
}
