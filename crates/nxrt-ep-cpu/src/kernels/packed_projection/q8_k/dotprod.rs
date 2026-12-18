use super::{
    ActivationBlock, KFormat, Q2_K_BYTES, Q8KBlock, TileDot, activation_blocks, f16,
    q2_k_row_scalar,
};
use nxrt_quantization::q8_k::SUMS_OFFSET;
use std::arch::aarch64::*;

mod q4;

type RowDot = fn(&[u8], &[u8]) -> f32;

pub(super) fn for_format(format: KFormat) -> Option<(RowDot, TileDot)> {
    let kernels: (RowDot, TileDot) = match format {
        KFormat::Q2K => (row_dot, tile_dot),
        KFormat::Q4K => (q4::row_dot, q4::tile_dot),
        _ => return None,
    };
    std::arch::is_aarch64_feature_detected!("dotprod").then_some(kernels)
}

/// Feed scaled Q2 codes in [0,45] directly to SDOT. One block's integer
/// result fits i32 even for all signed-byte extremes and is reduced before
/// the same ordered, non-contracted f32 combine as the scalar kernel.
#[target_feature(enable = "neon,dotprod")]
unsafe fn block<const N: usize>(
    weights: [&[u8; Q2_K_BYTES]; N],
    activation: &ActivationBlock,
) -> [(i32, i32); N] {
    let codes = Q8KBlock::from_array(activation).codes();
    // SAFETY: every input block has its full wire extent. All vector loads
    // below are 16-byte lanes within those blocks. SDOT admission is in the
    // caller; little-endian admission covers the stored group-sum lanes.
    unsafe {
        let mut dots = [vdupq_n_s32(0); N];
        let mask = vdupq_n_u8(3);
        for half in 0..2 {
            let packed = weights.map(|w| {
                let base = w.as_ptr().add(16 + half * 32);
                [vld1q_u8(base), vld1q_u8(base.add(16))]
            });
            macro_rules! quarter {
                ($q:literal, $shift:expr) => {{
                    let group = half * 8 + $q * 2;
                    let a = vld1q_s8(codes.as_ptr().add(group * 16));
                    let b = vld1q_s8(codes.as_ptr().add((group + 1) * 16));
                    for lane in 0..N {
                        let wa = vandq_u8(($shift)(packed[lane][0]), mask);
                        let wb = vandq_u8(($shift)(packed[lane][1]), mask);
                        let wa = vmulq_u8(wa, vdupq_n_u8(weights[lane][group] & 15));
                        let wb = vmulq_u8(wb, vdupq_n_u8(weights[lane][group + 1] & 15));
                        dots[lane] = vdotq_s32(dots[lane], vreinterpretq_s8_u8(wa), a);
                        dots[lane] = vdotq_s32(dots[lane], vreinterpretq_s8_u8(wb), b);
                    }
                }};
            }
            quarter!(0, |x| x);
            quarter!(1, |x| vshrq_n_u8::<2>(x));
            quarter!(2, |x| vshrq_n_u8::<4>(x));
            quarter!(3, |x| vshrq_n_u8::<6>(x));
        }
        let s0 = vreinterpretq_s16_u8(vld1q_u8(activation.as_ptr().add(SUMS_OFFSET)));
        let s1 = vreinterpretq_s16_u8(vld1q_u8(activation.as_ptr().add(SUMS_OFFSET + 16)));
        std::array::from_fn(|lane| {
            let minimum = vshrq_n_u8::<4>(vld1q_u8(weights[lane].as_ptr()));
            let ml = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(minimum)));
            let mh = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(minimum)));
            let min = vmull_s16(vget_low_s16(ml), vget_low_s16(s0));
            let min = vmlal_high_s16(min, ml, s0);
            let min = vmlal_s16(min, vget_low_s16(mh), vget_low_s16(s1));
            let min = vmlal_high_s16(min, mh, s1);
            (vaddvq_s32(dots[lane]), vaddvq_s32(min))
        })
    }
}

fn rows<const N: usize>(weights: [&[u8]; N], activation: &[u8]) -> [f32; N] {
    debug_assert!(std::arch::is_aarch64_feature_detected!("dotprod"));
    let mut result = [0f32; N];
    let weight_blocks = weights.map(|w| w.as_chunks::<Q2_K_BYTES>().0);
    if weight_blocks.windows(2).any(|p| p[0].len() != p[1].len()) {
        return weights.map(|w| q2_k_row_scalar(w, activation));
    }
    for (b, a) in activation_blocks(activation).iter().enumerate() {
        if b >= weight_blocks[0].len() {
            break;
        }
        let w = weight_blocks.map(|w| &w[b]);
        let d = Q8KBlock::from_array(a).scale();
        // SAFETY: dispatch requires dotprod; as_chunks validated block extents.
        let partials = unsafe { block(w, a) };
        for lane in 0..N {
            let (dot, minimum) = partials[lane];
            result[lane] +=
                (d * f16(w[lane], 80)) * dot as f32 - (d * f16(w[lane], 82)) * minimum as f32;
        }
    }
    result
}

fn row_dot(weights: &[u8], activation: &[u8]) -> f32 {
    rows([weights], activation)[0]
}

fn tile_dot(weights: [&[u8]; 4], activation: &[u8]) -> [f32; 4] {
    rows(weights, activation)
}
