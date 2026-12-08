//! Four independent encoded rows share one sequential activation traversal.
//! SIMD lanes are outputs, never partial K reductions: the accumulator survives
//! every quantization block and each multiplication/addition rounds separately.
use super::Bank;
use std::arch::aarch64::*;

/// # Safety
/// NEON must be available. The bank and activation obey the original dot's
/// validated geometry and live immutable backing contract, including <=256
/// decoded values per block. Output is exclusive staging for complete rows.
#[target_feature(enable = "neon")]
pub(super) unsafe fn project(bank: &Bank<'_>, first: usize, input: &[f32], output: &mut [f32]) {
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
                    let t0 = vtrn1q_f32(w0, w1);
                    let t1 = vtrn2q_f32(w0, w1);
                    let t2 = vtrn1q_f32(w2, w3);
                    let t3 = vtrn2q_f32(w2, w3);
                    let columns = [
                        vcombine_f32(vget_low_f32(t0), vget_low_f32(t2)),
                        vcombine_f32(vget_low_f32(t1), vget_low_f32(t3)),
                        vcombine_f32(vget_high_f32(t0), vget_high_f32(t2)),
                        vcombine_f32(vget_high_f32(t1), vget_high_f32(t3)),
                    ];
                    let values = vld1q_f32(x.add(k));
                    acc = vaddq_f32(acc, vmulq_laneq_f32::<0>(columns[0], values));
                    acc = vaddq_f32(acc, vmulq_laneq_f32::<1>(columns[1], values));
                    acc = vaddq_f32(acc, vmulq_laneq_f32::<2>(columns[2], values));
                    acc = vaddq_f32(acc, vmulq_laneq_f32::<3>(columns[3], values));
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
