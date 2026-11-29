//! Four independent dot chains sharing weights, with original K rounding order.
//! Register-sized state only; callers retain ownership of decoded block storage.

#[inline]
pub(super) fn four_rows(weights: &[f32], inputs: [&[f32]; 4], mut sums: [f32; 4]) -> [f32; 4] {
    debug_assert!(inputs.iter().all(|row| row.len() == weights.len()));
    // Each lane has one increasing-K chain. No horizontal reduction, block
    // partial sum or fused multiply-add may replace these rounding boundaries.
    // Safe indexing retains bounds checks even if an internal caller is wrong.
    for (index, &weight) in weights.iter().enumerate() {
        sums[0] += inputs[0][index] * weight;
        sums[1] += inputs[1][index] * weight;
        sums[2] += inputs[2][index] * weight;
        sums[3] += inputs[3][index] * weight;
    }
    sums
}

#[cfg(test)]
mod tests {
    use super::*;
    fn same(actual: [f32; 4], expected: [f32; 4]) {
        for (a, b) in actual.into_iter().zip(expected) {
            if b.is_nan() {
                assert!(a.is_nan());
            } else {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
    }
    #[test]
    fn four_rows_preserve_each_scalar_chain_across_blocks_and_read_aliases() {
        for width in (0..=137).chain([255, 256, 257, 1024]) {
            let weights: Vec<f32> = (0..width)
                .map(|i| ((i * 7919 % 100003) as f32 - 50001.) / 313.)
                .collect();
            let input: Vec<Vec<f32>> = (0..4)
                .map(|row| {
                    (0..width)
                        .map(|i| ((i * 53 + row * 31) % 97) as f32 / 71. - 0.5)
                        .collect()
                })
                .collect();
            for ids in [[0, 1, 2, 3], [3, 0, 2, 1], [1, 1, 1, 1]] {
                let rows = ids.map(|i| input[i].as_slice());
                let initial = [-0.0, 0.5, -0.75, 0.125];
                let expected = std::array::from_fn(|r| {
                    rows[r]
                        .iter()
                        .zip(&weights)
                        .fold(initial[r], |sum, (&a, &w)| sum + a * w)
                });
                same(four_rows(&weights, rows, initial), expected);
                for chunk in [1, 4, 32, 256] {
                    let mut sums = initial;
                    for start in (0..width).step_by(chunk) {
                        let end = (start + chunk).min(width);
                        sums =
                            four_rows(&weights[start..end], rows.map(|row| &row[start..end]), sums);
                    }
                    same(sums, expected);
                }
            }
        }
    }
    #[test]
    fn four_rows_keep_separate_multiply_add_and_nonfinite_contract() {
        let a = f32::from_bits(1.0f32.to_bits() + 1);
        let w = f32::from_bits(1.0f32.to_bits() - 2);
        let separate = -1.0 + a * w;
        assert_ne!(separate.to_bits(), a.mul_add(w, -1.0).to_bits());
        same(four_rows(&[w], [&[a]; 4], [-1.0; 4]), [separate; 4]);
        let values = [
            0.0,
            -0.0,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
            f32::from_bits(1),
            -f32::from_bits(1),
            1.0,
        ];
        for position in 0..17 {
            for special in values {
                let mut weights = vec![0.25; 17];
                weights[position] = special;
                let input: Vec<f32> = (0..17).map(|i| values[i % values.len()]).collect();
                let expected = input
                    .iter()
                    .zip(&weights)
                    .fold(-0.0, |sum, (&a, &w)| sum + a * w);
                same(four_rows(&weights, [&input; 4], [-0.0; 4]), [expected; 4]);
            }
        }
    }
}
