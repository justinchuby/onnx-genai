//! Q3_K scalar encoding derived from ggml-quants.c (see GGML_LICENSE).

const GROUP_WIDTH: usize = 16;
const GROUPS: usize = 16;

fn quant(value: f32) -> f32 {
    value.round_ties_even().clamp(-4.0, 3.0)
}

fn fit(values: &[f32], codes: &mut [u8]) -> Option<f32> {
    let peak = values.iter().copied().fold(0.0_f32, |peak, value| {
        if value.abs() > peak.abs() {
            value
        } else {
            peak
        }
    });
    if peak.abs() < 1.0e-15 {
        return Some(0.0);
    }

    let mut levels = [0.0; GROUP_WIDTH];
    let inverse = -4.0 / peak;
    let mut sum_lx = 0.0;
    let mut sum_l2 = 0.0;
    for (level, &x) in levels.iter_mut().zip(values) {
        *level = quant(inverse * x);
        let weight = x * x;
        sum_lx += weight * x * *level;
        sum_l2 += weight * *level * *level;
    }

    // Refit one level at a time using ggml's squared-input weights.
    for _ in 0..5 {
        let mut changed = false;
        for (level, &x) in levels.iter_mut().zip(values) {
            let weight = x * x;
            let mut lx = sum_lx - weight * x * *level;
            if lx <= 0.0 {
                continue;
            }
            let mut l2 = sum_l2 - weight * *level * *level;
            let candidate = quant(x * l2 / lx);
            if candidate == *level {
                continue;
            }
            lx += weight * x * candidate;
            l2 += weight * candidate * candidate;
            let score = lx * lx * sum_l2;
            let threshold = sum_lx * sum_lx * l2;
            if !score.is_finite() || !threshold.is_finite() {
                return None;
            }
            if l2 > 0.0 && score > threshold {
                *level = candidate;
                sum_lx = lx;
                sum_l2 = l2;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    for (code, level) in codes.iter_mut().zip(levels) {
        *code = (level as i32 + 4) as u8;
    }
    let scale = if sum_l2 > 0.0 { sum_lx / sum_l2 } else { 0.0 };
    scale.is_finite().then_some(scale)
}

pub(super) fn encode(values: &[f32], bytes: &mut [u8]) -> bool {
    let mut codes = [0u8; GROUPS * GROUP_WIDTH];
    let mut scales = [0.0; GROUPS];
    let mut peak = 0.0_f32;
    for ((values, codes), scale) in values
        .chunks_exact(GROUP_WIDTH)
        .zip(codes.chunks_exact_mut(GROUP_WIDTH))
        .zip(&mut scales)
    {
        let Some(fitted) = fit(values, codes) else {
            return false;
        };
        *scale = fitted;
        if fitted.abs() > peak.abs() {
            peak = fitted;
        }
    }

    bytes.fill(0);
    if peak != 0.0 {
        let inverse = -32.0 / peak;
        let global = half::f16::from_f32(inverse.recip());
        if !inverse.is_finite() || !global.is_finite() {
            return false;
        }
        bytes[108..].copy_from_slice(&global.to_le_bytes());
        for (group, scale) in scales.into_iter().enumerate() {
            let signed = (scale * inverse).round_ties_even().clamp(-32.0, 31.0) as i8;
            let biased = (signed + 32) as u8;
            bytes[96 + group % 8] |= (biased & 15) << (4 * (group / 8));
            bytes[104 + group % 4] |= (biased >> 4) << (2 * (group / 4));
            let step = global.to_f32() * f32::from(signed);
            if step != 0.0 {
                let range = group * GROUP_WIDTH..(group + 1) * GROUP_WIDTH;
                for (code, &value) in codes[range.clone()].iter_mut().zip(&values[range]) {
                    *code = (quant(value / step) as i32 + 4) as u8;
                }
            }
        }
    }
    for (index, code) in codes.into_iter().enumerate() {
        let lane = index % 32;
        bytes[lane] |= (code >> 2) << (index / 32);
        bytes[32 + (index / 128) * 32 + lane] |= (code & 3) << (2 * (index / 32 % 4));
    }
    true
}
