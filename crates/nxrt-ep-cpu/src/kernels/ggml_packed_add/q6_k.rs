//! Q6_K scalar encoding derived from ggml-quants.c (see GGML_LICENSE).

const GROUP_WIDTH: usize = 16;
const GROUPS: usize = 16;
const GROUP_MAX_EPS: f32 = 1.0e-15;

fn quant(value: f32) -> u8 {
    (value.round_ties_even().clamp(-32.0, 31.0) as i32 + 32) as u8
}

// ggml fits local scales with squared-input weights. Keep the fitting
// candidate's codes even when the final half scale underflows to zero.
fn fit(values: &[f32], codes: &mut [u8]) -> Option<f32> {
    let peak = values.iter().copied().fold(0.0_f32, |peak, value| {
        if value.abs() > peak.abs() {
            value
        } else {
            peak
        }
    });
    if peak.abs() < GROUP_MAX_EPS {
        return Some(0.0);
    }

    let stats = |inverse: f32| {
        values.iter().fold((0.0_f32, 0.0_f32), |(lx, l2), &x| {
            let level = f32::from(quant(x * inverse)) - 32.0;
            let weight = x * x;
            (lx + weight * x * level, l2 + weight * level * level)
        })
    };
    let mut inverse = -32.0 / peak;
    let (lx, l2) = stats(inverse);
    let mut scale = if l2 != 0.0 { lx / l2 } else { 0.0 };
    let mut best = scale * lx;
    for step in (-9..=9).filter(|&step| step != 0) {
        let candidate = -(32.0 + 0.1 * step as f32) / peak;
        let (lx, l2) = stats(candidate);
        let score = lx * lx;
        let threshold = best * l2;
        if !score.is_finite() || !threshold.is_finite() {
            return None;
        }
        if l2 > 0.0 && score > threshold {
            inverse = candidate;
            scale = lx / l2;
            best = scale * lx;
        }
    }
    for (code, &x) in codes.iter_mut().zip(values) {
        *code = quant(x * inverse);
    }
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
    if peak.abs() < GROUP_MAX_EPS {
        bytes.fill(0);
        return true;
    }
    let inverse = -128.0 / peak;
    let global = half::f16::from_f32(inverse.recip());
    if !global.is_finite() {
        return false;
    }
    bytes[208..].copy_from_slice(&global.to_le_bytes());
    for (group, &scale) in scales.iter().enumerate() {
        let signed = (scale * inverse).round_ties_even().min(127.0) as i8;
        bytes[192 + group] = signed as u8;
        let step = global.to_f32() * f32::from(signed);
        if step != 0.0 {
            let range = group * GROUP_WIDTH..(group + 1) * GROUP_WIDTH;
            for (code, &value) in codes[range.clone()].iter_mut().zip(&values[range]) {
                *code = quant(value / step);
            }
        }
    }
    for (half, chunk) in codes.chunks_exact(128).enumerate() {
        for lane in 0..32 {
            let [a, b, c, d] = [
                chunk[lane],
                chunk[lane + 32],
                chunk[lane + 64],
                chunk[lane + 96],
            ];
            bytes[half * 64 + lane] = (a & 15) | (c << 4);
            bytes[half * 64 + lane + 32] = (b & 15) | (d << 4);
            bytes[128 + half * 32 + lane] =
                (a >> 4) | ((b >> 4) << 2) | ((c >> 4) << 4) | ((d >> 4) << 6);
        }
    }
    true
}
