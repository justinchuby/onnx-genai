//! IQ4 scalar encoding derived from ggml-quants.c (see GGML_LICENSE).

use onnx_runtime_quantization::IQ4_NL_CODEBOOK;

const GROUP_WIDTH: usize = 32;

fn code(midpoints: &[f32; 15], normalized: f32) -> u8 {
    midpoints.partition_point(|&mid| normalized >= mid) as u8
}

fn fit(values: &[f32], midpoints: &[f32; 15], search: bool) -> Option<(f32, f32)> {
    let peak = values.iter().copied().fold(0.0_f32, |peak, value| {
        if value.abs() > peak.abs() {
            value
        } else {
            peak
        }
    });
    if peak.abs() < 1.0e-15 {
        return Some((0.0, 0.0));
    }
    let lowest = f32::from(IQ4_NL_CODEBOOK[0]);
    let initial = if search {
        -peak / lowest
    } else {
        peak / lowest
    }
    .recip();
    let stats = |inverse| {
        values.iter().fold((0.0_f32, 0.0_f32), |(qx, q2), &x| {
            let level = IQ4_NL_CODEBOOK[usize::from(code(midpoints, inverse * x))];
            let q = f32::from(level);
            let weight = x * x;
            (qx + weight * q * x, q2 + weight * q * q)
        })
    };
    let (qx, q2) = stats(initial);
    if !qx.is_finite() || !q2.is_finite() {
        return None;
    }
    let mut scale = if q2 > 0.0 { qx / q2 } else { 0.0 };
    if search {
        let mut best = scale * qx;
        for step in -7..=7 {
            let (qx, q2) = stats((step as f32 + lowest) / peak);
            let score = qx * qx;
            let threshold = best * q2;
            if !score.is_finite() || !threshold.is_finite() {
                return None;
            }
            if q2 > 0.0 && score > threshold {
                scale = qx / q2;
                best = scale * qx;
            }
        }
    }
    scale.is_finite().then_some((scale, initial))
}

fn pack(values: &[f32], midpoints: &[f32; 15], inverse: f32, bytes: &mut [u8]) {
    for (lane, byte) in bytes.iter_mut().enumerate() {
        let lo = code(midpoints, inverse * values[lane]);
        let hi = code(midpoints, inverse * values[lane + GROUP_WIDTH / 2]);
        *byte = lo | (hi << 4);
    }
}

pub(super) fn encode(values: &[f32], bytes: &mut [u8], xs: bool) -> bool {
    let midpoints = std::array::from_fn(|i| {
        (f32::from(IQ4_NL_CODEBOOK[i]) + f32::from(IQ4_NL_CODEBOOK[i + 1])) * 0.5
    });
    if !xs {
        let Some((scale, initial)) = fit(values, &midpoints, false) else {
            return false;
        };
        let stored = half::f16::from_f32(scale);
        if !stored.is_finite() {
            return false;
        }
        bytes[..2].copy_from_slice(&stored.to_le_bytes());
        if initial == 0.0 {
            // A zero-scale reference block has unspecified lane codes.
            bytes[2..].fill(0);
        } else {
            pack(values, &midpoints, initial, &mut bytes[2..]);
        }
        return true;
    }

    let mut scales = [0.0; 8];
    let mut peak = 0.0_f32;
    for (scale, lanes) in scales.iter_mut().zip(values.chunks_exact(GROUP_WIDTH)) {
        let Some((fitted, _)) = fit(lanes, &midpoints, true) else {
            return false;
        };
        *scale = fitted;
        if fitted.abs() > peak.abs() {
            peak = fitted;
        }
    }
    let scale = -peak / 32.0;
    let stored = half::f16::from_f32(scale);
    let inverse = if scale == 0.0 { 0.0 } else { scale.recip() };
    if !stored.is_finite() || !inverse.is_finite() {
        return false;
    }
    bytes[..2].copy_from_slice(&stored.to_le_bytes());
    bytes[4..8].fill(0);
    let mut high = 0u16;
    for (group, (&local, lanes)) in scales
        .iter()
        .zip(values.chunks_exact(GROUP_WIDTH))
        .enumerate()
    {
        let level = (inverse * local).round_ties_even().clamp(-32.0, 31.0);
        let biased = (level as i32 + 32) as u8;
        bytes[4 + group / 2] |= (biased & 15) << (4 * (group % 2));
        high |= u16::from(biased >> 4) << (2 * group);
        let step = scale * level;
        let inverse = if step == 0.0 { 0.0 } else { step.recip() };
        if !inverse.is_finite() {
            return false;
        }
        let start = 8 + group * (GROUP_WIDTH / 2);
        pack(
            lanes,
            &midpoints,
            inverse,
            &mut bytes[start..start + GROUP_WIDTH / 2],
        );
    }
    bytes[2..4].copy_from_slice(&high.to_le_bytes());
    true
}
