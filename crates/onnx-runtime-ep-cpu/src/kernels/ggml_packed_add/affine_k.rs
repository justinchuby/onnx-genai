//! Affine K-quant scalar encoding derived from ggml-quants.c (see GGML_LICENSE).

use onnx_runtime_ir::dequantize_packed::Format;

#[derive(Clone, Copy)]
struct Fit {
    width: usize,
    levels: u8,
    search_start: f32,
    search_steps: usize,
    absolute_error: bool,
}

impl Fit {
    fn quant(self, value: f32) -> u8 {
        value.round_ties_even().clamp(0.0, f32::from(self.levels)) as u8
    }

    fn error(self, delta: f32) -> f32 {
        if self.absolute_error {
            delta.abs()
        } else {
            delta * delta
        }
    }

    fn group(self, values: &[f32], codes: &mut [u8]) -> Option<(f32, f32)> {
        let rms = if self.absolute_error {
            0.0
        } else {
            (values.iter().map(|x| x * x).sum::<f32>() / self.width as f32).sqrt()
        };
        let weight = |x: f32| rms + x.abs();
        let (mut min, mut max) = (values[0], values[0]);
        let (mut sum_w, mut sum_x) = (weight(values[0]), weight(values[0]) * values[0]);
        for &x in &values[1..] {
            min = min.min(x);
            max = max.max(x);
            let w = weight(x);
            sum_w += w;
            sum_x += w * x;
        }
        if min > 0.0 {
            min = 0.0;
        }
        if max == min {
            codes.fill(0);
            return Some((0.0, if min < 0.0 { -min } else { 0.0 }));
        }
        let initial = f32::from(self.levels) / (max - min);
        let mut scale = initial.recip();
        let mut best = 0.0;
        for (code, &x) in codes.iter_mut().zip(values) {
            *code = self.quant(initial * (x - min));
            best += weight(x) * self.error(scale * f32::from(*code) + min - x);
        }
        if !best.is_finite() || !initial.is_finite() || !scale.is_finite() {
            return None;
        }

        let mut candidate = [0; 32];
        for step in 0..=self.search_steps {
            let inverse =
                (self.search_start + 0.1 * step as f32 + f32::from(self.levels)) / (max - min);
            let (mut sum_l, mut sum_l2, mut sum_xl) = (0.0, 0.0, 0.0);
            for (code, &x) in candidate.iter_mut().zip(values) {
                *code = self.quant(inverse * (x - min));
                let l = f32::from(*code);
                let w = weight(x);
                sum_l += w * l;
                sum_l2 += w * l * l;
                sum_xl += w * l * x;
            }
            let determinant = sum_w * sum_l2 - sum_l * sum_l;
            if !determinant.is_finite() || !inverse.is_finite() {
                return None;
            }
            if determinant <= 0.0 {
                continue;
            }
            let mut next_scale = (sum_w * sum_xl - sum_x * sum_l) / determinant;
            let mut next_min = (sum_l2 * sum_x - sum_l * sum_xl) / determinant;
            if next_min > 0.0 {
                next_min = 0.0;
                next_scale = sum_xl / sum_l2;
            }
            let error = values
                .iter()
                .zip(candidate)
                .map(|(&x, code)| {
                    weight(x) * self.error(next_scale * f32::from(code) + next_min - x)
                })
                .sum::<f32>();
            if error < best {
                codes.copy_from_slice(&candidate[..self.width]);
                best = error;
                scale = next_scale;
                min = next_min;
            }
        }
        Some((scale, if min < 0.0 { -min } else { 0.0 }))
    }
}

pub(super) fn encode(format: Format, values: &[f32], bytes: &mut [u8]) -> bool {
    let fit = match format {
        Format::Q2K => Fit {
            width: 16,
            levels: 3,
            search_start: -0.5,
            search_steps: 15,
            absolute_error: true,
        },
        Format::Q4K => Fit {
            width: 32,
            levels: 15,
            search_start: -1.0,
            search_steps: 20,
            absolute_error: false,
        },
        Format::Q5K => Fit {
            width: 32,
            levels: 31,
            search_start: -0.5,
            search_steps: 15,
            absolute_error: false,
        },
        _ => return false,
    };
    let mut codes = [0; 256];
    let mut groups = [(0.0_f32, 0.0_f32); 16];
    let count = values.len() / fit.width;
    for ((lanes, codes), group) in values
        .chunks_exact(fit.width)
        .zip(codes.chunks_exact_mut(fit.width))
        .zip(&mut groups[..count])
    {
        let Some(fitted) = fit.group(lanes, codes) else {
            return false;
        };
        *group = fitted;
    }

    let q2 = format == Format::Q2K;
    let limit = if q2 { 15.0 } else { 63.0 };
    // Avoid `f32::max`, whose sign for `(+0.0).max(-0.0)` differs across
    // x86_64 (`maxss`) and aarch64 (`fmaxnm`).
    let (max_d, max_m) = groups[..count]
        .iter()
        .fold((0.0_f32, 0.0_f32), |(d, m), &(s, n)| {
            (if s > d { s } else { d }, if n > m { n } else { m })
        });
    let inverse = |x| if x > 0.0 { limit / x } else { 0.0 };
    let (inv_d, inv_m) = (inverse(max_d), inverse(max_m));
    let d = half::f16::from_f32(if max_d > 0.0 { max_d / limit } else { 0.0 });
    let m = half::f16::from_f32(if max_m > 0.0 { max_m / limit } else { 0.0 });
    if !d.is_finite() || !m.is_finite() || !inv_d.is_finite() || !inv_m.is_finite() {
        return false;
    }

    bytes.fill(0);
    let header = if q2 { 80 } else { 0 };
    bytes[header..header + 2].copy_from_slice(&d.to_le_bytes());
    bytes[header + 2..header + 4].copy_from_slice(&m.to_le_bytes());
    for (j, &(scale, min)) in groups[..count].iter().enumerate() {
        let quantize_scale = |x: f32| x.round_ties_even().clamp(0.0, limit) as u8;
        let ls = quantize_scale(inv_d * scale);
        let lm = quantize_scale(inv_m * min);
        if q2 {
            bytes[j] = ls | (lm << 4);
        } else if j < 4 {
            bytes[4 + j] = ls;
            bytes[8 + j] = lm;
        } else {
            bytes[8 + j] = (ls & 15) | (lm << 4);
            bytes[j] |= (ls >> 4) << 6;
            bytes[4 + j] |= (lm >> 4) << 6;
        }

        let step = d.to_f32() * f32::from(ls);
        if step != 0.0 {
            let offset = m.to_f32() * f32::from(lm);
            let range = j * fit.width..(j + 1) * fit.width;
            for (code, &x) in codes[range.clone()].iter_mut().zip(&values[range]) {
                *code = fit.quant((x + offset) / step);
            }
        }
    }

    if q2 {
        for (i, code) in codes.into_iter().enumerate() {
            bytes[16 + (i / 128) * 32 + i % 32] |= code << (2 * (i / 32 % 4));
        }
    } else {
        let q5 = format == Format::Q5K;
        let payload = if q5 { 48 } else { 16 };
        for (i, code) in codes.into_iter().enumerate() {
            bytes[payload + (i / 64) * 32 + i % 32] |= (code & 15) << (4 * (i / 32 % 2));
            if q5 {
                bytes[16 + i % 32] |= (code >> 4) << (i / 32);
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_blocks_encode_canonical_positive_zero_headers() {
        for (format, block_bytes) in [(Format::Q2K, 84), (Format::Q4K, 144), (Format::Q5K, 176)] {
            for fill in [0.0_f32, -0.0_f32] {
                let values = [fill; 256];
                let mut bytes = vec![0xaa_u8; block_bytes];
                assert!(encode(format, &values, &mut bytes));
                assert_eq!(
                    bytes,
                    vec![0_u8; block_bytes],
                    "{format:?} encoded {fill:?} block with non-zero header/sign bits"
                );
            }
        }
    }
}
