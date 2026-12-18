//! Pillow-compatible uint8 bicubic resampling (a=-0.5, antialiased).
//! Separable passes round and clamp to uint8 independently, using normalized
//! signed 22-bit coefficients. This is deliberately distinct from CatmullRom.
use super::program::validate_image_dimensions;
use image::{Rgb, RgbImage};

fn cubic(x: f64) -> f64 {
    let x = x.abs();
    if x < 1. {
        (1.5 * x - 2.5) * x * x + 1.
    } else if x < 2. {
        (((x - 5.) * x + 8.) * x - 4.) * -0.5
    } else {
        0.
    }
}
fn coefficients(input: u32, output: u32, index: u32) -> anyhow::Result<(u32, Vec<i32>)> {
    let scale = f64::from(input) / f64::from(output);
    let filter_scale = scale.max(1.);
    let center = (f64::from(index) + 0.5) * scale;
    let support = 2. * filter_scale;
    // Rust float-to-integer truncation matches Pillow's C cast here.
    let first = ((center - support + 0.5) as i64).max(0) as u32;
    let end = ((center + support + 0.5) as i64).min(i64::from(input)) as u32;
    let mut weights = Vec::new();
    weights.try_reserve_exact((end - first) as usize)?;
    let sum = (first..end)
        .map(|n| cubic((f64::from(n) - center + 0.5) / filter_scale))
        .sum::<f64>();
    anyhow::ensure!(
        sum.is_finite() && sum != 0.,
        "pillow_bicubic resize has invalid coefficient sum for source {input}, target {output}, pixel {index}"
    );
    for n in first..end {
        let v = cubic((f64::from(n) - center + 0.5) / filter_scale) / sum;
        weights.push((v * 4_194_304. + if v < 0. { -0.5 } else { 0.5 }) as i32);
    }
    Ok((first, weights))
}
fn pixel(sum: i64) -> u8 {
    (sum >> 22).clamp(0, 255) as u8
}
pub(super) fn resize(source: &RgbImage, width: u32, height: u32) -> anyhow::Result<RgbImage> {
    validate_image_dimensions(width, height, "pillow_bicubic target")?;
    validate_image_dimensions(
        width,
        source.height(),
        "pillow_bicubic horizontal intermediate",
    )?;
    let mut horizontal = RgbImage::new(width, source.height());
    for x in 0..width {
        let (first, weights) = coefficients(source.width(), width, x)?;
        for y in 0..source.height() {
            let mut sums = [1i64 << 21; 3];
            for (offset, &weight) in weights.iter().enumerate() {
                let input = source.get_pixel(first + offset as u32, y);
                for c in 0..3 {
                    sums[c] += i64::from(input[c]) * i64::from(weight);
                }
            }
            horizontal.put_pixel(x, y, Rgb(sums.map(pixel)));
        }
    }
    let mut result = RgbImage::new(width, height);
    for y in 0..height {
        let (first, weights) = coefficients(source.height(), height, y)?;
        for x in 0..width {
            let mut sums = [1i64 << 21; 3];
            for (offset, &weight) in weights.iter().enumerate() {
                let input = horizontal.get_pixel(x, first + offset as u32);
                for c in 0..3 {
                    sums[c] += i64::from(input[c]) * i64::from(weight);
                }
            }
            result.put_pixel(x, y, Rgb(sums.map(pixel)));
        }
    }
    Ok(result)
}
