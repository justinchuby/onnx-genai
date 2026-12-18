use image::RgbImage;

fn cubic_samples(input: u32, output: u32) -> Vec<[(u32, f32); 4]> {
    let scale = f64::from(input) / f64::from(output);
    let a = -0.75;
    (0..output)
        .map(|i| {
            let pos = ((f64::from(i) + 0.5) * scale - 0.5) as f32;
            let base = pos.floor();
            let x = pos - base;
            let y = 1.0 - x;
            let w0 = a * x * y * y;
            let w1 = ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
            let w2 = ((a + 2.0) * y - (a + 3.0)) * y * y + 1.0;
            let weights = [w0, w1, w2, 1.0 - w0 - w1 - w2];
            std::array::from_fn(|j| {
                let at = (base as i64 + j as i64 - 1).clamp(0, i64::from(input) - 1);
                (at as u32, weights[j])
            })
        })
        .collect()
}

pub(super) fn bicubic_nchw(
    image: &RgbImage,
    (width, height): (u32, u32),
    value_op: impl Fn(usize, f32) -> f32,
) -> Vec<f32> {
    let plane = width as usize * height as usize;
    let mut pixels = vec![0.0; 3 * plane];
    if image.dimensions() == (width, height) {
        for (i, pixel) in image.pixels().enumerate() {
            for c in 0..3 {
                pixels[c * plane + i] = value_op(c, f32::from(pixel[c]));
            }
        }
        return pixels;
    }

    let columns = cubic_samples(image.width(), width);
    let rows = cubic_samples(image.height(), height);
    for (row, ys) in rows.iter().enumerate() {
        for (column, xs) in columns.iter().enumerate() {
            let mut rgb = [0.0; 3];
            for &(y, wy) in ys {
                for &(x, wx) in xs {
                    let pixel = image.get_pixel(x, y);
                    let w = wx * wy;
                    for c in 0..3 {
                        rgb[c] += f32::from(pixel[c]) * w;
                    }
                }
            }
            for c in 0..3 {
                pixels[c * plane + row * width as usize + column] = value_op(c, rgb[c]);
            }
        }
    }
    pixels
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::{ImageGridPlan, ImagePreprocessor, encoded_image_dimensions};
    use nxrt_metadata::{
        VisionOutputBinding, VisionPreprocessingProgram, VisionSizeSpec, VisionTransform,
    };

    #[test]
    fn opencv_cubic_preserves_overshoot_and_channel_planes() {
        let image = RgbImage::from_raw(2, 1, vec![0, 100, 255, 255, 100, 0]).unwrap();
        let actual = bicubic_nchw(&image, (4, 1), |_, v| v / 255.0);
        let expected = [-0.10546875, 0.2265625, 0.7734375, 1.10546875];
        for (i, value) in expected.into_iter().enumerate() {
            assert!((actual[i] - value).abs() < 1e-6);
            assert!((actual[4 + i] - 100.0 / 255.0).abs() < 1e-6);
            assert!((actual[8 + i] - (1.0 - value)).abs() < 1e-6);
        }
    }

    #[test]
    fn unpadded_grid_limits_the_long_edge_and_does_not_enlarge_aligned_images() {
        let grid = |pixels| ImageGridPlan::for_longest_edge_resize(pixels, 14, 2, 1540).unwrap();
        assert_eq!(grid((1540, 784)).merged_grid(), (55, 28));
        assert_eq!(grid((3200, 1600)).pixel_dimensions(), (1540, 784));
        assert_eq!(grid((112, 56)).pixel_dimensions(), (112, 56));
        assert!(
            ImageGridPlan::for_longest_edge_resize((112, 56), 14, 2, 55)
                .unwrap_err()
                .to_string()
                .contains("28-pixel")
        );
    }

    #[test]
    fn unpadded_program_uses_the_header_admitted_grid_and_preserves_overshoot() {
        let mut decode = VisionTransform::new("decode_rgb");
        decode.outputs = Some(vec!["decoded".into()]);
        let mut resize = VisionTransform::new("resize");
        resize.outputs = Some(vec!["resized".into()]);
        resize.mode = Some("longest_edge_align".into());
        resize.size = Some(VisionSizeSpec::Square(8));
        resize.patch_size = Some(2);
        resize.merge_size = Some(1);
        resize.interpolation = Some("bicubic_opencv".into());
        let mut rescale = VisionTransform::new("rescale");
        rescale.outputs = Some(vec!["pixels".into()]);
        rescale.scale = Some(1.0 / 255.0);
        let program = VisionPreprocessingProgram {
            transforms: vec![decode, resize, rescale],
            outputs: vec![VisionOutputBinding {
                name: "pixel_values".into(),
                source: "pixels".into(),
                content: "pixels".into(),
                dtype: "float32".into(),
                contract: None,
                pad_value: None,
                optional: None,
            }],
        };
        let preprocessor =
            ImagePreprocessor::from_input_and_program(&[1, 3, -1, -1], &program).unwrap();
        let src = RgbImage::from_fn(3, 2, |x, _| {
            image::Rgb([if x == 0 { 0 } else { 255 }, 80, 90])
        });
        let mut png = std::io::Cursor::new(Vec::new());
        src.write_to(&mut png, image::ImageFormat::Png).unwrap();
        let encoded = png.into_inner();
        let plan = ImageGridPlan::for_longest_edge_resize(
            encoded_image_dimensions(&encoded).unwrap(),
            2,
            1,
            8,
        )
        .unwrap();
        let (w, h) = plan.pixel_dimensions();
        let bundle = preprocessor.preprocess_encoded([&encoded]).unwrap();
        let pixels = &bundle.tensors[0];
        assert_eq!(pixels.shape, [1, 3, i64::from(h), i64::from(w)]);
        let values = pixels.data.as_f32_slice().unwrap();
        assert!(values[0] < 0.0 && values[2] > 1.0, "{values:?}");
    }
}
