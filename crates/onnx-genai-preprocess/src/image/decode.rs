//! Header-derived admission for the retained decoded images in one batch.
use anyhow::{Context, ensure};
use image::{DynamicImage, ImageDecoder, ImageReader};

use super::{MAX_IMAGE_PIXELS, MAX_TENSOR_ELEMENTS};

pub(super) struct ImageDecodeBudget {
    remaining_bytes: usize,
}
impl ImageDecodeBudget {
    pub(super) fn new() -> Self {
        Self {
            // A request's retained original images must not grow without bound
            // before the existing output-element admission can inspect them.
            remaining_bytes: MAX_TENSOR_ELEMENTS * size_of::<f32>(),
        }
    }

    pub(super) fn decode(&mut self, bytes: &[u8], index: usize) -> anyhow::Result<DynamicImage> {
        let decoder = ImageReader::new(std::io::Cursor::new(bytes))
            .with_guessed_format()
            .with_context(|| format!("identify encoded image {index}"))?
            .into_decoder()
            .with_context(|| format!("read encoded image {index} header"))?;
        let (width, height) = decoder.dimensions();
        let pixels = u64::from(width)
            .checked_mul(u64::from(height))
            .context("encoded image pixel extent overflows")?;
        ensure!(
            pixels > 0 && pixels <= MAX_IMAGE_PIXELS as u64,
            "encoded image {index} declares {width}x{height} pixels, outside the nonempty {MAX_IMAGE_PIXELS}-pixel input limit; reduce the image dimensions"
        );
        let required = usize::try_from(decoder.total_bytes())
            .context("decoded image byte extent exceeds addressable Host memory")?;
        ensure!(
            required <= self.remaining_bytes,
            "encoded image {index} needs {required} decoded bytes, above the remaining {}-byte batch budget; reduce the image dimensions or count before decoding",
            self.remaining_bytes
        );
        let image = DynamicImage::from_decoder(decoder)
            .with_context(|| format!("decode admitted image {index}"))?;
        ensure!(
            image.as_bytes().len() <= required,
            "image decoder {index} exceeded its declared output extent; report the codec contract failure"
        );
        self.remaining_bytes -= image.as_bytes().len();
        Ok(image)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actual_png_headers_fund_the_complete_retained_batch_before_decode() {
        let source = DynamicImage::new_rgba8(2, 2);
        let mut bytes = std::io::Cursor::new(Vec::new());
        source
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        let mut budget = ImageDecodeBudget {
            remaining_bytes: 16,
        };
        let decoded = budget.decode(bytes.get_ref(), 0).unwrap();
        assert_eq!(decoded.as_bytes().len(), 16);
        assert_eq!(budget.remaining_bytes, 0);
        let error = budget.decode(bytes.get_ref(), 1).unwrap_err();
        assert!(error.to_string().contains("16 decoded bytes"), "{error:#}");
        assert!(error.to_string().contains("remaining 0-byte"), "{error:#}");
        assert_eq!(budget.remaining_bytes, 0);
        let mut short = ImageDecodeBudget {
            remaining_bytes: 15,
        };
        assert!(short.decode(bytes.get_ref(), 0).is_err());
        assert_eq!(short.remaining_bytes, 15);
    }
}
