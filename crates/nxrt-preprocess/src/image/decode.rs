//! Header-derived admission for the retained decoded images in one batch.
use anyhow::{Context, ensure};
use image::{DynamicImage, ImageDecoder, ImageReader};

use super::{MAX_IMAGE_PIXELS, MAX_TENSOR_ELEMENTS};

/// A malformed or unsupported client-supplied encoded image, not a backend failure.
#[derive(Debug)]
pub struct InvalidEncodedImage {
    index: usize,
    source: image::ImageError,
}
impl std::fmt::Display for InvalidEncodedImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "encoded image {} is malformed or unsupported: {}; supply a complete image in a supported format",
            self.index, self.source
        )
    }
}
impl std::error::Error for InvalidEncodedImage {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        Some(&self.source)
    }
}
fn classify_encoded_error(source: image::ImageError, index: usize) -> anyhow::Error {
    let invalid = match &source {
        image::ImageError::Decoding(_) | image::ImageError::Unsupported(_) => true,
        image::ImageError::IoError(error) => matches!(
            error.kind(),
            std::io::ErrorKind::UnexpectedEof | std::io::ErrorKind::InvalidData
        ),
        _ => false,
    };
    if invalid {
        InvalidEncodedImage { index, source }.into()
    } else {
        source.into()
    }
}

pub(super) struct ImageDecodeBudget {
    remaining_bytes: usize,
}

fn admitted_decoder(
    bytes: &[u8],
    index: usize,
    remaining_bytes: usize,
) -> anyhow::Result<(impl ImageDecoder + '_, usize)> {
    let decoder = ImageReader::new(std::io::Cursor::new(bytes))
        .with_guessed_format()
        .with_context(|| format!("identify encoded image {index}"))?
        .into_decoder()
        .map_err(|error| classify_encoded_error(error, index))
        .with_context(|| format!("read encoded image {index} header"))?;
    let (width, height) = decoder.dimensions();
    let pixels = u64::from(width) * u64::from(height);
    ensure!(
        pixels > 0 && pixels <= MAX_IMAGE_PIXELS as u64,
        "encoded image {index} declares {width}x{height} pixels, outside the nonempty {MAX_IMAGE_PIXELS}-pixel input limit; reduce the image dimensions"
    );
    let required = usize::try_from(decoder.total_bytes())
        .context("decoded image byte extent exceeds addressable Host memory")?;
    ensure!(
        required <= remaining_bytes,
        "encoded image {index} needs {required} decoded bytes, above the remaining {remaining_bytes}-byte batch budget; reduce the image dimensions or count before decoding"
    );
    Ok((decoder, required))
}

impl ImageDecodeBudget {
    pub(super) fn new() -> Self {
        Self {
            // A request's retained original images must not grow without bound
            // before the existing output-element admission can inspect them.
            remaining_bytes: MAX_TENSOR_ELEMENTS * size_of::<f32>(),
        }
    }

    pub(super) fn dimensions(&self, bytes: &[u8]) -> anyhow::Result<(u32, u32)> {
        let (decoder, _) = admitted_decoder(bytes, 0, self.remaining_bytes)?;
        Ok(decoder.dimensions())
    }

    pub(super) fn decode(&mut self, bytes: &[u8], index: usize) -> anyhow::Result<DynamicImage> {
        let (decoder, required) = admitted_decoder(bytes, index, self.remaining_bytes)?;
        let image = DynamicImage::from_decoder(decoder)
            .map_err(|error| classify_encoded_error(error, index))
            .with_context(|| format!("decode admitted image {index}"))?;
        ensure!(
            image.as_bytes().len() <= required,
            "image decoder {index} exceeded its declared output extent; report the codec contract failure"
        );
        self.remaining_bytes -= image.as_bytes().len();
        Ok(image)
    }
}

/// Read and bound encoded image dimensions without allocating decoded pixels.
pub fn encoded_image_dimensions(bytes: &[u8]) -> anyhow::Result<(u32, u32)> {
    ImageDecodeBudget::new().dimensions(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_image_preserves_typed_codec_cause_and_healthy_retry() {
        let mut budget = ImageDecodeBudget::new();
        let before = budget.remaining_bytes;
        let error = budget.decode(b"not an image", 0).unwrap_err();
        assert!(error.is::<InvalidEncodedImage>(), "{error:#}");
        assert!(error.chain().any(|cause| cause.is::<image::ImageError>()));
        assert_eq!(budget.remaining_bytes, before);
        let mut bytes = std::io::Cursor::new(Vec::new());
        DynamicImage::new_rgb8(2, 2)
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        assert!(budget.decode(bytes.get_ref(), 1).is_ok());
    }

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
