//! Image workflow choice, execution and encoding.
use super::{
    ImagePipelineSpec, ProducedImage,
    lowering::{
        ApplicationTensor, NormalizedMediaRequest, image_spec, lower, request_guidance,
        request_seed, request_steps, resolve_dimensions,
    },
};
use crate::{
    prompt::InputError,
    registry::ModelHandle,
    world_model::{
        execution::{ImageRequest, WorkflowError, generate_image},
        lowering::WorldApplicationTensor,
    },
};
use base64::{Engine as _, engine::general_purpose::STANDARD};
use image::ImageFormat;
use nxrt_metadata::PixelValueRange;
use nxrt_preprocess::video::{encode_rgb_image, encode_rgb_tensor_png, extract_rgb_frames};
use std::collections::BTreeMap;

const MAX_IMAGES_PER_REQUEST: usize = 8;

pub fn validate_count(count: usize) -> Result<(), InputError> {
    if !(1..=MAX_IMAGES_PER_REQUEST).contains(&count) {
        return Err(InputError::invalid_request(format!(
            "image count must be between 1 and {MAX_IMAGES_PER_REQUEST}"
        )));
    }

    Ok(())
}

/// Produce variants with consecutive seeds. Each image is delivered before
/// the next one is generated so the caller can encode or send it immediately.
pub async fn generate_images(
    handle: &ModelHandle,
    prompt: String,
    size: Option<&str>,
    application_inputs: BTreeMap<String, ApplicationTensor>,
    count: usize,
    format: ImageFormat,
    mut deliver: impl FnMut(Vec<u8>) -> Result<(), InputError>,
) -> Result<(), WorkflowError> {
    validate_count(count)?;
    if handle.image_pipeline.is_none() && handle.world_model.is_some() {
        let forwarded: BTreeMap<_, _> = application_inputs
            .into_iter()
            .map(|(k, v)| {
                (
                    k,
                    WorldApplicationTensor {
                        dtype: v.dtype,
                        shape: v.shape,
                        data_b64: v.data_b64,
                    },
                )
            })
            .collect();
        for index in 0..count {
            let image = generate_image(
                handle,
                ImageRequest {
                    prompt: &prompt,
                    negative_prompt: "",
                    seed: Some(index as i64),
                    steps: None,
                    guidance_scale: None,
                    size,
                    width: None,
                    height: None,
                    image_ref: None,
                    application_inputs: &forwarded,
                    format,
                },
            )
            .await?;
            deliver(image.bytes)?;
        }
        return Ok(());
    }
    let spec = image_spec(handle, application_inputs.is_empty())?;
    let (width, height) = size
        .map(parse_size)
        .transpose()?
        .map_or(Ok((None, None)), |(width, height)| {
            resolve_dimensions(spec, Some(width), Some(height))
        })?;
    let base_seed = request_seed(spec);
    let mut normalized = NormalizedMediaRequest {
        prompt,
        negative_prompt: String::new(),
        seed: base_seed,
        steps: request_steps(spec),
        guidance_scale: request_guidance(spec),
        width,
        height,
        sampler: spec.samplers.first().cloned(),
        init_image: None,
        denoising_strength: None,
        application_inputs,
    };
    for index in 0..count {
        normalized.seed = base_seed.wrapping_add(index as u64);
        deliver(execute_with_format(handle, spec, &normalized, format).await?)?;
    }
    Ok(())
}
pub async fn execute_with_format(
    handle: &crate::registry::ModelHandle,
    spec: &ImagePipelineSpec,
    normalized: &NormalizedMediaRequest,
    format: ImageFormat,
) -> Result<Vec<u8>, WorkflowError> {
    let pipeline_request = lower(handle, spec, normalized)?;
    let image = handle
        .engine
        .generate_image(pipeline_request)
        .await
        .map_err(WorkflowError::Submit)?
        .map_err(|error| WorkflowError::internal(format!("image generation failed: {error:#}")))?;
    match format {
        ImageFormat::Png => encode_png(image, spec.output_value_range),
        other => {
            let seq = extract_rgb_frames(&image.values, &image.shape, spec.output_value_range)
                .map_err(|error| {
                    WorkflowError::internal(format!("image decoding failed: {error:#}"))
                })?;
            encode_rgb_image(seq.width, seq.height, &seq.frames[0], other).map_err(|error| {
                WorkflowError::internal(format!("image encoding failed: {error:#}"))
            })
        }
    }
}

fn encode_png(
    image: ProducedImage,
    value_range: PixelValueRange,
) -> Result<Vec<u8>, WorkflowError> {
    encode_rgb_tensor_png(&image.values, &image.shape, value_range)
        .map_err(|error| WorkflowError::internal(format!("{error:#}")))
}

fn parse_size(size: &str) -> Result<(u32, u32), InputError> {
    let (width, height) = size.split_once('x').ok_or_else(|| {
        InputError::invalid_request(
            "size must use the OpenAI `WIDTHxHEIGHT` form, for example `1024x1024`",
        )
    })?;
    let width = width
        .parse()
        .map_err(|_| InputError::invalid_request("size width must be a positive integer"))?;
    let height = height
        .parse()
        .map_err(|_| InputError::invalid_request("size height must be a positive integer"))?;
    Ok((width, height))
}

pub fn decode_base64_image(input: &str) -> Result<Vec<u8>, InputError> {
    let encoded = input.split_once(',').map_or(input, |(_, payload)| payload);
    let bytes = STANDARD.decode(encoded).map_err(|error| {
        InputError::invalid_request(format!("init image is not valid base64: {error}"))
    })?;
    image::load_from_memory(&bytes).map_err(|error| {
        InputError::invalid_request(format!("init image is not decodable: {error}"))
    })?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_pixel(png: &[u8]) -> [u8; 3] {
        image::load_from_memory_with_format(png, ImageFormat::Png)
            .unwrap()
            .into_rgb8()
            .get_pixel(0, 0)
            .0
    }

    #[test]
    fn channel_first_tensor_encodes_as_png() {
        let png = encode_png(
            ProducedImage {
                values: vec![1.0, 0.0, 0.0],
                shape: vec![1, 3, 1, 1],
            },
            PixelValueRange::ZeroToOne,
        )
        .unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn single_frame_video_tensor_encodes_as_png() {
        let png = encode_png(
            ProducedImage {
                values: vec![1.0, 0.0, 0.0],
                shape: vec![1, 3, 1, 1, 1],
            },
            PixelValueRange::ZeroToOne,
        )
        .unwrap();
        assert_eq!(decode_pixel(&png), [255, 0, 0]);
    }

    #[test]
    fn declared_value_range_controls_pixel_conversion() {
        let image = || ProducedImage {
            values: vec![0.0, 0.5, 1.0],
            shape: vec![1, 3, 1, 1],
        };
        let zero_to_one = encode_png(image(), PixelValueRange::ZeroToOne).unwrap();
        let negative_one_to_one = encode_png(image(), PixelValueRange::NegativeOneToOne).unwrap();
        let zero_to_255 = encode_png(
            ProducedImage {
                values: vec![0.0, 127.5, 255.0],
                shape: vec![1, 3, 1, 1],
            },
            PixelValueRange::ZeroTo255,
        )
        .unwrap();

        assert_eq!(decode_pixel(&zero_to_one), [0, 128, 255]);
        assert_eq!(decode_pixel(&negative_one_to_one), [128, 191, 255]);
        assert_eq!(decode_pixel(&zero_to_255), [0, 128, 255]);
    }

    #[test]
    fn pixels_outside_the_declared_range_are_rejected() {
        let error = encode_png(
            ProducedImage {
                values: vec![-0.1, 0.0, 1.0],
                shape: vec![1, 3, 1, 1],
            },
            PixelValueRange::ZeroToOne,
        )
        .unwrap_err();
        assert!(error.to_string().contains("violates declared ZeroToOne"));
    }

    #[test]
    fn numerical_noise_at_declared_range_boundaries_is_clamped() {
        let zero_to_one = encode_png(
            ProducedImage {
                values: vec![-5.0e-6, 0.5, 1.0 + 5.0e-6],
                shape: vec![1, 3, 1, 1],
            },
            PixelValueRange::ZeroToOne,
        )
        .unwrap();
        let negative_one_to_one = encode_png(
            ProducedImage {
                values: vec![-1.0 - 5.0e-6, 0.0, 1.0 + 5.0e-6],
                shape: vec![1, 3, 1, 1],
            },
            PixelValueRange::NegativeOneToOne,
        )
        .unwrap();

        assert_eq!(decode_pixel(&zero_to_one), [0, 128, 255]);
        assert_eq!(decode_pixel(&negative_one_to_one), [0, 128, 255]);
    }

    #[test]
    fn material_range_violations_are_not_treated_as_numerical_noise() {
        for (values, value_range) in [
            (vec![-1.0e-3, 0.0, 1.0], PixelValueRange::ZeroToOne),
            (vec![-1.001, 0.0, 1.0], PixelValueRange::NegativeOneToOne),
        ] {
            let error = encode_png(
                ProducedImage {
                    values,
                    shape: vec![1, 3, 1, 1],
                },
                value_range,
            )
            .unwrap_err();
            assert!(error.to_string().contains("violates declared"));
        }
    }
}
