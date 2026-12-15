//! Decode compressed image inputs on the host before device graph execution.

use std::io::Cursor;

use image::{
    DynamicImage, GenericImageView as _, ImageDecoder as _, ImageError, ImageReader, Limits,
};
use onnx_runtime_ep_api::{
    EpError, Kernel, KernelSizedOutput, Result, TensorMut, TensorView,
    resources::KernelExecutionContext,
};
use onnx_runtime_ir::{DataType, Graph, Node, image_decoder::PixelFormat};

const MAX_ENCODED_BYTES: usize = 32 * 1024 * 1024;
const MAX_DIMENSION: u32 = 16_384;
const MAX_PIXELS: u64 = 16 * 1024 * 1024;
const MAX_DECODE_BYTES: u64 = 128 * 1024 * 1024;
const MAX_ICC_PROFILE_BYTES: usize = 1024 * 1024;
const JP2_MAGIC: &[u8] = b"\x00\x00\x00\x0c\x6a\x50\x20\x20";
const J2C_MAGIC: &[u8] = b"\xff\x4f\xff\x51";

pub(super) struct DecodeImage(PixelFormat);

pub(super) fn claim(node: &Node, graph: &Graph, opset: u64) -> Option<DecodeImage> {
    if !node.is_default_domain() || node.op_type != "ImageDecoder" || opset < 20 {
        return None;
    }
    if node.attributes.keys().any(|name| name != "pixel_format") {
        return None;
    }
    let ([Some(input)], [Some(output)]) = (node.inputs.as_slice(), node.outputs.as_slice()) else {
        return None;
    };
    if graph.value(*input).dtype() != DataType::Uint8 || graph.value(*output).dtype() != DataType::Uint8
    {
        return None;
    }
    PixelFormat::from_node(node).ok().map(DecodeImage)
}

fn failure(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift ImageDecoder: {reason}"))
}

fn empty(format: PixelFormat) -> KernelSizedOutput {
    KernelSizedOutput {
        shape: vec![0, 0, format.channels()],
        dtype: DataType::Uint8,
        bytes: Vec::new().into(),
    }
}

fn decode_error(error: ImageError, format: PixelFormat) -> Result<KernelSizedOutput> {
    match error {
        ImageError::Limits(_) => Err(failure(format_args!(
            "image exceeds decoder resource limits: {error}; supply a smaller image"
        ))),
        _ => Ok(empty(format)),
    }
}

fn jp2_box(bytes: &[u8]) -> Option<(&[u8], &[u8], &[u8])> {
    let header = bytes.get(..8)?;
    let size = u32::from_be_bytes(header[..4].try_into().ok()?);
    let (size, header_size) = match size {
        0 => (bytes.len(), 8),
        1 => (
            usize::try_from(u64::from_be_bytes(bytes.get(8..16)?.try_into().ok()?)).ok()?,
            16,
        ),
        n => (n as usize, 8),
    };
    Some((
        &header[4..8],
        bytes.get(header_size..size)?,
        bytes.get(size..)?,
    ))
}

// JP2 stores the raw codestream in a top-level jp2c box. Read bounded
// headers before passing the input to the codec and cap palette expansion.
fn codestream(mut bytes: &[u8]) -> Option<(&[u8], usize)> {
    if bytes.starts_with(J2C_MAGIC) {
        return Some((bytes, 0));
    }
    let mut stream = None;
    let mut profile_bytes = 0;
    while !bytes.is_empty() {
        let (kind, data, rest) = jp2_box(bytes)?;
        if kind == b"jp2c" {
            if stream.is_some() || !data.starts_with(J2C_MAGIC) {
                return None;
            }
            stream = Some(data);
        } else if kind == b"jp2h" {
            let mut children = data;
            while !children.is_empty() {
                let (kind, data, rest) = jp2_box(children)?;
                match kind {
                    b"pclr" if *data.get(2)? > 4 => return None,
                    b"cmap" if data.len() > 4 * 4 => return None,
                    b"colr" if data.first() == Some(&2) => {
                        profile_bytes = profile_bytes.max(data.get(3..)?.len());
                    }
                    _ => {}
                }
                children = rest;
            }
        }
        bytes = rest;
    }
    Some((stream?, profile_bytes))
}

fn check_jpeg2000_geometry(stream: &[u8]) -> Option<Result<()>> {
    // SOC and SIZ marker, Lsiz and Rsiz, then eight u32 geometry fields.
    let size = stream.get(8..42)?;
    let field = |offset| u32::from_be_bytes(size[offset..offset + 4].try_into().unwrap());
    let (x_max, y_max, x_min, y_min) = (field(0), field(4), field(8), field(12));
    let (tile_width, tile_height, tile_x, tile_y) = (field(16), field(20), field(24), field(28));
    let components = u16::from_be_bytes([size[32], size[33]]);
    let width = x_max.checked_sub(x_min)?;
    let height = y_max.checked_sub(y_min)?;
    if tile_width == 0 || tile_height == 0 || components == 0 || width == 0 || height == 0 {
        return None;
    }
    let tiles = u64::from(x_max.checked_sub(tile_x)?.div_ceil(tile_width))
        * u64::from(y_max.checked_sub(tile_y)?.div_ceil(tile_height));
    // Include the decoder's i32 component planes, wavelet working storage,
    // interleaving and conversion. Bound tile bookkeeping separately.
    let sample_bytes = u64::from(width)
        .saturating_mul(u64::from(height))
        .saturating_mul(4)
        .saturating_mul(16);
    Some(
        if width > MAX_DIMENSION
            || height > MAX_DIMENSION
            || components > 4
            || tiles > 1024
            || sample_bytes > MAX_DECODE_BYTES
        {
            Err(failure(format_args!(
                "JPEG 2000 {width}x{height} with {components} components and {tiles} tiles exceeds the decode budget; supply a smaller image"
            )))
        } else {
            Ok(())
        },
    )
}

fn decode_jpeg2000(bytes: &[u8], format: PixelFormat) -> Result<KernelSizedOutput> {
    use hayro_jpeg2000::{DecodeSettings, Image};

    let Some((stream, profile_bytes)) = codestream(bytes) else {
        return Ok(empty(format));
    };
    let Some(geometry) = check_jpeg2000_geometry(stream) else {
        return Ok(empty(format));
    };
    geometry?;
    if profile_bytes > MAX_ICC_PROFILE_BYTES {
        return Err(failure(format_args!(
            "JPEG 2000 ICC profile has {profile_bytes} bytes (limit {MAX_ICC_PROFILE_BYTES}); supply an image with a smaller profile"
        )));
    }

    let Ok(image) = Image::new(bytes, &DecodeSettings::default()) else {
        return Ok(empty(format));
    };
    // Hayro decodes sYCC to RGB and uses its color-managed image adapter for
    // CMYK/YCCK and supported ICC profiles. No OS color APIs are involved.
    match DynamicImage::from_decoder(image) {
        Ok(image) => format_image(image, format),
        Err(error) => decode_error(error, format),
    }
}

fn decode(bytes: &[u8], format: PixelFormat) -> Result<KernelSizedOutput> {
    if bytes.is_empty() {
        return Ok(empty(format));
    }
    if bytes.starts_with(JP2_MAGIC) || bytes.starts_with(J2C_MAGIC) {
        return decode_jpeg2000(bytes, format);
    }
    let mut reader = match ImageReader::new(Cursor::new(bytes)).with_guessed_format() {
        Ok(reader) => reader,
        Err(_) => return Ok(empty(format)),
    };
    let mut limits = Limits::default();
    limits.max_image_width = Some(MAX_DIMENSION);
    limits.max_image_height = Some(MAX_DIMENSION);
    limits.max_alloc = Some(MAX_DECODE_BYTES);
    reader.limits(limits);

    let decoder = match reader.into_decoder() {
        Ok(decoder) => decoder,
        Err(error) => return decode_error(error, format),
    };
    let (width, height) = decoder.dimensions();
    let pixels = u64::from(width) * u64::from(height);
    let output_bytes = pixels.saturating_mul(format.channels() as u64);
    if pixels == 0 {
        return Ok(empty(format));
    }
    if pixels > MAX_PIXELS || decoder.total_bytes().saturating_add(output_bytes) > MAX_DECODE_BYTES
    {
        return Err(failure(format_args!(
            "{width}x{height} image exceeds the {MAX_PIXELS} pixel or {MAX_DECODE_BYTES} byte decode budget; supply a smaller image"
        )));
    }
    let image = match DynamicImage::from_decoder(decoder) {
        Ok(image) => image,
        Err(error) => return decode_error(error, format),
    };
    format_image(image, format)
}

fn format_image(image: DynamicImage, format: PixelFormat) -> Result<KernelSizedOutput> {
    let (width, height) = image.dimensions();
    let pixels = u64::from(width) * u64::from(height);
    let bytes = match format {
        PixelFormat::Rgb => image.into_rgb8().into_raw(),
        PixelFormat::Bgr => {
            let mut bytes = image.into_rgb8().into_raw();
            for rgb in bytes.chunks_exact_mut(3) {
                rgb.swap(0, 2);
            }
            bytes
        }
        PixelFormat::Grayscale => {
            let mut bytes = Vec::new();
            bytes.try_reserve_exact(pixels as usize).map_err(|error| {
                failure(format_args!(
                    "cannot allocate {pixels} grayscale pixels: {error}"
                ))
            })?;
            for (_, _, rgba) in image.pixels() {
                let [r, g, b, _] = rgba.0.map(u32::from);
                // BT.601 luma with the fixed-point rounding used by the ONNX
                // reference decoder's RGB-to-L conversion.
                bytes.push(((19_595 * r + 38_470 * g + 7_471 * b + 32_768) >> 16) as u8);
            }
            bytes
        }
    };
    Ok(KernelSizedOutput {
        shape: vec![height as usize, width as usize, format.channels()],
        dtype: DataType::Uint8,
        bytes: bytes.into(),
    })
}

impl Kernel for DecodeImage {
    fn execute(&self, _: &[TensorView], _: &mut [TensorMut]) -> Result<()> {
        Err(failure(
            "use kernel-sized outputs for runtime image dimensions",
        ))
    }

    fn has_kernel_sized_outputs(&self) -> bool {
        true
    }

    fn execute_kernel_sized(
        &self,
        inputs: &[TensorView],
        requested_outputs: &[bool],
        _: KernelExecutionContext<'_>,
    ) -> Result<Vec<Option<KernelSizedOutput>>> {
        let [input] = inputs else {
            return Err(failure("expected one encoded UINT8 input"));
        };
        let [len] = input.shape else {
            return Err(failure("encoded input must be rank 1"));
        };
        if requested_outputs != [true]
            || input.is_absent()
            || !input.is_contiguous()
            || !input.device.is_host_accessible()
            || input.dtype != DataType::Uint8
        {
            return Err(failure(
                "expected a dense host UINT8 byte stream and one output",
            ));
        }
        if *len > MAX_ENCODED_BYTES {
            return Err(failure(format_args!(
                "encoded stream has {len} bytes (limit {MAX_ENCODED_BYTES}); supply a smaller image"
            )));
        }
        input.validate()?;
        let bytes = if *len == 0 {
            &[]
        } else {
            // SAFETY: validated dense host UINT8 storage holds len readable bytes.
            unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), *len) }
        };
        Ok(vec![Some(decode(bytes, self.0)?)])
    }
}
