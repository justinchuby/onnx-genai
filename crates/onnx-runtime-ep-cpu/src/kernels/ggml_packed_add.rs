mod affine_k;
mod iq4;
mod q3_k;
mod q6_k;

use super::{
    block_dequant::{decode_e2m1, decode_e4m3fn, decode_e8m0_scale, encode_e4m3fn},
    dequantize_packed::decoder,
};
use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node,
    ai_ggml::{PACKED_ADD, movement::PACKED_CPY, packed_add_can_encode},
    dequantize_packed::{Format, Metadata},
};

use crate::dtype::{to_dense_borrowed, to_dense_f32_widen, validate_host_output, write_dense};

pub(super) struct Factory;

struct PackedAdd {
    metadata: Metadata,
}

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{PACKED_ADD}: {detail}"))
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let metadata = Metadata::from_node(node).map_err(invalid)?;
        if !packed_add_can_encode(metadata.format()) || metadata.dtype() != DataType::Float32 {
            return Err(invalid(
                "use an encodable GGUF format with FLOAT accumulation",
            ));
        }
        Ok(Box::new(PackedAdd { metadata }))
    }
}

impl Kernel for PackedAdd {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([packed, rhs], [out]) = (inputs, outputs) else {
            return Err(invalid("bind packed A, FLOAT B and one packed output"));
        };
        validate_host_output(PACKED_ADD, out)?;
        let meta = &self.metadata;
        meta.validate_input(packed.dtype, packed.shape)
            .map_err(invalid)?;
        meta.validate_input(out.dtype, out.shape).map_err(invalid)?;
        if rhs.dtype != DataType::Float32 || rhs.shape != meta.shape() {
            return Err(invalid(format!(
                "bind B as FLOAT with shape {:?}",
                meta.shape()
            )));
        }

        // Stage packed output so errors and overlapping output bindings cannot
        // overwrite an input or leave a partially encoded tensor.
        crate::strided::validate_host_storage::<u8>(PACKED_ADD, "A", packed)?;
        let mut encoded = Vec::new();
        {
            let packed = to_dense_borrowed::<u8>(PACKED_ADD, packed)?;
            let rhs = to_dense_f32_widen(PACKED_ADD, rhs)?;
            encoded
                .try_reserve_exact(meta.packed_bytes())
                .map_err(|_| {
                    invalid("cannot allocate packed output staging; reduce tensor size")
                })?;
            encoded.resize(meta.packed_bytes(), 0);
            let format = meta.format();
            if format == Format::F8E4M3 {
                for ((&code, &b), out) in packed.iter().zip(rhs.iter()).zip(&mut encoded) {
                    *out = encode_e4m3fn(decode_e4m3fn(code) + b);
                }
            } else {
                let (width, bytes) = format.block();
                let decode = decoder(format);
                let mut scratch = [0.0; 256];
                let values = &mut scratch[..width];
                for (index, ((src, addend), dst)) in packed
                    .chunks_exact(bytes)
                    .zip(rhs.chunks_exact(width))
                    .zip(encoded.chunks_exact_mut(bytes))
                    .enumerate()
                {
                    decode(src, values);
                    for (value, addend) in values.iter_mut().zip(addend) {
                        *value += addend;
                    }
                    if !encode_block(format, values, dst) {
                        return Err(invalid(format!(
                            "cannot encode block {index}; bind finite inputs with representable block normalization"
                        )));
                    }
                }
            }
        }
        write_dense(out, &encoded)
    }
}

pub(super) struct CopyFactory;
struct PackedCopy(Metadata);

fn copy_error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{PACKED_CPY}: {detail}"))
}

impl KernelFactory for CopyFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let metadata = Metadata::from_node(node).map_err(copy_error)?;
        if !packed_add_can_encode(metadata.format()) || metadata.dtype() != DataType::Float32 {
            return Err(copy_error(
                "use an encodable GGUF format with FLOAT accumulation",
            ));
        }
        Ok(Box::new(PackedCopy(metadata)))
    }
}

impl Kernel for PackedCopy {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([source], [out]) = (inputs, outputs) else {
            return Err(copy_error("bind one dense source and one packed output"));
        };
        validate_host_output(PACKED_CPY, out)?;
        let meta = &self.0;
        meta.validate_input(out.dtype, out.shape)
            .map_err(copy_error)?;
        let format = meta.format();
        let (width, bytes) = format.block();
        if !matches!(
            source.dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) || source
            .shape
            .last()
            .is_none_or(|&n| !n.is_multiple_of(width))
            || onnx_runtime_ir::checked_numel(source.shape) != Some(meta.elements())
        {
            return Err(copy_error(format!(
                "bind FLOAT, FLOAT16 or BFLOAT16 source with {} elements and complete {width}-element blocks per row",
                meta.elements()
            )));
        }
        let source = to_dense_f32_widen(PACKED_CPY, source)?;
        let mut encoded = Vec::new();
        encoded
            .try_reserve_exact(meta.packed_bytes())
            .map_err(|_| copy_error("cannot allocate packed output staging; reduce tensor size"))?;
        encoded.resize(meta.packed_bytes(), 0);
        for (block, (src, dst)) in source
            .chunks_exact(width)
            .zip(encoded.chunks_exact_mut(bytes))
            .enumerate()
        {
            if !encode_block(format, src, dst) {
                return Err(copy_error(format!(
                    "cannot encode block {block}; bind finite input with representable block normalization"
                )));
            }
        }
        write_dense(out, &encoded)
    }
}

// Match the ggml scalar encoders, including first signed peak on ties
// and first extrema on equal values (which preserves signed zero).
fn encode_block(format: Format, values: &[f32], bytes: &mut [u8]) -> bool {
    if format == Format::F8E4M3 {
        bytes[0] = encode_e4m3fn(values[0]);
        return true;
    }
    let mut peak = 0.0_f32;
    let mut min = f32::MAX;
    let mut max = -f32::MAX;
    for &value in values {
        if !value.is_finite() {
            return false;
        }
        if value.abs() > peak.abs() {
            peak = value;
        }
        if value < min {
            min = value;
        }
        if value > max {
            max = value;
        }
    }
    if matches!(format, Format::Q2K | Format::Q4K | Format::Q5K) {
        return affine_k::encode(format, values, bytes);
    }
    if matches!(format, Format::Iq4Nl | Format::Iq4Xs) {
        return iq4::encode(values, bytes, format == Format::Iq4Xs);
    }
    if format == Format::Q3K {
        return q3_k::encode(values, bytes);
    }
    if format == Format::Q6K {
        return q6_k::encode(values, bytes);
    }
    if format == Format::Q1_0 {
        let scale = values.iter().map(|value| value.abs()).sum::<f32>() / values.len() as f32;
        if !scale.is_finite() {
            return false;
        }
        bytes[..2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
        for (byte, lanes) in bytes[2..].iter_mut().zip(values.chunks_exact(8)) {
            *byte = lanes.iter().enumerate().fold(0, |bits, (lane, &value)| {
                bits | (u8::from(value >= 0.0) << lane)
            });
        }
        return true;
    }
    if format == Format::Mxfp4 {
        let exponent = if peak == 0.0 {
            0
        } else {
            let field = peak.abs().log2().floor() as i32 + 125;
            let Ok(field) = u8::try_from(field) else {
                return false;
            };
            field
        };
        bytes[0] = exponent;
        encode_fp4_lanes(values, &mut bytes[1..], decode_e8m0_scale(exponent));
        return true;
    }
    if format == Format::Nvfp4 {
        let (scales, payload) = bytes.split_at_mut(4);
        for ((scale, lanes), encoded) in scales
            .iter_mut()
            .zip(values.chunks_exact(16))
            .zip(payload.chunks_exact_mut(8))
        {
            let max = lanes.iter().map(|x| x.abs()).fold(0.0, f32::max);
            *scale = ggml_ue4m3(max / 6.0);
            encode_fp4_lanes(lanes, encoded, decode_e4m3fn(*scale));
        }
        return true;
    }
    let scale = match format {
        Format::Q2_0 | Format::Tq1_0 | Format::Tq2_0 => peak.abs(),
        Format::Q4_0 => peak / -8.0,
        Format::Q4_1 => (max - min) / 15.0,
        Format::Q5_0 => peak / -16.0,
        Format::Q5_1 => (max - min) / 31.0,
        Format::Q8_0 => peak.abs() / 127.0,
        _ => return false,
    };
    let inv = if scale == 0.0 { 0.0 } else { scale.recip() };
    if !scale.is_finite() || !inv.is_finite() {
        return false;
    }
    let scale_bytes = half::f16::from_f32(scale).to_le_bytes();
    let trit = |index: usize| ((values[index] * inv).round() as i32 + 1) as u8;
    match format {
        Format::Q2_0 => {
            bytes[..2].copy_from_slice(&scale_bytes);
            for (i, byte) in bytes[2..].iter_mut().enumerate() {
                *byte = (0..4).fold(0, |bits, lane| {
                    bits | (trit(i * 4 + lane).min(3) << (lane * 2))
                });
            }
            return true;
        }
        Format::Tq1_0 => {
            for (start, stride, digits, out) in [(0, 32, 5, 0), (160, 16, 5, 32), (240, 4, 4, 48)] {
                for lane in 0..stride {
                    let mut code = (0..digits).fold(0u16, |q, d| {
                        q * 3 + u16::from(trit(start + lane + d * stride))
                    });
                    if digits == 4 {
                        code *= 3;
                    }
                    bytes[out + lane] = (code * 256).div_ceil(243) as u8;
                }
            }
            bytes[52..].copy_from_slice(&scale_bytes);
            return true;
        }
        Format::Tq2_0 => {
            for (i, byte) in bytes[..64].iter_mut().enumerate() {
                let base = (i / 32) * 128 + i % 32;
                *byte = (0..4).fold(0, |bits, plane| {
                    bits | ((trit(base + plane * 32) & 3) << (plane * 2))
                });
            }
            bytes[64..].copy_from_slice(&scale_bytes);
            return true;
        }
        _ => {}
    }
    bytes[..2].copy_from_slice(&scale_bytes);
    if format == Format::Q8_0 {
        for (byte, value) in bytes[2..].iter_mut().zip(values) {
            *byte = (value * inv).round() as i8 as u8;
        }
        return true;
    }

    let affine = matches!(format, Format::Q4_1 | Format::Q5_1);
    let five_bit = matches!(format, Format::Q5_0 | Format::Q5_1);
    let (header, payload) = bytes.split_at_mut(bytes.len() - 16);
    if affine {
        header[2..4].copy_from_slice(&half::f16::from_f32(min).to_le_bytes());
    }
    let offset = if five_bit { 16.5 } else { 8.5 };
    let limit = if five_bit { 31 } else { 15 };
    let quant = |value: f32| {
        let lane = if affine {
            (value - min) * inv + 0.5
        } else {
            value * inv + offset
        };
        (lane as u8).min(limit)
    };
    let mut high_bits = 0u32;
    for (lane, byte) in payload.iter_mut().enumerate() {
        let lo = quant(values[lane]);
        let hi = quant(values[lane + 16]);
        *byte = (lo & 15) | (hi << 4);
        high_bits |= u32::from(lo >> 4) << lane;
        high_bits |= u32::from(hi >> 4) << (lane + 16);
    }
    if five_bit {
        let high_offset = header.len() - 4;
        header[high_offset..].copy_from_slice(&high_bits.to_le_bytes());
    }
    true
}

// Scan in code order so equal reconstruction errors keep the first code.
fn encode_fp4_lanes(values: &[f32], bytes: &mut [u8], scale: f32) {
    let code = |value: f32| {
        let mut best = 0;
        let mut error = value.abs();
        for candidate in 1..16 {
            let distance = (decode_e2m1(candidate) * scale - value).abs();
            if distance < error {
                best = candidate;
                error = distance;
            }
        }
        best
    };
    let lanes = bytes.len();
    for (i, byte) in bytes.iter_mut().enumerate() {
        *byte = code(values[i]) | (code(values[i + lanes]) << 4);
    }
}

// Pinned ggml UE4M3 rounds halfway up, clamps subnormals to seven,
// and saturates at exponent field 15, including a carry into that field.
fn ggml_ue4m3(value: f32) -> u8 {
    let bits = value.to_bits();
    let exponent = ((bits >> 23) & 255) as i32 - 120;
    if exponent <= 0 {
        return ((value * 512.0 + 0.5) as u8).min(7);
    }
    if exponent >= 15 {
        return 0x7e;
    }
    let rounded = ((exponent as u8) << 3) | ((bits >> 20) as u8 & 7);
    let rounded = rounded + ((bits >> 19) as u8 & 1);
    if rounded >= 0x78 { 0x7e } else { rounded }
}
