use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node,
    ai_ggml::{PACKED_ADD, packed_add_can_encode},
    dequantize_packed::{Format, Metadata},
};
use onnx_runtime_quantization::dequantize_gguf_block;

use crate::dtype::{to_dense, to_dense_f32_widen, write_dense};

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
                "use Q4_0, Q4_1, Q5_0, Q5_1 or Q8_0 with FLOAT accumulation",
            ));
        }
        Ok(Box::new(PackedAdd { metadata }))
    }
}

impl Kernel for PackedAdd {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([packed, rhs], [out]) = (inputs, outputs) else {
            return Err(invalid("bind packed A, FLOAT B and one packed output"));
        };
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
        let packed = to_dense::<u8>(packed)?;
        let rhs = to_dense_f32_widen(PACKED_ADD, rhs)?;
        let mut encoded = Vec::new();
        encoded
            .try_reserve_exact(meta.packed_bytes())
            .map_err(|_| invalid("cannot allocate packed output staging; reduce tensor size"))?;
        encoded.resize(meta.packed_bytes(), 0);
        let format = meta.format();
        let (width, bytes) = format.block();
        let mut values = [0.0; 32];
        for (index, ((src, addend), dst)) in packed
            .chunks_exact(bytes)
            .zip(rhs.chunks_exact(width))
            .zip(encoded.chunks_exact_mut(bytes))
            .enumerate()
        {
            dequantize_gguf_block(format, src, &mut values).map_err(invalid)?;
            for (value, addend) in values.iter_mut().zip(addend) {
                *value += addend;
            }
            if !encode_block(format, &values, dst) {
                return Err(invalid(format!(
                    "cannot encode block {index}; bind finite inputs with representable block normalization"
                )));
            }
        }
        write_dense(out, &encoded)
    }
}

// Match the ggml scalar encoders, including first signed peak on ties
// and first extrema on equal values (which preserves signed zero).
fn encode_block(format: Format, values: &[f32; 32], bytes: &mut [u8]) -> bool {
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
    let scale = match format {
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
    bytes[..2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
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
