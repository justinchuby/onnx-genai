use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node,
    ai_ggml::PACKED_ADD,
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
        if !matches!(metadata.format(), Format::Q4_0 | Format::Q8_0)
            || metadata.dtype() != DataType::Float32
        {
            return Err(invalid("use Q4_0 or Q8_0 with FLOAT accumulation"));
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

// Scalar ggml reference rounding. Q4_0 selects the first signed absolute
// maximum and packs the first and second groups of 16 lanes into nibbles.
fn encode_block(format: Format, values: &[f32; 32], bytes: &mut [u8]) -> bool {
    let mut peak = 0.0_f32;
    for &value in values {
        if !value.is_finite() {
            return false;
        }
        if value.abs() > peak.abs() {
            peak = value;
        }
    }
    let scale = match format {
        Format::Q4_0 => peak / -8.0,
        Format::Q8_0 => peak.abs() / 127.0,
        _ => return false,
    };
    let inv = if scale == 0.0 { 0.0 } else { scale.recip() };
    if !inv.is_finite() {
        return false;
    }
    bytes[..2].copy_from_slice(&half::f16::from_f32(scale).to_le_bytes());
    if format == Format::Q4_0 {
        let nibble = |value: f32| ((value * inv + 8.5) as u8).min(15);
        for (lane, byte) in bytes[2..].iter_mut().enumerate() {
            *byte = nibble(values[lane]) | (nibble(values[lane + 16]) << 4);
        }
    } else {
        for (byte, value) in bytes[2..].iter_mut().zip(values) {
            *byte = (value * inv).round() as i8 as u8;
        }
    }
    true
}
