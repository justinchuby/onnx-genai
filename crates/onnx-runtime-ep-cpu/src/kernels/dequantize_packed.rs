//! Portable standalone DequantizePacked-29. GGML-derived decoding is covered
//! by the MIT notice in onnx-runtime-quantization.

#[cfg(test)]
use onnx_runtime_ep_api::WorkspaceView;
use onnx_runtime_ep_api::{
    CapacityRange, EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata,
    TensorMut, TensorView, WorkspaceExecutionPreparation, WorkspaceLayout, WorkspacePreparation,
    WorkspaceRequirement,
};
use onnx_runtime_ir::dequantize_packed::{Format, Metadata};
use onnx_runtime_ir::{DataType, DeviceType, Node};
use std::{alloc::Layout, mem::MaybeUninit};

use super::block_quantized_matmul::BlockFormat;

pub(super) struct Factory;

struct PackedKernel(Metadata);

fn invalid(detail: String) -> EpError {
    EpError::KernelFailed(format!("DequantizePacked: {detail}"))
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(PackedKernel(
            Metadata::from_node(node).map_err(invalid)?,
        )))
    }
}

impl PackedKernel {
    fn layout(&self, packed: &TensorView, output: &TensorMut) -> Result<WorkspaceLayout<1>> {
        self.0
            .validate_input(packed.dtype, packed.shape)
            .map_err(invalid)?;
        self.0
            .validate_output(output.dtype, output.shape)
            .map_err(invalid)?;
        let stage = packed_output_overlaps(
            "DequantizePacked",
            packed,
            output,
            self.0.packed_bytes(),
            self.0.output_bytes(),
        )?;
        let bytes = if stage { self.0.output_bytes() } else { 0 };
        let region = Layout::array::<u8>(bytes).map_err(|_| {
            invalid(format!(
                "decoded output needs {bytes} bytes beyond host capacity; reduce decoded dimensions"
            ))
        })?;
        WorkspaceLayout::new([region]).map_err(|error| {
            invalid(format!(
                "cannot plan output workspace: {error}; reduce decoded dimensions"
            ))
        })
    }
}

impl Kernel for PackedKernel {
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let ([packed], [output]) = (inputs, outputs) else {
            return Err(invalid(
                "expected one packed input and one output; bind both tensor slots".into(),
            ));
        };
        self.0
            .validate_input(packed.dtype, packed.shape)
            .map_err(invalid)?;
        if let OutputMetadata::Tensor { dtype, shape } = output {
            self.0.validate_output(*dtype, shape).map_err(invalid)?;
        }
        // Packed/Y overlap depends on actual origins, never cached metadata.
        Ok(WorkspacePreparation::Deferred)
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
        _: Option<WorkspacePreparation>,
    ) -> Result<WorkspaceExecutionPreparation> {
        let ([packed], [output]) = (inputs, outputs) else {
            return Err(invalid(
                "expected one packed input and one output; bind both tensor slots".into(),
            ));
        };
        let layout = self.layout(packed, output)?;
        Ok(WorkspaceExecutionPreparation::Ready(WorkspaceRequirement {
            capacity: CapacityRange::exact(layout.bytes() as u64),
            alignment: layout.alignment(),
            ..WorkspaceRequirement::NONE
        }))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(
            inputs,
            outputs,
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(None, None),
        )
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        super::check_arity("DequantizePacked", inputs, outputs, 1, 1, 1)?;
        let x = &inputs[0];
        let y = &mut outputs[0];
        let metadata = &self.0;
        let layout = self.layout(x, y)?;
        if x.device.device_type != DeviceType::Cpu || y.device.device_type != DeviceType::Cpu {
            return Err(invalid("CPU kernel requires host input and output buffers; explicitly transfer tensors to CPU".into()));
        }
        x.validate()?;
        y.validate()?;
        if !x.is_contiguous() || !y.is_contiguous() {
            return Err(invalid(
                "input and output must use contiguous storage; materialize contiguous tensor views"
                    .into(),
            ));
        }
        // Complete binding precedes every source read and scratch write.
        let [staging] = layout.bind(workspace).map_err(|error| {
            invalid(format!(
                "{error}; admit the complete decode workspace before execution"
            ))
        })?;
        if metadata.elements() == 0 {
            return Ok(());
        }
        let staged = staging.bytes() != 0;
        {
            // SAFETY: checked contiguous byte ranges are addressable and live;
            // disjointness is proven by layout planning, or supplied by scratch.
            let src =
                unsafe { std::slice::from_raw_parts(x.data_ptr::<u8>(), metadata.packed_bytes()) };
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    if staged {
                        staging.ptr().0.cast::<MaybeUninit<u8>>()
                    } else {
                        y.data_ptr_mut::<MaybeUninit<u8>>()
                    },
                    metadata.output_bytes(),
                )
            };
            let (width, bytes) = metadata.format().block();
            let element_bytes = metadata.dtype().byte_size();
            let mut block = [0.0; 256];
            let decode = decoder(metadata.format());
            for (src, dst) in src
                .chunks_exact(bytes)
                .zip(dst.chunks_exact_mut(width * element_bytes))
            {
                let values = &mut block[..width];
                decode(src, values);
                write_values(metadata.dtype(), values, dst);
            }
        }
        if staged {
            // SAFETY: decoding initialized every staging byte. Source slices
            // have ended, and executor scratch is disjoint from output storage.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    staging.ptr().0.cast::<u8>(),
                    y.data_ptr_mut::<u8>(),
                    metadata.output_bytes(),
                );
            }
        }
        Ok(())
    }
}

/// Check exact contiguous byte ranges without constructing payload references.
/// Allocation bounds and lifetime remain the owning executor's responsibility.
pub(super) fn packed_output_overlaps(
    op: &str,
    packed: &TensorView,
    output: &TensorMut,
    packed_bytes: usize,
    output_bytes: usize,
) -> Result<bool> {
    let span = |name: &str,
                base: usize,
                offset: usize,
                bytes: usize|
     -> Result<std::ops::Range<usize>> {
        let start = base.checked_add(offset).ok_or_else(|| EpError::KernelFailed(format!("{op}: {name} buffer origin overflows host address space; bind a valid contiguous buffer")))?;
        let end = start.checked_add(bytes).filter(|_| bytes <= isize::MAX as usize).ok_or_else(|| EpError::KernelFailed(format!("{op}: {name} buffer extent overflows host address space; bind a smaller contiguous buffer")))?;
        Ok(start..end)
    };
    let source = span(
        "packed input",
        packed.data.0 as usize,
        packed.byte_offset,
        packed_bytes,
    )?;
    let target = span(
        "decoded output",
        output.data.0 as usize,
        output.byte_offset,
        output_bytes,
    )?;
    Ok(!source.is_empty()
        && !target.is_empty()
        && source.start < target.end
        && target.start < source.end)
}

pub(super) fn legacy_block_format(format: Format) -> Option<BlockFormat> {
    Some(match format {
        Format::Iq4Nl => BlockFormat::Iq4Nl,
        Format::Iq4Xs => BlockFormat::Iq4Xs,
        Format::Iq2Xxs => BlockFormat::Iq2Xxs,
        Format::Iq2Xs => BlockFormat::Iq2Xs,
        Format::Iq2S => BlockFormat::Iq2S,
        Format::Iq3Xxs => BlockFormat::Iq3Xxs,
        Format::Iq3S => BlockFormat::Iq3S,
        Format::Iq1S => BlockFormat::Iq1S,
        Format::Iq1M => BlockFormat::Iq1M,
        Format::Q2K => BlockFormat::Q2K,
        Format::Q3K => BlockFormat::Q3K,
        Format::Q5K => BlockFormat::Q5K,
        Format::Q6K => BlockFormat::Q6K,
        Format::Q8_0 => BlockFormat::Q8_0,
        _ => return None,
    })
}

pub(super) fn decoder(format: Format) -> fn(&[u8], &mut [f32]) {
    if let Some(legacy) = legacy_block_format(format) {
        return legacy.scalar_decoder();
    }
    match format {
        Format::Q1_0 => decode_lanes::<41>,
        Format::Q2_0 => decode_lanes::<42>,
        Format::F8E4M3 => decode_lanes::<43>,
        Format::Q4_0 => decode_lanes::<2>,
        Format::Q4_1 => decode_lanes::<3>,
        Format::Q5_0 => decode_lanes::<6>,
        Format::Q5_1 => decode_lanes::<7>,
        Format::Q8_1 => decode_lanes::<9>,
        Format::Q4K => decode_lanes::<12>,
        Format::Q8K => decode_lanes::<15>,
        Format::Tq1_0 => decode_lanes::<34>,
        Format::Tq2_0 => decode_lanes::<35>,
        Format::Mxfp4 => decode_lanes::<39>,
        Format::Nvfp4 => decode_lanes::<40>,
        _ => unreachable!("legacy block format was resolved above"),
    }
}

fn fp16(data: &[u8], offset: usize) -> f32 {
    half::f16::from_le_bytes([data[offset], data[offset + 1]]).to_f32()
}

/// Plane-major field order within each byte group.
fn plane(data: &[u8], j: usize, bits: usize, group: usize) -> i32 {
    let fields = 8 / bits;
    let byte = data[j / (group * fields) * group + j % group];
    i32::from((byte >> (bits * (j / group % fields))) & ((1u16 << bits) - 1) as u8)
}

fn decode_lanes<const FORMAT: u8>(b: &[u8], values: &mut [f32]) {
    if let Some(format) = match FORMAT {
        2 => Some(Format::Q4_0),
        3 => Some(Format::Q4_1),
        6 => Some(Format::Q5_0),
        7 => Some(Format::Q5_1),
        12 => Some(Format::Q4K),
        _ => None,
    } {
        onnx_runtime_quantization::dequantize_gguf_block(format, b, values)
            .expect("validated canonical GGUF block and output widths");
        return;
    }
    const E2M1: [i8; 16] = [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12];
    for (j, value) in values.iter_mut().enumerate() {
        *value = match FORMAT {
            9 => fp16(b, 0) * f32::from(b[4 + j] as i8),
            15 => f32::from_le_bytes([b[0], b[1], b[2], b[3]]) * f32::from(b[4 + j] as i8),
            34 => {
                let (start, width, offset) = if j < 160 {
                    (0, 32, j)
                } else if j < 240 {
                    (32, 16, j - 160)
                } else {
                    (48, 4, j - 240)
                };
                let factor = [1u8, 3, 9, 27, 81][offset / width];
                let wrapped = b[start + offset % width].wrapping_mul(factor);
                fp16(b, 52) * (i32::from(wrapped) * 3 / 256 - 1) as f32
            }
            35 => fp16(b, 64) * (plane(b, j, 2, 32) - 1) as f32,
            39 => {
                let e = u32::from(b[0]);
                let bits = if e < 2 {
                    0x0020_0000 << e
                } else {
                    (e - 1) << 23
                };
                f32::from_bits(bits) * f32::from(E2M1[plane(&b[1..], j, 4, 16) as usize])
            }
            40 => {
                let group = j / 16;
                let e = b[group];
                let mantissa = e & 7;
                let exponent = u32::from((e >> 3) & 15);
                let scale = if e == 0 || e == 127 {
                    0.0
                } else if exponent == 0 {
                    f32::from(mantissa) * (1.0 / 1024.0)
                } else {
                    f32::from_bits(((exponent + 119) << 23) | (u32::from(mantissa) << 20))
                };
                scale * f32::from(E2M1[plane(&b[4..], j, 4, 8) as usize])
            }
            41 => {
                let d = fp16(b, 0);
                if plane(&b[2..], j, 1, 1) == 1 { d } else { -d }
            }
            42 => fp16(b, 0) * (plane(&b[2..], j, 2, 1) - 1) as f32,
            43 => super::block_dequant::decode_e4m3fn(b[j]),
            _ => unreachable!("checked packed format"),
        };
    }
}

pub(super) fn write_values(dtype: DataType, values: &[f32], output: &mut [MaybeUninit<u8>]) {
    let bytes = dtype.byte_size();
    for (&value, lane) in values.iter().zip(output.chunks_exact_mut(bytes)) {
        let mut write = |bytes: &[u8]| {
            for (out, &byte) in lane.iter_mut().zip(bytes) {
                out.write(byte);
            }
        };
        match dtype {
            DataType::Float32 => write(&value.to_ne_bytes()),
            DataType::Float64 => write(&f64::from(value).to_ne_bytes()),
            DataType::Float16 => write(&half::f16::from_f32(value).to_ne_bytes()),
            DataType::BFloat16 => write(&half::bf16::from_f32(value).to_ne_bytes()),
            _ => unreachable!("Metadata validated output dtype"),
        }
    }
}

#[cfg(test)]
mod tests;
