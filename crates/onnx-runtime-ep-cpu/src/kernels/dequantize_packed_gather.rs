//! Decode only rows selected by `Gather(axis=0)` from packed GGUF storage.

use std::{alloc::Layout, mem::MaybeUninit};

use onnx_runtime_ep_api::{
    CapacityRange, EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata,
    TensorMut, TensorView, WorkspaceExecutionPreparation, WorkspaceLayout, WorkspacePreparation,
    WorkspaceRequirement, WorkspaceView,
};
use onnx_runtime_ir::dequantize_packed::Metadata;
use onnx_runtime_ir::{DataType, DeviceType, Node, dequantize_packed_gather};

use super::dequantize_packed::decoder;
use crate::strided::validate_host_storage;

pub(super) struct Factory;

struct PackedGatherKernel {
    metadata: Metadata,
}

fn invalid(detail: impl Into<String>) -> EpError {
    EpError::KernelFailed(format!("DequantizePackedGather: {}", detail.into()))
}

fn normalize_index(raw: i64, rows: usize) -> Result<usize> {
    let index = if raw < 0 {
        i128::from(raw) + rows as i128
    } else {
        i128::from(raw)
    };
    if index < 0 || index >= rows as i128 {
        return Err(invalid(format!(
            "index {raw} is out of range for decoded axis 0 dimension {rows}; bind indices in [-{rows}, {rows})"
        )));
    }
    Ok(index as usize)
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(PackedGatherKernel {
            metadata: Metadata::from_node(node).map_err(invalid)?,
        }))
    }
}

impl PackedGatherKernel {
    fn scratch(
        &self,
        geometry: dequantize_packed_gather::Layout,
        stage_output: bool,
    ) -> Result<WorkspaceLayout<2>> {
        let bytes = geometry
            .lanes
            .checked_mul(self.metadata.dtype().byte_size())
            .ok_or_else(|| {
                invalid("decoded output byte count overflows; reduce gather dimensions")
            })?;
        let indices = Layout::array::<usize>(geometry.indices).map_err(|_| {
            invalid("index workspace exceeds host capacity; reduce index dimensions")
        })?;
        let output = Layout::array::<u8>(if stage_output { bytes } else { 0 }).map_err(|_| {
            invalid("output workspace exceeds host capacity; reduce gather dimensions")
        })?;
        WorkspaceLayout::new([indices, output]).map_err(|error| {
            invalid(format!(
                "cannot plan workspace: {error}; reduce gather dimensions"
            ))
        })
    }
    fn overlaps(&self, packed: &TensorView, output: &TensorMut, lanes: usize) -> Result<bool> {
        let bytes = lanes
            .checked_mul(self.metadata.dtype().byte_size())
            .ok_or_else(|| invalid("output byte count overflows; reduce gather dimensions"))?;
        let span = |base: usize, offset: usize, bytes: usize| -> Result<std::ops::Range<usize>> {
            let start = base.checked_add(offset).ok_or_else(|| {
                invalid(
                    "buffer origin overflows host address space; bind a valid contiguous buffer",
                )
            })?;
            let end = start.checked_add(bytes).filter(|_| bytes <= isize::MAX as usize).ok_or_else(|| invalid("buffer extent overflows host address space; bind a smaller contiguous buffer"))?;
            Ok(start..end)
        };
        let source = span(
            packed.data.0 as usize,
            packed.byte_offset,
            self.metadata.packed_bytes(),
        )?;
        let target = span(output.data.0 as usize, output.byte_offset, bytes)?;
        Ok(!source.is_empty()
            && !target.is_empty()
            && source.start < target.end
            && target.start < source.end)
    }
}

impl Kernel for PackedGatherKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_with_workspace(inputs, outputs, None)
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let ([packed, indices], [output]) = (inputs, outputs) else {
            return Err(invalid(
                "expected packed data and indices inputs and one output",
            ));
        };
        let OutputMetadata::Tensor { dtype, shape } = output else {
            return Ok(WorkspacePreparation::Deferred);
        };
        dequantize_packed_gather::layout(
            &self.metadata,
            packed.dtype,
            packed.shape,
            indices.dtype,
            indices.shape,
            *dtype,
            shape,
        )
        .map_err(invalid)?;
        // Output overlap is a binding fact, never a cached shape fact.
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
        let ([packed, indices], [output]) = (inputs, outputs) else {
            return Err(invalid(
                "expected packed data and indices inputs and one output",
            ));
        };
        let geometry = dequantize_packed_gather::layout(
            &self.metadata,
            packed.dtype,
            packed.shape,
            indices.dtype,
            indices.shape,
            output.dtype,
            output.shape,
        )
        .map_err(invalid)?;
        let scratch = self.scratch(geometry, self.overlaps(packed, output, geometry.lanes)?)?;
        Ok(WorkspaceExecutionPreparation::Ready(WorkspaceRequirement {
            capacity: CapacityRange::exact(scratch.bytes() as u64),
            alignment: scratch.alignment(),
            ..WorkspaceRequirement::NONE
        }))
    }

    fn execute_with_workspace(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let ([packed, indices], [output]) = (inputs, outputs) else {
            return Err(invalid(
                "expected packed data and indices inputs and one output",
            ));
        };
        let layout = dequantize_packed_gather::layout(
            &self.metadata,
            packed.dtype,
            packed.shape,
            indices.dtype,
            indices.shape,
            output.dtype,
            output.shape,
        )
        .map_err(invalid)?;
        if packed.device.device_type != DeviceType::Cpu
            || indices.device.device_type != DeviceType::Cpu
            || output.device.device_type != DeviceType::Cpu
        {
            return Err(invalid("CPU kernel requires host input and output buffers"));
        }
        packed.validate()?;
        output.validate()?;
        if !packed.is_contiguous() || !output.is_contiguous() {
            return Err(invalid(
                "packed input and output must use contiguous storage",
            ));
        }
        validate_host_storage::<u8>("DequantizePackedGather", "packed data", packed)?;
        match indices.dtype {
            DataType::Int64 => {
                validate_host_storage::<i64>("DequantizePackedGather", "indices", indices)?;
            }
            DataType::Int32 => {
                validate_host_storage::<i32>("DequantizePackedGather", "indices", indices)?;
            }
            _ => unreachable!("gather geometry validates index dtype"),
        }
        // Bind the whole operation before any source read or scratch write.
        let stage_output = self.overlaps(packed, output, layout.lanes)?;
        let [index_region, output_region] = self
            .scratch(layout, stage_output)?
            .bind(workspace)
            .map_err(|error| {
                invalid(format!(
                    "{error}; admit the complete gather workspace before execution"
                ))
            })?;
        let selected: &mut [MaybeUninit<usize>] = if layout.indices == 0 {
            &mut []
        } else {
            // SAFETY: complete layout binding proves aligned, disjoint capacity;
            // the executor lends exclusive Host backing for this dispatch.
            unsafe { std::slice::from_raw_parts_mut(index_region.ptr().0.cast(), layout.indices) }
        };
        let dense_indices = indices.is_contiguous();
        for (linear, selected) in selected.iter_mut().enumerate() {
            // Convert a logical row-major index without a rank-sized heap vector.
            // Host span validation above proves the final signed offset fits.
            let offset = if dense_indices {
                linear as isize
            } else {
                let mut remaining = linear;
                let mut offset = 0i128;
                for (&dim, &stride) in indices.shape.iter().zip(indices.strides).rev() {
                    offset += (remaining % dim) as i128 * i128::from(stride);
                    remaining /= dim;
                }
                offset as isize
            };
            // SAFETY: validated Host span includes this logical coordinate.
            let raw = unsafe {
                match indices.dtype {
                    DataType::Int64 => indices.data_ptr::<i64>().offset(offset).read_unaligned(),
                    DataType::Int32 => {
                        i64::from(indices.data_ptr::<i32>().offset(offset).read_unaligned())
                    }
                    _ => unreachable!("validated index dtype"),
                }
            };
            selected.write(normalize_index(raw, layout.rows)?);
        }
        if layout.lanes == 0 {
            return Ok(());
        }
        // SAFETY: every index was initialized and validated before decoding.
        let selected = unsafe {
            std::slice::from_raw_parts(selected.as_ptr().cast::<usize>(), selected.len())
        };

        let (block_width, block_bytes) = self.metadata.format().block();
        let blocks_per_row = layout.row_elements / block_width;
        let packed_row_bytes = blocks_per_row
            .checked_mul(block_bytes)
            .ok_or_else(|| invalid("packed row byte count overflows host indexing"))?;
        let element_bytes = self.metadata.dtype().byte_size();
        let output_row_bytes = layout
            .row_elements
            .checked_mul(element_bytes)
            .ok_or_else(|| invalid("decoded row byte count overflows host indexing"))?;
        // SAFETY: validated contiguous views have the exact byte lengths
        // established by Metadata and the output Gather geometry.
        let source = unsafe {
            std::slice::from_raw_parts(packed.data_ptr::<u8>(), self.metadata.packed_bytes())
        };
        // Direct writes retain the disjoint fast path. Only overlapping packed/Y
        // bindings stage output. Every byte is written once without zero-fill.
        // SAFETY: checked address ranges prove direct Y is disjoint from packed;
        // otherwise the executor lends disjoint scratch backing.
        let destination = unsafe {
            std::slice::from_raw_parts_mut(
                if stage_output {
                    output_region.ptr().0.cast::<MaybeUninit<u8>>()
                } else {
                    output.data_ptr_mut::<MaybeUninit<u8>>()
                },
                layout.lanes * element_bytes,
            )
        };
        let decode = decoder(self.metadata.format());
        let mut block = [0.0f32; 256];
        for (output_row, &source_row) in selected.iter().enumerate() {
            let source_start = source_row
                .checked_mul(packed_row_bytes)
                .ok_or_else(|| invalid("packed source row offset overflows host indexing"))?;
            let output_start = output_row
                .checked_mul(output_row_bytes)
                .ok_or_else(|| invalid("output row offset overflows host indexing"))?;
            let row = &source[source_start..source_start + packed_row_bytes];
            let output = &mut destination[output_start..output_start + output_row_bytes];
            for (packed_block, decoded_block) in row
                .chunks_exact(block_bytes)
                .zip(output.chunks_exact_mut(block_width * element_bytes))
            {
                let values = &mut block[..block_width];
                decode(packed_block, values);
                write_values(self.metadata.dtype(), values, decoded_block);
            }
        }
        // All source reads have finished. Publish through raw copying, so even
        // exact or shifted input/output aliases never create overlapping slices.
        // SAFETY: decoding initialized the entire admitted byte region; output
        // geometry is validated and the executor keeps scratch disjoint from Y.
        if stage_output {
            unsafe {
                std::ptr::copy_nonoverlapping(
                    destination.as_ptr().cast::<u8>(),
                    output.data_ptr_mut::<u8>(),
                    destination.len(),
                );
            }
        }
        Ok(())
    }

    fn supports_strided_input(&self, input: usize) -> bool {
        input == 1
    }
}

fn write_values(dtype: DataType, values: &[f32], output: &mut [MaybeUninit<u8>]) {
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
