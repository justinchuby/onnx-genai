//! GPU decoding of selected packed rows without a decoded weight table.

use std::{
    collections::HashMap,
    ffi::{c_char, c_void},
    ptr::NonNull,
    sync::atomic::{AtomicUsize, Ordering},
    sync::{Arc, Mutex},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, RUNTIME_DOMAIN, Shape,
    dequantize_packed::Metadata,
    dequantize_packed_gather::{self, Layout},
};

use super::{
    Backend, DeviceGraph, diagnostic, packed_codecs,
    word_buffer::{WordInput, with_word_output},
};

pub(super) type Compile = unsafe extern "C" fn(*const i32, *mut c_char, usize) -> *mut c_void;

const ROWS_PER_DISPATCH: usize = 8;
const MAX_ELEMENTS: usize = (i32::MAX - 3) as usize;
static PACKED_GATHER_RUNS: AtomicUsize = AtomicUsize::new(0);

/// Number of successfully executed packed row-gather operations.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_drift_packed_gather_runs() -> usize {
    PACKED_GATHER_RUNS.load(Ordering::Relaxed)
}

fn fail(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift DequantizePackedGather: {detail}"))
}

pub(super) fn matches(node: &Node) -> bool {
    node.domain == RUNTIME_DOMAIN
        && node.op_type == dequantize_packed_gather::OP
        && node.version == Some(1)
}

pub(super) fn accepts_rewrite(node: &Node) -> bool {
    matches(node) && metadata(node).is_ok()
}

fn metadata(node: &Node) -> Result<Metadata> {
    let metadata = Metadata::from_node(node).map_err(fail)?;
    let (_, row_elements) = dequantize_packed_gather::row_geometry(&metadata).map_err(fail)?;
    let (block, bytes) = metadata.format().block();
    if !packed_codecs::supports_format(metadata.format())
        || !matches!(
            metadata.dtype(),
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        )
        || row_elements > MAX_ELEMENTS
        || row_elements
            .checked_div(block)
            .and_then(|blocks| blocks.checked_mul(bytes))
            .is_none_or(|row_bytes| row_bytes > MAX_ELEMENTS)
        || metadata.packed_bytes() > isize::MAX as usize
    {
        return Err(fail(
            "use a supported GGUF format and output dtype with addressable complete rows",
        ));
    }
    Ok(metadata)
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let metadata = metadata(node)?;
    if !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || shapes.len() != 2
        || shapes[0].len() != 1
        || dtypes.len() != 2
        || dtypes[0] != DataType::Uint8
        || !matches!(dtypes[1], DataType::Int32 | DataType::Int64)
    {
        return Err(fail(
            "bind a rank-1 UINT8 packed tensor, INT32 or INT64 indices, and one output",
        ));
    }
    metadata.validate_input_dtype(dtypes[0]).map_err(fail)?;
    Ok(())
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(PackedGather {
        metadata: metadata(node)?,
        backend,
        graphs: Mutex::new(HashMap::new()),
    }))
}

struct PackedGather {
    metadata: Metadata,
    backend: Arc<Backend>,
    graphs: Mutex<HashMap<usize, DeviceGraph>>,
}

fn selected_rows(indices: &TensorView, layout: Layout) -> Result<Vec<usize>> {
    let count = indices.validate()?;
    let bytes = indices
        .checked_byte_size()
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| fail("indices exceed addressable host storage; reduce their shape"))?;
    if count != layout.indices || !indices.is_contiguous() || !indices.device.is_host_accessible() {
        return Err(fail("bind contiguous host-accessible indices"));
    }
    let raw = if bytes == 0 {
        &[][..]
    } else {
        // SAFETY: the validated, contiguous host view covers all index bytes.
        unsafe { std::slice::from_raw_parts(indices.data_ptr::<u8>(), bytes) }
    };
    let mut selected = Vec::new();
    selected
        .try_reserve_exact(count)
        .map_err(|error| fail(format!("cannot allocate selected-row indices: {error}")))?;
    for (position, word) in raw.chunks_exact(indices.dtype.byte_size()).enumerate() {
        let value = match indices.dtype {
            DataType::Int32 => i64::from(i32::from_ne_bytes(word.try_into().expect("INT32"))),
            DataType::Int64 => i64::from_ne_bytes(word.try_into().expect("INT64")),
            _ => return Err(fail("indices must be INT32 or INT64")),
        };
        let normalized = if value < 0 {
            i128::from(value) + layout.rows as i128
        } else {
            i128::from(value)
        };
        if normalized < 0 || normalized >= layout.rows as i128 {
            return Err(fail(format!(
                "indices[{position}] is {value}, outside [-{}, {}); bind an in-range row",
                layout.rows, layout.rows
            )));
        }
        selected.push(normalized as usize);
    }
    Ok(selected)
}

impl Kernel for PackedGather {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([packed, indices], [output]) = (inputs, outputs) else {
            return Err(fail("bind packed data, indices, and one output"));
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
        .map_err(fail)?;
        packed.validate()?;
        output.validate()?;
        if packed.is_absent()
            || indices.is_absent()
            || output.is_absent()
            || !packed.is_contiguous()
            || !packed.device.is_host_accessible()
            || !output.is_contiguous()
            || !output.device.is_host_accessible()
        {
            return Err(fail(
                "bind contiguous host-accessible packed data and output",
            ));
        }
        let selected = selected_rows(indices, layout)?;
        if layout.lanes == 0 {
            return Ok(());
        }
        let packed_start = packed.data_ptr::<u8>() as usize;
        let packed_end = packed_start
            .checked_add(self.metadata.packed_bytes())
            .ok_or_else(|| fail("packed input address overflows; bind valid storage"))?;
        let output_start = output.data_ptr_mut::<u8>() as usize;
        let output_end = output_start
            .checked_add(output.byte_size())
            .ok_or_else(|| fail("output address overflows; bind valid storage"))?;
        if packed_start < output_end && output_start < packed_end {
            return Err(fail(
                "output overlaps packed weights; bind separate output storage",
            ));
        }
        let (block, block_bytes) = self.metadata.format().block();
        let row_bytes = layout.row_elements / block * block_bytes;
        let output_row_bytes = layout.row_elements * output.dtype.byte_size();
        let storage = match output.dtype {
            DataType::Float32 => 0,
            DataType::Float16 => 1,
            DataType::BFloat16 => 2,
            _ => return Err(fail("use FLOAT, FLOAT16, or BFLOAT16 output")),
        };
        let mut graphs = self
            .graphs
            .lock()
            .map_err(|_| fail("GPU graph cache is poisoned; recreate the Session"))?;
        for (batch, rows) in selected.chunks(ROWS_PER_DISPATCH).enumerate() {
            if rows.len() * layout.row_elements > MAX_ELEMENTS {
                return Err(fail("selected rows exceed GPU indexing limits"));
            }
            let mut error = [0; 1024];
            if !graphs.contains_key(&rows.len()) {
                let geometry = [
                    rows.len() as i32,
                    layout.row_elements as i32,
                    self.metadata.format() as i32,
                    block as i32,
                    block_bytes as i32,
                    storage,
                ];
                // SAFETY: the native compiler reads six initialized geometry values.
                let handle = unsafe {
                    (self.backend.compile_packed_gather)(
                        geometry.as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                let handle = NonNull::new(handle)
                    .ok_or_else(|| diagnostic("compile DequantizePackedGather", &error))?;
                graphs.insert(
                    rows.len(),
                    DeviceGraph {
                        handle,
                        backend: Arc::clone(&self.backend),
                    },
                );
            }
            let graph = graphs
                .get(&rows.len())
                .expect("the selected-row graph was just compiled");
            let sources: Vec<_> = rows
                .iter()
                .map(|&row| {
                    // SAFETY: row bounds and packed metadata establish each complete row.
                    let bytes = unsafe {
                        std::slice::from_raw_parts(
                            packed.data_ptr::<u8>().add(row * row_bytes),
                            row_bytes,
                        )
                    };
                    WordInput::new(bytes)
                })
                .collect();
            let pointers: Vec<*const c_void> = sources
                .iter()
                .map(|source| source.as_ptr().cast())
                .collect();
            let output_offset = batch * ROWS_PER_DISPATCH * output_row_bytes;
            let output_bytes = rows.len() * output_row_bytes;
            // SAFETY: each batch writes a disjoint, validated range and completes synchronously.
            unsafe {
                with_word_output(
                    output.data_ptr_mut::<u8>().add(output_offset),
                    output_bytes,
                    |destination| {
                        let code = (graph.backend.run)(
                            graph.handle.as_ptr(),
                            pointers.as_ptr(),
                            [destination.cast()].as_ptr(),
                            error.as_mut_ptr(),
                            error.len(),
                        );
                        if code != 0 {
                            return Err(diagnostic("execute DequantizePackedGather", &error));
                        }
                        Ok(())
                    },
                )?;
            }
        }
        PACKED_GATHER_RUNS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}
