#[path = "packed_codecs/iq.rs"]
pub(crate) mod iq;

use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, RUNTIME_DOMAIN, Shape,
    dequantize_packed::{self, Format, Metadata},
    dequantize_packed_gather, dequantize_packed_gather as packed_gather,
};

use super::{
    Backend, DeviceGraph, checked_dims, diagnostic,
    region::builder::{Builder, ReductionPrimitive, WordFormat, word_grid},
    word_buffer::{WordInput, with_word_output},
};

pub(super) fn is_dequantize(node: &Node, opset: u64) -> bool {
    node.is_default_domain() && opset >= 29 && node.op_type == "DequantizePacked"
}

pub(super) fn supports_format(format: Format) -> bool {
    iq::needs_grid(format)
        || matches!(
            format,
            Format::Q4_0
                | Format::Q4_1
                | Format::Q5_0
                | Format::Q5_1
                | Format::Q8_0
                | Format::Q8_1
                | Format::Q2K
                | Format::Q3K
                | Format::Q4K
                | Format::Q5K
                | Format::Q6K
                | Format::Q8K
                | Format::Iq4Nl
                | Format::Iq4Xs
                | Format::Tq1_0
                | Format::Tq2_0
                | Format::Mxfp4
                | Format::Nvfp4
                | Format::Q1_0
                | Format::Q2_0
                | Format::F8E4M3
        )
}

fn dequantize_geometry(metadata: &Metadata, elements: usize) -> Option<[i32; 5]> {
    if !supports_format(metadata.format()) {
        return None;
    }
    let output = match metadata.dtype() {
        DataType::Float32 => 0,
        DataType::Float16 => 1,
        DataType::BFloat16 => 2,
        _ => return None,
    };
    let (block, bytes) = metadata.format().block();
    let packed_bytes = elements.checked_div(block)?.checked_mul(bytes)?;
    checked_dims(&[elements.max(1)])?;
    checked_dims(&[packed_bytes.max(1)])?;
    Some([
        elements as i32,
        metadata.format() as i32,
        block as i32,
        bytes as i32,
        output,
    ])
}

pub(super) fn dequantize_admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> bool {
    dequantize_packed::validate_claim(node, shapes, dtypes).is_ok()
        && Metadata::from_node(node)
            .ok()
            .is_some_and(|metadata| dequantize_geometry(&metadata, metadata.elements()).is_some())
}

pub(super) fn dequantize_retains(node: &Node, dtypes: &[DataType]) -> bool {
    let [dtype] = dtypes else {
        return false;
    };
    Metadata::from_node(node).is_ok_and(|metadata| {
        metadata.validate_input_dtype(*dtype).is_ok()
            && dequantize_geometry(&metadata, metadata.elements()).is_some()
    })
}

pub(super) fn prepare_dequantize(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    let metadata = Metadata::from_node(node).map_err(EpError::KernelFailed)?;
    let geometry = dequantize_geometry(&metadata, metadata.elements()).ok_or_else(|| {
        EpError::KernelFailed("ML Drift DequantizePacked codec is unavailable".into())
    })?;
    Ok(Box::new(Dequantize {
        metadata,
        geometry,
        backend,
        graph: Mutex::new(None),
    }))
}

struct Dequantize {
    metadata: Metadata,
    geometry: [i32; 5],
    backend: Arc<Backend>,
    graph: Mutex<Option<([i32; 5], DeviceGraph)>>,
}

impl Kernel for Dequantize {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(
                "ML Drift DequantizePacked needs matching contiguous host bindings".into(),
            )
        };
        let ([input], [output]) = (inputs, outputs) else {
            return Err(invalid());
        };
        self.metadata
            .validate_input(input.dtype, input.shape)
            .map_err(EpError::KernelFailed)?;
        self.metadata
            .validate_output(output.dtype, output.shape)
            .map_err(EpError::KernelFailed)?;
        if input.is_absent()
            || output.is_absent()
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(invalid());
        }
        input.validate()?;
        output.validate()?;
        if self.metadata.elements() == 0 {
            return Ok(());
        }
        // SAFETY: the validated contiguous host input covers the complete packed payload.
        let source =
            unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) };
        run_decode(&self.backend, &self.graph, self.geometry, source, output)
    }
}

fn run_decode(
    backend: &Arc<Backend>,
    cache: &Mutex<Option<([i32; 5], DeviceGraph)>>,
    geometry: [i32; 5],
    source: &[u8],
    output: &mut TensorMut<'_>,
) -> Result<()> {
    let mut cache = cache
        .lock()
        .map_err(|_| EpError::KernelFailed("ML Drift packed decode cache is poisoned".into()))?;
    if cache.as_ref().is_none_or(|(cached, _)| *cached != geometry) {
        let [count, format, block, bytes, storage] = geometry;
        let mut builder = Builder::new(&backend.builder_api)?;
        let input = builder.word_input([1, 1, 1, (count / block * bytes + 3) / 4])?;
        let grid = word_grid(count as usize);
        let source = flat_program(grid, &[DECODE_START, &decode_program(format), DECODE_END])
            .replace("args.block", &block.to_string())
            .replace("args.bytes", &bytes.to_string());
        let mut inputs = vec![(c"src", input)];
        if Format::ALL
            .iter()
            .copied()
            .any(|codec| codec as i32 == format && iq::needs_grid(codec))
        {
            inputs.push((c"iq_table", iq::bind(&mut builder)?));
        }
        let result = builder.named_shader_grid(inputs, [1, 1, 1, count], Some(grid), &source)?;
        let packed = match storage {
            1 => Some(WordFormat::Float16),
            2 => Some(WordFormat::BFloat16),
            _ => None,
        };
        let handle = builder.finish_flat_float(result, count, packed)?;
        *cache = Some((
            geometry,
            DeviceGraph {
                handle,
                backend: Arc::clone(backend),
            },
        ));
    }
    let (_, graph) = cache.as_ref().ok_or_else(|| {
        EpError::KernelFailed("ML Drift packed decode graph is unavailable".into())
    })?;
    let source = WordInput::new(source);
    let mut error = [0; 1024];
    // SAFETY: callers provide the validated exclusive contiguous output and
    // a separate compressed source which outlives the synchronous call.
    unsafe {
        with_word_output(
            output.data_ptr_mut::<u8>(),
            output.byte_size(),
            |destination| {
                let code =
                    graph
                        .handle
                        .run(&[source.as_ptr().cast()], &[destination.cast()], &mut error);
                if code == 0 {
                    Ok(())
                } else {
                    Err(diagnostic("execute packed decode", &error))
                }
            },
        )
    }
}

pub(super) fn is_dequantize_gather(node: &Node, opset: u64) -> bool {
    node.domain() == onnx_runtime_ir::RUNTIME_DOMAIN
        && node.op_type == packed_gather::OP
        && node
            .attr("batch_dims")
            .and_then(onnx_runtime_ir::Attribute::as_int)
            .unwrap_or(0)
            == 0
        && Metadata::from_node(node).is_ok_and(|metadata| !iq::needs_grid(metadata.format()))
        && opset == 1
        && matches!(node.inputs(), [Some(_), Some(_)])
        && matches!(node.outputs(), [Some(_)])
}

pub(super) fn dequantize_gather_admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> bool {
    let ([packed, _], [dtype, DataType::Int32 | DataType::Int64]) = (shapes, dtypes) else {
        return false;
    };
    Metadata::from_node(node).is_ok_and(|metadata| {
        matches!(packed.as_slice(), [length] if length.as_static().is_none_or(|n| n == metadata.packed_bytes()))
            && metadata.validate_input_dtype(*dtype).is_ok()
            && packed_gather::row_geometry(&metadata).is_ok_and(|(_, elements)| {
                dequantize_geometry(&metadata, elements).is_some()
            })
    })
}

pub(super) fn dequantize_gather_retains(node: &Node, dtypes: &[DataType]) -> bool {
    let [dtype, DataType::Int32 | DataType::Int64] = dtypes else {
        return false;
    };
    Metadata::from_node(node).is_ok_and(|metadata| {
        metadata.validate_input_dtype(*dtype).is_ok()
            && packed_gather::row_geometry(&metadata)
                .is_ok_and(|(_, elements)| dequantize_geometry(&metadata, elements).is_some())
    })
}

/// Keep every chunk on a complete quantized row and a 16-byte tensor slice.
pub(crate) fn packed_row_chunks(node: &Node, limit: usize) -> Result<(usize, Vec<usize>)> {
    let fail = |message: String| EpError::KernelFailed(format!("packed row gather: {message}"));
    let metadata = Metadata::from_node(node).map_err(fail)?;
    let (rows, elements) = packed_gather::row_geometry(&metadata).map_err(fail)?;
    let (block, bytes) = metadata.format().block();
    let row_bytes = elements / block * bytes;
    if row_bytes == 0 || rows == 0 || !metadata.packed_bytes().is_multiple_of(4) {
        return Err(fail(
            "requires positive rows and a word-aligned packed table".into(),
        ));
    }
    if metadata.packed_bytes() <= limit {
        return Ok((rows, vec![metadata.packed_bytes()]));
    }
    let alignment_rows = 16 / (1 << row_bytes.trailing_zeros().min(4));
    let chunk_rows = limit / row_bytes / alignment_rows * alignment_rows;
    if chunk_rows == 0 {
        return Err(fail(format!(
            "row size {row_bytes} exceeds the aligned GPU chunk limit {limit}"
        )));
    }
    let chunks = (0..rows)
        .step_by(chunk_rows)
        .map(|start| (rows - start).min(chunk_rows) * row_bytes)
        .collect();
    Ok((chunk_rows, chunks))
}

pub(crate) const PACKED_ROW_CHUNK_LIMIT: usize = (i32::MAX - 3) as usize;

/// Decode only the selected rows of a compressed table in the enclosing graph.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_gather(
    builder: &mut crate::drift::builder::Builder,
    node: &Node,
    packed: &[crate::drift::builder::Value],
    indices: &crate::drift::builder::Value,
    chunk_limit: usize,
    first_row: Option<usize>,
    compact_identities: Option<&crate::drift::builder::Value>,
    facts: &[onnx_runtime_ep_api::TensorMetadata<'_>; 2],
    output_dtype: DataType,
    output_shape: &[usize],
    output: crate::drift::builder::Tensor,
) -> Result<(crate::drift::builder::Value, crate::drift::builder::Value)> {
    use crate::drift::builder::{Reduction, Scalar, Tensor};
    let fail = |message: String| EpError::KernelFailed(format!("packed row gather: {message}"));
    let metadata = Metadata::from_node(node).map_err(fail)?;
    let [bank, routes] = facts;
    let layout = packed_gather::layout(
        &metadata,
        0,
        bank.dtype,
        bank.shape,
        routes.dtype,
        routes.shape,
        output_dtype,
        output_shape,
    )
    .map_err(fail)?;
    let [count, format, block, bytes, storage] = dequantize_geometry(&metadata, layout.lanes)
        .ok_or_else(|| {
            fail("output exceeds Metal decode geometry or uses an unsupported codec".into())
        })?;
    let row_bytes = layout.row_elements / block as usize * bytes as usize;
    let (chunk_rows, chunk_bytes) = if let (Some(_), [window]) = (compact_identities, packed) {
        (layout.indices, vec![window.shape()[3] as usize * 4])
    } else if let (Some(_), [window]) = (first_row, packed) {
        let bytes = window.shape()[3] as usize * 4;
        (bytes / row_bytes, vec![bytes])
    } else {
        packed_row_chunks(node, chunk_limit)?
    };
    let window_check = if compact_identities.is_some() {
        format!(
            "int requested = index / {}; int4 ids = args.row_ids.Read(0, 0, requested / 4); if (row != ids[requested % 4]) {{ failed[lane] = 1.0f; continue; }} row = requested;",
            layout.row_elements
        )
    } else {
        first_row.map_or_else(String::new, |first_row| {
        format!(
            "row -= {first_row}; if (row < 0 || row >= {chunk_rows}) {{ failed[lane] = 1.0f; continue; }}"
        )
    })
    };
    if packed.len() != chunk_bytes.len() {
        return Err(fail(
            "compiled packed row chunks disagree with the bank layout".into(),
        ));
    }
    let index_words = if routes.dtype == DataType::Int64 {
        2
    } else {
        1
    };
    if storage != 0
        || count == 0
        || count > i32::MAX - 3
        || layout.rows > i32::MAX as usize
        || layout.indices > (i32::MAX - 3) as usize / index_words
    {
        return Err(fail(
            "requires nonempty FP32 output and word-aligned signed Metal buffer extents".into(),
        ));
    }
    let packed = packed
        .iter()
        .zip(chunk_bytes)
        .map(|(value, bytes)| builder.reshape(value, [1, 1, 1, (bytes / 4) as i32]))
        .collect::<Result<Vec<_>>>()?;
    let indices = builder.reshape(indices, [1, 1, 1, (layout.indices * index_words) as i32])?;
    let rows = layout.rows;
    let row_elements = layout.row_elements;
    let grid = word_grid(count as usize);
    let gather = format!(
        r#"
  float4 result = ucl::Init<float4>(0.0f);
  float4 failed = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int index = slice * 4 + lane;
    if (index >= {count}) break;
    int word = (index / {row_elements}) * {index_words};
    int4 packed_index = args.indices.Read(0, 0, word / 4);
    int row = packed_index[word % 4];
    bool valid = row >= -{rows} && row < {rows};
    if ({index_words} == 2) valid = valid && packed_index[(word + 1) % 4] == (row < 0 ? -1 : 0);
    if (!valid) {{
      failed[lane] = 1.0f;
      continue;
    }}
    if (row < 0) row += {rows};
    {window_check}
    int column = index % {row_elements};
    int i = column % {block};
    int bank = row / {chunk_rows};
    int base = (row % {chunk_rows}) * {row_bytes} + (column / {block}) * {bytes};
"#
    );
    let names = (0..packed.len())
        .map(|slot| std::ffi::CString::new(format!("bank{slot}")).expect("ASCII port name"))
        .collect::<Vec<_>>();
    let decode = decode_program(format);
    let mut selected = String::new();
    for (slot, name) in names.iter().enumerate() {
        use std::fmt::Write;
        writeln!(selected, "if (bank == {slot}) {{").unwrap();
        selected
            .push_str(&decode.replace("args.src.", &format!("args.{}.", name.to_string_lossy())));
        selected.push_str("} else ");
    }
    selected.push_str("{}\n");
    let mut ports = names
        .iter()
        .zip(&packed)
        .map(|(name, value)| (name.as_c_str(), value))
        .collect::<Vec<_>>();
    ports.push((c"indices", &indices));
    if let Some(ids) = compact_identities {
        ports.push((c"row_ids", ids));
    }
    let source = flat_program(
        grid,
        &[
            &gather,
            &selected,
            r#"
  }
  args.output.Write(result, 0, 0, slice);
  args.failed.Write(failed, 0, 0, slice);
}
"#,
        ],
    );
    let flat = Tensor::new([1, 1, 1, count], Scalar::F32)?;
    // SAFETY: the checked route addresses a complete compressed row and the
    // codec reads only its blocks. Each thread writes one slice within both outputs.
    let values = unsafe {
        builder.shader(
            &source,
            &ports,
            &[(c"output", flat), (c"failed", flat)],
            Some(grid.map(|n| n as u32)),
            None,
        )
    }?;
    Ok((
        builder.reshape(&values[0], output.shape())?,
        builder.reduce(Reduction::Max, &values[1], 1 << 3)?,
    ))
}

pub(super) fn prepare_dequantize_gather(
    node: &Node,
    backend: Arc<Backend>,
) -> Result<Box<dyn Kernel>> {
    let metadata = Metadata::from_node(node).map_err(EpError::KernelFailed)?;
    Ok(Box::new(DequantizeGather {
        metadata,
        backend,
        graph: Mutex::new(None),
    }))
}

struct DequantizeGather {
    metadata: Metadata,
    backend: Arc<Backend>,
    graph: Mutex<Option<([i32; 5], DeviceGraph)>>,
}

impl Kernel for DequantizeGather {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let fail = |message: String| {
            EpError::KernelFailed(format!("ML Drift DequantizePackedGather: {message}"))
        };
        let ([packed, indices], [output]) = (inputs, outputs) else {
            return Err(fail(
                "expected compressed rows, indices, and one output".into(),
            ));
        };
        for input in inputs {
            if input.is_absent() || !input.is_contiguous() || !input.device.is_host_accessible() {
                return Err(fail("bind contiguous host inputs".into()));
            }
            input.validate()?;
        }
        if output.is_absent() || !output.is_contiguous() || !output.device.is_host_accessible() {
            return Err(fail("bind a contiguous host output".into()));
        }
        output.validate()?;
        let layout = packed_gather::layout(
            &self.metadata,
            0,
            packed.dtype,
            packed.shape,
            indices.dtype,
            indices.shape,
            output.dtype,
            output.shape,
        )
        .map_err(fail)?;
        let geometry = dequantize_geometry(&self.metadata, layout.lanes).ok_or_else(|| {
            fail(format!(
                "selected output {:?} exceeds GPU decode capacity",
                output.shape
            ))
        })?;
        let rows = i64::try_from(layout.rows)
            .map_err(|_| fail("packed row count exceeds signed indices".into()))?;
        let (block, bytes) = self.metadata.format().block();
        let row_bytes = layout.row_elements / block * bytes;
        let mut staged = Vec::with_capacity(layout.indices * row_bytes);
        for position in 0..layout.indices {
            // SAFETY: dense validated index input covers this logical index.
            let row = unsafe {
                if indices.dtype == DataType::Int64 {
                    indices.data_ptr::<i64>().add(position).read_unaligned()
                } else {
                    i64::from(indices.data_ptr::<i32>().add(position).read_unaligned())
                }
            };
            if !(-rows..rows).contains(&row) {
                return Err(fail(format!(
                    "row index {row} at position {position} is outside [{}, {rows})",
                    -rows
                )));
            }
            let row = if row < 0 { row + rows } else { row } as usize;
            if row_bytes != 0 {
                // SAFETY: metadata validates the complete compressed table, and
                // the normalized index addresses a full row within that table.
                let data = unsafe {
                    std::slice::from_raw_parts(
                        packed.data_ptr::<u8>().add(row * row_bytes),
                        row_bytes,
                    )
                };
                staged.extend_from_slice(data);
            }
        }
        if layout.lanes == 0 {
            return Ok(());
        }
        run_decode(&self.backend, &self.graph, geometry, &staged, output)
    }
}

pub(super) fn is_gather(node: &Node, opset: u64) -> bool {
    node.domain() == RUNTIME_DOMAIN && node.op_type == dequantize_packed_gather::OP && opset == 1
}

pub(super) fn gather_admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> bool {
    let Ok(metadata) = Metadata::from_node(node) else {
        return false;
    };
    let Ok(batch_dims) = dequantize_packed_gather::batch_dims(node, &metadata) else {
        return false;
    };
    matches!(node.inputs(), [Some(_), Some(_)])
        && matches!(node.outputs(), [Some(_)])
        && matches!(dtypes, [DataType::Uint8, DataType::Int32 | DataType::Int64])
        && matches!(shapes, [packed, indices] if packed.len() == 1 && indices.len() == batch_dims + 1
            && packed[0].as_static().is_none_or(|bytes| bytes == metadata.packed_bytes())
            && indices[..batch_dims].iter().zip(metadata.shape()).all(|(dim, &n)| dim.as_static().is_none_or(|v| v == n)))
        && metadata.shape().len() == batch_dims + 2
        && dequantize_packed_gather::geometry(&metadata, batch_dims).is_ok()
        && dequantize_geometry(&metadata, metadata.elements()).is_some()
}

pub(super) fn prepare_gather(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    let metadata = Metadata::from_node(node).map_err(EpError::KernelFailed)?;
    let geometry = dequantize_geometry(&metadata, metadata.elements()).ok_or_else(|| {
        EpError::KernelFailed("ML Drift packed row gather requires a supported GGUF codec".into())
    })?;
    let batch_dims =
        dequantize_packed_gather::batch_dims(node, &metadata).map_err(EpError::KernelFailed)?;
    Ok(Box::new(PackedGather {
        metadata,
        batch_dims,
        geometry,
        backend,
        graph: Mutex::new(None),
    }))
}

struct PackedGather {
    metadata: Metadata,
    batch_dims: usize,
    geometry: [i32; 5],
    backend: Arc<Backend>,
    graph: Mutex<Option<(usize, DeviceGraph)>>,
}

impl Kernel for PackedGather {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid =
            |detail: &str| EpError::KernelFailed(format!("ML Drift packed row gather: {detail}"));
        let ([packed, indices], [output]) = (inputs, outputs) else {
            return Err(invalid("bind packed weights, indices, and one output"));
        };
        let layout = dequantize_packed_gather::layout(
            &self.metadata,
            self.batch_dims,
            packed.dtype,
            packed.shape,
            indices.dtype,
            indices.shape,
            output.dtype,
            output.shape,
        )
        .map_err(|detail| invalid(&detail))?;
        packed.validate()?;
        indices.validate()?;
        output.validate()?;
        if !packed.device.is_host_accessible()
            || !indices.device.is_host_accessible()
            || !output.device.is_host_accessible()
            || !packed.is_contiguous()
            || !indices.is_contiguous()
            || !output.is_contiguous()
        {
            return Err(invalid("bind contiguous host tensors"));
        }
        let rows = i32::try_from(layout.rows).map_err(|_| invalid("use fewer than 2^31 rows"))?;
        let mut selected = super::gather::normalize_indices(indices, rows)?;
        if layout.lanes == 0 {
            return Ok(());
        }
        for (index, row) in selected.iter_mut().enumerate() {
            let batch = index / layout.selections_per_batch;
            *row += batch as i32 * rows;
        }
        checked_dims(&[layout.lanes]).ok_or_else(|| invalid("reduce the output element count"))?;
        let mut cache = self
            .graph
            .lock()
            .map_err(|_| invalid("graph cache lock failed"))?;
        if cache
            .as_ref()
            .is_none_or(|(count, _)| *count != layout.lanes)
        {
            let [elements, format, block, bytes, storage] = self.geometry;
            let count = layout.lanes as i32;
            let mut builder = Builder::new(&self.backend.builder_api)?;
            let bank = builder.word_input([1, 1, 1, (elements / block * bytes + 3) / 4])?;
            let indices = builder.word_input([1, 1, 1, layout.indices as i32])?;
            let grid = word_grid(layout.lanes);
            let source = flat_program(
                grid,
                &[GATHER_DECODE_START, &decode_program(format), DECODE_END],
            )
            .replace("args.width", &layout.row_elements.to_string())
            .replace("args.block", &block.to_string())
            .replace("args.bytes", &bytes.to_string());
            let mut inputs = vec![(c"src", bank), (c"indices", indices)];
            if iq::needs_grid(self.metadata.format()) {
                inputs.push((c"iq_table", iq::bind(&mut builder)?));
            }
            let result =
                builder.named_shader_grid(inputs, [1, 1, 1, count], Some(grid), &source)?;
            let packed = match storage {
                1 => Some(WordFormat::Float16),
                2 => Some(WordFormat::BFloat16),
                _ => None,
            };
            let handle = builder.finish_flat_float(result, count, packed)?;
            *cache = Some((
                layout.lanes,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = cache
            .as_ref()
            .expect("gather graph cached before execution");
        // Validated contiguous host bindings span the complete payload and output.
        // Both input buffers remain live through the synchronous graph call.
        let bank = WordInput::new(unsafe {
            std::slice::from_raw_parts(packed.data_ptr::<u8>(), packed.byte_size())
        });
        let mut error = [0; 1024];
        unsafe {
            with_word_output(
                output.data_ptr_mut::<u8>(),
                output.byte_size(),
                |destination| {
                    let status = graph.handle.run(
                        &[bank.as_ptr().cast(), selected.as_ptr().cast()],
                        &[destination.cast()],
                        &mut error,
                    );
                    if status == 0 {
                        Ok(())
                    } else {
                        Err(diagnostic("execute packed row gather", &error))
                    }
                },
            )
        }
    }
}

const GATHER_DECODE_START: &str = r#"
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.output.Channels()) continue;
    int request = index / args.width;
    int row = args.indices.Read(0, 0, request / 4)[request % 4];
    int element = row * args.width + index % args.width;
    int i = element % args.block;
    int base = (element / args.block) * args.bytes;
"#;

use onnx_runtime_ir::packed_routed::{Op, Packing};

pub(super) fn is_packing(node: &Node, opset: u64) -> bool {
    node.is_default_domain() && opset >= 29 && matches!(node.op_type.as_str(), "Pack" | "Unpack")
}

pub(super) fn packing_admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> bool {
    let Ok(op) = Op::from_node(node) else {
        return false;
    };
    let (packing, unpack) = match op {
        Op::Pack(packing, _) => (packing, false),
        Op::Unpack(packing) => (packing, true),
        _ => return false,
    };
    let inputs_match = if unpack {
        matches!(node.inputs(), [Some(_), Some(_)])
            && matches!(shapes, [_, count] if count.is_empty())
    } else {
        matches!(node.inputs(), [Some(_)])
    };
    inputs_match
        && matches!(node.outputs(), [Some(_)])
        && shapes
            .first()
            .is_some_and(|shape| packing.axis(shape.len()).is_ok())
        && op.validate_dtypes(dtypes).is_ok()
}

pub(super) fn prepare_packing(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    let op = Op::from_node(node).map_err(EpError::KernelFailed)?;
    Ok(Box::new(PackingKernel {
        op,
        backend,
        graph: Mutex::new(None),
    }))
}

type PackingGeometry = [i32; 11];

struct PackingKernel {
    op: Op,
    backend: Arc<Backend>,
    graph: Mutex<Option<(PackingGeometry, DeviceGraph)>>,
}

fn packing_geometry(
    packing: Packing,
    input: &[usize],
    output: &[usize],
    unpack: bool,
    word_bits: usize,
) -> Option<PackingGeometry> {
    let axis = packing.axis(input.len()).ok()?;
    let (codes, words) = if unpack {
        (output, input)
    } else {
        (input, output)
    };
    let count = *codes.get(axis)?;
    let packed = packing.words(count, word_bits).ok()?;
    let mut expected = codes.to_vec();
    expected[axis] = packed;
    if expected != words {
        return None;
    }
    let product = |dims: &[usize]| dims.iter().try_fold(1usize, |a, b| a.checked_mul(*b));
    let outer = product(&codes[..axis])?;
    let inner = product(&codes[axis + 1..])?;
    if outer == 0 || inner == 0 || count == 0 {
        return Some([0; 11]);
    }
    checked_dims(&[outer, inner, count.div_ceil(packing.group), 4])?;
    checked_dims(&[outer, inner, count])?;
    checked_dims(&[outer, inner, packed])?;
    let stream_bits = count.div_ceil(packing.group).checked_mul(packing.bits)?;
    if stream_bits > (i32::MAX - 32) as usize {
        return None;
    }
    Some([
        outer as i32,
        inner as i32,
        count as i32,
        packed as i32,
        word_bits as i32,
        packing.group as i32,
        packing.bits as i32,
        packing.radix as i32,
        i32::from(unpack),
        (packing.limit >> 32) as i32,
        packing.limit as i32,
    ])
}

impl Kernel for PackingKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let invalid = || {
            EpError::KernelFailed(format!(
                "ML Drift {} needs matching contiguous host bindings and a valid packed extent",
                self.op.name()
            ))
        };
        let [output] = outputs else {
            return Err(invalid());
        };
        let (input, packing, unpack, word, logical) = match (self.op, inputs) {
            (Op::Pack(packing, word), [input])
                if input.dtype == DataType::Uint8 && output.dtype == word =>
            {
                (input, packing, false, word, None)
            }
            (Op::Unpack(packing), [input, count])
                if matches!(input.dtype, DataType::Uint8 | DataType::Uint32)
                    && output.dtype == DataType::Uint8
                    && count.dtype == DataType::Int64
                    && count.shape.is_empty()
                    && count.device.is_host_accessible()
                    && !count.is_absent() =>
            {
                count.validate()?;
                // SAFETY: validation covers one readable INT64 scalar in host memory.
                let value = unsafe { count.data_ptr::<i64>().read_unaligned() };
                let value = usize::try_from(value).map_err(|_| invalid())?;
                (input, packing, true, input.dtype, Some(value))
            }
            _ => return Err(invalid()),
        };
        let axis = packing
            .axis(input.shape.len())
            .map_err(EpError::KernelFailed)?;
        if logical.is_some_and(|count| output.shape.get(axis).copied() != Some(count)) {
            return Err(invalid());
        }
        if input.is_absent()
            || output.is_absent()
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(invalid());
        }
        input.validate()?;
        output.validate()?;
        let geometry = packing_geometry(
            packing,
            input.shape,
            output.shape,
            unpack,
            word.byte_size() * 8,
        )
        .ok_or_else(invalid)?;
        if geometry[0] == 0 {
            return Ok(());
        }
        let mut error = [0; 1024];
        let mut cache = self.graph.lock().map_err(|_| invalid())?;
        if !cache.as_ref().is_some_and(|(key, _)| *key == geometry) {
            let handle = compile_packing(&self.backend, geometry)?;
            *cache = Some((
                geometry,
                DeviceGraph {
                    handle,
                    backend: Arc::clone(&self.backend),
                },
            ));
        }
        let (_, graph) = cache.as_ref().ok_or_else(invalid)?;
        // SAFETY: validation covers the input's full contiguous host byte range.
        let bytes =
            unsafe { std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size()) };
        let source = WordInput::new(bytes);
        let mut invalid_code = 0f32;
        // SAFETY: the validated output and scalar are exclusive and all bindings outlive the run.
        unsafe {
            with_word_output(
                output.data_ptr_mut::<u8>(),
                output.byte_size(),
                |destination| {
                    let code = graph.handle.run(
                        &[source.as_ptr().cast()],
                        &[destination.cast(), (&mut invalid_code as *mut f32).cast()],
                        &mut error,
                    );
                    if code != 0 {
                        return Err(diagnostic(self.op.name(), &error));
                    }
                    if invalid_code != 0.0 {
                        return Err(EpError::KernelFailed(format!(
                            "ML Drift {} encountered a code outside its radix",
                            self.op.name()
                        )));
                    }
                    Ok(())
                },
            )
        }
    }
}

fn packed_byte(position: &str) -> String {
    let word = format!("(({position}) / 4)");
    format!(
        "((ucl::Reinterpret<int, uint>(args.src.Read(0, 0, {word} / 4)[{word} % 4]) >> ucl::Convert<uint>(8 * (({position}) % 4))) & 255u)"
    )
}

fn read(code: &mut String, name: &str, offset: &str) {
    use std::fmt::Write;
    writeln!(
        code,
        "    uint {name} = {};",
        packed_byte(&format!("base + ({offset})"))
    )
    .unwrap();
}

fn half(code: &mut String, name: &str, offset: i32) {
    use std::fmt::Write;
    writeln!(code, "    float {name} = 0.0f;").unwrap();
    writeln!(
        code,
        "    uint {name}_bits = {} | ({} << 8u);",
        packed_byte(&format!("base + {offset}")),
        packed_byte(&format!("base + {}", offset + 1)),
    )
    .unwrap();
    code.push_str(
        &HALF
            .replace("BITS", &format!("{name}_bits"))
            .replace("VALUE", name),
    );
}

pub(super) fn decode_program(format: i32) -> String {
    use std::fmt::Write;
    let mut code = String::new();
    match format {
        2 | 3 | 6..=9 => {
            let affine = matches!(format, 3 | 7);
            half(&mut code, "delta", 0);
            if format >= 8 {
                read(
                    &mut code,
                    "byte",
                    if format == 8 { "2 + i" } else { "4 + i" },
                );
                code.push_str(Q8);
            } else {
                let five = format >= 6;
                let metadata = if affine { 4 } else { 2 };
                let low = metadata + if five { 4 } else { 0 };
                read(&mut code, "low", &format!("{low} + i % 16"));
                code.push_str("    uint q = (low >> ucl::Convert<uint>(4 * (i / 16))) & 15u;\n");
                if five {
                    read(&mut code, "high", &format!("{metadata} + i / 8"));
                    code.push_str("    q |= ((high >> ucl::Convert<uint>(i % 8)) & 1u) << 4u;\n");
                }
                if affine {
                    half(&mut code, "minimum", 2);
                    code.push_str("    result[lane] = delta * ucl::Convert<float>(q) + minimum;\n");
                } else {
                    let zero = if five { 16 } else { 8 };
                    writeln!(code, "    result[lane] = delta * ucl::Convert<float>(ucl::Convert<int>(q) - {zero});").unwrap();
                }
            }
        }
        10 | 11 => {
            let offset = if format == 10 { 16 } else { 32 };
            read(
                &mut code,
                "code_byte",
                &format!("{offset} + (i / 128) * 32 + i % 32"),
            );
            code.push_str(
                "    uint q = (code_byte >> ucl::Convert<uint>(2 * ((i / 32) % 4))) & 3u;\n",
            );
            if format == 10 {
                read(&mut code, "scale_byte", "i / 16");
                half(&mut code, "delta", 80);
                half(&mut code, "minimum", 82);
                code.push_str(Q2K);
            } else {
                read(&mut code, "high", "i % 32");
                read(&mut code, "scale_low", "96 + (i / 16) % 8");
                read(&mut code, "scale_high", "104 + (i / 16) % 4");
                half(&mut code, "delta", 108);
                code.push_str(Q3K);
            }
        }
        12 | 13 => {
            let offset = if format == 12 { 16 } else { 48 };
            read(
                &mut code,
                "code_byte",
                &format!("{offset} + (i / 64) * 32 + i % 32"),
            );
            code.push_str(
                "    uint q = (code_byte >> ucl::Convert<uint>(4 * ((i / 32) % 2))) & 15u;\n",
            );
            if format == 13 {
                read(&mut code, "high", "16 + i % 32");
                code.push_str("    q |= ((high >> ucl::Convert<uint>(i / 32)) & 1u) << 4u;\n");
            }
            half(&mut code, "delta", 0);
            half(&mut code, "minimum", 2);
            read(&mut code, "coeff_byte", "4 + i / 32");
            read(&mut code, "offset_byte", "8 + i / 32");
            read(&mut code, "upper_byte", "i / 32");
            code.push_str(Q45K);
        }
        14 => {
            read(&mut code, "low", "(i / 128) * 64 + i % 64");
            read(&mut code, "upper", "128 + (i / 128) * 32 + i % 32");
            read(&mut code, "coeff_byte", "192 + i / 16");
            half(&mut code, "delta", 208);
            code.push_str(Q6K);
        }
        15 => {
            for byte in 0..4 {
                read(&mut code, &format!("d{byte}"), &byte.to_string());
            }
            code.push_str("    float delta = ucl::Reinterpret<uint, float>(d0 | (d1 << 8u) | (d2 << 16u) | (d3 << 24u));\n");
            read(&mut code, "byte", "4 + i");
            code.push_str(Q8);
        }
        16..=19 | 21 | 22 | 29 => iq::decode(&mut code, format),
        20 | 23 => {
            half(&mut code, "delta", 0);
            if format == 23 {
                read(&mut code, "scale_high", "2 + i / 128");
                read(&mut code, "scale_low", "4 + i / 64");
                read(&mut code, "byte", "8 + (i / 32) * 16 + i % 16");
                code.push_str(
                    r#"
    uint low = (scale_low >> ucl::Convert<uint>(4 * ((i / 32) % 2))) & 15u;
    uint high = (scale_high >> ucl::Convert<uint>(2 * ((i / 32) % 4))) & 3u;
    delta *= ucl::Convert<float>(ucl::Convert<int>(low | (high << 4u)) - 32);
"#,
                );
            } else {
                read(&mut code, "byte", "2 + i % 16");
            }
            code.push_str("    uint q = (byte >> ucl::Convert<uint>(4 * ((i / 16) % 2))) & 15u;\n");
            for (word, digits) in onnx_runtime_quantization::IQ4_NL_CODEBOOK
                .chunks_exact(4)
                .enumerate()
            {
                let bits = u32::from_le_bytes(std::array::from_fn(|i| digits[i] as u8));
                use std::fmt::Write;
                if word == 0 {
                    writeln!(code, "    uint table = {bits}u;").unwrap();
                } else {
                    writeln!(code, "    if (q / 4u == {word}u) table = {bits}u;").unwrap();
                }
            }
            code.push_str(
                r#"
    uint encoded = (table >> (8u * (q % 4u))) & 255u;
    int digit = ucl::Convert<int>(encoded ^ 128u) - 128;
    result[lane] = delta * ucl::Convert<float>(digit);
"#,
            );
        }
        34 => {
            code.push_str(
                r#"
    int position = i % 32;
    int digit = i / 32;
    if (i >= 160 && i < 240) {
      position = 32 + (i - 160) % 16;
      digit = (i - 160) / 16;
    }
    if (i >= 240) {
      position = 48 + (i - 240) % 4;
      digit = (i - 240) / 4;
    }
    uint factor = 1u;
    for (int t = 0; t < digit; ++t) factor *= 3u;
"#,
            );
            read(&mut code, "byte", "position");
            half(&mut code, "delta", 52);
            code.push_str("    result[lane] = delta * ucl::Convert<float>(ucl::Convert<int>((((byte * factor) & 255u) * 3u) >> 8u) - 1);\n");
        }
        35 => {
            read(&mut code, "byte", "(i / 128) * 32 + i % 32");
            half(&mut code, "delta", 64);
            code.push_str("    result[lane] = delta * ucl::Convert<float>(ucl::Convert<int>((byte >> ucl::Convert<uint>(2 * ((i / 32) % 4))) & 3u) - 1);\n");
        }
        39 | 40 => {
            if format == 39 {
                read(&mut code, "e", "0");
                read(&mut code, "byte", "1 + i % 16");
                code.push_str(
                    r#"
    uint bits = e < 2u ? (2097152u << e) : ((e - 1u) << 23u);
    float scale = ucl::Reinterpret<uint, float>(bits);
    uint q = (byte >> ucl::Convert<uint>(4 * (i / 16))) & 15u;
"#,
                );
            } else {
                read(&mut code, "e", "i / 16");
                read(&mut code, "byte", "4 + (i / 16) * 8 + i % 8");
                code.push_str(
                    r#"
    uint exponent = (e >> 3u) & 15u;
    uint mantissa = e & 7u;
    float scale = 0.0f;
    if (e != 0u && e != 127u) {
      scale = exponent == 0u
        ? ucl::Convert<float>(mantissa) * 0.0009765625f
        : ucl::Reinterpret<uint, float>(((exponent + 119u) << 23u) | (mantissa << 20u));
    }
    uint q = (byte >> ucl::Convert<uint>(4 * ((i / 8) % 2))) & 15u;
"#,
                );
            }
            code.push_str(r#"
    uint magnitude = q & 7u;
    uint digit = magnitude < 4u ? magnitude : (magnitude < 6u ? 2u * magnitude - 4u : 4u * (magnitude - 4u));
    int signed_digit = q < 8u ? ucl::Convert<int>(digit) : -ucl::Convert<int>(digit);
    result[lane] = scale * ucl::Convert<float>(signed_digit);
"#);
        }
        41 | 42 => {
            half(&mut code, "delta", 0);
            if format == 41 {
                read(&mut code, "byte", "2 + i / 8");
                code.push_str("    result[lane] = ((byte >> ucl::Convert<uint>(i % 8)) & 1u) == 0u ? -delta : delta;\n");
            } else {
                read(&mut code, "byte", "2 + i / 4");
                code.push_str("    result[lane] = delta * ucl::Convert<float>(ucl::Convert<int>((byte >> ucl::Convert<uint>(2 * (i % 4))) & 3u) - 1);\n");
            }
        }
        43 => {
            read(&mut code, "byte", "i");
            code.push_str(
                r#"
    uint magnitude = byte & 127u;
    uint exponent = magnitude >> 3u;
    uint mantissa = magnitude & 7u;
    uint bits = ((exponent + 120u) << 23u) | (mantissa << 20u);
    float value = exponent == 0u
      ? ucl::Convert<float>(mantissa) * 0.001953125f
      : ucl::Reinterpret<uint, float>(bits);
    uint sign = (byte & 128u) << 24u;
    result[lane] = magnitude == 127u
      ? ucl::Reinterpret<uint, float>(0x7fc00000u)
      : ucl::Reinterpret<uint, float>(ucl::Reinterpret<float, uint>(value) | sign);
"#,
            );
        }
        _ => unreachable!("geometry accepts only supported GGUF codecs"),
    }
    code
}

const DECODE_START: &str = r#"
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index >= args.output.Channels()) continue;
    int i = index % args.block;
    int base = (index / args.block) * args.bytes;
"#;

const DECODE_END: &str = r#"
  }
  args.output.Write(result, 0, 0, slice);
}
"#;

const HALF: &str = r#"
  {
    uint fraction = BITS & 1023u;
    uint sign = (BITS & 0x8000u) << 16u;
    uint exponent = (BITS >> 10u) & 31u;
    uint widened = sign;
    if (exponent == 31u) {
      widened = sign | 0x7f800000u | (fraction << 13u);
    } else if (exponent != 0u) {
      widened = sign | ((exponent + 112u) << 23u) | (fraction << 13u);
    } else if (fraction != 0u) {
      uint power = 113u;
      while (fraction < 1024u) {
        fraction <<= 1u;
        power -= 1u;
      }
      widened = sign | (power << 23u) | ((fraction & 1023u) << 13u);
    }
    VALUE = ucl::Reinterpret<uint, float>(widened);
  }
"#;

const Q8: &str = r#"
    int q = ucl::Convert<int>(byte ^ 128u) - 128;
    result[lane] = delta * ucl::Convert<float>(q);
"#;

const Q2K: &str = r#"
    float coefficient = delta * ucl::Convert<float>(scale_byte & 15u);
    float offset = minimum * ucl::Convert<float>(scale_byte >> 4u);
    result[lane] = coefficient * ucl::Convert<float>(q) - offset;
"#;

const Q3K: &str = r#"
    uint low = (scale_low >> ucl::Convert<uint>(4 * (i / 128))) & 15u;
    uint upper = (scale_high >> ucl::Convert<uint>(2 * (i / 64))) & 3u;
    int coefficient = ucl::Convert<int>(low | (upper << 4u)) - 32;
    int digit = ucl::Convert<int>(q) -
        4 * (1 - ucl::Convert<int>((high >> ucl::Convert<uint>(i / 32)) & 1u));
    result[lane] = (delta * ucl::Convert<float>(coefficient)) * ucl::Convert<float>(digit);
"#;

const Q45K: &str = r#"
    uint coefficient = coeff_byte & 63u;
    uint offset = offset_byte & 63u;
    if (i >= 128) {
      coefficient = (offset_byte & 15u) | ((upper_byte >> 6u) << 4u);
      offset = (offset_byte >> 4u) | ((coeff_byte >> 6u) << 4u);
    }
    float scaled = delta * ucl::Convert<float>(coefficient);
    result[lane] = scaled * ucl::Convert<float>(q) - minimum * ucl::Convert<float>(offset);
"#;

const Q6K: &str = r#"
    uint q = (low >> ucl::Convert<uint>(4 * ((i / 64) % 2))) & 15u;
    uint high = (upper >> ucl::Convert<uint>(2 * ((i / 32) % 4))) & 3u;
    int digit = ucl::Convert<int>(q | (high << 4u)) - 32;
    int coefficient = ucl::Convert<int>(coeff_byte ^ 128u) - 128;
    result[lane] = (delta * ucl::Convert<float>(coefficient)) * ucl::Convert<float>(digit);
"#;

pub(super) fn flat_program([x, y, _]: [i32; 3], parts: &[&str]) -> String {
    let mut code = FLAT_START
        .to_owned()
        .replace("args.grid_x", &x.to_string())
        .replace("args.grid_y", &y.to_string());
    for part in parts {
        code.push_str(part);
    }
    code
}

fn compile_packing(
    backend: &Backend,
    geometry: PackingGeometry,
) -> Result<crate::drift::HostExecutable> {
    let [
        outer,
        inner,
        count,
        words,
        word_bits,
        group_size,
        bits,
        radix,
        unpack,
        limit_hi,
        limit_lo,
    ] = geometry;
    let unpack = unpack != 0;
    let groups = (count - 1) / group_size + 1;
    let group_count = outer * groups * inner;
    let code_count = outer * count * inner;
    let word_count = outer * words * inner;
    let words_per_buffer_word = 32 / word_bits;
    let buffer_words = |elements, lanes| (elements - 1) / lanes + 1;
    let input_words = if unpack {
        buffer_words(word_count, words_per_buffer_word)
    } else {
        buffer_words(code_count, 4)
    };
    let flat = |words| [1, 1, 1, words];
    let mut builder = Builder::new(&backend.builder_api)?;
    let input = builder.word_input(flat(input_words))?;
    let group_words = group_count * 4;
    let grid = word_grid(group_words as usize);
    let input_word = if word_bits == 8 {
        packed_byte("index")
    } else {
        "ucl::Reinterpret<int, uint>(args.src.Read(0, 0, index / 4)[index % 4])".to_owned()
    };
    let packed_input = packed_byte("index");
    let (begin, read, finish) = if unpack {
        (READ_GROUP_START, input_word.as_str(), READ_GROUP_END)
    } else {
        (WRITE_GROUP_START, packed_input.as_str(), WRITE_GROUP_END)
    };
    let specialize = |mut source: String, fields: &[(&str, i32)]| {
        for (token, value) in fields {
            source = source.replace(token, &format!("({value})"));
        }
        source
    };
    let source = specialize(
        flat_program(grid, &[GROUP_START, begin, read, finish, GROUP_END]),
        &[
            ("args.inner", inner),
            ("args.groups", groups),
            ("args.count", count),
            ("args.words", words),
            ("args.word_bits", word_bits),
            ("args.radix", radix),
            ("args.group_size", group_size),
            ("args.bits", bits),
            ("args.limit_hi", limit_hi),
            ("args.limit_lo", limit_lo),
        ],
    );
    let group_data =
        builder.named_word_shader([(c"src", input)], flat(group_words), Some(grid), &source)?;

    let grid = word_grid(group_count as usize);
    let flags = builder.named_shader_grid(
        [(c"groups", group_data)],
        flat(group_count),
        Some(grid),
        &flat_program(grid, &[VALIDATE]),
    )?;
    let status = builder.reduce(flags, ReductionPrimitive::Maximum, 1 << 3)?;

    let (lanes, result_count) = if unpack {
        (4, code_count)
    } else {
        (words_per_buffer_word, word_count)
    };
    let output_words = buffer_words(result_count, lanes);
    let grid = word_grid(output_words as usize);
    let group_program = if unpack { DECODE_GROUP } else { ENCODE_GROUP };
    let source = specialize(
        flat_program(grid, &[OUTPUT_START, group_program, OUTPUT_END]),
        &[
            ("args.groups_count", groups),
            ("args.inner", inner),
            ("args.count", count),
            ("args.words", words),
            ("args.word_bits", word_bits),
            ("args.radix", radix),
            ("args.group_size", group_size),
            ("args.bits", bits),
            ("args.lanes", lanes),
            ("args.result_count", result_count),
        ],
    );
    let result = builder.named_word_shader(
        [(c"groups", group_data)],
        flat(output_words),
        Some(grid),
        &source,
    )?;
    builder.finish(&[result, status])
}

const FLAT_START: &str = r#"
MAIN_FUNCTION($0) {
  int x = ucl::GetGlobalId<0>();
  int y = ucl::GetGlobalId<1>();
  if (x >= args.grid_x || y >= args.grid_y) return;
  int slice = (ucl::GetGlobalId<2>() * args.grid_y + y) * args.grid_x + x;
  if (slice >= args.output.Slices()) return;
"#;

const GROUP_START: &str = r#"
  int suffix = slice % args.inner;
  int group_index = (slice / args.inner) % args.groups;
  int prefix = slice / args.inner / args.groups;
  uint lo = 0u;
  uint hi = 0u;
  int invalid_code = 0;
"#;

const READ_GROUP_START: &str = r#"
  int group_start = group_index * args.bits;
  int remaining = args.bits;
  int written = 0;
  while (remaining > 0) {
    int start = group_start + written;
    int word_offset = start % args.word_bits;
    int index = (prefix * args.words + start / args.word_bits) * args.inner + suffix;
    uint value = "#;

const READ_GROUP_END: &str = r#";
    int take = min(args.word_bits - word_offset, remaining);
    uint segment = value >> ucl::Convert<uint>(word_offset);
    if (take < 32) {
      segment &= (1u << ucl::Convert<uint>(take)) - 1u;
    }
    if (written < 32) {
      lo |= segment << ucl::Convert<uint>(written);
      if (written != 0 && written + take > 32) {
        hi |= segment >> ucl::Convert<uint>(32 - written);
      }
    } else {
      hi |= segment << ucl::Convert<uint>(written - 32);
    }
    written += take;
    remaining -= take;
  }
  uint limit_hi = ucl::Reinterpret<int, uint>(args.limit_hi);
  uint limit_lo = ucl::Reinterpret<int, uint>(args.limit_lo);
  if (hi > limit_hi || (hi == limit_hi && lo >= limit_lo)) {
    invalid_code = 1;
  }
"#;

const WRITE_GROUP_START: &str = r#"
  uint radix = ucl::Convert<uint>(args.radix);
  for (int lane = args.group_size - 1; lane >= 0; --lane) {
    uint digit = 0u;
    int c = group_index * args.group_size + lane;
    if (c < args.count) {
      int index = (prefix * args.count + c) * args.inner + suffix;
      digit = "#;

const WRITE_GROUP_END: &str = r#";
      if (digit >= radix) {
        invalid_code = 1;
        digit = 0u;
      }
    }
    // Horner in two 32-bit words. Split low at 16 bits so the carry
    // is exact even when the native shading language has no uint64.
    uint low_product = (lo & 65535u) * radix + digit;
    uint high_product = (lo >> 16u) * radix + (low_product >> 16u);
    lo = (high_product << 16u) | (low_product & 65535u);
    hi = hi * radix + (high_product >> 16u);
  }
"#;

const GROUP_END: &str = r#"
  int4 encoded = ucl::Init<int4>(0);
  encoded.x = ucl::Reinterpret<uint, int>(lo);
  encoded.y = ucl::Reinterpret<uint, int>(hi);
  encoded.z = invalid_code;
  args.output.Write(encoded, 0, 0, slice);
}
"#;

const VALIDATE: &str = r#"
  float4 flags = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {
    int index = slice * 4 + lane;
    if (index < args.output.Channels()) {
      flags[lane] = ucl::Convert<float>(args.groups.Read(0, 0, index).z);
    }
  }
  args.output.Write(flags, 0, 0, slice);
}
"#;

const OUTPUT_START: &str = r#"
  int4 result = ucl::Init<int4>(0);
  for (int lane = 0; lane < 4; ++lane) {
    int buffer_word = slice * 4 + lane;
    if (buffer_word >= args.output.Channels()) continue;
    uint assembled = 0u;
    for (int part = 0; part < args.lanes; ++part) {
      int index = buffer_word * args.lanes + part;
      if (index >= args.result_count) continue;
      int suffix = index % args.inner;
"#;

const DECODE_GROUP: &str = r#"
      int axis = (index / args.inner) % args.count;
      int prefix = index / args.inner / args.count;
      int at = (prefix * args.groups_count + axis / args.group_size) * args.inner + suffix;
      int4 data = args.groups.Read(0, 0, at);
      uint lo = ucl::Reinterpret<int, uint>(data.x);
      uint hi = ucl::Reinterpret<int, uint>(data.y);
      uint radix = ucl::Convert<uint>(args.radix);
      uint digit = 0u;
      for (int step = 0; step <= axis % args.group_size; ++step) {
        // Long division in 16-bit limbs. A remainder smaller than radix
        // leaves room for the next limb in portable 32-bit arithmetic.
        uint a = hi >> 16u;
        uint b = ((a % radix) << 16u) | (hi & 65535u);
        uint c = ((b % radix) << 16u) | (lo >> 16u);
        uint d = ((c % radix) << 16u) | (lo & 65535u);
        hi = ((a / radix) << 16u) | (b / radix);
        lo = ((c / radix) << 16u) | (d / radix);
        digit = d % radix;
      }
      assembled |= digit << ucl::Convert<uint>(part * 8);
"#;

const ENCODE_GROUP: &str = r#"
      int axis = (index / args.inner) % args.words;
      int prefix = index / args.inner / args.words;
      int chunk_start = axis * args.word_bits;
      int remaining = min(args.word_bits, args.groups_count * args.bits - chunk_start);
      int written = 0;
      while (remaining > 0) {
        int start = chunk_start + written;
        int at = (prefix * args.groups_count + start / args.bits) * args.inner + suffix;
        int4 data = args.groups.Read(0, 0, at);
        uint lo = ucl::Reinterpret<int, uint>(data.x);
        uint hi = ucl::Reinterpret<int, uint>(data.y);
        int offset = start % args.bits;
        int take = min(args.bits - offset, remaining);
        uint segment = 0u;
        if (offset == 0) {
          segment = lo;
        } else if (offset < 32) {
          segment = (lo >> ucl::Convert<uint>(offset)) |
                    (hi << ucl::Convert<uint>(32 - offset));
        } else {
          segment = hi >> ucl::Convert<uint>(offset - 32);
        }
        if (take < 32) {
          segment &= (1u << ucl::Convert<uint>(take)) - 1u;
        }
        assembled |= segment << ucl::Convert<uint>(part * args.word_bits + written);
        remaining -= take;
        written += take;
      }
"#;

const OUTPUT_END: &str = r#"
    }
    result[lane] = ucl::Reinterpret<uint, int>(assembled);
  }
  args.output.Write(result, 0, 0, slice);
}
"#;
