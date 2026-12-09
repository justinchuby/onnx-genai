//! Dense Q8_0 projections with bounded GPU tile imports and FP32 accumulation.

use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, RUNTIME_DOMAIN, Shape,
    dequantize_packed::{Format, Metadata},
    packed_matmul::OP,
};

use super::{
    Backend, DeviceGraph, checked_dims, diagnostic, packed_shader,
    region::builder,
    word_buffer::{WordInput, with_word_output},
};

const WEIGHT_TILE_BYTES: usize = 32 << 20;
const ROW_TILE: usize = 16;

static EXECUTIONS: AtomicUsize = AtomicUsize::new(0);

/// Number of completed Q8_0 packed projections.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_drift_packed_matmul_runs() -> usize {
    EXECUTIONS.load(Ordering::Relaxed)
}

fn invalid(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift PackedMatMul: {reason}"))
}

pub(super) fn matches(node: &Node) -> bool {
    node.domain == RUNTIME_DOMAIN && node.op_type == OP && node.version == Some(1)
}

fn metadata(node: &Node) -> Result<Metadata> {
    let metadata = Metadata::from_node(node).map_err(invalid)?;
    let [n, k] = *metadata.shape() else {
        return Err(invalid("packed weights require shape [N,K]"));
    };
    let (block, bytes) = Format::Q8_0.block();
    if !cfg!(target_endian = "little")
        || metadata.format() != Format::Q8_0
        || metadata.dtype() != DataType::Float32
        || n == 0
        || k == 0
        || !k.is_multiple_of(block)
        || (k / block)
            .checked_mul(bytes)
            .is_none_or(|size| size > WEIGHT_TILE_BYTES)
        || checked_dims(&[k, ROW_TILE]).is_none()
    {
        return Err(invalid(
            "use Q8_0 with FP32 output and nonempty block-aligned rows under the 32 MiB tile limit",
        ));
    }
    Ok(metadata)
}

pub(super) fn accepts(node: &Node) -> bool {
    matches(node) && metadata(node).is_ok()
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let metadata = metadata(node)?;
    if !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || dtypes != [DataType::Float32, DataType::Uint8]
        || !matches!(shapes, [activation, weights]
            if activation.last().and_then(|dim| dim.as_static()) == metadata.shape().last().copied()
                && matches!(weights.as_slice(), [bytes] if bytes.as_static() == Some(metadata.packed_bytes())))
    {
        return Err(invalid(
            "bind FP32 activation [...,K], the packed UINT8 weights, and one FP32 output",
        ));
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(PackedMatMul {
        metadata: metadata(node)?,
        backend,
        compiled: Mutex::new([None, None]),
    }))
}

struct PackedMatMul {
    metadata: Metadata,
    backend: Arc<Backend>,
    compiled: Mutex<[Option<CompiledTile>; 2]>,
}

struct CompiledTile {
    dimensions: [usize; 2],
    graph: DeviceGraph,
}

impl Kernel for PackedMatMul {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([x, packed], [y]) = (inputs, outputs) else {
            return Err(invalid("expected two inputs and one output"));
        };
        let [n, k] = *self.metadata.shape() else {
            unreachable!("validated packed matrix");
        };
        let Some((&depth, batch)) = x.shape.split_last() else {
            return Err(invalid("activation requires a final K dimension"));
        };
        if x.dtype != DataType::Float32
            || y.dtype != DataType::Float32
            || depth != k
            || !matches!(y.shape.split_last(), Some((&columns, leading)) if columns == n && leading == batch)
            || !inputs
                .iter()
                .all(|input| input.is_contiguous() && input.device.is_host_accessible())
            || !y.is_contiguous()
            || !y.device.is_host_accessible()
        {
            return Err(invalid(
                "require matching dense Host activation, packed weights and output",
            ));
        }
        self.metadata
            .validate_input(packed.dtype, packed.shape)
            .map_err(invalid)?;
        x.validate()?;
        packed.validate()?;
        y.validate()?;
        let rows = onnx_runtime_ir::checked_numel(batch)
            .ok_or_else(|| invalid("activation row count overflows"))?;
        if rows == 0 {
            return Ok(());
        }
        if [x.byte_size(), packed.byte_size(), y.byte_size()]
            .iter()
            .any(|&size| size > isize::MAX as usize)
        {
            return Err(invalid("tensor exceeds the addressable Host span"));
        }
        let (block, bytes) = self.metadata.format().block();
        let row_bytes = k / block * bytes;
        let column_tile = WEIGHT_TILE_BYTES / row_bytes;
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| invalid("shader cache poisoned; recreate the session"))?;
        // SAFETY: the checked dense Host tensor includes the complete packed bank.
        let bank =
            unsafe { std::slice::from_raw_parts(packed.data_ptr::<u8>(), packed.byte_size()) };
        for start_row in (0..rows).step_by(ROW_TILE) {
            let row_count = ROW_TILE.min(rows - start_row);
            // SAFETY: this row interval lies in the validated Host activation.
            let activation = unsafe {
                std::slice::from_raw_parts(
                    x.data_ptr::<u8>().add(start_row * k * 4),
                    row_count * k * 4,
                )
            };
            let activation = WordInput::new(activation);
            for start_col in (0..n).step_by(column_tile) {
                let columns = column_tile.min(n - start_col);
                let weights = &bank[start_col * row_bytes..(start_col + columns) * row_bytes];
                let weight_words = WordInput::new(weights);
                let key = [row_count, columns];
                let slot = &mut compiled[usize::from(columns != column_tile)];
                let graph = match slot.as_ref() {
                    Some(tile) if tile.dimensions == key => &tile.graph,
                    _ => {
                        let handle = builder::packed_matrix(
                            &self.backend.builder_api,
                            [1, 1, row_count as i32, k as i32],
                            [1, 1, 1, weights.len().div_ceil(4) as i32],
                            [1, 1, row_count as i32, columns as i32],
                            &shader(columns, k, row_bytes),
                        )?;
                        &slot
                            .insert(CompiledTile {
                                dimensions: key,
                                graph: DeviceGraph {
                                    handle,
                                    backend: Arc::clone(&self.backend),
                                },
                            })
                            .graph
                    }
                };
                let pointers = [activation.as_ptr().cast(), weight_words.as_ptr().cast()];
                let run = |destination: *mut u32| {
                    let mut error = [0; 1024];
                    // SAFETY: the two source tiles and destination have compiled extents.
                    let status = unsafe {
                        (graph.backend.run)(
                            graph.handle.as_ptr(),
                            pointers.as_ptr(),
                            [destination.cast()].as_ptr(),
                            error.as_mut_ptr(),
                            error.len(),
                        )
                    };
                    if status == 0 {
                        Ok(())
                    } else {
                        Err(diagnostic("execute Q8_0 tiled MatMul", &error))
                    }
                };
                if columns == n || row_count == 1 {
                    // SAFETY: this interval is contiguous and in the validated exclusive output.
                    unsafe {
                        with_word_output(
                            y.data_ptr_mut::<u8>().add((start_row * n + start_col) * 4),
                            row_count * columns * 4,
                            run,
                        )?;
                    }
                } else {
                    let mut output = vec![0u32; row_count * columns];
                    run(output.as_mut_ptr())?;
                    for (row, tile) in output.chunks_exact(columns).enumerate() {
                        let offset = ((start_row + row) * n + start_col) * 4;
                        // SAFETY: the source tile and destination row interval are valid and disjoint.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                tile.as_ptr().cast::<u8>(),
                                y.data_ptr_mut::<u8>().add(offset),
                                columns * 4,
                            );
                        }
                    }
                }
            }
        }
        EXECUTIONS.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

fn shader(columns: usize, k: usize, row_bytes: usize) -> String {
    let delta = packed_shader::read_half("delta", 0);
    let code = packed_shader::read_byte("base + 2 + j + component");
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= {columns}) continue;
    float total = 0.0f;
    for (int block = 0; block < {k} / 32; ++block) {{
      int base = column * {row_bytes} + block * 34;
      {delta}
      float dot = 0.0f;
      for (int j = 0; j < 32; j += 4) {{
        float4 x = args.x.Read(row, 0, block * 8 + j / 4);
        for (int component = 0; component < 4; ++component) {{
          uint code = {code};
          dot += x[component] * ucl::Convert<float>(ucl::Convert<int>(code ^ 128u) - 128);
        }}
      }}
      total += delta * dot;
    }}
    result[lane] = total;
  }}
  args.output.Write(result, row, 0, slice);
}}
"#
    )
}
