//! Dense GGUF and half-weight projections with bounded GPU tile imports.

use std::ffi::c_void;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use onnx_runtime_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use onnx_runtime_ir::{
    DataType, Node, RUNTIME_DOMAIN, Shape,
    dequantize_packed::{Format, Metadata},
    packed_matmul::{HALF_OP, OP, half_metadata},
};

use super::{
    Backend, DeviceGraph, checked_dims, diagnostic, packed_codecs, packed_shader,
    region::builder,
    word_buffer::{WordInput, with_word_output},
};

const WEIGHT_TILE_BYTES: usize = 32 << 20;
const Q8_DECODE_TILE_BYTES: usize = 512 << 20;
// Bound retained copies for one tiled projection, including the final tile.
const MAX_RESIDENT_DECODE_TILES: usize = 24;
const ROW_TILE: usize = 16;
pub(super) const BLOCKS_PER_PARTIAL: usize = 8;
pub(super) const MAX_PARTIALS: usize = 32;
const HALF_VALUES_PER_PARTIAL: usize = 128;

static EXECUTIONS: AtomicUsize = AtomicUsize::new(0);

/// Number of completed packed or half-weight projections.
#[unsafe(no_mangle)]
pub extern "C" fn nxrt_drift_packed_matmul_runs() -> usize {
    EXECUTIONS.load(Ordering::Relaxed)
}

fn invalid(reason: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("ML Drift PackedMatMul: {reason}"))
}

pub(super) fn matches(node: &Node) -> bool {
    node.domain == RUNTIME_DOMAIN
        && matches!(node.op_type.as_str(), OP | HALF_OP)
        && node.version == Some(1)
}

struct Matrix {
    n: usize,
    k: usize,
    row_bytes: usize,
    weights: DataType,
    format: Option<Format>,
}

impl Matrix {
    fn from_node(node: &Node) -> Result<Self> {
        if node.op_type == HALF_OP {
            let ([n, k], dtype) = half_metadata(node).map_err(invalid)?;
            return Self::new(n, k, dtype);
        }
        let metadata = Metadata::from_node(node).map_err(invalid)?;
        let [n, k] = *metadata.shape() else {
            return Err(invalid("packed weights require shape [N,K]"));
        };
        let format = metadata.format();
        if metadata.dtype() != DataType::Float32 || !packed_codecs::supports_format(format) {
            return Err(invalid(
                "expected FLOAT output and a supported GGUF projection format",
            ));
        }
        Self::with_format(n, k, DataType::Uint8, Some(format))
    }

    fn new(n: usize, k: usize, weights: DataType) -> Result<Self> {
        let format = (weights == DataType::Uint8).then_some(Format::Q8_0);
        Self::with_format(n, k, weights, format)
    }

    fn with_format(n: usize, k: usize, weights: DataType, format: Option<Format>) -> Result<Self> {
        let row_bytes = if let Some(format) = format {
            let (block, bytes) = format.block();
            if !k.is_multiple_of(block) {
                return Err(invalid(format!(
                    "{} weights require a block-aligned K",
                    format.name()
                )));
            }
            (k / block).checked_mul(bytes)
        } else {
            k.checked_mul(if weights == DataType::Float32 { 4 } else { 2 })
        };
        let row_bytes = row_bytes
            .filter(|&bytes| bytes != 0 && bytes <= WEIGHT_TILE_BYTES)
            .ok_or_else(|| invalid("a nonempty weight row must fit the 32 MiB tile limit"))?;
        if !cfg!(target_endian = "little")
            || n == 0
            || k == 0
            || row_bytes.checked_mul(n).is_none()
            || checked_dims(&[k, ROW_TILE]).is_none()
        {
            return Err(invalid("unsupported matrix dimensions or byte order"));
        }
        Ok(Self {
            n,
            k,
            row_bytes,
            weights,
            format,
        })
    }

    fn weight_shape_matches<T>(&self, shape: &[T], extent: impl Fn(&T) -> Option<usize>) -> bool {
        match (self.weights, shape) {
            (DataType::Uint8, [bytes]) => extent(bytes) == Some(self.n * self.row_bytes),
            (DataType::Float16 | DataType::BFloat16 | DataType::Float32, [n, k]) => {
                extent(n) == Some(self.n) && extent(k) == Some(self.k)
            }
            (DataType::Float32, [k]) => self.n == 1 && extent(k) == Some(self.k),
            _ => false,
        }
    }
}

pub(super) fn accepts(node: &Node) -> bool {
    matches(node) && Matrix::from_node(node).is_ok()
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let matrix = Matrix::from_node(node)?;
    if !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
        || !matches!(node.outputs.as_slice(), [Some(_)])
        || dtypes != [DataType::Float32, matrix.weights]
        || !matches!(shapes, [activation, weights]
            if activation.last().and_then(|dim| dim.as_static()) == Some(matrix.k)
                && matrix.weight_shape_matches(weights, |dim| dim.as_static()))
    {
        return Err(invalid(
            "bind FP32 activation [...,K], the declared weight matrix, and one FP32 output",
        ));
    }
    Ok(())
}

pub(super) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
    Ok(Box::new(PackedMatMul {
        matrix: Matrix::from_node(node)?,
        backend,
        compiled: Mutex::new(CompiledTiles::default()),
        immutable_weights: false,
    }))
}

struct PackedMatMul {
    matrix: Matrix,
    backend: Arc<Backend>,
    compiled: Mutex<CompiledTiles>,
    immutable_weights: bool,
}

#[derive(Default)]
struct CompiledTiles {
    transient: [Option<CompiledTile>; 2],
    decode: Vec<Option<CompiledTile>>,
}

struct CompiledTile {
    dimensions: [usize; 2],
    graph: DeviceGraph,
    resident_weights: Option<usize>,
}

pub(super) struct FillWeights<'a> {
    pub banks: &'a [&'a [u8]],
    pub resident: &'a mut Option<usize>,
}

pub(super) unsafe extern "C" fn fill_weights(
    context: *mut c_void,
    destination: *mut c_void,
    bytes: usize,
) -> i32 {
    // SAFETY: RunFilled borrows the context and provides exclusive writable storage
    // for this graph port throughout the callback.
    let fill = unsafe { &mut *context.cast::<FillWeights<'_>>() };
    let len: usize = fill.banks.iter().map(|bank| bank.len()).sum();
    if destination.is_null() || bytes < len || bytes - len >= 4 {
        return 1;
    }
    let address = destination as usize;
    if *fill.resident != Some(address) {
        // SAFETY: the callback provides a writable span disjoint from the bank sources.
        let output = unsafe { std::slice::from_raw_parts_mut(destination.cast::<u8>(), bytes) };
        copy_banks(fill.banks, output);
        *fill.resident = Some(address);
    }
    0
}

pub(super) fn copy_banks(banks: &[&[u8]], mut destination: &mut [u8]) {
    for bank in banks {
        let (target, rest) = destination.split_at_mut(bank.len());
        target.copy_from_slice(bank);
        destination = rest;
    }
    destination.fill(0);
}

impl Kernel for PackedMatMul {
    fn set_constant_inputs(&mut self, constants: &[bool]) {
        self.immutable_weights = constants.get(1) == Some(&true);
    }

    fn mapped_input_slots(&self) -> &[usize] {
        if self.backend.supports_mapped_run() {
            &[1]
        } else {
            &[]
        }
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([x, packed], [y]) = (inputs, outputs) else {
            return Err(invalid("expected two inputs and one output"));
        };
        let Matrix {
            n,
            k,
            row_bytes,
            weights,
            format,
        } = self.matrix;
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
        if packed.dtype != weights || !self.matrix.weight_shape_matches(packed.shape, |&d| Some(d))
        {
            return Err(invalid(
                "weight dtype or extent differs from projection metadata",
            ));
        }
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
        let (block, bytes) = format.unwrap_or(Format::Q8_0).block();
        let blocks_per_partial = (32 * BLOCKS_PER_PARTIAL / block).max(1);
        let partials = (k / block).div_ceil(blocks_per_partial).min(MAX_PARTIALS);
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| invalid("shader cache poisoned; recreate the session"))?;
        let mapping = packed.mapped_source();
        let fill =
            self.immutable_weights && mapping.is_none() && self.backend.supports_filled_run();
        let standard_tile = WEIGHT_TILE_BYTES / row_bytes;
        let resident_decode =
            fill && rows == 1 && n.div_ceil(standard_tile) <= MAX_RESIDENT_DECODE_TILES;
        // Use wider mapped tiles only for one-dispatch decode. Keep each
        // tile aligned to the Metal input vector so it can borrow the mapping.
        let mapped_decode = self.immutable_weights
            && mapping.is_some()
            && rows == 1
            && partials > 1
            && self.backend.builder_api.supports_subgroup()
            && row_bytes.is_multiple_of(16)
            && packed.data_ptr::<u8>().addr().is_multiple_of(16);
        let column_tile = if (resident_decode || mapped_decode) && format == Some(Format::Q8_0) {
            Q8_DECODE_TILE_BYTES / row_bytes
        } else {
            standard_tile
        };
        let tile_count = n.div_ceil(column_tile);
        // A single-row graph can preserve each immutable column tile while
        // prefill continues to reuse its two transient graph slots.
        let keep_decode_tiles = resident_decode;
        if keep_decode_tiles {
            compiled.decode.resize_with(tile_count, || None);
        }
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
            for (column_index, start_col) in (0..n).step_by(column_tile).enumerate() {
                let columns = column_tile.min(n - start_col);
                let weights = &bank[start_col * row_bytes..(start_col + columns) * row_bytes];
                let key = [row_count, columns];
                let slot = if keep_decode_tiles {
                    &mut compiled.decode[column_index]
                } else {
                    &mut compiled.transient[usize::from(columns != column_tile)]
                };
                if slot.as_ref().is_none_or(|tile| tile.dimensions != key) {
                    let activation = [1, 1, row_count as i32, k as i32];
                    let words = [1, 1, 1, weights.len().div_ceil(4) as i32];
                    let output = [1, 1, row_count as i32, columns as i32];
                    let handle = if let Some(format) = format {
                        let api = &self.backend.builder_api;
                        let subgroup = row_count == 1 && partials > 1 && api.supports_subgroup();
                        let source = if format == Format::Q8_0 {
                            shader(columns, k / block, bytes, row_bytes, partials, subgroup)
                        } else {
                            projection_shader(
                                columns,
                                k / block,
                                partials,
                                subgroup,
                                &codec_dot(format, row_bytes),
                            )
                        };
                        if subgroup {
                            builder::subgroup_matrix(api, activation, words, output, &source)?
                        } else {
                            builder::packed_matrix(
                                api,
                                activation,
                                words,
                                output,
                                partials as i32,
                                &source,
                            )?
                        }
                    } else if row_count == 1 && k >= HALF_VALUES_PER_PARTIAL && k.is_multiple_of(4)
                    {
                        let half_partials = k.div_ceil(HALF_VALUES_PER_PARTIAL).min(MAX_PARTIALS);
                        builder::packed_matrix(
                            &self.backend.builder_api,
                            activation,
                            words,
                            output,
                            half_partials as i32,
                            &half_dot(self.matrix.weights, columns, k, half_partials),
                        )?
                    } else {
                        builder::transposed_half_matrix(
                            &self.backend.builder_api,
                            activation,
                            words,
                            output,
                            &half_transpose(self.matrix.weights, k),
                        )?
                    };
                    *slot = Some(CompiledTile {
                        dimensions: key,
                        graph: DeviceGraph {
                            handle,
                            backend: Arc::clone(&self.backend),
                        },
                        resident_weights: None,
                    });
                }
                let tile = slot.as_mut().expect("tile was compiled");
                let graph = &tile.graph;
                let mut run = |destination: *mut u32| {
                    let mut error = [0; 1024];
                    let outputs = [destination.cast()];
                    // Each resident tile owns its graph and stable weight port.
                    if fill
                        && (columns == n || keep_decode_tiles)
                        && graph.backend.supports_filled_run()
                    {
                        let mut fill = FillWeights {
                            banks: std::slice::from_ref(&weights),
                            resident: &mut tile.resident_weights,
                        };
                        // SAFETY: the callback context and activation are valid
                        // through the synchronous run and the port is never rebound
                        // by another launch while holding this cache lock.
                        let status = unsafe {
                            graph.handle.run_filled(
                                &[activation.as_ptr().cast(), std::ptr::null()],
                                &outputs,
                                1,
                                Some(fill_weights),
                                (&mut fill as *mut FillWeights<'_>).cast(),
                                &mut error,
                            )
                        };
                        match status {
                            0 => return Ok(()),
                            2 => {}
                            _ => return Err(diagnostic("execute resident packed MatMul", &error)),
                        }
                    }
                    let weight_words = WordInput::new(weights);
                    let pointers = [activation.as_ptr().cast(), weight_words.as_ptr().cast()];
                    // SAFETY: the two source tiles and destination have compiled extents.
                    // The optional immutable mapping lives through synchronous Run.
                    let status = unsafe {
                        match mapping {
                            Some(backing)
                                if graph.backend.supports_mapped_run()
                                    && weights.as_ptr().cast() == pointers[1] =>
                            {
                                graph.handle.run_mapped(
                                    &pointers,
                                    &outputs,
                                    &super::InputMapping {
                                        input_index: 1,
                                        base: backing.as_ptr().cast(),
                                        bytes: backing.len(),
                                    },
                                    &mut error,
                                )
                            }
                            _ => graph.handle.run(&pointers, &outputs, &mut error),
                        }
                    };
                    if status == 0 {
                        Ok(())
                    } else {
                        Err(diagnostic("execute packed tiled MatMul", &error))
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

fn codec_dot(format: Format, row_bytes: usize) -> String {
    let (block, block_bytes) = format.block();
    let decode = packed_codecs::decode_program(format as i32)
        .replace("args.src", "args.weights")
        .replace("result[lane]", "decoded");
    format!(
        r#"
    for (int block = first_block; block < last_block; block += step) {{
      int base = column * {row_bytes} + block * {block_bytes};
      for (int i = 0; i < {block}; ++i) {{
        float decoded = 0.0f;
        {decode}
        int k = block * {block} + i;
        total += decoded * args.x.Read(row, 0, k / 4)[k % 4];
      }}
    }}
"#
    )
}

pub(super) fn shader(
    columns: usize,
    blocks: usize,
    block_bytes: usize,
    row_bytes: usize,
    partials: usize,
    subgroup: bool,
) -> String {
    let dot = q8_bank(block_bytes, row_bytes, 0, "column");
    projection_shader(columns, blocks, partials, subgroup, &dot)
}

pub(super) fn projection_shader(
    columns: usize,
    blocks: usize,
    partials: usize,
    subgroup: bool,
    dot: &str,
) -> String {
    let blocks_per_partial = blocks.div_ceil(partials);
    let (row, part, range, step, reduce, write) = if subgroup {
        (
            "ucl::GetGlobalId<1>()",
            "ucl::GetGlobalId<0>()",
            format!("int first_block = part; int last_block = {blocks};"),
            32,
            "ucl::SubGroupReduceAdd(total)",
            "if (part == 0) args.output.Write(result, row, 0, slice);",
        )
    } else {
        (
            "ucl::GetGlobalId<0>()",
            "ucl::GetGlobalId<1>()",
            format!(
                "int first_block = part * {blocks_per_partial}; int last_block = min(first_block + {blocks_per_partial}, {blocks});"
            ),
            1,
            "total",
            "args.output.Write(result, row, part, slice);",
        )
    };
    let check = if subgroup {
        ""
    } else {
        "part >= args.output.Height() ||"
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int row = {row};
  int part = {part};
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || {check}
      slice >= args.output.Slices()) return;
  {range}
  const int step = {step};
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= {columns}) continue;
    float total = 0.0f;
    {dot}
    result[lane] = {reduce};
  }}
  {write}
}}
"#
    )
}

pub(crate) fn short_subgroup_projection(columns: usize, blocks: usize, dot: &str) -> String {
    // One SIMD group writes a vec4. Give each of its four columns eight
    // adjacent lanes so independent columns execute in parallel.
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int part = ucl::GetGlobalId<0>();
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  int column = slice * 4 + part / 8;
  int first_block = part % 8;
  const int last_block = {blocks};
  const int step = 8;
  float total = 0.0f;
  if (column < {columns}) {{
    {dot}
  }}
  total += ucl::SubGroupShuffleDown(total, 4u);
  total += ucl::SubGroupShuffleDown(total, 2u);
  total += ucl::SubGroupShuffleDown(total, 1u);
  float4 result;
  result.x = ucl::SubGroupBroadcast(total, 0u);
  result.y = ucl::SubGroupBroadcast(total, 8u);
  result.z = ucl::SubGroupBroadcast(total, 16u);
  result.w = ucl::SubGroupBroadcast(total, 24u);
  if (part == 0) args.output.Write(result, row, 0, slice);
}}
"#
    )
}

pub(crate) fn subgroup_projection_mean(
    columns: usize,
    blocks: usize,
    groups: usize,
    dot: &str,
) -> String {
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int part = ucl::GetGlobalId<0>();
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  int group = part / 8;
  int first_block = part % 8;
  const int last_block = {blocks};
  const int step = 8;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int index = slice * 4 + lane;
    if (index >= {columns}) continue;
    int column = group * {columns} + index;
    float total = 0.0f;
    if (group < {groups}) {{
      {dot}
    }}
    total += ucl::SubGroupShuffleDown(total, 4u);
    total += ucl::SubGroupShuffleDown(total, 2u);
    total += ucl::SubGroupShuffleDown(total, 1u);
    float weighted = 0.0f;
    if (first_block == 0 && group < {groups}) {{
      float e = exp(-abs(total));
      float gate = total >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
      weighted = gate * args.residual.Read(row, 0, column / 4)[column % 4];
    }}
    result[lane] = ucl::SubGroupReduceAdd(weighted) / {groups}.0f;
  }}
  if (part == 0) args.output.Write(result, row, 0, slice);
}}
"#
    )
}

pub(super) fn q8_bank(block_bytes: usize, row_bytes: usize, bank: usize, column: &str) -> String {
    let delta = packed_shader::widen_half(
        "delta",
        "(ucl::Reinterpret<int, uint>(head[word_offset]) >> shift) & 65535u",
    );
    format!(
        r#"
    for (int block = first_block; block < last_block; block += step) {{
      int base = {bank} + {column} * {row_bytes} + block * {block_bytes};
      // Every 34-byte Q8_0 block spans exactly three 16-byte vectors.
      int vector = base / 16;
      int word_offset = (base / 4) % 4;
      uint shift = ucl::Convert<uint>(8 * (base % 4));
      int4 head = args.weights.Read(0, 0, vector);
      int4 body = args.weights.Read(0, 0, vector + 1);
      int4 tail = args.weights.Read(0, 0, vector + 2);
      {delta}
      float dot = 0.0f;
      for (int word = 0; word < 8; ++word) {{
        int low_index = word_offset + word;
        int high_index = low_index + 1;
        int low_lane = low_index % 4;
        int high_lane = high_index % 4;
        int high_word = high_index < 4 ? head[high_lane] : (high_index < 8 ? body[high_lane] : tail[high_lane]);
        uint high = ucl::Reinterpret<int, uint>(high_word);
        uint digits = high;
        if (shift == 0u) {{
          int low_word = low_index < 4 ? head[low_lane] : (low_index < 8 ? body[low_lane] : tail[low_lane]);
          uint low = ucl::Reinterpret<int, uint>(low_word);
          digits = (low >> 16u) | (high << 16u);
        }}
        float4 x = args.x.Read(row, 0, block * 8 + word);
        float4 q;
        q.x = ucl::Convert<float>(ucl::Convert<int>((digits & 255u) ^ 128u) - 128);
        q.y = ucl::Convert<float>(ucl::Convert<int>(((digits >> 8u) & 255u) ^ 128u) - 128);
        q.z = ucl::Convert<float>(ucl::Convert<int>(((digits >> 16u) & 255u) ^ 128u) - 128);
        q.w = ucl::Convert<float>(ucl::Convert<int>((digits >> 24u) ^ 128u) - 128);
        float4 product = x * q;
        dot += product.x + product.y + product.z + product.w;
      }}
      total += delta * dot;
    }}
"#
    )
}

fn float_bank(depth: usize, bank: usize, column: &str) -> String {
    let vectors = depth / 4;
    let slice = bank / 16;
    // The packed banks preceding this one guarantee eight-byte alignment.
    let read = if bank.is_multiple_of(16) {
        "int4 packed = args.weights.Read(0, 0, slice);"
    } else {
        "int4 lo = args.weights.Read(0, 0, slice);
        int4 hi = args.weights.Read(0, 0, slice + 1);
        int4 packed;
        packed.x = lo.z; packed.y = lo.w; packed.z = hi.x; packed.w = hi.y;"
    };
    format!(
        r#"
    float4 accum = ucl::Init<float4>(0.0f);
    for (int block = first_block; block < last_block; block += step) {{
      for (int i = 0; i < 8; ++i) {{
        int index = block * 8 + i;
        int slice = {slice} + {column} * {vectors} + index;
        {read}
        float4 weight;
        weight.x = ucl::Reinterpret<int, float>(packed.x);
        weight.y = ucl::Reinterpret<int, float>(packed.y);
        weight.z = ucl::Reinterpret<int, float>(packed.z);
        weight.w = ucl::Reinterpret<int, float>(packed.w);
        accum += args.x.Read(row, 0, index) * weight;
      }}
    }}
    total = accum.x + accum.y + accum.z + accum.w;
"#
    )
}

pub(super) fn half_bank(dtype: DataType, depth: usize, bank: usize, column: &str) -> String {
    let vectors = depth / 4;
    let words = bank / 4;
    let decode = [
        ("w0", "lo & 65535u"),
        ("w1", "lo >> 16u"),
        ("w2", "hi & 65535u"),
        ("w3", "hi >> 16u"),
    ]
    .map(|(name, bits)| widen_weight(dtype, name, bits))
    .join("\n");
    format!(
        r#"
    float4 accum = ucl::Init<float4>(0.0f);
    for (int block = first_block; block < last_block; block += step) {{
      for (int i = 0; i < 8; ++i) {{
        int index = block * 8 + i;
        int word = {words} + 2 * ({column} * {vectors} + index);
        int4 packed = args.weights.Read(0, 0, word / 4);
        uint lo = ucl::Reinterpret<int, uint>(packed[word % 4]);
        uint hi = ucl::Reinterpret<int, uint>(packed[word % 4 + 1]);
        {decode}
        float4 weight;
        weight.x = w0;
        weight.y = w1;
        weight.z = w2;
        weight.w = w3;
        accum += args.x.Read(row, 0, index) * weight;
      }}
    }}
    total = accum.x + accum.y + accum.z + accum.w;
"#
    )
}

fn half_transpose(dtype: DataType, k: usize) -> String {
    let decode = widen_weight(dtype, "value", "(word >> shift) & 65535u");
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int depth = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (depth >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= args.output.Channels()) continue;
    int index = column * {k} + depth;
    int i = index / 2;
    uint word = ucl::Reinterpret<int, uint>(args.weights.Read(0, 0, i / 4)[i % 4]);
    uint shift = ucl::Convert<uint>(16 * (index % 2));
    {decode}
    result[lane] = value;
  }}
  args.output.Write(result, depth, 0, slice);
}}
"#
    )
}

fn widen_weight(dtype: DataType, name: &str, bits: &str) -> String {
    if dtype == DataType::BFloat16 {
        format!("float {name} = ucl::Reinterpret<uint, float>(({bits}) << 16u);")
    } else {
        packed_shader::widen_half(name, bits)
    }
}

// Decode reuses each packed weight once. Read four consecutive FP16/BF16
// values together and accumulate directly, avoiding a widened RHS tensor.
fn half_dot(dtype: DataType, columns: usize, k: usize, partials: usize) -> String {
    let vectors = k / 4;
    let vectors_per_partial = vectors.div_ceil(partials);
    let decode = [
        ("w0", "lo & 65535u"),
        ("w1", "lo >> 16u"),
        ("w2", "hi & 65535u"),
        ("w3", "hi >> 16u"),
    ]
    .map(|(name, bits)| widen_weight(dtype, name, bits))
    .join("\n");
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int part = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (ucl::GetGlobalId<0>() >= args.output.Width() ||
      part >= args.output.Height() || slice >= args.output.Slices()) return;
  int first = part * {vectors_per_partial};
  int last = min(first + {vectors_per_partial}, {vectors});
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= {columns}) continue;
    float4 accum = ucl::Init<float4>(0.0f);
    for (int index = first; index < last; ++index) {{
      int word = 2 * (column * {vectors} + index);
      int4 packed = args.weights.Read(0, 0, word / 4);
      uint lo = ucl::Reinterpret<int, uint>(packed[word % 4]);
      uint hi = ucl::Reinterpret<int, uint>(packed[word % 4 + 1]);
      {decode}
      float4 weight;
      weight.x = w0;
      weight.y = w1;
      weight.z = w2;
      weight.w = w3;
      accum += args.x.Read(0, 0, index) * weight;
    }}
    result[lane] = accum.x + accum.y + accum.z + accum.w;
  }}
  args.output.Write(result, 0, part, slice);
}}
"#
    )
}
pub(super) mod parallel {
    use super::*;
    use onnx_runtime_ir::packed_matmul::{
        PARALLEL_OP, ProjectionStage, SliceSwish, parallel_metadata,
    };

    pub(crate) fn matches(node: &Node) -> bool {
        node.domain == RUNTIME_DOMAIN && node.op_type == PARALLEL_OP && node.version == Some(1)
    }

    struct Geometry {
        depth: usize,
        banks: Vec<Matrix>,
        output_widths: Vec<usize>,
        stage: Option<ProjectionStage>,
        bytes: usize,
    }

    impl Geometry {
        fn parse(node: &Node) -> Result<Self> {
            let metadata = parallel_metadata(node).map_err(invalid)?;
            let depth = metadata.depth;
            let output_widths = metadata.output_widths().collect();
            let mut banks = metadata
                .banks
                .iter()
                .copied()
                .map(|(width, dtype)| Matrix::new(width, depth, dtype))
                .collect::<Result<Vec<_>>>()?;
            if let Some(stage) = &metadata.stage {
                let middle = match stage {
                    ProjectionStage::SwiGlu(stage) => banks[stage.gate].n,
                    ProjectionStage::SliceSwish(stage) => stage.width,
                };
                banks.push(Matrix::new(stage.down_width(), middle, stage.down_dtype())?);
            }
            let combined = banks
                .iter()
                .try_fold(0usize, |bytes, bank| {
                    bytes.checked_add(bank.n * bank.row_bytes)
                })
                .filter(|&bytes| bytes <= WEIGHT_TILE_BYTES)
                .ok_or_else(|| invalid("parallel banks must fit the shared 32 MiB tile"))?;
            let (block, _) = Format::Q8_0.block();
            let has_dense_bank = banks.iter().any(|bank| bank.weights != DataType::Uint8);
            if banks.iter().any(|bank| !bank.k.is_multiple_of(block))
                || has_dense_bank
                    && banks
                        .iter()
                        .any(|bank| !(bank.row_bytes * bank.n).is_multiple_of(8))
            {
                return Err(invalid(
                    "parallel banks need complete blocks and word-aligned dense vector inputs",
                ));
            }
            Ok(Self {
                depth,
                banks,
                output_widths,
                stage: metadata.stage,
                bytes: combined,
            })
        }

        fn compile(
            &self,
            backend: &Arc<Backend>,
            rows: usize,
            columns: usize,
        ) -> Result<CompiledTile> {
            let (block, bytes) = Format::Q8_0.block();
            let blocks = self.depth / block;
            let partials = blocks.div_ceil(BLOCKS_PER_PARTIAL).min(MAX_PARTIALS);
            let api = &backend.builder_api;
            let subgroup = rows == 1 && partials > 1 && api.supports_subgroup();
            let banks = &self.banks[..self.banks.len() - usize::from(self.stage.is_some())];
            let parallel_columns: usize = banks.iter().map(|bank| bank.n).sum();
            let source = if banks.iter().all(|bank| bank.weights == DataType::Uint8) {
                shader(
                    parallel_columns,
                    blocks,
                    bytes,
                    banks[0].row_bytes,
                    partials,
                    subgroup,
                )
            } else {
                let mut offset = 0;
                let mut start = 0;
                let mut source = String::new();
                for bank in banks {
                    let end = start + bank.n;
                    let column = format!("(column - {start})");
                    let dot = if bank.weights == DataType::Uint8 {
                        q8_bank(bytes, bank.row_bytes, offset, &column)
                    } else if bank.weights == DataType::Float32 {
                        float_bank(self.depth, offset, &column)
                    } else {
                        half_bank(bank.weights, self.depth, offset, &column)
                    };
                    source.push_str(&format!("if (column < {end}) {{ {dot} }} else "));
                    start = end;
                    offset += bank.n * bank.row_bytes;
                }
                source.push_str("{}");
                projection_shader(parallel_columns, blocks, partials, subgroup, &source)
            };
            let activation = [1, 1, rows as i32, self.depth as i32];
            let weights = [1, 1, 1, self.bytes.div_ceil(4) as i32];
            let output = [1, 1, rows as i32, columns as i32];
            let handle = if let Some(stage) = &self.stage {
                let offsets: Vec<_> = banks
                    .iter()
                    .scan(0, |offset, bank| {
                        let start = *offset;
                        *offset += bank.n;
                        Some(start)
                    })
                    .collect();
                let down = &self.banks[banks.len()];
                let middle = down.k;
                let down_blocks = middle / block;
                let down_partials = down_blocks.div_ceil(BLOCKS_PER_PARTIAL).min(MAX_PARTIALS);
                let down_subgroup = rows == 1 && down_blocks >= 4 && api.supports_subgroup();
                let bank_offset = self.bytes - down.n * down.row_bytes;
                let dot = if down.weights == DataType::Uint8 {
                    q8_bank(bytes, down.row_bytes, bank_offset, "column")
                } else {
                    half_bank(down.weights, down.k, bank_offset, "column")
                };
                let down_shader = if down_subgroup && down_blocks <= 8 {
                    short_subgroup_projection(down.n, down_blocks, &dot)
                } else {
                    projection_shader(down.n, down_blocks, down_partials, down_subgroup, &dot)
                };
                let gate_shader = match stage {
                    ProjectionStage::SwiGlu(stage) => {
                        swiglu_shader(middle, offsets[stage.gate], offsets[stage.up])
                    }
                    ProjectionStage::SliceSwish(stage) => slice_swish_shader(stage),
                };
                let join;
                let outputs = match stage {
                    ProjectionStage::SliceSwish(stage)
                        if (2..=4).contains(&stage.mean_groups)
                            && down_subgroup
                            && down_blocks <= 8 =>
                    {
                        let width = stage.down_width / stage.mean_groups;
                        join =
                            subgroup_projection_mean(width, down_blocks, stage.mean_groups, &dot);
                        builder::ProjectionOutputs::SeparateWithSubgroupTail {
                            shape: [1, 1, rows as i32, width as i32],
                            shader: &join,
                        }
                    }
                    ProjectionStage::SliceSwish(stage) if stage.mean_groups > 1 => {
                        let width = stage.down_width / stage.mean_groups;
                        join = sigmoid_mean_shader(width, stage.mean_groups);
                        builder::ProjectionOutputs::SeparateWithTail {
                            shape: [1, 1, rows as i32, width as i32],
                            shader: &join,
                        }
                    }
                    ProjectionStage::SliceSwish(_) => builder::ProjectionOutputs::Separate,
                    ProjectionStage::SwiGlu(_) if banks.len() == 2 => {
                        builder::ProjectionOutputs::DownOnly
                    }
                    ProjectionStage::SwiGlu(_) => {
                        join = join_projection_outputs(banks, &offsets, stage);
                        builder::ProjectionOutputs::Joined {
                            shape: output,
                            shader: &join,
                        }
                    }
                };
                builder::packed_projection_chain(
                    api,
                    activation,
                    weights,
                    (if subgroup { 0 } else { partials as i32 }, &source),
                    builder::PackedProjectionStage {
                        bank_output: [1, 1, rows as i32, parallel_columns as i32],
                        gate_output: [1, 1, rows as i32, middle as i32],
                        down_output: [1, 1, rows as i32, down.n as i32],
                        gate_shader: &gate_shader,
                        down: (
                            if down_subgroup {
                                0
                            } else {
                                down_partials as i32
                            },
                            &down_shader,
                        ),
                        outputs,
                    },
                )?
            } else if subgroup {
                builder::subgroup_matrix(api, activation, weights, output, &source)?
            } else {
                builder::packed_matrix(api, activation, weights, output, partials as i32, &source)?
            };
            Ok(CompiledTile {
                dimensions: [rows, columns],
                graph: DeviceGraph {
                    handle,
                    backend: Arc::clone(backend),
                },
                resident_weights: None,
            })
        }
    }

    fn swiglu_shader(width: usize, gate_start: usize, up_start: usize) -> String {
        let lane_math = packed_shader::SWIGLU_LANE;
        format!(
            r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= {width}) continue;
    int gate_index = {gate_start} + column;
    int up_index = {up_start} + column;
    float gate = args.projected.Read(row, 0, gate_index / 4)[gate_index % 4];
    float up = args.projected.Read(row, 0, up_index / 4)[up_index % 4];
    {lane_math}
  }}
  args.output.Write(result, row, 0, slice);
}}
"#
        )
    }

    pub(crate) fn slice_swish_shader(stage: &SliceSwish) -> String {
        let SliceSwish {
            start,
            width,
            divisor,
            ..
        } = *stage;
        format!(
            r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= {width}) continue;
    int source = {start} + column;
    float value = args.projected.Read(row, 0, source / 4)[source % 4] / {divisor:e}f;
    float e = exp(-abs(value));
    float activated = value >= 0.0f ? value / (1.0f + e) : (value * e) / (1.0f + e);
    if (ucl::Reinterpret<float, uint>(value) == 0xff800000u) activated = 0.0f;
    result[lane] = activated;
  }}
  args.output.Write(result, row, 0, slice);
}}
"#
        )
    }

    pub(crate) fn sigmoid_mean_shader(width: usize, groups: usize) -> String {
        format!(
            r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= {width}) continue;
    float sum = 0.0f;
    for (int group = 0; group < {groups}; ++group) {{
      int index = group * {width} + column;
      float value = args.down.Read(row, 0, index / 4)[index % 4];
      float e = exp(-abs(value));
      float gate = value >= 0.0f ? 1.0f / (1.0f + e) : e / (1.0f + e);
      float x = args.x.Read(row, 0, index / 4)[index % 4];
      sum += gate * x;
    }}
    result[lane] = sum / {groups}.0f;
  }}
  args.output.Write(result, row, 0, slice);
}}
"#
        )
    }

    fn join_projection_outputs(
        banks: &[Matrix],
        offsets: &[usize],
        stage: &ProjectionStage,
    ) -> String {
        let mut start = 0;
        let mut select = String::new();
        for (index, (bank, offset)) in banks.iter().zip(offsets).enumerate() {
            if !stage.retains_bank(index) {
                continue;
            }
            let end = start + bank.n;
            select.push_str(&format!(
                "if (column < {end}) {{ int source = {offset} + column - {start}; result[lane] = args.projected.Read(row, 0, source / 4)[source % 4]; }} else "
            ));
            start = end;
        }
        format!(
            r#"
MAIN_FUNCTION($0) {{
  int row = ucl::GetGlobalId<0>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= args.output.Channels()) continue;
    {select} {{ int source = column - {start}; result[lane] = args.down.Read(row, 0, source / 4)[source % 4]; }}
  }}
  args.output.Write(result, row, 0, slice);
}}
"#
        )
    }

    pub(crate) fn accepts(node: &Node) -> bool {
        matches(node) && Geometry::parse(node).is_ok()
    }

    pub(crate) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
        let geometry = Geometry::parse(node)?;
        if shapes.len() != geometry.banks.len() + 1
            || dtypes.len() != shapes.len()
            || dtypes[0] != DataType::Float32
            || shapes[0].last().and_then(|dim| dim.as_static()) != Some(geometry.depth)
            || geometry
                .banks
                .iter()
                .zip(shapes[1..].iter().zip(&dtypes[1..]))
                .any(|(bank, (shape, &dtype))| {
                    dtype != bank.weights
                        || !bank.weight_shape_matches(shape, |dim| dim.as_static())
                })
        {
            return Err(invalid(
                "parallel projections require FP32 [...,K] and one weight bank per output",
            ));
        }
        Ok(())
    }

    pub(crate) fn prepare(node: &Node, backend: Arc<Backend>) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ParallelPackedMatMul {
            geometry: Geometry::parse(node)?,
            backend,
            compiled: Mutex::new([None, None, None]),
            immutable_weights: false,
        }))
    }

    struct ParallelPackedMatMul {
        geometry: Geometry,
        backend: Arc<Backend>,
        compiled: Mutex<[Option<CompiledTile>; 3]>,
        immutable_weights: bool,
    }

    impl Kernel for ParallelPackedMatMul {
        fn set_constant_inputs(&mut self, constants: &[bool]) {
            self.immutable_weights = constants.len() == self.geometry.banks.len() + 1
                && constants[1..].iter().all(|&immutable| immutable);
        }

        fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
            let geometry = &self.geometry;
            let Some((activation, banks)) = inputs.split_first() else {
                return Err(invalid("parallel projection is missing its activation"));
            };
            let Some((&depth, leading)) = activation.shape.split_last() else {
                return Err(invalid(
                    "parallel projection activation requires a final K axis",
                ));
            };
            if depth != geometry.depth
                || banks.len() != geometry.banks.len()
                || outputs.len() != geometry.output_widths.len()
                || activation.dtype != DataType::Float32
                || inputs.iter().any(|input| {
                    input.is_absent()
                        || !input.is_contiguous()
                        || !input.device.is_host_accessible()
                })
                || banks.iter().zip(&geometry.banks).any(|(input, bank)| {
                    input.dtype != bank.weights
                        || !bank.weight_shape_matches(input.shape, |&dim| Some(dim))
                })
                || outputs
                    .iter()
                    .zip(&geometry.output_widths)
                    .any(|(output, &width)| {
                        output.dtype != DataType::Float32
                            || output.is_absent()
                            || !output.is_contiguous()
                            || !output.device.is_host_accessible()
                            || output.shape.split_last() != Some((&width, leading))
                    })
            {
                return Err(invalid(
                    "parallel projection tensors do not match the compiled dense host geometry",
                ));
            }
            for input in inputs {
                input.validate()?;
            }
            for output in outputs.iter() {
                output.validate()?;
            }
            let rows = onnx_runtime_ir::checked_numel(leading)
                .ok_or_else(|| invalid("parallel projection row count overflows"))?;
            if rows == 0 {
                return Ok(());
            }
            if activation.byte_size() > isize::MAX as usize
                || outputs
                    .iter()
                    .any(|out| out.byte_size() > isize::MAX as usize)
            {
                return Err(invalid(
                    "parallel projection tensor exceeds the addressable host span",
                ));
            }
            // SAFETY: validated dense views cover the full bounded bank byte spans.
            let weights: Vec<_> = banks
                .iter()
                .map(|bank| unsafe {
                    std::slice::from_raw_parts(bank.data_ptr::<u8>(), bank.byte_size())
                })
                .collect();
            let columns: usize = geometry.output_widths.iter().sum();
            let separate = matches!(geometry.stage, Some(ProjectionStage::SliceSwish(_)));
            let mut joined_output = if separate {
                Vec::new()
            } else {
                vec![0.0f32; rows.min(ROW_TILE) * columns]
            };
            let mut staged_bank = None;
            let mut compiled = self
                .compiled
                .lock()
                .map_err(|_| invalid("parallel projection cache is poisoned"))?;
            for row in (0..rows).step_by(ROW_TILE) {
                let count = ROW_TILE.min(rows - row);
                // SAFETY: the validated dense activation spans the selected row tile.
                let activation = WordInput::new(unsafe {
                    std::slice::from_raw_parts(
                        activation.data_ptr::<u8>().add(row * depth * 4),
                        count * depth * 4,
                    )
                });
                // A prefill tail can have one row too, but only decode retains its dedicated slot.
                let slot =
                    if rows == 1 && self.immutable_weights && self.backend.supports_filled_run() {
                        &mut compiled[2]
                    } else {
                        &mut compiled[usize::from(count != ROW_TILE)]
                    };
                if slot.as_ref().is_none_or(|tile| tile.dimensions[0] != count) {
                    *slot = Some(geometry.compile(&self.backend, count, columns)?);
                }
                let tile = slot.as_mut().expect("tile was compiled");
                let mut run = |destinations: &[*mut c_void]| -> Result<()> {
                    let graph = &tile.graph;
                    let mut error = [0; 1024];
                    let mut sources = [activation.as_ptr().cast(), std::ptr::null()];
                    if graph.backend.supports_filled_run() {
                        let mut transient = None;
                        let mut fill = FillWeights {
                            banks: &weights,
                            resident: if self.immutable_weights {
                                &mut tile.resident_weights
                            } else {
                                &mut transient
                            },
                        };
                        // SAFETY: buffers and the callback context remain valid through the synchronous run.
                        let status = unsafe {
                            graph.handle.run_filled(
                                &sources,
                                destinations,
                                1,
                                Some(fill_weights),
                                (&mut fill as *mut FillWeights<'_>).cast(),
                                &mut error,
                            )
                        };
                        match status {
                            0 => return Ok(()),
                            2 => {}
                            _ => {
                                return Err(diagnostic("execute parallel projection", &error));
                            }
                        }
                    }
                    let bank = staged_bank.get_or_insert_with(|| {
                        let len: usize = weights.iter().map(|bank| bank.len()).sum();
                        let mut words = vec![0u32; len.div_ceil(4)];
                        // SAFETY: the initialized vector spans the full bank and final word padding.
                        let output = unsafe {
                            std::slice::from_raw_parts_mut(
                                words.as_mut_ptr().cast::<u8>(),
                                words.len() * 4,
                            )
                        };
                        copy_banks(&weights, output);
                        words
                    });
                    sources[1] = bank.as_ptr().cast();
                    // SAFETY: input and output pointers match the compiled ports and remain live.
                    let status = unsafe { graph.handle.run(&sources, destinations, &mut error) };
                    if status == 0 {
                        Ok(())
                    } else {
                        Err(diagnostic("execute parallel projection", &error))
                    }
                };
                if separate {
                    let [first, down] = outputs else {
                        return Err(invalid("separate projection requires two output buffers"));
                    };
                    let first_width = geometry.output_widths[0];
                    let down_width = geometry.output_widths[1];
                    // SAFETY: validation proved the contiguous, disjoint output
                    // views include these complete row spans. The synchronous
                    // backend does not retain either pointer.
                    unsafe {
                        with_word_output(
                            first.data_ptr_mut::<u8>().add(row * first_width * 4),
                            count * first_width * 4,
                            |first| {
                                with_word_output(
                                    down.data_ptr_mut::<u8>().add(row * down_width * 4),
                                    count * down_width * 4,
                                    |down| run(&[first.cast(), down.cast()]),
                                )
                            },
                        )?;
                    }
                    continue;
                }
                run(&[joined_output.as_mut_ptr().cast()])?;
                for (local_row, joined) in joined_output[..count * columns]
                    .chunks_exact(columns)
                    .enumerate()
                {
                    let mut offset = 0;
                    for (output, &width) in outputs.iter_mut().zip(&geometry.output_widths) {
                        let source = &joined[offset..offset + width];
                        let start = (row + local_row) * width * 4;
                        // SAFETY: the staging row is disjoint from every validated dense output.
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                source.as_ptr().cast::<u8>(),
                                output.data_ptr_mut::<u8>().add(start),
                                width * 4,
                            );
                        }
                        offset += width;
                    }
                }
            }
            EXECUTIONS.fetch_add(outputs.len(), Ordering::Relaxed);
            Ok(())
        }
    }
}
