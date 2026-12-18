//! Dense GGUF and half-weight projections with bounded GPU tile imports.

use std::ffi::c_void;
use std::sync::{
    Arc, Mutex,
    atomic::{AtomicUsize, Ordering},
};

use nxrt_ep_api::{EpError, Kernel, Result, TensorMut, TensorView};
use nxrt_ir::{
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
pub(crate) const HALF_VALUES_PER_PARTIAL: usize = 128;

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
    node.domain() == RUNTIME_DOMAIN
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
            if nxrt_ir::packed_matmul::half_output_dtype(node).map_err(invalid)?
                != DataType::Float32
            {
                return Err(invalid(
                    "expected FLOAT output for TransposedHalfMatMul on ML Drift",
                ));
            }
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

pub(super) fn accepts_dtypes(node: &Node, dtypes: &[DataType]) -> bool {
    let Ok(matrix) = Matrix::from_node(node) else {
        return false;
    };
    matches(node)
        && matches!(node.inputs(), [Some(_), Some(_)])
        && matches!(node.outputs(), [Some(_)])
        && dtypes == [DataType::Float32, matrix.weights]
}

pub(super) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
    let matrix = Matrix::from_node(node)?;
    if !matches!(node.inputs(), [Some(_), Some(_)])
        || !matches!(node.outputs(), [Some(_)])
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

/// Emit a compressed projection into its caller's whole-device graph.
/// The weight port retains its original GGUF bytes, viewed as little-endian words.
pub(crate) fn accepts_graph(node: &Node) -> bool {
    matches(node)
        && Matrix::from_node(node).is_ok_and(|m| {
            m.weights != DataType::Float32
                && (m.n * m.row_bytes).is_multiple_of(4)
                && m.format.is_none_or(|f| !packed_codecs::iq::needs_grid(f))
        })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph(
    builder: &mut crate::drift::builder::Builder,
    node: &Node,
    activation: &crate::drift::builder::Value,
    weights: &crate::drift::builder::Value,
    input_shape: &[usize],
    weight_info: (DataType, &[usize]),
    output_shape: &[usize],
    subgroup: bool,
    head_view: Option<[i32; 3]>,
) -> Result<crate::drift::builder::Value> {
    emit_graph_with_gate(
        builder,
        node,
        activation,
        weights,
        input_shape,
        weight_info,
        output_shape,
        subgroup,
        head_view,
        None,
        None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_with_gate(
    builder: &mut crate::drift::builder::Builder,
    node: &Node,
    activation: &crate::drift::builder::Value,
    weights: &crate::drift::builder::Value,
    input_shape: &[usize],
    (weight_dtype, weight_shape): (DataType, &[usize]),
    output_shape: &[usize],
    subgroup: bool,
    head_view: Option<[i32; 3]>,
    scalar_sigmoid_gate: Option<&crate::drift::builder::Value>,
    input_gate: Option<&crate::drift::builder::Value>,
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let matrix = Matrix::from_node(node)?;
    let Some((&depth, prefix)) = input_shape.split_last() else {
        return Err(invalid(
            "whole-graph projection needs an activation channel axis",
        ));
    };
    let rows =
        nxrt_ir::checked_numel(prefix).ok_or_else(|| invalid("activation row count overflows"))?;
    let Some((&columns, output_prefix)) = output_shape.split_last() else {
        return Err(invalid(
            "whole-graph projection needs an output channel axis",
        ));
    };
    if matrix.weights != weight_dtype
        || !matrix.weight_shape_matches(weight_shape, |&dim| Some(dim))
        || depth != matrix.k
        || columns != matrix.n
        || prefix != output_prefix
        || rows == 0
    {
        return Err(invalid(
            "whole-graph projection weight metadata, input and output shapes must agree",
        ));
    }
    let weight_bytes = matrix.row_bytes * matrix.n;
    if weight_bytes > (i32::MAX - 48) as usize {
        return Err(invalid(
            "packed weight byte offsets exceed shader indexing capacity",
        ));
    }
    let wire_words = i32::try_from(weight_bytes / 4)
        .map_err(|_| invalid("packed word count exceeds GPU limits"))?;
    if weight_bytes % 4 != 0 || weights.shape() != [1, 1, 1, wire_words] {
        return Err(invalid(
            "whole-graph weight port must preserve the exact word-aligned input bytes",
        ));
    }
    let activation_wire =
        super::bhwc(&[rows, depth]).ok_or_else(|| invalid("activation exceeds GPU limits"))?;
    let output_wire =
        super::bhwc(&[rows, columns]).ok_or_else(|| invalid("output exceeds GPU limits"))?;
    let output_shape =
        super::bhwc(output_shape).ok_or_else(|| invalid("output rank exceeds GPU limits"))?;
    let (activation, direct_act_layout) = if let Some([groups, channels, width]) = head_view {
        let heads = groups
            .checked_mul(channels)
            .filter(|&heads| {
                groups > 1
                    && channels > 1
                    && width > 0
                    && width % 4 == 0
                    && heads
                        .checked_mul(width)
                        .is_some_and(|count| count as usize == depth)
            })
            .ok_or_else(|| invalid("head view geometry does not match the projection width"))?;
        if rows != 1
            || matrix.weights != DataType::Uint8
            || activation.shape() != [1, 1, heads, width]
        {
            return Err(invalid(
                "head view requires a single Q8_0 activation row in dense head storage",
            ));
        }
        (activation.clone(), None)
    } else if input_gate.is_some() && rows == 1 && matrix.weights == DataType::Uint8 {
        let stored = activation.storage_view()?;
        match stored.shape() {
            [1, heads, 1, head_w]
                if head_w > 0
                    && head_w % 4 == 0
                    && heads.checked_mul(head_w) == Some(depth as i32) =>
            {
                (stored, Some((true, head_w / 4)))
            }
            [1, 1, heads, head_w]
                if head_w > 0
                    && head_w % 4 == 0
                    && heads.checked_mul(head_w) == Some(depth as i32) =>
            {
                (stored, Some((false, head_w / 4)))
            }
            _ => (builder.reshape(activation, activation_wire)?, None),
        }
    } else {
        (builder.reshape(activation, activation_wire)?, None)
    };
    if matrix.weights != DataType::Uint8 {
        let result = if rows == 1 && depth.is_multiple_of(8) && subgroup {
            // Single-dispatch subgroup-parallel BF16/F16 GEMV: each 32-lane
            // simdgroup computes four output columns (one float4 slice) while
            // reading x once and loading 16-byte (8-element) weight vectors.
            let slices = columns.div_ceil(4);
            let vec8 = depth / 8;
            let sg_per_slice = if slices >= 512 || vec8 < 64 {
                1usize
            } else if slices < 128 && vec8 >= 256 && builder.supports_x_workgroup(256)? {
                8
            } else if slices < 128 && vec8 >= 128 && builder.supports_x_workgroup(128)? {
                4
            } else if builder.supports_x_workgroup(64)? {
                2
            } else {
                1
            };
            let (launch, group, source) = if sg_per_slice == 1 {
                let sg_per_wg = if slices >= 4 && builder.supports_x_workgroup(128)? {
                    4usize
                } else {
                    1usize
                };
                let wg_threads = (sg_per_wg * 32) as u32;
                let groups_z = slices.div_ceil(sg_per_wg) as u32;
                (
                    Some([wg_threads, 1, groups_z]),
                    Some([wg_threads, 1, 1]),
                    metal_half_gemv_4col(matrix.weights, columns, depth, sg_per_wg),
                )
            } else {
                let wg_threads = (sg_per_slice * 32) as u32;
                (
                    Some([wg_threads, 1, slices as u32]),
                    Some([wg_threads, 1, 1]),
                    metal_half_gemv_4col_split(matrix.weights, columns, depth, sg_per_slice),
                )
            };
            // SAFETY: metal_half_gemv reads one activation row and indexes only
            // validated word-aligned packed BF16/F16 weight extents.
            unsafe {
                builder.shader(
                    &source,
                    &[(c"x", &activation), (c"weights", weights)],
                    &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                    launch,
                    group,
                )
            }?[0]
                .clone()
        } else if rows == 1 && depth.is_multiple_of(4) {
            let partials = depth.div_ceil(HALF_VALUES_PER_PARTIAL).min(MAX_PARTIALS);
            // The native sum combines sixteen partials in increasing order.
            // Keep those partials local for narrow, otherwise dispatch-bound projections.
            let fused = partials == 16
                && columns.div_ceil(4) <= 32
                && subgroup
                && builder.supports_x_workgroup(16)?;
            let partial_shape = [
                1,
                if fused { 1 } else { partials as i32 },
                1,
                columns as i32,
            ];
            let launch = fused.then_some([16, 1, columns.div_ceil(4) as u32]);
            let group = fused.then_some([16, 1, 1]);
            // SAFETY: half_dot reads one row and indexes only validated packed words.
            let partial = unsafe {
                builder.shader(
                    &half_dot(matrix.weights, columns, depth, partials, fused, subgroup),
                    &[(c"x", &activation), (c"weights", weights)],
                    &[(c"output", Tensor::new(partial_shape, Scalar::F32)?)],
                    launch,
                    group,
                )
            }?;
            if fused || partials == 1 {
                partial[0].clone()
            } else {
                builder.reduce(crate::drift::builder::Reduction::Sum, &partial[0], 1 << 1)?
            }
        } else if subgroup
            && (2..=8).contains(&rows)
            && depth.is_multiple_of(8)
            && builder.supports_x_workgroup(32)?
        {
            // Small-M BF16/F16 weight-reusing GEMM (for speculative verify S=2..8):
            // each 32-lane simdgroup owns 4 columns and reuses every 16-byte weight
            // load across all `rows` tokens, with K-split for narrow matrices.
            let slices = columns.div_ceil(4);
            let vec8 = depth / 8;
            let sg_per_slice = if slices >= 256 || vec8 < 32 {
                1usize
            } else if slices < 128 && vec8 >= 256 && builder.supports_x_workgroup(256)? {
                8
            } else if slices <= 128 && vec8 >= 128 && builder.supports_x_workgroup(128)? {
                4
            } else if builder.supports_x_workgroup(64)? {
                2
            } else {
                1
            };
            let (launch, group, source) = if sg_per_slice == 1 {
                let sg_per_wg = if slices >= 4 && builder.supports_x_workgroup(128)? {
                    4usize
                } else {
                    1usize
                };
                let wg_threads = (sg_per_wg * 32) as u32;
                (
                    Some([wg_threads, 1, slices.div_ceil(sg_per_wg) as u32]),
                    Some([wg_threads, 1, 1]),
                    metal_half_gemm_small_m(matrix.weights, rows, columns, depth, sg_per_wg, 1),
                )
            } else {
                let wg_threads = (sg_per_slice * 32) as u32;
                (
                    Some([wg_threads, 1, slices as u32]),
                    Some([wg_threads, 1, 1]),
                    metal_half_gemm_small_m(matrix.weights, rows, columns, depth, 1, sg_per_slice),
                )
            };
            // SAFETY: validated packed BF16/F16 weight layout and 8-aligned depth.
            unsafe {
                builder.shader(
                    &source,
                    &[(c"x", &activation), (c"weights", weights)],
                    &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                    launch,
                    group,
                )
            }?[0]
                .clone()
        } else if subgroup
            && (2..=3).contains(&rows)
            && depth.is_multiple_of(4)
            && builder.supports_x_workgroup(32)?
        {
            // Reuse each weight vector across the short row tile while
            // accumulating in the order of the native F32 convolution.
            // SAFETY: every workgroup owns output slices across all input
            // rows, and the aligned packed weight layout was validated above.
            unsafe {
                builder.shader(
                    &half_short_prefill(matrix.weights, columns, depth, rows),
                    &[(c"x", &activation), (c"weights", weights)],
                    &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                    Some([32, 1, columns.div_ceil(32) as u32]),
                    Some([32, 1, 1]),
                )
            }?[0]
                .clone()
        } else if subgroup
            && rows >= 4
            && depth.is_multiple_of(32)
            && columns >= 8
            && builder.supports_x_workgroup(128)?
        {
            let tensor_ops = builder.supports_tensor_ops()?;
            if tensor_ops
                && let Some(x_packed) =
                    builder.pack_half_rowmajor(&activation, matrix.weights, rows, depth)?
            {
                let split_k: usize = if depth >= 8192
                    && rows <= 64
                    && columns >= 32
                    && columns.is_multiple_of(32)
                    && (rows.div_ceil(64) * columns.div_ceil(32)) <= 256
                {
                    if depth.is_multiple_of(3072) {
                        3
                    } else if depth.is_multiple_of(4096) {
                        4
                    } else if depth.is_multiple_of(2048) {
                        2
                    } else {
                        1
                    }
                } else {
                    1
                };
                let split_words = if split_k > 1 {
                    split_k
                        .checked_mul(rows)
                        .and_then(|v| v.checked_mul(columns))
                        .and_then(|v| i32::try_from(v).ok())
                } else {
                    None
                };
                if let Some(partial_words) = split_words {
                    let tile_m = if rows >= 48 { 64 } else { 32 };
                    let row_tiles = rows.div_ceil(tile_m);
                    let col_tiles = columns.div_ceil(32);
                    let k_chunk = depth / split_k;
                    let mm_source = metal_half_gemm_m4_direct_splitk(
                        matrix.weights,
                        rows,
                        columns,
                        depth,
                        tile_m,
                        row_tiles,
                        k_chunk,
                    );
                    // SAFETY: `x_packed`, `weights`, and `partial` are contiguous
                    // flat buffers covering `[rows, depth]`, `[columns, depth]`,
                    // and `[split_k, rows, columns]` respectively (`columns % 32 == 0`).
                    let partial = unsafe {
                        builder.shader(
                            &mm_source,
                            &[(c"x", &x_packed), (c"weights", weights)],
                            &[(
                                c"output",
                                Tensor::new([1, 1, 1, partial_words], Scalar::F32)?,
                            )],
                            Some([128, (split_k * row_tiles) as u32, col_tiles as u32]),
                            Some([128, 1, 1]),
                        )
                    }?[0]
                        .clone();
                    let slices = columns / 4;
                    let red_wg = if slices >= 256 && builder.supports_x_workgroup(256)? {
                        256usize
                    } else {
                        128usize
                    };
                    let red_source = metal_half_gemm_splitk_reduce(rows, slices, split_k, red_wg);
                    // SAFETY: reduces `split_k` contiguous `[rows, slices]` float4
                    // slices from `partial` into `args.output` `[1, 1, rows, columns]`.
                    unsafe {
                        builder.shader(
                            &red_source,
                            &[(c"partial", &partial)],
                            &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                            Some([red_wg as u32, rows as u32, slices.div_ceil(red_wg) as u32]),
                            Some([red_wg as u32, 1, 1]),
                        )
                    }?[0]
                        .clone()
                } else {
                    let (tile_m, tile_n) = if rows >= 128 && columns >= 64 {
                        (64usize, 64usize)
                    } else if rows >= 48 && columns >= 32 {
                        (64usize, 32usize)
                    } else {
                        (32usize, 32usize)
                    };
                    let row_tiles = rows.div_ceil(tile_m) as u32;
                    let col_tiles = columns.div_ceil(tile_n) as u32;
                    let source = metal_half_gemm_m4_direct(
                        matrix.weights,
                        rows,
                        columns,
                        depth,
                        tile_m,
                        tile_n,
                    );
                    // SAFETY: `x_packed` and `weights` are contiguous row-major
                    // BF16/FP16 buffers with bounds clamped via `dextents`.
                    unsafe {
                        builder.shader(
                            &source,
                            &[(c"x", &x_packed), (c"weights", weights)],
                            &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                            Some([128, row_tiles, col_tiles]),
                            Some([128, 1, 1]),
                        )
                    }?[0]
                        .clone()
                }
            } else {
                let use_m4_32x32 = tensor_ops && (rows.div_ceil(64) * columns.div_ceil(64)) < 256;
                let (row_tiles, col_tiles, source) = if use_m4_32x32 {
                    (
                        rows.div_ceil(32) as u32,
                        columns.div_ceil(32) as u32,
                        metal_half_gemm_m4_32x32(matrix.weights, rows, columns, depth / 32),
                    )
                } else if tensor_ops {
                    (
                        rows.div_ceil(64) as u32,
                        columns.div_ceil(64) as u32,
                        metal_half_gemm_m4_64x64(matrix.weights, rows, columns, depth / 32),
                    )
                } else {
                    (
                        rows.div_ceil(64) as u32,
                        columns.div_ceil(32) as u32,
                        metal_half_gemm_simdgroup_64x32(matrix.weights, rows, columns, depth / 32),
                    )
                };
                // SAFETY: validated packed BF16/F16 weight layout and aligned depth.
                unsafe {
                    builder.shader(
                        &source,
                        &[(c"x", &activation), (c"weights", weights)],
                        &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                        Some([128, row_tiles, col_tiles]),
                        Some([128, 1, 1]),
                    )
                }?[0]
                    .clone()
            }
        } else if subgroup
            && rows >= 4
            && depth.is_multiple_of(8)
            && columns < 8
            && builder.supports_x_workgroup(128)?
        {
            let row_groups = rows.div_ceil(4) as u32;
            let source = metal_half_gemm_narrow(matrix.weights, rows, columns, depth);
            // SAFETY: validated packed BF16/F16 weight layout and aligned depth.
            unsafe {
                builder.shader(
                    &source,
                    &[(c"x", &activation), (c"weights", weights)],
                    &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                    Some([128, row_groups, 1]),
                    Some([128, 1, 1]),
                )
            }?[0]
                .clone()
        } else {
            // SAFETY: half_transpose emits a checked [K,N] matrix from the validated packed words.
            let rhs = unsafe {
                builder.shader(
                    &half_transpose(matrix.weights, depth),
                    &[(c"weights", weights)],
                    &[(
                        c"output",
                        Tensor::new([1, 1, depth as i32, columns as i32], Scalar::F32)?,
                    )],
                    None,
                    None,
                )
            }?;
            builder.matmul(&activation, &rhs[0])?
        };
        return builder.reshape(&result, output_shape);
    }
    let format = matrix.format.unwrap_or(Format::Q8_0);
    if format != Format::Q8_0 {
        if head_view.is_some() || input_gate.is_some() || scalar_sigmoid_gate.is_some() {
            return Err(invalid("fused head/gate projections require Q8_0 format"));
        }
        let (block, _) = format.block();
        let blocks = depth / block;
        // Original Q4_0 blocks also support multiple independent input rows.
        if subgroup
            && ((format == Format::Q4_0 && rows <= 65535)
                || (rows == 1 && matches!(format, Format::Q4K | Format::Q6K)))
            && builder.supports_x_workgroup(32)?
        {
            let slices = columns.div_ceil(4);
            let sg_per_wg = projection_subgroups(builder, format, rows, slices)?;
            let wg_threads = (sg_per_wg * 32) as u32;
            let groups_z = slices.div_ceil(sg_per_wg) as u32;
            let source = if format == Format::Q4_0 {
                metal_q4_0_projection(columns, blocks, sg_per_wg, false)
            } else if format == Format::Q4K {
                metal_q4k_gemv_4col(columns, blocks, matrix.row_bytes, sg_per_wg)
            } else {
                metal_q6k_gemv_4col(columns, blocks, matrix.row_bytes, sg_per_wg)
            };
            // SAFETY: reads validated `[1, 1, rows, depth]` FP32 activations and exact
            // block-aligned packed Q4_0/Q4_K/Q6_K weights (`columns * row_bytes`).
            let result = unsafe {
                builder.shader(
                    &source,
                    &[(c"x", &activation), (c"weights", weights)],
                    &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                    Some([wg_threads, rows as u32, groups_z]),
                    Some([wg_threads, 1, 1]),
                )
            }?;
            return builder.reshape(&result[0], output_shape);
        }
        let blocks_per_partial = (32 * BLOCKS_PER_PARTIAL / block).max(1);
        let partials = blocks.div_ceil(blocks_per_partial).min(MAX_PARTIALS);
        let use_subgroup =
            rows == 1 && partials > 1 && subgroup && builder.supports_x_workgroup(32)?;
        let source = projection_shader(
            columns,
            blocks,
            partials,
            use_subgroup,
            &codec_dot(format, matrix.row_bytes),
        );
        let (out_desc, grid, group) = if use_subgroup {
            (
                Tensor::new(output_wire, Scalar::F32)?,
                Some([32, rows as u32, columns.div_ceil(4) as u32]),
                Some([32, 1, 1]),
            )
        } else {
            (
                Tensor::new(
                    [1, partials as i32, rows as i32, columns as i32],
                    Scalar::F32,
                )?,
                None,
                None,
            )
        };
        // SAFETY: projection_shader reads validated `[1, 1, rows, depth]` activations and
        // exact block-aligned packed GGUF weights.
        let partial = unsafe {
            builder.shader(
                &source,
                &[(c"x", &activation), (c"weights", weights)],
                &[(c"output", out_desc)],
                grid,
                group,
            )
        }?;
        let result = if use_subgroup || partials == 1 {
            partial[0].clone()
        } else {
            builder.reduce(crate::drift::builder::Reduction::Sum, &partial[0], 1 << 1)?
        };
        return builder.reshape(&result, output_shape);
    }
    let (block, block_bytes) = Format::Q8_0.block();
    let blocks = depth / block;
    // Multi-token prefill: tile `tile_m = rows.min(8)` tokens per 32-lane
    // simdgroup so every 4-lane coalesced `packed_ushort4` Q8_0 weight load
    // is reused up to 8x across tokens with bit-identical FMA ordering.
    if subgroup
        && rows >= 64
        && columns >= 16
        && head_view.is_none()
        && input_gate.is_none()
        && scalar_sigmoid_gate.is_none()
        && builder.supports_x_workgroup(128)?
    {
        let tensor_ops = builder.supports_tensor_ops()?;
        let use_m4_32x32 = tensor_ops && (rows.div_ceil(64) * columns.div_ceil(64)) < 256;
        let (row_tiles, col_tiles, source) = if use_m4_32x32 {
            (
                rows.div_ceil(32) as u32,
                columns.div_ceil(32) as u32,
                metal_q8_gemm_m4_32x32(rows, columns, blocks),
            )
        } else if tensor_ops {
            (
                rows.div_ceil(64) as u32,
                columns.div_ceil(64) as u32,
                metal_q8_gemm_m4_64x64(rows, columns, blocks),
            )
        } else if rows >= 96 {
            (
                rows.div_ceil(64) as u32,
                columns.div_ceil(32) as u32,
                metal_q8_gemm_simdgroup_64x32(rows, columns, blocks),
            )
        } else {
            (0, 0, String::new())
        };
        if col_tiles > 0 {
            // SAFETY: validated dense Q8_0 weight layout and row/column extents.
            let result = unsafe {
                builder.shader(
                    &source,
                    &[(c"x", &activation), (c"weights", weights)],
                    &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                    Some([128, row_tiles, col_tiles]),
                    Some([128, 1, 1]),
                )
            }?;
            return builder.reshape(&result[0], output_shape);
        }
    }
    if subgroup && rows >= 2 && head_view.is_none() && input_gate.is_none() {
        let tile_m = rows.min(4);
        let row_tiles = rows.div_ceil(tile_m);
        let slices = columns.div_ceil(4);
        let has_gate = scalar_sigmoid_gate.is_some();
        let sg_per_slice = if row_tiles > 1 || slices > 256 || blocks < 32 {
            1usize
        } else if slices < 128 && blocks >= 256 && builder.supports_x_workgroup(256)? {
            8
        } else if slices <= 128 && blocks >= 128 && builder.supports_x_workgroup(128)? {
            4
        } else if builder.supports_x_workgroup(64)? {
            2
        } else {
            1
        };
        let (grid, group, source) = if sg_per_slice == 1 {
            let sg_per_wg = if slices >= 4 && builder.supports_x_workgroup(128)? {
                4usize
            } else {
                1usize
            };
            let wg_threads = (sg_per_wg * 32) as u32;
            let groups_z = slices.div_ceil(sg_per_wg) as u32;
            (
                Some([wg_threads, row_tiles as u32, groups_z]),
                Some([wg_threads, 1, 1]),
                metal_q8_gemm_prefill(rows, columns, blocks, tile_m, sg_per_wg, has_gate),
            )
        } else {
            let wg_threads = (sg_per_slice * 32) as u32;
            (
                Some([wg_threads, 1, slices as u32]),
                Some([wg_threads, 1, 1]),
                metal_q8_gemm_prefill_split(rows, columns, blocks, sg_per_slice, has_gate),
            )
        };
        let gate_wire = scalar_sigmoid_gate
            .map(|g| builder.reshape(g, [1, 1, rows as i32, 1]))
            .transpose()?;
        let mut ports = vec![(c"x", &activation), (c"weights", weights)];
        if let Some(ref g) = gate_wire {
            ports.push((c"gate", g));
        }
        // SAFETY: validated dense Q8_0 weight layout and row/column extents.
        let result = unsafe {
            builder.shader(
                &source,
                &ports,
                &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                grid,
                group,
            )
        }?;
        return builder.reshape(&result[0], output_shape);
    }
    // Spread each short row's packed dot across lanes. Larger tiles keep the
    // column-parallel path, which uses fewer workgroups per row.
    let ordered_rows = subgroup && (9..=ROW_TILE).contains(&rows);
    let subgroup = subgroup && rows <= 8;
    if subgroup && blocks > BLOCKS_PER_PARTIAL {
        // Each 32-lane simdgroup computes four output columns (one float4 slice)
        // in lockstep, reusing x across all four columns and loading Q8_0 weights
        // with packed_char4. Split K across 2 or 4 simdgroups when slices are few.
        let slices = columns.div_ceil(4);
        let sg_per_slice = if slices > 512 || blocks < 32 || (slices == 512 && blocks < 128) {
            1usize
        } else if slices < 128 && blocks >= 256 && builder.supports_x_workgroup(256)? {
            8
        } else if slices <= 128 && blocks >= 128 && builder.supports_x_workgroup(128)? {
            4
        } else if builder.supports_x_workgroup(64)? {
            2
        } else {
            1
        };
        let read_x_pair = if let Some([groups, channels, head_width]) = head_view {
            let head_slices = head_width / 4;
            format!(
                "int s0 = block * 8 + w_lane * 2; \
                 int h0 = s0 / {head_slices}; \
                 int sh0 = (h0 % {groups}) * {channels} + h0 / {groups}; \
                 float4 x0 = args.x.Read(sh0, 0, s0 % {head_slices}); \
                 int s1 = s0 + 1; \
                 int h1 = s1 / {head_slices}; \
                 int sh1 = (h1 % {groups}) * {channels} + h1 / {groups}; \
                 float4 x1 = args.x.Read(sh1, 0, s1 % {head_slices});"
            )
        } else if input_gate.is_some() {
            match direct_act_layout {
                Some((true, hs)) => format!(
                    "int s0 = block * 8 + w_lane * 2; int s1 = s0 + 1; \
                     float4 x0 = args.x.Read(0, s0 / {hs}, s0 % {hs}) * args.in_gate.Read(0, 0, s0); \
                     float4 x1 = args.x.Read(0, s1 / {hs}, s1 % {hs}) * args.in_gate.Read(0, 0, s1);"
                ),
                Some((false, hs)) => format!(
                    "int s0 = block * 8 + w_lane * 2; int s1 = s0 + 1; \
                     float4 x0 = args.x.Read(s0 / {hs}, 0, s0 % {hs}) * args.in_gate.Read(0, 0, s0); \
                     float4 x1 = args.x.Read(s1 / {hs}, 0, s1 % {hs}) * args.in_gate.Read(0, 0, s1);"
                ),
                None => "int s0 = block * 8 + w_lane * 2; int s1 = s0 + 1; \
                         float4 x0 = args.x.Read(row, 0, s0) * args.in_gate.Read(0, 0, s0); \
                         float4 x1 = args.x.Read(row, 0, s1) * args.in_gate.Read(0, 0, s1);"
                    .to_owned(),
            }
        } else {
            "int s0 = block * 8 + w_lane * 2; \
             float4 x0 = args.x.Read(row, 0, s0); \
             float4 x1 = args.x.Read(row, 0, s0 + 1);"
                .to_owned()
        };
        let has_gate = scalar_sigmoid_gate.is_some();
        let (grid, group, source) = if sg_per_slice == 1 {
            let sg_per_wg = if slices >= 4 && builder.supports_x_workgroup(128)? {
                4usize
            } else {
                1usize
            };
            let wg_threads = (sg_per_wg * 32) as u32;
            let groups_z = slices.div_ceil(sg_per_wg) as u32;
            (
                Some([wg_threads, rows as u32, groups_z]),
                Some([wg_threads, 1, 1]),
                metal_q8_4col(columns, blocks, sg_per_wg, &read_x_pair, has_gate),
            )
        } else {
            let wg_threads = (sg_per_slice * 32) as u32;
            (
                Some([wg_threads, rows as u32, slices as u32]),
                Some([wg_threads, 1, 1]),
                metal_q8_4col_split(columns, blocks, sg_per_slice, &read_x_pair, has_gate),
            )
        };
        let gate_wire = scalar_sigmoid_gate
            .map(|g| builder.reshape(g, [1, 1, rows as i32, 1]))
            .transpose()?;
        let in_gate_wire = input_gate
            .map(|ig| {
                let stored = ig.storage_view()?;
                if stored.shape() == [1, 1, 1, depth as i32] {
                    Ok(stored)
                } else {
                    builder.reshape(ig, [1, 1, 1, depth as i32])
                }
            })
            .transpose()?;
        let mut ports = vec![(c"x", &activation), (c"weights", weights)];
        if let Some(ref g) = gate_wire {
            ports.push((c"gate", g));
        }
        if let Some(ref ig) = in_gate_wire {
            ports.push((c"in_gate", ig));
        }
        // SAFETY: the shader is the in-tree Q8_0 4-column projection. Activation,
        // output, and original compressed weight extents were checked above.
        let result = unsafe {
            builder.shader(
                &source,
                &ports,
                &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
                grid,
                group,
            )
        }?;
        return builder.reshape(&result[0], output_shape);
    }
    let dot = if subgroup {
        // The 32-lane capability is provided by Metal. Its buffer handle
        // lets the shader read the original, half-aligned Q8_0 blocks.
        metal_q8_dot(blocks)
    } else {
        q8_bank(block_bytes, matrix.row_bytes, 0, "column")
    };
    let dot = if let Some([groups, channels, head_width]) = head_view {
        let slices = head_width / 4;
        dot.replace(
            "float4 x = args.x.Read(row, 0, block * 8 + word);",
            &format!(
                "int activation_slice = block * 8 + word; int head = activation_slice / {slices}; \
                 int source_head = (head % {groups}) * {channels} + head / {groups}; \
                 float4 x = args.x.Read(source_head, 0, activation_slice % {slices});"
            ),
        )
    } else {
        dot
    };
    let source = if ordered_rows {
        ordered_row_projection(columns, blocks, &dot)
    } else if subgroup && blocks <= BLOCKS_PER_PARTIAL {
        short_subgroup_projection(columns, blocks, &dot)
    } else {
        projection_shader(columns, blocks, 1, subgroup, &dot)
    };
    let group_width = 32;
    let grid = if ordered_rows {
        Some([(columns.next_multiple_of(32)) as u32, rows as u32, 1])
    } else {
        subgroup.then_some([group_width, rows as u32, columns.div_ceil(4) as u32])
    };
    let group = (subgroup || ordered_rows).then_some([group_width, 1, 1]);
    // SAFETY: the shader is the in-tree Q8_0 projection. Activation, output,
    // and original compressed weight extents were checked above.
    let result = unsafe {
        builder.shader(
            &source,
            &[(c"x", &activation), (c"weights", weights)],
            &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
            grid,
            group,
        )
    }?;
    builder.reshape(&result[0], output_shape)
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
        let rows = nxrt_ir::checked_numel(batch)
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
                        builder::codec_matrix(
                            api,
                            activation,
                            words,
                            output,
                            if subgroup { 0 } else { partials as i32 },
                            &source,
                            packed_codecs::iq::needs_grid(format),
                        )?
                    } else if row_count == 1 && k >= HALF_VALUES_PER_PARTIAL && k.is_multiple_of(4)
                    {
                        let half_partials = k.div_ceil(HALF_VALUES_PER_PARTIAL).min(MAX_PARTIALS);
                        builder::packed_matrix(
                            &self.backend.builder_api,
                            activation,
                            words,
                            output,
                            half_partials as i32,
                            &half_dot(self.matrix.weights, columns, k, half_partials, false, false),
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

// Single-row Q4_0 has no row parallelism or cross-slice sharing. Schedule
// each four-column slice independently so narrow projections can fan out.
// Keep the existing four-subgroup tiles for prefill and K-block formats.
fn projection_subgroups(
    builder: &crate::drift::builder::Builder,
    format: Format,
    rows: usize,
    slices: usize,
) -> Result<usize> {
    if (format == Format::Q4_0 && rows == 1) || slices < 4 || !builder.supports_x_workgroup(128)? {
        Ok(1)
    } else {
        Ok(4)
    }
}

// An original Q4_0 block is one half followed by 16 packed bytes.
// Four lanes split a block. The low nibbles encode elements 0..15,
// the high nibbles encode 16..31. Reuse both activation vectors across
// four output columns. packed_ushort2 only requires half alignment.
fn metal_q4_0_projection(columns: usize, blocks: usize, sg_per_wg: usize, swiglu: bool) -> String {
    // Both banks consume the same register-resident low/high activation vectors.
    let dot = |bank: &str, accumulator: &str| {
        format!(
            r#"{{
      device const Q4Block& block = {bank}[min(col+i, {columns}-1) * {blocks} + b];
      uchar4 codes = as_type<uchar4>(ushort2(block.values[lane & 3]));
      float4 low = float4(codes & uchar4(15)) - 8.0f;
      float4 high = float4(codes >> 4) - 8.0f;
      {accumulator}[i] = fma(float(block.scale), dot(low, lo) + dot(high, hi), {accumulator}[i]);
      }}"#
        )
    };
    let gate_dot = dot("weights", "acc");
    let (up_decl, up_dot, combine) = if swiglu {
        (
            r#"device const Q4Block* up = reinterpret_cast<device const Q4Block*>(args.up_weights.GetHandle());
  float4 up_acc = float4(0.0f);"#,
            dot("up", "up_acc"),
            r#"float4 other = float4(simd_sum(up_acc.x),simd_sum(up_acc.y),simd_sum(up_acc.z),simd_sum(up_acc.w));
  float4 e = exp(-abs(sum));
  float4 sig = select(e / (1.0f + e), 1.0f / (1.0f + e), sum >= 0.0f);
  sum = (sum * sig) * other;"#,
        )
    } else {
        ("", String::new(), "")
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q4Block {{ half scale; packed_ushort2 values[4]; }};
  int local = ucl::GetLocalId<0>();
  int lane = local & 31;
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + (local >> 5);
  int col = slice * 4;
  if (col >= {columns}) return;
  device const Q4Block* weights = reinterpret_cast<device const Q4Block*>(args.weights.GetHandle());
  {up_decl}
  float4 acc = float4(0.0f);
  for (int b = lane >> 2; b < {blocks}; b += 8) {{
    int offset = b * 8 + (lane & 3);
    float4 lo = args.x.Read(row, 0, offset);
    float4 hi = args.x.Read(row, 0, offset + 4);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {{
      {gate_dot}
      {up_dot}
    }}
  }}
  float4 sum = float4(simd_sum(acc.x),simd_sum(acc.y),simd_sum(acc.z),simd_sum(acc.w));
  {combine}
  if (lane == 0) {{
    if (col + 1 >= {columns}) sum.y = 0.0f;
    if (col + 2 >= {columns}) sum.z = 0.0f;
    if (col + 3 >= {columns}) sum.w = 0.0f;
    args.output.Write(sum, row, 0, slice);
  }}
}}
"#
    )
}

fn metal_q4k_gemv_4col(
    columns: usize,
    blocks: usize,
    row_bytes: usize,
    sg_per_wg: usize,
) -> String {
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int tid = ucl::GetLocalId<0>();
  int sg = tid >> 5;
  int lane = tid & 31;
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  int col0 = slice * 4;
  if (col0 >= {columns}) return;
  device const uchar* w_base = reinterpret_cast<device const uchar*>(args.weights.GetHandle());
  int g = lane >> 3;
  int j_idx = lane & 7;
  int j4 = j_idx * 4;
  int sub_lo = g * 2;
  int sub_hi = sub_lo + 1;
  int q_off = 16 + g * 32 + j4;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  int c0 = col0;
  int c1 = min(col0 + 1, {columns} - 1);
  int c2 = min(col0 + 2, {columns} - 1);
  int c3 = min(col0 + 3, {columns} - 1);
  device const uchar* r0 = w_base + (size_t)c0 * {row_bytes}u;
  device const uchar* r1 = w_base + (size_t)c1 * {row_bytes}u;
  device const uchar* r2 = w_base + (size_t)c2 * {row_bytes}u;
  device const uchar* r3 = w_base + (size_t)c3 * {row_bytes}u;
  for (int blk = 0; blk < {blocks}; ++blk) {{
    int x_base = blk * 64 + g * 16 + j_idx;
    float4 xl = args.x.Read(0, 0, x_base, 0);
    float4 xh = args.x.Read(0, 0, x_base + 8, 0);
    float sxl = xl.x + xl.y + xl.z + xl.w;
    float sxh = xh.x + xh.y + xh.z + xh.w;
    size_t boff = (size_t)blk * 144u;
    #define Q4K_COL(ROW_PTR, ACC) {{ \
      device const uchar* p = (ROW_PTR) + boff; \
      float d = float(*reinterpret_cast<device const half*>(p)); \
      float dm = float(*reinterpret_cast<device const half*>(p + 2)); \
      uint sl, ml, sh, mh; \
      if (g < 2) {{ \
        sl = p[4 + sub_lo] & 63u; ml = p[8 + sub_lo] & 63u; \
        sh = p[4 + sub_hi] & 63u; mh = p[8 + sub_hi] & 63u; \
      }} else {{ \
        int s0 = sub_lo - 4; int s1 = sub_hi - 4; \
        sl = (p[12 + s0] & 15u) | ((p[4 + s0] >> 6u) << 4u); \
        ml = (p[12 + s0] >> 4u) | ((p[8 + s0] >> 6u) << 4u); \
        sh = (p[12 + s1] & 15u) | ((p[4 + s1] >> 6u) << 4u); \
        mh = (p[12 + s1] >> 4u) | ((p[8 + s1] >> 6u) << 4u); \
      }} \
      uint q4 = *reinterpret_cast<device const uint*>(p + q_off); \
      float dl = float(q4 & 15u) * xl.x + float((q4 >> 8u) & 15u) * xl.y \
               + float((q4 >> 16u) & 15u) * xl.z + float((q4 >> 24u) & 15u) * xl.w; \
      float dh = float((q4 >> 4u) & 15u) * xh.x + float((q4 >> 12u) & 15u) * xh.y \
               + float((q4 >> 20u) & 15u) * xh.z + float((q4 >> 28u) & 15u) * xh.w; \
      (ACC) += d * (float(sl) * dl + float(sh) * dh) - dm * (float(ml) * sxl + float(mh) * sxh); \
    }}
    Q4K_COL(r0, acc0);
    Q4K_COL(r1, acc1);
    Q4K_COL(r2, acc2);
    Q4K_COL(r3, acc3);
    #undef Q4K_COL
  }}
  float4 res = float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
  if (lane == 0) {{
    args.output.Write(res, 0, 0, slice, 0);
  }}
}}
"#
    )
}

fn metal_q6k_gemv_4col(
    columns: usize,
    blocks: usize,
    row_bytes: usize,
    sg_per_wg: usize,
) -> String {
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int tid = ucl::GetLocalId<0>();
  int sg = tid >> 5;
  int lane = tid & 31;
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  int col0 = slice * 4;
  if (col0 >= {columns}) return;
  device const uchar* w_base = reinterpret_cast<device const uchar*>(args.weights.GetHandle());
  int g = lane >> 3;
  int j_idx = lane & 7;
  int j4 = j_idx * 4;
  int half_idx = g >> 1;
  uint nib_sh = uint((g & 1) * 4);
  uint qh_sh_a = uint((g & 1) * 4);
  uint qh_sh_b = qh_sh_a + 2u;
  int ql_off = half_idx * 64 + j4;
  int qh_off = 128 + half_idx * 32 + j4;
  int sc_a_off = 192 + g * 4 + (j4 >> 4);
  int sc_b_off = sc_a_off + 2;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  int c0 = col0;
  int c1 = min(col0 + 1, {columns} - 1);
  int c2 = min(col0 + 2, {columns} - 1);
  int c3 = min(col0 + 3, {columns} - 1);
  device const uchar* r0 = w_base + (size_t)c0 * {row_bytes}u;
  device const uchar* r1 = w_base + (size_t)c1 * {row_bytes}u;
  device const uchar* r2 = w_base + (size_t)c2 * {row_bytes}u;
  device const uchar* r3 = w_base + (size_t)c3 * {row_bytes}u;
  for (int blk = 0; blk < {blocks}; ++blk) {{
    int x_base = blk * 64 + g * 16 + j_idx;
    float4 xa = args.x.Read(0, 0, x_base, 0);
    float4 xb = args.x.Read(0, 0, x_base + 8, 0);
    size_t boff = (size_t)blk * 210u;
    #define Q6K_COL(ROW_PTR, ACC) {{ \
      device const uchar* p = (ROW_PTR) + boff; \
      float d = float(*reinterpret_cast<device const half*>(p + 208)); \
      float sca = float(as_type<char>(p[sc_a_off])); \
      float scb = float(as_type<char>(p[sc_b_off])); \
      device const uchar* qla = p + ql_off; \
      device const uchar* qlb = qla + 32; \
      device const uchar* qhp = p + qh_off; \
      float da = float(int(((qla[0] >> nib_sh) & 15u) | (((qhp[0] >> qh_sh_a) & 3u) << 4u)) - 32) * xa.x \
               + float(int(((qla[1] >> nib_sh) & 15u) | (((qhp[1] >> qh_sh_a) & 3u) << 4u)) - 32) * xa.y \
               + float(int(((qla[2] >> nib_sh) & 15u) | (((qhp[2] >> qh_sh_a) & 3u) << 4u)) - 32) * xa.z \
               + float(int(((qla[3] >> nib_sh) & 15u) | (((qhp[3] >> qh_sh_a) & 3u) << 4u)) - 32) * xa.w; \
      float db = float(int(((qlb[0] >> nib_sh) & 15u) | (((qhp[0] >> qh_sh_b) & 3u) << 4u)) - 32) * xb.x \
               + float(int(((qlb[1] >> nib_sh) & 15u) | (((qhp[1] >> qh_sh_b) & 3u) << 4u)) - 32) * xb.y \
               + float(int(((qlb[2] >> nib_sh) & 15u) | (((qhp[2] >> qh_sh_b) & 3u) << 4u)) - 32) * xb.z \
               + float(int(((qlb[3] >> nib_sh) & 15u) | (((qhp[3] >> qh_sh_b) & 3u) << 4u)) - 32) * xb.w; \
      (ACC) += d * (sca * da + scb * db); \
    }}
    Q6K_COL(r0, acc0);
    Q6K_COL(r1, acc1);
    Q6K_COL(r2, acc2);
    Q6K_COL(r3, acc3);
    #undef Q6K_COL
  }}
  float4 res = float4(simd_sum(acc0), simd_sum(acc1), simd_sum(acc2), simd_sum(acc3));
  if (lane == 0) {{
    args.output.Write(res, 0, 0, slice, 0);
  }}
}}
"#
    )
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

fn ordered_row_projection(columns: usize, blocks: usize, dot: &str) -> String {
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int column = ucl::GetGlobalId<0>();
  int row = ucl::GetGlobalId<1>();
  int local = ucl::GetLocalId<0>();
  int leader = (local / 4) * 4;
  int first_block = 0;
  int last_block = {blocks};
  const int step = 1;
  float total = 0.0f;
  if (column < {columns}) {{
    {dot}
  }}
  float4 result;
  result.x = total;
  result.y = ucl::SubGroupShuffleDown(total, 1u);
  result.z = ucl::SubGroupShuffleDown(total, 2u);
  result.w = ucl::SubGroupShuffleDown(total, 3u);
  if (local == leader && column < {columns}) args.output.Write(result, row, 0, column / 4);
}}
"#
    )
}

fn metal_q8_gemm_simdgroup_64x32(rows: usize, columns: usize, blocks: usize) -> String {
    let last_col = columns - 1;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  threadgroup float As[64][36];
  threadgroup float Bs[32][36];
  int local = ucl::GetLocalId<0>();
  int sg = local >> 5;
  int row0 = ucl::GetGroupId<1>() * 64;
  int col0 = ucl::GetGroupId<2>() * 32;
  int a_row = local >> 2;
  int a_vec = local & 3;
  int b_col = local >> 2;
  int w_lane = local & 3;
  int r_in0 = row0 + a_row;
  int r_in1 = row0 + a_row + 32;
  int c_clamped = min(col0 + b_col, {last_col});
  bool c_valid = (col0 + b_col) < {columns};
  device const Q8Block* weights =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* w_col = weights + c_clamped * {blocks};
  simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
  simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
  int ak = a_vec * 8;
  int kb = w_lane * 8;
  for (int block = 0; block < {blocks}; ++block) {{
    int k_slice = block * 8 + a_vec * 2;
    float4 x0a = (r_in0 < {rows}) ? args.x.Read(r_in0, 0, k_slice) : float4(0.0f);
    float4 x0b = (r_in0 < {rows}) ? args.x.Read(r_in0, 0, k_slice + 1) : float4(0.0f);
    As[a_row][ak + 0] = x0a.x; As[a_row][ak + 1] = x0a.y;
    As[a_row][ak + 2] = x0a.z; As[a_row][ak + 3] = x0a.w;
    As[a_row][ak + 4] = x0b.x; As[a_row][ak + 5] = x0b.y;
    As[a_row][ak + 6] = x0b.z; As[a_row][ak + 7] = x0b.w;
    float4 x1a = (r_in1 < {rows}) ? args.x.Read(r_in1, 0, k_slice) : float4(0.0f);
    float4 x1b = (r_in1 < {rows}) ? args.x.Read(r_in1, 0, k_slice + 1) : float4(0.0f);
    As[a_row + 32][ak + 0] = x1a.x; As[a_row + 32][ak + 1] = x1a.y;
    As[a_row + 32][ak + 2] = x1a.z; As[a_row + 32][ak + 3] = x1a.w;
    As[a_row + 32][ak + 4] = x1b.x; As[a_row + 32][ak + 5] = x1b.y;
    As[a_row + 32][ak + 6] = x1b.z; As[a_row + 32][ak + 7] = x1b.w;
    device const Q8Block& blk = w_col[block];
    float sc = c_valid ? float(blk.scale) : 0.0f;
    ushort4 u = ushort4(blk.values[w_lane]);
    float4 va = float4(as_type<char4>(u.xy)) * sc;
    float4 vb = float4(as_type<char4>(u.zw)) * sc;
    Bs[kb + 0][b_col] = va.x; Bs[kb + 1][b_col] = va.y;
    Bs[kb + 2][b_col] = va.z; Bs[kb + 3][b_col] = va.w;
    Bs[kb + 4][b_col] = vb.x; Bs[kb + 5][b_col] = vb.y;
    Bs[kb + 6][b_col] = vb.z; Bs[kb + 7][b_col] = vb.w;
    ucl::SyncThreads<WorkGroup, Local>();
    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {{
      simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
      simdgroup_load(a0, &As[sg * 16 + 0][kk], 36);
      simdgroup_load(a1, &As[sg * 16 + 8][kk], 36);
      simdgroup_load(b0, &Bs[kk][0], 36);
      simdgroup_load(b1, &Bs[kk][8], 36);
      simdgroup_load(b2, &Bs[kk][16], 36);
      simdgroup_load(b3, &Bs[kk][24], 36);
      simdgroup_multiply_accumulate(c00, a0, b0, c00);
      simdgroup_multiply_accumulate(c01, a0, b1, c01);
      simdgroup_multiply_accumulate(c02, a0, b2, c02);
      simdgroup_multiply_accumulate(c03, a0, b3, c03);
      simdgroup_multiply_accumulate(c10, a1, b0, c10);
      simdgroup_multiply_accumulate(c11, a1, b1, c11);
      simdgroup_multiply_accumulate(c12, a1, b2, c12);
      simdgroup_multiply_accumulate(c13, a1, b3, c13);
    }}
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  simdgroup_store(c00, &As[sg * 16 + 0][0], 36);
  simdgroup_store(c01, &As[sg * 16 + 0][8], 36);
  simdgroup_store(c02, &As[sg * 16 + 0][16], 36);
  simdgroup_store(c03, &As[sg * 16 + 0][24], 36);
  simdgroup_store(c10, &As[sg * 16 + 8][0], 36);
  simdgroup_store(c11, &As[sg * 16 + 8][8], 36);
  simdgroup_store(c12, &As[sg * 16 + 8][16], 36);
  simdgroup_store(c13, &As[sg * 16 + 8][24], 36);
  ucl::SyncThreads<WorkGroup, Local>();
  int slice0 = col0 >> 2;
  int s0 = slice0 + a_vec * 2;
  int s1 = s0 + 1;
  int c0 = a_vec * 8;
  if (r_in0 < {rows}) {{
    if (s0 < args.output.Slices()) {{
      float4 out0 = float4(As[a_row][c0], As[a_row][c0 + 1], As[a_row][c0 + 2], As[a_row][c0 + 3]);
      args.output.Write(out0, r_in0, 0, s0);
    }}
    if (s1 < args.output.Slices()) {{
      float4 out1 = float4(As[a_row][c0 + 4], As[a_row][c0 + 5], As[a_row][c0 + 6], As[a_row][c0 + 7]);
      args.output.Write(out1, r_in0, 0, s1);
    }}
  }}
  if (r_in1 < {rows}) {{
    if (s0 < args.output.Slices()) {{
      float4 out0 = float4(As[a_row + 32][c0], As[a_row + 32][c0 + 1], As[a_row + 32][c0 + 2], As[a_row + 32][c0 + 3]);
      args.output.Write(out0, r_in1, 0, s0);
    }}
    if (s1 < args.output.Slices()) {{
      float4 out1 = float4(As[a_row + 32][c0 + 4], As[a_row + 32][c0 + 5], As[a_row + 32][c0 + 6], As[a_row + 32][c0 + 7]);
      args.output.Write(out1, r_in1, 0, s1);
    }}
  }}
}}
"#
    )
}

fn metal_q8_gemm_prefill(
    rows: usize,
    columns: usize,
    blocks: usize,
    tile_m: usize,
    sg_per_wg: usize,
    has_gate: bool,
) -> String {
    let last_col = columns - 1;
    let last_row = rows - 1;
    let gate_epilogue = if has_gate {
        "result *= args.gate.Read(r, 0, 0).x;"
    } else {
        ""
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int b_lane = part >> 2;
  int w_lane = part & 3;
  int sg = local >> 5;
  int row0 = ucl::GetGlobalId<1>() * {tile_m};
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (row0 >= {rows} || slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const Q8Block* weights =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* w0 = weights + c0 * {blocks};
  device const Q8Block* w1 = weights + c1 * {blocks};
  device const Q8Block* w2 = weights + c2 * {blocks};
  device const Q8Block* w3 = weights + c3 * {blocks};
  float t0[{tile_m}];
  float t1[{tile_m}];
  float t2[{tile_m}];
  float t3[{tile_m}];
  for (int m = 0; m < {tile_m}; ++m) {{
    t0[m] = 0.0f; t1[m] = 0.0f; t2[m] = 0.0f; t3[m] = 0.0f;
  }}
  for (int block = b_lane; block < {blocks}; block += 8) {{
    int x_idx = block * 8 + w_lane * 2;
    {{
      device const Q8Block& b0 = w0[block]; ushort4 u0 = ushort4(b0.values[w_lane]);
      float s0 = float(b0.scale);
      float4 va = float4(as_type<char4>(u0.xy)) * s0;
      float4 vb = float4(as_type<char4>(u0.zw)) * s0;
      for (int m = 0; m < {tile_m}; ++m) {{
        int r = min(row0 + m, {last_row});
        t0[m] += dot(args.x.Read(r, 0, x_idx), va) + dot(args.x.Read(r, 0, x_idx + 1), vb);
      }}
    }}
    {{
      device const Q8Block& b1 = w1[block]; ushort4 u1 = ushort4(b1.values[w_lane]);
      float s1 = float(b1.scale);
      float4 va = float4(as_type<char4>(u1.xy)) * s1;
      float4 vb = float4(as_type<char4>(u1.zw)) * s1;
      for (int m = 0; m < {tile_m}; ++m) {{
        int r = min(row0 + m, {last_row});
        t1[m] += dot(args.x.Read(r, 0, x_idx), va) + dot(args.x.Read(r, 0, x_idx + 1), vb);
      }}
    }}
    {{
      device const Q8Block& b2 = w2[block]; ushort4 u2 = ushort4(b2.values[w_lane]);
      float s2 = float(b2.scale);
      float4 va = float4(as_type<char4>(u2.xy)) * s2;
      float4 vb = float4(as_type<char4>(u2.zw)) * s2;
      for (int m = 0; m < {tile_m}; ++m) {{
        int r = min(row0 + m, {last_row});
        t2[m] += dot(args.x.Read(r, 0, x_idx), va) + dot(args.x.Read(r, 0, x_idx + 1), vb);
      }}
    }}
    {{
      device const Q8Block& b3 = w3[block]; ushort4 u3 = ushort4(b3.values[w_lane]);
      float s3 = float(b3.scale);
      float4 va = float4(as_type<char4>(u3.xy)) * s3;
      float4 vb = float4(as_type<char4>(u3.zw)) * s3;
      for (int m = 0; m < {tile_m}; ++m) {{
        int r = min(row0 + m, {last_row});
        t3[m] += dot(args.x.Read(r, 0, x_idx), va) + dot(args.x.Read(r, 0, x_idx + 1), vb);
      }}
    }}
  }}
  for (int m = 0; m < {tile_m}; ++m) {{
    float r0 = ucl::SubGroupReduceAdd(t0[m]);
    float r1 = ucl::SubGroupReduceAdd(t1[m]);
    float r2 = ucl::SubGroupReduceAdd(t2[m]);
    float r3 = ucl::SubGroupReduceAdd(t3[m]);
    int r = row0 + m;
    if (part == 0 && r < {rows}) {{
      float4 result = float4(
          r0,
          base_col + 1 < {columns} ? r1 : 0.0f,
          base_col + 2 < {columns} ? r2 : 0.0f,
          base_col + 3 < {columns} ? r3 : 0.0f);
      {gate_epilogue}
      args.output.Write(result, r, 0, slice);
    }}
  }}
}}
"#
    )
}

fn metal_q8_gemm_prefill_split(
    rows: usize,
    columns: usize,
    blocks: usize,
    sg_per_slice: usize,
    has_gate: bool,
) -> String {
    let last_col = columns - 1;
    let block_stride = sg_per_slice * 8;
    let partial_count = sg_per_slice * rows;
    let gate_epilogue = if has_gate {
        "result *= args.gate.Read(r, 0, 0).x;"
    } else {
        ""
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  threadgroup float4 partials[{partial_count}];
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int sg = local >> 5;
  int b_lane = local >> 2;
  int w_lane = local & 3;
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const Q8Block* weights =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* w0 = weights + c0 * {blocks};
  device const Q8Block* w1 = weights + c1 * {blocks};
  device const Q8Block* w2 = weights + c2 * {blocks};
  device const Q8Block* w3 = weights + c3 * {blocks};
  float t0[{rows}];
  float t1[{rows}];
  float t2[{rows}];
  float t3[{rows}];
  for (int r = 0; r < {rows}; ++r) {{
    t0[r] = 0.0f; t1[r] = 0.0f; t2[r] = 0.0f; t3[r] = 0.0f;
  }}
  for (int block = b_lane; block < {blocks}; block += {block_stride}) {{
    int x_idx = block * 8 + w_lane * 2;
    {{
      device const Q8Block& b0 = w0[block]; ushort4 u0 = ushort4(b0.values[w_lane]);
      float s0 = float(b0.scale);
      float4 va = float4(as_type<char4>(u0.xy)) * s0;
      float4 vb = float4(as_type<char4>(u0.zw)) * s0;
      for (int r = 0; r < {rows}; ++r) {{
        t0[r] += dot(args.x.Read(r, 0, x_idx), va) + dot(args.x.Read(r, 0, x_idx + 1), vb);
      }}
    }}
    {{
      device const Q8Block& b1 = w1[block]; ushort4 u1 = ushort4(b1.values[w_lane]);
      float s1 = float(b1.scale);
      float4 va = float4(as_type<char4>(u1.xy)) * s1;
      float4 vb = float4(as_type<char4>(u1.zw)) * s1;
      for (int r = 0; r < {rows}; ++r) {{
        t1[r] += dot(args.x.Read(r, 0, x_idx), va) + dot(args.x.Read(r, 0, x_idx + 1), vb);
      }}
    }}
    {{
      device const Q8Block& b2 = w2[block]; ushort4 u2 = ushort4(b2.values[w_lane]);
      float s2 = float(b2.scale);
      float4 va = float4(as_type<char4>(u2.xy)) * s2;
      float4 vb = float4(as_type<char4>(u2.zw)) * s2;
      for (int r = 0; r < {rows}; ++r) {{
        t2[r] += dot(args.x.Read(r, 0, x_idx), va) + dot(args.x.Read(r, 0, x_idx + 1), vb);
      }}
    }}
    {{
      device const Q8Block& b3 = w3[block]; ushort4 u3 = ushort4(b3.values[w_lane]);
      float s3 = float(b3.scale);
      float4 va = float4(as_type<char4>(u3.xy)) * s3;
      float4 vb = float4(as_type<char4>(u3.zw)) * s3;
      for (int r = 0; r < {rows}; ++r) {{
        t3[r] += dot(args.x.Read(r, 0, x_idx), va) + dot(args.x.Read(r, 0, x_idx + 1), vb);
      }}
    }}
  }}
  for (int r = 0; r < {rows}; ++r) {{
    float r0 = ucl::SubGroupReduceAdd(t0[r]);
    float r1 = ucl::SubGroupReduceAdd(t1[r]);
    float r2 = ucl::SubGroupReduceAdd(t2[r]);
    float r3 = ucl::SubGroupReduceAdd(t3[r]);
    if (part == 0) partials[r * {sg_per_slice} + sg] = float4(r0, r1, r2, r3);
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (local < {rows}) {{
    int r = local;
    float4 sum = float4(0.0f);
    for (int s = 0; s < {sg_per_slice}; ++s) sum += partials[r * {sg_per_slice} + s];
    float4 result = float4(
        sum.x,
        base_col + 1 < {columns} ? sum.y : 0.0f,
        base_col + 2 < {columns} ? sum.z : 0.0f,
        base_col + 3 < {columns} ? sum.w : 0.0f);
    {gate_epilogue}
    args.output.Write(result, r, 0, slice);
  }}
}}
"#
    )
}

fn metal_q8_4col(
    columns: usize,
    blocks: usize,
    sg_per_wg: usize,
    read_x_pair: &str,
    has_gate: bool,
) -> String {
    let last_col = columns - 1;
    let gate_epilogue = if has_gate {
        "result *= args.gate.Read(row, 0, 0).x;"
    } else {
        ""
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int b_lane = part >> 2;
  int w_lane = part & 3;
  int sg = local >> 5;
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const Q8Block* weights =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* w0 = weights + c0 * {blocks};
  device const Q8Block* w1 = weights + c1 * {blocks};
  device const Q8Block* w2 = weights + c2 * {blocks};
  device const Q8Block* w3 = weights + c3 * {blocks};
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (int block = b_lane; block < {blocks}; block += 8) {{
    {read_x_pair}
    device const Q8Block& b0 = w0[block];
    ushort4 u0 = ushort4(b0.values[w_lane]);
    t0 = fma(float(b0.scale), dot(x0, float4(as_type<char4>(u0.xy))) + dot(x1, float4(as_type<char4>(u0.zw))), t0);
    device const Q8Block& b1 = w1[block];
    ushort4 u1 = ushort4(b1.values[w_lane]);
    t1 = fma(float(b1.scale), dot(x0, float4(as_type<char4>(u1.xy))) + dot(x1, float4(as_type<char4>(u1.zw))), t1);
    device const Q8Block& b2 = w2[block];
    ushort4 u2 = ushort4(b2.values[w_lane]);
    t2 = fma(float(b2.scale), dot(x0, float4(as_type<char4>(u2.xy))) + dot(x1, float4(as_type<char4>(u2.zw))), t2);
    device const Q8Block& b3 = w3[block];
    ushort4 u3 = ushort4(b3.values[w_lane]);
    t3 = fma(float(b3.scale), dot(x0, float4(as_type<char4>(u3.xy))) + dot(x1, float4(as_type<char4>(u3.zw))), t3);
  }}
  float r0 = ucl::SubGroupReduceAdd(t0);
  float r1 = ucl::SubGroupReduceAdd(t1);
  float r2 = ucl::SubGroupReduceAdd(t2);
  float r3 = ucl::SubGroupReduceAdd(t3);
  if (part == 0) {{
    float4 result = float4(
        r0,
        base_col + 1 < {columns} ? r1 : 0.0f,
        base_col + 2 < {columns} ? r2 : 0.0f,
        base_col + 3 < {columns} ? r3 : 0.0f);
    {gate_epilogue}
    args.output.Write(result, row, 0, slice);
  }}
}}
"#
    )
}

fn metal_q8_4col_split(
    columns: usize,
    blocks: usize,
    sg_per_slice: usize,
    read_x_pair: &str,
    has_gate: bool,
) -> String {
    let last_col = columns - 1;
    let block_stride = sg_per_slice * 8;
    let gate_epilogue = if has_gate {
        "result *= args.gate.Read(row, 0, 0).x;"
    } else {
        ""
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  threadgroup float4 partials[{sg_per_slice}];
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int sg = local >> 5;
  int b_lane = local >> 2;
  int w_lane = local & 3;
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const Q8Block* weights =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* w0 = weights + c0 * {blocks};
  device const Q8Block* w1 = weights + c1 * {blocks};
  device const Q8Block* w2 = weights + c2 * {blocks};
  device const Q8Block* w3 = weights + c3 * {blocks};
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (int block = b_lane; block < {blocks}; block += {block_stride}) {{
    {read_x_pair}
    device const Q8Block& b0 = w0[block];
    ushort4 u0 = ushort4(b0.values[w_lane]);
    t0 = fma(float(b0.scale), dot(x0, float4(as_type<char4>(u0.xy))) + dot(x1, float4(as_type<char4>(u0.zw))), t0);
    device const Q8Block& b1 = w1[block];
    ushort4 u1 = ushort4(b1.values[w_lane]);
    t1 = fma(float(b1.scale), dot(x0, float4(as_type<char4>(u1.xy))) + dot(x1, float4(as_type<char4>(u1.zw))), t1);
    device const Q8Block& b2 = w2[block];
    ushort4 u2 = ushort4(b2.values[w_lane]);
    t2 = fma(float(b2.scale), dot(x0, float4(as_type<char4>(u2.xy))) + dot(x1, float4(as_type<char4>(u2.zw))), t2);
    device const Q8Block& b3 = w3[block];
    ushort4 u3 = ushort4(b3.values[w_lane]);
    t3 = fma(float(b3.scale), dot(x0, float4(as_type<char4>(u3.xy))) + dot(x1, float4(as_type<char4>(u3.zw))), t3);
  }}
  float r0 = ucl::SubGroupReduceAdd(t0);
  float r1 = ucl::SubGroupReduceAdd(t1);
  float r2 = ucl::SubGroupReduceAdd(t2);
  float r3 = ucl::SubGroupReduceAdd(t3);
  if (part == 0) partials[sg] = float4(r0, r1, r2, r3);
  ucl::SyncThreads<WorkGroup, Local>();
  if (local == 0) {{
    float4 sum = float4(0.0f);
    for (int s = 0; s < {sg_per_slice}; ++s) sum += partials[s];
    float4 result = float4(
        sum.x,
        base_col + 1 < {columns} ? sum.y : 0.0f,
        base_col + 2 < {columns} ? sum.z : 0.0f,
        base_col + 3 < {columns} ? sum.w : 0.0f);
    {gate_epilogue}
    args.output.Write(result, row, 0, slice);
  }}
}}
"#
    )
}

fn metal_q8_gemm_m4_64x64(rows: usize, columns: usize, blocks: usize) -> String {
    let last_col = columns - 1;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  // 8.0 KB shared slab: As[64*32] (4 KB) + Bs[64*32] (4 KB) in half;
  // reused at epilogue as two [32*64] float passes (8 KB each).
  threadgroup float slab[2048];
  threadgroup half* As = reinterpret_cast<threadgroup half*>(slab);
  threadgroup half* Bs = As + 64 * 32;
  int local = ucl::GetLocalId<0>();
  int row0 = ucl::GetGroupId<1>() * 64;
  int col0 = ucl::GetGroupId<2>() * 64;
  bool has_hi = (row0 + 32) < {rows};
  int a_row = local >> 2;
  int a_vec = local & 3;
  int b_col0 = local >> 2;
  int b_col1 = b_col0 + 32;
  int w_lane = local & 3;
  int r_in0 = row0 + a_row;
  int r_in1 = row0 + a_row + 32;
  int c_clamped0 = min(col0 + b_col0, {last_col});
  bool c_valid0 = (col0 + b_col0) < {columns};
  int c_clamped1 = min(col0 + b_col1, {last_col});
  bool c_valid1 = (col0 + b_col1) < {columns};
  device const Q8Block* weights =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* w_col0 = weights + c_clamped0 * {blocks};
  device const Q8Block* w_col1 = weights + c_clamped1 * {blocks};
  auto tA0 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(As, dextents<int32_t, 2>(32, 32));
  auto tA1 = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(As + 32 * 32, dextents<int32_t, 2>(32, 32));
  auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bs, dextents<int32_t, 2>(32, 64));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(32, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
      execution_simdgroups<4>> mm;
  auto c0 = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
  auto c1 = mm.get_destination_cooperative_tensor<decltype(tA1), decltype(tB), float>();
  for (int i = 0; i < c0.get_capacity(); ++i) {{
    if (c0.is_valid_element(i)) {{ c0[i] = 0.0f; c1[i] = 0.0f; }}
  }}
  int ak = a_vec * 8;
  int kb = w_lane * 8;
  int ao0 = a_row * 32 + ak;
  int ao1 = (a_row + 32) * 32 + ak;
  int bo0 = b_col0 * 32 + kb;
  int bo1 = b_col1 * 32 + kb;
  for (int block = 0; block < {blocks}; ++block) {{
    int k_slice = block * 8 + a_vec * 2;
    *reinterpret_cast<threadgroup half4*>(As + ao0) = half4((r_in0 < {rows}) ? args.x.Read(r_in0, 0, k_slice) : float4(0.0f));
    *reinterpret_cast<threadgroup half4*>(As + ao0 + 4) = half4((r_in0 < {rows}) ? args.x.Read(r_in0, 0, k_slice + 1) : float4(0.0f));
    if (has_hi) {{
      *reinterpret_cast<threadgroup half4*>(As + ao1) = half4((r_in1 < {rows}) ? args.x.Read(r_in1, 0, k_slice) : float4(0.0f));
      *reinterpret_cast<threadgroup half4*>(As + ao1 + 4) = half4((r_in1 < {rows}) ? args.x.Read(r_in1, 0, k_slice + 1) : float4(0.0f));
    }}
    device const Q8Block& blk0 = w_col0[block];
    half sc0 = c_valid0 ? blk0.scale : 0.0h;
    ushort4 u0 = ushort4(blk0.values[w_lane]);
    *reinterpret_cast<threadgroup half4*>(Bs + bo0) = half4(as_type<char4>(u0.xy)) * sc0;
    *reinterpret_cast<threadgroup half4*>(Bs + bo0 + 4) = half4(as_type<char4>(u0.zw)) * sc0;
    device const Q8Block& blk1 = w_col1[block];
    half sc1 = c_valid1 ? blk1.scale : 0.0h;
    ushort4 u1 = ushort4(blk1.values[w_lane]);
    *reinterpret_cast<threadgroup half4*>(Bs + bo1) = half4(as_type<char4>(u1.xy)) * sc1;
    *reinterpret_cast<threadgroup half4*>(Bs + bo1 + 4) = half4(as_type<char4>(u1.zw)) * sc1;
    ucl::SyncThreads<WorkGroup, Local>();
    mm.run(tA0, tB, c0);
    if (has_hi) mm.run(tA1, tB, c1);
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  int slice0 = col0 >> 2;
  auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(slab, dextents<int32_t, 2>(64, 32));
  c0.store(tC);
  ucl::SyncThreads<WorkGroup, Local>();
  if (r_in0 < {rows}) {{
    for (int p = 0; p < 4; ++p) {{
      int s = slice0 + a_vec * 4 + p;
      if (s < args.output.Slices()) {{
        int off = a_row * 64 + (a_vec * 4 + p) * 4;
        float4 out_v = *reinterpret_cast<threadgroup float4*>(slab + off);
        args.output.Write(out_v, r_in0, 0, s);
      }}
    }}
  }}
  if (has_hi) {{
    ucl::SyncThreads<WorkGroup, Local>();
    c1.store(tC);
    ucl::SyncThreads<WorkGroup, Local>();
    if (r_in1 < {rows}) {{
      for (int p = 0; p < 4; ++p) {{
        int s = slice0 + a_vec * 4 + p;
        if (s < args.output.Slices()) {{
          int off = a_row * 64 + (a_vec * 4 + p) * 4;
          float4 out_v = *reinterpret_cast<threadgroup float4*>(slab + off);
          args.output.Write(out_v, r_in1, 0, s);
        }}
      }}
    }}
  }}
}}
"#
    )
}

fn metal_half_gemm_m4_direct(
    dtype: DataType,
    rows: usize,
    columns: usize,
    depth: usize,
    tile_m: usize,
    tile_n: usize,
) -> String {
    let elem = if dtype == DataType::BFloat16 {
        "bfloat"
    } else {
        "half"
    };
    let slab_floats = tile_m * tile_n;
    let m_halves = tile_m / 32;
    let slices_per_vec = tile_n / 16;
    let tail_mask = if columns.is_multiple_of(4) {
        ""
    } else {
        r#"
          int base_c = s * 4;
          if (base_c + 3 >= {columns}) {
            if (base_c + 1 >= {columns}) out_v.y = 0.0f;
            if (base_c + 2 >= {columns}) out_v.z = 0.0f;
            if (base_c + 3 >= {columns}) out_v.w = 0.0f;
          }"#
    }
    .replace("{columns}", &columns.to_string());
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float slab[{slab_floats}];
  int local = ucl::GetLocalId<0>();
  int row0 = ucl::GetGroupId<1>() * {tile_m};
  int col0 = ucl::GetGroupId<2>() * {tile_n};
  int m_rem = min({tile_m}, {rows} - row0);
  int n_rem = min({tile_n}, {columns} - col0);
  device {elem}* x_ptr =
      reinterpret_cast<device {elem}*>(args.x.GetHandle()) + ulong(row0) * {depth};
  device {elem}* w_ptr =
      reinterpret_cast<device {elem}*>(args.weights.GetHandle()) + ulong(col0) * {depth};
  auto tA = tensor<device {elem}, dextents<int32_t, 2>, tensor_inline>(
      x_ptr, dextents<int32_t, 2>({depth}, m_rem));
  auto tB = tensor<device {elem}, dextents<int32_t, 2>, tensor_inline>(
      w_ptr, dextents<int32_t, 2>({depth}, n_rem));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor({tile_m}, {tile_n}, mpp::tensor_ops::dynamic_length_v<int>, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
      execution_simdgroups<4>> mm;
  auto c0 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  mm.run(tA, tB, c0);
  auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(
      slab, dextents<int32_t, 2>({tile_n}, {tile_m}));
  c0.store(tC);
  ucl::SyncThreads<WorkGroup, Local>();
  int a_row = local >> 2;
  int a_vec = local & 3;
  int slice0 = col0 >> 2;
  for (int hm = 0; hm < {m_halves}; ++hm) {{
    int r_local = a_row + hm * 32;
    int r_in = row0 + r_local;
    if (r_in < {rows}) {{
      for (int p = 0; p < {slices_per_vec}; ++p) {{
        int s = slice0 + a_vec * {slices_per_vec} + p;
        if (s < args.output.Slices()) {{
          int off = r_local * {tile_n} + (a_vec * {slices_per_vec} + p) * 4;
          float4 out_v = *reinterpret_cast<threadgroup float4*>(slab + off);{tail_mask}
          args.output.Write(out_v, r_in, 0, s);
        }}
      }}
    }}
  }}
}}
"#
    )
}

fn metal_half_gemm_m4_direct_splitk(
    dtype: DataType,
    rows: usize,
    columns: usize,
    depth: usize,
    tile_m: usize,
    row_tiles: usize,
    k_chunk: usize,
) -> String {
    let elem = if dtype == DataType::BFloat16 {
        "bfloat"
    } else {
        "half"
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int gy = ucl::GetGroupId<1>();
  int sk = gy / {row_tiles};
  int row0 = (gy % {row_tiles}) * {tile_m};
  int col0 = ucl::GetGroupId<2>() * 32;
  int m_rem = min({tile_m}, {rows} - row0);
  int n_rem = min(32, {columns} - col0);
  ulong k0 = ulong(sk) * {k_chunk};
  device {elem}* x_ptr =
      reinterpret_cast<device {elem}*>(args.x.GetHandle()) + ulong(row0) * {depth} + k0;
  device {elem}* w_ptr =
      reinterpret_cast<device {elem}*>(args.weights.GetHandle()) + ulong(col0) * {depth} + k0;
  device float* out_ptr =
      reinterpret_cast<device float*>(args.output.GetHandle())
      + (ulong(sk) * {rows} + ulong(row0)) * {columns} + col0;
  auto tA_full = tensor<device {elem}, dextents<int32_t, 2>, tensor_inline>(
      x_ptr, dextents<int32_t, 2>({depth}, m_rem));
  auto tB_full = tensor<device {elem}, dextents<int32_t, 2>, tensor_inline>(
      w_ptr, dextents<int32_t, 2>({depth}, n_rem));
  auto tC = tensor<device float, dextents<int32_t, 2>, tensor_inline>(
      out_ptr, dextents<int32_t, 2>({columns}, m_rem));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor({tile_m}, 32, 1024, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
      execution_simdgroups<4>> mm;
  auto c0 = mm.get_destination_cooperative_tensor<
      decltype(tA_full.slice<1024, {tile_m}>(0, 0)),
      decltype(tB_full.slice<1024, 32>(0, 0)),
      float>();
  for (int i = 0; i < c0.get_capacity(); ++i) {{
    if (c0.is_valid_element(i)) c0[i] = 0.0f;
  }}
  for (int kk = 0; kk < {k_chunk}; kk += 1024) {{
    auto sA = tA_full.slice<1024, {tile_m}>(kk, 0);
    auto sB = tB_full.slice<1024, 32>(kk, 0);
    mm.run(sA, sB, c0);
  }}
  c0.store(tC);
}}
"#
    )
}

fn metal_half_gemm_splitk_reduce(
    rows: usize,
    slices: usize,
    split_k: usize,
    wg_threads: usize,
) -> String {
    let plane_vec4 = rows * slices;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int r = ucl::GetGroupId<1>();
  int s = ucl::GetGroupId<2>() * {wg_threads} + ucl::GetLocalId<0>();
  if (r >= {rows} || s >= {slices}) return;
  device const float4* partial =
      reinterpret_cast<device const float4*>(args.partial.GetHandle());
  ulong base = ulong(r) * {slices} + s;
  float4 acc = partial[base];
  for (int k = 1; k < {split_k}; ++k) {{
    acc += partial[ulong(k) * {plane_vec4} + base];
  }}
  args.output.Write(acc, r, 0, s);
}}
"#
    )
}

fn metal_half_gemm_m4_64x64(dtype: DataType, rows: usize, columns: usize, blocks: usize) -> String {
    let last_col = columns - 1;
    let vec4 = blocks * 8;
    let (elem, elem4, zero, conv_w0a, conv_w0b, conv_w1a, conv_w1b) = if dtype == DataType::BFloat16
    {
        (
            "bfloat",
            "bfloat4",
            "bfloat4(0.0bf)",
            "as_type<bfloat4>(ushort4(w_col0[w_idx]))",
            "as_type<bfloat4>(ushort4(w_col0[w_idx + 1]))",
            "as_type<bfloat4>(ushort4(w_col1[w_idx]))",
            "as_type<bfloat4>(ushort4(w_col1[w_idx + 1]))",
        )
    } else {
        (
            "half",
            "half4",
            "half4(0.0h)",
            "as_type<half4>(ushort4(w_col0[w_idx]))",
            "as_type<half4>(ushort4(w_col0[w_idx + 1]))",
            "as_type<half4>(ushort4(w_col1[w_idx]))",
            "as_type<half4>(ushort4(w_col1[w_idx + 1]))",
        )
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  // 8.0 KB shared slab: As[64*32] + Bs[64*32] in {elem}; reused at epilogue as [32*64] float.
  threadgroup float slab[2048];
  threadgroup {elem}* As = reinterpret_cast<threadgroup {elem}*>(slab);
  threadgroup {elem}* Bs = As + 64 * 32;
  int local = ucl::GetLocalId<0>();
  int row0 = ucl::GetGroupId<1>() * 64;
  int col0 = ucl::GetGroupId<2>() * 64;
  bool has_hi = (row0 + 32) < {rows};
  int a_row = local >> 2;
  int a_vec = local & 3;
  int b_col0 = local >> 2;
  int b_col1 = b_col0 + 32;
  int w_lane = local & 3;
  int r_in0 = row0 + a_row;
  int r_in1 = row0 + a_row + 32;
  int c_clamped0 = min(col0 + b_col0, {last_col});
  bool c_valid0 = (col0 + b_col0) < {columns};
  int c_clamped1 = min(col0 + b_col1, {last_col});
  bool c_valid1 = (col0 + b_col1) < {columns};
  device const packed_ushort4* weights =
      reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle());
  device const packed_ushort4* w_col0 = weights + c_clamped0 * {vec4};
  device const packed_ushort4* w_col1 = weights + c_clamped1 * {vec4};
  auto tA0 = tensor<threadgroup {elem}, dextents<int32_t, 2>, tensor_inline>(As, dextents<int32_t, 2>(32, 32));
  auto tA1 = tensor<threadgroup {elem}, dextents<int32_t, 2>, tensor_inline>(As + 32 * 32, dextents<int32_t, 2>(32, 32));
  auto tB = tensor<threadgroup {elem}, dextents<int32_t, 2>, tensor_inline>(Bs, dextents<int32_t, 2>(32, 64));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(32, 64, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
      execution_simdgroups<4>> mm;
  auto c0 = mm.get_destination_cooperative_tensor<decltype(tA0), decltype(tB), float>();
  auto c1 = mm.get_destination_cooperative_tensor<decltype(tA1), decltype(tB), float>();
  for (int i = 0; i < c0.get_capacity(); ++i) {{
    if (c0.is_valid_element(i)) {{ c0[i] = 0.0f; c1[i] = 0.0f; }}
  }}
  int ak = a_vec * 8;
  int kb = w_lane * 8;
  int ao0 = a_row * 32 + ak;
  int ao1 = (a_row + 32) * 32 + ak;
  int bo0 = b_col0 * 32 + kb;
  int bo1 = b_col1 * 32 + kb;
  for (int block = 0; block < {blocks}; ++block) {{
    int k_slice = block * 8 + a_vec * 2;
    *reinterpret_cast<threadgroup {elem4}*>(As + ao0) = {elem4}((r_in0 < {rows}) ? args.x.Read(r_in0, 0, k_slice) : float4(0.0f));
    *reinterpret_cast<threadgroup {elem4}*>(As + ao0 + 4) = {elem4}((r_in0 < {rows}) ? args.x.Read(r_in0, 0, k_slice + 1) : float4(0.0f));
    if (has_hi) {{
      *reinterpret_cast<threadgroup {elem4}*>(As + ao1) = {elem4}((r_in1 < {rows}) ? args.x.Read(r_in1, 0, k_slice) : float4(0.0f));
      *reinterpret_cast<threadgroup {elem4}*>(As + ao1 + 4) = {elem4}((r_in1 < {rows}) ? args.x.Read(r_in1, 0, k_slice + 1) : float4(0.0f));
    }}
    int w_idx = block * 8 + w_lane * 2;
    *reinterpret_cast<threadgroup {elem4}*>(Bs + bo0) = c_valid0 ? {conv_w0a} : {zero};
    *reinterpret_cast<threadgroup {elem4}*>(Bs + bo0 + 4) = c_valid0 ? {conv_w0b} : {zero};
    *reinterpret_cast<threadgroup {elem4}*>(Bs + bo1) = c_valid1 ? {conv_w1a} : {zero};
    *reinterpret_cast<threadgroup {elem4}*>(Bs + bo1 + 4) = c_valid1 ? {conv_w1b} : {zero};
    ucl::SyncThreads<WorkGroup, Local>();
    mm.run(tA0, tB, c0);
    if (has_hi) mm.run(tA1, tB, c1);
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  int slice0 = col0 >> 2;
  auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(slab, dextents<int32_t, 2>(64, 32));
  c0.store(tC);
  ucl::SyncThreads<WorkGroup, Local>();
  if (r_in0 < {rows}) {{
    for (int p = 0; p < 4; ++p) {{
      int s = slice0 + a_vec * 4 + p;
      if (s < args.output.Slices()) {{
        int off = a_row * 64 + (a_vec * 4 + p) * 4;
        float4 out_v = *reinterpret_cast<threadgroup float4*>(slab + off);
        args.output.Write(out_v, r_in0, 0, s);
      }}
    }}
  }}
  if (has_hi) {{
    ucl::SyncThreads<WorkGroup, Local>();
    c1.store(tC);
    ucl::SyncThreads<WorkGroup, Local>();
    if (r_in1 < {rows}) {{
      for (int p = 0; p < 4; ++p) {{
        int s = slice0 + a_vec * 4 + p;
        if (s < args.output.Slices()) {{
          int off = a_row * 64 + (a_vec * 4 + p) * 4;
          float4 out_v = *reinterpret_cast<threadgroup float4*>(slab + off);
          args.output.Write(out_v, r_in1, 0, s);
        }}
      }}
    }}
  }}
}}
"#
    )
}

fn metal_q8_gemm_m4_32x32(rows: usize, columns: usize, blocks: usize) -> String {
    let last_col = columns - 1;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  // 4.0 KB shared slab: As[32*32] (2 KB) + Bs[32*32] (2 KB) in half;
  // reused at epilogue as one [32*32] float tile (4 KB).
  threadgroup float slab[1024];
  threadgroup half* As = reinterpret_cast<threadgroup half*>(slab);
  threadgroup half* Bs = As + 32 * 32;
  int local = ucl::GetLocalId<0>();
  int row0 = ucl::GetGroupId<1>() * 32;
  int col0 = ucl::GetGroupId<2>() * 32;
  int a_row = local >> 2;
  int a_vec = local & 3;
  int b_col = local >> 2;
  int w_lane = local & 3;
  int r_in = row0 + a_row;
  int c_clamped = min(col0 + b_col, {last_col});
  bool c_valid = (col0 + b_col) < {columns};
  device const Q8Block* weights =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* w_col = weights + c_clamped * {blocks};
  auto tA = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(As, dextents<int32_t, 2>(32, 32));
  auto tB = tensor<threadgroup half, dextents<int32_t, 2>, tensor_inline>(Bs, dextents<int32_t, 2>(32, 32));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(32, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
      execution_simdgroups<4>> mm;
  auto c0 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  for (int i = 0; i < c0.get_capacity(); ++i) {{
    if (c0.is_valid_element(i)) c0[i] = 0.0f;
  }}
  int ao = a_row * 32 + a_vec * 8;
  int bo = b_col * 32 + w_lane * 8;
  for (int block = 0; block < {blocks}; ++block) {{
    int k_slice = block * 8 + a_vec * 2;
    *reinterpret_cast<threadgroup half4*>(As + ao) = half4((r_in < {rows}) ? args.x.Read(r_in, 0, k_slice) : float4(0.0f));
    *reinterpret_cast<threadgroup half4*>(As + ao + 4) = half4((r_in < {rows}) ? args.x.Read(r_in, 0, k_slice + 1) : float4(0.0f));
    device const Q8Block& blk = w_col[block];
    half sc = c_valid ? blk.scale : 0.0h;
    ushort4 u0 = ushort4(blk.values[w_lane]);
    *reinterpret_cast<threadgroup half4*>(Bs + bo) = half4(as_type<char4>(u0.xy)) * sc;
    *reinterpret_cast<threadgroup half4*>(Bs + bo + 4) = half4(as_type<char4>(u0.zw)) * sc;
    ucl::SyncThreads<WorkGroup, Local>();
    mm.run(tA, tB, c0);
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  int slice0 = col0 >> 2;
  auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(slab, dextents<int32_t, 2>(32, 32));
  c0.store(tC);
  ucl::SyncThreads<WorkGroup, Local>();
  if (r_in < {rows}) {{
    for (int p = 0; p < 2; ++p) {{
      int s = slice0 + a_vec * 2 + p;
      if (s < args.output.Slices()) {{
        int off = a_row * 32 + (a_vec * 2 + p) * 4;
        float4 out_v = *reinterpret_cast<threadgroup float4*>(slab + off);
        args.output.Write(out_v, r_in, 0, s);
      }}
    }}
  }}
}}
"#
    )
}

fn metal_half_gemm_m4_32x32(dtype: DataType, rows: usize, columns: usize, blocks: usize) -> String {
    let last_col = columns - 1;
    let vec4 = blocks * 8;
    let (elem, elem4, zero, conv_wa, conv_wb) = if dtype == DataType::BFloat16 {
        (
            "bfloat",
            "bfloat4",
            "bfloat4(0.0bf)",
            "as_type<bfloat4>(ushort4(w_col[w_idx]))",
            "as_type<bfloat4>(ushort4(w_col[w_idx + 1]))",
        )
    } else {
        (
            "half",
            "half4",
            "half4(0.0h)",
            "as_type<half4>(ushort4(w_col[w_idx]))",
            "as_type<half4>(ushort4(w_col[w_idx + 1]))",
        )
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  // 4.0 KB shared slab: As[32*32] + Bs[32*32] in {elem}; reused at epilogue as [32*32] float.
  threadgroup float slab[1024];
  threadgroup {elem}* As = reinterpret_cast<threadgroup {elem}*>(slab);
  threadgroup {elem}* Bs = As + 32 * 32;
  int local = ucl::GetLocalId<0>();
  int row0 = ucl::GetGroupId<1>() * 32;
  int col0 = ucl::GetGroupId<2>() * 32;
  int a_row = local >> 2;
  int a_vec = local & 3;
  int b_col = local >> 2;
  int w_lane = local & 3;
  int r_in = row0 + a_row;
  int c_clamped = min(col0 + b_col, {last_col});
  bool c_valid = (col0 + b_col) < {columns};
  device const packed_ushort4* weights =
      reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle());
  device const packed_ushort4* w_col = weights + c_clamped * {vec4};
  auto tA = tensor<threadgroup {elem}, dextents<int32_t, 2>, tensor_inline>(As, dextents<int32_t, 2>(32, 32));
  auto tB = tensor<threadgroup {elem}, dextents<int32_t, 2>, tensor_inline>(Bs, dextents<int32_t, 2>(32, 32));
  mpp::tensor_ops::matmul2d<
      mpp::tensor_ops::matmul2d_descriptor(32, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
      execution_simdgroups<4>> mm;
  auto c0 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB), float>();
  for (int i = 0; i < c0.get_capacity(); ++i) {{
    if (c0.is_valid_element(i)) c0[i] = 0.0f;
  }}
  int ao = a_row * 32 + a_vec * 8;
  int bo = b_col * 32 + w_lane * 8;
  for (int block = 0; block < {blocks}; ++block) {{
    int k_slice = block * 8 + a_vec * 2;
    *reinterpret_cast<threadgroup {elem4}*>(As + ao) = {elem4}((r_in < {rows}) ? args.x.Read(r_in, 0, k_slice) : float4(0.0f));
    *reinterpret_cast<threadgroup {elem4}*>(As + ao + 4) = {elem4}((r_in < {rows}) ? args.x.Read(r_in, 0, k_slice + 1) : float4(0.0f));
    int w_idx = block * 8 + w_lane * 2;
    *reinterpret_cast<threadgroup {elem4}*>(Bs + bo) = c_valid ? {conv_wa} : {zero};
    *reinterpret_cast<threadgroup {elem4}*>(Bs + bo + 4) = c_valid ? {conv_wb} : {zero};
    ucl::SyncThreads<WorkGroup, Local>();
    mm.run(tA, tB, c0);
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  int slice0 = col0 >> 2;
  auto tC = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(slab, dextents<int32_t, 2>(32, 32));
  c0.store(tC);
  ucl::SyncThreads<WorkGroup, Local>();
  if (r_in < {rows}) {{
    for (int p = 0; p < 2; ++p) {{
      int s = slice0 + a_vec * 2 + p;
      if (s < args.output.Slices()) {{
        int off = a_row * 32 + (a_vec * 2 + p) * 4;
        float4 out_v = *reinterpret_cast<threadgroup float4*>(slab + off);
        args.output.Write(out_v, r_in, 0, s);
      }}
    }}
  }}
}}
"#
    )
}

fn metal_half_gemm_simdgroup_64x32(
    dtype: DataType,
    rows: usize,
    columns: usize,
    blocks: usize,
) -> String {
    let last_col = columns - 1;
    let vec4 = blocks * 8;
    let widen = |v: &str| {
        if dtype == DataType::BFloat16 {
            format!("as_type<float4>(uint4({v}) << 16u)")
        } else {
            format!("float4(as_type<half4>({v}))")
        }
    };
    let wa = widen("ushort4(w_col[w_idx])");
    let wb = widen("ushort4(w_col[w_idx + 1])");
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float As[64][36];
  threadgroup float Bs[32][36];
  int local = ucl::GetLocalId<0>();
  int sg = local >> 5;
  int row0 = ucl::GetGroupId<1>() * 64;
  int col0 = ucl::GetGroupId<2>() * 32;
  int a_row = local >> 2;
  int a_vec = local & 3;
  int b_col = local >> 2;
  int w_lane = local & 3;
  int r_in0 = row0 + a_row;
  int r_in1 = row0 + a_row + 32;
  int c_clamped = min(col0 + b_col, {last_col});
  bool c_valid = (col0 + b_col) < {columns};
  device const packed_ushort4* weights =
      reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle());
  device const packed_ushort4* w_col = weights + c_clamped * {vec4};
  simdgroup_float8x8 c00(0.0f), c01(0.0f), c02(0.0f), c03(0.0f);
  simdgroup_float8x8 c10(0.0f), c11(0.0f), c12(0.0f), c13(0.0f);
  int ak = a_vec * 8;
  int kb = w_lane * 8;
  for (int block = 0; block < {blocks}; ++block) {{
    int k_slice = block * 8 + a_vec * 2;
    float4 x0a = (r_in0 < {rows}) ? args.x.Read(r_in0, 0, k_slice) : float4(0.0f);
    float4 x0b = (r_in0 < {rows}) ? args.x.Read(r_in0, 0, k_slice + 1) : float4(0.0f);
    As[a_row][ak + 0] = x0a.x; As[a_row][ak + 1] = x0a.y;
    As[a_row][ak + 2] = x0a.z; As[a_row][ak + 3] = x0a.w;
    As[a_row][ak + 4] = x0b.x; As[a_row][ak + 5] = x0b.y;
    As[a_row][ak + 6] = x0b.z; As[a_row][ak + 7] = x0b.w;
    float4 x1a = (r_in1 < {rows}) ? args.x.Read(r_in1, 0, k_slice) : float4(0.0f);
    float4 x1b = (r_in1 < {rows}) ? args.x.Read(r_in1, 0, k_slice + 1) : float4(0.0f);
    As[a_row + 32][ak + 0] = x1a.x; As[a_row + 32][ak + 1] = x1a.y;
    As[a_row + 32][ak + 2] = x1a.z; As[a_row + 32][ak + 3] = x1a.w;
    As[a_row + 32][ak + 4] = x1b.x; As[a_row + 32][ak + 5] = x1b.y;
    As[a_row + 32][ak + 6] = x1b.z; As[a_row + 32][ak + 7] = x1b.w;
    int w_idx = block * 8 + w_lane * 2;
    float4 va = c_valid ? {wa} : float4(0.0f);
    float4 vb = c_valid ? {wb} : float4(0.0f);
    Bs[kb + 0][b_col] = va.x; Bs[kb + 1][b_col] = va.y;
    Bs[kb + 2][b_col] = va.z; Bs[kb + 3][b_col] = va.w;
    Bs[kb + 4][b_col] = vb.x; Bs[kb + 5][b_col] = vb.y;
    Bs[kb + 6][b_col] = vb.z; Bs[kb + 7][b_col] = vb.w;
    ucl::SyncThreads<WorkGroup, Local>();
    #pragma unroll
    for (int kk = 0; kk < 32; kk += 8) {{
      simdgroup_float8x8 a0, a1, b0, b1, b2, b3;
      simdgroup_load(a0, &As[sg * 16 + 0][kk], 36);
      simdgroup_load(a1, &As[sg * 16 + 8][kk], 36);
      simdgroup_load(b0, &Bs[kk][0], 36);
      simdgroup_load(b1, &Bs[kk][8], 36);
      simdgroup_load(b2, &Bs[kk][16], 36);
      simdgroup_load(b3, &Bs[kk][24], 36);
      simdgroup_multiply_accumulate(c00, a0, b0, c00);
      simdgroup_multiply_accumulate(c01, a0, b1, c01);
      simdgroup_multiply_accumulate(c02, a0, b2, c02);
      simdgroup_multiply_accumulate(c03, a0, b3, c03);
      simdgroup_multiply_accumulate(c10, a1, b0, c10);
      simdgroup_multiply_accumulate(c11, a1, b1, c11);
      simdgroup_multiply_accumulate(c12, a1, b2, c12);
      simdgroup_multiply_accumulate(c13, a1, b3, c13);
    }}
    ucl::SyncThreads<WorkGroup, Local>();
  }}
  simdgroup_store(c00, &As[sg * 16 + 0][0], 36);
  simdgroup_store(c01, &As[sg * 16 + 0][8], 36);
  simdgroup_store(c02, &As[sg * 16 + 0][16], 36);
  simdgroup_store(c03, &As[sg * 16 + 0][24], 36);
  simdgroup_store(c10, &As[sg * 16 + 8][0], 36);
  simdgroup_store(c11, &As[sg * 16 + 8][8], 36);
  simdgroup_store(c12, &As[sg * 16 + 8][16], 36);
  simdgroup_store(c13, &As[sg * 16 + 8][24], 36);
  ucl::SyncThreads<WorkGroup, Local>();
  int slice0 = col0 >> 2;
  int s0 = slice0 + a_vec * 2;
  int s1 = s0 + 1;
  int c0 = a_vec * 8;
  if (r_in0 < {rows}) {{
    if (s0 < args.output.Slices()) {{
      float4 out0 = float4(As[a_row][c0], As[a_row][c0 + 1], As[a_row][c0 + 2], As[a_row][c0 + 3]);
      args.output.Write(out0, r_in0, 0, s0);
    }}
    if (s1 < args.output.Slices()) {{
      float4 out1 = float4(As[a_row][c0 + 4], As[a_row][c0 + 5], As[a_row][c0 + 6], As[a_row][c0 + 7]);
      args.output.Write(out1, r_in0, 0, s1);
    }}
  }}
  if (r_in1 < {rows}) {{
    if (s0 < args.output.Slices()) {{
      float4 out0 = float4(As[a_row + 32][c0], As[a_row + 32][c0 + 1], As[a_row + 32][c0 + 2], As[a_row + 32][c0 + 3]);
      args.output.Write(out0, r_in1, 0, s0);
    }}
    if (s1 < args.output.Slices()) {{
      float4 out1 = float4(As[a_row + 32][c0 + 4], As[a_row + 32][c0 + 5], As[a_row + 32][c0 + 6], As[a_row + 32][c0 + 7]);
      args.output.Write(out1, r_in1, 0, s1);
    }}
  }}
}}
"#
    )
}

fn metal_half_gemm_narrow(dtype: DataType, rows: usize, columns: usize, depth: usize) -> String {
    let vec4 = depth / 4;
    let vec8 = depth / 8;
    let widen = |v: &str| {
        if dtype == DataType::BFloat16 {
            format!("as_type<float4>(uint4({v}) << 16u)")
        } else {
            format!("float4(as_type<half4>({v}))")
        }
    };
    let wa = widen("ushort4(w_col[idx2])");
    let wb = widen("ushort4(w_col[idx2 + 1])");
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int local = ucl::GetLocalId<0>();
  int lane = local & 31;
  int sg = local >> 5;
  int row = ucl::GetGroupId<1>() * 4 + sg;
  if (row >= {rows}) return;
  device const packed_ushort4* weights =
      reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle());
  float acc[8];
  for (int c = 0; c < {columns}; ++c) acc[c] = 0.0f;
  for (int i = lane; i < {vec8}; i += 32) {{
    int idx2 = i * 2;
    float4 x0 = args.x.Read(row, 0, idx2);
    float4 x1 = args.x.Read(row, 0, idx2 + 1);
    for (int c = 0; c < {columns}; ++c) {{
      device const packed_ushort4* w_col = weights + c * {vec4};
      acc[c] += dot(x0, {wa}) + dot(x1, {wb});
    }}
  }}
  float out_v[8];
  for (int c = 0; c < 8; ++c) out_v[c] = 0.0f;
  for (int c = 0; c < {columns}; ++c) {{
    out_v[c] = ucl::SubGroupReduceAdd(acc[c]);
  }}
  if (lane == 0) {{
    args.output.Write(float4(out_v[0], out_v[1], out_v[2], out_v[3]), row, 0, 0);
    if ({columns} > 4) {{
      args.output.Write(float4(out_v[4], out_v[5], out_v[6], out_v[7]), row, 0, 1);
    }}
  }}
}}
"#
    )
}

fn metal_half_gemm_small_m(
    dtype: DataType,
    rows: usize,
    columns: usize,
    depth: usize,
    sg_per_wg: usize,
    sg_per_slice: usize,
) -> String {
    let last_col = columns - 1;
    let vec4 = depth / 4;
    let vec8 = depth / 8;
    let widen_0 = |v: &str| {
        if dtype == DataType::BFloat16 {
            format!("as_type<float4>(uint4({v}) << 16u)")
        } else {
            format!("float4(as_type<half4>({v}))")
        }
    };
    let w_a0 = widen_0("ushort4(w0[idx2])");
    let w_b0 = widen_0("ushort4(w0[idx2 + 1])");
    let w_a1 = widen_0("ushort4(w1[idx2])");
    let w_b1 = widen_0("ushort4(w1[idx2 + 1])");
    let w_a2 = widen_0("ushort4(w2[idx2])");
    let w_b2 = widen_0("ushort4(w2[idx2 + 1])");
    let w_a3 = widen_0("ushort4(w3[idx2])");
    let w_b3 = widen_0("ushort4(w3[idx2 + 1])");
    if sg_per_slice == 1 {
        return format!(
            r#"
MAIN_FUNCTION($0) {{
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int sg = local >> 5;
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const packed_ushort4* weights =
      reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle());
  device const packed_ushort4* w0 = weights + c0 * {vec4};
  device const packed_ushort4* w1 = weights + c1 * {vec4};
  device const packed_ushort4* w2 = weights + c2 * {vec4};
  device const packed_ushort4* w3 = weights + c3 * {vec4};
  float t0[{rows}]; float t1[{rows}]; float t2[{rows}]; float t3[{rows}];
  for (int r = 0; r < {rows}; ++r) {{ t0[r] = 0.0f; t1[r] = 0.0f; t2[r] = 0.0f; t3[r] = 0.0f; }}
  for (int i = part; i < {vec8}; i += 32) {{
    int idx2 = i * 2;
    float4 a0 = {w_a0}; float4 b0 = {w_b0};
    float4 a1 = {w_a1}; float4 b1 = {w_b1};
    float4 a2 = {w_a2}; float4 b2 = {w_b2};
    float4 a3 = {w_a3}; float4 b3 = {w_b3};
    for (int r = 0; r < {rows}; ++r) {{
      float4 x0 = args.x.Read(r, 0, idx2);
      float4 x1 = args.x.Read(r, 0, idx2 + 1);
      t0[r] += dot(x0, a0) + dot(x1, b0);
      t1[r] += dot(x0, a1) + dot(x1, b1);
      t2[r] += dot(x0, a2) + dot(x1, b2);
      t3[r] += dot(x0, a3) + dot(x1, b3);
    }}
  }}
  for (int r = 0; r < {rows}; ++r) {{
    float r0 = ucl::SubGroupReduceAdd(t0[r]);
    float r1 = ucl::SubGroupReduceAdd(t1[r]);
    float r2 = ucl::SubGroupReduceAdd(t2[r]);
    float r3 = ucl::SubGroupReduceAdd(t3[r]);
    if (part == 0) {{
      float4 result = float4(
          r0,
          base_col + 1 < {columns} ? r1 : 0.0f,
          base_col + 2 < {columns} ? r2 : 0.0f,
          base_col + 3 < {columns} ? r3 : 0.0f);
      args.output.Write(result, r, 0, slice);
    }}
  }}
}}
"#
        );
    }
    let stride = sg_per_slice * 32;
    let partial_count = sg_per_slice * rows;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float4 partials[{partial_count}];
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int sg = local >> 5;
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const packed_ushort4* weights =
      reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle());
  device const packed_ushort4* w0 = weights + c0 * {vec4};
  device const packed_ushort4* w1 = weights + c1 * {vec4};
  device const packed_ushort4* w2 = weights + c2 * {vec4};
  device const packed_ushort4* w3 = weights + c3 * {vec4};
  float t0[{rows}]; float t1[{rows}]; float t2[{rows}]; float t3[{rows}];
  for (int r = 0; r < {rows}; ++r) {{ t0[r] = 0.0f; t1[r] = 0.0f; t2[r] = 0.0f; t3[r] = 0.0f; }}
  for (int i = local; i < {vec8}; i += {stride}) {{
    int idx2 = i * 2;
    float4 a0 = {w_a0}; float4 b0 = {w_b0};
    float4 a1 = {w_a1}; float4 b1 = {w_b1};
    float4 a2 = {w_a2}; float4 b2 = {w_b2};
    float4 a3 = {w_a3}; float4 b3 = {w_b3};
    for (int r = 0; r < {rows}; ++r) {{
      float4 x0 = args.x.Read(r, 0, idx2);
      float4 x1 = args.x.Read(r, 0, idx2 + 1);
      t0[r] += dot(x0, a0) + dot(x1, b0);
      t1[r] += dot(x0, a1) + dot(x1, b1);
      t2[r] += dot(x0, a2) + dot(x1, b2);
      t3[r] += dot(x0, a3) + dot(x1, b3);
    }}
  }}
  for (int r = 0; r < {rows}; ++r) {{
    float r0 = ucl::SubGroupReduceAdd(t0[r]);
    float r1 = ucl::SubGroupReduceAdd(t1[r]);
    float r2 = ucl::SubGroupReduceAdd(t2[r]);
    float r3 = ucl::SubGroupReduceAdd(t3[r]);
    if (part == 0) partials[r * {sg_per_slice} + sg] = float4(r0, r1, r2, r3);
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (local < {rows}) {{
    int r = local;
    float4 sum = float4(0.0f);
    for (int s = 0; s < {sg_per_slice}; ++s) sum += partials[r * {sg_per_slice} + s];
    float4 result = float4(
        sum.x,
        base_col + 1 < {columns} ? sum.y : 0.0f,
        base_col + 2 < {columns} ? sum.z : 0.0f,
        base_col + 3 < {columns} ? sum.w : 0.0f);
    args.output.Write(result, r, 0, slice);
  }}
}}
"#
    )
}

fn metal_half_gemv_4col(dtype: DataType, columns: usize, depth: usize, sg_per_wg: usize) -> String {
    let last_col = columns - 1;
    let vec4 = depth / 4;
    let vec8 = depth / 8;
    let widen_0 = |v: &str| {
        if dtype == DataType::BFloat16 {
            format!("as_type<float4>(uint4({v}) << 16u)")
        } else {
            format!("float4(as_type<half4>({v}))")
        }
    };
    let w_a0 = widen_0("ushort4(w0[idx2])");
    let w_b0 = widen_0("ushort4(w0[idx2 + 1])");
    let w_a1 = widen_0("ushort4(w1[idx2])");
    let w_b1 = widen_0("ushort4(w1[idx2 + 1])");
    let w_a2 = widen_0("ushort4(w2[idx2])");
    let w_b2 = widen_0("ushort4(w2[idx2 + 1])");
    let w_a3 = widen_0("ushort4(w3[idx2])");
    let w_b3 = widen_0("ushort4(w3[idx2 + 1])");
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int local = ucl::GetLocalId<0>();
  int part = local % 32;
  int sg = local / 32;
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const packed_ushort4* weights =
      reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle());
  device const packed_ushort4* w0 = weights + c0 * {vec4};
  device const packed_ushort4* w1 = weights + c1 * {vec4};
  device const packed_ushort4* w2 = weights + c2 * {vec4};
  device const packed_ushort4* w3 = weights + c3 * {vec4};
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (int i = part; i < {vec8}; i += 32) {{
    int idx2 = i * 2;
    float4 x0 = args.x.Read(0, 0, idx2);
    float4 x1 = args.x.Read(0, 0, idx2 + 1);
    t0 += dot(x0, {w_a0}) + dot(x1, {w_b0});
    t1 += dot(x0, {w_a1}) + dot(x1, {w_b1});
    t2 += dot(x0, {w_a2}) + dot(x1, {w_b2});
    t3 += dot(x0, {w_a3}) + dot(x1, {w_b3});
  }}
  float r0 = ucl::SubGroupReduceAdd(t0);
  float r1 = ucl::SubGroupReduceAdd(t1);
  float r2 = ucl::SubGroupReduceAdd(t2);
  float r3 = ucl::SubGroupReduceAdd(t3);
  if (part == 0) {{
    float4 result = float4(
        r0,
        base_col + 1 < {columns} ? r1 : 0.0f,
        base_col + 2 < {columns} ? r2 : 0.0f,
        base_col + 3 < {columns} ? r3 : 0.0f);
    args.output.Write(result, 0, 0, slice);
  }}
}}
"#
    )
}

fn metal_half_gemv_4col_split(
    dtype: DataType,
    columns: usize,
    depth: usize,
    sg_per_slice: usize,
) -> String {
    let last_col = columns - 1;
    let vec4 = depth / 4;
    let vec8 = depth / 8;
    let stride = sg_per_slice * 32;
    let widen_0 = |v: &str| {
        if dtype == DataType::BFloat16 {
            format!("as_type<float4>(uint4({v}) << 16u)")
        } else {
            format!("float4(as_type<half4>({v}))")
        }
    };
    let w_a0 = widen_0("ushort4(w0[idx2])");
    let w_b0 = widen_0("ushort4(w0[idx2 + 1])");
    let w_a1 = widen_0("ushort4(w1[idx2])");
    let w_b1 = widen_0("ushort4(w1[idx2 + 1])");
    let w_a2 = widen_0("ushort4(w2[idx2])");
    let w_b2 = widen_0("ushort4(w2[idx2 + 1])");
    let w_a3 = widen_0("ushort4(w3[idx2])");
    let w_b3 = widen_0("ushort4(w3[idx2 + 1])");
    format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup float4 partials[{sg_per_slice}];
  int local = ucl::GetLocalId<0>();
  int part = local % 32;
  int sg = local / 32;
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const packed_ushort4* weights =
      reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle());
  device const packed_ushort4* w0 = weights + c0 * {vec4};
  device const packed_ushort4* w1 = weights + c1 * {vec4};
  device const packed_ushort4* w2 = weights + c2 * {vec4};
  device const packed_ushort4* w3 = weights + c3 * {vec4};
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (int i = local; i < {vec8}; i += {stride}) {{
    int idx2 = i * 2;
    float4 x0 = args.x.Read(0, 0, idx2);
    float4 x1 = args.x.Read(0, 0, idx2 + 1);
    t0 += dot(x0, {w_a0}) + dot(x1, {w_b0});
    t1 += dot(x0, {w_a1}) + dot(x1, {w_b1});
    t2 += dot(x0, {w_a2}) + dot(x1, {w_b2});
    t3 += dot(x0, {w_a3}) + dot(x1, {w_b3});
  }}
  float r0 = ucl::SubGroupReduceAdd(t0);
  float r1 = ucl::SubGroupReduceAdd(t1);
  float r2 = ucl::SubGroupReduceAdd(t2);
  float r3 = ucl::SubGroupReduceAdd(t3);
  if (part == 0) partials[sg] = float4(r0, r1, r2, r3);
  ucl::SyncThreads<WorkGroup, Local>();
  if (local == 0) {{
    float4 sum = float4(0.0f);
    for (int s = 0; s < {sg_per_slice}; ++s) sum += partials[s];
    float4 result = float4(
        sum.x,
        base_col + 1 < {columns} ? sum.y : 0.0f,
        base_col + 2 < {columns} ? sum.z : 0.0f,
        base_col + 3 < {columns} ? sum.w : 0.0f);
    args.output.Write(result, 0, 0, slice);
  }}
}}
"#
    )
}

/// Fuse a single-row Q8_0 projection (`n = groups * 2 * half_width`) followed by
/// `Reshape([1,1,groups,2*half_width]) -> Slice(0..half_width) & Slice(half_width..2*half_width) [+ Sigmoid]`
/// into one zero-barrier 2-output Metal shader (QSA Q+gate fusion, -40 dispatches).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_q8_split_gate(
    builder: &mut crate::drift::builder::Builder,
    proj: &Node,
    activation: &crate::drift::builder::Value,
    weights: &crate::drift::builder::Value,
    input_shape: &[usize],
    groups: usize,
    half_width: usize,
    out0_shape: [i32; 4],
    out1_shape: [i32; 4],
    out1_flat: bool,
    apply_sigmoid: bool,
) -> Result<(crate::drift::builder::Value, crate::drift::builder::Value)> {
    use crate::drift::builder::{Scalar, Tensor};

    let matrix = Matrix::from_node(proj)?;
    let depth = *input_shape
        .last()
        .ok_or_else(|| invalid("Q8 split-gate requires activation depth"))?;
    let rows = nxrt_ir::checked_numel(&input_shape[..input_shape.len() - 1])
        .ok_or_else(|| invalid("Q8 split-gate row count overflows"))?;
    let columns = groups * 2 * half_width;
    if matrix.weights != DataType::Uint8
        || rows != 1
        || matrix.k != depth
        || matrix.n != columns
        || !half_width.is_multiple_of(4)
        || depth / 32 <= BLOCKS_PER_PARTIAL
    {
        return Err(invalid("Q8 split-gate geometry mismatch"));
    }
    let blocks = depth / 32;
    let total_slices = columns / 4;
    let half_slices = half_width / 4;
    let group_slices = half_slices * 2;
    let sg_per_wg = if total_slices >= 4 && builder.supports_x_workgroup(128)? {
        4usize
    } else {
        1usize
    };
    let wg_threads = (sg_per_wg * 32) as u32;
    let groups_z = total_slices.div_ceil(sg_per_wg) as u32;
    let act_wire = builder.reshape(activation, [1, 1, 1, depth as i32])?;
    let gate_transform = if apply_sigmoid {
        r#"
      float4 ge = exp(-abs(result));
      result = select(ge / (1.0f + ge), 1.0f / (1.0f + ge), result >= 0.0f);"#
    } else {
        ""
    };
    let write_out1 = if out1_flat {
        format!("args.out1.Write(result, 0, 0, head * {half_slices} + (local_s - {half_slices}));")
    } else {
        format!("args.out1.Write(result, head, 0, local_s - {half_slices});")
    };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_char4 values[8]; }};
  int local = ucl::GetLocalId<0>();
  int part = local % 32;
  int sg = local / 32;
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (slice >= {total_slices}) return;
  int base_col = slice * 4;
  device const Q8Block* weights =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* w0 = weights + base_col * {blocks};
  device const Q8Block* w1 = weights + (base_col + 1) * {blocks};
  device const Q8Block* w2 = weights + (base_col + 2) * {blocks};
  device const Q8Block* w3 = weights + (base_col + 3) * {blocks};
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (int block = part; block < {blocks}; block += 32) {{
    device const Q8Block& b0 = w0[block];
    device const Q8Block& b1 = w1[block];
    device const Q8Block& b2 = w2[block];
    device const Q8Block& b3 = w3[block];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int word = 0; word < 8; ++word) {{
      float4 x = args.x.Read(0, 0, block * 8 + word);
      d0 += dot(x, float4(b0.values[word]));
      d1 += dot(x, float4(b1.values[word]));
      d2 += dot(x, float4(b2.values[word]));
      d3 += dot(x, float4(b3.values[word]));
    }}
    t0 = fma(float(b0.scale), d0, t0);
    t1 = fma(float(b1.scale), d1, t1);
    t2 = fma(float(b2.scale), d2, t2);
    t3 = fma(float(b3.scale), d3, t3);
  }}
  float r0 = ucl::SubGroupReduceAdd(t0);
  float r1 = ucl::SubGroupReduceAdd(t1);
  float r2 = ucl::SubGroupReduceAdd(t2);
  float r3 = ucl::SubGroupReduceAdd(t3);
  if (part == 0) {{
    float4 result = float4(r0, r1, r2, r3);
    int head = slice / {group_slices};
    int local_s = slice % {group_slices};
    if (local_s < {half_slices}) {{
      args.out0.Write(result, head, 0, local_s);
    }} else {{{gate_transform}
      {write_out1}
    }}
  }}
}}
"#
    );
    let out0_wire = Tensor::new([1, 1, groups as i32, half_width as i32], Scalar::F32)?;
    let out1_wire = if out1_flat {
        Tensor::new([1, 1, 1, (groups * half_width) as i32], Scalar::F32)?
    } else {
        Tensor::new([1, 1, groups as i32, half_width as i32], Scalar::F32)?
    };
    // SAFETY: validated Q8_0 weight extent and disjoint per-slice output writes.
    let res = unsafe {
        builder.shader(
            &source,
            &[(c"x", &act_wire), (c"weights", weights)],
            &[(c"out0", out0_wire), (c"out1", out1_wire)],
            Some([wg_threads, 1, groups_z]),
            Some([wg_threads, 1, 1]),
        )
    }?;
    let o0 = builder.reshape(&res[0], out0_shape)?;
    let o1 = builder.reshape(&res[1], out1_shape)?;
    Ok((o0, o1))
}

/// Fuse QSA `Q+gate` (`Q8SplitGate`) with paired `K+V` (`Q8KvPair`) sharing the
/// exact same single-row activation into one 4-output Q8_0 shader (`-10` dispatches).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_q8_qkv_gate(
    builder: &mut crate::drift::builder::Builder,
    q_proj: &Node,
    k_proj: &Node,
    v_proj: &Node,
    activation: &crate::drift::builder::Value,
    w_q: &crate::drift::builder::Value,
    w_k: &crate::drift::builder::Value,
    w_v: &crate::drift::builder::Value,
    input_shape: &[usize],
    groups: usize,
    half_width: usize,
    out_q_shape: [i32; 4],
    out_g_shape: [i32; 4],
    out_k_shape: [i32; 4],
    out_v_shape: [i32; 4],
    out_g_flat: bool,
    apply_sigmoid: bool,
) -> Result<(
    crate::drift::builder::Value,
    crate::drift::builder::Value,
    crate::drift::builder::Value,
    crate::drift::builder::Value,
)> {
    use crate::drift::builder::{Scalar, Tensor};

    let mq = Matrix::from_node(q_proj)?;
    let mk = Matrix::from_node(k_proj)?;
    let mv = Matrix::from_node(v_proj)?;
    let depth = *input_shape
        .last()
        .ok_or_else(|| invalid("Q8 QKV+gate requires activation depth"))?;
    let rows = nxrt_ir::checked_numel(&input_shape[..input_shape.len() - 1])
        .ok_or_else(|| invalid("Q8 QKV+gate row count overflows"))?;
    let q_columns = groups * 2 * half_width;
    if rows != 1
        || mq.weights != DataType::Uint8
        || mk.weights != DataType::Uint8
        || mv.weights != DataType::Uint8
        || mq.k != depth
        || mk.k != depth
        || mv.k != depth
        || mq.n != q_columns
        || mk.n != mv.n
        || !half_width.is_multiple_of(4)
        || !mk.n.is_multiple_of(4)
        || depth / 32 <= BLOCKS_PER_PARTIAL
    {
        return Err(invalid("Q8 QKV+gate geometry mismatch"));
    }
    let blocks = depth / 32;
    let q_slices = q_columns / 4;
    let kv_slices = mk.n / 4;
    let qk_slices = q_slices + kv_slices;
    let total_slices = q_slices + 2 * kv_slices;
    let half_slices = half_width / 4;
    let group_slices = half_slices * 2;
    let sg_per_wg = if total_slices >= 4 && builder.supports_x_workgroup(128)? {
        4usize
    } else {
        1usize
    };
    let wg_threads = (sg_per_wg * 32) as u32;
    let groups_z = total_slices.div_ceil(sg_per_wg) as u32;
    let act_wire = builder.reshape(activation, [1, 1, 1, depth as i32])?;
    let gate_transform = if apply_sigmoid {
        r#"
        float4 ge = exp(-abs(result));
        result = select(ge / (1.0f + ge), 1.0f / (1.0f + ge), result >= 0.0f);"#
    } else {
        ""
    };
    let write_out_g = if out_g_flat {
        format!("args.out_g.Write(result, 0, 0, head * {half_slices} + (local_s - {half_slices}));")
    } else {
        format!("args.out_g.Write(result, head, 0, local_s - {half_slices});")
    };
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int b_lane = part >> 2;
  int w_lane = part & 3;
  int sg = local >> 5;
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (slice >= {total_slices}) return;
  device const Q8Block* weights;
  int local_slice;
  if (slice < {q_slices}) {{
    weights = reinterpret_cast<device const Q8Block*>(args.w_q.GetHandle());
    local_slice = slice;
  }} else if (slice < {qk_slices}) {{
    weights = reinterpret_cast<device const Q8Block*>(args.w_k.GetHandle());
    local_slice = slice - {q_slices};
  }} else {{
    weights = reinterpret_cast<device const Q8Block*>(args.w_v.GetHandle());
    local_slice = slice - {qk_slices};
  }}
  int base_col = local_slice * 4;
  device const Q8Block* w0 = weights + base_col * {blocks};
  device const Q8Block* w1 = weights + (base_col + 1) * {blocks};
  device const Q8Block* w2 = weights + (base_col + 2) * {blocks};
  device const Q8Block* w3 = weights + (base_col + 3) * {blocks};
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (int block = b_lane; block < {blocks}; block += 8) {{
    int s0 = block * 8 + w_lane * 2;
    float4 x0 = args.x.Read(0, 0, s0);
    float4 x1 = args.x.Read(0, 0, s0 + 1);
    device const Q8Block& b0 = w0[block];
    ushort4 u0 = ushort4(b0.values[w_lane]);
    t0 = fma(float(b0.scale), dot(x0, float4(as_type<char4>(u0.xy))) + dot(x1, float4(as_type<char4>(u0.zw))), t0);
    device const Q8Block& b1 = w1[block];
    ushort4 u1 = ushort4(b1.values[w_lane]);
    t1 = fma(float(b1.scale), dot(x0, float4(as_type<char4>(u1.xy))) + dot(x1, float4(as_type<char4>(u1.zw))), t1);
    device const Q8Block& b2 = w2[block];
    ushort4 u2 = ushort4(b2.values[w_lane]);
    t2 = fma(float(b2.scale), dot(x0, float4(as_type<char4>(u2.xy))) + dot(x1, float4(as_type<char4>(u2.zw))), t2);
    device const Q8Block& b3 = w3[block];
    ushort4 u3 = ushort4(b3.values[w_lane]);
    t3 = fma(float(b3.scale), dot(x0, float4(as_type<char4>(u3.xy))) + dot(x1, float4(as_type<char4>(u3.zw))), t3);
  }}
  float r0 = ucl::SubGroupReduceAdd(t0);
  float r1 = ucl::SubGroupReduceAdd(t1);
  float r2 = ucl::SubGroupReduceAdd(t2);
  float r3 = ucl::SubGroupReduceAdd(t3);
  if (part == 0) {{
    float4 result = float4(r0, r1, r2, r3);
    if (slice < {q_slices}) {{
      int head = slice / {group_slices};
      int local_s = slice % {group_slices};
      if (local_s < {half_slices}) {{
        args.out_q.Write(result, head, 0, local_s);
      }} else {{{gate_transform}
        {write_out_g}
      }}
    }} else if (slice < {qk_slices}) {{
      args.out_k.Write(result, 0, 0, local_slice);
    }} else {{
      args.out_v.Write(result, 0, 0, local_slice);
    }}
  }}
}}
"#
    );
    let oq_wire = Tensor::new([1, 1, groups as i32, half_width as i32], Scalar::F32)?;
    let og_wire = if out_g_flat {
        Tensor::new([1, 1, 1, (groups * half_width) as i32], Scalar::F32)?
    } else {
        Tensor::new([1, 1, groups as i32, half_width as i32], Scalar::F32)?
    };
    let kv_wire = Tensor::new([1, 1, 1, mk.n as i32], Scalar::F32)?;
    // SAFETY: validated Q8_0 weight extents and disjoint per-slice writes across 4 outputs.
    let res = unsafe {
        builder.shader(
            &source,
            &[
                (c"x", &act_wire),
                (c"w_q", w_q),
                (c"w_k", w_k),
                (c"w_v", w_v),
            ],
            &[
                (c"out_q", oq_wire),
                (c"out_g", og_wire),
                (c"out_k", kv_wire),
                (c"out_v", kv_wire),
            ],
            Some([wg_threads, 1, groups_z]),
            Some([wg_threads, 1, 1]),
        )
    }?;
    let oq = builder.reshape(&res[0], out_q_shape)?;
    let og = builder.reshape(&res[1], out_g_shape)?;
    let ok = builder.reshape(&res[2], out_k_shape)?;
    let ov = builder.reshape(&res[3], out_v_shape)?;
    Ok((oq, og, ok, ov))
}

/// Fuse two single-row Q8_0 projections sharing one activation and identical
/// `[n, k]` geometry (e.g. QSA K and V `[512, 2048]`) into one 2-output shader,
/// doubling slice occupancy and cutting dispatch count in half.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_q8_kv_pair(
    builder: &mut crate::drift::builder::Builder,
    proj_a: &Node,
    proj_b: &Node,
    activation: &crate::drift::builder::Value,
    weights_a: &crate::drift::builder::Value,
    weights_b: &crate::drift::builder::Value,
    input_shape: &[usize],
    out_a_shape: [i32; 4],
    out_b_shape: [i32; 4],
) -> Result<(crate::drift::builder::Value, crate::drift::builder::Value)> {
    use crate::drift::builder::{Scalar, Tensor};

    let ma = Matrix::from_node(proj_a)?;
    let mb = Matrix::from_node(proj_b)?;
    let depth = *input_shape
        .last()
        .ok_or_else(|| invalid("Q8 KV pair requires activation depth"))?;
    let rows = nxrt_ir::checked_numel(&input_shape[..input_shape.len() - 1])
        .ok_or_else(|| invalid("Q8 KV pair row count overflows"))?;
    if rows != 1
        || ma.weights != DataType::Uint8
        || mb.weights != DataType::Uint8
        || ma.k != depth
        || mb.k != depth
        || ma.n != mb.n
        || !ma.n.is_multiple_of(4)
        || depth / 32 <= BLOCKS_PER_PARTIAL
    {
        return Err(invalid("Q8 KV pair geometry mismatch"));
    }
    let columns = ma.n;
    let blocks = depth / 32;
    let half_slices = columns / 4;
    let total_slices = half_slices * 2;
    let sg_per_slice =
        if total_slices <= 256 && blocks >= 128 && builder.supports_x_workgroup(128)? {
            4usize
        } else if blocks >= 64 && builder.supports_x_workgroup(64)? {
            2usize
        } else {
            1usize
        };
    let stride = sg_per_slice * 32;
    let wg_threads = stride as u32;
    let act_wire = builder.reshape(activation, [1, 1, 1, depth as i32])?;
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_char4 values[8]; }};
  threadgroup float4 partials[{sg_per_slice}];
  int local = ucl::GetLocalId<0>();
  int part = local % 32;
  int sg = local / 32;
  int slice = ucl::GetGlobalId<2>();
  if (slice >= {total_slices}) return;
  bool second = slice >= {half_slices};
  int local_slice = second ? slice - {half_slices} : slice;
  int base_col = local_slice * 4;
  device const Q8Block* weights = reinterpret_cast<device const Q8Block*>(
      second ? args.weights_b.GetHandle() : args.weights_a.GetHandle());
  device const Q8Block* w0 = weights + base_col * {blocks};
  device const Q8Block* w1 = weights + (base_col + 1) * {blocks};
  device const Q8Block* w2 = weights + (base_col + 2) * {blocks};
  device const Q8Block* w3 = weights + (base_col + 3) * {blocks};
  float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
  for (int block = local; block < {blocks}; block += {stride}) {{
    device const Q8Block& b0 = w0[block];
    device const Q8Block& b1 = w1[block];
    device const Q8Block& b2 = w2[block];
    device const Q8Block& b3 = w3[block];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int word = 0; word < 8; ++word) {{
      float4 x = args.x.Read(0, 0, block * 8 + word);
      d0 += dot(x, float4(b0.values[word]));
      d1 += dot(x, float4(b1.values[word]));
      d2 += dot(x, float4(b2.values[word]));
      d3 += dot(x, float4(b3.values[word]));
    }}
    t0 = fma(float(b0.scale), d0, t0);
    t1 = fma(float(b1.scale), d1, t1);
    t2 = fma(float(b2.scale), d2, t2);
    t3 = fma(float(b3.scale), d3, t3);
  }}
  float r0 = ucl::SubGroupReduceAdd(t0);
  float r1 = ucl::SubGroupReduceAdd(t1);
  float r2 = ucl::SubGroupReduceAdd(t2);
  float r3 = ucl::SubGroupReduceAdd(t3);
  if (part == 0) partials[sg] = float4(r0, r1, r2, r3);
  ucl::SyncThreads<WorkGroup, Local>();
  if (local == 0) {{
    float4 sum = float4(0.0f);
    for (int s = 0; s < {sg_per_slice}; ++s) sum += partials[s];
    if (second) {{
      args.out_b.Write(sum, 0, 0, local_slice);
    }} else {{
      args.out_a.Write(sum, 0, 0, local_slice);
    }}
  }}
}}
"#
    );
    let wire = Tensor::new([1, 1, 1, columns as i32], Scalar::F32)?;
    // SAFETY: validated Q8_0 weight banks and disjoint per-slice output writes.
    let res = unsafe {
        builder.shader(
            &source,
            &[
                (c"x", &act_wire),
                (c"weights_a", weights_a),
                (c"weights_b", weights_b),
            ],
            &[(c"out_a", wire), (c"out_b", wire)],
            Some([wg_threads, 1, total_slices as u32]),
            Some([wg_threads, 1, 1]),
        )
    }?;
    let oa = builder.reshape(&res[0], out_a_shape)?;
    let ob = builder.reshape(&res[1], out_b_shape)?;
    Ok((oa, ob))
}

/// Fuse a single-row Q8_0 projection (e.g. GDN `in_proj_qkvz` `[12288, 2048]`)
/// with a single-row BF16/F16 projection sharing the exact same activation
/// (e.g. GDN `in_proj_ba` `[64, 2048]`) into one 2-output shader, eliminating
/// the tiny low-occupancy BF16 dispatch (`-30` dispatches across 30 GDN layers).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_q8_half_pair(
    builder: &mut crate::drift::builder::Builder,
    q8_proj: &Node,
    half_proj: &Node,
    activation: &crate::drift::builder::Value,
    q8_weights: &crate::drift::builder::Value,
    half_weights: &crate::drift::builder::Value,
    input_shape: &[usize],
    out_q8_shape: [i32; 4],
    out_half_shape: [i32; 4],
) -> Result<(crate::drift::builder::Value, crate::drift::builder::Value)> {
    use crate::drift::builder::{Scalar, Tensor};

    let mq = Matrix::from_node(q8_proj)?;
    let mh = Matrix::from_node(half_proj)?;
    let depth = *input_shape
        .last()
        .ok_or_else(|| invalid("Q8+half pair requires activation depth"))?;
    let rows = nxrt_ir::checked_numel(&input_shape[..input_shape.len() - 1])
        .ok_or_else(|| invalid("Q8+half pair row count overflows"))?;
    if rows != 1
        || mq.weights != DataType::Uint8
        || !matches!(mh.weights, DataType::BFloat16 | DataType::Float16)
        || mq.k != depth
        || mh.k != depth
        || !mq.n.is_multiple_of(4)
        || !mh.n.is_multiple_of(4)
        || !depth.is_multiple_of(32)
        || depth / 32 <= BLOCKS_PER_PARTIAL
    {
        return Err(invalid("Q8+half pair geometry mismatch"));
    }
    let blocks = depth / 32;
    let vec4 = depth / 4;
    let vec8 = depth / 8;
    let q8_slices = mq.n / 4;
    let half_slices = mh.n / 4;
    let total_slices = q8_slices + half_slices;
    let sg_per_wg = if total_slices >= 4 && builder.supports_x_workgroup(128)? {
        4usize
    } else {
        1usize
    };
    let wg_threads = (sg_per_wg * 32) as u32;
    let groups_z = total_slices.div_ceil(sg_per_wg) as u32;
    let act_wire = builder.reshape(activation, [1, 1, 1, depth as i32])?;
    let widen = |v: &str| {
        if mh.weights == DataType::BFloat16 {
            format!("as_type<float4>(uint4({v}) << 16u)")
        } else {
            format!("float4(as_type<half4>({v}))")
        }
    };
    let w_a0 = widen("ushort4(h0[idx2])");
    let w_b0 = widen("ushort4(h0[idx2 + 1])");
    let w_a1 = widen("ushort4(h1[idx2])");
    let w_b1 = widen("ushort4(h1[idx2 + 1])");
    let w_a2 = widen("ushort4(h2[idx2])");
    let w_b2 = widen("ushort4(h2[idx2 + 1])");
    let w_a3 = widen("ushort4(h3[idx2])");
    let w_b3 = widen("ushort4(h3[idx2 + 1])");
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int sg = local >> 5;
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (slice >= {total_slices}) return;
  if (slice < {q8_slices}) {{
    int b_lane = part >> 2;
    int w_lane = part & 3;
    int base_col = slice * 4;
    device const Q8Block* weights =
        reinterpret_cast<device const Q8Block*>(args.w_q8.GetHandle());
    device const Q8Block* w0 = weights + base_col * {blocks};
    device const Q8Block* w1 = weights + (base_col + 1) * {blocks};
    device const Q8Block* w2 = weights + (base_col + 2) * {blocks};
    device const Q8Block* w3 = weights + (base_col + 3) * {blocks};
    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    for (int block = b_lane; block < {blocks}; block += 8) {{
      int s0 = block * 8 + w_lane * 2;
      float4 x0 = args.x.Read(0, 0, s0);
      float4 x1 = args.x.Read(0, 0, s0 + 1);
      device const Q8Block& b0 = w0[block];
      ushort4 u0 = ushort4(b0.values[w_lane]);
      t0 = fma(float(b0.scale), dot(x0, float4(as_type<char4>(u0.xy))) + dot(x1, float4(as_type<char4>(u0.zw))), t0);
      device const Q8Block& b1 = w1[block];
      ushort4 u1 = ushort4(b1.values[w_lane]);
      t1 = fma(float(b1.scale), dot(x0, float4(as_type<char4>(u1.xy))) + dot(x1, float4(as_type<char4>(u1.zw))), t1);
      device const Q8Block& b2 = w2[block];
      ushort4 u2 = ushort4(b2.values[w_lane]);
      t2 = fma(float(b2.scale), dot(x0, float4(as_type<char4>(u2.xy))) + dot(x1, float4(as_type<char4>(u2.zw))), t2);
      device const Q8Block& b3 = w3[block];
      ushort4 u3 = ushort4(b3.values[w_lane]);
      t3 = fma(float(b3.scale), dot(x0, float4(as_type<char4>(u3.xy))) + dot(x1, float4(as_type<char4>(u3.zw))), t3);
    }}
    float r0 = ucl::SubGroupReduceAdd(t0);
    float r1 = ucl::SubGroupReduceAdd(t1);
    float r2 = ucl::SubGroupReduceAdd(t2);
    float r3 = ucl::SubGroupReduceAdd(t3);
    if (part == 0) {{
      float4 out_val = float4(r0, r1, r2, r3);
      args.out_q8.Write(out_val, 0, 0, slice);
    }}
  }} else {{
    int hs = slice - {q8_slices};
    int base_col = hs * 4;
    device const packed_ushort4* hw =
        reinterpret_cast<device const packed_ushort4*>(args.w_half.GetHandle());
    device const packed_ushort4* h0 = hw + base_col * {vec4};
    device const packed_ushort4* h1 = hw + (base_col + 1) * {vec4};
    device const packed_ushort4* h2 = hw + (base_col + 2) * {vec4};
    device const packed_ushort4* h3 = hw + (base_col + 3) * {vec4};
    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);
    for (int idx = part; idx < {vec8}; idx += 32) {{
      int idx2 = idx * 2;
      float4 xa = args.x.Read(0, 0, idx2);
      float4 xb = args.x.Read(0, 0, idx2 + 1);
      a0 = fma(xa, {w_a0}, fma(xb, {w_b0}, a0));
      a1 = fma(xa, {w_a1}, fma(xb, {w_b1}, a1));
      a2 = fma(xa, {w_a2}, fma(xb, {w_b2}, a2));
      a3 = fma(xa, {w_a3}, fma(xb, {w_b3}, a3));
    }}
    float r0 = ucl::SubGroupReduceAdd((a0.x + a0.y) + (a0.z + a0.w));
    float r1 = ucl::SubGroupReduceAdd((a1.x + a1.y) + (a1.z + a1.w));
    float r2 = ucl::SubGroupReduceAdd((a2.x + a2.y) + (a2.z + a2.w));
    float r3 = ucl::SubGroupReduceAdd((a3.x + a3.y) + (a3.z + a3.w));
    if (part == 0) {{
      float4 out_val = float4(r0, r1, r2, r3);
      args.out_half.Write(out_val, 0, 0, hs);
    }}
  }}
}}
"#
    );
    let oq_wire = Tensor::new([1, 1, 1, mq.n as i32], Scalar::F32)?;
    let oh_wire = Tensor::new([1, 1, 1, mh.n as i32], Scalar::F32)?;
    // SAFETY: validated Q8_0 and half weight extents and disjoint per-slice writes.
    let res = unsafe {
        builder.shader(
            &source,
            &[
                (c"x", &act_wire),
                (c"w_q8", q8_weights),
                (c"w_half", half_weights),
            ],
            &[(c"out_q8", oq_wire), (c"out_half", oh_wire)],
            Some([wg_threads, 1, groups_z]),
            Some([wg_threads, 1, 1]),
        )
    }?;
    let oq = builder.reshape(&res[0], out_q8_shape)?;
    let oh = builder.reshape(&res[1], out_half_shape)?;
    Ok((oq, oh))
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

/// Emit a fused packed SwiGLU pair (`Swish(x @ W_gate^T) * (x @ W_up^T)`) in one
/// Metal dispatch, loading `x` once per block across both banks and four columns.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_packed_swiglu(
    builder: &mut crate::drift::builder::Builder,
    gate_node: &Node,
    up_node: &Node,
    activation: &crate::drift::builder::Value,
    gate_weights: &crate::drift::builder::Value,
    up_weights: &crate::drift::builder::Value,
    input_shape: &[usize],
    output_shape: &[usize],
) -> Result<crate::drift::builder::Value> {
    use crate::drift::builder::{Scalar, Tensor};
    let gate_m = Matrix::from_node(gate_node)?;
    let up_m = Matrix::from_node(up_node)?;
    let Some((&depth, prefix)) = input_shape.split_last() else {
        return Err(invalid("packed SwiGLU needs an activation channel axis"));
    };
    let rows = nxrt_ir::checked_numel(prefix)
        .ok_or_else(|| invalid("packed SwiGLU activation row count overflows"))?;
    let Some((&columns, out_prefix)) = output_shape.split_last() else {
        return Err(invalid("packed SwiGLU needs an output channel axis"));
    };
    let Some(format @ (Format::Q4_0 | Format::Q8_0)) = gate_m.format else {
        return Err(invalid(format!(
            "packed SwiGLU gate has format {:?}. Use Q4_0 or Q8_0 for both banks",
            gate_m.format
        )));
    };
    if gate_m.weights != DataType::Uint8
        || up_m.weights != DataType::Uint8
        || up_m.format != gate_m.format
        || gate_m.n != columns
        || up_m.n != columns
        || gate_m.k != depth
        || up_m.k != depth
        || prefix != out_prefix
        || rows == 0
        || rows > 8
    {
        return Err(invalid(format!(
            "packed SwiGLU requires matching Q4_0 or Q8_0 banks [{columns}, {depth}] and 1..=8 matching rows, got gate {:?} [{}, {}], up {:?} [{}, {}], input {input_shape:?}, output {output_shape:?}. Use separate projections for incompatible banks",
            gate_m.format, gate_m.n, gate_m.k, up_m.format, up_m.n, up_m.k
        )));
    }
    let (block, _) = format.block();
    let blocks = depth / block;
    let slices = columns.div_ceil(4);
    let sg_per_slice = if slices >= 512 || blocks < 32 {
        1usize
    } else if slices < 256 && blocks >= 128 && builder.supports_x_workgroup(128)? {
        4
    } else if builder.supports_x_workgroup(64)? {
        2
    } else {
        1
    };
    let activation_wire =
        super::bhwc(&[rows, depth]).ok_or_else(|| invalid("activation exceeds GPU limits"))?;
    let output_wire =
        super::bhwc(&[rows, columns]).ok_or_else(|| invalid("output exceeds GPU limits"))?;
    let output_bhwc =
        super::bhwc(output_shape).ok_or_else(|| invalid("output rank exceeds GPU limits"))?;
    let activation = builder.reshape(activation, activation_wire)?;
    let (grid, group, source) = if format == Format::Q4_0 {
        let groups = projection_subgroups(builder, Format::Q4_0, rows, slices)?;
        let threads = (groups * 32) as u32;
        (
            Some([threads, rows as u32, slices.div_ceil(groups) as u32]),
            Some([threads, 1, 1]),
            metal_q4_0_projection(columns, blocks, groups, true),
        )
    } else if rows >= 2 {
        if sg_per_slice == 1 {
            let sg_per_wg = if slices >= 4 && builder.supports_x_workgroup(128)? {
                4usize
            } else {
                1usize
            };
            let wg_threads = (sg_per_wg * 32) as u32;
            (
                Some([wg_threads, 1, slices.div_ceil(sg_per_wg) as u32]),
                Some([wg_threads, 1, 1]),
                metal_q8_swiglu_small_m(rows, columns, blocks, sg_per_wg, 1),
            )
        } else {
            let wg_threads = (sg_per_slice * 32) as u32;
            (
                Some([wg_threads, 1, slices as u32]),
                Some([wg_threads, 1, 1]),
                metal_q8_swiglu_small_m(rows, columns, blocks, 1, sg_per_slice),
            )
        }
    } else if sg_per_slice == 1 {
        let sg_per_wg = if slices >= 4 && builder.supports_x_workgroup(128)? {
            4usize
        } else {
            1usize
        };
        let wg_threads = (sg_per_wg * 32) as u32;
        (
            Some([wg_threads, rows as u32, slices.div_ceil(sg_per_wg) as u32]),
            Some([wg_threads, 1, 1]),
            metal_q8_swiglu_4col(columns, blocks, sg_per_wg),
        )
    } else {
        let wg_threads = (sg_per_slice * 32) as u32;
        (
            Some([wg_threads, rows as u32, slices as u32]),
            Some([wg_threads, 1, 1]),
            metal_q8_swiglu_4col_split(columns, blocks, sg_per_slice),
        )
    };
    // SAFETY: gate and up packed bank extents and activation/output shapes were
    // validated above; every column index is clamped to `columns - 1`.
    let result = unsafe {
        builder.shader(
            &source,
            &[
                (c"x", &activation),
                (c"weights", gate_weights),
                (c"up_weights", up_weights),
            ],
            &[(c"output", Tensor::new(output_wire, Scalar::F32)?)],
            grid,
            group,
        )
    }?;
    builder.reshape(&result[0], output_bhwc)
}

/// Fuse single-row Q8_0 SwiGLU (`shared_expert` `[512+512, 2048]`) with a
/// paired FP32 transposed-RHS MatMul (`MoE router` `[256, 2048]` + optional
/// `shared_expert_gate` `[1, 2048]`) sharing the exact same activation into one
/// dispatch (`-40` dispatches across all 40 MoE layers).
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_graph_q8_swiglu_router(
    builder: &mut crate::drift::builder::Builder,
    gate_node: &Node,
    up_node: &Node,
    activation: &crate::drift::builder::Value,
    gate_weights: &crate::drift::builder::Value,
    up_weights: &crate::drift::builder::Value,
    router_weights: &crate::drift::builder::Value,
    scalar_weights: &crate::drift::builder::Value,
    flat_router_weights: bool,
    input_shape: &[usize],
    swiglu_out_shape: &[usize],
    router_out_shape: [i32; 4],
    scalar_out_shape: [i32; 4],
) -> Result<(
    crate::drift::builder::Value,
    crate::drift::builder::Value,
    crate::drift::builder::Value,
)> {
    use crate::drift::builder::{Scalar, Tensor};
    let gate_m = Matrix::from_node(gate_node)?;
    let up_m = Matrix::from_node(up_node)?;
    let Some((&depth, prefix)) = input_shape.split_last() else {
        return Err(invalid("Q8 SwiGLU+router needs activation depth"));
    };
    let rows = nxrt_ir::checked_numel(prefix)
        .ok_or_else(|| invalid("Q8 SwiGLU+router row count overflows"))?;
    let Some((&columns, out_prefix)) = swiglu_out_shape.split_last() else {
        return Err(invalid("Q8 SwiGLU+router needs SwiGLU output channels"));
    };
    let router_cols = router_out_shape[3] as usize;
    if rows != 1
        || prefix != out_prefix
        || gate_m.weights != DataType::Uint8
        || up_m.weights != DataType::Uint8
        || gate_m.format != Some(Format::Q8_0)
        || up_m.format != Some(Format::Q8_0)
        || gate_m.n != columns
        || up_m.n != columns
        || gate_m.k != depth
        || up_m.k != depth
        || !columns.is_multiple_of(4)
        || !router_cols.is_multiple_of(4)
        || !depth.is_multiple_of(32)
        || depth / 32 < 32
        || !builder.supports_x_workgroup(64)?
    {
        return Err(invalid("Q8 SwiGLU+router geometry mismatch"));
    }
    let blocks = depth / 32;
    let swiglu_slices = columns / 4;
    let router_slices = router_cols / 4;
    // Give each router float4 slice and the scalar gate their own full 64-thread
    // workgroup (8 iterations over inner_slices=512 instead of 64 iterations on
    // 8 threads) so the router branch finishes in lockstep with the SwiGLU WGs.
    let router_wgs = router_slices + 1;
    let total_wgs = swiglu_slices + router_wgs;
    let act_wire = builder.reshape(activation, [1, 1, 1, depth as i32])?;
    let sw_out_wire = Tensor::new([1, 1, 1, columns as i32], Scalar::F32)?;
    let rt_out_wire = Tensor::new([1, 1, 1, router_cols as i32], Scalar::F32)?;
    let sc_out_wire = Tensor::new([1, 1, 1, 1], Scalar::F32)?;
    let sw_bhwc =
        super::bhwc(swiglu_out_shape).ok_or_else(|| invalid("SwiGLU output exceeds GPU limits"))?;
    let read_router_col = |c: &str| {
        if flat_router_weights {
            format!("args.router_weights.Read(0, 0, {c} * inner_slices + k)")
        } else {
            format!("args.router_weights.Read({c}, 0, k)")
        }
    };
    let rr0 = read_router_col("c0");
    let rr1 = read_router_col("c1");
    let rr2 = read_router_col("c2");
    let rr3 = read_router_col("c3");
    let source = format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  threadgroup float4 pg[2];
  threadgroup float4 pu[2];
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int sg = local >> 5;
  int wg = ucl::GetGroupId<2>();
  if (wg < {swiglu_slices}) {{
    int b_lane = local >> 2;
    int w_lane = local & 3;
    int base_col = wg * 4;
    device const Q8Block* gw =
        reinterpret_cast<device const Q8Block*>(args.gate_weights.GetHandle());
    device const Q8Block* uw =
        reinterpret_cast<device const Q8Block*>(args.up_weights.GetHandle());
    device const Q8Block* g0 = gw + base_col * {blocks};
    device const Q8Block* g1 = gw + (base_col + 1) * {blocks};
    device const Q8Block* g2 = gw + (base_col + 2) * {blocks};
    device const Q8Block* g3 = gw + (base_col + 3) * {blocks};
    device const Q8Block* u0 = uw + base_col * {blocks};
    device const Q8Block* u1 = uw + (base_col + 1) * {blocks};
    device const Q8Block* u2 = uw + (base_col + 2) * {blocks};
    device const Q8Block* u3 = uw + (base_col + 3) * {blocks};
    float tg0 = 0.0f, tg1 = 0.0f, tg2 = 0.0f, tg3 = 0.0f;
    float tu0 = 0.0f, tu1 = 0.0f, tu2 = 0.0f, tu3 = 0.0f;
    for (int block = b_lane; block < {blocks}; block += 16) {{
      int s0 = block * 8 + w_lane * 2;
      float4 x0 = args.x.Read(0, 0, s0);
      float4 x1 = args.x.Read(0, 0, s0 + 1);
      device const Q8Block& bg0 = g0[block];
      ushort4 vg0 = ushort4(bg0.values[w_lane]);
      tg0 = fma(float(bg0.scale), dot(x0, float4(as_type<char4>(vg0.xy))) + dot(x1, float4(as_type<char4>(vg0.zw))), tg0);
      device const Q8Block& bg1 = g1[block];
      ushort4 vg1 = ushort4(bg1.values[w_lane]);
      tg1 = fma(float(bg1.scale), dot(x0, float4(as_type<char4>(vg1.xy))) + dot(x1, float4(as_type<char4>(vg1.zw))), tg1);
      device const Q8Block& bg2 = g2[block];
      ushort4 vg2 = ushort4(bg2.values[w_lane]);
      tg2 = fma(float(bg2.scale), dot(x0, float4(as_type<char4>(vg2.xy))) + dot(x1, float4(as_type<char4>(vg2.zw))), tg2);
      device const Q8Block& bg3 = g3[block];
      ushort4 vg3 = ushort4(bg3.values[w_lane]);
      tg3 = fma(float(bg3.scale), dot(x0, float4(as_type<char4>(vg3.xy))) + dot(x1, float4(as_type<char4>(vg3.zw))), tg3);
      device const Q8Block& bu0 = u0[block];
      ushort4 vu0 = ushort4(bu0.values[w_lane]);
      tu0 = fma(float(bu0.scale), dot(x0, float4(as_type<char4>(vu0.xy))) + dot(x1, float4(as_type<char4>(vu0.zw))), tu0);
      device const Q8Block& bu1 = u1[block];
      ushort4 vu1 = ushort4(bu1.values[w_lane]);
      tu1 = fma(float(bu1.scale), dot(x0, float4(as_type<char4>(vu1.xy))) + dot(x1, float4(as_type<char4>(vu1.zw))), tu1);
      device const Q8Block& bu2 = u2[block];
      ushort4 vu2 = ushort4(bu2.values[w_lane]);
      tu2 = fma(float(bu2.scale), dot(x0, float4(as_type<char4>(vu2.xy))) + dot(x1, float4(as_type<char4>(vu2.zw))), tu2);
      device const Q8Block& bu3 = u3[block];
      ushort4 vu3 = ushort4(bu3.values[w_lane]);
      tu3 = fma(float(bu3.scale), dot(x0, float4(as_type<char4>(vu3.xy))) + dot(x1, float4(as_type<char4>(vu3.zw))), tu3);
    }}
    float rg0 = ucl::SubGroupReduceAdd(tg0);
    float rg1 = ucl::SubGroupReduceAdd(tg1);
    float rg2 = ucl::SubGroupReduceAdd(tg2);
    float rg3 = ucl::SubGroupReduceAdd(tg3);
    float ru0 = ucl::SubGroupReduceAdd(tu0);
    float ru1 = ucl::SubGroupReduceAdd(tu1);
    float ru2 = ucl::SubGroupReduceAdd(tu2);
    float ru3 = ucl::SubGroupReduceAdd(tu3);
    if (part == 0) {{
      pg[sg] = float4(rg0, rg1, rg2, rg3);
      pu[sg] = float4(ru0, ru1, ru2, ru3);
    }}
    ucl::SyncThreads<WorkGroup, Local>();
    if (local == 0) {{
      float4 gsum = pg[0] + pg[1];
      float4 usum = pu[0] + pu[1];
      float4 ge = exp(-abs(gsum));
      float4 sig = select(ge / (1.0f + ge), 1.0f / (1.0f + ge), gsum >= 0.0f);
      float4 swiglu_out = (gsum * sig) * usum;
      args.out_swiglu.Write(swiglu_out, 0, 0, wg);
    }}
  }} else {{
    int rslice = wg - {swiglu_slices};
    int inner_slices = args.x.Slices();
    if (rslice == {router_slices}) {{
      float partial = 0.0f;
      for (int k = local; k < inner_slices; k += 64) {{
        float4 weight = args.scalar_weights.Read(0, 0, k);
        float4 x = args.x.Read(0, 0, k);
        partial += dot(weight, x);
      }}
      float s = ucl::SubGroupReduceAdd(partial);
      if (part == 0) pg[sg].x = s;
      ucl::SyncThreads<WorkGroup, Local>();
      if (local == 0) {{
        float sum = pg[0].x + pg[1].x;
        float gate_sig = 1.0f / (1.0f + exp(-sum));
        float4 gate_out = float4(gate_sig, 0.0f, 0.0f, 0.0f);
        args.out_scalar.Write(gate_out, 0, 0, 0);
      }}
    }} else {{
      int base_col = rslice * 4;
      int c0 = base_col;
      int c1 = min(base_col + 1, {router_cols} - 1);
      int c2 = min(base_col + 2, {router_cols} - 1);
      int c3 = min(base_col + 3, {router_cols} - 1);
      float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
      for (int k = local; k < inner_slices; k += 64) {{
        float4 x = args.x.Read(0, 0, k);
        t0 += dot({rr0}, x);
        t1 += dot({rr1}, x);
        t2 += dot({rr2}, x);
        t3 += dot({rr3}, x);
      }}
      float r0 = ucl::SubGroupReduceAdd(t0);
      float r1 = ucl::SubGroupReduceAdd(t1);
      float r2 = ucl::SubGroupReduceAdd(t2);
      float r3 = ucl::SubGroupReduceAdd(t3);
      if (part == 0) pg[sg] = float4(r0, r1, r2, r3);
      ucl::SyncThreads<WorkGroup, Local>();
      if (local == 0) {{
        float4 sum = pg[0] + pg[1];
        args.out_router.Write(sum, 0, 0, rslice);
      }}
    }}
  }}
}}
"#
    );
    // SAFETY: validated Q8_0 and FP32 weight extents and disjoint per-WG outputs.
    let res = unsafe {
        builder.shader(
            &source,
            &[
                (c"x", &act_wire),
                (c"gate_weights", gate_weights),
                (c"up_weights", up_weights),
                (c"router_weights", router_weights),
                (c"scalar_weights", scalar_weights),
            ],
            &[
                (c"out_swiglu", sw_out_wire),
                (c"out_router", rt_out_wire),
                (c"out_scalar", sc_out_wire),
            ],
            Some([64, 1, total_wgs as u32]),
            Some([64, 1, 1]),
        )
    }?;
    let o_sw = builder.reshape(&res[0], sw_bhwc)?;
    let o_rt = builder.reshape(&res[1], router_out_shape)?;
    let o_sc = builder.reshape(&res[2], scalar_out_shape)?;
    Ok((o_sw, o_rt, o_sc))
}

fn metal_q8_swiglu_small_m(
    rows: usize,
    columns: usize,
    blocks: usize,
    sg_per_wg: usize,
    sg_per_slice: usize,
) -> String {
    let last_col = columns - 1;
    let swiglu = packed_shader::SWIGLU_LANE;
    if sg_per_slice == 1 {
        return format!(
            r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int b_lane = part >> 2;
  int w_lane = part & 3;
  int sg = local >> 5;
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const Q8Block* wg =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* wu =
      reinterpret_cast<device const Q8Block*>(args.up_weights.GetHandle());
  float g0[{rows}]; float g1[{rows}]; float g2[{rows}]; float g3[{rows}];
  float u0[{rows}]; float u1[{rows}]; float u2[{rows}]; float u3[{rows}];
  for (int r = 0; r < {rows}; ++r) {{
    g0[r] = 0.0f; g1[r] = 0.0f; g2[r] = 0.0f; g3[r] = 0.0f;
    u0[r] = 0.0f; u1[r] = 0.0f; u2[r] = 0.0f; u3[r] = 0.0f;
  }}
  for (int block = b_lane; block < {blocks}; block += 8) {{
    int x_idx = block * 8 + w_lane * 2;
    for (int r = 0; r < {rows}; ++r) {{
      float4 x0 = args.x.Read(r, 0, x_idx);
      float4 x1 = args.x.Read(r, 0, x_idx + 1);
      {{ device const Q8Block& b = wg[c0 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); g0[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), g0[r]); }}
      {{ device const Q8Block& b = wg[c1 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); g1[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), g1[r]); }}
      {{ device const Q8Block& b = wg[c2 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); g2[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), g2[r]); }}
      {{ device const Q8Block& b = wg[c3 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); g3[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), g3[r]); }}
      {{ device const Q8Block& b = wu[c0 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); u0[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), u0[r]); }}
      {{ device const Q8Block& b = wu[c1 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); u1[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), u1[r]); }}
      {{ device const Q8Block& b = wu[c2 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); u2[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), u2[r]); }}
      {{ device const Q8Block& b = wu[c3 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); u3[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), u3[r]); }}
    }}
  }}
  for (int r = 0; r < {rows}; ++r) {{
    float rg0 = ucl::SubGroupReduceAdd(g0[r]);
    float rg1 = ucl::SubGroupReduceAdd(g1[r]);
    float rg2 = ucl::SubGroupReduceAdd(g2[r]);
    float rg3 = ucl::SubGroupReduceAdd(g3[r]);
    float ru0 = ucl::SubGroupReduceAdd(u0[r]);
    float ru1 = ucl::SubGroupReduceAdd(u1[r]);
    float ru2 = ucl::SubGroupReduceAdd(u2[r]);
    float ru3 = ucl::SubGroupReduceAdd(u3[r]);
    if (part == 0) {{
      float4 gv = float4(rg0, base_col + 1 < {columns} ? rg1 : 0.0f, base_col + 2 < {columns} ? rg2 : 0.0f, base_col + 3 < {columns} ? rg3 : 0.0f);
      float4 uv = float4(ru0, base_col + 1 < {columns} ? ru1 : 0.0f, base_col + 2 < {columns} ? ru2 : 0.0f, base_col + 3 < {columns} ? ru3 : 0.0f);
      float4 result = float4(0.0f);
      for (int lane = 0; lane < 4; ++lane) {{
        float gate = gv[lane];
        float up = uv[lane];
        {swiglu}
      }}
      args.output.Write(result, r, 0, slice);
    }}
  }}
}}
"#
        );
    }
    let block_stride = sg_per_slice * 8;
    let partial_count = sg_per_slice * rows;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_ushort4 values[4]; }};
  threadgroup float4 pg[{partial_count}];
  threadgroup float4 pu[{partial_count}];
  int local = ucl::GetLocalId<0>();
  int part = local & 31;
  int sg = local >> 5;
  int b_lane = local >> 2;
  int w_lane = local & 3;
  int slice = ucl::GetGlobalId<2>();
  if (slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const Q8Block* wg =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* wu =
      reinterpret_cast<device const Q8Block*>(args.up_weights.GetHandle());
  float g0[{rows}]; float g1[{rows}]; float g2[{rows}]; float g3[{rows}];
  float u0[{rows}]; float u1[{rows}]; float u2[{rows}]; float u3[{rows}];
  for (int r = 0; r < {rows}; ++r) {{
    g0[r] = 0.0f; g1[r] = 0.0f; g2[r] = 0.0f; g3[r] = 0.0f;
    u0[r] = 0.0f; u1[r] = 0.0f; u2[r] = 0.0f; u3[r] = 0.0f;
  }}
  for (int block = b_lane; block < {blocks}; block += {block_stride}) {{
    int x_idx = block * 8 + w_lane * 2;
    for (int r = 0; r < {rows}; ++r) {{
      float4 x0 = args.x.Read(r, 0, x_idx);
      float4 x1 = args.x.Read(r, 0, x_idx + 1);
      {{ device const Q8Block& b = wg[c0 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); g0[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), g0[r]); }}
      {{ device const Q8Block& b = wg[c1 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); g1[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), g1[r]); }}
      {{ device const Q8Block& b = wg[c2 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); g2[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), g2[r]); }}
      {{ device const Q8Block& b = wg[c3 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); g3[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), g3[r]); }}
      {{ device const Q8Block& b = wu[c0 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); u0[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), u0[r]); }}
      {{ device const Q8Block& b = wu[c1 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); u1[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), u1[r]); }}
      {{ device const Q8Block& b = wu[c2 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); u2[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), u2[r]); }}
      {{ device const Q8Block& b = wu[c3 * {blocks} + block]; ushort4 u = ushort4(b.values[w_lane]); u3[r] = fma(float(b.scale), dot(x0, float4(as_type<char4>(u.xy))) + dot(x1, float4(as_type<char4>(u.zw))), u3[r]); }}
    }}
  }}
  for (int r = 0; r < {rows}; ++r) {{
    float rg0 = ucl::SubGroupReduceAdd(g0[r]);
    float rg1 = ucl::SubGroupReduceAdd(g1[r]);
    float rg2 = ucl::SubGroupReduceAdd(g2[r]);
    float rg3 = ucl::SubGroupReduceAdd(g3[r]);
    float ru0 = ucl::SubGroupReduceAdd(u0[r]);
    float ru1 = ucl::SubGroupReduceAdd(u1[r]);
    float ru2 = ucl::SubGroupReduceAdd(u2[r]);
    float ru3 = ucl::SubGroupReduceAdd(u3[r]);
    if (part == 0) {{
      pg[r * {sg_per_slice} + sg] = float4(rg0, rg1, rg2, rg3);
      pu[r * {sg_per_slice} + sg] = float4(ru0, ru1, ru2, ru3);
    }}
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (local < {rows}) {{
    int r = local;
    float4 gs = float4(0.0f);
    float4 us = float4(0.0f);
    for (int s = 0; s < {sg_per_slice}; ++s) {{
      gs += pg[r * {sg_per_slice} + s];
      us += pu[r * {sg_per_slice} + s];
    }}
    float4 gv = float4(gs.x, base_col + 1 < {columns} ? gs.y : 0.0f, base_col + 2 < {columns} ? gs.z : 0.0f, base_col + 3 < {columns} ? gs.w : 0.0f);
    float4 uv = float4(us.x, base_col + 1 < {columns} ? us.y : 0.0f, base_col + 2 < {columns} ? us.z : 0.0f, base_col + 3 < {columns} ? us.w : 0.0f);
    float4 result = float4(0.0f);
    for (int lane = 0; lane < 4; ++lane) {{
      float gate = gv[lane];
      float up = uv[lane];
      {swiglu}
    }}
    args.output.Write(result, r, 0, slice);
  }}
}}
"#
    )
}

fn metal_q8_swiglu_4col(columns: usize, blocks: usize, sg_per_wg: usize) -> String {
    let last_col = columns - 1;
    let swiglu = packed_shader::SWIGLU_LANE;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_char4 values[8]; }};
  int local = ucl::GetLocalId<0>();
  int part = local % 32;
  int sg = local / 32;
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGroupId<2>() * {sg_per_wg} + sg;
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const Q8Block* wg =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* wu =
      reinterpret_cast<device const Q8Block*>(args.up_weights.GetHandle());
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  for (int block = part; block < {blocks}; block += 32) {{
    device const Q8Block& bg0 = wg[c0 * {blocks} + block];
    device const Q8Block& bg1 = wg[c1 * {blocks} + block];
    device const Q8Block& bg2 = wg[c2 * {blocks} + block];
    device const Q8Block& bg3 = wg[c3 * {blocks} + block];
    device const Q8Block& bu0 = wu[c0 * {blocks} + block];
    device const Q8Block& bu1 = wu[c1 * {blocks} + block];
    device const Q8Block& bu2 = wu[c2 * {blocks} + block];
    device const Q8Block& bu3 = wu[c3 * {blocks} + block];
    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
    for (int word = 0; word < 8; ++word) {{
      float4 x = args.x.Read(row, 0, block * 8 + word);
      dg0 += dot(x, float4(bg0.values[word]));
      dg1 += dot(x, float4(bg1.values[word]));
      dg2 += dot(x, float4(bg2.values[word]));
      dg3 += dot(x, float4(bg3.values[word]));
      du0 += dot(x, float4(bu0.values[word]));
      du1 += dot(x, float4(bu1.values[word]));
      du2 += dot(x, float4(bu2.values[word]));
      du3 += dot(x, float4(bu3.values[word]));
    }}
    g0 = fma(float(bg0.scale), dg0, g0);
    g1 = fma(float(bg1.scale), dg1, g1);
    g2 = fma(float(bg2.scale), dg2, g2);
    g3 = fma(float(bg3.scale), dg3, g3);
    u0 = fma(float(bu0.scale), du0, u0);
    u1 = fma(float(bu1.scale), du1, u1);
    u2 = fma(float(bu2.scale), du2, u2);
    u3 = fma(float(bu3.scale), du3, u3);
  }}
  float4 gs = float4(
      ucl::SubGroupReduceAdd(g0), ucl::SubGroupReduceAdd(g1),
      ucl::SubGroupReduceAdd(g2), ucl::SubGroupReduceAdd(g3));
  float4 us = float4(
      ucl::SubGroupReduceAdd(u0), ucl::SubGroupReduceAdd(u1),
      ucl::SubGroupReduceAdd(u2), ucl::SubGroupReduceAdd(u3));
  if (part == 0) {{
    float4 result;
    for (int lane = 0; lane < 4; ++lane) {{
      float gate = gs[lane];
      float up = us[lane];
      {swiglu}
      if (base_col + lane >= {columns}) result[lane] = 0.0f;
    }}
    args.output.Write(result, row, 0, slice);
  }}
}}
"#
    )
}

fn metal_q8_swiglu_4col_split(columns: usize, blocks: usize, sg_per_slice: usize) -> String {
    let last_col = columns - 1;
    let stride = sg_per_slice * 32;
    let swiglu = packed_shader::SWIGLU_LANE;
    format!(
        r#"
MAIN_FUNCTION($0) {{
  struct Q8Block {{ half scale; packed_char4 values[8]; }};
  threadgroup float4 pg[{sg_per_slice}];
  threadgroup float4 pu[{sg_per_slice}];
  int local = ucl::GetLocalId<0>();
  int part = local % 32;
  int sg = local / 32;
  int row = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (row >= args.output.Width() || slice >= args.output.Slices()) return;
  int base_col = slice * 4;
  int c0 = base_col;
  int c1 = min(base_col + 1, {last_col});
  int c2 = min(base_col + 2, {last_col});
  int c3 = min(base_col + 3, {last_col});
  device const Q8Block* wg =
      reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
  device const Q8Block* wu =
      reinterpret_cast<device const Q8Block*>(args.up_weights.GetHandle());
  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
  float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;
  for (int block = local; block < {blocks}; block += {stride}) {{
    device const Q8Block& bg0 = wg[c0 * {blocks} + block];
    device const Q8Block& bg1 = wg[c1 * {blocks} + block];
    device const Q8Block& bg2 = wg[c2 * {blocks} + block];
    device const Q8Block& bg3 = wg[c3 * {blocks} + block];
    device const Q8Block& bu0 = wu[c0 * {blocks} + block];
    device const Q8Block& bu1 = wu[c1 * {blocks} + block];
    device const Q8Block& bu2 = wu[c2 * {blocks} + block];
    device const Q8Block& bu3 = wu[c3 * {blocks} + block];
    float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
    float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;
    for (int word = 0; word < 8; ++word) {{
      float4 x = args.x.Read(row, 0, block * 8 + word);
      dg0 += dot(x, float4(bg0.values[word]));
      dg1 += dot(x, float4(bg1.values[word]));
      dg2 += dot(x, float4(bg2.values[word]));
      dg3 += dot(x, float4(bg3.values[word]));
      du0 += dot(x, float4(bu0.values[word]));
      du1 += dot(x, float4(bu1.values[word]));
      du2 += dot(x, float4(bu2.values[word]));
      du3 += dot(x, float4(bu3.values[word]));
    }}
    g0 = fma(float(bg0.scale), dg0, g0);
    g1 = fma(float(bg1.scale), dg1, g1);
    g2 = fma(float(bg2.scale), dg2, g2);
    g3 = fma(float(bg3.scale), dg3, g3);
    u0 = fma(float(bu0.scale), du0, u0);
    u1 = fma(float(bu1.scale), du1, u1);
    u2 = fma(float(bu2.scale), du2, u2);
    u3 = fma(float(bu3.scale), du3, u3);
  }}
  float4 gs = float4(
      ucl::SubGroupReduceAdd(g0), ucl::SubGroupReduceAdd(g1),
      ucl::SubGroupReduceAdd(g2), ucl::SubGroupReduceAdd(g3));
  float4 us = float4(
      ucl::SubGroupReduceAdd(u0), ucl::SubGroupReduceAdd(u1),
      ucl::SubGroupReduceAdd(u2), ucl::SubGroupReduceAdd(u3));
  if (part == 0) {{ pg[sg] = gs; pu[sg] = us; }}
  ucl::SyncThreads<WorkGroup, Local>();
  if (local == 0) {{
    float4 gsum = float4(0.0f), usum = float4(0.0f);
    for (int s = 0; s < {sg_per_slice}; ++s) {{ gsum += pg[s]; usum += pu[s]; }}
    float4 result;
    for (int lane = 0; lane < 4; ++lane) {{
      float gate = gsum[lane];
      float up = usum[lane];
      {swiglu}
      if (base_col + lane >= {columns}) result[lane] = 0.0f;
    }}
    args.output.Write(result, row, 0, slice);
  }}
}}
"#
    )
}

pub(crate) fn metal_q8_dot(blocks: usize) -> String {
    format!(
        r#"
    struct Q8Block {{ half scale; packed_char4 values[8]; }};
    device const Q8Block* weights =
        reinterpret_cast<device const Q8Block*>(args.weights.GetHandle());
    for (int block = first_block; block < last_block; block += step) {{
      device const Q8Block& packed = weights[column * {blocks} + block];
      float d = 0.0f;
      for (int word = 0; word < 8; ++word) {{
        float4 x = args.x.Read(row, 0, block * 8 + word);
        d += dot(x, float4(packed.values[word]));
      }}
      total = fma(float(packed.scale), d, total);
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
        "int4 packed_word = args.weights.Read(0, 0, slice);"
    } else {
        "int4 lo = args.weights.Read(0, 0, slice);
        int4 hi = args.weights.Read(0, 0, slice + 1);
        int4 packed_word;
        packed_word.x = lo.z; packed_word.y = lo.w; packed_word.z = hi.x; packed_word.w = hi.y;"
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
        weight.x = ucl::Reinterpret<int, float>(packed_word.x);
        weight.y = ucl::Reinterpret<int, float>(packed_word.y);
        weight.z = ucl::Reinterpret<int, float>(packed_word.z);
        weight.w = ucl::Reinterpret<int, float>(packed_word.w);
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
        int4 packed_word = args.weights.Read(0, 0, word / 4);
        uint lo = ucl::Reinterpret<int, uint>(packed_word[word % 4]);
        uint hi = ucl::Reinterpret<int, uint>(packed_word[word % 4 + 1]);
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

fn half_short_prefill(dtype: DataType, columns: usize, depth: usize, rows: usize) -> String {
    let vectors = depth / 4;
    let read_weight = read_half_weight_vector(dtype, &format!("column * {vectors} + k"), true);
    format!(
        r#"
MAIN_FUNCTION($0) {{
  int lane = ucl::GetLocalId<0>();
  int slice = ucl::GetGlobalId<2>() * 8 + lane / 4;
  int column = slice * 4 + lane % 4;
  float sums[{rows}];
  for (int row = 0; row < {rows}; ++row) sums[row] = 0.0f;
  if (column < {columns}) {{
    for (int k = 0; k < {vectors}; ++k) {{
      {read_weight}
      for (int row = 0; row < {rows}; ++row) {{
        sums[row] += dot(weight, args.x.Read(row, 0, k));
      }}
    }}
  }}
  for (int row = 0; row < {rows}; ++row) {{
    float sum = sums[row];
    float4 result = ucl::Init<float4>(sum, ucl::SubGroupShuffleDown(sum, 1u),
      ucl::SubGroupShuffleDown(sum, 2u), ucl::SubGroupShuffleDown(sum, 3u));
    if (lane % 4 == 0 && slice < args.output.Slices()) args.output.Write(result, row, 0, slice);
  }}
}}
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

pub(crate) fn read_half_weight_vector(dtype: DataType, vector: &str, direct: bool) -> String {
    if direct {
        // Metal exposes the original word-aligned buffer. Packed vectors
        // keep its alignment requirement at two bytes.
        let weight = if dtype == DataType::BFloat16 {
            "as_type<float4>(uint4(bits) << 16u)"
        } else {
            "float4(as_type<half4>(bits))"
        };
        return format!(
            "ushort4 bits = ushort4(reinterpret_cast<device const packed_ushort4*>(args.weights.GetHandle())[{vector}]);\n      float4 weight = {weight};"
        );
    }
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
      int word = 2 * ({vector});
      int4 packed_word = args.weights.Read(0, 0, word / 4);
      uint lo = ucl::Reinterpret<int, uint>(packed_word[word % 4]);
      uint hi = ucl::Reinterpret<int, uint>(packed_word[word % 4 + 1]);
      {decode}
      float4 weight = ucl::Init<float4>(w0, w1, w2, w3);
"#
    )
}

// Decode reuses each packed weight once. Read four consecutive FP16/BF16
// values together and accumulate directly, avoiding a widened RHS tensor.
fn half_dot(
    dtype: DataType,
    columns: usize,
    k: usize,
    partials: usize,
    fused: bool,
    direct: bool,
) -> String {
    let vectors = k / 4;
    let vectors_per_partial = vectors.div_ceil(partials);
    let read_weight =
        read_half_weight_vector(dtype, &format!("column * {vectors} + index"), direct);
    let (geometry, write) = if fused {
        (
            "__local float4 sums[16]; int part = ucl::GetLocalId<0>(); int slice = ucl::GetGroupId<2>();",
            r#"sums[part] = result;
  ucl::SyncThreads<WorkGroup, Local>();
  if (part == 0) {
    float4 total = ucl::Init<float4>(0.0f);
    for (int p = 0; p < 16; ++p) total += sums[p];
    args.output.Write(total, 0, 0, slice);
  }"#,
        )
    } else {
        (
            r#"int part = ucl::GetGlobalId<1>();
  int slice = ucl::GetGlobalId<2>();
  if (ucl::GetGlobalId<0>() >= args.output.Width() ||
      part >= args.output.Height() || slice >= args.output.Slices()) return;"#,
            "args.output.Write(result, 0, part, slice);",
        )
    };
    format!(
        r#"
MAIN_FUNCTION($0) {{
  {geometry}
  int first = part * {vectors_per_partial};
  int last = min(first + {vectors_per_partial}, {vectors});
  float4 result = ucl::Init<float4>(0.0f);
  for (int lane = 0; lane < 4; ++lane) {{
    int column = slice * 4 + lane;
    if (column >= {columns}) continue;
    float4 accum = ucl::Init<float4>(0.0f);
    for (int index = first; index < last; ++index) {{
      {read_weight}
      accum += args.x.Read(0, 0, index) * weight;
    }}
    result[lane] = accum.x + accum.y + accum.z + accum.w;
  }}
  {write}
}}
"#
    )
}
pub(super) mod parallel {
    use super::*;
    use nxrt_ir::packed_matmul::{
        PARALLEL_OP, ParallelMetadata, ProjectionStage, SliceSwish, parallel_metadata,
        parallel_successor,
    };

    pub(crate) fn matches(node: &Node) -> bool {
        node.domain() == RUNTIME_DOMAIN && node.op_type == PARALLEL_OP && node.version == Some(1)
    }

    struct Geometry {
        depth: usize,
        banks: Vec<Matrix>,
        output_widths: Vec<usize>,
        stage: Option<ProjectionStage>,
        bytes: usize,
    }

    impl Geometry {
        fn from_metadata(metadata: ParallelMetadata) -> Result<Self> {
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

        fn append(
            &self,
            builder: &mut builder::Builder<'_>,
            activation: builder::Value,
            weights: builder::Value,
            rows: usize,
            weight_offset: usize,
            supports_subgroup: bool,
        ) -> Result<Vec<builder::Value>> {
            let (block, bytes) = Format::Q8_0.block();
            let blocks = self.depth / block;
            let partials = blocks.div_ceil(BLOCKS_PER_PARTIAL).min(MAX_PARTIALS);
            let subgroup = rows == 1 && partials > 1 && supports_subgroup;
            let banks = &self.banks[..self.banks.len() - usize::from(self.stage.is_some())];
            let parallel_columns: usize = banks.iter().map(|bank| bank.n).sum();
            let source =
                if weight_offset == 0 && banks.iter().all(|bank| bank.weights == DataType::Uint8) {
                    shader(
                        parallel_columns,
                        blocks,
                        bytes,
                        banks[0].row_bytes,
                        partials,
                        subgroup,
                    )
                } else {
                    let mut offset = weight_offset;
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
            let columns: usize = self.output_widths.iter().sum();
            let output = [1, 1, rows as i32, columns as i32];
            if let Some(stage) = &self.stage {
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
                let down_subgroup = rows == 1 && down_blocks >= 4 && supports_subgroup;
                let bank_offset = weight_offset + self.bytes - down.n * down.row_bytes;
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
                builder::append_packed_projection_chain(
                    builder,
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
                )
            } else {
                Ok(vec![builder::append_projection(
                    builder,
                    activation,
                    weights,
                    output,
                    if subgroup { 0 } else { partials as i32 },
                    &source,
                )?])
            }
        }

        fn separate_outputs(&self) -> bool {
            matches!(self.stage, Some(ProjectionStage::SliceSwish(_)))
        }
    }

    struct Projections {
        first: Geometry,
        successor: Option<Geometry>,
        output_widths: Vec<usize>,
        bytes: usize,
    }

    impl Projections {
        fn parse(node: &Node) -> Result<Self> {
            let metadata = parallel_metadata(node).map_err(invalid)?;
            let successor = parallel_successor(node, &metadata)
                .map_err(invalid)?
                .map(Geometry::from_metadata)
                .transpose()?;
            let first = Geometry::from_metadata(metadata)?;
            let bytes = first.bytes + successor.as_ref().map_or(0, |stage| stage.bytes);
            if bytes > WEIGHT_TILE_BYTES || (successor.is_some() && !first.bytes.is_multiple_of(8))
            {
                return Err(invalid(
                    "composed parallel projections require aligned banks within the 32 MiB tile",
                ));
            }
            let output_widths = first
                .output_widths
                .iter()
                .copied()
                .chain(
                    successor
                        .iter()
                        .flat_map(|stage| stage.output_widths.iter().copied()),
                )
                .collect();
            Ok(Self {
                first,
                successor,
                output_widths,
                bytes,
            })
        }

        fn banks(&self) -> impl Iterator<Item = &Matrix> {
            self.first
                .banks
                .iter()
                .chain(self.successor.iter().flat_map(|stage| &stage.banks))
        }

        fn bank_count(&self) -> usize {
            self.first.banks.len() + self.successor.as_ref().map_or(0, |stage| stage.banks.len())
        }

        fn compile(&self, backend: &Arc<Backend>, rows: usize) -> Result<CompiledTile> {
            let api = &backend.builder_api;
            let mut builder = builder::Builder::new(api)?;
            let activation = builder.float_input([1, 1, rows as i32, self.first.depth as i32])?;
            let weights = builder.word_input([1, 1, 1, self.bytes.div_ceil(4) as i32])?;
            let mut outputs = self.first.append(
                &mut builder,
                activation,
                weights,
                rows,
                0,
                api.supports_subgroup(),
            )?;
            if let Some(successor) = &self.successor {
                let mean = outputs[1];
                outputs.extend(successor.append(
                    &mut builder,
                    mean,
                    weights,
                    rows,
                    self.first.bytes,
                    api.supports_subgroup(),
                )?);
            }
            Ok(CompiledTile {
                dimensions: [rows, self.output_widths.iter().sum()],
                graph: DeviceGraph {
                    handle: builder.finish(&outputs)?,
                    backend: Arc::clone(backend),
                },
                resident_weights: None,
            })
        }

        fn direct_outputs(&self) -> usize {
            usize::from(self.first.separate_outputs()) * 2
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
        matches(node) && Projections::parse(node).is_ok()
    }

    pub(crate) fn admit(node: &Node, shapes: &[Shape], dtypes: &[DataType]) -> Result<()> {
        let geometry = Projections::parse(node)?;
        if shapes.len() != geometry.bank_count() + 1
            || dtypes.len() != shapes.len()
            || dtypes[0] != DataType::Float32
            || shapes[0].last().and_then(|dim| dim.as_static()) != Some(geometry.first.depth)
            || geometry
                .banks()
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
            geometry: Projections::parse(node)?,
            backend,
            compiled: Mutex::new([None, None, None]),
            immutable_weights: false,
        }))
    }

    struct ParallelPackedMatMul {
        geometry: Projections,
        backend: Arc<Backend>,
        compiled: Mutex<[Option<CompiledTile>; 3]>,
        immutable_weights: bool,
    }

    impl Kernel for ParallelPackedMatMul {
        fn set_constant_inputs(&mut self, constants: &[bool]) {
            self.immutable_weights = constants.len() == self.geometry.bank_count() + 1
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
            if depth != geometry.first.depth
                || banks.len() != geometry.bank_count()
                || outputs.len() != geometry.output_widths.len()
                || activation.dtype != DataType::Float32
                || inputs.iter().any(|input| {
                    input.is_absent()
                        || !input.is_contiguous()
                        || !input.device.is_host_accessible()
                })
                || banks.iter().zip(geometry.banks()).any(|(input, bank)| {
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
            let rows = nxrt_ir::checked_numel(leading)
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
            let direct = geometry.direct_outputs();
            let joined_widths = &geometry.output_widths[direct..];
            let columns: usize = joined_widths.iter().sum();
            let mut joined_output = vec![0.0f32; rows.min(ROW_TILE) * columns];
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
                    *slot = Some(geometry.compile(&self.backend, count)?);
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
                let (direct_outputs, staged_outputs) = outputs.split_at_mut(direct);
                if let [first, down] = direct_outputs {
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
                                    |down| {
                                        if joined_output.is_empty() {
                                            run(&[first.cast(), down.cast()])
                                        } else {
                                            run(&[
                                                first.cast(),
                                                down.cast(),
                                                joined_output.as_mut_ptr().cast(),
                                            ])
                                        }
                                    },
                                )
                            },
                        )?;
                    }
                } else {
                    run(&[joined_output.as_mut_ptr().cast()])?;
                }
                if columns == 0 {
                    continue;
                }
                for (local_row, joined) in joined_output[..count * columns]
                    .chunks_exact(columns)
                    .enumerate()
                {
                    let mut offset = 0;
                    for (output, &width) in staged_outputs.iter_mut().zip(joined_widths) {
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
