//! EP-internal standard ONNX opset 21 QDQ fusion built on `nxrt_ir::pattern`
//! (`LazyLock<Pattern>`, shared [`MatchSession`], [`BoundaryPolicy::OrtBoundary`]) and
//! [`nxrt_ir::quantized_matmul::AffineMatMul`].
//!
//! 1. **Weight-only blocked/per-channel/per-tensor QDQ**:
//!    `DequantizeLinear(INT4/UINT4/INT8/UINT8, axis=0/1, block_size=32 or per-axis) [-> Transpose(perm=[1,0])] -> MatMul`
//!    fused directly into a single QNN `MatMul` with quantized `QNN_TENSOR_TYPE_STATIC`
//!    weights (validated dynamically via `backendValidateOpConfig`, with automatic
//!    `Dequantize -> MatMul` fallback when a backend such as `QnnGpu` prefers explicit
//!    dequantize + FP16 MatMul).
//!
//! 2. **Full-QDQ (`uint16` / `uint8` / `int16` / `int8`) activation & residual flow**:
//!    Collapses `DequantizeLinear -> Op -> QuantizeLinear` chains via declarative
//!    `Pattern::parse_ort` rules so fixed-point tensors stay quantized in
//!    `QNN_TENSOR_TYPE_NATIVE` buffers without redundant FP32 round-trips.

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use nxrt_ir::graph_rewrite::InitializerResolver;
use nxrt_ir::pattern::{
    BoundaryPolicy, Match, MatchBudget, MatchBudgetScope, MatchOptions, MatchSession, Pattern,
};
use nxrt_ir::quantized_matmul::{AffineMatMul, Codes};
use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, ValueId, as_static_shape};
use nxrt_optimizer::recognition::{capture_node, capture_value};

use crate::config::QnnBackendKind;
use crate::error::{QnnError, Result};
use crate::ffi::{Qnn_DataType_t, Qnn_ScaleOffset_t};
use crate::lowering::{
    LoweredQnnOp, LoweredTensor, LoweredUnit, QnnParamSpec, normalize_axis, onnx_to_qnn_dtype,
    onnx_to_qnn_fixed_point_dtype, read_const_f32_vec, read_const_zp_i32_vec,
    read_initializer_bytes, require_static_dims, validate_lowered_unit,
};
use crate::runtime::QnnRuntime;
use crate::shared_context::QuantEncoding;

fn compile_native_pattern(src: &str) -> Pattern {
    Pattern::parse_native(src).expect("built-in QNN QDQ pattern must compile")
}

/// Closed-region match options (`BoundaryPolicy::OrtBoundary`, `MatchBudgetScope::Root`)
/// per `.github/skills/onnx-ir-rewriter/SKILL.md`.
pub(crate) fn closed_match_options() -> MatchOptions {
    MatchOptions {
        boundary: BoundaryPolicy::OrtBoundary,
        budget_scope: MatchBudgetScope::Root,
        budget: MatchBudget {
            steps: 10_000,
            ..Default::default()
        },
    }
}

fn no_artifacts_or_overload(graph: &Graph, matched: &Match<'_>) -> bool {
    matched.nodes().iter().all(|&nid| {
        let node = graph.node(nid);
        node.overload.is_empty() && !node.has_runtime_artifact()
    })
}

static QDQ_PAIR_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_native_pattern(
        "(x, q_scale, q_zp:slots[0:1], dq_scale, dq_zp:slots[0:1]) => {
            q = QuantizeLinear(x, q_scale, ...q_zp)
            dq = DequantizeLinear(q, dq_scale, ...dq_zp)
            return dq
        }",
    )
});

static WEIGHT_QDQ_MATMUL_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_native_pattern(
        "(act, weight, scale, zp:slots[0:1]) => {
            w_fp = DequantizeLinear(weight, scale, ...zp)
            out = MatMul(act, w_fp)
            return out
        }",
    )
});

static WEIGHT_QDQ_TRANSPOSE_MATMUL_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_native_pattern(
        "(act, weight, scale, zp:slots[0:1]) => {
            w_fp = DequantizeLinear(weight, scale, ...zp)
            w_t = Transpose(w_fp)
            out = MatMul(act, w_t)
            return out
        }",
    )
});

static QDQ_ACTIVATION_MATMUL_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_native_pattern(
        "(a_q, a_s, a_zp:slots[0:1], b_q, b_s, b_zp:slots[0:1], o_s, o_zp:slots[0:1]) => {
            a_fp = DequantizeLinear(a_q, a_s, ...a_zp)
            b_fp = DequantizeLinear(b_q, b_s, ...b_zp)
            res = MatMul(a_fp, b_fp)
            out = QuantizeLinear(res, o_s, ...o_zp)
            return out
        }",
    )
});

static QDQ_BINARY_RESIDUAL_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_native_pattern(
        "(a_q, a_s, a_zp:slots[0:1], b_q, b_s, b_zp:slots[0:1], o_s, o_zp:slots[0:1]) => {
            a_fp = DequantizeLinear(a_q, a_s, ...a_zp)
            b_fp = DequantizeLinear(b_q, b_s, ...b_zp)
            res = Add(a_fp, b_fp) | Sub(a_fp, b_fp) | Mul(a_fp, b_fp)
            out = QuantizeLinear(res, o_s, ...o_zp)
            return out
        }",
    )
});

static QDQ_UNARY_RESIDUAL_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_native_pattern(
        "(x_q, x_s, x_zp:slots[0:1], o_s, o_zp:slots[0:1]) => {
            x_fp = DequantizeLinear(x_q, x_s, ...x_zp)
            res = Relu(x_fp) | Sigmoid(x_fp) | Gelu(x_fp) | Softmax(x_fp) | Transpose(x_fp) | Reshape(x_fp)
            out = QuantizeLinear(res, o_s, ...o_zp)
            return out
        }",
    )
});

static QDQ_RESHAPE_RESIDUAL_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_native_pattern(
        "(x_q, x_s, x_zp:slots[0:1], shape, o_s, o_zp:slots[0:1]) => {
            x_fp = DequantizeLinear(x_q, x_s, ...x_zp)
            res = Reshape(x_fp, shape)
            out = QuantizeLinear(res, o_s, ...o_zp)
            return out
        }",
    )
});

static QDQ_BIAS_ADD_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_native_pattern(
        "(a_q, a_s, a_zp:slots[0:1], b_const, o_s, o_zp:slots[0:1]) => {
            a_fp = DequantizeLinear(a_q, a_s, ...a_zp)
            res = Add(a_fp, b_const)
            out = QuantizeLinear(res, o_s, ...o_zp)
            return out
        }",
    )
});

static QDQ_CONCAT2_PATTERN: LazyLock<Pattern> = LazyLock::new(|| {
    compile_native_pattern(
        "(a_q, a_s, a_zp:slots[0:1], b_q, b_s, b_zp:slots[0:1], o_s, o_zp:slots[0:1]) => {
            a_fp = DequantizeLinear(a_q, a_s, ...a_zp)
            b_fp = DequantizeLinear(b_q, b_s, ...b_zp)
            res = Concat(a_fp, b_fp)
            out = QuantizeLinear(res, o_s, ...o_zp)
            return out
        }",
    )
});

/// Structural match options (`BoundaryPolicy::Structural`, `MatchBudgetScope::Root`)
/// used when an upstream `DequantizeLinear` fans out to multiple fused quantized ops
/// (e.g. `gate_dq -> {Sigmoid, Mul}` or `h_dq -> {RmsNorm, Add}`), with the inner op's
/// own privacy verified explicitly and shared `DQ`s pruned by Pass 1C.
pub(crate) fn structural_match_options() -> MatchOptions {
    MatchOptions {
        boundary: BoundaryPolicy::Structural,
        budget_scope: MatchBudgetScope::Root,
        budget: MatchBudget {
            steps: 10_000,
            ..Default::default()
        },
    }
}

/// Provenance of a dequantized value produced by a closed `QuantizeLinear -> DequantizeLinear` pair.
#[derive(Clone, Debug)]
pub struct QdqPairInfo {
    /// Original quantized tensor value (output of `QuantizeLinear`, input to `DequantizeLinear`).
    pub quant_value: ValueId,
    /// `DequantizeLinear` node ID.
    pub dq_node: NodeId,
    /// QNN fixed-point dtype (e.g., `QNN_DATATYPE_UFIXED_POINT_16`).
    pub qnn_dtype: Qnn_DataType_t,
    /// Quantization encoding (`float = (q + offset) * scale`, where `offset = -zero_point`).
    pub encoding: QuantEncoding,
    /// Static dimensions of the tensor.
    pub dims: Vec<u32>,
}

/// Discover all closed `QuantizeLinear -> DequantizeLinear` pairs in `graph` via the
/// shared [`MatchSession`].
pub fn analyze_qdq_value_encodings(
    graph: &Graph,
    session: &MatchSession<'_>,
    resolver: Option<&dyn InitializerResolver>,
) -> HashMap<ValueId, QdqPairInfo> {
    let mut map = HashMap::new();
    let Ok(matches) = session.find_matches(&QDQ_PAIR_PATTERN, closed_match_options()) else {
        return map;
    };
    for matched in matches {
        if !no_artifacts_or_overload(graph, &matched) {
            continue;
        }
        let Ok(q_val) = capture_value(&matched, "q") else {
            continue;
        };
        let Ok(dq_out) = capture_value(&matched, "dq") else {
            continue;
        };
        let Ok(dq_id) = capture_node(&matched, "dq") else {
            continue;
        };
        let dq_node = graph.node(dq_id);
        let Ok((qnn_dtype, encoding)) =
            extract_qdq_encoding(QnnBackendKind::Htp, graph, dq_node, q_val, resolver)
        else {
            continue;
        };
        let Ok(dims) = require_static_dims(QnnBackendKind::Htp, graph, dq_out) else {
            continue;
        };
        map.insert(
            dq_out,
            QdqPairInfo {
                quant_value: q_val,
                dq_node: dq_id,
                qnn_dtype,
                encoding,
                dims,
            },
        );
    }
    map
}

/// Unpack ONNX packed 4-bit weight bytes (2 elements per byte, low nibble first) into
/// 8-bit QNN container bytes (`QNN_DATATYPE_SFIXED_POINT_8` / `UFIXED_POINT_8`), as
/// required by Qualcomm QNN (`QnnTypes.h` & HTP op supplement).
pub fn unpack_4bit_weight_to_8bit_container(
    onnx_dtype: DataType,
    packed: &[u8],
    numel: usize,
) -> Option<(Qnn_DataType_t, Vec<u8>)> {
    match onnx_dtype {
        DataType::Int4 => {
            let mut out = Vec::with_capacity(numel);
            for idx in 0..numel {
                let byte = packed.get(idx / 2).copied()?;
                let raw = if idx % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                let signed: i8 = if raw & 0x08 != 0 {
                    (raw as i8) - 16
                } else {
                    raw as i8
                };
                out.push(signed as u8);
            }
            Some((crate::ffi::QNN_DATATYPE_SFIXED_POINT_8, out))
        }
        DataType::Uint4 => {
            let mut out = Vec::with_capacity(numel);
            for idx in 0..numel {
                let byte = packed.get(idx / 2).copied()?;
                let raw = if idx % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                out.push(raw);
            }
            Some((crate::ffi::QNN_DATATYPE_UFIXED_POINT_8, out))
        }
        _ => None,
    }
}

/// Extract `(Qnn_DataType_t, QuantEncoding)` from an ONNX `QuantizeLinear` or `DequantizeLinear`
/// node (`quantized_vid` is the quantized tensor value: output for Q, input for DQ).
///
/// Converts ONNX `y = (x - zp) * scale` into QNN's `y = (x + offset) * scale` with
/// `offset = -zp`.
pub fn extract_qdq_encoding(
    backend: QnnBackendKind,
    graph: &Graph,
    node: &Node,
    quantized_vid: ValueId,
    resolver: Option<&dyn InitializerResolver>,
) -> Result<(Qnn_DataType_t, QuantEncoding)> {
    let node_name = if node.name.is_empty() {
        format!("{}_{}", node.op_type, node.id().0)
    } else {
        node.name.clone()
    };
    let q_onnx_dtype = graph.value(quantized_vid).dtype();
    let qnn_dtype =
        onnx_to_qnn_fixed_point_dtype(q_onnx_dtype).ok_or_else(|| QnnError::UnsupportedOp {
            backend,
            node: node_name.clone(),
            domain: node.domain().to_string(),
            op_type: node.op_type.clone(),
            reason: format!("unsupported quantized dtype {q_onnx_dtype:?} for QNN fixed-point"),
        })?;

    let scale_vid =
        node.inputs()
            .get(1)
            .copied()
            .flatten()
            .ok_or_else(|| QnnError::UnsupportedOp {
                backend,
                node: node_name.clone(),
                domain: node.domain().to_string(),
                op_type: node.op_type.clone(),
                reason: "missing quantization scale input".into(),
            })?;
    let scales =
        read_const_f32_vec(graph, scale_vid, resolver).ok_or_else(|| QnnError::UnsupportedOp {
            backend,
            node: node_name.clone(),
            domain: node.domain().to_string(),
            op_type: node.op_type.clone(),
            reason: "quantization scale must be a constant FP32/FP16 initializer".into(),
        })?;
    if scales.is_empty() {
        return Err(QnnError::UnsupportedOp {
            backend,
            node: node_name,
            domain: node.domain().to_string(),
            op_type: node.op_type.clone(),
            reason: "quantization scale tensor is empty".into(),
        });
    }

    let zps: Vec<i32> = if let Some(zp_vid) = node.inputs().get(2).copied().flatten() {
        read_const_zp_i32_vec(graph, zp_vid, resolver).ok_or_else(|| QnnError::UnsupportedOp {
            backend,
            node: node_name.clone(),
            domain: node.domain().to_string(),
            op_type: node.op_type.clone(),
            reason: "quantization zero_point must be a constant initializer".into(),
        })?
    } else {
        vec![0i32; scales.len()]
    };
    if zps.len() != scales.len() {
        return Err(QnnError::InvalidConfig {
            field: "zero_point",
            reason: format!(
                "zero_point length {} does not match scale length {} on '{node_name}'",
                zps.len(),
                scales.len()
            ),
        });
    }

    let dims = require_static_dims(backend, graph, quantized_vid)?;
    let block_size_attr = node
        .attr("block_size")
        .and_then(Attribute::as_int)
        .unwrap_or(0);

    // Block-wise quantization (ONNX opset 21 `block_size > 0`).
    if block_size_attr > 0 {
        let rank = dims.len();
        let axis_attr = node.attr("axis").and_then(Attribute::as_int).unwrap_or(1);
        let norm_axis = normalize_axis(axis_attr, rank, &node_name)? as usize;
        let mut block_size = vec![1u32; rank];
        block_size[norm_axis] = block_size_attr as u32;

        let expected_blocks: usize = dims
            .iter()
            .zip(block_size.iter())
            .map(|(&d, &b)| (d as usize).div_ceil(b as usize))
            .product();
        if scales.len() != expected_blocks {
            return Err(QnnError::InvalidConfig {
                field: "block_size",
                reason: format!(
                    "expected {expected_blocks} block scales for dims={dims:?} block_size={block_size:?}, got {}",
                    scales.len()
                ),
            });
        }
        // ONNX: `(x - zp) * scale`; QNN: `(x + offset) * scale` => `offset = -zp`.
        let scale_offsets: Vec<(f32, i32)> = scales
            .into_iter()
            .zip(zps)
            .map(|(s, zp)| (s.max(f32::MIN_POSITIVE), -zp))
            .collect();
        return Ok((
            qnn_dtype,
            QuantEncoding::Block {
                block_size,
                scale_offsets,
            },
        ));
    }

    // Per-tensor quantization (scalar or 1-element scale).
    let scale_rank = as_static_shape(graph.value(scale_vid).shape())
        .map(|s| s.len())
        .unwrap_or(0);
    if scales.len() == 1 && scale_rank == 0 {
        return Ok((
            qnn_dtype,
            QuantEncoding::ScaleOffset {
                scale: scales[0].max(f32::MIN_POSITIVE),
                offset: -zps[0],
            },
        ));
    }
    if scales.len() == 1 && dims.iter().all(|&d| d != 1) {
        return Ok((
            qnn_dtype,
            QuantEncoding::ScaleOffset {
                scale: scales[0].max(f32::MIN_POSITIVE),
                offset: -zps[0],
            },
        ));
    }

    // Per-axis quantization (`QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET` or
    // `QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET` for 4-bit).
    let axis_attr = node.attr("axis").and_then(Attribute::as_int).unwrap_or(1);
    let norm_axis = normalize_axis(axis_attr, dims.len(), &node_name)? as i32;
    if matches!(q_onnx_dtype, DataType::Int4 | DataType::Uint4) {
        let offsets: Vec<i32> = zps.into_iter().map(|zp| -zp).collect();
        let all_zero = offsets.iter().all(|&o| o == 0);
        return Ok((
            qnn_dtype,
            QuantEncoding::BwAxisScaleOffset {
                bitwidth: 4,
                axis: norm_axis,
                scales: scales
                    .into_iter()
                    .map(|s| s.max(f32::MIN_POSITIVE))
                    .collect(),
                offsets: if all_zero { None } else { Some(offsets) },
            },
        ));
    }
    let scale_offsets: Vec<(f32, i32)> = scales
        .into_iter()
        .zip(zps)
        .map(|(s, zp)| (s.max(f32::MIN_POSITIVE), -zp))
        .collect();
    Ok((
        qnn_dtype,
        QuantEncoding::AxisScaleOffset {
            axis: norm_axis,
            scale_offsets,
        },
    ))
}

struct MatchedWeightQdqMatMul {
    act_vid: ValueId,
    weight_vid: ValueId,
    dq_node_id: NodeId,
    out_vid: ValueId,
    transpose_rhs: bool,
    consumed: Vec<NodeId>,
}

fn match_weight_qdq_matmul(
    graph: &Graph,
    session: &MatchSession<'_>,
    matmul: &Node,
    captured: &HashSet<ValueId>,
    already_claimed: &HashSet<NodeId>,
) -> Option<MatchedWeightQdqMatMul> {
    if !matmul.is_default_domain()
        || matmul.op_type != "MatMul"
        || !matmul.overload.is_empty()
        || matmul.has_runtime_artifact()
    {
        return None;
    }

    // Fast path: reuse `nxrt_ir::quantized_matmul::AffineMatMul` for standard
    // opset 21 blocked INT4/UINT4/INT8 `DequantizeLinear [-> Transpose] -> MatMul`.
    if let Ok(affine) = AffineMatMul::recognize(graph, matmul, captured)
        && matches!(affine.codes, Codes::Native { .. })
        && affine
            .removed
            .iter()
            .all(|id| !already_claimed.contains(id))
    {
        let dq_node_id = *affine.removed.last()?;
        let mut consumed = vec![matmul.id()];
        consumed.extend(affine.removed);
        return Some(MatchedWeightQdqMatMul {
            act_vid: affine.activation,
            weight_vid: affine.weight,
            dq_node_id,
            out_vid: affine.output,
            transpose_rhs: affine.transposed,
            consumed,
        });
    }

    let opts = closed_match_options();
    if let Ok(Some(matched)) = session.match_at(&WEIGHT_QDQ_MATMUL_PATTERN, matmul.id(), opts)
        && no_artifacts_or_overload(graph, &matched)
        && matched
            .nodes()
            .iter()
            .all(|id| !already_claimed.contains(id))
    {
        return Some(MatchedWeightQdqMatMul {
            act_vid: capture_value(&matched, "act").ok()?,
            weight_vid: capture_value(&matched, "weight").ok()?,
            dq_node_id: capture_node(&matched, "w_fp").ok()?,
            out_vid: capture_value(&matched, "out").ok()?,
            transpose_rhs: false,
            consumed: matched.nodes().to_vec(),
        });
    }

    if let Ok(Some(matched)) =
        session.match_at(&WEIGHT_QDQ_TRANSPOSE_MATMUL_PATTERN, matmul.id(), opts)
        && no_artifacts_or_overload(graph, &matched)
        && matched
            .nodes()
            .iter()
            .all(|id| !already_claimed.contains(id))
    {
        let tr_node = graph.node(capture_node(&matched, "w_t").ok()?);
        let valid_perm = tr_node.attr("perm").and_then(|a| match a {
            Attribute::Ints(p) => Some(p.as_slice()),
            _ => None,
        }) == Some(&[1, 0]);
        if valid_perm {
            return Some(MatchedWeightQdqMatMul {
                act_vid: capture_value(&matched, "act").ok()?,
                weight_vid: capture_value(&matched, "weight").ok()?,
                dq_node_id: capture_node(&matched, "w_fp").ok()?,
                out_vid: capture_value(&matched, "out").ok()?,
                transpose_rhs: true,
                consumed: matched.nodes().to_vec(),
            });
        }
    }

    None
}

/// Transpose a 2-D row-major `[d0, d1]` byte array (1 byte per element) into `[d1, d0]`.
fn transpose_2d_u8(src: &[u8], d0: usize, d1: usize) -> Vec<u8> {
    let mut dst = vec![0u8; d0 * d1];
    for r in 0..d0 {
        for c in 0..d1 {
            dst[c * d0 + r] = src[r * d1 + c];
        }
    }
    dst
}

/// Transpose a 2-D `[d0, d1]` quantization encoding into `[d1, d0]`.
fn transpose_2d_quant_encoding(quant: &QuantEncoding, d0: usize, d1: usize) -> QuantEncoding {
    match quant {
        QuantEncoding::None => QuantEncoding::None,
        QuantEncoding::ScaleOffset { scale, offset } => QuantEncoding::ScaleOffset {
            scale: *scale,
            offset: *offset,
        },
        QuantEncoding::BwScaleOffset {
            bitwidth,
            scale,
            offset,
        } => QuantEncoding::BwScaleOffset {
            bitwidth: *bitwidth,
            scale: *scale,
            offset: *offset,
        },
        QuantEncoding::AxisScaleOffset {
            axis,
            scale_offsets,
        } => QuantEncoding::AxisScaleOffset {
            axis: 1 - axis,
            scale_offsets: scale_offsets.clone(),
        },
        QuantEncoding::BwAxisScaleOffset {
            bitwidth,
            axis,
            scales,
            offsets,
        } => QuantEncoding::BwAxisScaleOffset {
            bitwidth: *bitwidth,
            axis: 1 - axis,
            scales: scales.clone(),
            offsets: offsets.clone(),
        },
        QuantEncoding::Block {
            block_size,
            scale_offsets,
        } if block_size.len() == 2 => {
            let b0 = block_size[0] as usize;
            let b1 = block_size[1] as usize;
            let nb0 = d0.div_ceil(b0.max(1));
            let nb1 = d1.div_ceil(b1.max(1));
            let mut transposed = vec![(1.0f32, 0i32); nb0 * nb1];
            for r in 0..nb0 {
                for c in 0..nb1 {
                    transposed[c * nb0 + r] = scale_offsets[r * nb1 + c];
                }
            }
            QuantEncoding::Block {
                block_size: vec![block_size[1], block_size[0]],
                scale_offsets: transposed,
            }
        }
        other => other.clone(),
    }
}

/// Convert 2-D symmetric block quantization into Qualcomm HTP's native LPBQ
/// (`QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION`) encoding:
/// - For `[N, K]` weights (`block_size = [1, block_k]`): `channel_axis = 0` (len `N`).
/// - For `[K, N]` weights (`block_size = [block_k, 1]`): `channel_axis = 1` (len `N`).
///
/// The declared ONNX scales must factor exactly. Re-encoding weights for an
/// accelerator is not permission to requantize the model.
fn block_2d_to_lpbq(
    dims: &[u32],
    block_size: &[u32],
    scale_offsets: &[(f32, i32)],
) -> Option<QuantEncoding> {
    if dims.len() != 2 || block_size.len() != 2 {
        return None;
    }
    let (d0, d1) = (dims[0] as usize, dims[1] as usize);
    let (channel_axis, num_channels, num_blocks, transposed_scales) =
        if block_size[0] == 1 && block_size[1] > 0 {
            let bk = block_size[1] as usize;
            if !d1.is_multiple_of(bk) {
                return None;
            }
            (0i32, d0, d1 / bk, false)
        } else if block_size[1] == 1 && block_size[0] > 0 {
            let bk = block_size[0] as usize;
            if !d0.is_multiple_of(bk) {
                return None;
            }
            (1i32, d1, d0 / bk, true)
        } else {
            return None;
        };

    let num_scales = num_channels.checked_mul(num_blocks)?;
    if num_scales == 0 || scale_offsets.len() != num_scales {
        return None;
    }
    // LPBQ requires symmetric zero-point (offset == 0) and strictly positive finite scales.
    if scale_offsets
        .iter()
        .any(|&(s, off)| off != 0 || !s.is_finite() || s <= 0.0)
    {
        return None;
    }

    let get_scale = |ch: usize, blk: usize| -> f32 {
        if transposed_scales {
            // Input scales are laid out `[num_blocks, num_channels]`.
            scale_offsets[blk * num_channels + ch].0
        } else {
            // Input scales are laid out `[num_channels, num_blocks]`.
            scale_offsets[ch * num_blocks + blk].0
        }
    };

    let mut per_channel = Vec::with_capacity(num_channels);
    let mut block_scales_u8 = Vec::with_capacity(num_scales);
    for ch in 0..num_channels {
        let max_scale = (0..num_blocks)
            .map(|blk| get_scale(ch, blk))
            .fold(0.0f32, f32::max);
        // The largest source scale must also have one legal code. Trying its
        // possible codes covers channels whose largest code is less than 15.
        let ch_scale = (1u8..=15)
            .rev()
            .map(|code| max_scale / f32::from(code))
            .find(|&base| {
                exact_lpbq_scale_code(max_scale, base).is_some()
                    && (0..num_blocks)
                        .all(|blk| exact_lpbq_scale_code(get_scale(ch, blk), base).is_some())
            })?;
        per_channel.push((ch_scale, 0i32));
        for blk in 0..num_blocks {
            block_scales_u8.push(exact_lpbq_scale_code(get_scale(ch, blk), ch_scale)?);
        }
    }
    Some(QuantEncoding::BlockwiseExpansion {
        axis: channel_axis,
        scale_offsets: per_channel,
        num_blocks_per_axis: num_blocks as u32,
        block_scale_bitwidth: 4,
        block_scales_u8,
    })
}

fn exact_lpbq_scale_code(scale: f32, channel_scale: f32) -> Option<u8> {
    let scale = f64::from(scale);
    let channel_scale = f64::from(channel_scale);
    let code = (scale / channel_scale).round();
    // The widened product is exact for an f32 scale times a 4-bit integer.
    // A rounded f32 product could conceal an otherwise lossy re-encoding.
    if (1.0..=15.0).contains(&code) && channel_scale * code == scale {
        Some(code as u8)
    } else {
        None
    }
}

/// Candidate 1 for static 2-D quantized weights on HTP: `qti.aisw::FullyConnected` expects
/// `[N, K]` weights with `keep_dims = true` and LPBQ (`BlockwiseExpansion`) encoding on HTP V73+.
#[allow(clippy::too_many_arguments)]
fn try_build_fully_connected_qdq(
    matmul_id: NodeId,
    act_tensor: &LoweredTensor,
    weight_name: &str,
    weight_dt: Qnn_DataType_t,
    weight_dims: &[u32],
    weight_quant: &QuantEncoding,
    weight_bytes: &[u8],
    transpose_rhs: bool,
    out_tensor: &LoweredTensor,
    consumed: &[NodeId],
) -> Option<LoweredUnit> {
    if weight_dims.len() != 2 || act_tensor.dims().len() < 2 {
        return None;
    }
    // `FullyConnected` expects weights in `[N, K]`.
    let (fc_dims, fc_bytes, raw_fc_quant) = if transpose_rhs {
        (
            weight_dims.to_vec(),
            weight_bytes.to_vec(),
            weight_quant.clone(),
        )
    } else {
        let k = weight_dims[0] as usize;
        let n = weight_dims[1] as usize;
        if weight_bytes.len() != k * n {
            return None;
        }
        (
            vec![weight_dims[1], weight_dims[0]],
            transpose_2d_u8(weight_bytes, k, n),
            transpose_2d_quant_encoding(weight_quant, k, n),
        )
    };
    let fc_quant = match &raw_fc_quant {
        QuantEncoding::Block {
            block_size,
            scale_offsets,
        } => block_2d_to_lpbq(&fc_dims, block_size, scale_offsets).unwrap_or(raw_fc_quant),
        _ => raw_fc_quant,
    };
    let fc_weight = LoweredTensor::StaticConstant {
        name: format!("{weight_name}_fc_nk"),
        data_type: weight_dt,
        dims: fc_dims,
        quant: fc_quant,
        bytes: fc_bytes,
    };
    Some(LoweredUnit {
        consumed_nodes: consumed.to_vec(),
        ops: vec![LoweredQnnOp {
            name: format!("qnn_{}_QdqFullyConnected", matmul_id.0),
            qnn_op_type: "FullyConnected",
            params: vec![QnnParamSpec::ScalarBool {
                name: "keep_dims",
                value: true,
            }],
            inputs: vec![act_tensor.clone(), fc_weight],
            outputs: vec![out_tensor.clone()],
        }],
    })
}

/// Attempt to fuse standard ONNX opset 21 `DequantizeLinear(INT4/UINT4/INT8/UINT8,
/// axis=0/1, block_size=32 or per-axis) [-> Transpose(perm=[1,0])] -> MatMul`, plus
/// optional full-QDQ activation/output `QuantizeLinear -> DequantizeLinear` wrappers.
#[allow(clippy::too_many_arguments)]
pub fn try_lower_qdq_matmul(
    runtime: &QnnRuntime,
    graph: &Graph,
    session: &MatchSession<'_>,
    matmul: &Node,
    captured: &HashSet<ValueId>,
    resolver: Option<&dyn InitializerResolver>,
    qdq_map: &HashMap<ValueId, QdqPairInfo>,
    already_claimed: &HashSet<NodeId>,
) -> Option<Result<LoweredUnit>> {
    let backend = runtime.backend();
    let matched = match_weight_qdq_matmul(graph, session, matmul, captured, already_claimed)?;
    let weight_vid = matched.weight_vid;
    let act_vid = &matched.act_vid;
    let out_vid = &matched.out_vid;
    let transpose_rhs = matched.transpose_rhs;
    let dq_node = graph.node(matched.dq_node_id);
    let weight_bytes = read_initializer_bytes(graph, weight_vid, resolver)?;
    let mut consumed = matched.consumed;

    let (weight_qnn_dtype, weight_quant) =
        match extract_qdq_encoding(backend, graph, dq_node, weight_vid, resolver) {
            Ok(v) => v,
            Err(err) => return Some(Err(err)),
        };
    let weight_dims = match require_static_dims(backend, graph, weight_vid) {
        Ok(d) => d,
        Err(err) => return Some(Err(err)),
    };
    let act_dims = match require_static_dims(backend, graph, *act_vid) {
        Ok(d) => d,
        Err(err) => return Some(Err(err)),
    };
    let out_dims = match require_static_dims(backend, graph, *out_vid) {
        Ok(d) => d,
        Err(err) => return Some(Err(err)),
    };

    // Check optional full-QDQ activation input: `QuantizeLinear -> DequantizeLinear -> MatMul`.
    // Note: in transformers, a single `RmsNorm -> Q -> DQ` frequently fans out to multiple
    // projections (`Q/K/V` or `gate/up`), so allow `num_uses >= 1` and consume `pair.dq_node`
    // immediately only when this MatMul is its sole consumer (multi-consumer `DQ` nodes are
    // pruned after Pass 1 once all their consumers are fused).
    let (act_tensor, act_is_qdq) = if let Some(pair) = qdq_map.get(act_vid)
        && !already_claimed.contains(&pair.dq_node)
    {
        if graph.num_uses(*act_vid) == 1 && !graph.value(*act_vid).is_graph_output() {
            consumed.push(pair.dq_node);
        }
        (
            LoweredTensor::OnnxValue {
                value_id: pair.quant_value,
                data_type: pair.qnn_dtype,
                dims: pair.dims.clone(),
                quant: pair.encoding.clone(),
            },
            true,
        )
    } else {
        let act_dt = match onnx_to_qnn_dtype(graph.value(*act_vid).dtype()) {
            Some(dt) => dt,
            None => {
                return Some(Err(QnnError::UnsupportedOp {
                    backend,
                    node: matmul.name.clone(),
                    domain: matmul.domain().to_string(),
                    op_type: "MatMul".into(),
                    reason: format!(
                        "unsupported activation dtype {:?}",
                        graph.value(*act_vid).dtype()
                    ),
                }));
            }
        };
        (
            LoweredTensor::OnnxValue {
                value_id: *act_vid,
                data_type: act_dt,
                dims: act_dims.clone(),
                quant: QuantEncoding::None,
            },
            false,
        )
    };

    // Check optional full-QDQ output wrapper: `MatMul -> QuantizeLinear`.
    let out_tensor = if act_is_qdq
        && graph.num_uses(*out_vid) == 1
        && !graph.value(*out_vid).is_graph_output()
        && let Some(&consumer_id) = graph.consumers(*out_vid).first()
        && !already_claimed.contains(&consumer_id)
        && graph.node(consumer_id).is_default_domain()
        && graph.node(consumer_id).op_type == "QuantizeLinear"
        && let Some(q_out_vid) = graph.node(consumer_id).outputs().first().copied().flatten()
        && let Ok((out_qdt, out_qenc)) =
            extract_qdq_encoding(backend, graph, graph.node(consumer_id), q_out_vid, resolver)
    {
        // Fuse trailing `QuantizeLinear` into the MatMul output so the quantized residual
        // stays in fixed-point (`uint16`/`uint8`)!
        consumed.push(consumer_id);
        LoweredTensor::OnnxValue {
            value_id: q_out_vid,
            data_type: out_qdt,
            dims: out_dims.clone(),
            quant: out_qenc,
        }
    } else {
        let out_dt = match onnx_to_qnn_dtype(graph.value(*out_vid).dtype()) {
            Some(dt) => dt,
            None => {
                return Some(Err(QnnError::UnsupportedOp {
                    backend,
                    node: matmul.name.clone(),
                    domain: matmul.domain().to_string(),
                    op_type: "MatMul".into(),
                    reason: format!(
                        "unsupported output dtype {:?}",
                        graph.value(*out_vid).dtype()
                    ),
                }));
            }
        };
        LoweredTensor::OnnxValue {
            value_id: *out_vid,
            data_type: out_dt,
            dims: out_dims.clone(),
            quant: QuantEncoding::None,
        }
    };

    let weight_name = graph
        .value(weight_vid)
        .name
        .clone()
        .unwrap_or_else(|| format!("w_qdq_{}", weight_vid.0));
    let weight_onnx_dt = graph.value(weight_vid).dtype();
    let numel: usize = weight_dims.iter().map(|&d| d as usize).product();
    // Qualcomm QNN backends (HTP/GPU) store 4-bit quantized static weights in 8-bit
    // containers (`QNN_DATATYPE_SFIXED_POINT_8` / `UFIXED_POINT_8`) per `QnnTypes.h`.
    let (final_weight_dt, final_weight_bytes) = if let Some((dt8, unpacked)) =
        unpack_4bit_weight_to_8bit_container(weight_onnx_dt, weight_bytes, numel)
    {
        (dt8, unpacked)
    } else {
        (weight_qnn_dtype, weight_bytes.to_vec())
    };
    // Candidate 1 (preferred on HTP for arbitrary-rank activations with block-quantized
    // weights): `qti.aisw::MatMul(act, w[LPBQ])` using HTP V73+ `BlockwiseExpansion`
    // (HTP stores 4-bit LPBQ weights in `SFIXED_POINT_8` / `UFIXED_POINT_8` containers
    // and expects `[K, N]` with `axis = 1, transpose_in1 = false`).
    if backend == QnnBackendKind::Htp
        && let QuantEncoding::Block { .. } = &weight_quant
    {
        let (lpbq_dims, lpbq_bytes, lpbq_src_quant, lpbq_trans_b) =
            if transpose_rhs && weight_dims.len() == 2 {
                let n = weight_dims[0] as usize;
                let k = weight_dims[1] as usize;
                if final_weight_bytes.len() == n * k {
                    (
                        vec![weight_dims[1], weight_dims[0]],
                        transpose_2d_u8(&final_weight_bytes, n, k),
                        transpose_2d_quant_encoding(&weight_quant, n, k),
                        false,
                    )
                } else {
                    (
                        weight_dims.clone(),
                        final_weight_bytes.clone(),
                        weight_quant.clone(),
                        transpose_rhs,
                    )
                }
            } else {
                (
                    weight_dims.clone(),
                    final_weight_bytes.clone(),
                    weight_quant.clone(),
                    transpose_rhs,
                )
            };
        if let QuantEncoding::Block {
            block_size,
            scale_offsets,
        } = &lpbq_src_quant
            && let Some(lpbq_quant) = block_2d_to_lpbq(&lpbq_dims, block_size, scale_offsets)
        {
            let lpbq_weight = LoweredTensor::StaticConstant {
                name: format!("{weight_name}_lpbq"),
                data_type: final_weight_dt,
                dims: lpbq_dims,
                quant: lpbq_quant,
                bytes: lpbq_bytes,
            };
            let lpbq_unit = LoweredUnit {
                consumed_nodes: consumed.clone(),
                ops: vec![LoweredQnnOp {
                    name: format!("qnn_{}_QdqMatMulLpbq", matmul.id().0),
                    qnn_op_type: "MatMul",
                    params: vec![
                        QnnParamSpec::ScalarBool {
                            name: "transpose_in0",
                            value: false,
                        },
                        QnnParamSpec::ScalarBool {
                            name: "transpose_in1",
                            value: lpbq_trans_b,
                        },
                    ],
                    inputs: vec![act_tensor.clone(), lpbq_weight],
                    outputs: vec![out_tensor.clone()],
                }],
            };
            if validate_lowered_unit(runtime, graph, resolver, &lpbq_unit).is_ok() {
                return Some(Ok(lpbq_unit));
            }
        }
    }

    // Candidate 1B (preferred on HTP for per-channel 4-bit weights): use
    // `BwAxisScaleOffset { bitwidth: 4 }` inside `SFIXED_POINT_8` container so HTP
    // packs and executes true W4 weights on HMX.
    if backend == QnnBackendKind::Htp
        && matches!(weight_onnx_dt, DataType::Int4 | DataType::Uint4)
        && let QuantEncoding::AxisScaleOffset {
            axis,
            scale_offsets,
        } = &weight_quant
    {
        let symmetric = scale_offsets.iter().all(|&(_, off)| off == 0);
        let bw4_quant = QuantEncoding::BwAxisScaleOffset {
            bitwidth: 4,
            axis: *axis,
            scales: scale_offsets.iter().map(|&(s, _)| s).collect(),
            offsets: if symmetric {
                None
            } else {
                Some(scale_offsets.iter().map(|&(_, o)| o).collect())
            },
        };
        let w_tensor = LoweredTensor::StaticConstant {
            name: format!("{weight_name}_i8_bw4"),
            data_type: final_weight_dt,
            dims: weight_dims.clone(),
            quant: bw4_quant,
            bytes: final_weight_bytes.clone(),
        };
        let w4_unit = LoweredUnit {
            consumed_nodes: consumed.clone(),
            ops: vec![LoweredQnnOp {
                name: format!("qnn_{}_QdqMatMulW4", matmul.id().0),
                qnn_op_type: "MatMul",
                params: vec![
                    QnnParamSpec::ScalarBool {
                        name: "transpose_in0",
                        value: false,
                    },
                    QnnParamSpec::ScalarBool {
                        name: "transpose_in1",
                        value: transpose_rhs,
                    },
                ],
                inputs: vec![act_tensor.clone(), w_tensor],
                outputs: vec![out_tensor.clone()],
            }],
        };
        if validate_lowered_unit(runtime, graph, resolver, &w4_unit).is_ok() {
            return Some(Ok(w4_unit));
        }
    }

    // Candidate 2 (HTP 2-D static block-quantized fallback):
    // `qti.aisw::FullyConnected(act, w_nk[N, K], keep_dims=true)`.
    if backend == QnnBackendKind::Htp
        && act_tensor.dims().len() == 2
        && matches!(weight_quant, QuantEncoding::Block { .. })
        && let Some(fc_unit) = try_build_fully_connected_qdq(
            matmul.id(),
            &act_tensor,
            &weight_name,
            final_weight_dt,
            &weight_dims,
            &weight_quant,
            &final_weight_bytes,
            transpose_rhs,
            &out_tensor,
            &consumed,
        )
        && validate_lowered_unit(runtime, graph, resolver, &fc_unit).is_ok()
    {
        return Some(Ok(fc_unit));
    }

    let weight_tensor = LoweredTensor::StaticConstant {
        name: weight_name,
        data_type: final_weight_dt,
        dims: weight_dims.clone(),
        quant: weight_quant.clone(),
        bytes: final_weight_bytes,
    };

    // Candidate 2: Directly fused `qti.aisw::MatMul(act, quantized_weight)`.
    let fused_unit = LoweredUnit {
        consumed_nodes: consumed.clone(),
        ops: vec![LoweredQnnOp {
            name: format!("qnn_{}_QdqMatMul", matmul.id().0),
            qnn_op_type: "MatMul",
            params: vec![
                QnnParamSpec::ScalarBool {
                    name: "transpose_in0",
                    value: false,
                },
                QnnParamSpec::ScalarBool {
                    name: "transpose_in1",
                    value: transpose_rhs,
                },
            ],
            inputs: vec![act_tensor.clone(), weight_tensor.clone()],
            outputs: vec![out_tensor.clone()],
        }],
    };
    if validate_lowered_unit(runtime, graph, resolver, &fused_unit).is_ok() {
        return Some(Ok(fused_unit));
    }

    // Candidate 2 (dynamic fallback driven by `backendValidateOpConfig`, e.g., for Adreno
    // `QnnGpu` when direct blocked-INT4 MatMul isn't supported natively): emit
    // `qti.aisw::Dequantize(quant_weight) -> qti.aisw::MatMul(act, fp_weight)`.
    let fp_dt = if act_tensor.quant().is_quantized() {
        onnx_to_qnn_dtype(graph.value(*out_vid).dtype())
            .unwrap_or(crate::ffi::QNN_DATATYPE_FLOAT_16)
    } else {
        act_tensor.data_type()
    };
    let dequant_w = LoweredTensor::Internal {
        name: format!("qnn_{}_dq_w", matmul.id().0),
        data_type: fp_dt,
        dims: weight_dims,
        quant: QuantEncoding::None,
    };
    let fallback_unit = LoweredUnit {
        consumed_nodes: consumed,
        ops: vec![
            LoweredQnnOp {
                name: format!("qnn_{}_WeightDequantize", matmul.id().0),
                qnn_op_type: "Dequantize",
                params: Vec::new(),
                inputs: vec![weight_tensor],
                outputs: vec![dequant_w.clone()],
            },
            LoweredQnnOp {
                name: format!("qnn_{}_MatMul", matmul.id().0),
                qnn_op_type: "MatMul",
                params: vec![
                    QnnParamSpec::ScalarBool {
                        name: "transpose_in0",
                        value: false,
                    },
                    QnnParamSpec::ScalarBool {
                        name: "transpose_in1",
                        value: transpose_rhs,
                    },
                ],
                inputs: vec![act_tensor, dequant_w],
                outputs: vec![out_tensor],
            },
        ],
    };
    match validate_lowered_unit(runtime, graph, resolver, &fallback_unit) {
        Ok(()) => Some(Ok(fallback_unit)),
        Err(err) => Some(Err(err)),
    }
}

/// Collapse closed `DequantizeLinear -> Op -> QuantizeLinear` residual chains anchored at
/// the trailing `QuantizeLinear` via declarative `Pattern::parse_ort` + shared [`MatchSession`].
pub fn try_lower_qdq_residual_at_quantize(
    runtime: &QnnRuntime,
    graph: &Graph,
    session: &MatchSession<'_>,
    q_node: &Node,
    resolver: Option<&dyn InitializerResolver>,
    already_claimed: &HashSet<NodeId>,
) -> Option<Result<LoweredUnit>> {
    if !q_node.is_default_domain() || q_node.op_type != "QuantizeLinear" {
        return None;
    }
    let backend = runtime.backend();
    let opts = structural_match_options();

    // Helper: check that `res` (inner op) has no escaping uses outside `q_node`.
    let inner_op_is_private = |res_id: NodeId| -> bool {
        let Some(res_out) = graph.node(res_id).outputs().first().copied().flatten() else {
            return false;
        };
        !graph.value(res_out).is_graph_output() && graph.num_uses(res_out) == 1
    };
    let dq_is_private = |dq_id: NodeId| -> bool {
        let Some(dq_out) = graph.node(dq_id).outputs().first().copied().flatten() else {
            return false;
        };
        !graph.value(dq_out).is_graph_output() && graph.num_uses(dq_out) == 1
    };

    if let Ok(Some(matched)) = session.match_at(&QDQ_ACTIVATION_MATMUL_PATTERN, q_node.id(), opts)
        && no_artifacts_or_overload(graph, &matched)
    {
        let res_id = capture_node(&matched, "res").ok()?;
        let a_dq_id = capture_node(&matched, "a_fp").ok()?;
        let b_dq_id = capture_node(&matched, "b_fp").ok()?;
        if !inner_op_is_private(res_id)
            || already_claimed.contains(&res_id)
            || already_claimed.contains(&q_node.id())
        {
            return None;
        }
        let a_dq = graph.node(a_dq_id);
        let b_dq = graph.node(b_dq_id);
        let a_q = capture_value(&matched, "a_q").ok()?;
        let b_q = capture_value(&matched, "b_q").ok()?;
        let out_q = capture_value(&matched, "out").ok()?;

        let (a_dt, a_enc) = extract_qdq_encoding(backend, graph, a_dq, a_q, resolver).ok()?;
        let (b_dt, b_enc) = extract_qdq_encoding(backend, graph, b_dq, b_q, resolver).ok()?;
        let (o_dt, o_enc) = extract_qdq_encoding(backend, graph, q_node, out_q, resolver).ok()?;
        let a_dims = require_static_dims(backend, graph, a_q).ok()?;
        let b_dims = require_static_dims(backend, graph, b_q).ok()?;
        let o_dims = require_static_dims(backend, graph, out_q).ok()?;

        let mut consumed = vec![res_id, q_node.id()];
        if dq_is_private(a_dq_id) && !already_claimed.contains(&a_dq_id) {
            consumed.push(a_dq_id);
        }
        if b_dq_id != a_dq_id && dq_is_private(b_dq_id) && !already_claimed.contains(&b_dq_id) {
            consumed.push(b_dq_id);
        }

        let unit = LoweredUnit {
            consumed_nodes: consumed,
            ops: vec![LoweredQnnOp {
                name: format!("qnn_{}_Qdq_ActMatMul", res_id.0),
                qnn_op_type: "MatMul",
                params: vec![
                    QnnParamSpec::ScalarBool {
                        name: "transpose_in0",
                        value: false,
                    },
                    QnnParamSpec::ScalarBool {
                        name: "transpose_in1",
                        value: false,
                    },
                ],
                inputs: vec![
                    LoweredTensor::OnnxValue {
                        value_id: a_q,
                        data_type: a_dt,
                        dims: a_dims,
                        quant: a_enc,
                    },
                    LoweredTensor::OnnxValue {
                        value_id: b_q,
                        data_type: b_dt,
                        dims: b_dims,
                        quant: b_enc,
                    },
                ],
                outputs: vec![LoweredTensor::OnnxValue {
                    value_id: out_q,
                    data_type: o_dt,
                    dims: o_dims,
                    quant: o_enc,
                }],
            }],
        };
        if validate_lowered_unit(runtime, graph, resolver, &unit).is_ok() {
            return Some(Ok(unit));
        }
    }

    if let Ok(Some(matched)) = session.match_at(&QDQ_BINARY_RESIDUAL_PATTERN, q_node.id(), opts)
        && no_artifacts_or_overload(graph, &matched)
    {
        let res_id = capture_node(&matched, "res").ok()?;
        let a_dq_id = capture_node(&matched, "a_fp").ok()?;
        let b_dq_id = capture_node(&matched, "b_fp").ok()?;
        if !inner_op_is_private(res_id)
            || already_claimed.contains(&res_id)
            || already_claimed.contains(&q_node.id())
        {
            return None;
        }
        let qnn_op_type = match graph.node(res_id).op_type.as_str() {
            "Add" => "ElementWiseAdd",
            "Sub" => "ElementWiseSubtract",
            "Mul" => "ElementWiseMultiply",
            _ => return None,
        };
        let a_dq = graph.node(a_dq_id);
        let b_dq = graph.node(b_dq_id);
        let a_q = capture_value(&matched, "a_q").ok()?;
        let b_q = capture_value(&matched, "b_q").ok()?;
        let out_q = capture_value(&matched, "out").ok()?;

        let (a_dt, a_enc) = extract_qdq_encoding(backend, graph, a_dq, a_q, resolver).ok()?;
        let (b_dt, b_enc) = extract_qdq_encoding(backend, graph, b_dq, b_q, resolver).ok()?;
        let (o_dt, o_enc) = extract_qdq_encoding(backend, graph, q_node, out_q, resolver).ok()?;
        let a_dims = require_static_dims(backend, graph, a_q).ok()?;
        let b_dims = require_static_dims(backend, graph, b_q).ok()?;
        let o_dims = require_static_dims(backend, graph, out_q).ok()?;

        let mut consumed = vec![res_id, q_node.id()];
        if dq_is_private(a_dq_id) && !already_claimed.contains(&a_dq_id) {
            consumed.push(a_dq_id);
        }
        if b_dq_id != a_dq_id && dq_is_private(b_dq_id) && !already_claimed.contains(&b_dq_id) {
            consumed.push(b_dq_id);
        }

        let a_tensor = LoweredTensor::OnnxValue {
            value_id: a_q,
            data_type: a_dt,
            dims: a_dims.clone(),
            quant: a_enc.clone(),
        };
        let b_tensor = LoweredTensor::OnnxValue {
            value_id: b_q,
            data_type: b_dt,
            dims: b_dims.clone(),
            quant: b_enc.clone(),
        };
        let out_tensor = LoweredTensor::OnnxValue {
            value_id: out_q,
            data_type: o_dt,
            dims: o_dims,
            quant: o_enc,
        };

        // When one operand is `UFIXED_POINT_8` and the other + output are `UFIXED_POINT_16`
        // (mixed-precision A8/A16 transformer residual path), insert a single native QNN
        // `Convert` op (`u8 -> u16`, exact lossless widening) so HTP keeps the residual add
        // completely inside fixed-point VTCM with zero FP16 round-trip!
        let mut ops = Vec::with_capacity(2);
        let (eff_a, eff_b) = if a_dt != b_dt
            && o_dt == crate::ffi::QNN_DATATYPE_UFIXED_POINT_16
            && ((a_dt == crate::ffi::QNN_DATATYPE_UFIXED_POINT_8
                && b_dt == crate::ffi::QNN_DATATYPE_UFIXED_POINT_16)
                || (b_dt == crate::ffi::QNN_DATATYPE_UFIXED_POINT_8
                    && a_dt == crate::ffi::QNN_DATATYPE_UFIXED_POINT_16))
        {
            let widen_u8_to_u16 = |enc: &QuantEncoding| -> QuantEncoding {
                match *enc {
                    QuantEncoding::ScaleOffset { scale, offset } => {
                        // Exact power-of-two IEEE-754 exponent shift (`scale / 256.0`, `offset * 256`)
                        // avoids mantissa rounding drift; fall back to original encoding if subnormal.
                        let shifted = scale * (1.0f32 / 256.0);
                        if shifted.is_normal() && offset.checked_mul(256).is_some() {
                            QuantEncoding::ScaleOffset {
                                scale: shifted,
                                offset: offset * 256,
                            }
                        } else {
                            QuantEncoding::ScaleOffset { scale, offset }
                        }
                    }
                    _ => enc.clone(),
                }
            };
            if a_dt == crate::ffi::QNN_DATATYPE_UFIXED_POINT_8 {
                let wide = LoweredTensor::Internal {
                    name: format!("qnn_{}_cvt_a_u16", res_id.0),
                    data_type: crate::ffi::QNN_DATATYPE_UFIXED_POINT_16,
                    dims: a_dims,
                    quant: widen_u8_to_u16(&a_enc),
                };
                ops.push(LoweredQnnOp {
                    name: format!("qnn_{}_Qdq_ConvertA", res_id.0),
                    qnn_op_type: "Convert",
                    params: Vec::new(),
                    inputs: vec![a_tensor],
                    outputs: vec![wide.clone()],
                });
                (wide, b_tensor)
            } else {
                let wide = LoweredTensor::Internal {
                    name: format!("qnn_{}_cvt_b_u16", res_id.0),
                    data_type: crate::ffi::QNN_DATATYPE_UFIXED_POINT_16,
                    dims: b_dims,
                    quant: widen_u8_to_u16(&b_enc),
                };
                ops.push(LoweredQnnOp {
                    name: format!("qnn_{}_Qdq_ConvertB", res_id.0),
                    qnn_op_type: "Convert",
                    params: Vec::new(),
                    inputs: vec![b_tensor],
                    outputs: vec![wide.clone()],
                });
                (a_tensor, wide)
            }
        } else {
            (a_tensor, b_tensor)
        };

        ops.push(LoweredQnnOp {
            name: format!("qnn_{}_Qdq_{qnn_op_type}", res_id.0),
            qnn_op_type,
            params: Vec::new(),
            inputs: vec![eff_a, eff_b],
            outputs: vec![out_tensor],
        });
        let unit = LoweredUnit {
            consumed_nodes: consumed,
            ops,
        };
        return Some(validate_lowered_unit(runtime, graph, resolver, &unit).map(|()| unit));
    }

    // Note: `RmsNorm` stays in native FP16/FP32 rather than `UFIXED_POINT_16` to preserve
    // `epsilon = 1e-6` variance precision across deep transformer stacks (measured 0.00 ms
    // overhead on Snapdragon X Elite HTP v73 vs quantized `RmsNorm`).

    // Fuse `DQ(a) -> Add(a, static_bias) -> Q(out)` into native `UFIXED_POINT_16`
    // `ElementWiseAdd` with exact `[min, max]` quantized static bias.
    if let Ok(Some(matched)) = session.match_at(&QDQ_BIAS_ADD_PATTERN, q_node.id(), opts)
        && no_artifacts_or_overload(graph, &matched)
    {
        let res_id = capture_node(&matched, "res").ok()?;
        let a_dq_id = capture_node(&matched, "a_fp").ok()?;
        let b_vid = capture_value(&matched, "b_const").ok()?;
        if !inner_op_is_private(res_id)
            || already_claimed.contains(&res_id)
            || already_claimed.contains(&q_node.id())
        {
            return None;
        }
        let a_dq = graph.node(a_dq_id);
        let a_q = capture_value(&matched, "a_q").ok()?;
        let out_q = capture_value(&matched, "out").ok()?;
        if let Ok((a_dt, a_enc)) = extract_qdq_encoding(backend, graph, a_dq, a_q, resolver)
            && let Ok((o_dt, o_enc)) = extract_qdq_encoding(backend, graph, q_node, out_q, resolver)
            && let Ok(a_dims) = require_static_dims(backend, graph, a_q)
            && let Ok(o_dims) = require_static_dims(backend, graph, out_q)
            && let Ok(b_dims) = require_static_dims(backend, graph, b_vid)
            && let Some(bias_f32) = read_const_f32_vec(graph, b_vid, resolver)
        {
            let (b_bytes, b_enc) = quantize_static_f32_to_u16(&bias_f32);
            let mut consumed = vec![res_id, q_node.id()];
            if dq_is_private(a_dq_id) && !already_claimed.contains(&a_dq_id) {
                consumed.push(a_dq_id);
            }
            let unit = LoweredUnit {
                consumed_nodes: consumed,
                ops: vec![LoweredQnnOp {
                    name: format!("qnn_{}_Qdq_BiasAdd", res_id.0),
                    qnn_op_type: "ElementWiseAdd",
                    params: Vec::new(),
                    inputs: vec![
                        LoweredTensor::OnnxValue {
                            value_id: a_q,
                            data_type: a_dt,
                            dims: a_dims,
                            quant: a_enc,
                        },
                        LoweredTensor::StaticConstant {
                            name: format!("qnn_{}_bias_u16", res_id.0),
                            data_type: crate::ffi::QNN_DATATYPE_UFIXED_POINT_16,
                            dims: b_dims,
                            quant: b_enc,
                            bytes: b_bytes,
                        },
                    ],
                    outputs: vec![LoweredTensor::OnnxValue {
                        value_id: out_q,
                        data_type: o_dt,
                        dims: o_dims,
                        quant: o_enc,
                    }],
                }],
            };
            if validate_lowered_unit(runtime, graph, resolver, &unit).is_ok() {
                return Some(Ok(unit));
            }
        }
    }

    // Fuse `Concat(DQ(a), DQ(b)) -> Q(out)` into quantized QNN `Concat`.
    if let Ok(Some(matched)) = session.match_at(&QDQ_CONCAT2_PATTERN, q_node.id(), opts)
        && no_artifacts_or_overload(graph, &matched)
    {
        let res_id = capture_node(&matched, "res").ok()?;
        let a_dq_id = capture_node(&matched, "a_fp").ok()?;
        let b_dq_id = capture_node(&matched, "b_fp").ok()?;
        if !inner_op_is_private(res_id)
            || already_claimed.contains(&res_id)
            || already_claimed.contains(&q_node.id())
        {
            return None;
        }
        let a_dq = graph.node(a_dq_id);
        let b_dq = graph.node(b_dq_id);
        let a_q = capture_value(&matched, "a_q").ok()?;
        let b_q = capture_value(&matched, "b_q").ok()?;
        let out_q = capture_value(&matched, "out").ok()?;
        if let Ok((a_dt, a_enc)) = extract_qdq_encoding(backend, graph, a_dq, a_q, resolver)
            && let Ok((b_dt, b_enc)) = extract_qdq_encoding(backend, graph, b_dq, b_q, resolver)
            && let Ok((o_dt, o_enc)) = extract_qdq_encoding(backend, graph, q_node, out_q, resolver)
            && let Ok(a_dims) = require_static_dims(backend, graph, a_q)
            && let Ok(b_dims) = require_static_dims(backend, graph, b_q)
            && let Ok(o_dims) = require_static_dims(backend, graph, out_q)
        {
            let res_node = graph.node(res_id);
            let axis_attr = res_node
                .attr("axis")
                .and_then(Attribute::as_int)
                .unwrap_or(0);
            let norm_axis = normalize_axis(axis_attr, a_dims.len(), &res_node.name).ok()? as u32;
            let mut consumed = vec![res_id, q_node.id()];
            if dq_is_private(a_dq_id) && !already_claimed.contains(&a_dq_id) {
                consumed.push(a_dq_id);
            }
            if b_dq_id != a_dq_id && dq_is_private(b_dq_id) && !already_claimed.contains(&b_dq_id) {
                consumed.push(b_dq_id);
            }
            let unit = LoweredUnit {
                consumed_nodes: consumed,
                ops: vec![LoweredQnnOp {
                    name: format!("qnn_{}_Qdq_Concat", res_id.0),
                    qnn_op_type: "Concat",
                    params: vec![QnnParamSpec::ScalarU32 {
                        name: "axis",
                        value: norm_axis,
                    }],
                    inputs: vec![
                        LoweredTensor::OnnxValue {
                            value_id: a_q,
                            data_type: a_dt,
                            dims: a_dims,
                            quant: a_enc,
                        },
                        LoweredTensor::OnnxValue {
                            value_id: b_q,
                            data_type: b_dt,
                            dims: b_dims,
                            quant: b_enc,
                        },
                    ],
                    outputs: vec![LoweredTensor::OnnxValue {
                        value_id: out_q,
                        data_type: o_dt,
                        dims: o_dims,
                        quant: o_enc,
                    }],
                }],
            };
            if validate_lowered_unit(runtime, graph, resolver, &unit).is_ok() {
                return Some(Ok(unit));
            }
        }
    }

    let unary_match = session
        .match_at(&QDQ_UNARY_RESIDUAL_PATTERN, q_node.id(), opts)
        .ok()
        .flatten()
        .or_else(|| {
            session
                .match_at(&QDQ_RESHAPE_RESIDUAL_PATTERN, q_node.id(), opts)
                .ok()
                .flatten()
        });
    if let Some(matched) = unary_match
        && no_artifacts_or_overload(graph, &matched)
    {
        let res_id = capture_node(&matched, "res").ok()?;
        let x_dq_id = capture_node(&matched, "x_fp").ok()?;
        if !inner_op_is_private(res_id)
            || already_claimed.contains(&res_id)
            || already_claimed.contains(&q_node.id())
        {
            return None;
        }
        let res_node = graph.node(res_id);
        let qnn_op_type = match res_node.op_type.as_str() {
            "Relu" => "Relu",
            "Sigmoid" => "Sigmoid",
            "Gelu" => "Gelu",
            "Softmax" => "Softmax",
            "Transpose" => "Transpose",
            "Reshape" => "Reshape",
            _ => return None,
        };
        let x_dq = graph.node(x_dq_id);
        let x_q = capture_value(&matched, "x_q").ok()?;
        let out_q = capture_value(&matched, "out").ok()?;

        let (x_dt, x_enc) = extract_qdq_encoding(backend, graph, x_dq, x_q, resolver).ok()?;
        let (o_dt, o_enc) = extract_qdq_encoding(backend, graph, q_node, out_q, resolver).ok()?;
        let x_dims = require_static_dims(backend, graph, x_q).ok()?;
        let o_dims = require_static_dims(backend, graph, out_q).ok()?;

        let mut params = Vec::new();
        if qnn_op_type == "Softmax" {
            let axis_attr = res_node
                .attr("axis")
                .and_then(Attribute::as_int)
                .unwrap_or(-1);
            let norm_axis = normalize_axis(axis_attr, x_dims.len(), &res_node.name).ok()? as u32;
            params.push(QnnParamSpec::ScalarU32 {
                name: "axis",
                value: norm_axis,
            });
            params.push(QnnParamSpec::ScalarF32 {
                name: "beta",
                value: 1.0,
            });
        } else if qnn_op_type == "Transpose" {
            let perm: Vec<u32> = if let Some(p) = res_node.attr("perm").and_then(Attribute::as_ints)
            {
                p.iter().map(|&v| v as u32).collect()
            } else {
                (0..x_dims.len()).rev().map(|i| i as u32).collect()
            };
            params.push(QnnParamSpec::TensorU32 {
                name: "perm",
                dims: vec![perm.len() as u32],
                values: perm,
            });
        }

        let mut consumed = vec![res_id, q_node.id()];
        if dq_is_private(x_dq_id) && !already_claimed.contains(&x_dq_id) {
            consumed.push(x_dq_id);
        }

        let unit = LoweredUnit {
            consumed_nodes: consumed,
            ops: vec![LoweredQnnOp {
                name: format!("qnn_{}_Qdq_{qnn_op_type}", res_id.0),
                qnn_op_type,
                params,
                inputs: vec![LoweredTensor::OnnxValue {
                    value_id: x_q,
                    data_type: x_dt,
                    dims: x_dims,
                    quant: x_enc,
                }],
                outputs: vec![LoweredTensor::OnnxValue {
                    value_id: out_q,
                    data_type: o_dt,
                    dims: o_dims,
                    quant: o_enc,
                }],
            }],
        };
        return Some(validate_lowered_unit(runtime, graph, resolver, &unit).map(|()| unit));
    }

    None
}

/// Quantize a static FP32 parameter vector (e.g., `RmsNorm` gamma or linear bias) into an
/// asymmetric `UFIXED_POINT_16` buffer preserving exact `[min, max]` dynamic range.
pub(crate) fn quantize_static_f32_to_u16(vals: &[f32]) -> (Vec<u8>, QuantEncoding) {
    let mut vmin = f32::INFINITY;
    let mut vmax = f32::NEG_INFINITY;
    for &v in vals {
        if v.is_finite() {
            vmin = vmin.min(v);
            vmax = vmax.max(v);
        }
    }
    if !vmin.is_finite() || !vmax.is_finite() {
        vmin = 0.0;
        vmax = 1.0;
    }
    // Always include 0.0 in the representable range so zero values stay exact.
    vmin = vmin.min(0.0);
    vmax = vmax.max(0.0);
    let span = (vmax - vmin).max(1e-6);
    let scale = span / 65535.0;
    let zp = ((-vmin) / scale).round().clamp(0.0, 65535.0) as i32;
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        let q = (v / scale + zp as f32).round().clamp(0.0, 65535.0) as u16;
        bytes.extend_from_slice(&q.to_le_bytes());
    }
    (bytes, QuantEncoding::ScaleOffset { scale, offset: -zp })
}

/// Fuse `DQ(x) -> Split(x) -> [Q(y_0), Q(y_1), ...]` when every `Split` output feeds a
/// private `QuantizeLinear`, keeping `Split` natively quantized (`UFIXED_POINT_16`/`8`).
pub fn try_lower_qdq_split(
    runtime: &QnnRuntime,
    graph: &Graph,
    split_node: &Node,
    resolver: Option<&dyn InitializerResolver>,
    already_claimed: &HashSet<NodeId>,
) -> Option<Result<LoweredUnit>> {
    if !split_node.is_default_domain()
        || split_node.op_type != "Split"
        || !split_node.overload.is_empty()
        || split_node.has_runtime_artifact()
        || already_claimed.contains(&split_node.id())
    {
        return None;
    }
    let backend = runtime.backend();
    let x_fp = split_node.inputs().first().copied().flatten()?;
    let x_dq_id = graph.value(x_fp).producer()?;
    let x_dq = graph.node(x_dq_id);
    if !x_dq.is_default_domain() || x_dq.op_type != "DequantizeLinear" {
        return None;
    }
    let x_q = x_dq.inputs().first().copied().flatten()?;
    let (x_dt, x_enc) = extract_qdq_encoding(backend, graph, x_dq, x_q, resolver).ok()?;
    let x_dims = require_static_dims(backend, graph, x_q).ok()?;

    let mut consumed = vec![split_node.id()];
    if !graph.value(x_fp).is_graph_output()
        && graph.num_uses(x_fp) == 1
        && !already_claimed.contains(&x_dq_id)
    {
        consumed.push(x_dq_id);
    }

    let axis_attr = split_node
        .attr("axis")
        .and_then(Attribute::as_int)
        .unwrap_or(0);
    let norm_axis = normalize_axis(axis_attr, x_dims.len(), &split_node.name).ok()?;

    // If optional ONNX `split` input (slot 1) is supplied, require it to be a static
    // constant whose entries match the static output shapes along `norm_axis`.
    let explicit_splits: Option<Vec<i64>> =
        if let Some(split_vid) = split_node.inputs().get(1).copied().flatten() {
            let vals = crate::lowering::read_const_i64_vec(graph, split_vid, resolver)?;
            if vals.len() != split_node.outputs().len() || vals.iter().any(|&v| v < 0) {
                return None;
            }
            Some(vals)
        } else {
            None
        };

    let mut q_outputs = Vec::with_capacity(split_node.outputs().len());
    let mut split_indices = Vec::new();
    let mut running = 0u32;
    let num_outs = split_node.outputs().len();
    for (i, out_slot) in split_node.outputs().iter().enumerate() {
        let out_fp = (*out_slot)?;
        if graph.value(out_fp).is_graph_output() || graph.num_uses(out_fp) != 1 {
            return None;
        }
        let &q_id = graph.consumers(out_fp).first()?;
        if already_claimed.contains(&q_id) {
            return None;
        }
        let q_node = graph.node(q_id);
        if !q_node.is_default_domain() || q_node.op_type != "QuantizeLinear" {
            return None;
        }
        let out_q = q_node.outputs().first().copied().flatten()?;
        let (o_dt, o_enc) = extract_qdq_encoding(backend, graph, q_node, out_q, resolver).ok()?;
        let o_dims = require_static_dims(backend, graph, out_q).ok()?;
        if let Some(ref splits) = explicit_splits
            && splits[i] != o_dims[norm_axis as usize] as i64
        {
            return None;
        }
        if i + 1 < num_outs {
            running += o_dims[norm_axis as usize];
            split_indices.push(running);
        }
        consumed.push(q_id);
        q_outputs.push(LoweredTensor::OnnxValue {
            value_id: out_q,
            data_type: o_dt,
            dims: o_dims,
            quant: o_enc,
        });
    }

    let unit = LoweredUnit {
        consumed_nodes: consumed,
        ops: vec![LoweredQnnOp {
            name: format!("qnn_{}_Qdq_Split", split_node.id().0),
            qnn_op_type: "Split",
            params: vec![
                QnnParamSpec::ScalarU32 {
                    name: "axis",
                    value: norm_axis as u32,
                },
                QnnParamSpec::TensorU32 {
                    name: "split_index",
                    dims: vec![split_indices.len() as u32],
                    values: split_indices,
                },
            ],
            inputs: vec![LoweredTensor::OnnxValue {
                value_id: x_q,
                data_type: x_dt,
                dims: x_dims,
                quant: x_enc,
            }],
            outputs: q_outputs,
        }],
    };
    Some(validate_lowered_unit(runtime, graph, resolver, &unit).map(|()| unit))
}

/// Helper to build `Qnn_ScaleOffset_t` from ONNX `(scale, zero_point)`.
pub fn onnx_to_qnn_scale_offset(scale: f32, zero_point: i32) -> Qnn_ScaleOffset_t {
    Qnn_ScaleOffset_t {
        scale: scale.max(f32::MIN_POSITIVE),
        offset: -zero_point,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lpbq_preserves_block_scales_in_both_weight_layouts() {
        let channels = [[0.125, 0.375, 1.0], [0.25, 0.875, 1.25]];
        let nk_scales: Vec<_> = channels.iter().flatten().map(|&s| (s, 0)).collect();
        let kn_scales: Vec<_> = (0..3)
            .flat_map(|b| channels.iter().map(move |channel| (channel[b], 0)))
            .collect();
        for (dims, blocks, input, expected_axis) in [
            ([2, 96], [1, 32], nk_scales, 0),
            ([96, 2], [32, 1], kn_scales, 1),
        ] {
            let Some(QuantEncoding::BlockwiseExpansion {
                axis,
                scale_offsets,
                num_blocks_per_axis,
                block_scales_u8,
                ..
            }) = block_2d_to_lpbq(&dims, &blocks, &input)
            else {
                panic!("exactly factorable scales should retain LPBQ admission");
            };
            assert_eq!(axis, expected_axis);
            assert_eq!(num_blocks_per_axis, 3);
            assert_eq!(scale_offsets.len(), channels.len());
            assert_eq!(block_scales_u8.len(), 6);
            for ((expected, &(base, offset)), codes) in channels
                .iter()
                .zip(&scale_offsets)
                .zip(block_scales_u8.chunks_exact(3))
            {
                assert_eq!(offset, 0);
                for (&scale, &code) in expected.iter().zip(codes) {
                    assert!((1..=15).contains(&code));
                    assert_eq!(f64::from(base) * f64::from(code), f64::from(scale));
                }
            }
        }
    }

    #[test]
    fn lpbq_declines_block_scales_that_would_be_rounded() {
        assert!(block_2d_to_lpbq(&[1, 64], &[1, 32], &[(163.0 / 512.0, 0), (1.0, 0)]).is_none());
        assert!(block_2d_to_lpbq(&[1, 64], &[1, 32], &[(0.4, 0), (1.0, 0)]).is_none());
    }
}
