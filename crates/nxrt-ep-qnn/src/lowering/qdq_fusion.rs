//! EP-internal standard ONNX QDQ fusion built on `nxrt_ir::pattern`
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
//!    `Pattern::parse_native` rules so fixed-point tensors stay quantized without
//!    redundant FP32 round-trips.
//!    With scalar A16/W8 QDQ, an explicit rank-two RHS transpose can be folded
//!    into `MatMul` while keeping the signed INT8 weights as a runtime graph input.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use nxrt_ir::graph_rewrite::InitializerResolver;
use nxrt_ir::int16_quantization as q16;
use nxrt_ir::pattern::{
    BoundaryPolicy, Match, MatchBudget, MatchBudgetScope, MatchOptions, MatchSession, Pattern,
};
use nxrt_ir::quantized_matmul::{AffineMatMul, Codes};
use nxrt_ir::{
    Attribute, DataType, Graph, ModelFunctionKey, Node, NodeId, ValueId, as_static_shape,
};
use nxrt_optimizer::recognition::{capture_node, capture_value};

use crate::config::{HtpPrecision, QnnBackendKind};
use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_DATATYPE_FLOAT_16, QNN_DATATYPE_SFIXED_POINT_8, Qnn_DataType_t, Qnn_ScaleOffset_t,
};
use crate::lowering::{
    LoweredQnnOp, LoweredTensor, LoweredUnit, QnnParamSpec, f16_le_to_f32, normalize_axis,
    onnx_to_qnn_dtype, onnx_to_qnn_fixed_point_dtype, read_const_f32_vec, read_const_zp_i32_vec,
    read_initializer_bytes, require_static_dims, validate_lowered_unit,
};
use crate::runtime::QnnRuntime;
use crate::shared_context::{BwFloatBlockBitwidth, QuantEncoding};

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
            rhs = b_fp | Transpose(b_fp, perm=[1, 0])
            res = MatMul(a_fp, rhs)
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
    affine: Option<&AffineMatMul>,
    already_claimed: &HashSet<NodeId>,
) -> Option<MatchedWeightQdqMatMul> {
    // Fast path: reuse `nxrt_ir::quantized_matmul::AffineMatMul` for standard
    // opset 21 blocked INT4/UINT4/INT8 `DequantizeLinear [-> Transpose] -> MatMul`.
    if let Some(affine) = affine
        && matches!(affine.codes, Codes::Native { .. })
        && affine
            .removed
            .iter()
            .all(|id| !already_claimed.contains(id))
    {
        let dq_node_id = *affine.removed.last()?;
        let mut consumed = vec![matmul.id()];
        consumed.extend_from_slice(&affine.removed);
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

fn immutable_bytes<'a>(
    graph: &'a Graph,
    value: ValueId,
    resolver: Option<&'a dyn InitializerResolver>,
) -> Option<&'a [u8]> {
    if graph.is_constant_initializer(value) {
        read_initializer_bytes(graph, value, resolver)
    } else {
        None
    }
}

fn finite_fp16_affine_range(scale: f32, zero_point: i32, min: i32, max: i32) -> bool {
    let max_distance = (max - zero_point).max(zero_point - min);
    scale.is_finite()
        && scale > 0.0
        && f64::from(scale) * f64::from(max_distance) <= f64::from(half::f16::MAX.to_f32_const())
}

/// Read the graph-declared scalar A16 encoding without the legacy QDQ scale repair.
fn bw_float_block_boundary(
    graph: &Graph,
    node: &Node,
    float: ValueId,
    resolver: Option<&dyn InitializerResolver>,
) -> std::result::Result<LoweredTensor, &'static str> {
    let [Some(data), Some(scale), zero_point @ ..] = node.inputs() else {
        return Err("A16 Q/DQ requires data and a scale");
    };
    let zero_point = match zero_point {
        [] | [None] => None,
        [Some(zp)] => Some(*zp),
        _ => return Err("A16 Q/DQ has unexpected inputs"),
    };
    let [Some(out)] = node.outputs() else {
        return Err("A16 Q/DQ requires one output");
    };
    let (quant, quantizing) = match node.op_type.as_str() {
        "DequantizeLinear" if *out == float => (*data, false),
        "QuantizeLinear" if *data == float => (*out, true),
        _ => {
            return Err(
                "MatMul must be bounded by standard A16 DequantizeLinear and QuantizeLinear",
            );
        }
    };
    let dtype = graph
        .value(quant)
        .tensor_dtype()
        .ok_or("A16 tensor needs a known dtype")?;
    let (data_type, min, max) = match dtype {
        DataType::Int16 => (crate::ffi::QNN_DATATYPE_SFIXED_POINT_16, -32768, 32767),
        DataType::Uint16 => (crate::ffi::QNN_DATATYPE_UFIXED_POINT_16, 0, 65535),
        _ => return Err("MatMul Q/DQ boundaries must declare INT16 or UINT16"),
    };
    let opset = graph.effective_opset(node).unwrap_or(0);
    if !node.is_default_domain()
        || opset < 21
        || q16::validate_revision(node, opset, Some(0)).is_err()
        || !node
            .attributes
            .iter()
            .all(|(name, attr)| match (name.as_str(), attr) {
                ("axis" | "output_dtype", Attribute::Int(_))
                | ("block_size", Attribute::Int(0)) => true,
                ("saturate", Attribute::Int(1)) | ("precision", Attribute::Int(_)) => quantizing,
                _ => false,
            })
    {
        return Err("A16 Q/DQ must use standard per-tensor semantics with FP16 compute");
    }
    let output_dtype = q16::attribute_dtype(node, "output_dtype")
        .map_err(|_| "A16 Q/DQ has an invalid output_dtype")?;
    let expected_dtype = if quantizing { dtype } else { DataType::Float16 };
    if output_dtype.is_some_and(|dt| dt != expected_dtype)
        || q16::attribute_dtype(node, "precision")
            .map_err(|_| "A16 QuantizeLinear has an invalid precision")?
            .is_some_and(|dt| dt != DataType::Float16)
    {
        return Err(
            "A16 Q/DQ attributes must preserve the declared output dtype and FP16 precision",
        );
    }
    if graph.value(*scale).tensor_dtype() != Some(DataType::Float16)
        || graph
            .value(*scale)
            .tensor_shape()
            .is_none_or(|shape| !shape.is_empty())
    {
        return Err("A16 Q/DQ requires a scalar FP16 scale");
    }
    let Some(&[s0, s1]) = immutable_bytes(graph, *scale, resolver) else {
        return Err("A16 scale must be an immutable scalar initializer");
    };
    let scale = f16_le_to_f32([s0, s1]);
    let zero_point = if let Some(zp) = zero_point {
        if graph.value(zp).tensor_dtype() != Some(dtype)
            || graph
                .value(zp)
                .tensor_shape()
                .is_none_or(|shape| !shape.is_empty())
        {
            return Err("A16 zero point must be a scalar of the encoded dtype");
        }
        let Some(&[z0, z1]) = immutable_bytes(graph, zp, resolver) else {
            return Err("A16 zero point must be an immutable scalar initializer");
        };
        if dtype == DataType::Int16 {
            i32::from(i16::from_le_bytes([z0, z1]))
        } else {
            i32::from(u16::from_le_bytes([z0, z1]))
        }
    } else if quantizing && output_dtype != Some(dtype) {
        return Err("QuantizeLinear must explicitly declare A16 with a zero point or output_dtype");
    } else {
        0
    };
    if !finite_fp16_affine_range(scale, zero_point, min, max) {
        return Err("A16 encoding must have a positive scale and a finite FP16 range");
    }
    if !graph.value_shape_is_known(quant) || !graph.value_shape_is_known(float) {
        return Err("A16 Q/DQ needs known tensor shapes");
    }
    let dims = require_static_dims(QnnBackendKind::Htp, graph, quant)
        .map_err(|_| "A16 tensor needs static dimensions")?;
    if require_static_dims(QnnBackendKind::Htp, graph, float)
        .as_deref()
        .ok()
        != Some(dims.as_slice())
    {
        return Err("A16 Q/DQ must preserve the float tensor shape");
    }
    Ok(LoweredTensor::OnnxValue {
        value_id: quant,
        data_type,
        dims,
        quant: QuantEncoding::ScaleOffset {
            scale,
            offset: -zero_point,
        },
    })
}

#[derive(Clone, Copy)]
enum BwFloatBlockCodes<'a> {
    Int4(&'a [u8]),
    Int8,
}

impl BwFloatBlockCodes<'_> {
    fn bitwidth(self) -> BwFloatBlockBitwidth {
        match self {
            Self::Int4(_) => BwFloatBlockBitwidth::Int4,
            Self::Int8 => BwFloatBlockBitwidth::Int8,
        }
    }

    fn packed_len(self, count: usize) -> usize {
        match self {
            Self::Int4(_) => count.div_ceil(2),
            Self::Int8 => count,
        }
    }
}

fn build_bw_float_block_matmul(
    graph: &Graph,
    session: &MatchSession<'_>,
    matmul: NodeId,
    affine: &AffineMatMul,
    codes: BwFloatBlockCodes<'_>,
    resolver: Option<&dyn InitializerResolver>,
    already_claimed: &HashSet<NodeId>,
) -> std::result::Result<LoweredUnit, &'static str> {
    if affine.compute_dtype != DataType::Float16 {
        return Err("BW_FLOAT_BLOCK needs a graph-declared FP16 MatMul");
    }
    let act_dq = graph
        .value(affine.activation)
        .producer()
        .ok_or("BW_FLOAT_BLOCK needs a graph-declared A16 dequantize on the left input")?;
    let consumers = graph.consumers(affine.output);
    let [out_q] = consumers.as_slice() else {
        return Err("BW_FLOAT_BLOCK needs a sole QuantizeLinear consumer of the MatMul result");
    };
    let act_tensor =
        bw_float_block_boundary(graph, graph.node(act_dq), affine.activation, resolver)?;
    let out_node = graph.node(*out_q);
    let out_tensor = bw_float_block_boundary(graph, out_node, affine.output, resolver)?;
    let [Some(output)] = out_node.outputs() else {
        return Err("BW_FLOAT_BLOCK needs a sole quantized output");
    };
    let mut consumed_nodes = vec![matmul, act_dq, *out_q];
    consumed_nodes.extend_from_slice(&affine.removed);
    if consumed_nodes.iter().any(|id| {
        let node = graph.node(*id);
        already_claimed.contains(id)
            || !node.overload.is_empty()
            || node.has_runtime_artifact()
            || graph
                .model_functions
                .contains_key(&ModelFunctionKey::from_node(node))
    }) || session
        .first_escaping_use(&consumed_nodes, &[*output])
        .is_some()
    {
        return Err(
            "BW_FLOAT_BLOCK can only replace a closed, unclaimed region of built-in ONNX operators",
        );
    }

    let [leading @ .., m, k] = act_tensor.dims() else {
        return Err("BW_FLOAT_BLOCK activation must have rank at least two");
    };
    let [out_leading @ .., out_m, n] = out_tensor.dims() else {
        return Err("BW_FLOAT_BLOCK output must have rank at least two");
    };
    if leading != out_leading
        || m != out_m
        || *k as usize != affine.k
        || *n as usize != affine.n
        || act_tensor.dims().contains(&0)
        || !affine.k.is_multiple_of(affine.block)
    {
        return Err("BW_FLOAT_BLOCK needs matching, nonempty MatMul shapes and complete K blocks");
    }
    let batch = leading
        .iter()
        .try_fold(1u32, |acc, &dim| acc.checked_mul(dim))
        .ok_or("BW_FLOAT_BLOCK batch extent exceeds u32")?;
    if [*k, *n].into_iter().any(|width| {
        batch
            .checked_mul(*m)
            .and_then(|rows| rows.checked_mul(width))
            .and_then(|elements| elements.checked_mul(2))
            .is_none()
    }) {
        return Err("BW_FLOAT_BLOCK A16 buffers must fit in the QNN V1 byte count");
    }

    let numel = k
        .checked_mul(*n)
        .ok_or("BW_FLOAT_BLOCK weights exceed the QNN V1 byte count")? as usize;
    let packed = immutable_bytes(graph, affine.weight, resolver)
        .filter(|bytes| bytes.len() == codes.packed_len(numel))
        .ok_or(
            "BW_FLOAT_BLOCK needs an immutable initializer with all signed weight coefficients",
        )?;
    let weight = match codes {
        BwFloatBlockCodes::Int4(unpacked) if unpacked.len() == numel => unpacked,
        BwFloatBlockCodes::Int4(_) => {
            return Err("BW_FLOAT_BLOCK needs one sign-extended byte per INT4 coefficient");
        }
        BwFloatBlockCodes::Int8 => packed,
    };
    let blocks = affine.k / affine.block;
    let entries = affine.n * blocks;
    let (scales, remainder) = immutable_bytes(graph, affine.scale, resolver)
        .ok_or("BW_FLOAT_BLOCK needs immutable block scales")?
        .as_chunks::<2>();
    if scales.len() != entries || !remainder.is_empty() {
        return Err("BW_FLOAT_BLOCK needs one FP16 scale per declared weight block");
    }
    let zero_points = affine
        .zero_point
        .map(|id| {
            let packed = immutable_bytes(graph, id, resolver)
                .filter(|bytes| bytes.len() == codes.packed_len(entries))
                .ok_or("BW_FLOAT_BLOCK needs one immutable, weight-typed zero point per block")?;
            match codes {
                BwFloatBlockCodes::Int4(_) => {
                    unpack_4bit_weight_to_8bit_container(DataType::Int4, packed, entries)
                        .map(|(_, unpacked)| Cow::Owned(unpacked))
                        .ok_or("BW_FLOAT_BLOCK could not unpack the signed INT4 zero points")
                }
                BwFloatBlockCodes::Int8 => Ok(Cow::Borrowed(packed)),
            }
        })
        .transpose()?;
    let bitwidth = codes.bitwidth();
    let (min_code, max_code) = bitwidth.code_bounds();
    // The QNN weight is row-major [K, N], but its scale/offset table is [N, K / block].
    let mut scale_offsets = Vec::with_capacity(entries);
    for channel in 0..affine.n {
        for block in 0..blocks {
            let i = if affine.transposed {
                channel * blocks + block
            } else {
                block * affine.n + channel
            };
            let scale = f16_le_to_f32(scales[i]);
            let zp = zero_points
                .as_deref()
                .map_or(0, |bytes| i32::from(bytes[i] as i8));
            if !finite_fp16_affine_range(scale, zp, min_code, max_code) {
                return Err(
                    "BW_FLOAT_BLOCK weight scales must be positive with a finite FP16 range",
                );
            }
            scale_offsets.push((scale, (-zp) as f32));
        }
    }
    let weight = LoweredTensor::StaticConstant {
        name: format!("qnn_{}_signed_block_weight", matmul.0),
        data_type: QNN_DATATYPE_SFIXED_POINT_8,
        dims: vec![1, 1, *k, *n],
        quant: QuantEncoding::BwFloatBlock {
            bitwidth,
            block_size: [1, 1, affine.block as u32, 1],
            scale_offsets,
        },
        bytes: if affine.transposed {
            transpose_2d_u8(weight, affine.n, affine.k)
        } else {
            weight.to_vec()
        },
    };
    let internal = |suffix, dims| LoweredTensor::Internal {
        name: format!("qnn_{}_block_{suffix}", matmul.0),
        data_type: QNN_DATATYPE_FLOAT_16,
        dims,
        quant: QuantEncoding::None,
    };
    let act_fp16 = internal("a_fp16", act_tensor.dims().to_vec());
    let act_4d = internal("a_4d", vec![batch, 1, *m, *k]);
    let out_4d = internal("y_4d", vec![batch, 1, *m, *n]);
    let out_fp16 = internal("y_fp16", out_tensor.dims().to_vec());
    let unary = |suffix, qnn_op_type, input, output| LoweredQnnOp {
        name: format!("qnn_{}_block_{suffix}", matmul.0),
        qnn_op_type,
        params: vec![],
        inputs: vec![input],
        outputs: vec![output],
    };
    Ok(LoweredUnit {
        consumed_nodes,
        ops: vec![
            unary("Dequantize", "Dequantize", act_tensor, act_fp16.clone()),
            unary("ReshapeInput", "Reshape", act_fp16, act_4d.clone()),
            LoweredQnnOp {
                name: format!("qnn_{}_QdqMatMulBwFloatBlock", matmul.0),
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
                inputs: vec![act_4d, weight],
                outputs: vec![out_4d.clone()],
            },
            unary("ReshapeOutput", "Reshape", out_4d, out_fp16.clone()),
            unary("Quantize", "Quantize", out_fp16, out_tensor),
        ],
    })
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
    if !matmul.is_default_domain()
        || matmul.op_type != "MatMul"
        || !matmul.overload.is_empty()
        || matmul.has_runtime_artifact()
    {
        return None;
    }
    let backend = runtime.backend();
    let affine = AffineMatMul::recognize(graph, matmul, captured).ok();
    let bw_float_block_affine = affine.as_ref().filter(|a| {
        backend == QnnBackendKind::Htp
            && runtime.config().htp.precision == HtpPrecision::Float16
            && matches!(a.codes, Codes::Native { signed: true })
    });
    let try_bw_float_block = |codes: BwFloatBlockCodes<'_>| {
        let affine =
            bw_float_block_affine.filter(|a| u32::from(a.bits) == codes.bitwidth() as u32)?;
        match build_bw_float_block_matmul(
            graph,
            session,
            matmul.id(),
            affine,
            codes,
            resolver,
            already_claimed,
        ) {
            Ok(unit) => match validate_lowered_unit(runtime, graph, resolver, &unit) {
                Ok(()) => return Some(unit),
                Err(error) => {
                    tracing::trace!(node = %matmul.name, %error, "HTP rejected BW_FLOAT_BLOCK")
                }
            },
            Err(reason) => {
                tracing::trace!(node = %matmul.name, reason, "ineligible BW_FLOAT_BLOCK MatMul")
            }
        }
        None
    };
    if let Some(unit) = try_bw_float_block(BwFloatBlockCodes::Int8) {
        return Some(Ok(unit));
    }
    let matched =
        match_weight_qdq_matmul(graph, session, matmul, affine.as_ref(), already_claimed)?;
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
    let mut fallback_fc = None;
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
    {
        if bw_float_block_affine.is_some_and(|a| a.bits == BwFloatBlockBitwidth::Int4 as u8)
            && !matches!(
                fc_unit.ops[0].inputs[1].quant(),
                QuantEncoding::BlockwiseExpansion { .. }
            )
        {
            fallback_fc = Some(fc_unit);
        } else if validate_lowered_unit(runtime, graph, resolver, &fc_unit).is_ok() {
            return Some(Ok(fc_unit));
        }
    }

    // Signed INT4 retains exact LPBQ (MatMul or FullyConnected) ahead of the FP16 path.
    if let Some(unit) =
        try_bw_float_block(BwFloatBlockCodes::Int4(&final_weight_bytes)).or_else(|| {
            fallback_fc.filter(|unit| validate_lowered_unit(runtime, graph, resolver, unit).is_ok())
        })
    {
        return Some(Ok(unit));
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

fn has_immutable_scalar_qdq_params(
    graph: &Graph,
    node: &Node,
    resolver: Option<&dyn InitializerResolver>,
) -> bool {
    let [Some(_), Some(scale), zero_point @ ..] = node.inputs() else {
        return false;
    };
    let is_scalar_constant = |value| {
        graph.is_constant_initializer(value)
            && graph
                .value(value)
                .tensor_shape()
                .is_some_and(|s| s.is_empty())
    };
    let quantizing = node.op_type == "QuantizeLinear";
    is_scalar_constant(*scale)
        && zero_point.iter().flatten().copied().all(is_scalar_constant)
        && graph
            .effective_opset(node)
            .is_some_and(|opset| q16::validate_revision(node, opset, Some(0)).is_ok())
        && node
            .attributes
            .iter()
            .all(|(name, attr)| match (name.as_str(), attr) {
                ("axis" | "output_dtype", Attribute::Int(_))
                | ("block_size", Attribute::Int(0)) => true,
                ("precision", Attribute::Int(0)) | ("saturate", Attribute::Int(1)) => quantizing,
                _ => false,
            })
        && read_const_f32_vec(graph, *scale, resolver)
            .is_some_and(|scales| matches!(scales.as_slice(), [s] if s.is_normal() && *s > 0.0))
}

/// Collapse closed `DequantizeLinear -> Op -> QuantizeLinear` residual chains anchored at
/// the trailing `QuantizeLinear` using a shared [`MatchSession`].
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
        let a_dq = graph.node(a_dq_id);
        let b_dq = graph.node(b_dq_id);
        let a_q = capture_value(&matched, "a_q").ok()?;
        let b_q = capture_value(&matched, "b_q").ok()?;
        let out_q = capture_value(&matched, "out").ok()?;
        let rhs = capture_value(&matched, "rhs").ok()?;
        let transpose_rhs = capture_value(&matched, "b_fp").ok()? != rhs;
        let mut consumed = vec![res_id, q_node.id()];
        if transpose_rhs {
            let tr_id = graph.value(rhs).producer()?;
            if !graph.value(b_q).is_graph_input()
                || graph.is_initializer(b_q)
                || graph.value(b_q).dtype() != DataType::Int8
                || !q16::is_code(graph.value(a_q).dtype())
                || !q16::is_code(graph.value(out_q).dtype())
                || graph.node(tr_id).attributes.len() != 1
                || !graph.node(res_id).attributes.is_empty()
                || matched.nodes().iter().any(|id| {
                    graph
                        .model_functions
                        .contains_key(&ModelFunctionKey::from_node(graph.node(*id)))
                })
                || ![a_dq, b_dq, q_node]
                    .into_iter()
                    .all(|node| has_immutable_scalar_qdq_params(graph, node, resolver))
            {
                tracing::trace!(
                    ?res_id,
                    "transposed QDQ MatMul needs built-in scalar A16/W8 QDQ and a signed INT8 graph input without an initializer"
                );
                return None;
            }
            consumed.push(tr_id);
        }
        if consumed.iter().any(|id| already_claimed.contains(id))
            || session.first_escaping_use(&consumed, &[out_q]).is_some()
        {
            tracing::trace!(
                ?res_id,
                "QDQ MatMul core has an escaping use or was already claimed"
            );
            return None;
        }

        for dq_id in [a_dq_id, b_dq_id] {
            if !already_claimed.contains(&dq_id) && !consumed.contains(&dq_id) {
                consumed.push(dq_id);
                if session.first_escaping_use(&consumed, &[out_q]).is_some() {
                    consumed.pop();
                }
            }
        }
        // The W8 graph input stays visible even if its DQ is kept in another partition.
        // The same must be true of the A16 input when its DQ is kept.
        if transpose_rhs
            && !consumed.contains(&a_dq_id)
            && !graph.value(a_q).is_graph_input()
            && immutable_bytes(graph, a_q, resolver).is_none()
        {
            tracing::trace!(
                ?res_id,
                ?a_dq_id,
                "shared DQ would hide the A16 operand from the partition boundary"
            );
            return None;
        }

        let (a_dt, a_enc) = extract_qdq_encoding(backend, graph, a_dq, a_q, resolver).ok()?;
        let (b_dt, b_enc) = extract_qdq_encoding(backend, graph, b_dq, b_q, resolver).ok()?;
        let (o_dt, o_enc) = extract_qdq_encoding(backend, graph, q_node, out_q, resolver).ok()?;
        let a_dims = require_static_dims(backend, graph, a_q).ok()?;
        let b_dims = require_static_dims(backend, graph, b_q).ok()?;
        let o_dims = require_static_dims(backend, graph, out_q).ok()?;

        if transpose_rhs && b_dims.len() != 2 {
            tracing::trace!(
                ?res_id,
                ?b_dims,
                "transposed QDQ MatMul needs physical [N, K] weights"
            );
            return None;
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
                        value: transpose_rhs,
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
        match validate_lowered_unit(runtime, graph, resolver, &unit) {
            Ok(()) => return Some(Ok(unit)),
            Err(error) => tracing::trace!(?res_id, %error, "backend rejected full QDQ MatMul"),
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
    use crate::ffi::{
        QNN_DATATYPE_SFIXED_POINT_16, QNN_DATATYPE_UFIXED_POINT_16,
        QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK, QNN_TENSOR_TYPE_STATIC,
    };
    use crate::{
        OwnedQnnTensor, QnnConfig, QnnSharedContext, WeightId, compile_partition,
        lowering::lower_graph_candidates,
        mock::{mock_runtime, mock_runtime_reject_lpbq_matmul},
        partition_graph,
    };
    use nxrt_ir::{TensorData, WeightRef, static_shape};
    use std::sync::Arc;

    struct BqFixture {
        graph: Graph,
        matmul: NodeId,
        weight_dq: NodeId,
        x: ValueId,
        y: ValueId,
        float_y: ValueId,
        weight: ValueId,
        scale: ValueId,
        x_scale: ValueId,
    }

    const BQ_SCALES: [f32; 6] = [1.0, 0.125, 0.5, 163.0 / 512.0, 0.375, 0.75];
    const BQ_ZERO_POINTS: [i8; 6] = [-128, 7, -4, 127, -2, 9];
    const BQ_INT4_ZERO_POINTS: [i8; 6] = [-8, 7, -4, 6, -2, 3];

    fn init(
        graph: &mut Graph,
        name: &str,
        dt: DataType,
        dims: &[usize],
        bytes: Vec<u8>,
    ) -> ValueId {
        let value = graph.create_named_value(name, dt, static_shape(dims.iter().copied()));
        graph.set_initializer(
            value,
            WeightRef::Inline(Arc::new(TensorData::from_raw(dt, dims.to_vec(), bytes))),
        );
        value
    }

    fn half_bytes(scales: &[f32]) -> Vec<u8> {
        scales
            .iter()
            .flat_map(|&s| half::f16::from_f32_const(s).to_le_bytes())
            .collect()
    }

    struct RuntimeMatMulFixture {
        graph: Graph,
        a: ValueId,
        w: ValueId,
        y: ValueId,
        rhs: ValueId,
        w_dq: NodeId,
        quantize: NodeId,
    }

    fn runtime_qdq_matmul_fixture(perm: Option<&[i64]>) -> RuntimeMatMulFixture {
        let mut graph = Graph::new();
        graph.ensure_opset_import("", 29);
        let w_dims = if perm.is_some_and(|perm| perm != [0, 1]) {
            [4, 3]
        } else {
            [3, 4]
        };
        let a = graph.create_named_value("a", DataType::Int16, static_shape([2, 3]));
        let w = graph.create_named_value("w", DataType::Int8, static_shape(w_dims));
        let y = graph.create_named_value("y", DataType::Int16, static_shape([2, 4]));
        let [a_s, w_s, y_s] =
            [("a_s", 0.5f32), ("w_s", 0.25), ("y_s", 0.125)].map(|(name, scale)| {
                init(
                    &mut graph,
                    name,
                    DataType::Float32,
                    &[],
                    scale.to_le_bytes().to_vec(),
                )
            });
        let zp = init(&mut graph, "zp", DataType::Int16, &[], vec![0, 0]);
        let a_fp = graph.create_named_value("a_fp", DataType::Float32, static_shape([2, 3]));
        let w_fp = graph.create_named_value("w_fp", DataType::Float32, static_shape(w_dims));
        graph.insert_node(Node::new(
            NodeId(0),
            "DequantizeLinear",
            vec![Some(a), Some(a_s), Some(zp)],
            vec![a_fp],
        ));
        let w_dq = graph.insert_node(Node::new(
            NodeId(0),
            "DequantizeLinear",
            vec![Some(w), Some(w_s)],
            vec![w_fp],
        ));
        let rhs = if let Some(perm) = perm {
            let rhs = graph.create_named_value("w_t", DataType::Float32, static_shape([3, 4]));
            let mut tr = Node::new(NodeId(0), "Transpose", vec![Some(w_fp)], vec![rhs]);
            if !perm.is_empty() {
                tr.attributes
                    .insert("perm".into(), Attribute::Ints(perm.to_vec()));
            }
            graph.insert_node(tr);
            rhs
        } else {
            w_fp
        };
        let y_fp = graph.create_named_value("y_fp", DataType::Float32, static_shape([2, 4]));
        graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(a_fp), Some(rhs)],
            vec![y_fp],
        ));
        let quantize = graph.insert_node(Node::new(
            NodeId(0),
            "QuantizeLinear",
            vec![Some(y_fp), Some(y_s), Some(zp)],
            vec![y],
        ));
        graph.set_inputs(vec![a, w]);
        graph.set_outputs(vec![y]);
        graph.validate().unwrap();
        RuntimeMatMulFixture {
            graph,
            a,
            w,
            y,
            rhs,
            w_dq,
            quantize,
        }
    }

    fn is_fused_runtime_matmul(runtime: &QnnRuntime, graph: &Graph, quantize: NodeId) -> bool {
        lower_graph_candidates(runtime, graph, None)
            .get(&quantize)
            .and_then(|candidate| candidate.as_ref().ok())
            .is_some_and(|unit| matches!(unit.ops.as_slice(), [op] if op.qnn_op_type == "MatMul"))
    }

    #[test]
    fn runtime_qdq_matmul_preserves_physical_rhs_in_both_layouts() {
        for perm in [None, Some(&[1, 0][..])] {
            let f = runtime_qdq_matmul_fixture(perm);
            let (runtime, telemetry) = mock_runtime(QnnConfig::htp(), false, false, false);
            let shared = QnnSharedContext::new(runtime).unwrap();
            let partitions = partition_graph(&shared, &f.graph, None, false).unwrap();
            let [partition] = partitions.as_slice() else {
                panic!("expected one full-QDQ partition, got {partitions:?}");
            };
            assert_eq!(partition.input_values, [f.a, f.w]);
            assert_eq!(partition.output_values, [f.y]);
            let [unit] = partition.units.as_slice() else {
                panic!("expected one full-QDQ unit, got {:?}", partition.units);
            };
            assert_eq!(
                unit.consumed_nodes.iter().copied().collect::<HashSet<_>>(),
                f.graph.nodes().keys().collect::<HashSet<_>>()
            );
            let [op] = unit.ops.as_slice() else {
                panic!("expected only MatMul, got {:?}", unit.ops);
            };
            let w_dims = if perm.is_some() {
                vec![4, 3]
            } else {
                vec![3, 4]
            };
            assert_eq!(op.qnn_op_type, "MatMul");
            assert!(op.params.contains(&QnnParamSpec::ScalarBool {
                name: "transpose_in1",
                value: perm.is_some(),
            }));
            assert_eq!(
                op.inputs[1],
                LoweredTensor::OnnxValue {
                    value_id: f.w,
                    data_type: QNN_DATATYPE_SFIXED_POINT_8,
                    dims: w_dims.clone(),
                    quant: QuantEncoding::ScaleOffset {
                        scale: 0.25,
                        offset: 0
                    },
                }
            );

            let kernel =
                compile_partition(&shared, &f.graph, None, partition, "runtime_matmul".into())
                    .unwrap();
            let [a, w] = kernel.input_specs() else {
                panic!("activation and live weights must both be registered as inputs");
            };
            assert_eq!(a.data_type, QNN_DATATYPE_SFIXED_POINT_16);
            assert_eq!(w.onnx_name, "w");
            assert_eq!(w.data_type, QNN_DATATYPE_SFIXED_POINT_8);
            assert_eq!(w.dims, w_dims);
            assert_eq!(w.byte_len, 12);
            let telemetry = telemetry.lock().unwrap();
            assert_eq!(telemetry.ops_validated, 1);
            assert_eq!(telemetry.ops_added, ["MatMul"]);
            assert_eq!(telemetry.context_tensors_created, 0);
        }
    }

    #[test]
    fn runtime_qdq_matmul_declines_unsupported_transpose() {
        let (runtime, _) = mock_runtime(QnnConfig::htp(), false, false, false);
        for perm in [&[0, 1][..], &[]] {
            let f = runtime_qdq_matmul_fixture(Some(perm));
            assert!(
                !is_fused_runtime_matmul(&runtime, &f.graph, f.quantize),
                "only an explicit [1, 0] permutation can be absorbed, got {perm:?}"
            );
        }

        let mut f = runtime_qdq_matmul_fixture(Some(&[1, 0]));
        let (rejecting, _) = mock_runtime(QnnConfig::htp(), true, false, false);
        assert!(!is_fused_runtime_matmul(&rejecting, &f.graph, f.quantize));

        let scale = init(
            &mut f.graph,
            "channel_scales",
            DataType::Float32,
            &[4],
            [0.25f32, 0.5, 0.75, 1.0]
                .into_iter()
                .flat_map(f32::to_le_bytes)
                .collect(),
        );
        f.graph.replace_input(f.w_dq, 1, Some(scale)).unwrap();
        f.graph
            .node_mut(f.w_dq)
            .attributes_mut()
            .insert("axis".into(), Attribute::Int(0));
        assert!(!is_fused_runtime_matmul(&runtime, &f.graph, f.quantize));

        let mut f = runtime_qdq_matmul_fixture(Some(&[1, 0]));
        f.graph.value_mut(f.w).set_dtype(DataType::Int4);
        assert!(!is_fused_runtime_matmul(&runtime, &f.graph, f.quantize));
    }

    #[test]
    fn runtime_qdq_matmul_respects_transpose_and_dequantize_uses() {
        let f = runtime_qdq_matmul_fixture(Some(&[1, 0]));
        let (runtime, _) = mock_runtime(QnnConfig::htp(), false, false, false);
        let mut graph = f.graph.clone();
        graph.set_outputs(vec![f.y, f.rhs]);
        assert!(!is_fused_runtime_matmul(&runtime, &graph, f.quantize));

        let mut graph = f.graph.clone();
        let cond = graph.create_named_value("cond", DataType::Bool, static_shape([]));
        let escaped = graph.create_named_value("escaped", DataType::Float32, static_shape([3, 4]));
        let mut body = Graph::new();
        let capture = body.create_named_value("w_t", DataType::Float32, static_shape([3, 4]));
        let result = body.create_named_value("result", DataType::Float32, static_shape([3, 4]));
        body.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(capture)],
            vec![result],
        ));
        body.set_outputs(vec![result]);
        let branch = graph.insert_node(Node::new(NodeId(0), "If", vec![Some(cond)], vec![escaped]));
        graph.set_subgraph(branch, "then_branch", body.clone());
        graph.set_subgraph(branch, "else_branch", body);
        graph.set_inputs(vec![f.a, f.w, cond]);
        graph.set_outputs(vec![f.y, escaped]);
        let region: Vec<_> = f.graph.nodes().keys().collect();
        let session = MatchSession::new(&graph).expect("prepare the indexed If branches");
        assert_eq!(
            session.first_escaping_use(&region, &[f.y]),
            Some((
                f.rhs,
                nxrt_ir::pattern::EscapingUse::LexicalCapture { owner: branch }
            )),
            "the transpose result must escape to the If through a lexical capture"
        );
        assert!(!is_fused_runtime_matmul(&runtime, &graph, f.quantize));

        let mut graph = f.graph.clone();
        let w_fp = graph.node(f.w_dq).outputs()[0].unwrap();
        graph.set_outputs(vec![f.y, w_fp]);
        let units = lower_graph_candidates(&runtime, &graph, None);
        let unit = units[&f.quantize].as_ref().unwrap();
        assert_eq!(unit.ops[0].qnn_op_type, "MatMul");
        assert!(!unit.consumed_nodes.contains(&f.w_dq));
        assert_eq!(
            units[&f.w_dq].as_ref().unwrap().ops[0].qnn_op_type,
            "Dequantize"
        );
    }

    fn bq_fixture(transposed: bool, k: usize, compute_dtype: DataType) -> BqFixture {
        bq_fixture_with_weights(transposed, k, compute_dtype, DataType::Int8, &[2, 3, 2])
    }

    fn bq_fixture_with_weights(
        transposed: bool,
        k: usize,
        compute_dtype: DataType,
        weight_dtype: DataType,
        activation_prefix: &[usize],
    ) -> BqFixture {
        let mut graph = Graph::new();
        graph.ensure_opset_import("", 29);
        let packed = |codes: Vec<u8>| {
            if matches!(weight_dtype, DataType::Int4 | DataType::Uint4) {
                codes
                    .chunks(2)
                    .map(|p| (p[0] & 15) | (p.get(1).copied().unwrap_or(0) << 4))
                    .collect()
            } else {
                codes
            }
        };
        let float_bytes = |scales: &[f32]| {
            if compute_dtype == DataType::Float16 {
                half_bytes(scales)
            } else {
                scales.iter().flat_map(|s| s.to_le_bytes()).collect()
            }
        };
        let n = 3;
        let act_shape = static_shape(activation_prefix.iter().copied().chain([k]));
        let out_shape = static_shape(activation_prefix.iter().copied().chain([n]));
        let x = graph.create_named_value("x", DataType::Uint16, act_shape.clone());
        let x_scale = init(
            &mut graph,
            "x_s",
            compute_dtype,
            &[],
            float_bytes(&[0.03125]),
        );
        let x_zp = init(
            &mut graph,
            "x_zp",
            DataType::Uint16,
            &[],
            32761u16.to_le_bytes().to_vec(),
        );
        let a = graph.create_named_value("a", compute_dtype, act_shape);
        graph.insert_node(Node::new(
            NodeId(0),
            "DequantizeLinear",
            vec![Some(x), Some(x_scale), Some(x_zp)],
            vec![a],
        ));

        let weight_dims = if transposed { [n, k] } else { [k, n] };
        let block_dims = if transposed { [n, 2] } else { [2, n] };
        let weight_bytes = (0..k * n)
            .map(|i| {
                let i = if transposed { (i % k) * n + i / k } else { i };
                if weight_dtype == DataType::Int8 {
                    (128 + i) as u8
                } else {
                    ((i % 16) as i8 - 8) as u8
                }
            })
            .collect();
        let weight = init(
            &mut graph,
            "w",
            weight_dtype,
            &weight_dims,
            packed(weight_bytes),
        );
        let block_indices = (0..6).map(|i| if transposed { (i % 2) * n + i / 2 } else { i });
        let scales: Vec<_> = block_indices.clone().map(|i| BQ_SCALES[i]).collect();
        let zeros = block_indices
            .map(|i| {
                if weight_dtype == DataType::Int8 {
                    BQ_ZERO_POINTS[i] as u8
                } else {
                    BQ_INT4_ZERO_POINTS[i] as u8
                }
            })
            .collect();
        let scale = init(
            &mut graph,
            "w_s",
            compute_dtype,
            &block_dims,
            float_bytes(&scales),
        );
        let zp = init(&mut graph, "w_zp", weight_dtype, &block_dims, packed(zeros));
        let w = graph.create_named_value("w_fp", compute_dtype, static_shape(weight_dims));
        let mut dq = Node::new(
            NodeId(0),
            "DequantizeLinear",
            vec![Some(weight), Some(scale), Some(zp)],
            vec![w],
        );
        dq.attributes.insert(
            "axis".into(),
            Attribute::Int(if transposed { -1 } else { -2 }),
        );
        dq.attributes
            .insert("block_size".into(), Attribute::Int(32));
        let weight_dq = graph.insert_node(dq);
        let rhs = if transposed {
            let rhs = graph.create_named_value("w_t", compute_dtype, static_shape([k, n]));
            let mut tr = Node::new(NodeId(0), "Transpose", vec![Some(w)], vec![rhs]);
            tr.attributes
                .insert("perm".into(), Attribute::Ints(vec![1, 0]));
            graph.insert_node(tr);
            rhs
        } else {
            w
        };
        let float_y = graph.create_named_value("y_fp", compute_dtype, out_shape.clone());
        let matmul = graph.insert_node(Node::new(
            NodeId(0),
            "MatMul",
            vec![Some(a), Some(rhs)],
            vec![float_y],
        ));
        let y_scale = init(
            &mut graph,
            "y_s",
            compute_dtype,
            &[],
            float_bytes(&[0.015625]),
        );
        let y_zp = init(
            &mut graph,
            "y_zp",
            DataType::Uint16,
            &[],
            32770u16.to_le_bytes().to_vec(),
        );
        let y = graph.create_named_value("y", DataType::Uint16, out_shape);
        graph.insert_node(Node::new(
            NodeId(0),
            "QuantizeLinear",
            vec![Some(float_y), Some(y_scale), Some(y_zp)],
            vec![y],
        ));
        graph.set_inputs(vec![x]);
        graph.set_outputs(vec![y]);
        graph.validate().unwrap();
        BqFixture {
            graph,
            matmul,
            weight_dq,
            x,
            y,
            float_y,
            weight,
            scale,
            x_scale,
        }
    }

    fn bq_config() -> QnnConfig {
        QnnConfig::htp().with_htp(|h| h.precision = HtpPrecision::Float16)
    }

    fn bq_weight(unit: &LoweredUnit) -> Option<&LoweredTensor> {
        unit.ops
            .iter()
            .flat_map(|op| &op.inputs)
            .find(|tensor| matches!(tensor.quant(), QuantEncoding::BwFloatBlock { .. }))
    }

    #[test]
    fn bw_float_block_preserves_nonfactorable_affines_and_weights_in_both_layouts() {
        for transposed in [false, true] {
            let fixture = bq_fixture(transposed, 64, DataType::Float16);
            let (runtime, telemetry) = mock_runtime(bq_config(), false, false, false);
            let units = lower_graph_candidates(&runtime, &fixture.graph, None);
            let unit = units[&fixture.matmul].as_ref().unwrap();
            assert_eq!(unit.consumed_nodes.len(), if transposed { 5 } else { 4 });
            let [dq, reshape_in, matmul, reshape_out, q] = unit.ops.as_slice() else {
                panic!("expected the validated BW_FLOAT_BLOCK pipeline, got {unit:?}");
            };
            assert_eq!(
                [
                    dq.qnn_op_type,
                    reshape_in.qnn_op_type,
                    matmul.qnn_op_type,
                    reshape_out.qnn_op_type,
                    q.qnn_op_type
                ],
                ["Dequantize", "Reshape", "MatMul", "Reshape", "Quantize"]
            );
            assert_eq!(telemetry.lock().unwrap().ops_validated, 5);
            assert_eq!(
                dq.inputs[0],
                LoweredTensor::OnnxValue {
                    value_id: fixture.x,
                    data_type: QNN_DATATYPE_UFIXED_POINT_16,
                    dims: vec![2, 3, 2, 64],
                    quant: QuantEncoding::ScaleOffset {
                        scale: 0.03125,
                        offset: -32761
                    },
                }
            );
            assert_eq!(
                q.outputs[0],
                LoweredTensor::OnnxValue {
                    value_id: fixture.y,
                    data_type: QNN_DATATYPE_UFIXED_POINT_16,
                    dims: vec![2, 3, 2, 3],
                    quant: QuantEncoding::ScaleOffset {
                        scale: 0.015625,
                        offset: -32770
                    },
                }
            );
            assert_eq!(matmul.inputs[0].dims(), [6, 1, 2, 64]);
            assert_eq!(matmul.inputs[0].data_type(), QNN_DATATYPE_FLOAT_16);
            assert_eq!(matmul.outputs[0].dims(), [6, 1, 2, 3]);
            assert_eq!(matmul.outputs[0].data_type(), QNN_DATATYPE_FLOAT_16);
            let Some(LoweredTensor::StaticConstant {
                data_type,
                dims,
                quant:
                    QuantEncoding::BwFloatBlock {
                        bitwidth: BwFloatBlockBitwidth::Int8,
                        block_size,
                        scale_offsets,
                    },
                bytes,
                ..
            }) = bq_weight(unit)
            else {
                panic!("expected a signed BQ MatMul weight");
            };
            assert_eq!(*data_type, QNN_DATATYPE_SFIXED_POINT_8);
            assert_eq!(dims, &[1, 1, 64, 3]);
            assert_eq!(block_size, &[1, 1, 32, 1]);
            assert_eq!(bytes, &(128u8..=255).chain(0..64).collect::<Vec<_>>());
            assert_eq!(
                scale_offsets,
                &[
                    (1.0, 128.0),
                    (163.0 / 512.0, -127.0),
                    (0.125, -7.0),
                    (0.375, 2.0),
                    (0.5, 4.0),
                    (0.75, -9.0),
                ]
            );
        }
    }

    #[test]
    fn bw_float_block_int4_preserves_signed_codes_and_affines_in_both_layouts() {
        for (transposed, prefix) in [(false, &[2][..]), (true, &[2, 3, 2][..])] {
            let fixture =
                bq_fixture_with_weights(transposed, 64, DataType::Float16, DataType::Int4, prefix);
            let (runtime, _) = mock_runtime(bq_config(), false, false, false);
            let units = lower_graph_candidates(&runtime, &fixture.graph, None);
            let unit = units[&fixture.matmul].as_ref().unwrap();
            let Some(LoweredTensor::StaticConstant {
                data_type,
                dims,
                quant:
                    QuantEncoding::BwFloatBlock {
                        bitwidth: BwFloatBlockBitwidth::Int4,
                        block_size,
                        scale_offsets,
                    },
                bytes,
                ..
            }) = bq_weight(unit)
            else {
                panic!("expected signed INT4 BW_FLOAT_BLOCK: {unit:?}");
            };
            assert_eq!(*data_type, QNN_DATATYPE_SFIXED_POINT_8);
            assert_eq!(dims, &[1, 1, 64, 3]);
            assert_eq!(block_size, &[1, 1, 32, 1]);
            assert_eq!(
                bytes,
                &(-8i8..=7)
                    .cycle()
                    .take(192)
                    .map(|c| c as u8)
                    .collect::<Vec<_>>()
            );
            assert_eq!(
                scale_offsets,
                &[
                    (1.0, 8.0),
                    (163.0 / 512.0, -6.0),
                    (0.125, -7.0),
                    (0.375, 2.0),
                    (0.5, 4.0),
                    (0.75, -3.0),
                ]
            );
        }
    }

    #[test]
    fn bw_float_block_int4_keeps_validated_exact_lpbq_first() {
        for (prefix, reject_matmul, expected_op) in [
            (&[2, 3, 2][..], false, Some("MatMul")),
            (&[2, 3, 2][..], true, None),
            (&[2][..], true, Some("FullyConnected")),
        ] {
            let mut fixture =
                bq_fixture_with_weights(false, 64, DataType::Float16, DataType::Int4, prefix);
            fixture.graph.set_initializer(
                fixture.scale,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float16,
                    vec![2, 3],
                    half_bytes(&[0.125, 0.25, 0.5, 0.375, 0.75, 1.5]),
                ))),
            );
            let zp = fixture.graph.node(fixture.weight_dq).inputs()[2].unwrap();
            fixture.graph.set_initializer(
                zp,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Int4,
                    vec![2, 3],
                    vec![0; 3],
                ))),
            );
            let runtime = if reject_matmul {
                mock_runtime_reject_lpbq_matmul(bq_config())
            } else {
                mock_runtime(bq_config(), false, false, false).0
            };
            let units = lower_graph_candidates(&runtime, &fixture.graph, None);
            let unit = units[&fixture.matmul].as_ref().unwrap();
            if let Some(expected_op) = expected_op {
                assert_eq!(unit.ops[0].qnn_op_type, expected_op);
                assert!(matches!(
                    unit.ops[0].inputs[1].quant(),
                    QuantEncoding::BlockwiseExpansion { .. }
                ));
            } else {
                assert!(
                    bq_weight(unit).is_some(),
                    "LPBQ rejection must try BW_FLOAT_BLOCK: {unit:?}"
                );
            }
        }
    }

    #[test]
    fn bw_float_block_rejects_nonexact_or_escaping_onnx_regions() {
        let fixture = bq_fixture(false, 64, DataType::Float16);
        let (runtime, _) = mock_runtime(bq_config(), false, false, false);
        let is_bq = |graph: &Graph| {
            lower_graph_candidates(&runtime, graph, None)
                .get(&fixture.matmul)
                .and_then(|candidate| candidate.as_ref().ok())
                .and_then(bq_weight)
                .is_some()
        };
        for invalid in [0.0, -0.5, f32::NAN, f32::INFINITY] {
            let mut graph = fixture.graph.clone();
            let mut scales = BQ_SCALES;
            scales[3] = invalid;
            graph.set_initializer(
                fixture.scale,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float16,
                    vec![2, 3],
                    half_bytes(&scales),
                ))),
            );
            assert!(
                !is_bq(&graph),
                "invalid scale {invalid} must not be repaired for BQ"
            );
        }
        let mut graph = fixture.graph.clone();
        graph.set_inputs(vec![fixture.x, fixture.weight, fixture.scale]);
        assert!(
            !is_bq(&graph),
            "overridable defaults are not static weights"
        );

        let mut graph = fixture.graph.clone();
        graph
            .node_mut(fixture.weight_dq)
            .attributes_mut()
            .insert("axis".into(), Attribute::Int(1));
        assert!(!is_bq(&graph), "must block along K");
        assert!(
            !is_bq(&bq_fixture(false, 63, DataType::Float16).graph),
            "must not pad an incomplete K block"
        );
        assert!(
            !is_bq(&bq_fixture(false, 64, DataType::Float32).graph),
            "must not replace a declared FP32 MatMul"
        );

        let mut graph = fixture.graph.clone();
        graph.set_outputs(vec![fixture.y, fixture.float_y]);
        assert!(!is_bq(&graph), "must not hide the visible float result");

        let mut graph = fixture.graph.clone();
        let cond = graph.create_named_value("cond", DataType::Bool, static_shape([]));
        let escaped =
            graph.create_named_value("escaped", DataType::Float16, static_shape([2, 3, 2, 3]));
        let mut body = Graph::new();
        let capture =
            body.create_named_value("y_fp", DataType::Float16, static_shape([2, 3, 2, 3]));
        let branch_y = body.create_named_value("y", DataType::Float16, static_shape([2, 3, 2, 3]));
        body.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(capture)],
            vec![branch_y],
        ));
        body.set_outputs(vec![branch_y]);
        let mut branch = Node::new(NodeId(0), "If", vec![Some(cond)], vec![escaped]);
        branch.attributes.insert(
            "then_branch".into(),
            Attribute::Graph(Box::new(body.clone())),
        );
        branch
            .attributes
            .insert("else_branch".into(), Attribute::Graph(Box::new(body)));
        graph.insert_node(branch);
        graph.set_inputs(vec![fixture.x, cond]);
        graph.set_outputs(vec![fixture.y, escaped]);
        assert!(
            MatchSession::new(&graph).is_ok(),
            "capture must be visible to the shared matcher"
        );
        assert!(
            !is_bq(&graph),
            "must not hide a lexically captured float result"
        );

        let mut graph = fixture.graph.clone();
        graph.set_initializer(
            fixture.x_scale,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Float16,
                vec![],
                half_bytes(&[4.0]),
            ))),
        );
        assert!(
            !is_bq(&graph),
            "A16 dequantization must cover its entire code range in FP16"
        );
    }

    #[test]
    fn bw_float_block_declines_model_local_quantize() {
        let mut fixture = bq_fixture(false, 64, DataType::Float16);
        let function = nxrt_ir::ModelFunction {
            declaration: nxrt_ir::onnx::FunctionProto {
                domain: "ai.onnx".into(),
                name: "QuantizeLinear".into(),
                ..Default::default()
            },
            body: Graph::new(),
        };
        fixture
            .graph
            .model_functions
            .insert(function.key(), function);
        let (runtime, _) = mock_runtime(bq_config(), false, false, false);
        let units = lower_graph_candidates(&runtime, &fixture.graph, None);
        let unit = units[&fixture.matmul].as_ref().unwrap();
        assert!(
            bq_weight(unit).is_none(),
            "BW_FLOAT_BLOCK must not replace a retained QuantizeLinear function call"
        );
    }

    #[test]
    fn bw_float_block_is_opt_in_and_requires_live_validation() {
        let fixture = bq_fixture(false, 64, DataType::Float16);
        let int4 =
            bq_fixture_with_weights(false, 64, DataType::Float16, DataType::Int4, &[2, 3, 2]);
        for (config, reject_direct, expected_ops) in [
            (QnnConfig::htp(), false, &["MatMul"][..]),
            (
                QnnConfig::htp().with_htp(|h| h.precision = HtpPrecision::PreserveFloat32),
                false,
                &["MatMul"],
            ),
            (
                QnnConfig::gpu().with_htp(|h| h.precision = HtpPrecision::Float16),
                false,
                &["MatMul"],
            ),
            (bq_config(), true, &["Dequantize", "MatMul"]),
        ] {
            let (runtime, _) = mock_runtime(config, reject_direct, false, false);
            for fixture in [&fixture, &int4] {
                let units = lower_graph_candidates(&runtime, &fixture.graph, None);
                let unit = units[&fixture.matmul].as_ref().unwrap();
                assert!(bq_weight(unit).is_none());
                assert_eq!(
                    unit.ops.iter().map(|op| op.qnn_op_type).collect::<Vec<_>>(),
                    expected_ops
                );
            }
        }
        let uint4 =
            bq_fixture_with_weights(false, 64, DataType::Float16, DataType::Uint4, &[2, 3, 2]);
        let (runtime, _) = mock_runtime(bq_config(), false, false, false);
        let units = lower_graph_candidates(&runtime, &uint4.graph, None);
        let unit = units[&uint4.matmul].as_ref().unwrap();
        assert!(
            bq_weight(unit).is_none(),
            "must not redefine UINT4 codes as signed INT4"
        );
    }

    #[test]
    fn bw_float_block_owned_descriptor_and_weight_id_cover_the_affine_table() {
        let dims = [1, 1, 64, 2];
        let block_size = [1, 1, 32, 1];
        let affines = [(1.0, -5.0), (0.375, 8.0), (0.25, 0.0), (0.75, -7.0)];
        let codes = [0xf8; 128];
        let data_type = QNN_DATATYPE_SFIXED_POINT_8;
        let quant = QuantEncoding::BwFloatBlock {
            bitwidth: BwFloatBlockBitwidth::Int8,
            block_size,
            scale_offsets: affines.to_vec(),
        };
        let int4_quant = QuantEncoding::BwFloatBlock {
            bitwidth: BwFloatBlockBitwidth::Int4,
            block_size,
            scale_offsets: affines.to_vec(),
        };
        let id = WeightId::compute(data_type, &dims, &quant, &codes);
        assert_ne!(id, WeightId::compute(data_type, &dims, &int4_quant, &codes));
        for scale_offsets in [
            vec![affines[1], affines[0], affines[2], affines[3]],
            vec![(1.0, -4.0), affines[1], affines[2], affines[3]],
            vec![(0.5, -5.0), affines[1], affines[2], affines[3]],
        ] {
            assert_ne!(
                id,
                WeightId::compute(
                    data_type,
                    &dims,
                    &QuantEncoding::BwFloatBlock {
                        bitwidth: BwFloatBlockBitwidth::Int8,
                        block_size,
                        scale_offsets
                    },
                    &codes
                )
            );
        }
        assert!(
            OwnedQnnTensor::new(
                0,
                "w",
                QNN_TENSOR_TYPE_STATIC,
                data_type,
                &[1, 1, 32, 4],
                &quant,
                Some(&codes)
            )
            .is_ok()
        );
        assert!(
            OwnedQnnTensor::new(
                0,
                "w",
                QNN_TENSOR_TYPE_STATIC,
                data_type,
                &[1, 1, 63, 2],
                &quant,
                Some(&codes)
            )
            .is_err()
        );
        assert!(
            OwnedQnnTensor::new(
                0,
                "w",
                QNN_TENSOR_TYPE_STATIC,
                data_type,
                &dims,
                &quant,
                Some(&codes[1..])
            )
            .is_err()
        );
        let not_sign_extended = [0x08; 128];
        assert!(
            OwnedQnnTensor::new(
                0,
                "w",
                QNN_TENSOR_TYPE_STATIC,
                data_type,
                &dims,
                &int4_quant,
                Some(&not_sign_extended),
            )
            .is_err()
        );
        for (bitwidth, quant) in [(8, quant), (4, int4_quant)] {
            let mut owned = OwnedQnnTensor::new(
                0,
                "w",
                QNN_TENSOR_TYPE_STATIC,
                data_type,
                &dims,
                &quant,
                Some(&codes),
            )
            .unwrap();
            let raw = owned.to_raw_tensor();
            // SAFETY: this V1 descriptor and its pointed-to arrays are backed by `owned`.
            let params = unsafe { raw.__bindgen_anon_1.v1.quantizeParams };
            assert_eq!(
                params.quantizationEncoding,
                QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK
            );
            let q = unsafe { params.__bindgen_anon_1.bwFloatBlockEncoding };
            assert_eq!(q.bitwidth, bitwidth);
            assert_eq!(
                unsafe { std::slice::from_raw_parts(q.blockSize, 4) },
                block_size
            );
            let entries = unsafe { std::slice::from_raw_parts(q.floatScaleOffset, affines.len()) };
            for (entry, (scale, offset)) in entries.iter().zip(affines) {
                assert_eq!(entry.scale.to_bits(), scale.to_bits());
                assert_eq!(entry.offset.to_bits(), offset.to_bits());
            }
        }
    }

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
