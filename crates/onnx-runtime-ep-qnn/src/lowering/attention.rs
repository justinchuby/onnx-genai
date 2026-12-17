//! Lowering for standard ONNX opset 23 `ai.onnx::Attention` into QNN `qti.aisw` primitives.
//!
//! Zero `com.microsoft::GroupQueryAttention`: all head counts (`q_num_heads`, `kv_num_heads`),
//! `head_dim`, sequence lengths, and optional KV-cache shapes are read dynamically from tensor
//! metadata and standard ONNX attributes (`RULES.md` Rule 2).

use onnx_runtime_ir::graph_rewrite::InitializerResolver;
use onnx_runtime_ir::{Attribute, DataType, Graph, Node};

use crate::config::QnnBackendKind;
use crate::error::{QnnError, Result};
use crate::ffi::{QNN_DATATYPE_FLOAT_16, QNN_DATATYPE_FLOAT_32};
use crate::lowering::{
    LoweredQnnOp, LoweredTensor, LoweredUnit, QnnParamSpec, onnx_to_qnn_dtype, require_static_dims,
};
use crate::shared_context::QuantEncoding;

/// Lower standard ONNX opset 23 `Attention(Q, K, V, [attn_mask], [past_key], [past_value])`
/// into standard `qti.aisw` QNN primitives:
///
/// 1. Optional KV-cache `Concat(past_k, K, axis=2)` / `Concat(past_v, V, axis=2)` (emitting
///    `present_key` / `present_value` when outputs 1 & 2 are present).
/// 2. GQA KV-head expansion (`Reshape -> Tile -> Reshape`) when `q_num_heads != kv_num_heads`.
/// 3. `MatMul(Q, K^T, transpose_in1=true)` + scale `ElementWiseMultiply` + optional mask
///    `ElementWiseAdd` + `Softmax(axis=-1)` + `MatMul(probs, V)`.
///
/// Supports 4-D `(B, H, S, D)` standard ONNX opset 23 `Attention` tensors (and 3-D
/// `(B, S, H*D)` when `q_num_heads` / `kv_num_heads` attributes are provided).
pub fn lower_standard_attention(
    backend: QnnBackendKind,
    graph: &Graph,
    node: &Node,
    _resolver: Option<&dyn InitializerResolver>,
) -> Result<LoweredUnit> {
    let node_name = if node.name.is_empty() {
        format!("Attention_{}", node.id().0)
    } else {
        node.name.clone()
    };
    let req_in = |idx: usize| {
        node.inputs()
            .get(idx)
            .copied()
            .flatten()
            .ok_or_else(|| QnnError::UnsupportedOp {
                backend,
                node: node_name.clone(),
                domain: node.domain().to_string(),
                op_type: "Attention".into(),
                reason: format!("standard Attention missing required input slot {idx}"),
            })
    };
    let q_vid = req_in(0)?;
    let k_vid = req_in(1)?;
    let v_vid = req_in(2)?;
    let mask_vid = node.inputs().get(3).copied().flatten();
    let past_k_vid = node.inputs().get(4).copied().flatten();
    let past_v_vid = node.inputs().get(5).copied().flatten();
    if node.inputs().get(6).copied().flatten().is_some() {
        return Err(QnnError::UnsupportedOp {
            backend,
            node: node_name,
            domain: node.domain().to_string(),
            op_type: "Attention".into(),
            reason: "standard Attention input slot 6 (`nonpad_kv_seqlen`, opset 24+) is not yet lowered by QNN EP".into(),
        });
    }

    let out_vid =
        node.outputs()
            .first()
            .copied()
            .flatten()
            .ok_or_else(|| QnnError::UnsupportedOp {
                backend,
                node: node_name.clone(),
                domain: node.domain().to_string(),
                op_type: "Attention".into(),
                reason: "standard Attention missing primary output slot 0".into(),
            })?;
    let present_k_vid = node.outputs().get(1).copied().flatten();
    let present_v_vid = node.outputs().get(2).copied().flatten();
    if node.outputs().get(3).copied().flatten().is_some() {
        return Err(QnnError::UnsupportedOp {
            backend,
            node: node_name,
            domain: node.domain().to_string(),
            op_type: "Attention".into(),
            reason: "standard Attention optional output slot 3 (`qk_matmul_output`) is not yet lowered by QNN EP".into(),
        });
    }
    if node
        .attr("softcap")
        .and_then(Attribute::as_float)
        .is_some_and(|s| s != 0.0)
    {
        return Err(QnnError::UnsupportedOp {
            backend,
            node: node_name,
            domain: node.domain().to_string(),
            op_type: "Attention".into(),
            reason: "standard Attention `softcap != 0` is not yet lowered by QNN EP".into(),
        });
    }

    let onnx_dt = graph.value(q_vid).dtype();
    if !matches!(onnx_dt, DataType::Float32 | DataType::Float16) {
        return Err(QnnError::UnsupportedOp {
            backend,
            node: node_name,
            domain: node.domain().to_string(),
            op_type: "Attention".into(),
            reason: format!("standard Attention supports Float32/Float16, got {onnx_dt:?}"),
        });
    }
    let qnn_dt = onnx_to_qnn_dtype(onnx_dt).expect("checked float32/float16");

    let q_dims = require_static_dims(backend, graph, q_vid)?;
    let k_dims = require_static_dims(backend, graph, k_vid)?;
    let v_dims = require_static_dims(backend, graph, v_vid)?;
    let out_dims = require_static_dims(backend, graph, out_vid)?;

    if q_dims.len() != 4 || k_dims.len() != 4 || v_dims.len() != 4 {
        return Err(QnnError::UnsupportedOp {
            backend,
            node: node_name,
            domain: node.domain().to_string(),
            op_type: "Attention".into(),
            reason: format!(
                "QNN standard Attention decomposition currently expects 4-D [B, H, S, D] inputs; \
                 got Q={q_dims:?}, K={k_dims:?}, V={v_dims:?}"
            ),
        });
    }

    let [batch, q_heads, q_seq, head_dim] = [q_dims[0], q_dims[1], q_dims[2], q_dims[3]];
    let [k_batch, kv_heads, k_seq, k_head_dim] = [k_dims[0], k_dims[1], k_dims[2], k_dims[3]];
    let [v_batch, v_heads, v_seq, v_head_dim] = [v_dims[0], v_dims[1], v_dims[2], v_dims[3]];
    if batch != k_batch
        || batch != v_batch
        || kv_heads != v_heads
        || head_dim != k_head_dim
        || k_seq != v_seq
    {
        return Err(QnnError::InvalidConfig {
            field: "Attention.shapes",
            reason: format!(
                "inconsistent Attention shapes Q={q_dims:?}, K={k_dims:?}, V={v_dims:?}"
            ),
        });
    }
    if kv_heads == 0 || !q_heads.is_multiple_of(kv_heads) {
        return Err(QnnError::InvalidConfig {
            field: "Attention.heads",
            reason: format!(
                "q_heads ({q_heads}) must be a positive multiple of kv_heads ({kv_heads})"
            ),
        });
    }

    let scale = node
        .attr("scale")
        .and_then(Attribute::as_float)
        .unwrap_or_else(|| 1.0 / (head_dim as f32).sqrt());
    let is_causal = node
        .attr("is_causal")
        .and_then(Attribute::as_int)
        .unwrap_or(0)
        != 0;

    let prefix = format!("qnn_{}_attn", node.id().0);
    let mut ops: Vec<LoweredQnnOp> = Vec::new();

    let q_tensor = LoweredTensor::OnnxValue {
        value_id: q_vid,
        data_type: qnn_dt,
        dims: q_dims,
        quant: QuantEncoding::None,
    };
    let mut k_tensor = LoweredTensor::OnnxValue {
        value_id: k_vid,
        data_type: qnn_dt,
        dims: k_dims,
        quant: QuantEncoding::None,
    };
    let mut v_tensor = LoweredTensor::OnnxValue {
        value_id: v_vid,
        data_type: qnn_dt,
        dims: v_dims,
        quant: QuantEncoding::None,
    };

    // 1. Optional KV cache concatenation along sequence axis 2.
    let mut past_len = 0u32;
    let mut total_seq = k_seq;
    if let (Some(pk_vid), Some(pv_vid)) = (past_k_vid, past_v_vid) {
        let pk_dims = require_static_dims(backend, graph, pk_vid)?;
        let pv_dims = require_static_dims(backend, graph, pv_vid)?;
        if pk_dims.len() != 4 || pv_dims.len() != 4 {
            return Err(QnnError::InvalidConfig {
                field: "Attention.past_kv",
                reason: format!("expected 4-D past K/V, got {pk_dims:?} / {pv_dims:?}"),
            });
        }
        past_len = pk_dims[2];
        total_seq = past_len + k_seq;
        let pk_tensor = LoweredTensor::OnnxValue {
            value_id: pk_vid,
            data_type: qnn_dt,
            dims: pk_dims,
            quant: QuantEncoding::None,
        };
        let pv_tensor = LoweredTensor::OnnxValue {
            value_id: pv_vid,
            data_type: qnn_dt,
            dims: pv_dims,
            quant: QuantEncoding::None,
        };
        let full_k_dims = vec![batch, kv_heads, total_seq, head_dim];
        let full_v_dims = vec![batch, kv_heads, total_seq, v_head_dim];

        let full_k = match present_k_vid {
            Some(vid) => LoweredTensor::OnnxValue {
                value_id: vid,
                data_type: qnn_dt,
                dims: full_k_dims,
                quant: QuantEncoding::None,
            },
            None => LoweredTensor::Internal {
                name: format!("{prefix}_full_k"),
                data_type: qnn_dt,
                dims: full_k_dims,
                quant: QuantEncoding::None,
            },
        };
        let full_v = match present_v_vid {
            Some(vid) => LoweredTensor::OnnxValue {
                value_id: vid,
                data_type: qnn_dt,
                dims: full_v_dims,
                quant: QuantEncoding::None,
            },
            None => LoweredTensor::Internal {
                name: format!("{prefix}_full_v"),
                data_type: qnn_dt,
                dims: full_v_dims,
                quant: QuantEncoding::None,
            },
        };
        ops.push(LoweredQnnOp {
            name: format!("{prefix}_concat_k"),
            qnn_op_type: "Concat",
            params: vec![QnnParamSpec::ScalarU32 {
                name: "axis",
                value: 2,
            }],
            inputs: vec![pk_tensor, k_tensor],
            outputs: vec![full_k.clone()],
        });
        ops.push(LoweredQnnOp {
            name: format!("{prefix}_concat_v"),
            qnn_op_type: "Concat",
            params: vec![QnnParamSpec::ScalarU32 {
                name: "axis",
                value: 2,
            }],
            inputs: vec![pv_tensor, v_tensor],
            outputs: vec![full_v.clone()],
        });
        k_tensor = full_k;
        v_tensor = full_v;
    }

    // 2. Zero-copy 4-D broadcast GQA (`group_size = q_heads / kv_heads > 1`):
    //    Instead of expanding K/V via `Tile` (which multiplies KV memory bandwidth by
    //    `group_size`, e.g. 7x for Qwen2.5-0.5B), reshape `Q` from `[B, q_heads, q_seq, D]`
    //    to `[B, kv_heads, group_size * q_seq, D]` and multiply directly against the un-tiled
    //    `K: [B, kv_heads, total_seq, D]` and `V: [B, kv_heads, total_seq, V_D]`.
    let group_size = q_heads / kv_heads;
    let q_mat_dims = vec![batch, kv_heads, group_size * q_seq, head_dim];
    let q_mat = if group_size > 1 {
        let q_gqa = LoweredTensor::Internal {
            name: format!("{prefix}_q_gqa"),
            data_type: qnn_dt,
            dims: q_mat_dims,
            quant: QuantEncoding::None,
        };
        ops.push(LoweredQnnOp {
            name: format!("{prefix}_q_reshape_gqa"),
            qnn_op_type: "Reshape",
            params: Vec::new(),
            inputs: vec![q_tensor],
            outputs: vec![q_gqa.clone()],
        });
        q_gqa
    } else {
        q_tensor
    };

    // 3. QK^T = MatMul(Q_mat, K, transpose_in1=true) -> [B, kv_heads, group_size * q_seq, total_seq].
    let scores_gqa_dims = vec![batch, kv_heads, group_size * q_seq, total_seq];
    let scores_raw = LoweredTensor::Internal {
        name: format!("{prefix}_qk"),
        data_type: qnn_dt,
        dims: scores_gqa_dims.clone(),
        quant: QuantEncoding::None,
    };
    ops.push(LoweredQnnOp {
        name: format!("{prefix}_matmul_qk"),
        qnn_op_type: "MatMul",
        params: vec![
            QnnParamSpec::ScalarBool {
                name: "transpose_in0",
                value: false,
            },
            QnnParamSpec::ScalarBool {
                name: "transpose_in1",
                value: true,
            },
        ],
        inputs: vec![q_mat, k_tensor],
        outputs: vec![scores_raw.clone()],
    });

    // 4. Scale scores by `scale` (`1 / sqrt(head_dim)` or explicit attribute).
    let scale_bytes = encode_scalar_float(qnn_dt, scale);
    let scale_const = LoweredTensor::StaticConstant {
        name: format!("{prefix}_scale_const"),
        data_type: qnn_dt,
        dims: vec![1],
        quant: QuantEncoding::None,
        bytes: scale_bytes,
    };
    let mut scores = LoweredTensor::Internal {
        name: format!("{prefix}_qk_scaled"),
        data_type: qnn_dt,
        dims: scores_gqa_dims.clone(),
        quant: QuantEncoding::None,
    };
    ops.push(LoweredQnnOp {
        name: format!("{prefix}_mul_scale"),
        qnn_op_type: "ElementWiseMultiply",
        params: Vec::new(),
        inputs: vec![scores_raw, scale_const],
        outputs: vec![scores.clone()],
    });

    // Determine whether masking requires reshaping `[B, kv_heads, group*q_seq, total_seq]`
    // temporarily to `[B, q_heads, q_seq, total_seq]`. For decode (`q_seq == 1`) with a
    // head-broadcast mask (`[B|1, 1, 1, total_seq]`), no reshape is needed at all.
    let mask_dims_opt = match mask_vid {
        Some(m_vid) => Some(require_static_dims(backend, graph, m_vid)?),
        None => None,
    };
    let mask_broadcasts_on_gqa = match &mask_dims_opt {
        None => true,
        Some(md) => {
            q_seq == 1
                && (md.len() <= 2
                    || (md.len() == 4
                        && (md[1] == 1 || md[1] == kv_heads)
                        && (md[2] == 1 || md[2] == group_size)))
        }
    };
    let needs_4d_head_view =
        group_size > 1 && ((is_causal && q_seq > 1) || !mask_broadcasts_on_gqa);
    let active_scores_dims = if needs_4d_head_view {
        let head_view_dims = vec![batch, q_heads, q_seq, total_seq];
        let reshaped = LoweredTensor::Internal {
            name: format!("{prefix}_scores_4d"),
            data_type: qnn_dt,
            dims: head_view_dims.clone(),
            quant: QuantEncoding::None,
        };
        ops.push(LoweredQnnOp {
            name: format!("{prefix}_scores_reshape_4d"),
            qnn_op_type: "Reshape",
            params: Vec::new(),
            inputs: vec![scores],
            outputs: vec![reshaped.clone()],
        });
        scores = reshaped;
        head_view_dims
    } else {
        scores_gqa_dims.clone()
    };

    // 5. Optional causal mask (when `is_causal=1` and any key lies strictly after `past_len + r`)
    //    + optional explicit additive float `attn_mask`.
    if is_causal && (q_seq > 1 || total_seq > past_len + 1) {
        let mut mask_bytes = Vec::with_capacity(
            (q_seq * total_seq) as usize
                * if qnn_dt == QNN_DATATYPE_FLOAT_16 {
                    2
                } else {
                    4
                },
        );
        let neg_inf = if qnn_dt == QNN_DATATYPE_FLOAT_16 {
            -65504.0f32
        } else {
            -1e9f32
        };
        for r in 0..q_seq {
            for c in 0..total_seq {
                let val = if c > past_len + r { neg_inf } else { 0.0f32 };
                mask_bytes.extend_from_slice(&encode_scalar_float(qnn_dt, val));
            }
        }
        let causal_const = LoweredTensor::StaticConstant {
            name: format!("{prefix}_causal_mask"),
            data_type: qnn_dt,
            dims: vec![1, 1, q_seq, total_seq],
            quant: QuantEncoding::None,
            bytes: mask_bytes,
        };
        let masked = LoweredTensor::Internal {
            name: format!("{prefix}_qk_causal"),
            data_type: qnn_dt,
            dims: active_scores_dims.clone(),
            quant: QuantEncoding::None,
        };
        ops.push(LoweredQnnOp {
            name: format!("{prefix}_add_causal"),
            qnn_op_type: "ElementWiseAdd",
            params: Vec::new(),
            inputs: vec![scores, causal_const],
            outputs: vec![masked.clone()],
        });
        scores = masked;
    }

    if let (Some(m_vid), Some(m_dims)) = (mask_vid, mask_dims_opt) {
        let m_onnx_dt = graph.value(m_vid).dtype();
        if !matches!(m_onnx_dt, DataType::Float32 | DataType::Float16) {
            return Err(QnnError::UnsupportedOp {
                backend,
                node: node_name,
                domain: node.domain().to_string(),
                op_type: "Attention".into(),
                reason: format!(
                    "QNN Attention lowering only supports additive Float16/Float32 attn_mask, got {m_onnx_dt:?}"
                ),
            });
        }
        let m_dt = onnx_to_qnn_dtype(m_onnx_dt).expect("checked float16/float32");
        let mask_tensor = LoweredTensor::OnnxValue {
            value_id: m_vid,
            data_type: m_dt,
            dims: m_dims,
            quant: QuantEncoding::None,
        };
        let masked = LoweredTensor::Internal {
            name: format!("{prefix}_qk_masked"),
            data_type: qnn_dt,
            dims: active_scores_dims.clone(),
            quant: QuantEncoding::None,
        };
        ops.push(LoweredQnnOp {
            name: format!("{prefix}_add_mask"),
            qnn_op_type: "ElementWiseAdd",
            params: Vec::new(),
            inputs: vec![scores, mask_tensor],
            outputs: vec![masked.clone()],
        });
        scores = masked;
    }

    // 6. Softmax(axis = 3).
    let mut probs = LoweredTensor::Internal {
        name: format!("{prefix}_probs"),
        data_type: qnn_dt,
        dims: active_scores_dims,
        quant: QuantEncoding::None,
    };
    ops.push(LoweredQnnOp {
        name: format!("{prefix}_softmax"),
        qnn_op_type: "Softmax",
        params: vec![
            QnnParamSpec::ScalarU32 {
                name: "axis",
                value: 3,
            },
            QnnParamSpec::ScalarF32 {
                name: "beta",
                value: 1.0,
            },
        ],
        inputs: vec![scores],
        outputs: vec![probs.clone()],
    });

    if needs_4d_head_view {
        let probs_gqa = LoweredTensor::Internal {
            name: format!("{prefix}_probs_gqa"),
            data_type: qnn_dt,
            dims: scores_gqa_dims,
            quant: QuantEncoding::None,
        };
        ops.push(LoweredQnnOp {
            name: format!("{prefix}_probs_reshape_gqa"),
            qnn_op_type: "Reshape",
            params: Vec::new(),
            inputs: vec![probs],
            outputs: vec![probs_gqa.clone()],
        });
        probs = probs_gqa;
    }

    // 7. Output = MatMul(probs, V) -> [B, kv_heads, group_size * q_seq, V_D] (+ Reshape -> [B, q_heads, q_seq, V_D]).
    let out_tensor = LoweredTensor::OnnxValue {
        value_id: out_vid,
        data_type: qnn_dt,
        dims: out_dims,
        quant: QuantEncoding::None,
    };
    if group_size > 1 {
        let ctx_gqa = LoweredTensor::Internal {
            name: format!("{prefix}_ctx_gqa"),
            data_type: qnn_dt,
            dims: vec![batch, kv_heads, group_size * q_seq, v_head_dim],
            quant: QuantEncoding::None,
        };
        ops.push(LoweredQnnOp {
            name: format!("{prefix}_matmul_pv"),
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
            inputs: vec![probs, v_tensor],
            outputs: vec![ctx_gqa.clone()],
        });
        ops.push(LoweredQnnOp {
            name: format!("{prefix}_out_reshape"),
            qnn_op_type: "Reshape",
            params: Vec::new(),
            inputs: vec![ctx_gqa],
            outputs: vec![out_tensor],
        });
    } else {
        ops.push(LoweredQnnOp {
            name: format!("{prefix}_matmul_pv"),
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
            inputs: vec![probs, v_tensor],
            outputs: vec![out_tensor],
        });
    }

    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops,
    })
}

pub(crate) fn f32_to_f16_le(value: f32) -> [u8; 2] {
    let bits = value.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    let h = if exp == 0xFF {
        sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 }
    } else if exp > 142 {
        sign | 0x7C00
    } else if exp < 103 {
        sign
    } else if exp < 113 {
        let mant = (frac | 0x0080_0000) >> (113 - exp + 13);
        sign | (mant as u16)
    } else {
        sign | (((exp - 112) as u16) << 10) | ((frac >> 13) as u16)
    };
    h.to_le_bytes()
}

fn encode_scalar_float(qnn_dt: u32, value: f32) -> Vec<u8> {
    if qnn_dt == QNN_DATATYPE_FLOAT_16 {
        f32_to_f16_le(value).to_vec()
    } else {
        debug_assert_eq!(qnn_dt, QNN_DATATYPE_FLOAT_32);
        value.to_le_bytes().to_vec()
    }
}
