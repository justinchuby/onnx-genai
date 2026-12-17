//! Standard ONNX opset 21–29 lowering for multimodal (vision, audio) and general
//! neural network operators (`Conv`, `ConvTranspose`, `MaxPool`, `AveragePool`,
//! `GlobalAveragePool`, `BatchNormalization`, `InstanceNormalization`, `Resize`,
//! `Pad`, `Clip`, `HardSigmoid`, `HardSwish`, `LeakyRelu`, `Elu`, `Min`/`Max`,
//! `Floor`/`Ceil`/`Round`, `ArgMax`/`ArgMin`, `ReduceMax`/`ReduceMin`, `Flatten`,
//! `Expand`, `ConstantOfShape`, and comparison/logical ops).
//!
//! Every emitted QNN op is validated dynamically via `QnnBackend_validateOpConfig`.

use onnx_runtime_ir::graph_rewrite::InitializerResolver;
use onnx_runtime_ir::{Attribute, DataType, Graph, Node, ValueId};

use crate::config::QnnBackendKind;
use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_DATATYPE_FLOAT_16, QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_INT_64, QNN_DATATYPE_UINT_32,
    QNN_OP_INSTANCE_NORM_MODE_MU_SIGMA, QNN_OP_INSTANCE_NORM_REGION_ACROSS_SPATIAL,
    QNN_OP_PAD_SCHEME_CONSTANT, QNN_OP_PAD_SCHEME_EDGE, QNN_OP_PAD_SCHEME_MIRROR_REFLECT,
    QNN_OP_POOL_AVG_2D_ROUNDING_MODE_CEIL, QNN_OP_POOL_AVG_2D_ROUNDING_MODE_FLOOR,
    QNN_OP_POOL_MAX_2D_ROUNDING_MODE_CEIL, QNN_OP_POOL_MAX_2D_ROUNDING_MODE_FLOOR,
    QNN_OP_RESIZE_INTERPOLATION_MODE_LINEAR, QNN_OP_RESIZE_INTERPOLATION_MODE_NEAREST,
    QNN_OP_RESIZE_NEAREST_MODE_CEIL, QNN_OP_RESIZE_NEAREST_MODE_FLOOR,
    QNN_OP_RESIZE_NEAREST_MODE_ROUND_PREFER_CEIL, QNN_OP_RESIZE_NEAREST_MODE_ROUND_PREFER_FLOOR,
    QNN_OP_RESIZE_TRANSFORMATION_MODE_ALIGN_CORNERS, QNN_OP_RESIZE_TRANSFORMATION_MODE_ASYMMETRIC,
    QNN_OP_RESIZE_TRANSFORMATION_MODE_HALF_PIXEL,
    QNN_OP_RESIZE_TRANSFORMATION_MODE_PYTORCH_HALF_PIXEL, Qnn_DataType_t,
};
use crate::lowering::attention::f32_to_f16_le;
use crate::lowering::{
    LoweredQnnOp, LoweredTensor, LoweredUnit, QnnParamSpec, normalize_axis, onnx_to_qnn_dtype,
    read_const_f32_vec, read_const_i64_vec, read_initializer_bytes, require_static_dims,
};
use crate::shared_context::QuantEncoding;

/// Attempt to lower a multimodal or general-model standard ONNX operator.
/// Returns `None` if `node.op_type` is not handled by this module.
pub(crate) fn try_lower_multimodal_or_general_op(
    backend: QnnBackendKind,
    graph: &Graph,
    node: &Node,
    resolver: Option<&dyn InitializerResolver>,
) -> Option<Result<LoweredUnit>> {
    let op = node.op_type.as_str();
    match op {
        "Conv" => Some(lower_conv(backend, graph, node, resolver)),
        "ConvTranspose" => Some(lower_conv_transpose(backend, graph, node, resolver)),
        "MaxPool" | "AveragePool" => Some(lower_pool_2d(backend, graph, node)),
        "GlobalAveragePool" => Some(lower_global_avg_pool(backend, graph, node)),
        "BatchNormalization" => Some(lower_batch_norm(backend, graph, node, resolver)),
        "InstanceNormalization" => Some(lower_instance_norm(backend, graph, node)),
        "Resize" => Some(lower_resize(backend, graph, node, resolver)),
        "Pad" => Some(lower_pad(backend, graph, node, resolver)),
        "Clip" => Some(lower_clip(backend, graph, node, resolver)),
        "HardSigmoid" => Some(lower_hard_sigmoid(backend, graph, node)),
        "HardSwish" => Some(lower_unary_simple(
            backend,
            graph,
            node,
            "HardSwish",
            vec![],
        )),
        "LeakyRelu" => Some(lower_leaky_relu(backend, graph, node)),
        "Elu" => {
            let alpha = node
                .attr("alpha")
                .and_then(Attribute::as_float)
                .unwrap_or(1.0);
            Some(lower_unary_simple(
                backend,
                graph,
                node,
                "Elu",
                vec![QnnParamSpec::ScalarF32 {
                    name: "alpha",
                    value: alpha,
                }],
            ))
        }
        "Min" => Some(lower_variadic_binary(
            backend,
            graph,
            node,
            "ElementWiseMinimum",
        )),
        "Max" => Some(lower_variadic_binary(
            backend,
            graph,
            node,
            "ElementWiseMaximum",
        )),
        "Floor" => Some(lower_unary_simple(
            backend,
            graph,
            node,
            "ElementWiseFloor",
            vec![],
        )),
        "Ceil" => Some(lower_unary_simple(
            backend,
            graph,
            node,
            "ElementWiseCeil",
            vec![],
        )),
        "Round" => Some(lower_unary_simple(
            backend,
            graph,
            node,
            "ElementWiseRound",
            vec![],
        )),
        "ArgMax" | "ArgMin" => Some(lower_argmax_argmin(backend, graph, node)),
        "ReduceMax" | "ReduceMin" => Some(lower_reduce_minmax(backend, graph, node, resolver)),
        "Flatten" => Some(lower_unary_simple(backend, graph, node, "Reshape", vec![])),
        "Expand" => Some(lower_expand(backend, graph, node)),
        "ConstantOfShape" => Some(lower_constant_of_shape(backend, graph, node)),
        "Equal" => Some(lower_binary_simple(
            backend,
            graph,
            node,
            "ElementWiseEqual",
        )),
        "Less" => Some(lower_binary_simple(backend, graph, node, "ElementWiseLess")),
        "Greater" => Some(lower_binary_simple(
            backend,
            graph,
            node,
            "ElementWiseGreater",
        )),
        "And" => Some(lower_binary_simple(backend, graph, node, "ElementWiseAnd")),
        "Or" => Some(lower_binary_simple(backend, graph, node, "ElementWiseOr")),
        "Not" => Some(lower_unary_simple(
            backend,
            graph,
            node,
            "ElementWiseNot",
            vec![],
        )),
        _ => None,
    }
}

fn node_name(node: &Node) -> String {
    if node.name.is_empty() {
        format!("{}_{}", node.op_type, node.id().0)
    } else {
        node.name.clone()
    }
}

fn unsupported(backend: QnnBackendKind, node: &Node, reason: impl Into<String>) -> QnnError {
    QnnError::UnsupportedOp {
        backend,
        node: node_name(node),
        domain: node.domain().to_string(),
        op_type: node.op_type.clone(),
        reason: reason.into(),
    }
}

fn req_input(backend: QnnBackendKind, node: &Node, slot: usize) -> Result<ValueId> {
    node.inputs()
        .get(slot)
        .copied()
        .flatten()
        .ok_or_else(|| unsupported(backend, node, format!("missing required input slot {slot}")))
}

fn req_output(backend: QnnBackendKind, node: &Node, slot: usize) -> Result<ValueId> {
    node.outputs().get(slot).copied().flatten().ok_or_else(|| {
        unsupported(
            backend,
            node,
            format!("missing required output slot {slot}"),
        )
    })
}

fn make_tensor(
    backend: QnnBackendKind,
    graph: &Graph,
    node: &Node,
    vid: ValueId,
) -> Result<LoweredTensor> {
    let val = graph.value(vid);
    let qnn_dt = onnx_to_qnn_dtype(val.dtype()).ok_or_else(|| {
        unsupported(
            backend,
            node,
            format!("unsupported dtype {:?}", val.dtype()),
        )
    })?;
    let dims = require_static_dims(backend, graph, vid)?;
    Ok(LoweredTensor::OnnxValue {
        value_id: vid,
        data_type: qnn_dt,
        dims,
        quant: QuantEncoding::None,
    })
}

fn encode_scalar_bytes(dtype: Qnn_DataType_t, value: f32) -> Option<Vec<u8>> {
    match dtype {
        QNN_DATATYPE_FLOAT_32 => Some(value.to_le_bytes().to_vec()),
        QNN_DATATYPE_FLOAT_16 => Some(f32_to_f16_le(value).to_vec()),
        _ => None,
    }
}

fn encode_f32_vec_as_dtype(dtype: Qnn_DataType_t, values: &[f32]) -> Option<Vec<u8>> {
    match dtype {
        QNN_DATATYPE_FLOAT_32 => Some(values.iter().flat_map(|v| v.to_le_bytes()).collect()),
        QNN_DATATYPE_FLOAT_16 => Some(values.iter().flat_map(|&v| f32_to_f16_le(v)).collect()),
        _ => None,
    }
}

fn emit_transpose(
    ops: &mut Vec<LoweredQnnOp>,
    op_name: String,
    input: LoweredTensor,
    perm: &[u32],
    out_tensor: LoweredTensor,
) {
    ops.push(LoweredQnnOp {
        name: op_name,
        qnn_op_type: "Transpose",
        params: vec![QnnParamSpec::TensorU32 {
            name: "perm",
            dims: vec![perm.len() as u32],
            values: perm.to_vec(),
        }],
        inputs: vec![input],
        outputs: vec![out_tensor],
    });
}

/// Transpose raw tightly-packed constant tensor bytes according to `perm` at lowering time
/// (so static Conv/ConvTranspose weights enter QNN in native HWIO/HWOI layout without
/// extra runtime transpose nodes, and remain deduplicable in `QnnSharedContext`).
fn transpose_raw_bytes(
    src: &[u8],
    src_dims: &[u32],
    perm: &[usize],
    elem_bytes: usize,
) -> Option<(Vec<u32>, Vec<u8>)> {
    let rank = src_dims.len();
    if perm.len() != rank || elem_bytes == 0 {
        return None;
    }
    let total_elems: usize = src_dims.iter().map(|&d| d as usize).product();
    if src.len() != total_elems.checked_mul(elem_bytes)? {
        return None;
    }
    let dst_dims: Vec<u32> = perm.iter().map(|&p| src_dims[p]).collect();
    let mut src_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        src_strides[i] = src_strides[i + 1] * src_dims[i + 1] as usize;
    }
    let mut dst_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        dst_strides[i] = dst_strides[i + 1] * dst_dims[i + 1] as usize;
    }

    let mut dst = vec![0u8; src.len()];
    let mut coords = vec![0usize; rank];
    for dst_idx in 0..total_elems {
        let mut rem = dst_idx;
        for d in 0..rank {
            coords[d] = rem / dst_strides[d];
            rem %= dst_strides[d];
        }
        let mut src_idx = 0usize;
        for d in 0..rank {
            src_idx += coords[d] * src_strides[perm[d]];
        }
        let s_off = src_idx * elem_bytes;
        let d_off = dst_idx * elem_bytes;
        dst[d_off..d_off + elem_bytes].copy_from_slice(&src[s_off..s_off + elem_bytes]);
    }
    Some((dst_dims, dst))
}

fn dtype_elem_bytes(dtype: Qnn_DataType_t) -> Option<usize> {
    crate::ffi::qnn_dtype_storage_bytes(dtype, 1)
}

fn read_int_attr_vec(node: &Node, name: &str, default_val: u32, len: usize) -> Result<Vec<u32>> {
    match node.attr(name) {
        Some(Attribute::Ints(ints)) => ints
            .iter()
            .map(|&v| {
                u32::try_from(v).map_err(|_| QnnError::InvalidConfig {
                    field: "attribute",
                    reason: format!("negative attribute '{name}' value {v} on '{}'", node.name),
                })
            })
            .collect(),
        _ => Ok(vec![default_val; len]),
    }
}

/// Compute ONNX spatial pads `[begin_0, ..., begin_{s-1}, end_0, ..., end_{s-1}]` into QNN's
/// `[s, 2]` row-major `pad_amount` (`[begin_0, end_0, begin_1, end_1, ...]`), handling
/// `auto_pad` (`SAME_UPPER`, `SAME_LOWER`, `VALID`, `NOTSET`).
#[allow(clippy::too_many_arguments)]
fn resolve_spatial_pad_amount(
    node: &Node,
    in_spatial: &[u32],
    kernel: &[u32],
    strides: &[u32],
    dilations: &[u32],
) -> Result<Vec<u32>> {
    let s = in_spatial.len();
    let auto_pad = node
        .attr("auto_pad")
        .and_then(Attribute::as_str)
        .unwrap_or("NOTSET");
    match auto_pad {
        "VALID" => Ok(vec![0u32; s * 2]),
        "SAME_UPPER" | "SAME_LOWER" => {
            let mut out = Vec::with_capacity(s * 2);
            for i in 0..s {
                let eff_k = (kernel[i] - 1) * dilations[i] + 1;
                let out_dim = in_spatial[i].div_ceil(strides[i]);
                let total_pad = ((out_dim - 1) * strides[i] + eff_k).saturating_sub(in_spatial[i]);
                let (head, tail) = if auto_pad == "SAME_UPPER" {
                    (total_pad / 2, total_pad - total_pad / 2)
                } else {
                    (total_pad - total_pad / 2, total_pad / 2)
                };
                out.push(head);
                out.push(tail);
            }
            Ok(out)
        }
        _ => {
            let raw = read_int_attr_vec(node, "pads", 0, s * 2)?;
            if raw.len() != s * 2 {
                return Err(QnnError::InvalidConfig {
                    field: "pads",
                    reason: format!("expected {} pad entries, got {}", s * 2, raw.len()),
                });
            }
            let mut out = Vec::with_capacity(s * 2);
            for i in 0..s {
                out.push(raw[i]);
                out.push(raw[i + s]);
            }
            Ok(out)
        }
    }
}

fn lower_unary_simple(
    backend: QnnBackendKind,
    graph: &Graph,
    node: &Node,
    qnn_op_type: &'static str,
    params: Vec<QnnParamSpec>,
) -> Result<LoweredUnit> {
    let x = make_tensor(backend, graph, node, req_input(backend, node, 0)?)?;
    let y = make_tensor(backend, graph, node, req_output(backend, node, 0)?)?;
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops: vec![LoweredQnnOp {
            name: format!("qnn_{}_{qnn_op_type}", node.id().0),
            qnn_op_type,
            params,
            inputs: vec![x],
            outputs: vec![y],
        }],
    })
}

fn lower_binary_simple(
    backend: QnnBackendKind,
    graph: &Graph,
    node: &Node,
    qnn_op_type: &'static str,
) -> Result<LoweredUnit> {
    let a = make_tensor(backend, graph, node, req_input(backend, node, 0)?)?;
    let b = make_tensor(backend, graph, node, req_input(backend, node, 1)?)?;
    let y = make_tensor(backend, graph, node, req_output(backend, node, 0)?)?;
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops: vec![LoweredQnnOp {
            name: format!("qnn_{}_{qnn_op_type}", node.id().0),
            qnn_op_type,
            params: Vec::new(),
            inputs: vec![a, b],
            outputs: vec![y],
        }],
    })
}

fn lower_variadic_binary(
    backend: QnnBackendKind,
    graph: &Graph,
    node: &Node,
    qnn_op_type: &'static str,
) -> Result<LoweredUnit> {
    let mut inputs = Vec::new();
    for slot in 0..node.inputs().len() {
        if let Some(vid) = node.inputs()[slot] {
            inputs.push(make_tensor(backend, graph, node, vid)?);
        }
    }
    let y = make_tensor(backend, graph, node, req_output(backend, node, 0)?)?;
    if inputs.len() < 2 {
        return Err(unsupported(
            backend,
            node,
            format!(
                "{} requires at least 2 inputs, got {}",
                node.op_type,
                inputs.len()
            ),
        ));
    }
    let mut ops = Vec::with_capacity(inputs.len() - 1);
    let mut acc = inputs[0].clone();
    for (idx, rhs) in inputs.into_iter().skip(1).enumerate() {
        let is_last = idx + 2 == node.inputs().iter().filter(|x| x.is_some()).count();
        let out = if is_last {
            y.clone()
        } else {
            LoweredTensor::Internal {
                name: format!("qnn_{}_{qnn_op_type}_tmp_{idx}", node.id().0),
                data_type: y.data_type(),
                dims: y.dims().to_vec(),
                quant: QuantEncoding::None,
            }
        };
        ops.push(LoweredQnnOp {
            name: format!("qnn_{}_{qnn_op_type}_{idx}", node.id().0),
            qnn_op_type,
            params: Vec::new(),
            inputs: vec![acc, rhs],
            outputs: vec![out.clone()],
        });
        acc = out;
    }
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops,
    })
}

/// Lower standard ONNX `Conv` (1D `[N, C, L]` or 2D `[N, C, H, W]`, regular/grouped/depthwise,
/// with optional bias) to QNN `Conv1d`/`DepthWiseConv1d` or `Conv2d`/`DepthWiseConv2d`.
fn lower_conv(
    backend: QnnBackendKind,
    graph: &Graph,
    node: &Node,
    resolver: Option<&dyn InitializerResolver>,
) -> Result<LoweredUnit> {
    let x_vid = req_input(backend, node, 0)?;
    let w_vid = req_input(backend, node, 1)?;
    let y_vid = req_output(backend, node, 0)?;
    let x = make_tensor(backend, graph, node, x_vid)?;
    let w = make_tensor(backend, graph, node, w_vid)?;
    let y = make_tensor(backend, graph, node, y_vid)?;

    let rank = x.dims().len();
    if rank != 3 && rank != 4 {
        return Err(unsupported(
            backend,
            node,
            format!("Conv rank {rank} is not supported (expected 3 for Conv1d or 4 for Conv2d)"),
        ));
    }
    let spatial = rank - 2;
    let group = node.attr("group").and_then(Attribute::as_int).unwrap_or(1) as u32;
    let strides = read_int_attr_vec(node, "strides", 1, spatial)?;
    let dilations = read_int_attr_vec(node, "dilations", 1, spatial)?;
    let kernel: Vec<u32> = w.dims()[2..].to_vec();
    let pad_amount =
        resolve_spatial_pad_amount(node, &x.dims()[2..], &kernel, &strides, &dilations)?;

    let n = x.dims()[0];
    let c_in = x.dims()[1];
    let c_out = y.dims()[1];
    let is_depthwise = group > 1 && group == c_in && c_out % c_in == 0 && c_in == c_out;

    let id = node.id().0;
    let mut ops = Vec::with_capacity(4);

    // 1. Input layout transpose: ONNX NCL/NCHW -> QNN NHWC (1D Conv lowers via 2D H=1
    //    because Hexagon HTP executes Conv2d/DepthWiseConv2d natively and lacks a Conv1d op).
    let (in_perm, out_perm, w_perm_u32, w_perm_usize, x_nhwc_dims, y_nhwc_dims) = if spatial == 2 {
        (
            vec![0u32, 2, 3, 1],
            vec![0u32, 3, 1, 2],
            vec![2u32, 3, 1, 0],
            vec![2usize, 3, 1, 0],
            vec![n, x.dims()[2], x.dims()[3], c_in],
            vec![y.dims()[0], y.dims()[2], y.dims()[3], c_out],
        )
    } else {
        (
            vec![0u32, 2, 1],
            vec![0u32, 2, 1],
            vec![2u32, 1, 0],
            vec![2usize, 1, 0],
            vec![n, 1, x.dims()[2], c_in],
            vec![y.dims()[0], 1, y.dims()[2], c_out],
        )
    };

    let x_nhwc = LoweredTensor::Internal {
        name: format!("qnn_{id}_conv_x_nhwc"),
        data_type: x.data_type(),
        dims: x_nhwc_dims,
        quant: QuantEncoding::None,
    };
    if spatial == 1 {
        let x_nlc = LoweredTensor::Internal {
            name: format!("qnn_{id}_conv_x_nlc"),
            data_type: x.data_type(),
            dims: vec![n, x.dims()[2], c_in],
            quant: QuantEncoding::None,
        };
        emit_transpose(
            &mut ops,
            format!("qnn_{id}_Conv_InTranspose"),
            x,
            &in_perm,
            x_nlc.clone(),
        );
        ops.push(LoweredQnnOp {
            name: format!("qnn_{id}_Conv_InExpand2d"),
            qnn_op_type: "Reshape",
            params: Vec::new(),
            inputs: vec![x_nlc],
            outputs: vec![x_nhwc.clone()],
        });
    } else {
        emit_transpose(
            &mut ops,
            format!("qnn_{id}_Conv_InTranspose"),
            x,
            &in_perm,
            x_nhwc.clone(),
        );
    }

    // 2. Weight layout: ONNX [C_out, C_in/g, k...] -> QNN [kH, kW, C_in/g, C_out]
    //    (with kH = 1 for 1D Conv lowered via Conv2d/DepthWiseConv2d).
    let w_qnn = if let Some(raw_w) = read_initializer_bytes(graph, w_vid, resolver) {
        let elem_b = dtype_elem_bytes(w.data_type())
            .ok_or_else(|| unsupported(backend, node, "unsupported Conv weight dtype"))?;
        let (mut hwio_dims, hwio_bytes) =
            transpose_raw_bytes(raw_w, w.dims(), &w_perm_usize, elem_b).ok_or_else(|| {
                unsupported(backend, node, "failed to transpose static Conv weights")
            })?;
        if spatial == 1 {
            hwio_dims.insert(0, 1);
        }
        LoweredTensor::StaticConstant {
            name: format!("qnn_{id}_conv_w_hwio"),
            data_type: w.data_type(),
            dims: hwio_dims,
            quant: QuantEncoding::None,
            bytes: hwio_bytes,
        }
    } else {
        let hwio_dims: Vec<u32> = w_perm_usize.iter().map(|&p| w.dims()[p]).collect();
        let w_tr = LoweredTensor::Internal {
            name: format!("qnn_{id}_conv_w_hwio"),
            data_type: w.data_type(),
            dims: hwio_dims.clone(),
            quant: QuantEncoding::None,
        };
        emit_transpose(
            &mut ops,
            format!("qnn_{id}_Conv_WTranspose"),
            w,
            &w_perm_u32,
            w_tr.clone(),
        );
        if spatial == 1 {
            let mut w2d_dims = hwio_dims;
            w2d_dims.insert(0, 1);
            let w2d = LoweredTensor::Internal {
                name: format!("qnn_{id}_conv_w_hwio2d"),
                data_type: w_tr.data_type(),
                dims: w2d_dims,
                quant: QuantEncoding::None,
            };
            ops.push(LoweredQnnOp {
                name: format!("qnn_{id}_Conv_WExpand2d"),
                qnn_op_type: "Reshape",
                params: Vec::new(),
                inputs: vec![w_tr],
                outputs: vec![w2d.clone()],
            });
            w2d
        } else {
            w_tr
        }
    };

    // 3. Emit QNN Conv2d / DepthWiseConv2d.
    let mut conv_inputs = vec![x_nhwc, w_qnn];
    if let Some(b_vid) = node.inputs().get(2).copied().flatten() {
        conv_inputs.push(make_tensor(backend, graph, node, b_vid)?);
    }
    let y_nhwc = LoweredTensor::Internal {
        name: format!("qnn_{id}_conv_y_nhwc"),
        data_type: y.data_type(),
        dims: y_nhwc_dims,
        quant: QuantEncoding::None,
    };

    let qnn_op_type = if is_depthwise {
        "DepthWiseConv2d"
    } else {
        "Conv2d"
    };
    let (stride_2d, pad_2d, dil_2d) = if spatial == 1 {
        (
            vec![1, strides[0]],
            vec![0, 0, pad_amount[0], pad_amount[1]],
            vec![1, dilations[0]],
        )
    } else {
        (strides, pad_amount, dilations)
    };
    let mut params = vec![
        QnnParamSpec::TensorU32 {
            name: "stride",
            dims: vec![2],
            values: stride_2d,
        },
        QnnParamSpec::TensorU32 {
            name: "pad_amount",
            dims: vec![2, 2],
            values: pad_2d,
        },
        QnnParamSpec::TensorU32 {
            name: "dilation",
            dims: vec![2],
            values: dil_2d,
        },
    ];
    if !is_depthwise {
        params.push(QnnParamSpec::ScalarU32 {
            name: "group",
            value: group,
        });
    }
    ops.push(LoweredQnnOp {
        name: format!("qnn_{id}_{qnn_op_type}"),
        qnn_op_type,
        params,
        inputs: conv_inputs,
        outputs: vec![y_nhwc.clone()],
    });

    // 4. Output layout transpose: QNN NHWC -> ONNX NCL/NCHW.
    if spatial == 1 {
        let y_nlc = LoweredTensor::Internal {
            name: format!("qnn_{id}_conv_y_nlc"),
            data_type: y.data_type(),
            dims: vec![y.dims()[0], y.dims()[2], c_out],
            quant: QuantEncoding::None,
        };
        ops.push(LoweredQnnOp {
            name: format!("qnn_{id}_Conv_OutSqueeze2d"),
            qnn_op_type: "Reshape",
            params: Vec::new(),
            inputs: vec![y_nhwc],
            outputs: vec![y_nlc.clone()],
        });
        emit_transpose(
            &mut ops,
            format!("qnn_{id}_Conv_OutTranspose"),
            y_nlc,
            &out_perm,
            y,
        );
    } else {
        emit_transpose(
            &mut ops,
            format!("qnn_{id}_Conv_OutTranspose"),
            y_nhwc,
            &out_perm,
            y,
        );
    }

    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops,
    })
}

/// Lower standard ONNX `ConvTranspose` (1D or 2D) to QNN `TransposeConv1d` / `TransposeConv2d`.
fn lower_conv_transpose(
    backend: QnnBackendKind,
    graph: &Graph,
    node: &Node,
    resolver: Option<&dyn InitializerResolver>,
) -> Result<LoweredUnit> {
    let x_vid = req_input(backend, node, 0)?;
    let w_vid = req_input(backend, node, 1)?;
    let y_vid = req_output(backend, node, 0)?;
    let x = make_tensor(backend, graph, node, x_vid)?;
    let w = make_tensor(backend, graph, node, w_vid)?;
    let y = make_tensor(backend, graph, node, y_vid)?;

    let rank = x.dims().len();
    if rank != 3 && rank != 4 {
        return Err(unsupported(
            backend,
            node,
            format!("ConvTranspose rank {rank} is not supported (expected 3 or 4)"),
        ));
    }
    let spatial = rank - 2;
    let group = node.attr("group").and_then(Attribute::as_int).unwrap_or(1) as u32;
    let strides = read_int_attr_vec(node, "strides", 1, spatial)?;
    let output_padding = read_int_attr_vec(node, "output_padding", 0, spatial)?;
    let raw_pads = read_int_attr_vec(node, "pads", 0, spatial * 2)?;
    let mut pad_amount = Vec::with_capacity(spatial * 2);
    for i in 0..spatial {
        pad_amount.push(raw_pads[i]);
        pad_amount.push(raw_pads[i + spatial]);
    }

    let id = node.id().0;
    let mut ops = Vec::with_capacity(4);
    let (in_perm, out_perm, w_perm_u32, w_perm_usize, x_nhwc_dims, y_nhwc_dims) = if spatial == 2 {
        (
            vec![0u32, 2, 3, 1],
            vec![0u32, 3, 1, 2],
            vec![2u32, 3, 0, 1], // ONNX [C_in, C_out/g, kH, kW] -> QNN [kH, kW, C_in, C_out/g]
            vec![2usize, 3, 0, 1],
            vec![x.dims()[0], x.dims()[2], x.dims()[3], x.dims()[1]],
            vec![y.dims()[0], y.dims()[2], y.dims()[3], y.dims()[1]],
        )
    } else {
        (
            vec![0u32, 2, 1],
            vec![0u32, 2, 1],
            vec![2u32, 0, 1], // ONNX [C_in, C_out/g, kL] -> QNN [kL, C_in, C_out/g]
            vec![2usize, 0, 1],
            vec![x.dims()[0], x.dims()[2], x.dims()[1]],
            vec![y.dims()[0], y.dims()[2], y.dims()[1]],
        )
    };

    let x_nhwc = LoweredTensor::Internal {
        name: format!("qnn_{id}_tconv_x_nhwc"),
        data_type: x.data_type(),
        dims: x_nhwc_dims,
        quant: QuantEncoding::None,
    };
    emit_transpose(
        &mut ops,
        format!("qnn_{id}_TConv_InTranspose"),
        x,
        &in_perm,
        x_nhwc.clone(),
    );

    let w_qnn = if let Some(raw_w) = read_initializer_bytes(graph, w_vid, resolver) {
        let elem_b = dtype_elem_bytes(w.data_type())
            .ok_or_else(|| unsupported(backend, node, "unsupported ConvTranspose weight dtype"))?;
        let (dims_tr, bytes_tr) = transpose_raw_bytes(raw_w, w.dims(), &w_perm_usize, elem_b)
            .ok_or_else(|| {
                unsupported(backend, node, "failed to transpose ConvTranspose weights")
            })?;
        LoweredTensor::StaticConstant {
            name: format!("qnn_{id}_tconv_w"),
            data_type: w.data_type(),
            dims: dims_tr,
            quant: QuantEncoding::None,
            bytes: bytes_tr,
        }
    } else {
        let dims_tr: Vec<u32> = w_perm_usize.iter().map(|&p| w.dims()[p]).collect();
        let w_tr = LoweredTensor::Internal {
            name: format!("qnn_{id}_tconv_w"),
            data_type: w.data_type(),
            dims: dims_tr,
            quant: QuantEncoding::None,
        };
        emit_transpose(
            &mut ops,
            format!("qnn_{id}_TConv_WTranspose"),
            w,
            &w_perm_u32,
            w_tr.clone(),
        );
        w_tr
    };

    let mut inputs = vec![x_nhwc, w_qnn];
    if let Some(b_vid) = node.inputs().get(2).copied().flatten() {
        inputs.push(make_tensor(backend, graph, node, b_vid)?);
    }
    let y_nhwc = LoweredTensor::Internal {
        name: format!("qnn_{id}_tconv_y_nhwc"),
        data_type: y.data_type(),
        dims: y_nhwc_dims,
        quant: QuantEncoding::None,
    };
    let qnn_op_type = if spatial == 2 {
        "TransposeConv2d"
    } else {
        "TransposeConv1d"
    };
    let tconv_params = if spatial == 1 {
        vec![
            QnnParamSpec::ScalarU32 {
                name: "stride",
                value: strides[0],
            },
            QnnParamSpec::TensorU32 {
                name: "pad_amount",
                dims: vec![2],
                values: pad_amount,
            },
            QnnParamSpec::ScalarU32 {
                name: "output_padding",
                value: output_padding[0],
            },
            QnnParamSpec::ScalarU32 {
                name: "group",
                value: group,
            },
        ]
    } else {
        vec![
            QnnParamSpec::TensorU32 {
                name: "stride",
                dims: vec![spatial as u32],
                values: strides,
            },
            QnnParamSpec::TensorU32 {
                name: "pad_amount",
                dims: vec![spatial as u32, 2],
                values: pad_amount,
            },
            QnnParamSpec::TensorU32 {
                name: "output_padding",
                dims: vec![spatial as u32],
                values: output_padding,
            },
            QnnParamSpec::ScalarU32 {
                name: "group",
                value: group,
            },
        ]
    };
    ops.push(LoweredQnnOp {
        name: format!("qnn_{id}_{qnn_op_type}"),
        qnn_op_type,
        params: tconv_params,
        inputs,
        outputs: vec![y_nhwc.clone()],
    });
    emit_transpose(
        &mut ops,
        format!("qnn_{id}_TConv_OutTranspose"),
        y_nhwc,
        &out_perm,
        y,
    );
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops,
    })
}

/// Lower standard ONNX `MaxPool` / `AveragePool` (2D NCHW) to QNN `PoolMax2d` / `PoolAvg2d`.
fn lower_pool_2d(backend: QnnBackendKind, graph: &Graph, node: &Node) -> Result<LoweredUnit> {
    let x = make_tensor(backend, graph, node, req_input(backend, node, 0)?)?;
    let y = make_tensor(backend, graph, node, req_output(backend, node, 0)?)?;
    if x.dims().len() != 4 {
        return Err(unsupported(
            backend,
            node,
            format!(
                "{} currently lowers 4D NCHW inputs; got rank {}",
                node.op_type,
                x.dims().len()
            ),
        ));
    }
    let kernel_shape = read_int_attr_vec(node, "kernel_shape", 1, 2)?;
    if kernel_shape.len() != 2 {
        return Err(unsupported(
            backend,
            node,
            format!("expected 2D kernel_shape, got {kernel_shape:?}"),
        ));
    }
    let strides = read_int_attr_vec(node, "strides", 1, 2)?;
    let dilations = read_int_attr_vec(node, "dilations", 1, 2)?;
    if dilations.iter().any(|&d| d != 1) {
        return Err(unsupported(
            backend,
            node,
            format!(
                "{} with dilations {dilations:?} != [1, 1] is not supported by QNN PoolMax2d/PoolAvg2d",
                node.op_type
            ),
        ));
    }
    let pad_amount =
        resolve_spatial_pad_amount(node, &x.dims()[2..], &kernel_shape, &strides, &dilations)?;
    let ceil_mode = node
        .attr("ceil_mode")
        .and_then(Attribute::as_int)
        .unwrap_or(0)
        != 0;

    let id = node.id().0;
    let x_nhwc = LoweredTensor::Internal {
        name: format!("qnn_{id}_pool_x_nhwc"),
        data_type: x.data_type(),
        dims: vec![x.dims()[0], x.dims()[2], x.dims()[3], x.dims()[1]],
        quant: QuantEncoding::None,
    };
    let y_nhwc = LoweredTensor::Internal {
        name: format!("qnn_{id}_pool_y_nhwc"),
        data_type: y.data_type(),
        dims: vec![y.dims()[0], y.dims()[2], y.dims()[3], y.dims()[1]],
        quant: QuantEncoding::None,
    };

    let mut ops = Vec::with_capacity(3);
    emit_transpose(
        &mut ops,
        format!("qnn_{id}_Pool_InTranspose"),
        x,
        &[0, 2, 3, 1],
        x_nhwc.clone(),
    );

    let (qnn_op_type, mut params) = if node.op_type == "MaxPool" {
        let rounding = if ceil_mode {
            QNN_OP_POOL_MAX_2D_ROUNDING_MODE_CEIL
        } else {
            QNN_OP_POOL_MAX_2D_ROUNDING_MODE_FLOOR
        };
        (
            "PoolMax2d",
            vec![
                QnnParamSpec::TensorU32 {
                    name: "filter_size",
                    dims: vec![2],
                    values: kernel_shape,
                },
                QnnParamSpec::TensorU32 {
                    name: "stride",
                    dims: vec![2],
                    values: strides,
                },
                QnnParamSpec::TensorU32 {
                    name: "pad_amount",
                    dims: vec![2, 2],
                    values: pad_amount,
                },
                QnnParamSpec::ScalarU32 {
                    name: "rounding_mode",
                    value: rounding,
                },
            ],
        )
    } else {
        let count_include_pad = node
            .attr("count_include_pad")
            .and_then(Attribute::as_int)
            .unwrap_or(0)
            != 0;
        let rounding = if ceil_mode {
            QNN_OP_POOL_AVG_2D_ROUNDING_MODE_CEIL
        } else {
            QNN_OP_POOL_AVG_2D_ROUNDING_MODE_FLOOR
        };
        (
            "PoolAvg2d",
            vec![
                QnnParamSpec::TensorU32 {
                    name: "filter_size",
                    dims: vec![2],
                    values: kernel_shape,
                },
                QnnParamSpec::TensorU32 {
                    name: "stride",
                    dims: vec![2],
                    values: strides,
                },
                QnnParamSpec::TensorU32 {
                    name: "pad_amount",
                    dims: vec![2, 2],
                    values: pad_amount,
                },
                QnnParamSpec::ScalarBool {
                    name: "count_pad_for_edges",
                    value: count_include_pad,
                },
                QnnParamSpec::ScalarU32 {
                    name: "rounding_mode",
                    value: rounding,
                },
            ],
        )
    };
    let _ = &mut params;
    ops.push(LoweredQnnOp {
        name: format!("qnn_{id}_{qnn_op_type}"),
        qnn_op_type,
        params,
        inputs: vec![x_nhwc],
        outputs: vec![y_nhwc.clone()],
    });
    emit_transpose(
        &mut ops,
        format!("qnn_{id}_Pool_OutTranspose"),
        y_nhwc,
        &[0, 3, 1, 2],
        y,
    );
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops,
    })
}

/// Lower `GlobalAveragePool` directly to `ReduceMean(axes=[2..rank], keep_dims=true)` (no layout transpose).
fn lower_global_avg_pool(
    backend: QnnBackendKind,
    graph: &Graph,
    node: &Node,
) -> Result<LoweredUnit> {
    let x = make_tensor(backend, graph, node, req_input(backend, node, 0)?)?;
    let y = make_tensor(backend, graph, node, req_output(backend, node, 0)?)?;
    if x.dims().len() < 3 {
        return Err(unsupported(
            backend,
            node,
            format!(
                "GlobalAveragePool requires rank >= 3, got {}",
                x.dims().len()
            ),
        ));
    }
    let axes: Vec<u32> = (2..x.dims().len() as u32).collect();
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops: vec![LoweredQnnOp {
            name: format!("qnn_{}_GlobalAveragePool_ReduceMean", node.id().0),
            qnn_op_type: "ReduceMean",
            params: vec![
                QnnParamSpec::TensorU32 {
                    name: "axes",
                    dims: vec![axes.len() as u32],
                    values: axes,
                },
                QnnParamSpec::ScalarBool {
                    name: "keep_dims",
                    value: true,
                },
            ],
            inputs: vec![x],
            outputs: vec![y],
        }],
    })
}

/// Lower ONNX `BatchNormalization(X, scale, B, input_mean, input_var)` to QNN
/// `Batchnorm(in, weights, bias)` by folding `(scale, B, mean, var, eps)` into
/// affine per-channel `weights = scale / sqrt(var + eps)` and `bias = B - mean * weights`.
fn lower_batch_norm(
    backend: QnnBackendKind,
    graph: &Graph,
    node: &Node,
    resolver: Option<&dyn InitializerResolver>,
) -> Result<LoweredUnit> {
    let x = make_tensor(backend, graph, node, req_input(backend, node, 0)?)?;
    let y = make_tensor(backend, graph, node, req_output(backend, node, 0)?)?;
    let scale = read_const_f32_vec(graph, req_input(backend, node, 1)?, resolver)
        .ok_or_else(|| unsupported(backend, node, "BatchNormalization scale must be constant"))?;
    let bias = read_const_f32_vec(graph, req_input(backend, node, 2)?, resolver)
        .ok_or_else(|| unsupported(backend, node, "BatchNormalization B must be constant"))?;
    let mean = read_const_f32_vec(graph, req_input(backend, node, 3)?, resolver)
        .ok_or_else(|| unsupported(backend, node, "BatchNormalization mean must be constant"))?;
    let var = read_const_f32_vec(graph, req_input(backend, node, 4)?, resolver)
        .ok_or_else(|| unsupported(backend, node, "BatchNormalization var must be constant"))?;
    let eps = node
        .attr("epsilon")
        .and_then(Attribute::as_float)
        .unwrap_or(1e-5);

    let c = scale.len();
    if bias.len() != c || mean.len() != c || var.len() != c {
        return Err(unsupported(
            backend,
            node,
            "BatchNormalization parameter channel lengths do not match",
        ));
    }
    let mut folded_w = Vec::with_capacity(c);
    let mut folded_b = Vec::with_capacity(c);
    for i in 0..c {
        let w_i = scale[i] / (var[i] + eps).sqrt();
        let b_i = bias[i] - mean[i] * w_i;
        folded_w.push(w_i);
        folded_b.push(b_i);
    }
    let w_bytes = encode_f32_vec_as_dtype(x.data_type(), &folded_w)
        .ok_or_else(|| unsupported(backend, node, "BatchNormalization requires FP16 or FP32"))?;
    let b_bytes = encode_f32_vec_as_dtype(x.data_type(), &folded_b)
        .ok_or_else(|| unsupported(backend, node, "BatchNormalization requires FP16 or FP32"))?;

    let id = node.id().0;
    let w_t = LoweredTensor::StaticConstant {
        name: format!("qnn_{id}_bn_w"),
        data_type: x.data_type(),
        dims: vec![c as u32],
        quant: QuantEncoding::None,
        bytes: w_bytes,
    };
    let b_t = LoweredTensor::StaticConstant {
        name: format!("qnn_{id}_bn_b"),
        data_type: x.data_type(),
        dims: vec![c as u32],
        quant: QuantEncoding::None,
        bytes: b_bytes,
    };

    let rank = x.dims().len();
    if rank == 4 || rank == 3 {
        let (in_perm, out_perm, nhwc_dims) = if rank == 4 {
            (
                vec![0u32, 2, 3, 1],
                vec![0u32, 3, 1, 2],
                vec![x.dims()[0], x.dims()[2], x.dims()[3], x.dims()[1]],
            )
        } else {
            (
                vec![0u32, 2, 1],
                vec![0u32, 2, 1],
                vec![x.dims()[0], x.dims()[2], x.dims()[1]],
            )
        };
        let x_nhwc = LoweredTensor::Internal {
            name: format!("qnn_{id}_bn_x_nhwc"),
            data_type: x.data_type(),
            dims: nhwc_dims.clone(),
            quant: QuantEncoding::None,
        };
        let y_nhwc = LoweredTensor::Internal {
            name: format!("qnn_{id}_bn_y_nhwc"),
            data_type: y.data_type(),
            dims: nhwc_dims,
            quant: QuantEncoding::None,
        };
        let mut ops = Vec::with_capacity(3);
        emit_transpose(
            &mut ops,
            format!("qnn_{id}_BN_InTranspose"),
            x,
            &in_perm,
            x_nhwc.clone(),
        );
        ops.push(LoweredQnnOp {
            name: format!("qnn_{id}_Batchnorm"),
            qnn_op_type: "Batchnorm",
            params: Vec::new(),
            inputs: vec![x_nhwc, w_t, b_t],
            outputs: vec![y_nhwc.clone()],
        });
        emit_transpose(
            &mut ops,
            format!("qnn_{id}_BN_OutTranspose"),
            y_nhwc,
            &out_perm,
            y,
        );
        Ok(LoweredUnit {
            consumed_nodes: vec![node.id()],
            ops,
        })
    } else {
        Ok(LoweredUnit {
            consumed_nodes: vec![node.id()],
            ops: vec![LoweredQnnOp {
                name: format!("qnn_{id}_Batchnorm"),
                qnn_op_type: "Batchnorm",
                params: Vec::new(),
                inputs: vec![x, w_t, b_t],
                outputs: vec![y],
            }],
        })
    }
}

/// Lower ONNX `InstanceNormalization` (3D/4D) to QNN `InstanceNorm` with NCL/NCHW<->NLC/NHWC transposes.
fn lower_instance_norm(backend: QnnBackendKind, graph: &Graph, node: &Node) -> Result<LoweredUnit> {
    let x = make_tensor(backend, graph, node, req_input(backend, node, 0)?)?;
    let scale = make_tensor(backend, graph, node, req_input(backend, node, 1)?)?;
    let bias = make_tensor(backend, graph, node, req_input(backend, node, 2)?)?;
    let y = make_tensor(backend, graph, node, req_output(backend, node, 0)?)?;
    let eps = node
        .attr("epsilon")
        .and_then(Attribute::as_float)
        .unwrap_or(1e-5);
    let rank = x.dims().len();
    if rank != 3 && rank != 4 {
        return Err(unsupported(
            backend,
            node,
            format!("InstanceNormalization expects rank 3 or 4, got {rank}"),
        ));
    }
    let id = node.id().0;
    let (in_perm, out_perm, nhwc_dims) = if rank == 4 {
        (
            vec![0u32, 2, 3, 1],
            vec![0u32, 3, 1, 2],
            vec![x.dims()[0], x.dims()[2], x.dims()[3], x.dims()[1]],
        )
    } else {
        (
            vec![0u32, 2, 1],
            vec![0u32, 2, 1],
            vec![x.dims()[0], x.dims()[2], x.dims()[1]],
        )
    };
    let x_nhwc = LoweredTensor::Internal {
        name: format!("qnn_{id}_inorm_x_nhwc"),
        data_type: x.data_type(),
        dims: nhwc_dims.clone(),
        quant: QuantEncoding::None,
    };
    let y_nhwc = LoweredTensor::Internal {
        name: format!("qnn_{id}_inorm_y_nhwc"),
        data_type: y.data_type(),
        dims: nhwc_dims,
        quant: QuantEncoding::None,
    };
    let mut ops = Vec::with_capacity(3);
    emit_transpose(
        &mut ops,
        format!("qnn_{id}_INorm_InTranspose"),
        x,
        &in_perm,
        x_nhwc.clone(),
    );
    ops.push(LoweredQnnOp {
        name: format!("qnn_{id}_InstanceNorm"),
        qnn_op_type: "InstanceNorm",
        params: vec![
            QnnParamSpec::ScalarF32 {
                name: "epsilon",
                value: eps,
            },
            QnnParamSpec::ScalarU32 {
                name: "mode",
                value: QNN_OP_INSTANCE_NORM_MODE_MU_SIGMA,
            },
            QnnParamSpec::ScalarBool {
                name: "normalize_variance",
                value: true,
            },
            QnnParamSpec::ScalarU32 {
                name: "region",
                value: QNN_OP_INSTANCE_NORM_REGION_ACROSS_SPATIAL,
            },
        ],
        inputs: vec![x_nhwc, scale, bias],
        outputs: vec![y_nhwc.clone()],
    });
    emit_transpose(
        &mut ops,
        format!("qnn_{id}_INorm_OutTranspose"),
        y_nhwc,
        &out_perm,
        y,
    );
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops,
    })
}

/// Lower 4D NCHW ONNX `Resize` (nearest or linear) to QNN `Resize` in NHWC layout.
fn lower_resize(
    backend: QnnBackendKind,
    graph: &Graph,
    node: &Node,
    resolver: Option<&dyn InitializerResolver>,
) -> Result<LoweredUnit> {
    let x = make_tensor(backend, graph, node, req_input(backend, node, 0)?)?;
    let y = make_tensor(backend, graph, node, req_output(backend, node, 0)?)?;
    if x.dims().len() != 4 || y.dims().len() != 4 {
        return Err(unsupported(
            backend,
            node,
            format!(
                "Resize currently lowers 4D NCHW tensors; got rank {}",
                x.dims().len()
            ),
        ));
    }
    // QNN `Resize` infers resize ratios from `(input_dims, output_dims)` only: reject
    // non-constant `scales`/`sizes`, non-unity batch/channel scaling, or fractional `scales`
    // that do not match `output_dim / input_dim` exactly.
    if let Some(scales_vid) = node.inputs().get(2).copied().flatten() {
        let scales = read_const_f32_vec(graph, scales_vid, resolver).ok_or_else(|| {
            unsupported(
                backend,
                node,
                "Resize with non-constant runtime `scales` is not supported",
            )
        })?;
        if !scales.is_empty() {
            if scales.len() != 4 {
                return Err(unsupported(
                    backend,
                    node,
                    format!("Resize expected 4-element `scales`, got {}", scales.len()),
                ));
            }
            for (dim_idx, &sc) in scales.iter().enumerate() {
                let ratio = y.dims()[dim_idx] as f32 / x.dims()[dim_idx].max(1) as f32;
                if (sc - ratio).abs() > 1e-4 {
                    return Err(unsupported(
                        backend,
                        node,
                        format!(
                            "Resize scale[{dim_idx}]={sc} does not match output/input ratio {ratio} required by QNN Resize"
                        ),
                    ));
                }
            }
        }
    }
    if let Some(sizes_vid) = node.inputs().get(3).copied().flatten() {
        let sizes = read_const_i64_vec(graph, sizes_vid, resolver).ok_or_else(|| {
            unsupported(
                backend,
                node,
                "Resize with non-constant runtime `sizes` is not supported",
            )
        })?;
        if !sizes.is_empty()
            && (sizes.len() != 4
                || sizes
                    .iter()
                    .enumerate()
                    .any(|(i, &sz)| sz != y.dims()[i] as i64))
        {
            return Err(unsupported(
                backend,
                node,
                format!(
                    "Resize `sizes` {sizes:?} do not match static output dims {:?}",
                    y.dims()
                ),
            ));
        }
    }
    if x.dims()[0] != y.dims()[0] || x.dims()[1] != y.dims()[1] {
        return Err(unsupported(
            backend,
            node,
            "Resize only supports spatial H/W resizing (batch and channel dims must match)",
        ));
    }
    let interp_mode = match node
        .attr("mode")
        .and_then(Attribute::as_str)
        .unwrap_or("nearest")
    {
        "nearest" => QNN_OP_RESIZE_INTERPOLATION_MODE_NEAREST,
        "linear" => QNN_OP_RESIZE_INTERPOLATION_MODE_LINEAR,
        other => {
            return Err(unsupported(
                backend,
                node,
                format!("Resize mode '{other}' is not supported (expected nearest or linear)"),
            ));
        }
    };
    let transform_mode = match node
        .attr("coordinate_transformation_mode")
        .and_then(Attribute::as_str)
        .unwrap_or("half_pixel")
    {
        "half_pixel" => QNN_OP_RESIZE_TRANSFORMATION_MODE_HALF_PIXEL,
        "pytorch_half_pixel" => QNN_OP_RESIZE_TRANSFORMATION_MODE_PYTORCH_HALF_PIXEL,
        "align_corners" => QNN_OP_RESIZE_TRANSFORMATION_MODE_ALIGN_CORNERS,
        "asymmetric" => QNN_OP_RESIZE_TRANSFORMATION_MODE_ASYMMETRIC,
        other => {
            return Err(unsupported(
                backend,
                node,
                format!("Resize coordinate_transformation_mode '{other}' is not supported"),
            ));
        }
    };
    let nearest_mode = match node
        .attr("nearest_mode")
        .and_then(Attribute::as_str)
        .unwrap_or("round_prefer_floor")
    {
        "round_prefer_floor" => QNN_OP_RESIZE_NEAREST_MODE_ROUND_PREFER_FLOOR,
        "round_prefer_ceil" => QNN_OP_RESIZE_NEAREST_MODE_ROUND_PREFER_CEIL,
        "floor" => QNN_OP_RESIZE_NEAREST_MODE_FLOOR,
        "ceil" => QNN_OP_RESIZE_NEAREST_MODE_CEIL,
        _ => QNN_OP_RESIZE_NEAREST_MODE_ROUND_PREFER_FLOOR,
    };
    let exclude_outside = node
        .attr("exclude_outside")
        .and_then(Attribute::as_int)
        .unwrap_or(0)
        != 0;

    let id = node.id().0;
    let x_nhwc = LoweredTensor::Internal {
        name: format!("qnn_{id}_resize_x_nhwc"),
        data_type: x.data_type(),
        dims: vec![x.dims()[0], x.dims()[2], x.dims()[3], x.dims()[1]],
        quant: QuantEncoding::None,
    };
    let y_nhwc = LoweredTensor::Internal {
        name: format!("qnn_{id}_resize_y_nhwc"),
        data_type: y.data_type(),
        dims: vec![y.dims()[0], y.dims()[2], y.dims()[3], y.dims()[1]],
        quant: QuantEncoding::None,
    };
    let mut ops = Vec::with_capacity(3);
    emit_transpose(
        &mut ops,
        format!("qnn_{id}_Resize_InTranspose"),
        x,
        &[0, 2, 3, 1],
        x_nhwc.clone(),
    );
    let mut params = vec![
        QnnParamSpec::ScalarBool {
            name: "exclude_outside",
            value: exclude_outside,
        },
        QnnParamSpec::ScalarU32 {
            name: "transformation_mode",
            value: transform_mode,
        },
        QnnParamSpec::ScalarU32 {
            name: "interpolation_mode",
            value: interp_mode,
        },
    ];
    if interp_mode == QNN_OP_RESIZE_INTERPOLATION_MODE_NEAREST {
        params.push(QnnParamSpec::ScalarU32 {
            name: "nearest_mode",
            value: nearest_mode,
        });
    }
    ops.push(LoweredQnnOp {
        name: format!("qnn_{id}_Resize"),
        qnn_op_type: "Resize",
        params,
        inputs: vec![x_nhwc],
        outputs: vec![y_nhwc.clone()],
    });
    emit_transpose(
        &mut ops,
        format!("qnn_{id}_Resize_OutTranspose"),
        y_nhwc,
        &[0, 3, 1, 2],
        y,
    );
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops,
    })
}

/// Lower standard ONNX `Pad` (`constant`, `reflect`, `edge`) to QNN `Pad`.
fn lower_pad(
    backend: QnnBackendKind,
    graph: &Graph,
    node: &Node,
    resolver: Option<&dyn InitializerResolver>,
) -> Result<LoweredUnit> {
    let x = make_tensor(backend, graph, node, req_input(backend, node, 0)?)?;
    let y = make_tensor(backend, graph, node, req_output(backend, node, 0)?)?;
    let rank = x.dims().len();
    let pads_i64 = read_const_i64_vec(graph, req_input(backend, node, 1)?, resolver)
        .ok_or_else(|| unsupported(backend, node, "Pad 'pads' input must be a constant"))?;
    if pads_i64.len() != rank * 2 {
        return Err(unsupported(
            backend,
            node,
            format!(
                "Pad expects {} entries for rank {rank}, got {}",
                rank * 2,
                pads_i64.len()
            ),
        ));
    }
    let mut pad_amount = Vec::with_capacity(rank * 2);
    for i in 0..rank {
        let head = u32::try_from(pads_i64[i])
            .map_err(|_| unsupported(backend, node, "Pad requires non-negative pad amounts"))?;
        let tail = u32::try_from(pads_i64[i + rank])
            .map_err(|_| unsupported(backend, node, "Pad requires non-negative pad amounts"))?;
        pad_amount.push(head);
        pad_amount.push(tail);
    }
    let scheme = match node
        .attr("mode")
        .and_then(Attribute::as_str)
        .unwrap_or("constant")
    {
        "constant" => QNN_OP_PAD_SCHEME_CONSTANT,
        "reflect" => QNN_OP_PAD_SCHEME_MIRROR_REFLECT,
        "edge" => QNN_OP_PAD_SCHEME_EDGE,
        other => {
            return Err(unsupported(
                backend,
                node,
                format!("Pad mode '{other}' is not supported"),
            ));
        }
    };
    let const_val = match node.inputs().get(2).copied().flatten() {
        Some(vid) => read_const_f32_vec(graph, vid, resolver)
            .and_then(|v| v.first().copied())
            .ok_or_else(|| {
                unsupported(
                    backend,
                    node,
                    "Pad `constant_value` input must be a constant scalar (runtime fill value is not supported)",
                )
            })?,
        None => 0.0,
    };

    let mut params = vec![
        QnnParamSpec::ScalarU32 {
            name: "scheme",
            value: scheme,
        },
        QnnParamSpec::TensorU32 {
            name: "pad_amount",
            dims: vec![rank as u32, 2],
            values: pad_amount,
        },
    ];
    if scheme == QNN_OP_PAD_SCHEME_CONSTANT {
        params.push(QnnParamSpec::ScalarF32 {
            name: "pad_constant_value",
            value: const_val,
        });
    }
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops: vec![LoweredQnnOp {
            name: format!("qnn_{}_Pad", node.id().0),
            qnn_op_type: "Pad",
            params,
            inputs: vec![x],
            outputs: vec![y],
        }],
    })
}

/// Lower standard ONNX `Clip(X, [min], [max])` to QNN `ReluMinMax(min_value, max_value)`.
fn lower_clip(
    backend: QnnBackendKind,
    graph: &Graph,
    node: &Node,
    resolver: Option<&dyn InitializerResolver>,
) -> Result<LoweredUnit> {
    let x = make_tensor(backend, graph, node, req_input(backend, node, 0)?)?;
    let y = make_tensor(backend, graph, node, req_output(backend, node, 0)?)?;
    let min_val = match node.inputs().get(1).copied().flatten() {
        Some(vid) => read_const_f32_vec(graph, vid, resolver)
            .and_then(|v| v.first().copied())
            .ok_or_else(|| {
                unsupported(backend, node, "Clip 'min' input must be a constant scalar")
            })?,
        None => node
            .attr("min")
            .and_then(Attribute::as_float)
            .unwrap_or(f32::MIN),
    };
    let max_val = match node.inputs().get(2).copied().flatten() {
        Some(vid) => read_const_f32_vec(graph, vid, resolver)
            .and_then(|v| v.first().copied())
            .ok_or_else(|| {
                unsupported(backend, node, "Clip 'max' input must be a constant scalar")
            })?,
        None => node
            .attr("max")
            .and_then(Attribute::as_float)
            .unwrap_or(f32::MAX),
    };
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops: vec![LoweredQnnOp {
            name: format!("qnn_{}_ReluMinMax", node.id().0),
            qnn_op_type: "ReluMinMax",
            params: vec![
                QnnParamSpec::ScalarF32 {
                    name: "min_value",
                    value: min_val,
                },
                QnnParamSpec::ScalarF32 {
                    name: "max_value",
                    value: max_val,
                },
            ],
            inputs: vec![x],
            outputs: vec![y],
        }],
    })
}

/// Lower `HardSigmoid(x)` (`clip(alpha * x + beta, 0, 1)`) to `Mul + Add + ReluMinMax`.
fn lower_hard_sigmoid(backend: QnnBackendKind, graph: &Graph, node: &Node) -> Result<LoweredUnit> {
    let x = make_tensor(backend, graph, node, req_input(backend, node, 0)?)?;
    let y = make_tensor(backend, graph, node, req_output(backend, node, 0)?)?;
    let alpha = node
        .attr("alpha")
        .and_then(Attribute::as_float)
        .unwrap_or(0.2);
    let beta = node
        .attr("beta")
        .and_then(Attribute::as_float)
        .unwrap_or(0.5);
    let alpha_bytes = encode_scalar_bytes(x.data_type(), alpha)
        .ok_or_else(|| unsupported(backend, node, "HardSigmoid requires FP16 or FP32"))?;
    let beta_bytes = encode_scalar_bytes(x.data_type(), beta)
        .ok_or_else(|| unsupported(backend, node, "HardSigmoid requires FP16 or FP32"))?;

    let id = node.id().0;
    let alpha_t = LoweredTensor::StaticConstant {
        name: format!("qnn_{id}_hsig_alpha"),
        data_type: x.data_type(),
        dims: vec![1],
        quant: QuantEncoding::None,
        bytes: alpha_bytes,
    };
    let beta_t = LoweredTensor::StaticConstant {
        name: format!("qnn_{id}_hsig_beta"),
        data_type: x.data_type(),
        dims: vec![1],
        quant: QuantEncoding::None,
        bytes: beta_bytes,
    };
    let scaled = LoweredTensor::Internal {
        name: format!("qnn_{id}_hsig_scaled"),
        data_type: x.data_type(),
        dims: x.dims().to_vec(),
        quant: QuantEncoding::None,
    };
    let shifted = LoweredTensor::Internal {
        name: format!("qnn_{id}_hsig_shifted"),
        data_type: x.data_type(),
        dims: x.dims().to_vec(),
        quant: QuantEncoding::None,
    };
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops: vec![
            LoweredQnnOp {
                name: format!("qnn_{id}_HardSigmoid_Mul"),
                qnn_op_type: "ElementWiseMultiply",
                params: Vec::new(),
                inputs: vec![x, alpha_t],
                outputs: vec![scaled.clone()],
            },
            LoweredQnnOp {
                name: format!("qnn_{id}_HardSigmoid_Add"),
                qnn_op_type: "ElementWiseAdd",
                params: Vec::new(),
                inputs: vec![scaled, beta_t],
                outputs: vec![shifted.clone()],
            },
            LoweredQnnOp {
                name: format!("qnn_{id}_HardSigmoid_Clip"),
                qnn_op_type: "ReluMinMax",
                params: vec![
                    QnnParamSpec::ScalarF32 {
                        name: "min_value",
                        value: 0.0,
                    },
                    QnnParamSpec::ScalarF32 {
                        name: "max_value",
                        value: 1.0,
                    },
                ],
                inputs: vec![shifted],
                outputs: vec![y],
            },
        ],
    })
}

/// Lower `LeakyRelu(x, alpha)` to QNN `Prelu(x, coeff=[alpha])`.
fn lower_leaky_relu(backend: QnnBackendKind, graph: &Graph, node: &Node) -> Result<LoweredUnit> {
    let x = make_tensor(backend, graph, node, req_input(backend, node, 0)?)?;
    let y = make_tensor(backend, graph, node, req_output(backend, node, 0)?)?;
    let alpha = node
        .attr("alpha")
        .and_then(Attribute::as_float)
        .unwrap_or(0.01);
    let bytes = encode_scalar_bytes(x.data_type(), alpha)
        .ok_or_else(|| unsupported(backend, node, "LeakyRelu requires FP16 or FP32"))?;
    let coeff = LoweredTensor::StaticConstant {
        name: format!("qnn_{}_lrelu_alpha", node.id().0),
        data_type: x.data_type(),
        dims: vec![1],
        quant: QuantEncoding::None,
        bytes,
    };
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops: vec![LoweredQnnOp {
            name: format!("qnn_{}_Prelu", node.id().0),
            qnn_op_type: "Prelu",
            params: Vec::new(),
            inputs: vec![x, coeff],
            outputs: vec![y],
        }],
    })
}

/// Lower `ArgMax` / `ArgMin` to QNN `Argmax` / `Argmin` (casting `UINT_32` -> `INT_64` when needed).
fn lower_argmax_argmin(backend: QnnBackendKind, graph: &Graph, node: &Node) -> Result<LoweredUnit> {
    let x = make_tensor(backend, graph, node, req_input(backend, node, 0)?)?;
    let y = make_tensor(backend, graph, node, req_output(backend, node, 0)?)?;
    let axis = node.attr("axis").and_then(Attribute::as_int).unwrap_or(0);
    let norm_axis = normalize_axis(axis, x.dims().len(), &node_name(node))?;
    let keep_dims = node
        .attr("keepdims")
        .and_then(Attribute::as_int)
        .unwrap_or(1)
        != 0;
    let qnn_op_type = if node.op_type == "ArgMax" {
        "Argmax"
    } else {
        "Argmin"
    };
    let params = vec![
        QnnParamSpec::ScalarU32 {
            name: "axis",
            value: norm_axis,
        },
        QnnParamSpec::ScalarBool {
            name: "keep_dims",
            value: keep_dims,
        },
    ];
    let id = node.id().0;
    if y.data_type() == QNN_DATATYPE_INT_64 {
        let u32_out = LoweredTensor::Internal {
            name: format!("qnn_{id}_{qnn_op_type}_u32"),
            data_type: QNN_DATATYPE_UINT_32,
            dims: y.dims().to_vec(),
            quant: QuantEncoding::None,
        };
        Ok(LoweredUnit {
            consumed_nodes: vec![node.id()],
            ops: vec![
                LoweredQnnOp {
                    name: format!("qnn_{id}_{qnn_op_type}"),
                    qnn_op_type,
                    params,
                    inputs: vec![x],
                    outputs: vec![u32_out.clone()],
                },
                LoweredQnnOp {
                    name: format!("qnn_{id}_{qnn_op_type}_CastI64"),
                    qnn_op_type: "Cast",
                    params: Vec::new(),
                    inputs: vec![u32_out],
                    outputs: vec![y],
                },
            ],
        })
    } else {
        Ok(LoweredUnit {
            consumed_nodes: vec![node.id()],
            ops: vec![LoweredQnnOp {
                name: format!("qnn_{id}_{qnn_op_type}"),
                qnn_op_type,
                params,
                inputs: vec![x],
                outputs: vec![y],
            }],
        })
    }
}

/// Lower `ReduceMax` / `ReduceMin` to QNN `ReduceMax` / `ReduceMin`.
fn lower_reduce_minmax(
    backend: QnnBackendKind,
    graph: &Graph,
    node: &Node,
    resolver: Option<&dyn InitializerResolver>,
) -> Result<LoweredUnit> {
    let x = make_tensor(backend, graph, node, req_input(backend, node, 0)?)?;
    let y = make_tensor(backend, graph, node, req_output(backend, node, 0)?)?;
    let keep_dims = node
        .attr("keepdims")
        .and_then(Attribute::as_int)
        .unwrap_or(1)
        != 0;
    let raw_axes: Vec<i64> = if let Some(axes_vid) = node.inputs().get(1).copied().flatten() {
        read_const_i64_vec(graph, axes_vid, resolver)
            .ok_or_else(|| unsupported(backend, node, "reduction axes must be a constant"))?
    } else if let Some(Attribute::Ints(ints)) = node.attr("axes") {
        ints.clone()
    } else {
        (0..x.dims().len() as i64).collect()
    };
    let axes = raw_axes
        .into_iter()
        .map(|a| normalize_axis(a, x.dims().len(), &node_name(node)))
        .collect::<Result<Vec<_>>>()?;
    let qnn_op_type = if node.op_type == "ReduceMax" {
        "ReduceMax"
    } else {
        "ReduceMin"
    };
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops: vec![LoweredQnnOp {
            name: format!("qnn_{}_{qnn_op_type}", node.id().0),
            qnn_op_type,
            params: vec![
                QnnParamSpec::TensorU32 {
                    name: "axes",
                    dims: vec![axes.len() as u32],
                    values: axes,
                },
                QnnParamSpec::ScalarBool {
                    name: "keep_dims",
                    value: keep_dims,
                },
            ],
            inputs: vec![x],
            outputs: vec![y],
        }],
    })
}

/// Lower `Expand(X, shape)` with static input/output shapes to optional `Reshape` + QNN `Tile`.
fn lower_expand(backend: QnnBackendKind, graph: &Graph, node: &Node) -> Result<LoweredUnit> {
    let x = make_tensor(backend, graph, node, req_input(backend, node, 0)?)?;
    let y = make_tensor(backend, graph, node, req_output(backend, node, 0)?)?;
    let in_dims = x.dims();
    let out_dims = y.dims();
    if in_dims.len() > out_dims.len() {
        return Err(unsupported(
            backend,
            node,
            format!(
                "Expand input rank {} exceeds output rank {}",
                in_dims.len(),
                out_dims.len()
            ),
        ));
    }
    let pad = out_dims.len() - in_dims.len();
    let mut padded_in = vec![1u32; pad];
    padded_in.extend_from_slice(in_dims);

    let mut multiples = Vec::with_capacity(out_dims.len());
    for (&idim, &odim) in padded_in.iter().zip(out_dims.iter()) {
        if idim == odim {
            multiples.push(1);
        } else if idim == 1 {
            multiples.push(odim);
        } else {
            return Err(unsupported(
                backend,
                node,
                format!("Expand incompatible broadcast dim {idim} -> {odim}"),
            ));
        }
    }

    let id = node.id().0;
    let mut ops = Vec::with_capacity(2);
    let tile_in = if pad > 0 {
        let reshaped = LoweredTensor::Internal {
            name: format!("qnn_{id}_expand_reshaped"),
            data_type: x.data_type(),
            dims: padded_in,
            quant: QuantEncoding::None,
        };
        ops.push(LoweredQnnOp {
            name: format!("qnn_{id}_Expand_Reshape"),
            qnn_op_type: "Reshape",
            params: Vec::new(),
            inputs: vec![x],
            outputs: vec![reshaped.clone()],
        });
        reshaped
    } else {
        x
    };
    ops.push(LoweredQnnOp {
        name: format!("qnn_{id}_Expand_Tile"),
        qnn_op_type: "Tile",
        params: vec![QnnParamSpec::TensorU32 {
            name: "multiples",
            dims: vec![multiples.len() as u32],
            values: multiples,
        }],
        inputs: vec![tile_in],
        outputs: vec![y],
    });
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops,
    })
}

/// Lower static-output `ConstantOfShape` to a static constant `Identity` so partitions
/// stay intact without falling back to CPU for constant masks/biases.
fn lower_constant_of_shape(
    backend: QnnBackendKind,
    graph: &Graph,
    node: &Node,
) -> Result<LoweredUnit> {
    let out_vid = req_output(backend, node, 0)?;
    let y = make_tensor(backend, graph, node, out_vid)?;
    let out_val = graph.value(out_vid);
    let numel: usize = y.dims().iter().map(|&d| d as usize).product();

    let elem_bytes: Vec<u8> = match node.attr("value") {
        Some(Attribute::Tensor(t)) => t.data.to_vec(),
        _ => match out_val.dtype() {
            DataType::Float32 => 0.0f32.to_le_bytes().to_vec(),
            DataType::Float16 => f32_to_f16_le(0.0).to_vec(),
            DataType::Int32 => 0i32.to_le_bytes().to_vec(),
            DataType::Int64 => 0i64.to_le_bytes().to_vec(),
            DataType::Uint8 => vec![0u8],
            DataType::Bool => vec![0u8],
            other => {
                return Err(unsupported(
                    backend,
                    node,
                    format!("ConstantOfShape unsupported dtype {other:?}"),
                ));
            }
        },
    };
    if elem_bytes.is_empty() {
        return Err(unsupported(
            backend,
            node,
            "ConstantOfShape value tensor was empty",
        ));
    }
    let mut filled = Vec::with_capacity(numel.saturating_mul(elem_bytes.len()));
    for _ in 0..numel {
        filled.extend_from_slice(&elem_bytes);
    }
    let c = LoweredTensor::StaticConstant {
        name: format!("qnn_{}_cos_val", node.id().0),
        data_type: y.data_type(),
        dims: y.dims().to_vec(),
        quant: QuantEncoding::None,
        bytes: filled,
    };
    Ok(LoweredUnit {
        consumed_nodes: vec![node.id()],
        ops: vec![LoweredQnnOp {
            name: format!("qnn_{}_ConstantOfShape_Identity", node.id().0),
            qnn_op_type: "Identity",
            params: Vec::new(),
            inputs: vec![c],
            outputs: vec![y],
        }],
    })
}
