//! Pure standard ONNX opset 21–29 -> Qualcomm QNN (`qti.aisw`) operator lowering.
//!
//! Deliberately supports **zero** `com.microsoft::MatMulNBits` and **zero**
//! `com.microsoft::GroupQueryAttention` operators: models use standard ONNX opset 21–29
//! ops (`DequantizeLinear-21..28`, `Attention-23..29`, `RMSNormalization-23..29`), and
//! quantized projections are fused internally inside [`qdq_fusion`].

pub mod attention;
pub mod multimodal;
pub mod qdq_fusion;

use std::collections::{HashMap, HashSet};
use std::ffi::CString;

use nxrt_ir::graph_rewrite::InitializerResolver;
use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, ValueId, WeightRef, as_static_shape};

use crate::config::{HtpPrecision, QnnBackendKind};
use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_DATATYPE_BOOL_8, QNN_DATATYPE_FLOAT_16, QNN_DATATYPE_FLOAT_32, QNN_DATATYPE_INT_4,
    QNN_DATATYPE_INT_8, QNN_DATATYPE_INT_16, QNN_DATATYPE_INT_32, QNN_DATATYPE_INT_64,
    QNN_DATATYPE_SFIXED_POINT_4, QNN_DATATYPE_SFIXED_POINT_8, QNN_DATATYPE_SFIXED_POINT_16,
    QNN_DATATYPE_UFIXED_POINT_4, QNN_DATATYPE_UFIXED_POINT_8, QNN_DATATYPE_UFIXED_POINT_16,
    QNN_DATATYPE_UINT_4, QNN_DATATYPE_UINT_8, QNN_DATATYPE_UINT_16, QNN_DATATYPE_UINT_32,
    QNN_DATATYPE_UINT_64, QNN_OP_PACKAGE_NAME_QTI_AISW, QNN_OPCONFIG_VERSION_1,
    QNN_PARAMTYPE_SCALAR, QNN_PARAMTYPE_TENSOR, QNN_TENSOR_TYPE_NATIVE, QNN_TENSOR_TYPE_STATIC,
    Qnn_DataType_t, Qnn_OpConfig_t, Qnn_OpConfig_t__bindgen_ty_1, Qnn_OpConfigV1_t, Qnn_Param_t,
    Qnn_Param_t__bindgen_ty_1, Qnn_Scalar_t, Qnn_Tensor_t, qnn_scalar_bool, qnn_scalar_f32,
    qnn_scalar_i32, qnn_scalar_u32, qnn_tensor_id,
};
use crate::runtime::QnnRuntime;
use crate::shared_context::{OwnedQnnTensor, QuantEncoding};

/// Owned QNN operator parameter specification (scalar or static parameter tensor).
#[derive(Clone, Debug, PartialEq)]
pub enum QnnParamSpec {
    ScalarBool {
        name: &'static str,
        value: bool,
    },
    ScalarU32 {
        name: &'static str,
        value: u32,
    },
    ScalarI32 {
        name: &'static str,
        value: i32,
    },
    ScalarF32 {
        name: &'static str,
        value: f32,
    },
    TensorU32 {
        name: &'static str,
        dims: Vec<u32>,
        values: Vec<u32>,
    },
    TensorI32 {
        name: &'static str,
        dims: Vec<u32>,
        values: Vec<i32>,
    },
}

/// Abstract tensor operand inside a lowered QNN micro-plan.
#[derive(Clone, Debug, PartialEq)]
pub enum LoweredTensor {
    /// Refers to a live ONNX `ValueId` (either graph boundary I/O, intermediate, or initializer).
    OnnxValue {
        value_id: ValueId,
        data_type: Qnn_DataType_t,
        dims: Vec<u32>,
        quant: QuantEncoding,
    },
    /// Synthetic internal intermediate tensor created during multi-op decomposition
    /// (e.g., `Silu` -> `Sigmoid` + `ElementWiseMultiply`, or opset 23 `Attention`).
    Internal {
        name: String,
        data_type: Qnn_DataType_t,
        dims: Vec<u32>,
        quant: QuantEncoding,
    },
    /// Static weight or constant tensor (eligible for `QnnSharedContext` `WeightId` deduplication).
    StaticConstant {
        name: String,
        data_type: Qnn_DataType_t,
        dims: Vec<u32>,
        quant: QuantEncoding,
        bytes: Vec<u8>,
    },
}

impl LoweredTensor {
    pub fn data_type(&self) -> Qnn_DataType_t {
        match self {
            Self::OnnxValue { data_type, .. }
            | Self::Internal { data_type, .. }
            | Self::StaticConstant { data_type, .. } => *data_type,
        }
    }

    pub fn dims(&self) -> &[u32] {
        match self {
            Self::OnnxValue { dims, .. }
            | Self::Internal { dims, .. }
            | Self::StaticConstant { dims, .. } => dims,
        }
    }

    pub fn quant(&self) -> &QuantEncoding {
        match self {
            Self::OnnxValue { quant, .. }
            | Self::Internal { quant, .. }
            | Self::StaticConstant { quant, .. } => quant,
        }
    }
}

/// One lowered `qti.aisw` QNN operation inside a lowering plan.
#[derive(Clone, Debug)]
pub struct LoweredQnnOp {
    pub name: String,
    pub qnn_op_type: &'static str,
    pub params: Vec<QnnParamSpec>,
    pub inputs: Vec<LoweredTensor>,
    pub outputs: Vec<LoweredTensor>,
}

/// Result of lowering one ONNX node (or a fused multi-node pattern such as QDQ MatMul).
#[derive(Clone, Debug)]
pub struct LoweredUnit {
    /// All ONNX `NodeId`s consumed by this lowered unit (for convex partitioning & fusion).
    pub consumed_nodes: Vec<NodeId>,
    /// Ordered `qti.aisw` QNN operations to validate and emit into the QNN graph.
    pub ops: Vec<LoweredQnnOp>,
}

/// Map an unquantized ONNX [`DataType`] to its exact QNN `Qnn_DataType_t`.
pub fn onnx_to_qnn_dtype(dtype: DataType) -> Option<Qnn_DataType_t> {
    match dtype {
        DataType::Float32 => Some(QNN_DATATYPE_FLOAT_32),
        DataType::Float16 => Some(QNN_DATATYPE_FLOAT_16),
        DataType::Int4 => Some(QNN_DATATYPE_INT_4),
        DataType::Uint4 => Some(QNN_DATATYPE_UINT_4),
        DataType::Int8 => Some(QNN_DATATYPE_INT_8),
        DataType::Uint8 => Some(QNN_DATATYPE_UINT_8),
        DataType::Int16 => Some(QNN_DATATYPE_INT_16),
        DataType::Uint16 => Some(QNN_DATATYPE_UINT_16),
        DataType::Int32 => Some(QNN_DATATYPE_INT_32),
        DataType::Uint32 => Some(QNN_DATATYPE_UINT_32),
        DataType::Int64 => Some(QNN_DATATYPE_INT_64),
        DataType::Uint64 => Some(QNN_DATATYPE_UINT_64),
        DataType::Bool => Some(QNN_DATATYPE_BOOL_8),
        _ => None,
    }
}

/// Map a quantized ONNX integer [`DataType`] to its fixed-point QNN `Qnn_DataType_t`.
pub fn onnx_to_qnn_fixed_point_dtype(dtype: DataType) -> Option<Qnn_DataType_t> {
    match dtype {
        DataType::Int4 => Some(QNN_DATATYPE_SFIXED_POINT_4),
        DataType::Uint4 => Some(QNN_DATATYPE_UFIXED_POINT_4),
        DataType::Int8 => Some(QNN_DATATYPE_SFIXED_POINT_8),
        DataType::Uint8 => Some(QNN_DATATYPE_UFIXED_POINT_8),
        DataType::Int16 => Some(QNN_DATATYPE_SFIXED_POINT_16),
        DataType::Uint16 => Some(QNN_DATATYPE_UFIXED_POINT_16),
        _ => None,
    }
}

/// Extract static `Vec<u32>` dimensions for an ONNX `ValueId`, rejecting dynamic shapes
/// with an actionable error.
pub fn require_static_dims(
    backend: QnnBackendKind,
    graph: &Graph,
    value_id: ValueId,
) -> Result<Vec<u32>> {
    let val = graph.value(value_id);
    let name = val
        .name
        .as_deref()
        .map(str::to_owned)
        .unwrap_or_else(|| format!("v{}", value_id.0));
    let Some(dims) = as_static_shape(val.shape()) else {
        return Err(QnnError::DynamicShapeUnsupported {
            backend,
            tensor: name,
            shape: format!("{:?}", val.shape()),
        });
    };
    dims.into_iter()
        .map(|d| {
            u32::try_from(d).map_err(|_| QnnError::InvalidConfig {
                field: "tensor.dims",
                reason: format!("dimension {d} of tensor '{name}' exceeds u32::MAX"),
            })
        })
        .collect()
}

/// Read raw bytes of a constant initializer `ValueId` from `graph` (supporting both inline
/// `TensorData` and external `WeightRef` resolved via `InitializerResolver`).
pub fn read_initializer_bytes<'a>(
    graph: &'a Graph,
    value_id: ValueId,
    resolver: Option<&'a dyn InitializerResolver>,
) -> Option<&'a [u8]> {
    let weight = graph.initializers().get(&value_id)?;
    match weight {
        WeightRef::Inline(td) => Some(&td.data),
        WeightRef::External { .. } => resolver?.bytes(weight),
        WeightRef::Unresolved { .. } => None,
    }
}

fn broadcast_scalar_constant(
    graph: &Graph,
    resolver: Option<&dyn InitializerResolver>,
    tensor: LoweredTensor,
    output_rank: usize,
) -> LoweredTensor {
    // Broadcasting into a nonscalar output cannot distinguish a scalar from
    // a one-element vector. Keep this view local to the broadcast operand:
    // other consumers may, for example, require scalar Gather indices.
    if let LoweredTensor::OnnxValue {
        value_id,
        data_type,
        dims,
        quant: QuantEncoding::None,
    } = &tensor
        && output_rank != 0
        && dims.is_empty()
        && graph.is_constant_initializer(*value_id)
        && let Some(bytes) = read_initializer_bytes(graph, *value_id, resolver)
    {
        return LoweredTensor::StaticConstant {
            name: format!("broadcast_scalar_v{}", value_id.0),
            data_type: *data_type,
            dims: vec![1],
            quant: QuantEncoding::None,
            bytes: bytes.to_vec(),
        };
    }
    tensor
}

/// Read a constant 1-D or scalar `i64` / `i32` initializer as `Vec<i64>`.
pub fn read_const_i64_vec(
    graph: &Graph,
    value_id: ValueId,
    resolver: Option<&dyn InitializerResolver>,
) -> Option<Vec<i64>> {
    let dtype = graph.value(value_id).dtype();
    let bytes = read_initializer_bytes(graph, value_id, resolver)?;
    match dtype {
        DataType::Int64 => Some(
            bytes
                .chunks_exact(8)
                .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        DataType::Int32 => Some(
            bytes
                .chunks_exact(4)
                .map(|c| i64::from(i32::from_le_bytes(c.try_into().unwrap())))
                .collect(),
        ),
        _ => None,
    }
}

/// Read a constant `f32` or `f16` initializer as `Vec<f32>`.
pub fn read_const_f32_vec(
    graph: &Graph,
    value_id: ValueId,
    resolver: Option<&dyn InitializerResolver>,
) -> Option<Vec<f32>> {
    let dtype = graph.value(value_id).dtype();
    let bytes = read_initializer_bytes(graph, value_id, resolver)?;
    match dtype {
        DataType::Float32 => Some(
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        DataType::Float16 => Some(
            bytes
                .chunks_exact(2)
                .map(|c| f16_le_to_f32([c[0], c[1]]))
                .collect(),
        ),
        _ => None,
    }
}

/// Pure-Rust IEEE-754 binary16 -> binary32 conversion (no inline asm, Miri-compatible).
pub(crate) fn f16_le_to_f32(bytes: [u8; 2]) -> f32 {
    let bits = u16::from_le_bytes(bytes);
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal f16 -> normal f32.
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Read a constant integer/quantized zero-point initializer as `Vec<i32>`.
pub fn read_const_zp_i32_vec(
    graph: &Graph,
    value_id: ValueId,
    resolver: Option<&dyn InitializerResolver>,
) -> Option<Vec<i32>> {
    let dtype = graph.value(value_id).dtype();
    let bytes = read_initializer_bytes(graph, value_id, resolver)?;
    let numel: usize = as_static_shape(graph.value(value_id).shape())?
        .into_iter()
        .product();
    match dtype {
        DataType::Int8 => Some(
            bytes
                .iter()
                .take(numel)
                .map(|&b| i32::from(b as i8))
                .collect(),
        ),
        DataType::Uint8 => Some(bytes.iter().take(numel).map(|&b| i32::from(b)).collect()),
        DataType::Int16 => Some(
            bytes
                .chunks_exact(2)
                .take(numel)
                .map(|c| i32::from(i16::from_le_bytes(c.try_into().unwrap())))
                .collect(),
        ),
        DataType::Uint16 => Some(
            bytes
                .chunks_exact(2)
                .take(numel)
                .map(|c| i32::from(u16::from_le_bytes(c.try_into().unwrap())))
                .collect(),
        ),
        DataType::Int32 => Some(
            bytes
                .chunks_exact(4)
                .take(numel)
                .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
        ),
        DataType::Int4 => {
            let mut out = Vec::with_capacity(numel);
            for idx in 0..numel {
                let byte = bytes.get(idx / 2).copied()?;
                let raw = if idx % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                // Sign-extend 4-bit two's complement to i32.
                let signed = if raw & 0x08 != 0 {
                    i32::from(raw) - 16
                } else {
                    i32::from(raw)
                };
                out.push(signed);
            }
            Some(out)
        }
        DataType::Uint4 => {
            let mut out = Vec::with_capacity(numel);
            for idx in 0..numel {
                let byte = bytes.get(idx / 2).copied()?;
                let raw = if idx % 2 == 0 { byte & 0x0F } else { byte >> 4 };
                out.push(i32::from(raw));
            }
            Some(out)
        }
        _ => None,
    }
}

/// Normalize a possibly negative ONNX axis into `0..rank`.
pub fn normalize_axis(axis: i64, rank: usize, node_name: &str) -> Result<u32> {
    let rank_i64 = rank as i64;
    let norm = if axis < 0 { axis + rank_i64 } else { axis };
    if norm < 0 || norm >= rank_i64 {
        return Err(QnnError::InvalidConfig {
            field: "axis",
            reason: format!("axis {axis} out of range for rank {rank} on node '{node_name}'"),
        });
    }
    Ok(norm as u32)
}

/// Pinned FFI owner for one `Qnn_OpConfig_t`, ensuring every C pointer remains valid
/// and unaliased throughout `QnnBackend_validateOpConfig` or `QnnGraph_addNode`.
pub struct OwnedQnnOpConfig {
    name: CString,
    package_name: CString,
    type_name: CString,
    param_names: Vec<CString>,
    param_scalars: Vec<Option<Qnn_Scalar_t>>,
    param_tensors: Vec<Option<OwnedQnnTensor>>,
    inputs: Vec<OwnedQnnTensor>,
    outputs: Vec<OwnedQnnTensor>,
}

impl OwnedQnnOpConfig {
    /// Construct a pinned `OwnedQnnOpConfig` from a [`LoweredQnnOp`] and pre-built
    /// input/output [`OwnedQnnTensor`]s.
    pub fn build(
        op: &LoweredQnnOp,
        inputs: Vec<OwnedQnnTensor>,
        outputs: Vec<OwnedQnnTensor>,
    ) -> Result<Self> {
        Self::build_named(&op.name, op, inputs, outputs)
    }

    pub(crate) fn build_named(
        op_name: &str,
        op: &LoweredQnnOp,
        inputs: Vec<OwnedQnnTensor>,
        outputs: Vec<OwnedQnnTensor>,
    ) -> Result<Self> {
        let name = CString::new(op_name).map_err(|_| QnnError::InvalidConfig {
            field: "op.name",
            reason: format!("op name '{op_name}' contains NUL"),
        })?;
        let package_name = CString::new(QNN_OP_PACKAGE_NAME_QTI_AISW).expect("static ASCII");
        let type_name = CString::new(op.qnn_op_type).map_err(|_| QnnError::InvalidConfig {
            field: "op.type_name",
            reason: format!("op type '{}' contains NUL", op.qnn_op_type),
        })?;

        let mut param_names = Vec::with_capacity(op.params.len());
        let mut param_scalars = Vec::with_capacity(op.params.len());
        let mut param_tensors = Vec::with_capacity(op.params.len());

        for (idx, param) in op.params.iter().enumerate() {
            match param {
                QnnParamSpec::ScalarBool { name, value } => {
                    param_names.push(CString::new(*name).expect("static ASCII"));
                    param_scalars.push(Some(qnn_scalar_bool(*value)));
                    param_tensors.push(None);
                }
                QnnParamSpec::ScalarU32 { name, value } => {
                    param_names.push(CString::new(*name).expect("static ASCII"));
                    param_scalars.push(Some(qnn_scalar_u32(*value)));
                    param_tensors.push(None);
                }
                QnnParamSpec::ScalarI32 { name, value } => {
                    param_names.push(CString::new(*name).expect("static ASCII"));
                    param_scalars.push(Some(qnn_scalar_i32(*value)));
                    param_tensors.push(None);
                }
                QnnParamSpec::ScalarF32 { name, value } => {
                    param_names.push(CString::new(*name).expect("static ASCII"));
                    param_scalars.push(Some(qnn_scalar_f32(*value)));
                    param_tensors.push(None);
                }
                QnnParamSpec::TensorU32 { name, dims, values } => {
                    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let tname = format!("{op_name}_param_{idx}_{name}");
                    param_names.push(CString::new(*name).expect("static ASCII"));
                    param_scalars.push(None);
                    param_tensors.push(Some(OwnedQnnTensor::new(
                        0,
                        &tname,
                        QNN_TENSOR_TYPE_STATIC,
                        QNN_DATATYPE_UINT_32,
                        dims,
                        &QuantEncoding::None,
                        Some(&bytes),
                    )?));
                }
                QnnParamSpec::TensorI32 { name, dims, values } => {
                    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
                    let tname = format!("{op_name}_param_{idx}_{name}");
                    param_names.push(CString::new(*name).expect("static ASCII"));
                    param_scalars.push(None);
                    param_tensors.push(Some(OwnedQnnTensor::new(
                        0,
                        &tname,
                        QNN_TENSOR_TYPE_STATIC,
                        QNN_DATATYPE_INT_32,
                        dims,
                        &QuantEncoding::None,
                        Some(&bytes),
                    )?));
                }
            }
        }

        Ok(Self {
            name,
            package_name,
            type_name,
            param_names,
            param_scalars,
            param_tensors,
            inputs,
            outputs,
        })
    }

    /// Register all `QNN_PARAMTYPE_TENSOR` parameter tensors in `graph_handle` via
    /// `QnnTensor_createGraphTensor` so their assigned IDs are known to `QnnGraph_addNode`.
    ///
    /// # Safety
    /// `graph_handle` must be a live, unfinalized QNN graph handle belonging to the backend
    /// that provided `create_graph_tensor`.
    pub unsafe fn register_param_tensors(
        &mut self,
        backend: QnnBackendKind,
        graph_handle: crate::ffi::Qnn_GraphHandle_t,
        create_graph_tensor: unsafe extern "C" fn(
            crate::ffi::Qnn_GraphHandle_t,
            *mut Qnn_Tensor_t,
        ) -> crate::ffi::Qnn_ErrorHandle_t,
    ) -> Result<()> {
        for (idx, maybe_tensor) in self.param_tensors.iter_mut().enumerate() {
            if let Some(tensor) = maybe_tensor.as_mut() {
                let mut raw = tensor.to_raw_tensor();
                // SAFETY: `tensor` remains pinned for the synchronous `create_graph_tensor` call.
                let status = unsafe { create_graph_tensor(graph_handle, &mut raw) };
                if status != crate::ffi::QNN_SUCCESS {
                    let pname = self.param_names[idx].to_string_lossy();
                    return Err(QnnError::from_status(
                        backend,
                        "QnnTensor_createGraphTensor(PARAM)",
                        status,
                        format!("op param '{pname}'"),
                    ));
                }
                // SAFETY: `raw` is V1 and updated with the backend-assigned tensor ID.
                let id = unsafe { qnn_tensor_id(&raw) };
                tensor.set_id(id);
            }
        }
        Ok(())
    }

    /// Invoke `f` with a live `Qnn_OpConfig_t` whose pointed-to arrays are pinned for the
    /// duration of `f`.
    pub fn with_raw_op_config<R>(&mut self, f: impl FnOnce(Qnn_OpConfig_t) -> R) -> R {
        let mut raw_params: Vec<Qnn_Param_t> = Vec::with_capacity(self.param_names.len());
        for i in 0..self.param_names.len() {
            if let Some(scalar) = self.param_scalars[i] {
                raw_params.push(Qnn_Param_t {
                    paramType: QNN_PARAMTYPE_SCALAR,
                    name: self.param_names[i].as_ptr(),
                    __bindgen_anon_1: Qnn_Param_t__bindgen_ty_1 {
                        scalarParam: scalar,
                    },
                });
            } else if let Some(tensor) = self.param_tensors[i].as_mut() {
                raw_params.push(Qnn_Param_t {
                    paramType: QNN_PARAMTYPE_TENSOR,
                    name: self.param_names[i].as_ptr(),
                    __bindgen_anon_1: Qnn_Param_t__bindgen_ty_1 {
                        tensorParam: tensor.to_raw_tensor(),
                    },
                });
            }
        }

        let mut raw_inputs: Vec<Qnn_Tensor_t> = self
            .inputs
            .iter_mut()
            .map(OwnedQnnTensor::to_raw_tensor)
            .collect();
        let mut raw_outputs: Vec<Qnn_Tensor_t> = self
            .outputs
            .iter_mut()
            .map(OwnedQnnTensor::to_raw_tensor)
            .collect();

        let op_cfg = Qnn_OpConfig_t {
            version: QNN_OPCONFIG_VERSION_1,
            __bindgen_anon_1: Qnn_OpConfig_t__bindgen_ty_1 {
                v1: Qnn_OpConfigV1_t {
                    name: self.name.as_ptr(),
                    packageName: self.package_name.as_ptr(),
                    typeName: self.type_name.as_ptr(),
                    numOfParams: raw_params.len() as u32,
                    params: if raw_params.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        raw_params.as_mut_ptr()
                    },
                    numOfInputs: raw_inputs.len() as u32,
                    inputTensors: if raw_inputs.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        raw_inputs.as_mut_ptr()
                    },
                    numOfOutputs: raw_outputs.len() as u32,
                    outputTensors: if raw_outputs.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        raw_outputs.as_mut_ptr()
                    },
                },
            },
        };
        f(op_cfg)
    }
}

/// Dynamically validate every QNN op in `unit` against the live backend using
/// `QnnBackend_validateOpConfig`.
pub fn validate_lowered_unit(
    runtime: &QnnRuntime,
    graph: &Graph,
    resolver: Option<&dyn InitializerResolver>,
    unit: &LoweredUnit,
) -> Result<()> {
    for op in &unit.ops {
        validate_single_lowered_op(runtime, graph, resolver, op)?;
    }
    Ok(())
}

/// Dynamically validate a single [`LoweredQnnOp`] via `QnnBackend_validateOpConfig`.
pub fn validate_single_lowered_op(
    runtime: &QnnRuntime,
    graph: &Graph,
    resolver: Option<&dyn InitializerResolver>,
    op: &LoweredQnnOp,
) -> Result<()> {
    if runtime.backend() == QnnBackendKind::Htp
        && runtime.config().htp.precision == HtpPrecision::PreserveFloat32
        && op.inputs.iter().chain(&op.outputs).any(|tensor| {
            tensor.data_type() == QNN_DATATYPE_FLOAT_32
                || matches!(tensor, LoweredTensor::OnnxValue { value_id, .. }
                    if graph.value(*value_id).dtype() == DataType::Float32)
        })
    {
        return Err(QnnError::UnsupportedOp {
            backend: runtime.backend(),
            node: op.name.clone(),
            domain: "qti.aisw".into(),
            op_type: op.qnn_op_type.into(),
            reason: "PreserveFloat32 leaves float32 tensor operands on CPU because QAIRT may use \
                     float16 arithmetic; enable CPU fallback or select Default if lower \
                     precision is acceptable"
                .into(),
        });
    }

    let build_validation_tensor =
        |t: &LoweredTensor, idx: usize, prefix: &str| -> Result<OwnedQnnTensor> {
            match t {
                LoweredTensor::OnnxValue {
                    value_id,
                    data_type,
                    dims,
                    quant,
                } => {
                    let bytes = read_initializer_bytes(graph, *value_id, resolver);
                    let ttype = if bytes.is_some() {
                        QNN_TENSOR_TYPE_STATIC
                    } else {
                        QNN_TENSOR_TYPE_NATIVE
                    };
                    OwnedQnnTensor::new(
                        0,
                        &format!("{}_{prefix}_{idx}", op.name),
                        ttype,
                        *data_type,
                        dims,
                        quant,
                        bytes,
                    )
                }
                LoweredTensor::Internal {
                    name,
                    data_type,
                    dims,
                    quant,
                } => OwnedQnnTensor::new(
                    0,
                    name,
                    QNN_TENSOR_TYPE_NATIVE,
                    *data_type,
                    dims,
                    quant,
                    None,
                ),
                LoweredTensor::StaticConstant {
                    name,
                    data_type,
                    dims,
                    quant,
                    bytes,
                } => OwnedQnnTensor::new(
                    0,
                    name,
                    QNN_TENSOR_TYPE_STATIC,
                    *data_type,
                    dims,
                    quant,
                    Some(bytes),
                ),
            }
        };

    let inputs = op
        .inputs
        .iter()
        .enumerate()
        .map(|(i, t)| build_validation_tensor(t, i, "in"))
        .collect::<Result<Vec<_>>>()?;
    let outputs = op
        .outputs
        .iter()
        .enumerate()
        .map(|(i, t)| build_validation_tensor(t, i, "out"))
        .collect::<Result<Vec<_>>>()?;

    let mut owned = OwnedQnnOpConfig::build(op, inputs, outputs)?;
    owned.with_raw_op_config(|raw_cfg| {
        // SAFETY: `owned` keeps all buffers pinned for the synchronous `validate_op_config` call.
        unsafe { runtime.validate_op_config(raw_cfg) }
    })
}

/// Lower an ONNX `Graph` into a map of candidate [`LoweredUnit`]s (anchored at each
/// primary `NodeId`), reusing ONE shared [`nxrt_ir::pattern::MatchSession`]
/// across all EP-internal QDQ fusion recognizers (`AffineMatMul` + declarative `Pattern`s)
/// so fused sub-patterns are validated and emitted without unnecessary FP32 round-trips.
pub fn lower_graph_candidates(
    runtime: &QnnRuntime,
    graph: &Graph,
    resolver: Option<&dyn InitializerResolver>,
) -> HashMap<NodeId, Result<LoweredUnit>> {
    let backend = runtime.backend();
    let mut results: HashMap<NodeId, Result<LoweredUnit>> = HashMap::new();
    let mut claimed_by_fusion: HashSet<NodeId> = HashSet::new();

    let topo = match graph.topological_order() {
        Ok(order) => order,
        Err(_) => graph.nodes().keys().collect(),
    };

    // Build ONE shared `MatchSession` for this immutable graph revision
    // (`.github/skills/onnx-ir-rewriter/SKILL.md` §2).
    if let Ok(session) = nxrt_ir::pattern::MatchSession::new(graph) {
        let qdq_map = qdq_fusion::analyze_qdq_value_encodings(graph, &session, resolver);
        let captured: HashSet<ValueId> = graph
            .captured_inputs_by_node()
            .into_values()
            .flatten()
            .collect();

        // Pass 1A: EP-internal standard ONNX opset 21 QDQ MatMul fusion (`AffineMatMul` +
        // declarative `WEIGHT_QDQ_MATMUL_PATTERN` / `WEIGHT_QDQ_TRANSPOSE_MATMUL_PATTERN`).
        for &node_id in &topo {
            let node = graph.node(node_id);
            if node.is_default_domain()
                && node.op_type == "MatMul"
                && let Some(fused) = qdq_fusion::try_lower_qdq_matmul(
                    runtime,
                    graph,
                    &session,
                    node,
                    &captured,
                    resolver,
                    &qdq_map,
                    &claimed_by_fusion,
                )
            {
                match fused {
                    Ok(unit) => {
                        for &cid in &unit.consumed_nodes {
                            claimed_by_fusion.insert(cid);
                        }
                        results.insert(node_id, Ok(unit));
                    }
                    Err(err) => {
                        results.insert(node_id, Err(err));
                    }
                }
            }
        }

        // Pass 1B: Collapse closed `DQ -> Op -> Q` residual chains anchored at trailing
        // `QuantizeLinear` (and multi-output `DQ -> Split -> [Q, ...]`) so fixed-point
        // residuals, norms, biases, RoPE, and GQA stay quantized without FP16/FP32 round-trips.
        for &node_id in &topo {
            if claimed_by_fusion.contains(&node_id) || results.contains_key(&node_id) {
                continue;
            }
            let node = graph.node(node_id);
            let fused_unit = if node.op_type == "Split" {
                qdq_fusion::try_lower_qdq_split(runtime, graph, node, resolver, &claimed_by_fusion)
            } else {
                qdq_fusion::try_lower_qdq_residual_at_quantize(
                    runtime,
                    graph,
                    &session,
                    node,
                    resolver,
                    &claimed_by_fusion,
                )
            };
            if let Some(Ok(unit)) = fused_unit {
                for &cid in &unit.consumed_nodes {
                    claimed_by_fusion.insert(cid);
                }
                results.insert(node_id, Ok(unit));
            }
        }

        // Pass 1C: Prune multi-consumer `DequantizeLinear` nodes (e.g. `RmsNorm -> Q -> DQ`
        // fanning out to `Q/K/V` or `gate/up`) ONLY when:
        //   - not a graph output,
        //   - not lexically captured by any subgraph (`If`/`Loop`/`Scan`),
        //   - all direct consumers were fused in Pass 1A/1B, AND
        //   - no lowered unit still reads `dq_out_vid` as an `OnnxValue` operand.
        let referenced_by_fused_ops: HashSet<ValueId> = results
            .values()
            .filter_map(|r| r.as_ref().ok())
            .flat_map(|u| u.ops.iter())
            .flat_map(|op| op.inputs.iter())
            .filter_map(|t| match t {
                LoweredTensor::OnnxValue { value_id, .. } => Some(*value_id),
                _ => None,
            })
            .collect();
        for (&dq_out_vid, pair) in &qdq_map {
            if claimed_by_fusion.contains(&pair.dq_node)
                || graph.value(dq_out_vid).is_graph_output()
                || captured.contains(&dq_out_vid)
                || referenced_by_fused_ops.contains(&dq_out_vid)
            {
                continue;
            }
            let consumers = graph.consumers(dq_out_vid);
            if !consumers.is_empty() && consumers.iter().all(|c| claimed_by_fusion.contains(c)) {
                claimed_by_fusion.insert(pair.dq_node);
                results.insert(
                    pair.dq_node,
                    Ok(LoweredUnit {
                        consumed_nodes: vec![pair.dq_node],
                        ops: Vec::new(),
                    }),
                );
            }
        }
    }

    // Pass 2: Standard single-op or multi-op lowering (e.g. Silu, Gemm, opset 23 Attention)
    // for all remaining unclaimed nodes.
    for &node_id in &topo {
        if claimed_by_fusion.contains(&node_id) || results.contains_key(&node_id) {
            continue;
        }
        let node = graph.node(node_id);
        let lowered = lower_standard_node(backend, graph, node, resolver);
        let validated = lowered.and_then(|unit| {
            validate_lowered_unit(runtime, graph, resolver, &unit)?;
            Ok(unit)
        });
        results.insert(node_id, validated);
    }

    results
}

/// Lower one standalone standard ONNX opset 21/23 node to `qti.aisw` QNN operation(s).
pub fn lower_standard_node(
    backend: QnnBackendKind,
    graph: &Graph,
    node: &Node,
    resolver: Option<&dyn InitializerResolver>,
) -> Result<LoweredUnit> {
    let domain = node.domain();
    let op = node.op_type.as_str();
    let node_name = if node.name.is_empty() {
        format!("{op}_{}", node.id().0)
    } else {
        node.name.clone()
    };

    // Explicitly reject Microsoft contrib ops per architectural contract.
    if domain == "com.microsoft" && matches!(op, "MatMulNBits" | "GroupQueryAttention") {
        return Err(QnnError::UnsupportedOp {
            backend,
            node: node_name,
            domain: domain.to_string(),
            op_type: op.to_string(),
            reason: format!(
                "com.microsoft::{op} is disallowed by nxrt-ep-qnn; lower models to pure \
                 standard ONNX opset 21 DequantizeLinear -> MatMul or opset 23 Attention"
            ),
        });
    }

    if !node.is_default_domain() {
        return Err(QnnError::UnsupportedOp {
            backend,
            node: node_name,
            domain: domain.to_string(),
            op_type: op.to_string(),
            reason: "only standard ONNX default-domain operators are lowered natively by QNN EP"
                .into(),
        });
    }

    let make_tensor = |vid: ValueId| -> Result<LoweredTensor> {
        let val = graph.value(vid);
        let qnn_dt = onnx_to_qnn_dtype(val.dtype()).ok_or_else(|| QnnError::UnsupportedOp {
            backend,
            node: node_name.clone(),
            domain: domain.to_string(),
            op_type: op.to_string(),
            reason: format!("unsupported ONNX dtype {:?}", val.dtype()),
        })?;
        let dims = require_static_dims(backend, graph, vid)?;
        Ok(LoweredTensor::OnnxValue {
            value_id: vid,
            data_type: qnn_dt,
            dims,
            quant: QuantEncoding::None,
        })
    };

    let req_input = |slot: usize| -> Result<ValueId> {
        node.inputs()
            .get(slot)
            .copied()
            .flatten()
            .ok_or_else(|| QnnError::UnsupportedOp {
                backend,
                node: node_name.clone(),
                domain: domain.to_string(),
                op_type: op.to_string(),
                reason: format!("missing required input slot {slot}"),
            })
    };

    let req_output = |slot: usize| -> Result<ValueId> {
        node.outputs()
            .get(slot)
            .copied()
            .flatten()
            .ok_or_else(|| QnnError::UnsupportedOp {
                backend,
                node: node_name.clone(),
                domain: domain.to_string(),
                op_type: op.to_string(),
                reason: format!("missing required output slot {slot}"),
            })
    };

    let single_op = |qnn_op_type: &'static str,
                     params: Vec<QnnParamSpec>,
                     inputs: Vec<LoweredTensor>,
                     outputs: Vec<LoweredTensor>| {
        Ok(LoweredUnit {
            consumed_nodes: vec![node.id()],
            ops: vec![LoweredQnnOp {
                name: format!("qnn_{}_{}", node.id().0, qnn_op_type),
                qnn_op_type,
                params,
                inputs,
                outputs,
            }],
        })
    };

    let elementwise = |qnn_op, input_count| {
        let y = make_tensor(req_output(0)?)?;
        let inputs = (0..input_count)
            .map(|slot| {
                let tensor = make_tensor(req_input(slot)?)?;
                Ok(broadcast_scalar_constant(
                    graph,
                    resolver,
                    tensor,
                    y.dims().len(),
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        single_op(qnn_op, Vec::new(), inputs, vec![y])
    };

    match op {
        // ── Linear / MatMul ───────────────────────────────────────────────────
        "MatMul" => {
            let a = make_tensor(req_input(0)?)?;
            let b = make_tensor(req_input(1)?)?;
            let y = make_tensor(req_output(0)?)?;
            single_op(
                "MatMul",
                vec![
                    QnnParamSpec::ScalarBool {
                        name: "transpose_in0",
                        value: false,
                    },
                    QnnParamSpec::ScalarBool {
                        name: "transpose_in1",
                        value: false,
                    },
                ],
                vec![a, b],
                vec![y],
            )
        }
        "Gemm" => {
            let a = make_tensor(req_input(0)?)?;
            let b = make_tensor(req_input(1)?)?;
            let y = make_tensor(req_output(0)?)?;
            let trans_a = node.attr("transA").and_then(Attribute::as_int).unwrap_or(0) != 0;
            let trans_b = node.attr("transB").and_then(Attribute::as_int).unwrap_or(0) != 0;
            let alpha = node
                .attr("alpha")
                .and_then(Attribute::as_float)
                .unwrap_or(1.0);
            let beta = node
                .attr("beta")
                .and_then(Attribute::as_float)
                .unwrap_or(1.0);
            let bias_vid = node.inputs().get(2).copied().flatten();

            if (alpha - 1.0).abs() > 1e-6 || (bias_vid.is_some() && (beta - 1.0).abs() > 1e-6) {
                return Err(QnnError::UnsupportedOp {
                    backend,
                    node: node_name,
                    domain: domain.to_string(),
                    op_type: op.to_string(),
                    reason: format!(
                        "Gemm with non-unit alpha={alpha} or beta={beta} is not lowered directly; fold scales into weights"
                    ),
                });
            }

            if let Some(c_vid) = bias_vid {
                let c = make_tensor(c_vid)?;
                let mm_out = LoweredTensor::Internal {
                    name: format!("qnn_{}_gemm_mm", node.id().0),
                    data_type: y.data_type(),
                    dims: y.dims().to_vec(),
                    quant: QuantEncoding::None,
                };
                Ok(LoweredUnit {
                    consumed_nodes: vec![node.id()],
                    ops: vec![
                        LoweredQnnOp {
                            name: format!("qnn_{}_Gemm_MatMul", node.id().0),
                            qnn_op_type: "MatMul",
                            params: vec![
                                QnnParamSpec::ScalarBool {
                                    name: "transpose_in0",
                                    value: trans_a,
                                },
                                QnnParamSpec::ScalarBool {
                                    name: "transpose_in1",
                                    value: trans_b,
                                },
                            ],
                            inputs: vec![a, b],
                            outputs: vec![mm_out.clone()],
                        },
                        LoweredQnnOp {
                            name: format!("qnn_{}_Gemm_Add", node.id().0),
                            qnn_op_type: "ElementWiseAdd",
                            params: Vec::new(),
                            inputs: vec![mm_out, c],
                            outputs: vec![y],
                        },
                    ],
                })
            } else {
                single_op(
                    "MatMul",
                    vec![
                        QnnParamSpec::ScalarBool {
                            name: "transpose_in0",
                            value: trans_a,
                        },
                        QnnParamSpec::ScalarBool {
                            name: "transpose_in1",
                            value: trans_b,
                        },
                    ],
                    vec![a, b],
                    vec![y],
                )
            }
        }

        // ── Elementwise binary ────────────────────────────────────────────────
        "Add" => elementwise("ElementWiseAdd", 2),
        "Sub" => elementwise("ElementWiseSubtract", 2),
        "Mul" => elementwise("ElementWiseMultiply", 2),
        "Div" => elementwise("ElementWiseDivide", 2),
        "Pow" => elementwise("ElementWisePower", 2),
        "Where" => elementwise("ElementWiseSelect", 3),

        // ── Unary math & activations ──────────────────────────────────────────
        "Sigmoid" => single_op(
            "Sigmoid",
            Vec::new(),
            vec![make_tensor(req_input(0)?)?],
            vec![make_tensor(req_output(0)?)?],
        ),
        "Silu" | "Swish" => {
            let x = make_tensor(req_input(0)?)?;
            let y = make_tensor(req_output(0)?)?;
            let sig = LoweredTensor::Internal {
                name: format!("qnn_{}_silu_sig", node.id().0),
                data_type: x.data_type(),
                dims: x.dims().to_vec(),
                quant: QuantEncoding::None,
            };
            Ok(LoweredUnit {
                consumed_nodes: vec![node.id()],
                ops: vec![
                    LoweredQnnOp {
                        name: format!("qnn_{}_Silu_Sigmoid", node.id().0),
                        qnn_op_type: "Sigmoid",
                        params: Vec::new(),
                        inputs: vec![x.clone()],
                        outputs: vec![sig.clone()],
                    },
                    LoweredQnnOp {
                        name: format!("qnn_{}_Silu_Mul", node.id().0),
                        qnn_op_type: "ElementWiseMultiply",
                        params: Vec::new(),
                        inputs: vec![x, sig],
                        outputs: vec![y],
                    },
                ],
            })
        }
        "Gelu" => single_op(
            "Gelu",
            Vec::new(),
            vec![make_tensor(req_input(0)?)?],
            vec![make_tensor(req_output(0)?)?],
        ),
        "Relu" => single_op(
            "Relu",
            Vec::new(),
            vec![make_tensor(req_input(0)?)?],
            vec![make_tensor(req_output(0)?)?],
        ),
        "Tanh" => single_op(
            "Tanh",
            Vec::new(),
            vec![make_tensor(req_input(0)?)?],
            vec![make_tensor(req_output(0)?)?],
        ),
        "Erf" => single_op(
            "Erf",
            Vec::new(),
            vec![make_tensor(req_input(0)?)?],
            vec![make_tensor(req_output(0)?)?],
        ),
        "Sqrt" => single_op(
            "ElementWiseSquareRoot",
            Vec::new(),
            vec![make_tensor(req_input(0)?)?],
            vec![make_tensor(req_output(0)?)?],
        ),
        "Exp" => single_op(
            "ElementWiseExp",
            Vec::new(),
            vec![make_tensor(req_input(0)?)?],
            vec![make_tensor(req_output(0)?)?],
        ),
        "Neg" => single_op(
            "ElementWiseNeg",
            Vec::new(),
            vec![make_tensor(req_input(0)?)?],
            vec![make_tensor(req_output(0)?)?],
        ),
        "Abs" => single_op(
            "ElementWiseAbs",
            Vec::new(),
            vec![make_tensor(req_input(0)?)?],
            vec![make_tensor(req_output(0)?)?],
        ),
        "Cos" => single_op(
            "ElementWiseCos",
            Vec::new(),
            vec![make_tensor(req_input(0)?)?],
            vec![make_tensor(req_output(0)?)?],
        ),
        "Sin" => single_op(
            "ElementWiseSin",
            Vec::new(),
            vec![make_tensor(req_input(0)?)?],
            vec![make_tensor(req_output(0)?)?],
        ),
        "Identity" => single_op(
            "Identity",
            Vec::new(),
            vec![make_tensor(req_input(0)?)?],
            vec![make_tensor(req_output(0)?)?],
        ),

        // ── Normalization & Softmax ───────────────────────────────────────────
        "Softmax" => {
            let x = make_tensor(req_input(0)?)?;
            let y = make_tensor(req_output(0)?)?;
            let axis = node.attr("axis").and_then(Attribute::as_int).unwrap_or(-1);
            let norm_axis = normalize_axis(axis, x.dims().len(), &node_name)?;
            single_op(
                "Softmax",
                vec![
                    QnnParamSpec::ScalarU32 {
                        name: "axis",
                        value: norm_axis,
                    },
                    QnnParamSpec::ScalarF32 {
                        name: "beta",
                        value: 1.0,
                    },
                ],
                vec![x],
                vec![y],
            )
        }
        "RMSNormalization" | "SimplifiedLayerNormalization" => {
            let x = make_tensor(req_input(0)?)?;
            let gamma = make_tensor(req_input(1)?)?;
            let y = make_tensor(req_output(0)?)?;
            let axis = node.attr("axis").and_then(Attribute::as_int).unwrap_or(-1);
            let eps = node
                .attr("epsilon")
                .and_then(Attribute::as_float)
                .unwrap_or(1e-5);
            let start = normalize_axis(axis, x.dims().len(), &node_name)?;
            let axes: Vec<u32> = (start..x.dims().len() as u32).collect();
            single_op(
                "RmsNorm",
                vec![
                    QnnParamSpec::ScalarF32 {
                        name: "epsilon",
                        value: eps,
                    },
                    QnnParamSpec::TensorU32 {
                        name: "axes",
                        dims: vec![axes.len() as u32],
                        values: axes,
                    },
                ],
                vec![x, gamma],
                vec![y],
            )
        }
        "LayerNormalization" => {
            let x = make_tensor(req_input(0)?)?;
            let gamma = make_tensor(req_input(1)?)?;
            let y = make_tensor(req_output(0)?)?;
            let axis = node.attr("axis").and_then(Attribute::as_int).unwrap_or(-1);
            let eps = node
                .attr("epsilon")
                .and_then(Attribute::as_float)
                .unwrap_or(1e-5);
            let start = normalize_axis(axis, x.dims().len(), &node_name)?;
            let axes: Vec<u32> = (start..x.dims().len() as u32).collect();
            let mut inputs = vec![x, gamma];
            if let Some(beta_vid) = node.inputs().get(2).copied().flatten() {
                inputs.push(make_tensor(beta_vid)?);
            }
            single_op(
                "LayerNorm",
                vec![
                    QnnParamSpec::ScalarF32 {
                        name: "epsilon",
                        value: eps,
                    },
                    QnnParamSpec::TensorU32 {
                        name: "axes",
                        dims: vec![axes.len() as u32],
                        values: axes,
                    },
                ],
                inputs,
                vec![y],
            )
        }

        // ── Reductions ────────────────────────────────────────────────────────
        "ReduceMean" | "ReduceSum" => {
            let x = make_tensor(req_input(0)?)?;
            let y = make_tensor(req_output(0)?)?;
            let keep_dims = node
                .attr("keepdims")
                .and_then(Attribute::as_int)
                .unwrap_or(1)
                != 0;
            let raw_axes: Vec<i64> = if let Some(axes_vid) = node.inputs().get(1).copied().flatten()
            {
                read_const_i64_vec(graph, axes_vid, resolver).ok_or_else(|| {
                    QnnError::UnsupportedOp {
                        backend,
                        node: node_name.clone(),
                        domain: domain.to_string(),
                        op_type: op.to_string(),
                        reason: "reduction axes input must be a constant initializer".into(),
                    }
                })?
            } else if let Some(Attribute::Ints(ints)) = node.attr("axes") {
                ints.clone()
            } else {
                (0..x.dims().len() as i64).collect()
            };
            let axes = raw_axes
                .into_iter()
                .map(|a| normalize_axis(a, x.dims().len(), &node_name))
                .collect::<Result<Vec<_>>>()?;
            let qnn_op = if op == "ReduceMean" {
                "ReduceMean"
            } else {
                "ReduceSum"
            };
            single_op(
                qnn_op,
                vec![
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
                vec![x],
                vec![y],
            )
        }

        // ── Indexing & movement ───────────────────────────────────────────────
        "Gather" => {
            let data = make_tensor(req_input(0)?)?;
            let indices = make_tensor(req_input(1)?)?;
            let y = make_tensor(req_output(0)?)?;
            let axis = node.attr("axis").and_then(Attribute::as_int).unwrap_or(0);
            let norm_axis = normalize_axis(axis, data.dims().len(), &node_name)?;
            single_op(
                "Gather",
                vec![QnnParamSpec::ScalarI32 {
                    name: "axis",
                    value: norm_axis as i32,
                }],
                vec![data, indices],
                vec![y],
            )
        }
        "Reshape" | "Unsqueeze" | "Squeeze" => {
            let x = make_tensor(req_input(0)?)?;
            let y = make_tensor(req_output(0)?)?;
            single_op("Reshape", Vec::new(), vec![x], vec![y])
        }
        "Transpose" => {
            let x = make_tensor(req_input(0)?)?;
            let y = make_tensor(req_output(0)?)?;
            let rank = x.dims().len();
            let perm: Vec<u32> = match node.attr("perm") {
                Some(Attribute::Ints(p)) => p
                    .iter()
                    .map(|&a| normalize_axis(a, rank, &node_name))
                    .collect::<Result<Vec<_>>>()?,
                _ => (0..rank as u32).rev().collect(),
            };
            single_op(
                "Transpose",
                vec![QnnParamSpec::TensorU32 {
                    name: "perm",
                    dims: vec![perm.len() as u32],
                    values: perm,
                }],
                vec![x],
                vec![y],
            )
        }
        "Concat" => {
            let first = make_tensor(req_input(0)?)?;
            let axis = node
                .attr("axis")
                .and_then(Attribute::as_int)
                .ok_or_else(|| QnnError::UnsupportedOp {
                    backend,
                    node: node_name.clone(),
                    domain: domain.to_string(),
                    op_type: op.to_string(),
                    reason: "Concat requires 'axis' attribute".into(),
                })?;
            let norm_axis = normalize_axis(axis, first.dims().len(), &node_name)?;
            let mut inputs = vec![first];
            for slot in 1..node.inputs().len() {
                if let Some(vid) = node.inputs()[slot] {
                    inputs.push(make_tensor(vid)?);
                }
            }
            let y = make_tensor(req_output(0)?)?;
            single_op(
                "Concat",
                vec![QnnParamSpec::ScalarU32 {
                    name: "axis",
                    value: norm_axis,
                }],
                inputs,
                vec![y],
            )
        }
        "Split" => {
            let x = make_tensor(req_input(0)?)?;
            let axis = node.attr("axis").and_then(Attribute::as_int).unwrap_or(0);
            let norm_axis = normalize_axis(axis, x.dims().len(), &node_name)?;
            let mut outputs = Vec::with_capacity(node.outputs().len());
            for slot in 0..node.outputs().len() {
                outputs.push(make_tensor(req_output(slot)?)?);
            }
            // QNN `Split` `split_index` lists cumulative split boundaries excluding the final extent.
            let mut cumulative = Vec::with_capacity(outputs.len().saturating_sub(1));
            let mut running: u32 = 0;
            for out in outputs.iter().take(outputs.len().saturating_sub(1)) {
                running = running
                    .checked_add(out.dims()[norm_axis as usize])
                    .ok_or_else(|| QnnError::InvalidConfig {
                        field: "split_index",
                        reason: format!("split index overflow on node '{node_name}'"),
                    })?;
                cumulative.push(running);
            }
            let mut params = vec![QnnParamSpec::ScalarU32 {
                name: "axis",
                value: norm_axis,
            }];
            if !cumulative.is_empty() {
                params.push(QnnParamSpec::TensorU32 {
                    name: "split_index",
                    dims: vec![cumulative.len() as u32],
                    values: cumulative,
                });
            }
            single_op("Split", params, vec![x], outputs)
        }
        "Slice" => {
            let x = make_tensor(req_input(0)?)?;
            let y = make_tensor(req_output(0)?)?;
            let rank = x.dims().len();
            let starts = read_const_i64_vec(graph, req_input(1)?, resolver).ok_or_else(|| {
                QnnError::UnsupportedOp {
                    backend,
                    node: node_name.clone(),
                    domain: domain.to_string(),
                    op_type: op.to_string(),
                    reason: "Slice 'starts' must be a constant initializer for QNN StridedSlice"
                        .into(),
                }
            })?;
            let ends = read_const_i64_vec(graph, req_input(2)?, resolver).ok_or_else(|| {
                QnnError::UnsupportedOp {
                    backend,
                    node: node_name.clone(),
                    domain: domain.to_string(),
                    op_type: op.to_string(),
                    reason: "Slice 'ends' must be a constant initializer for QNN StridedSlice"
                        .into(),
                }
            })?;
            let axes: Vec<i64> = if let Some(axes_vid) = node.inputs().get(3).copied().flatten() {
                read_const_i64_vec(graph, axes_vid, resolver).ok_or_else(|| {
                    QnnError::UnsupportedOp {
                        backend,
                        node: node_name.clone(),
                        domain: domain.to_string(),
                        op_type: op.to_string(),
                        reason: "Slice 'axes' must be a constant initializer".into(),
                    }
                })?
            } else {
                (0..starts.len() as i64).collect()
            };
            let steps: Vec<i64> = if let Some(steps_vid) = node.inputs().get(4).copied().flatten() {
                read_const_i64_vec(graph, steps_vid, resolver).ok_or_else(|| {
                    QnnError::UnsupportedOp {
                        backend,
                        node: node_name.clone(),
                        domain: domain.to_string(),
                        op_type: op.to_string(),
                        reason: "Slice 'steps' must be a constant initializer".into(),
                    }
                })?
            } else {
                vec![1i64; starts.len()]
            };

            let mut ranges = Vec::with_capacity(rank * 3);
            for dim_idx in 0..rank {
                ranges.push(0i32);
                ranges.push(x.dims()[dim_idx] as i32);
                ranges.push(1i32);
            }
            for (((&s, &e), &a), &st) in starts
                .iter()
                .zip(ends.iter())
                .zip(axes.iter())
                .zip(steps.iter())
            {
                let ax = normalize_axis(a, rank, &node_name)? as usize;
                let dim = x.dims()[ax] as i64;
                let clamp = |v: i64| -> i32 {
                    let adj = if v < 0 { v + dim } else { v };
                    adj.clamp(0, dim) as i32
                };
                ranges[ax * 3] = clamp(s);
                ranges[ax * 3 + 1] = clamp(e);
                ranges[ax * 3 + 2] = st as i32;
            }
            single_op(
                "StridedSlice",
                vec![
                    QnnParamSpec::TensorI32 {
                        name: "ranges",
                        dims: vec![rank as u32, 3],
                        values: ranges,
                    },
                    QnnParamSpec::ScalarU32 {
                        name: "begin_mask",
                        value: 0,
                    },
                    QnnParamSpec::ScalarU32 {
                        name: "end_mask",
                        value: 0,
                    },
                    QnnParamSpec::ScalarU32 {
                        name: "shrink_axes",
                        value: 0,
                    },
                ],
                vec![x],
                vec![y],
            )
        }
        "Tile" => {
            let x = make_tensor(req_input(0)?)?;
            let y = make_tensor(req_output(0)?)?;
            let repeats = read_const_i64_vec(graph, req_input(1)?, resolver).ok_or_else(|| {
                QnnError::UnsupportedOp {
                    backend,
                    node: node_name.clone(),
                    domain: domain.to_string(),
                    op_type: op.to_string(),
                    reason: "Tile 'repeats' must be a constant initializer".into(),
                }
            })?;
            let multiples: Vec<u32> = repeats
                .into_iter()
                .map(|r| {
                    u32::try_from(r).map_err(|_| QnnError::InvalidConfig {
                        field: "multiples",
                        reason: format!("negative or overflowing Tile repeat {r} on '{node_name}'"),
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            single_op(
                "Tile",
                vec![QnnParamSpec::TensorU32 {
                    name: "multiples",
                    dims: vec![multiples.len() as u32],
                    values: multiples,
                }],
                vec![x],
                vec![y],
            )
        }
        "Cast" => single_op(
            "Cast",
            Vec::new(),
            vec![make_tensor(req_input(0)?)?],
            vec![make_tensor(req_output(0)?)?],
        ),
        "ScatterElements" => {
            let data = make_tensor(req_input(0)?)?;
            let indices = make_tensor(req_input(1)?)?;
            let updates = make_tensor(req_input(2)?)?;
            let y = make_tensor(req_output(0)?)?;
            let axis = node.attr("axis").and_then(Attribute::as_int).unwrap_or(0);
            let norm_axis = normalize_axis(axis, data.dims().len(), &node_name)?;
            let reduction = match node.attr("reduction").and_then(Attribute::as_str) {
                None | Some("none") => 0u32,
                Some("add") => 1u32,
                Some("mul") => 2u32,
                Some("max") => 3u32,
                Some(other) => {
                    return Err(QnnError::UnsupportedOp {
                        backend,
                        node: node_name,
                        domain: domain.to_string(),
                        op_type: op.to_string(),
                        reason: format!("unsupported ScatterElements reduction '{other}'"),
                    });
                }
            };
            single_op(
                "ScatterElements",
                vec![
                    QnnParamSpec::ScalarU32 {
                        name: "axis",
                        value: norm_axis,
                    },
                    QnnParamSpec::ScalarU32 {
                        name: "reduction",
                        value: reduction,
                    },
                ],
                vec![data, indices, updates],
                vec![y],
            )
        }

        // ── Standalone QuantizeLinear / DequantizeLinear ──────────────────────
        "QuantizeLinear" => {
            let x = make_tensor(req_input(0)?)?;
            let out_vid = req_output(0)?;
            let (q_dtype, q_enc) =
                qdq_fusion::extract_qdq_encoding(backend, graph, node, out_vid, resolver)?;
            let out_dims = require_static_dims(backend, graph, out_vid)?;
            let y = LoweredTensor::OnnxValue {
                value_id: out_vid,
                data_type: q_dtype,
                dims: out_dims,
                quant: q_enc,
            };
            single_op("Quantize", Vec::new(), vec![x], vec![y])
        }
        "DequantizeLinear" => {
            let in_vid = req_input(0)?;
            let (q_dtype, q_enc) =
                qdq_fusion::extract_qdq_encoding(backend, graph, node, in_vid, resolver)?;
            let in_dims = require_static_dims(backend, graph, in_vid)?;
            let x = LoweredTensor::OnnxValue {
                value_id: in_vid,
                data_type: q_dtype,
                dims: in_dims,
                quant: q_enc,
            };
            let y = make_tensor(req_output(0)?)?;
            single_op("Dequantize", Vec::new(), vec![x], vec![y])
        }

        // ── Standard Opset 23 Attention (zero com.microsoft::GroupQueryAttention) ──
        "Attention" => attention::lower_standard_attention(backend, graph, node, resolver),

        _ => {
            if let Some(res) =
                multimodal::try_lower_multimodal_or_general_op(backend, graph, node, resolver)
            {
                return res;
            }
            Err(QnnError::UnsupportedOp {
                backend,
                node: node_name,
                domain: domain.to_string(),
                op_type: op.to_string(),
                reason: format!(
                    "operator '{op}' is not mapped in QNN EP standard lowering; it will run on CPU fallback if enabled"
                ),
            })
        }
    }
}
