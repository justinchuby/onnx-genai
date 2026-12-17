//! Exact `#[repr(C)]` translations of Qualcomm QAIRT `QnnCommon.h` and `QnnTypes.h`.
//!
//! All opaque QNN handles are represented as raw `*mut c_void` (never `&T` / `&mut T`
//! to ZSTs) so Miri Stacked Borrows provenance is strictly preserved.

#![allow(non_camel_case_types, non_snake_case, dead_code)]

use std::ffi::{c_char, c_void};

// ── QnnCommon.h ───────────────────────────────────────────────────────────────

pub const QNN_SUCCESS: Qnn_ErrorHandle_t = 0;

pub const QNN_BACKEND_ID_NULL: u32 = 0;
pub const QNN_BACKEND_ID_REFERENCE: u32 = 1;
pub const QNN_BACKEND_ID_SAVER: u32 = 2;
pub const QNN_BACKEND_ID_CPU: u32 = 3;
pub const QNN_BACKEND_ID_GPU: u32 = 4;
pub const QNN_BACKEND_ID_DSP: u32 = 5;
pub const QNN_BACKEND_ID_HTP: u32 = 6;

pub const QNN_COMMON_ERROR_NOT_SUPPORTED: Qnn_ErrorHandle_t = 1000;
pub const QNN_COMMON_ERROR_MEM_ALLOC: Qnn_ErrorHandle_t = 1002;
pub const QNN_COMMON_ERROR_SYSTEM: Qnn_ErrorHandle_t = 1003;
pub const QNN_COMMON_ERROR_INVALID_ARGUMENT: Qnn_ErrorHandle_t = 1004;
pub const QNN_COMMON_ERROR_OPERATION_NOT_PERMITTED: Qnn_ErrorHandle_t = 1005;
pub const QNN_COMMON_ERROR_GENERAL: Qnn_ErrorHandle_t = 1100;

pub const QNN_OP_PACKAGE_NAME_QTI_AISW: &str = "qti.aisw";

pub type Qnn_ErrorHandle_t = u64;
pub type Qnn_Handle_t = *mut c_void;
pub type Qnn_BackendHandle_t = Qnn_Handle_t;
pub type Qnn_ContextHandle_t = Qnn_Handle_t;
pub type Qnn_DeviceHandle_t = Qnn_Handle_t;
pub type Qnn_GraphHandle_t = Qnn_Handle_t;
pub type Qnn_LogHandle_t = Qnn_Handle_t;
pub type Qnn_MemHandle_t = Qnn_Handle_t;
pub type Qnn_ProfileHandle_t = Qnn_Handle_t;
pub type Qnn_SignalHandle_t = Qnn_Handle_t;
pub type QnnSystemDlc_Handle_t = Qnn_Handle_t;
pub type Qnn_ContextBinarySize_t = u64;

// ── QnnTypes.h: Enums (32-bit C enums) ────────────────────────────────────────

pub type Qnn_DataType_t = u32;
pub const QNN_DATATYPE_INT_2: Qnn_DataType_t = 0x0002;
pub const QNN_DATATYPE_INT_4: Qnn_DataType_t = 0x0004;
pub const QNN_DATATYPE_INT_8: Qnn_DataType_t = 0x0008;
pub const QNN_DATATYPE_INT_16: Qnn_DataType_t = 0x0016;
pub const QNN_DATATYPE_INT_32: Qnn_DataType_t = 0x0032;
pub const QNN_DATATYPE_INT_64: Qnn_DataType_t = 0x0064;

pub const QNN_DATATYPE_UINT_2: Qnn_DataType_t = 0x0102;
pub const QNN_DATATYPE_UINT_4: Qnn_DataType_t = 0x0104;
pub const QNN_DATATYPE_UINT_8: Qnn_DataType_t = 0x0108;
pub const QNN_DATATYPE_UINT_16: Qnn_DataType_t = 0x0116;
pub const QNN_DATATYPE_UINT_32: Qnn_DataType_t = 0x0132;
pub const QNN_DATATYPE_UINT_64: Qnn_DataType_t = 0x0164;

pub const QNN_DATATYPE_FLOAT_4: Qnn_DataType_t = 0x0204;
pub const QNN_DATATYPE_FLOAT_8: Qnn_DataType_t = 0x0208;
pub const QNN_DATATYPE_FLOAT_16: Qnn_DataType_t = 0x0216;
pub const QNN_DATATYPE_BFLOAT_16: Qnn_DataType_t = 0x0226;
pub const QNN_DATATYPE_FLOAT_32: Qnn_DataType_t = 0x0232;
pub const QNN_DATATYPE_FLOAT_64: Qnn_DataType_t = 0x0264;

pub const QNN_DATATYPE_SFIXED_POINT_2: Qnn_DataType_t = 0x0302;
pub const QNN_DATATYPE_SFIXED_POINT_4: Qnn_DataType_t = 0x0304;
pub const QNN_DATATYPE_SFIXED_POINT_8: Qnn_DataType_t = 0x0308;
pub const QNN_DATATYPE_SFIXED_POINT_16: Qnn_DataType_t = 0x0316;
pub const QNN_DATATYPE_SFIXED_POINT_32: Qnn_DataType_t = 0x0332;

pub const QNN_DATATYPE_UFIXED_POINT_2: Qnn_DataType_t = 0x0402;
pub const QNN_DATATYPE_UFIXED_POINT_4: Qnn_DataType_t = 0x0404;
pub const QNN_DATATYPE_UFIXED_POINT_8: Qnn_DataType_t = 0x0408;
pub const QNN_DATATYPE_UFIXED_POINT_16: Qnn_DataType_t = 0x0416;
pub const QNN_DATATYPE_UFIXED_POINT_32: Qnn_DataType_t = 0x0432;

pub const QNN_DATATYPE_BOOL_8: Qnn_DataType_t = 0x0508;
pub const QNN_DATATYPE_STRING: Qnn_DataType_t = 0x0608;
pub const QNN_DATATYPE_UNDEFINED: Qnn_DataType_t = 0x7FFF_FFFF;

pub type Qnn_Precision_t = u32;
pub const QNN_PRECISION_FLOAT32: Qnn_Precision_t = 0;
pub const QNN_PRECISION_FLOAT16: Qnn_Precision_t = 1;
pub const QNN_PRECISION_UNDEFINED: Qnn_Precision_t = 0x7FFF_FFFF;

pub type Qnn_TensorType_t = u32;
pub const QNN_TENSOR_TYPE_APP_WRITE: Qnn_TensorType_t = 0;
pub const QNN_TENSOR_TYPE_APP_READ: Qnn_TensorType_t = 1;
pub const QNN_TENSOR_TYPE_APP_READWRITE: Qnn_TensorType_t = 2;
pub const QNN_TENSOR_TYPE_NATIVE: Qnn_TensorType_t = 3;
pub const QNN_TENSOR_TYPE_STATIC: Qnn_TensorType_t = 4;
pub const QNN_TENSOR_TYPE_NULL: Qnn_TensorType_t = 5;
pub const QNN_TENSOR_TYPE_UPDATEABLE_STATIC: Qnn_TensorType_t = 6;
pub const QNN_TENSOR_TYPE_UNDEFINED: Qnn_TensorType_t = 0x7FFF_FFFF;

pub type Qnn_ParamType_t = u32;
pub const QNN_PARAMTYPE_SCALAR: Qnn_ParamType_t = 0;
pub const QNN_PARAMTYPE_TENSOR: Qnn_ParamType_t = 1;
pub const QNN_PARAMTYPE_UNDEFINED: Qnn_ParamType_t = 0x7FFF_FFFF;

pub type Qnn_Definition_t = u32;
pub const QNN_DEFINITION_IMPL_GENERATED: Qnn_Definition_t = 0;
pub const QNN_DEFINITION_DEFINED: Qnn_Definition_t = 1;
pub const QNN_DEFINITION_UNDEFINED: Qnn_Definition_t = 0x7FFF_FFFF;

pub type Qnn_Priority_t = u32;
pub const QNN_PRIORITY_LOWEST: Qnn_Priority_t = 0;
pub const QNN_PRIORITY_NORMAL: Qnn_Priority_t = 100;
pub const QNN_PRIORITY_DEFAULT: Qnn_Priority_t = 100;
pub const QNN_PRIORITY_HIGH: Qnn_Priority_t = 200;
pub const QNN_PRIORITY_UNDEFINED: Qnn_Priority_t = 0x7FFF_FFFF;

pub type Qnn_ErrorReportingLevel_t = u32;
pub const QNN_ERROR_REPORTING_LEVEL_BRIEF: Qnn_ErrorReportingLevel_t = 0;
pub const QNN_ERROR_REPORTING_LEVEL_DETAILED: Qnn_ErrorReportingLevel_t = 1;
pub const QNN_ERROR_REPORTING_LEVEL_UNDEFINED: Qnn_ErrorReportingLevel_t = 0x7FFF_FFFF;

pub type Qnn_QuantizationEncoding_t = u32;
pub const QNN_QUANTIZATION_ENCODING_SCALE_OFFSET: Qnn_QuantizationEncoding_t = 0;
pub const QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET: Qnn_QuantizationEncoding_t = 1;
pub const QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET: Qnn_QuantizationEncoding_t = 2;
pub const QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET: Qnn_QuantizationEncoding_t = 3;
pub const QNN_QUANTIZATION_ENCODING_BLOCK: Qnn_QuantizationEncoding_t = 4;
pub const QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION: Qnn_QuantizationEncoding_t = 5;
pub const QNN_QUANTIZATION_ENCODING_VECTOR: Qnn_QuantizationEncoding_t = 6;
pub const QNN_QUANTIZATION_ENCODING_FLOAT_BLOCK: Qnn_QuantizationEncoding_t = 7;
pub const QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK: Qnn_QuantizationEncoding_t = 11;
pub const QNN_QUANTIZATION_ENCODING_UNDEFINED: Qnn_QuantizationEncoding_t = 0x7FFF_FFFF;

pub type Qnn_TensorDataFormat_t = u32;
pub const QNN_TENSOR_DATA_FORMAT_DENSE: Qnn_TensorDataFormat_t = 0;
pub const QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER: Qnn_TensorDataFormat_t = 0;

pub type Qnn_TensorMemType_t = u32;
pub const QNN_TENSORMEMTYPE_RAW: Qnn_TensorMemType_t = 0;
pub const QNN_TENSORMEMTYPE_MEMHANDLE: Qnn_TensorMemType_t = 1;
pub const QNN_TENSORMEMTYPE_RETRIEVE_RAW: Qnn_TensorMemType_t = 2;
pub const QNN_TENSORMEMTYPE_UNDEFINED: Qnn_TensorMemType_t = 0x7FFF_FFFF;

pub type Qnn_TensorVersion_t = u32;
pub const QNN_TENSOR_VERSION_1: Qnn_TensorVersion_t = 1;
pub const QNN_TENSOR_VERSION_2: Qnn_TensorVersion_t = 2;
pub const QNN_TENSOR_VERSION_UNDEFINED: Qnn_TensorVersion_t = 0x7FFF_FFFF;

pub type Qnn_OpConfigVersion_t = u32;
pub const QNN_OPCONFIG_VERSION_1: Qnn_OpConfigVersion_t = 1;
pub const QNN_OPCONFIG_VERSION_UNDEFINED: Qnn_OpConfigVersion_t = 0x7FFF_FFFF;

pub type Qnn_SparseLayoutType_t = u32;
pub const QNN_SPARSE_LAYOUT_HYBRID_COO: Qnn_SparseLayoutType_t = 0;
pub const QNN_SPARSE_LAYOUT_UNDEFINED: Qnn_SparseLayoutType_t = 0x7FFF_FFFF;

pub type Qnn_BlockwiseExpansionBlockScaleStorageType_t = u32;
pub const QNN_BLOCKWISE_EXPANSION_BITWIDTH_SCALE_STORAGE_8:
    Qnn_BlockwiseExpansionBlockScaleStorageType_t = 0;
pub const QNN_BLOCKWISE_EXPANSION_BITWIDTH_SCALE_STORAGE_16:
    Qnn_BlockwiseExpansionBlockScaleStorageType_t = 1;
pub const QNN_BLOCKWISE_EXPANSION_BITWIDTH_SCALE_STORAGE_UNDEFINED:
    Qnn_BlockwiseExpansionBlockScaleStorageType_t = 0x7FFF_FFFF;

// ── Core value structs ────────────────────────────────────────────────────────

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qnn_ErrorReportingConfig_t {
    pub reportingLevel: Qnn_ErrorReportingLevel_t,
    pub storageLimit: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qnn_Version_t {
    pub major: u32,
    pub minor: u32,
    pub patch: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qnn_ApiVersion_t {
    pub coreApiVersion: Qnn_Version_t,
    pub backendApiVersion: Qnn_Version_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union Qnn_ScalarValue_t {
    pub floatValue: f32,
    pub doubleValue: f64,
    pub uint64Value: u64,
    pub int64Value: i64,
    pub uint32Value: u32,
    pub int32Value: i32,
    pub uint16Value: u16,
    pub int16Value: i16,
    pub uint8Value: u8,
    pub int8Value: i8,
    pub bool8Value: u8,
    pub bfloat16Value: i16,
    pub stringValue: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qnn_Scalar_t {
    pub dataType: Qnn_DataType_t,
    pub value: Qnn_ScalarValue_t,
}

impl Default for Qnn_Scalar_t {
    fn default() -> Self {
        Self {
            dataType: QNN_DATATYPE_UNDEFINED,
            value: Qnn_ScalarValue_t { uint64Value: 0 },
        }
    }
}

impl Qnn_Scalar_t {
    pub fn from_bool(v: bool) -> Self {
        Self {
            dataType: QNN_DATATYPE_BOOL_8,
            value: Qnn_ScalarValue_t {
                bool8Value: u8::from(v),
            },
        }
    }

    pub fn from_u32(v: u32) -> Self {
        Self {
            dataType: QNN_DATATYPE_UINT_32,
            value: Qnn_ScalarValue_t { uint32Value: v },
        }
    }

    pub fn from_i32(v: i32) -> Self {
        Self {
            dataType: QNN_DATATYPE_INT_32,
            value: Qnn_ScalarValue_t { int32Value: v },
        }
    }

    pub fn from_f32(v: f32) -> Self {
        Self {
            dataType: QNN_DATATYPE_FLOAT_32,
            value: Qnn_ScalarValue_t { floatValue: v },
        }
    }
}

// ── Quantization structs ──────────────────────────────────────────────────────

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Qnn_ScaleOffset_t {
    pub scale: f32,
    pub offset: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Qnn_BwScaleOffset_t {
    pub bitwidth: u32,
    pub scale: f32,
    pub offset: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qnn_AxisScaleOffset_t {
    pub axis: i32,
    pub numScaleOffsets: u32,
    pub scaleOffset: *mut Qnn_ScaleOffset_t,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qnn_BwAxisScaleOffset_t {
    pub bitwidth: u32,
    pub axis: i32,
    pub numElements: u32,
    pub scales: *mut f32,
    pub offsets: *mut i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qnn_BlockEncoding_t {
    pub blockSize: *mut u32,
    pub scaleOffset: *mut Qnn_ScaleOffset_t,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Qnn_FloatScaleOffset_t {
    pub scale: f32,
    pub offset: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qnn_FloatBlockEncoding_t {
    pub blockSize: *mut u32,
    pub floatScaleOffset: *mut Qnn_FloatScaleOffset_t,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qnn_BwFloatBlockEncoding_t {
    pub bitwidth: u32,
    pub blockSize: *mut u32,
    pub floatScaleOffset: *mut Qnn_FloatScaleOffset_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union Qnn_BlockwiseExpansionScales_t {
    pub blocksScale8: *mut u8,
    pub blocksScale16: *mut u16,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qnn_BlockwiseExpansion_t {
    pub axis: i32,
    pub scaleOffsets: *mut Qnn_ScaleOffset_t,
    pub numBlocksPerAxis: u32,
    pub blockScaleBitwidth: u32,
    pub blockScaleStorageType: Qnn_BlockwiseExpansionBlockScaleStorageType_t,
    pub blockScales: Qnn_BlockwiseExpansionScales_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union Qnn_QuantizeParamsUnion_t {
    pub scaleOffsetEncoding: Qnn_ScaleOffset_t,
    pub axisScaleOffsetEncoding: Qnn_AxisScaleOffset_t,
    pub bwScaleOffsetEncoding: Qnn_BwScaleOffset_t,
    pub bwAxisScaleOffsetEncoding: Qnn_BwAxisScaleOffset_t,
    pub blockEncoding: Qnn_BlockEncoding_t,
    pub blockwiseExpansion: *mut Qnn_BlockwiseExpansion_t,
    pub vectorEncoding: *mut c_void,
    pub floatBlockEncoding: Qnn_FloatBlockEncoding_t,
    pub bwAxisScaleOffsetMappedEncoding: *mut c_void,
    pub bwBlockMappedEncoding: *mut c_void,
    pub bwBlockwiseExpansionMappedEncoding: *mut c_void,
    pub bwFloatBlockEncoding: Qnn_BwFloatBlockEncoding_t,
    pub microScalingEncoding: *mut c_void,
    pub arrayOfEncoding: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qnn_QuantizeParams_t {
    pub encodingDefinition: Qnn_Definition_t,
    pub quantizationEncoding: Qnn_QuantizationEncoding_t,
    pub encoding: Qnn_QuantizeParamsUnion_t,
}

impl Default for Qnn_QuantizeParams_t {
    fn default() -> Self {
        Self {
            encodingDefinition: QNN_DEFINITION_UNDEFINED,
            quantizationEncoding: QNN_QUANTIZATION_ENCODING_UNDEFINED,
            encoding: Qnn_QuantizeParamsUnion_t {
                scaleOffsetEncoding: Qnn_ScaleOffset_t::default(),
            },
        }
    }
}

// ── Tensor & Buffer structs ───────────────────────────────────────────────────

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Qnn_ClientBuffer_t {
    pub data: *mut c_void,
    pub dataSize: u32,
}

impl Default for Qnn_ClientBuffer_t {
    fn default() -> Self {
        Self {
            data: std::ptr::null_mut(),
            dataSize: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union Qnn_TensorV1Data_t {
    pub clientBuf: Qnn_ClientBuffer_t,
    pub memHandle: Qnn_MemHandle_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qnn_TensorV1_t {
    pub id: u32,
    pub name: *const c_char,
    pub r#type: Qnn_TensorType_t,
    pub dataFormat: Qnn_TensorDataFormat_t,
    pub dataType: Qnn_DataType_t,
    pub quantizeParams: Qnn_QuantizeParams_t,
    pub rank: u32,
    pub dimensions: *mut u32,
    pub memType: Qnn_TensorMemType_t,
    pub data: Qnn_TensorV1Data_t,
}

impl Default for Qnn_TensorV1_t {
    fn default() -> Self {
        Self {
            id: 0,
            name: std::ptr::null(),
            r#type: QNN_TENSOR_TYPE_UNDEFINED,
            dataFormat: QNN_TENSOR_DATA_FORMAT_DENSE,
            dataType: QNN_DATATYPE_UNDEFINED,
            quantizeParams: Qnn_QuantizeParams_t::default(),
            rank: 0,
            dimensions: std::ptr::null_mut(),
            memType: QNN_TENSORMEMTYPE_UNDEFINED,
            data: Qnn_TensorV1Data_t {
                clientBuf: Qnn_ClientBuffer_t::default(),
            },
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Qnn_SparseLayoutHybridCoo_t {
    pub numSpecifiedElements: u32,
    pub numSparseDimensions: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union Qnn_SparseParamsUnion_t {
    pub hybridCoo: Qnn_SparseLayoutHybridCoo_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qnn_SparseParams_t {
    pub r#type: Qnn_SparseLayoutType_t,
    pub params: Qnn_SparseParamsUnion_t,
}

impl Default for Qnn_SparseParams_t {
    fn default() -> Self {
        Self {
            r#type: QNN_SPARSE_LAYOUT_UNDEFINED,
            params: Qnn_SparseParamsUnion_t {
                hybridCoo: Qnn_SparseLayoutHybridCoo_t::default(),
            },
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union Qnn_TensorV2Data_t {
    pub clientBuf: Qnn_ClientBuffer_t,
    pub memHandle: Qnn_MemHandle_t,
    pub retrieveRaw: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qnn_TensorV2_t {
    pub id: u32,
    pub name: *const c_char,
    pub r#type: Qnn_TensorType_t,
    pub dataFormat: Qnn_TensorDataFormat_t,
    pub dataType: Qnn_DataType_t,
    pub quantizeParams: Qnn_QuantizeParams_t,
    pub rank: u32,
    pub dimensions: *mut u32,
    pub memType: Qnn_TensorMemType_t,
    pub data: Qnn_TensorV2Data_t,
    pub isDynamicDimensions: *mut u8,
    pub sparseParams: Qnn_SparseParams_t,
    pub isProduced: u8,
}

impl Default for Qnn_TensorV2_t {
    fn default() -> Self {
        Self {
            id: 0,
            name: std::ptr::null(),
            r#type: QNN_TENSOR_TYPE_UNDEFINED,
            dataFormat: QNN_TENSOR_DATA_FORMAT_DENSE,
            dataType: QNN_DATATYPE_UNDEFINED,
            quantizeParams: Qnn_QuantizeParams_t::default(),
            rank: 0,
            dimensions: std::ptr::null_mut(),
            memType: QNN_TENSORMEMTYPE_UNDEFINED,
            data: Qnn_TensorV2Data_t {
                clientBuf: Qnn_ClientBuffer_t::default(),
            },
            isDynamicDimensions: std::ptr::null_mut(),
            sparseParams: Qnn_SparseParams_t::default(),
            isProduced: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union Qnn_TensorUnion_t {
    pub v1: Qnn_TensorV1_t,
    pub v2: Qnn_TensorV2_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qnn_Tensor_t {
    pub version: Qnn_TensorVersion_t,
    pub body: Qnn_TensorUnion_t,
}

impl Default for Qnn_Tensor_t {
    fn default() -> Self {
        Self {
            version: QNN_TENSOR_VERSION_1,
            body: Qnn_TensorUnion_t {
                v1: Qnn_TensorV1_t::default(),
            },
        }
    }
}

impl Qnn_Tensor_t {
    /// Create a V1 tensor.
    pub fn from_v1(v1: Qnn_TensorV1_t) -> Self {
        Self {
            version: QNN_TENSOR_VERSION_1,
            body: Qnn_TensorUnion_t { v1 },
        }
    }

    /// Read tensor id regardless of V1/V2 version.
    ///
    /// # Safety
    /// Caller must ensure `self.version` matches the active union variant (`V1` or `V2`).
    pub unsafe fn id(&self) -> u32 {
        match self.version {
            QNN_TENSOR_VERSION_2 => unsafe { self.body.v2.id },
            _ => unsafe { self.body.v1.id },
        }
    }

    /// Set tensor id on V1/V2.
    ///
    /// # Safety
    /// Caller must ensure `self.version` matches the active union variant.
    pub unsafe fn set_id(&mut self, id: u32) {
        match self.version {
            QNN_TENSOR_VERSION_2 => self.body.v2.id = id,
            _ => self.body.v1.id = id,
        }
    }
}

// ── OpConfig & Param structs ──────────────────────────────────────────────────

#[repr(C)]
#[derive(Clone, Copy)]
pub union Qnn_ParamUnion_t {
    pub scalarParam: Qnn_Scalar_t,
    pub tensorParam: Qnn_Tensor_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qnn_Param_t {
    pub paramType: Qnn_ParamType_t,
    pub name: *const c_char,
    pub value: Qnn_ParamUnion_t,
}

impl Default for Qnn_Param_t {
    fn default() -> Self {
        Self {
            paramType: QNN_PARAMTYPE_UNDEFINED,
            name: std::ptr::null(),
            value: Qnn_ParamUnion_t {
                scalarParam: Qnn_Scalar_t::default(),
            },
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qnn_OpConfigV1_t {
    pub name: *const c_char,
    pub packageName: *const c_char,
    pub typeName: *const c_char,
    pub numOfParams: u32,
    pub params: *mut Qnn_Param_t,
    pub numOfInputs: u32,
    pub inputTensors: *mut Qnn_Tensor_t,
    pub numOfOutputs: u32,
    pub outputTensors: *mut Qnn_Tensor_t,
}

impl Default for Qnn_OpConfigV1_t {
    fn default() -> Self {
        Self {
            name: std::ptr::null(),
            packageName: std::ptr::null(),
            typeName: std::ptr::null(),
            numOfParams: 0,
            params: std::ptr::null_mut(),
            numOfInputs: 0,
            inputTensors: std::ptr::null_mut(),
            numOfOutputs: 0,
            outputTensors: std::ptr::null_mut(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub union Qnn_OpConfigUnion_t {
    pub v1: Qnn_OpConfigV1_t,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct Qnn_OpConfig_t {
    pub version: Qnn_OpConfigVersion_t,
    pub body: Qnn_OpConfigUnion_t,
}

impl Default for Qnn_OpConfig_t {
    fn default() -> Self {
        Self {
            version: QNN_OPCONFIG_VERSION_1,
            body: Qnn_OpConfigUnion_t {
                v1: Qnn_OpConfigV1_t::default(),
            },
        }
    }
}

/// Element storage bytes for `count` elements of a QNN data type.
///
/// For packed 4-bit types (`INT_4`, `UINT_4`, `SFIXED_POINT_4`, `UFIXED_POINT_4`),
/// two elements are packed per byte (matching `QnnTypes.h` and ONNX `INT4`/`UINT4`).
pub fn qnn_dtype_storage_bytes(dtype: Qnn_DataType_t, count: usize) -> Option<usize> {
    match dtype {
        QNN_DATATYPE_INT_2
        | QNN_DATATYPE_UINT_2
        | QNN_DATATYPE_SFIXED_POINT_2
        | QNN_DATATYPE_UFIXED_POINT_2 => Some(count.div_ceil(4)),
        QNN_DATATYPE_INT_4
        | QNN_DATATYPE_UINT_4
        | QNN_DATATYPE_FLOAT_4
        | QNN_DATATYPE_SFIXED_POINT_4
        | QNN_DATATYPE_UFIXED_POINT_4 => Some(count.div_ceil(2)),
        QNN_DATATYPE_INT_8
        | QNN_DATATYPE_UINT_8
        | QNN_DATATYPE_FLOAT_8
        | QNN_DATATYPE_SFIXED_POINT_8
        | QNN_DATATYPE_UFIXED_POINT_8
        | QNN_DATATYPE_BOOL_8 => Some(count),
        QNN_DATATYPE_INT_16
        | QNN_DATATYPE_UINT_16
        | QNN_DATATYPE_FLOAT_16
        | QNN_DATATYPE_BFLOAT_16
        | QNN_DATATYPE_SFIXED_POINT_16
        | QNN_DATATYPE_UFIXED_POINT_16 => count.checked_mul(2),
        QNN_DATATYPE_INT_32
        | QNN_DATATYPE_UINT_32
        | QNN_DATATYPE_FLOAT_32
        | QNN_DATATYPE_SFIXED_POINT_32
        | QNN_DATATYPE_UFIXED_POINT_32 => count.checked_mul(4),
        QNN_DATATYPE_INT_64 | QNN_DATATYPE_UINT_64 | QNN_DATATYPE_FLOAT_64 => count.checked_mul(8),
        _ => None,
    }
}
