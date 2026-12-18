//! General cross-session `QnnContext` weight sharing (`QnnSharedContext`).
//!
//! Multiple independent inference sessions (e.g., `AR-64` prefill + `AR-1` decode,
//! multi-context buckets, speculative draft + verify, or concurrent siblings) can share
//! one [`QnnSharedContext`]. Identical constant weights are content-addressed via
//! [`WeightId`] (SHA-256 of dtype, dimensions, canonical quantization encoding, and raw
//! bytes), registered once into the shared `QnnContext` via `QnnTensor_createContextTensor`,
//! and serialized together with all compiled graphs into a single `.bin` context file.

use std::collections::HashMap;
use std::ffi::{CString, c_void};
use std::path::Path;
use std::sync::{Arc, Mutex};

use sha2::{Digest, Sha256};

use crate::config::{GpuPerformanceHint, GpuPrecision, HtpPrecision, QnnBackendKind};
use crate::error::{QnnError, Result};
use crate::ffi::{
    QNN_BLOCKWISE_EXPANSION_BITWIDTH_SCALE_STORAGE_8, QNN_CONTEXT_CONFIG_OPTION_CUSTOM,
    QNN_DATATYPE_SFIXED_POINT_8, QNN_DEFINITION_DEFINED,
    QNN_GPU_CONTEXT_CONFIG_OPTION_KERNEL_REPO_DIR, QNN_GPU_CONTEXT_CONFIG_OPTION_PERF_HINT,
    QNN_GPU_CONTEXT_PERF_HINT_HIGH, QNN_GPU_CONTEXT_PERF_HINT_LOW,
    QNN_GPU_CONTEXT_PERF_HINT_NORMAL, QNN_GPU_PRECISION_FP16, QNN_GPU_PRECISION_FP32,
    QNN_GPU_PRECISION_HYBRID, QNN_GPU_PRECISION_USER_PROVIDED, QNN_GRAPH_CONFIG_OPTION_CUSTOM,
    QNN_PRECISION_FLOAT16, QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET,
    QNN_QUANTIZATION_ENCODING_BLOCK, QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION,
    QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET, QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK,
    QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET, QNN_QUANTIZATION_ENCODING_SCALE_OFFSET, QNN_SUCCESS,
    QNN_TENSOR_DATA_FORMAT_DENSE, QNN_TENSOR_TYPE_STATIC, QNN_TENSOR_VERSION_1,
    QNN_TENSORMEMTYPE_RAW, Qnn_AxisScaleOffset_t, Qnn_BlockEncoding_t, Qnn_BlockwiseExpansion_t,
    Qnn_BlockwiseExpansion_t__bindgen_ty_1, Qnn_BwAxisScaleOffset_t, Qnn_BwFloatBlockEncoding_t,
    Qnn_BwScaleOffset_t, Qnn_ClientBuffer_t, Qnn_ContextBinarySize_t, Qnn_ContextHandle_t,
    Qnn_DataType_t, Qnn_FloatScaleOffset_t, Qnn_GraphHandle_t, Qnn_QuantizeParams_t,
    Qnn_QuantizeParams_t__bindgen_ty_1, Qnn_ScaleOffset_t, Qnn_Tensor_t,
    Qnn_Tensor_t__bindgen_ty_1, Qnn_TensorType_t, Qnn_TensorV1_t, Qnn_TensorV1_t__bindgen_ty_1,
    QnnContext_Config_t, QnnContext_Config_t__bindgen_ty_1, QnnGpuContext_CustomConfig_t,
    QnnGpuContext_CustomConfig_t__bindgen_ty_1, QnnGpuGraph_CustomConfig_t, QnnGraph_Config_t,
    QnnGraph_Config_t__bindgen_ty_1, QnnHtpContext_CustomConfig_t, QnnHtpGraph_CustomConfig_t,
    htp_context_io_mem_estimation, htp_context_share_resources, htp_context_weight_sharing,
    htp_graph_advanced_activation_fusion, htp_graph_enable_cached_weights, htp_graph_enable_dlbc,
    htp_graph_enable_dlbc_weights, htp_graph_enable_slc_allocator, htp_graph_enable_vtcm_retention,
    htp_graph_num_hvx_threads, htp_graph_optimization_level, htp_graph_precision,
    htp_graph_vtcm_size_mb, htp_graph_weights_packing, qnn_client_buffer_null,
    qnn_dtype_storage_bytes, qnn_quantize_params_undefined, qnn_tensor_id,
};
use crate::runtime::{ContextBinaryMetadata, QnnRuntime};

/// Content-addressed identity for a static weight tensor shared across QNN graphs/sessions.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub struct WeightId([u8; 32]);

impl WeightId {
    /// Compute the canonical SHA-256 identity of a constant tensor's dtype, shape,
    /// quantization encoding, and raw payload bytes.
    pub fn compute(
        data_type: Qnn_DataType_t,
        dims: &[u32],
        quant: &QuantEncoding,
        raw_bytes: &[u8],
    ) -> Self {
        let mut h = Sha256::new();
        h.update(b"nxrt-qnn-weight-v1");
        h.update(data_type.to_le_bytes());
        h.update((dims.len() as u32).to_le_bytes());
        for &d in dims {
            h.update(d.to_le_bytes());
        }
        quant.hash_into(&mut h);
        h.update((raw_bytes.len() as u64).to_le_bytes());
        h.update(raw_bytes);
        let digest = h.finalize();
        let mut id = [0u8; 32];
        id.copy_from_slice(&digest);
        Self(id)
    }

    /// Short hex prefix suitable for deterministic QNN tensor naming.
    pub fn short_hex(&self) -> String {
        let mut s = String::with_capacity(16);
        for b in &self.0[..8] {
            use std::fmt::Write as _;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }

    pub fn as_bytes(&self) -> &[u8; 32] {
        &self.0
    }
}

impl std::fmt::Debug for WeightId {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "WeightId({}..)", self.short_hex())
    }
}

/// Native signed coefficients supported by HTP `BW_FLOAT_BLOCK` MatMul.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum BwFloatBlockBitwidth {
    Int4 = 4,
    Int8 = 8,
}

impl BwFloatBlockBitwidth {
    pub(crate) fn code_bounds(self) -> (i32, i32) {
        let half_range = 1 << (self as u32 - 1);
        (-half_range, half_range - 1)
    }

    fn block_multiple(self) -> u32 {
        match self {
            Self::Int4 => 8,
            Self::Int8 => 4,
        }
    }
}

/// Safe, owned Rust representation of QNN quantization encoding parameters.
#[derive(Clone, Debug, PartialEq)]
pub enum QuantEncoding {
    /// Unquantized (floating-point or plain integer tensor).
    None,
    /// Per-tensor affine encoding: `float_value = (q + offset) * scale`.
    ScaleOffset { scale: f32, offset: i32 },
    /// Per-axis affine encoding (`QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET`).
    AxisScaleOffset {
        axis: i32,
        scale_offsets: Vec<(f32, i32)>,
    },
    /// Bitwidth-qualified per-tensor encoding (`QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET`).
    BwScaleOffset {
        bitwidth: u32,
        scale: f32,
        offset: i32,
    },
    /// Bitwidth-qualified per-axis encoding (`QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET`).
    BwAxisScaleOffset {
        bitwidth: u32,
        axis: i32,
        scales: Vec<f32>,
        offsets: Option<Vec<i32>>,
    },
    /// Per-block affine encoding (`QNN_QUANTIZATION_ENCODING_BLOCK`, e.g. block_size=32).
    Block {
        block_size: Vec<u32>,
        scale_offsets: Vec<(f32, i32)>,
    },
    /// Low-Power Blockwise Quantization (`QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION`, LPBQ)
    /// accelerated natively on Hexagon HTP V73+ HMX: per-channel float scale × 4-bit block scale.
    BlockwiseExpansion {
        axis: i32,
        scale_offsets: Vec<(f32, i32)>,
        num_blocks_per_axis: u32,
        block_scale_bitwidth: u32,
        block_scales_u8: Vec<u8>,
    },
    /// Signed block MatMul weights in an 8-bit container, with an output-major
    /// `[N, K / block]` affine table.
    BwFloatBlock {
        bitwidth: BwFloatBlockBitwidth,
        block_size: [u32; 4],
        scale_offsets: Vec<(f32, f32)>,
    },
}

impl QuantEncoding {
    pub fn is_quantized(&self) -> bool {
        !matches!(self, Self::None)
    }

    fn hash_into(&self, h: &mut Sha256) {
        match self {
            Self::None => h.update([0u8]),
            Self::ScaleOffset { scale, offset } => {
                h.update([1u8]);
                h.update(scale.to_le_bytes());
                h.update(offset.to_le_bytes());
            }
            Self::AxisScaleOffset {
                axis,
                scale_offsets,
            } => {
                h.update([2u8]);
                h.update(axis.to_le_bytes());
                h.update((scale_offsets.len() as u64).to_le_bytes());
                for &(s, o) in scale_offsets {
                    h.update(s.to_le_bytes());
                    h.update(o.to_le_bytes());
                }
            }
            Self::BwScaleOffset {
                bitwidth,
                scale,
                offset,
            } => {
                h.update([3u8]);
                h.update(bitwidth.to_le_bytes());
                h.update(scale.to_le_bytes());
                h.update(offset.to_le_bytes());
            }
            Self::BwAxisScaleOffset {
                bitwidth,
                axis,
                scales,
                offsets,
            } => {
                h.update([4u8]);
                h.update(bitwidth.to_le_bytes());
                h.update(axis.to_le_bytes());
                h.update((scales.len() as u64).to_le_bytes());
                for &s in scales {
                    h.update(s.to_le_bytes());
                }
                if let Some(offs) = offsets {
                    h.update([1u8]);
                    for &o in offs {
                        h.update(o.to_le_bytes());
                    }
                } else {
                    h.update([0u8]);
                }
            }
            Self::Block {
                block_size,
                scale_offsets,
            } => {
                h.update([5u8]);
                h.update((block_size.len() as u32).to_le_bytes());
                for &b in block_size {
                    h.update(b.to_le_bytes());
                }
                h.update((scale_offsets.len() as u64).to_le_bytes());
                for &(s, o) in scale_offsets {
                    h.update(s.to_le_bytes());
                    h.update(o.to_le_bytes());
                }
            }
            Self::BlockwiseExpansion {
                axis,
                scale_offsets,
                num_blocks_per_axis,
                block_scale_bitwidth,
                block_scales_u8,
            } => {
                h.update([6u8]);
                h.update(axis.to_le_bytes());
                h.update(num_blocks_per_axis.to_le_bytes());
                h.update(block_scale_bitwidth.to_le_bytes());
                h.update((scale_offsets.len() as u64).to_le_bytes());
                for &(s, o) in scale_offsets {
                    h.update(s.to_le_bytes());
                    h.update(o.to_le_bytes());
                }
                h.update((block_scales_u8.len() as u64).to_le_bytes());
                h.update(block_scales_u8);
            }
            Self::BwFloatBlock {
                bitwidth,
                block_size,
                scale_offsets,
            } => {
                // Preserve the established INT8 identity while separating equal byte payloads.
                h.update([match bitwidth {
                    BwFloatBlockBitwidth::Int8 => 7u8,
                    BwFloatBlockBitwidth::Int4 => 8u8,
                }]);
                for &size in block_size {
                    h.update(size.to_le_bytes());
                }
                h.update((scale_offsets.len() as u64).to_le_bytes());
                for &(scale, offset) in scale_offsets {
                    h.update(scale.to_le_bytes());
                    h.update(offset.to_le_bytes());
                }
            }
        }
    }
}

/// Self-contained quantization encodings supported by registered I/O.
#[derive(Clone, Copy)]
pub(crate) enum InlineIoQuant {
    None,
    ScaleOffset(Qnn_ScaleOffset_t),
}

impl InlineIoQuant {
    pub(crate) fn for_registered_io(quant: &QuantEncoding) -> Option<Self> {
        match *quant {
            QuantEncoding::None => Some(Self::None),
            QuantEncoding::ScaleOffset { scale, offset } => {
                Some(Self::ScaleOffset(Qnn_ScaleOffset_t { scale, offset }))
            }
            _ => None,
        }
    }

    pub(crate) fn to_qnn(self) -> Qnn_QuantizeParams_t {
        match self {
            Self::None => qnn_quantize_params_undefined(),
            Self::ScaleOffset(scale_offset) => Qnn_QuantizeParams_t {
                encodingDefinition: QNN_DEFINITION_DEFINED,
                quantizationEncoding: QNN_QUANTIZATION_ENCODING_SCALE_OFFSET,
                __bindgen_anon_1: Qnn_QuantizeParams_t__bindgen_ty_1 {
                    scaleOffsetEncoding: scale_offset,
                },
            },
        }
    }
}

/// Owned, Miri-safe backing storage for one `Qnn_Tensor_t` passed across C FFI.
///
/// All pointed-to arrays (`name`, `dims`, quantization scale/offset buffers, and optional
/// static client bytes) live inside heap-allocated `Box`/`CString` owners that never
/// reallocate after construction, so `as_raw_tensor()` yields pointers with stable
/// Stacked Borrows provenance for the entire duration of the borrow.
pub struct OwnedQnnTensor {
    id: u32,
    name: CString,
    tensor_type: Qnn_TensorType_t,
    data_type: Qnn_DataType_t,
    dims: Box<[u32]>,
    quant_storage: OwnedQuantStorage,
    static_bytes: Option<Box<[u8]>>,
}

enum OwnedQuantStorage {
    None,
    ScaleOffset(Qnn_ScaleOffset_t),
    AxisScaleOffset {
        axis: i32,
        entries: Box<[Qnn_ScaleOffset_t]>,
    },
    BwScaleOffset(Qnn_BwScaleOffset_t),
    BwAxisScaleOffset {
        bitwidth: u32,
        axis: i32,
        scales: Box<[f32]>,
        offsets: Option<Box<[i32]>>,
    },
    Block {
        block_size: Box<[u32]>,
        entries: Box<[Qnn_ScaleOffset_t]>,
    },
    BlockwiseExpansion {
        entries: Box<[Qnn_ScaleOffset_t]>,
        block_scales: Box<[u8]>,
        struct_box: Box<Qnn_BlockwiseExpansion_t>,
    },
    BwFloatBlock {
        bitwidth: BwFloatBlockBitwidth,
        block_size: Box<[u32; 4]>,
        entries: Box<[Qnn_FloatScaleOffset_t]>,
    },
}

impl OwnedQnnTensor {
    /// Construct an owned FFI-ready tensor descriptor.
    pub fn new(
        id: u32,
        name: &str,
        tensor_type: Qnn_TensorType_t,
        data_type: Qnn_DataType_t,
        dims: &[u32],
        quant: &QuantEncoding,
        static_bytes: Option<&[u8]>,
    ) -> Result<Self> {
        let cname = CString::new(name).map_err(|_| QnnError::InvalidConfig {
            field: "tensor.name",
            reason: format!("tensor name '{name}' contains an interior NUL byte"),
        })?;
        let quant_storage = match quant {
            QuantEncoding::None => OwnedQuantStorage::None,
            QuantEncoding::ScaleOffset { scale, offset } => {
                OwnedQuantStorage::ScaleOffset(Qnn_ScaleOffset_t {
                    scale: *scale,
                    offset: *offset,
                })
            }
            QuantEncoding::AxisScaleOffset {
                axis,
                scale_offsets,
            } => OwnedQuantStorage::AxisScaleOffset {
                axis: *axis,
                entries: scale_offsets
                    .iter()
                    .map(|&(scale, offset)| Qnn_ScaleOffset_t { scale, offset })
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            },
            QuantEncoding::BwScaleOffset {
                bitwidth,
                scale,
                offset,
            } => OwnedQuantStorage::BwScaleOffset(Qnn_BwScaleOffset_t {
                bitwidth: *bitwidth,
                scale: *scale,
                offset: *offset,
            }),
            QuantEncoding::BwAxisScaleOffset {
                bitwidth,
                axis,
                scales,
                offsets,
            } => OwnedQuantStorage::BwAxisScaleOffset {
                bitwidth: *bitwidth,
                axis: *axis,
                scales: scales.clone().into_boxed_slice(),
                offsets: offsets.as_ref().map(|v| v.clone().into_boxed_slice()),
            },
            QuantEncoding::Block {
                block_size,
                scale_offsets,
            } => OwnedQuantStorage::Block {
                block_size: block_size.clone().into_boxed_slice(),
                entries: scale_offsets
                    .iter()
                    .map(|&(scale, offset)| Qnn_ScaleOffset_t { scale, offset })
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            },
            QuantEncoding::BlockwiseExpansion {
                axis,
                scale_offsets,
                num_blocks_per_axis,
                block_scale_bitwidth,
                block_scales_u8,
            } => {
                let entries = scale_offsets
                    .iter()
                    .map(|&(scale, offset)| Qnn_ScaleOffset_t { scale, offset })
                    .collect::<Vec<_>>()
                    .into_boxed_slice();
                let block_scales = block_scales_u8.clone().into_boxed_slice();
                let struct_box = Box::new(Qnn_BlockwiseExpansion_t {
                    axis: *axis,
                    scaleOffsets: std::ptr::null_mut(),
                    numBlocksPerAxis: *num_blocks_per_axis,
                    blockScaleBitwidth: *block_scale_bitwidth,
                    blockScaleStorageType: QNN_BLOCKWISE_EXPANSION_BITWIDTH_SCALE_STORAGE_8,
                    __bindgen_anon_1: Qnn_BlockwiseExpansion_t__bindgen_ty_1 {
                        blocksScale8: std::ptr::null_mut(),
                    },
                });
                OwnedQuantStorage::BlockwiseExpansion {
                    entries,
                    block_scales,
                    struct_box,
                }
            }
            QuantEncoding::BwFloatBlock {
                bitwidth,
                block_size,
                scale_offsets,
            } => {
                let expected_bytes = match (dims, *block_size) {
                    ([1, 1, k, n], [1, 1, block, 1])
                        if block > 0
                            && block.is_multiple_of(bitwidth.block_multiple())
                            && *k > 0
                            && *n > 0
                            && k.is_multiple_of(block)
                            && (k / block).checked_mul(*n).map(|count| count as usize)
                                == Some(scale_offsets.len()) =>
                    {
                        k.checked_mul(*n).map(|count| count as usize)
                    }
                    _ => None,
                };
                if tensor_type != QNN_TENSOR_TYPE_STATIC
                    || data_type != QNN_DATATYPE_SFIXED_POINT_8
                    || expected_bytes.is_none()
                    || static_bytes.is_some_and(|bytes| Some(bytes.len()) != expected_bytes)
                    || scale_offsets.iter().any(|&(scale, offset)| {
                        !scale.is_finite() || scale <= 0.0 || !offset.is_finite()
                    })
                {
                    return Err(QnnError::InvalidConfig {
                        field: "tensor.quantization",
                        reason: format!(
                            "tensor '{name}': BW_FLOAT_BLOCK requires static SFIXED8 [1, 1, K, N] \
                             weights, complete K blocks with width divisible by {}, K * N coefficient \
                             bytes, and N * (K / block) finite affine entries with positive scales; \
                             got tensor_type={tensor_type}, dtype=0x{data_type:04x}, dims={dims:?}, \
                             bitwidth={bitwidth:?}, block_size={block_size:?}, entries={}, client_bytes={:?}",
                            bitwidth.block_multiple(),
                            scale_offsets.len(),
                            static_bytes.map(<[u8]>::len),
                        ),
                    });
                }
                let (min, max) = bitwidth.code_bounds();
                if *bitwidth == BwFloatBlockBitwidth::Int4
                    && let Some(bytes) = static_bytes
                    && let Some((index, &code)) = bytes
                        .iter()
                        .enumerate()
                        .find(|&(_, &byte)| !(min..=max).contains(&i32::from(byte as i8)))
                {
                    return Err(QnnError::InvalidConfig {
                        field: "tensor.client_buffer",
                        reason: format!(
                            "tensor '{name}': coefficient {index} is 0x{code:02x}; \
                             sign-extend each INT4 code into its own byte for BW_FLOAT_BLOCK"
                        ),
                    });
                }
                OwnedQuantStorage::BwFloatBlock {
                    bitwidth: *bitwidth,
                    block_size: Box::new(*block_size),
                    entries: scale_offsets
                        .iter()
                        .map(|&(scale, offset)| Qnn_FloatScaleOffset_t { scale, offset })
                        .collect(),
                }
            }
        };
        Ok(Self {
            id,
            name: cname,
            tensor_type,
            data_type,
            dims: dims.to_vec().into_boxed_slice(),
            quant_storage,
            static_bytes: static_bytes.map(|b| b.to_vec().into_boxed_slice()),
        })
    }

    pub fn id(&self) -> u32 {
        self.id
    }

    pub fn set_id(&mut self, id: u32) {
        self.id = id;
    }

    /// Materialize a `Qnn_Tensor_t` whose internal raw pointers borrow from `self`.
    /// Callers must keep `self` alive and unmoved/unmutated for the duration of the FFI call.
    pub fn to_raw_tensor(&mut self) -> Qnn_Tensor_t {
        let quantize_params = match &mut self.quant_storage {
            OwnedQuantStorage::None => qnn_quantize_params_undefined(),
            OwnedQuantStorage::ScaleOffset(so) => InlineIoQuant::ScaleOffset(*so).to_qnn(),
            OwnedQuantStorage::AxisScaleOffset { axis, entries } => Qnn_QuantizeParams_t {
                encodingDefinition: QNN_DEFINITION_DEFINED,
                quantizationEncoding: QNN_QUANTIZATION_ENCODING_AXIS_SCALE_OFFSET,
                __bindgen_anon_1: Qnn_QuantizeParams_t__bindgen_ty_1 {
                    axisScaleOffsetEncoding: Qnn_AxisScaleOffset_t {
                        axis: *axis,
                        numScaleOffsets: entries.len() as u32,
                        scaleOffset: if entries.is_empty() {
                            std::ptr::null_mut()
                        } else {
                            entries.as_mut_ptr()
                        },
                    },
                },
            },
            OwnedQuantStorage::BwScaleOffset(bw) => Qnn_QuantizeParams_t {
                encodingDefinition: QNN_DEFINITION_DEFINED,
                quantizationEncoding: QNN_QUANTIZATION_ENCODING_BW_SCALE_OFFSET,
                __bindgen_anon_1: Qnn_QuantizeParams_t__bindgen_ty_1 {
                    bwScaleOffsetEncoding: *bw,
                },
            },
            OwnedQuantStorage::BwAxisScaleOffset {
                bitwidth,
                axis,
                scales,
                offsets,
            } => Qnn_QuantizeParams_t {
                encodingDefinition: QNN_DEFINITION_DEFINED,
                quantizationEncoding: QNN_QUANTIZATION_ENCODING_BW_AXIS_SCALE_OFFSET,
                __bindgen_anon_1: Qnn_QuantizeParams_t__bindgen_ty_1 {
                    bwAxisScaleOffsetEncoding: Qnn_BwAxisScaleOffset_t {
                        bitwidth: *bitwidth,
                        axis: *axis,
                        numElements: scales.len() as u32,
                        scales: if scales.is_empty() {
                            std::ptr::null_mut()
                        } else {
                            scales.as_mut_ptr()
                        },
                        offsets: match offsets {
                            Some(offs) if !offs.is_empty() => offs.as_mut_ptr(),
                            _ => std::ptr::null_mut(),
                        },
                    },
                },
            },
            OwnedQuantStorage::Block {
                block_size,
                entries,
            } => Qnn_QuantizeParams_t {
                encodingDefinition: QNN_DEFINITION_DEFINED,
                quantizationEncoding: QNN_QUANTIZATION_ENCODING_BLOCK,
                __bindgen_anon_1: Qnn_QuantizeParams_t__bindgen_ty_1 {
                    blockEncoding: Qnn_BlockEncoding_t {
                        blockSize: if block_size.is_empty() {
                            std::ptr::null_mut()
                        } else {
                            block_size.as_mut_ptr()
                        },
                        scaleOffset: if entries.is_empty() {
                            std::ptr::null_mut()
                        } else {
                            entries.as_mut_ptr()
                        },
                    },
                },
            },
            OwnedQuantStorage::BlockwiseExpansion {
                entries,
                block_scales,
                struct_box,
            } => {
                struct_box.scaleOffsets = if entries.is_empty() {
                    std::ptr::null_mut()
                } else {
                    entries.as_mut_ptr()
                };
                struct_box.__bindgen_anon_1 = Qnn_BlockwiseExpansion_t__bindgen_ty_1 {
                    blocksScale8: if block_scales.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        block_scales.as_mut_ptr()
                    },
                };
                Qnn_QuantizeParams_t {
                    encodingDefinition: QNN_DEFINITION_DEFINED,
                    quantizationEncoding: QNN_QUANTIZATION_ENCODING_BLOCKWISE_EXPANSION,
                    __bindgen_anon_1: Qnn_QuantizeParams_t__bindgen_ty_1 {
                        blockwiseExpansion: &mut **struct_box as *mut Qnn_BlockwiseExpansion_t,
                    },
                }
            }
            OwnedQuantStorage::BwFloatBlock {
                bitwidth,
                block_size,
                entries,
            } => Qnn_QuantizeParams_t {
                encodingDefinition: QNN_DEFINITION_DEFINED,
                quantizationEncoding: QNN_QUANTIZATION_ENCODING_BW_FLOAT_BLOCK,
                __bindgen_anon_1: Qnn_QuantizeParams_t__bindgen_ty_1 {
                    bwFloatBlockEncoding: Qnn_BwFloatBlockEncoding_t {
                        bitwidth: *bitwidth as u32,
                        blockSize: block_size.as_mut_ptr(),
                        floatScaleOffset: entries.as_mut_ptr(),
                    },
                },
            },
        };

        let client_buf = match &mut self.static_bytes {
            Some(bytes) => Qnn_ClientBuffer_t {
                data: if bytes.is_empty() {
                    std::ptr::null_mut()
                } else {
                    bytes.as_mut_ptr().cast::<c_void>()
                },
                dataSize: bytes.len() as u32,
            },
            None => qnn_client_buffer_null(),
        };

        Qnn_Tensor_t {
            version: QNN_TENSOR_VERSION_1,
            __bindgen_anon_1: Qnn_Tensor_t__bindgen_ty_1 {
                v1: Qnn_TensorV1_t {
                    id: self.id,
                    name: self.name.as_ptr(),
                    type_: self.tensor_type,
                    dataFormat: QNN_TENSOR_DATA_FORMAT_DENSE,
                    dataType: self.data_type,
                    quantizeParams: quantize_params,
                    rank: self.dims.len() as u32,
                    dimensions: if self.dims.is_empty() {
                        std::ptr::null_mut()
                    } else {
                        self.dims.as_mut_ptr()
                    },
                    memType: QNN_TENSORMEMTYPE_RAW,
                    __bindgen_anon_1: Qnn_TensorV1_t__bindgen_ty_1 {
                        clientBuf: client_buf,
                    },
                },
            },
        }
    }
}

/// Metadata describing one graph boundary input or output tensor.
#[derive(Clone, Debug, PartialEq)]
pub struct IoTensorSpec {
    /// QNN tensor ID assigned by `QnnTensor_createGraphTensor` or recovered from binary metadata.
    pub qnn_id: u32,
    /// QNN tensor name inside the compiled graph.
    pub qnn_name: String,
    /// Original ONNX value name (for diagnostics).
    pub onnx_name: String,
    /// QNN element type (`Qnn_DataType_t`).
    pub data_type: Qnn_DataType_t,
    /// Static tensor shape.
    pub dims: Vec<u32>,
    /// Quantization encoding (if boundary tensor is quantized).
    pub quant: QuantEncoding,
    /// Expected contiguous byte size for this static tensor.
    pub byte_len: usize,
}

impl IoTensorSpec {
    pub fn new(
        qnn_id: u32,
        qnn_name: String,
        onnx_name: String,
        data_type: Qnn_DataType_t,
        dims: Vec<u32>,
        quant: QuantEncoding,
    ) -> Result<Self> {
        let elements = dims
            .iter()
            .try_fold(1usize, |acc, &d| acc.checked_mul(d as usize))
            .ok_or_else(|| QnnError::InvalidConfig {
                field: "tensor.dims",
                reason: format!("element count overflow for tensor '{onnx_name}' dims {dims:?}"),
            })?;
        let byte_len = qnn_dtype_storage_bytes(data_type, elements).ok_or_else(|| {
            QnnError::InvalidConfig {
                field: "tensor.data_type",
                reason: format!("unsupported QNN data type 0x{data_type:04x} for '{onnx_name}'"),
            }
        })?;
        Ok(Self {
            qnn_id,
            qnn_name,
            onnx_name,
            data_type,
            dims,
            quant,
            byte_len,
        })
    }
}

/// Descriptor for a weight tensor deduplicated inside a [`QnnSharedContext`].
#[derive(Clone, Debug)]
pub struct RegisteredContextWeight {
    pub weight_id: WeightId,
    /// QNN context-tensor ID if registered via `QnnTensor_createContextTensor`, or `0` if
    /// the backend required graph-local static tensors.
    pub context_tensor_id: u32,
    /// Canonical shared QNN tensor name (`"w_shared_<hash>"`).
    pub qnn_name: String,
    pub data_type: Qnn_DataType_t,
    pub dims: Vec<u32>,
    pub quant: QuantEncoding,
    /// True when registered once in the `QnnContext` via `QnnTensor_createContextTensor`.
    pub is_context_tensor: bool,
}

/// Observability statistics for a [`QnnSharedContext`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SharedContextStats {
    /// Number of unique constant weights registered in this context.
    pub unique_weights: usize,
    /// Cumulative raw bytes of unique weights registered in this context.
    pub unique_weight_bytes: u64,
    /// Number of times a graph reused an already-registered weight via `WeightId` match.
    pub deduplicated_weight_hits: usize,
    /// Logical size of repeated weight references. The backend may still need
    /// separate graph-local tensors; this is not a resident-memory estimate.
    pub deduplicated_bytes_saved: u64,
    /// Number of graphs compiled into this context.
    pub graphs_compiled: usize,
    /// Number of graphs retrieved from a deserialized context binary.
    pub graphs_retrieved: usize,
    /// Byte length of the most recently serialized context binary (if `serialize_binary` ran).
    pub last_serialized_binary_bytes: Option<usize>,
}

#[derive(Clone, Debug)]
pub struct RegisteredGraphInfo {
    pub name: String,
    pub handle: Qnn_GraphHandle_t,
    pub inputs: Vec<IoTensorSpec>,
    pub outputs: Vec<IoTensorSpec>,
}

// SAFETY: `Qnn_GraphHandle_t` is an opaque backend handle; graph execution is synchronized
// by the runtime/caller and kept alive by `Arc<QnnSharedContext>`.
unsafe impl Send for RegisteredGraphInfo {}
unsafe impl Sync for RegisteredGraphInfo {}

struct SharedContextInner {
    context_handle: Qnn_ContextHandle_t,
    from_binary: bool,
    context_tensors_supported: bool,
    weights: HashMap<WeightId, RegisteredContextWeight>,
    graphs: HashMap<String, RegisteredGraphInfo>,
    next_graph_ordinal: u64,
    stats: SharedContextStats,
}

// SAFETY: All access to `SharedContextInner` is serialized by `Mutex`.
unsafe impl Send for SharedContextInner {}

/// A general cross-session QNN context that shares weights and serializes multiple
/// compiled graphs into a single QNN `.bin` context binary.
///
/// Any number of [`crate::QnnExecutionProvider`] instances (e.g. `AR-64` prefill +
/// `AR-1` decode, multi-context buckets, speculative draft + verify, or sibling
/// sessions) can be constructed with `Arc::clone(&shared_ctx)` or attached via
/// [`nxrt_ep_api::SharedWeightGroup`].
pub struct QnnSharedContext {
    context_id: String,
    runtime: Arc<QnnRuntime>,
    inner: Mutex<SharedContextInner>,
    #[cfg(all(windows, target_arch = "aarch64"))]
    mapped_context: Option<crate::mapped_context::MappedContext>,
}

// SAFETY: `QnnRuntime` is `Send + Sync`, `inner` is protected by a `Mutex`,
// and the mapped context only shares immutable file bytes and a locked DMA registry.
unsafe impl Send for QnnSharedContext {}
unsafe impl Sync for QnnSharedContext {}

impl std::fmt::Debug for QnnSharedContext {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let stats = self.stats();
        f.debug_struct("QnnSharedContext")
            .field("backend", &self.runtime.backend())
            .field("stats", &stats)
            .finish()
    }
}

impl QnnSharedContext {
    /// Create a fresh shared `QnnContext` on `runtime` (with HTP weight sharing enabled
    /// when configured on `QnnBackendKind::Htp`, and GPU context hints on `QnnBackendKind::Gpu`).
    pub fn new(runtime: Arc<QnnRuntime>) -> Result<Arc<Self>> {
        let context_handle = create_qnn_context(&runtime)?;
        let context_id = format!(
            "{}:dev{}",
            runtime.backend().provider_name(),
            runtime.config().device_ordinal
        );
        Ok(Arc::new(Self {
            context_id,
            runtime,
            inner: Mutex::new(SharedContextInner {
                context_handle,
                from_binary: false,
                context_tensors_supported: true,
                weights: HashMap::new(),
                graphs: HashMap::new(),
                next_graph_ordinal: 0,
                stats: SharedContextStats::default(),
            }),
            #[cfg(all(windows, target_arch = "aarch64"))]
            mapped_context: None,
        }))
    }

    /// Reconstruct a shared `QnnContext` from a previously serialized single `.bin`
    /// context binary (`QnnContext_createFromBinary`).
    pub fn from_binary(runtime: Arc<QnnRuntime>, binary: &[u8]) -> Result<Arc<Self>> {
        if binary.is_empty() {
            return Err(QnnError::InvalidConfig {
                field: "context_binary",
                reason: "cannot create QnnContext from empty binary buffer".into(),
            });
        }
        let create_from_bin = runtime.vtable().contextCreateFromBinary.ok_or_else(|| {
            QnnError::MissingVtableEntry {
                backend: runtime.backend(),
                entry: "contextCreateFromBinary",
            }
        })?;

        let mut ctx_handle: Qnn_ContextHandle_t = std::ptr::null_mut();
        // SAFETY: `binary` stays alive for the synchronous `contextCreateFromBinary` call.
        let status =
            if runtime.backend() == QnnBackendKind::Htp && runtime.config().htp.share_resources {
                let mut share_cfg = htp_context_share_resources(true);
                let ctx_cfg = QnnContext_Config_t {
                    option: QNN_CONTEXT_CONFIG_OPTION_CUSTOM,
                    __bindgen_anon_1: QnnContext_Config_t__bindgen_ty_1 {
                        customConfig: (&mut share_cfg as *mut QnnHtpContext_CustomConfig_t).cast(),
                    },
                };
                let mut ptrs: [*const QnnContext_Config_t; 2] = [&ctx_cfg, std::ptr::null()];
                unsafe {
                    create_from_bin(
                        runtime.backend_handle(),
                        runtime.device_handle(),
                        ptrs.as_mut_ptr(),
                        binary.as_ptr().cast(),
                        binary.len() as Qnn_ContextBinarySize_t,
                        &mut ctx_handle,
                        std::ptr::null_mut(),
                    )
                }
            } else {
                unsafe {
                    create_from_bin(
                        runtime.backend_handle(),
                        runtime.device_handle(),
                        std::ptr::null_mut(),
                        binary.as_ptr().cast(),
                        binary.len() as Qnn_ContextBinarySize_t,
                        &mut ctx_handle,
                        std::ptr::null_mut(),
                    )
                }
            };
        if status != QNN_SUCCESS || ctx_handle.is_null() {
            return Err(QnnError::from_status(
                runtime.backend(),
                "QnnContext_createFromBinary",
                status,
                runtime.format_error_detail(status),
            ));
        }

        Ok(Self::adopt_binary(
            runtime,
            ctx_handle,
            #[cfg(all(windows, target_arch = "aarch64"))]
            None,
        ))
    }

    fn adopt_binary(
        runtime: Arc<QnnRuntime>,
        ctx_handle: Qnn_ContextHandle_t,
        #[cfg(all(windows, target_arch = "aarch64"))] mapped_context: Option<
            crate::mapped_context::MappedContext,
        >,
    ) -> Arc<Self> {
        let context_id = format!(
            "{}:dev{}:bin",
            runtime.backend().provider_name(),
            runtime.config().device_ordinal
        );
        Arc::new(Self {
            context_id,
            runtime,
            inner: Mutex::new(SharedContextInner {
                context_handle: ctx_handle,
                from_binary: true,
                context_tensors_supported: false,
                weights: HashMap::new(),
                graphs: HashMap::new(),
                next_graph_ordinal: 0,
                stats: SharedContextStats::default(),
            }),
            #[cfg(all(windows, target_arch = "aarch64"))]
            mapped_context,
        })
    }

    /// Load a shared `.bin` context binary from disk via [`Self::from_binary`].
    pub fn from_binary_file(runtime: Arc<QnnRuntime>, path: &Path) -> Result<Arc<Self>> {
        let bytes = std::fs::read(path).map_err(|source| QnnError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_binary(runtime, &bytes)
    }

    /// Load an HTP context using read-only FastRPC DMA imports from its file.
    ///
    /// Requires Windows ARM64, the QNN 2.40+ callback table, the read-only
    /// QnnSystem metadata API, and a FastRPC driver that supports file-backed
    /// DMA imports. This is opt-in and does not fall back to copying the
    /// binary. Use [`Self::from_binary_file`] for normal loading.
    pub fn from_mapped_binary_file(runtime: Arc<QnnRuntime>, path: &Path) -> Result<Arc<Self>> {
        #[cfg(all(windows, target_arch = "aarch64"))]
        {
            let mapped = crate::mapped_context::MappedContext::load(Arc::clone(&runtime), path)?;
            Ok(Self::adopt_binary(runtime, mapped.handle(), Some(mapped)))
        }
        #[cfg(not(all(windows, target_arch = "aarch64")))]
        {
            Err(QnnError::InvalidConfig {
                field: "context_binary",
                reason: format!(
                    "read-only DMA mapping of {} context '{}' requires Windows ARM64 HTP; use from_binary_file instead",
                    runtime.backend(),
                    path.display()
                ),
            })
        }
    }

    pub fn runtime(&self) -> &Arc<QnnRuntime> {
        &self.runtime
    }

    pub fn backend(&self) -> QnnBackendKind {
        self.runtime.backend()
    }

    /// Raw `Qnn_ContextHandle_t` for advanced operations such as `QnnMem_register`.
    pub fn raw_context_handle(&self) -> Qnn_ContextHandle_t {
        self.inner
            .lock()
            .expect("QnnSharedContext mutex poisoned")
            .context_handle
    }

    /// Allocate a unique graph name inside this shared context given an optional prefix.
    pub fn allocate_graph_name(&self, prefix: Option<&str>) -> String {
        let mut inner = self.inner.lock().expect("QnnSharedContext mutex poisoned");
        let base = prefix.unwrap_or("qnn_graph");
        if !inner.graphs.contains_key(base) && inner.next_graph_ordinal == 0 && prefix.is_some() {
            inner.next_graph_ordinal += 1;
            return base.to_string();
        }
        loop {
            let ordinal = inner.next_graph_ordinal;
            inner.next_graph_ordinal += 1;
            let candidate = if ordinal == 0 && prefix.is_some() {
                base.to_string()
            } else {
                format!("{base}_{ordinal}")
            };
            if !inner.graphs.contains_key(&candidate) {
                return candidate;
            }
        }
    }

    /// Register a constant weight tensor once in this shared context, deduplicating by
    /// content-addressed [`WeightId`] across all graphs and sessions sharing this context.
    pub fn get_or_register_weight(
        &self,
        data_type: Qnn_DataType_t,
        dims: &[u32],
        quant: &QuantEncoding,
        raw_bytes: &[u8],
    ) -> Result<RegisteredContextWeight> {
        self.register_weight(data_type, dims, quant, raw_bytes)
            .map(|(weight, _)| weight)
    }

    /// Return the prepared backing if context registration was attempted but
    /// declined; the caller can pin it through graph-local finalization.
    pub(crate) fn register_weight(
        &self,
        data_type: Qnn_DataType_t,
        dims: &[u32],
        quant: &QuantEncoding,
        raw_bytes: &[u8],
    ) -> Result<(RegisteredContextWeight, Option<Box<OwnedQnnTensor>>)> {
        let weight_id = WeightId::compute(data_type, dims, quant, raw_bytes);
        let mut inner = self.inner.lock().expect("QnnSharedContext mutex poisoned");

        if let Some(existing) = inner.weights.get(&weight_id).cloned() {
            inner.stats.deduplicated_weight_hits += 1;
            inner.stats.deduplicated_bytes_saved = inner
                .stats
                .deduplicated_bytes_saved
                .saturating_add(raw_bytes.len() as u64);
            return Ok((existing, None));
        }

        if inner.from_binary {
            return Err(QnnError::SharedContext {
                resource: format!("{weight_id:?}"),
                reason: "cannot register new static weights into a context loaded from binary; \
                         retrieve precompiled graphs via retrieve_graph instead"
                    .into(),
            });
        }

        let qnn_name = format!("w_shared_{}", weight_id.short_hex());
        let (is_context_tensor, context_tensor_id, graph_local_backing) = if inner
            .context_tensors_supported
            && let Some(create_ctx_tensor) = self.runtime.vtable().tensorCreateContextTensor
        {
            let mut owned = Box::new(OwnedQnnTensor::new(
                0,
                &qnn_name,
                QNN_TENSOR_TYPE_STATIC,
                data_type,
                dims,
                quant,
                Some(raw_bytes),
            )?);
            let mut raw_tensor = owned.to_raw_tensor();
            // SAFETY: `owned` remains live and unmoved for the synchronous call.
            let status = unsafe { create_ctx_tensor(inner.context_handle, &mut raw_tensor) };
            if status == QNN_SUCCESS {
                // SAFETY: `raw_tensor` is V1 and written by QNN with its assigned ID.
                let assigned_id = unsafe { qnn_tensor_id(&raw_tensor) };
                (true, assigned_id, None)
            } else if (status & 0xFFFF) == u64::from(crate::ffi::QNN_COMMON_ERROR_NOT_SUPPORTED) {
                // The rejected registration owns no QNN tensor. Hand its pinned
                // backing to graph registration rather than staging the bytes again.
                inner.context_tensors_supported = false;
                owned.set_id(0);
                (false, 0, Some(owned))
            } else {
                return Err(QnnError::from_status(
                    self.runtime.backend(),
                    "QnnTensor_createContextTensor",
                    status,
                    format!(
                        "weight '{qnn_name}' dims={dims:?} dtype=0x{data_type:04x}: {}",
                        self.runtime.format_error_detail(status)
                    ),
                ));
            }
        } else {
            (false, 0, None)
        };

        let entry = RegisteredContextWeight {
            weight_id,
            context_tensor_id,
            qnn_name,
            data_type,
            dims: dims.to_vec(),
            quant: quant.clone(),
            is_context_tensor,
        };
        inner.weights.insert(weight_id, entry.clone());
        inner.stats.unique_weights = inner.weights.len();
        inner.stats.unique_weight_bytes = inner
            .stats
            .unique_weight_bytes
            .saturating_add(raw_bytes.len() as u64);
        Ok((entry, graph_local_backing))
    }

    /// Create a new QNN graph inside this shared context with backend-specific HTP or GPU
    /// graph configuration (`opt_mode=3`, precision, VTCM, HVX threads, GPU precision).
    pub fn create_graph(&self, graph_name: &str) -> Result<Qnn_GraphHandle_t> {
        let inner = self.inner.lock().expect("QnnSharedContext mutex poisoned");
        if inner.from_binary {
            return Err(QnnError::SharedContext {
                resource: graph_name.to_string(),
                reason: "cannot create new graphs inside a context deserialized from binary; \
                         call retrieve_graph instead"
                    .into(),
            });
        }
        let create_fn =
            self.runtime
                .vtable()
                .graphCreate
                .ok_or_else(|| QnnError::MissingVtableEntry {
                    backend: self.runtime.backend(),
                    entry: "graphCreate",
                })?;
        let cname = CString::new(graph_name).map_err(|_| QnnError::InvalidConfig {
            field: "graph_name",
            reason: format!("graph name '{graph_name}' contains an interior NUL byte"),
        })?;

        let mut graph_handle: Qnn_GraphHandle_t = std::ptr::null_mut();
        let status = create_graph_with_backend_config(
            &self.runtime,
            create_fn,
            inner.context_handle,
            &cname,
            &mut graph_handle,
        );
        if status != QNN_SUCCESS || graph_handle.is_null() {
            return Err(QnnError::from_status(
                self.runtime.backend(),
                "QnnGraph_create",
                status,
                format!(
                    "graph '{graph_name}': {}",
                    self.runtime.format_error_detail(status)
                ),
            ));
        }
        Ok(graph_handle)
    }

    /// Record metadata for a freshly finalized graph in this shared context.
    ///
    /// # Safety
    /// `handle` must be a valid, finalized `Qnn_GraphHandle_t` owned by `self`.
    pub(crate) unsafe fn record_finalized_graph(
        &self,
        name: String,
        handle: Qnn_GraphHandle_t,
        inputs: Vec<IoTensorSpec>,
        outputs: Vec<IoTensorSpec>,
    ) {
        let mut inner = self.inner.lock().expect("QnnSharedContext mutex poisoned");
        inner.graphs.insert(
            name.clone(),
            RegisteredGraphInfo {
                name,
                handle,
                inputs,
                outputs,
            },
        );
        inner.stats.graphs_compiled += 1;
    }

    /// Retrieve a previously compiled graph by name from a context restored via
    /// [`Self::from_binary`] (calling `QnnGraph_retrieve`).
    pub fn retrieve_graph(&self, graph_name: &str) -> Result<Qnn_GraphHandle_t> {
        let mut inner = self.inner.lock().expect("QnnSharedContext mutex poisoned");
        if let Some(info) = inner.graphs.get(graph_name) {
            return Ok(info.handle);
        }
        let retrieve_fn =
            self.runtime
                .vtable()
                .graphRetrieve
                .ok_or_else(|| QnnError::MissingVtableEntry {
                    backend: self.runtime.backend(),
                    entry: "graphRetrieve",
                })?;
        let cname = CString::new(graph_name).map_err(|_| QnnError::InvalidConfig {
            field: "graph_name",
            reason: format!("graph name '{graph_name}' contains an interior NUL byte"),
        })?;
        let mut handle: Qnn_GraphHandle_t = std::ptr::null_mut();
        // SAFETY: `cname` stays alive for the synchronous call.
        let status = unsafe { retrieve_fn(inner.context_handle, cname.as_ptr(), &mut handle) };
        if status != QNN_SUCCESS || handle.is_null() {
            return Err(QnnError::from_status(
                self.runtime.backend(),
                "QnnGraph_retrieve",
                status,
                format!(
                    "graph '{graph_name}': {}",
                    self.runtime.format_error_detail(status)
                ),
            ));
        }
        inner.graphs.insert(
            graph_name.to_string(),
            RegisteredGraphInfo {
                name: graph_name.to_string(),
                handle,
                inputs: Vec::new(),
                outputs: Vec::new(),
            },
        );
        inner.stats.graphs_retrieved += 1;
        Ok(handle)
    }

    /// Serialize the entire shared context (all finalized graphs + ONE deduplicated copy of
    /// shared weights) into a single QNN context binary blob via `QnnContext_getBinary`.
    pub fn serialize_binary(&self) -> Result<Vec<u8>> {
        let mut inner = self.inner.lock().expect("QnnSharedContext mutex poisoned");
        let get_size_fn = self.runtime.vtable().contextGetBinarySize.ok_or_else(|| {
            QnnError::MissingVtableEntry {
                backend: self.runtime.backend(),
                entry: "contextGetBinarySize",
            }
        })?;
        let get_bin_fn =
            self.runtime
                .vtable()
                .contextGetBinary
                .ok_or_else(|| QnnError::MissingVtableEntry {
                    backend: self.runtime.backend(),
                    entry: "contextGetBinary",
                })?;

        let mut required_size: Qnn_ContextBinarySize_t = 0;
        // SAFETY: valid out-pointer.
        let status = unsafe { get_size_fn(inner.context_handle, &mut required_size) };
        if status != QNN_SUCCESS {
            return Err(QnnError::from_status(
                self.runtime.backend(),
                "QnnContext_getBinarySize",
                status,
                self.runtime.format_error_detail(status),
            ));
        }
        let buf_len = usize::try_from(required_size).map_err(|_| QnnError::SharedContext {
            resource: "context_binary".into(),
            reason: format!("context binary size {required_size} exceeds host address space"),
        })?;
        let mut buf = vec![0u8; buf_len];
        let mut written: Qnn_ContextBinarySize_t = 0;
        // SAFETY: `buf` is uniquely owned and has `buf_len` writable bytes.
        let status = unsafe {
            get_bin_fn(
                inner.context_handle,
                buf.as_mut_ptr().cast(),
                required_size,
                &mut written,
            )
        };
        if status != QNN_SUCCESS {
            return Err(QnnError::from_status(
                self.runtime.backend(),
                "QnnContext_getBinary",
                status,
                self.runtime.format_error_detail(status),
            ));
        }
        let written_usize = usize::try_from(written).unwrap_or(buf_len).min(buf_len);
        buf.truncate(written_usize);
        inner.stats.last_serialized_binary_bytes = Some(written_usize);
        Ok(buf)
    }

    /// Serialize this shared context directly to a single `.bin` file on disk.
    pub fn save_binary_to_file(&self, path: &Path) -> Result<usize> {
        let bytes = self.serialize_binary()?;
        let len = bytes.len();
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent).map_err(|source| QnnError::Io {
                path: parent.to_path_buf(),
                source,
            })?;
        }
        std::fs::write(path, &bytes).map_err(|source| QnnError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Ok(len)
    }

    /// Inspect a serialized context binary using `QnnSystem` if available.
    pub fn inspect_binary(&self, binary: &[u8]) -> Result<ContextBinaryMetadata> {
        self.runtime.inspect_context_binary(binary)
    }

    /// Snapshot current weight-sharing and graph registration statistics.
    pub fn stats(&self) -> SharedContextStats {
        self.inner
            .lock()
            .expect("QnnSharedContext mutex poisoned")
            .stats
            .clone()
    }

    /// List graph names registered in this shared context.
    pub fn graph_names(&self) -> Vec<String> {
        let inner = self.inner.lock().expect("QnnSharedContext mutex poisoned");
        let mut names: Vec<String> = inner.graphs.keys().cloned().collect();
        names.sort();
        names
    }

    /// Logical size of the unique registered weights, not a Host allocation.
    pub fn unique_weight_bytes(&self) -> usize {
        usize::try_from(self.stats().unique_weight_bytes).unwrap_or(usize::MAX)
    }
}

/// Wrapper storing an `Arc<QnnSharedContext>` inside an [`nxrt_ep_api::SharedWeightGroup`].
pub struct QnnSharedContextArtifact {
    context: Arc<QnnSharedContext>,
}

impl QnnSharedContextArtifact {
    pub fn new(context: Arc<QnnSharedContext>) -> Self {
        Self { context }
    }

    pub fn context(&self) -> &Arc<QnnSharedContext> {
        &self.context
    }
}

impl nxrt_ep_api::SharedEpContextArtifact for QnnSharedContextArtifact {
    fn context_id(&self) -> &str {
        &self.context.context_id
    }

    fn byte_size(&self) -> usize {
        self.context.unique_weight_bytes()
    }

    fn profile_count(&self) -> usize {
        self.context.graph_names().len()
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

impl Drop for QnnSharedContext {
    fn drop(&mut self) {
        #[cfg(all(windows, target_arch = "aarch64"))]
        if let Some(mapped) = self.mapped_context.take() {
            drop(mapped);
            return;
        }
        let inner = self
            .inner
            .get_mut()
            .expect("QnnSharedContext mutex poisoned on drop");
        if !inner.context_handle.is_null()
            && let Some(free_fn) = self.runtime.vtable().contextFree
        {
            // SAFETY: `context_handle` was created on `self.runtime` and is freed once before
            // `self.runtime` (`Arc<QnnRuntime>`) drops.
            let _ = unsafe { free_fn(inner.context_handle, std::ptr::null_mut()) };
            inner.context_handle = std::ptr::null_mut();
        }
    }
}

#[cfg(all(test, not(all(windows, target_arch = "aarch64"))))]
#[test]
fn mapped_context_requires_explicit_platform_support() {
    let (runtime, _) = crate::mock::mock_runtime(crate::QnnConfig::htp(), false, false, false);
    let error = QnnSharedContext::from_mapped_binary_file(runtime, Path::new("not-opened.bin"))
        .expect_err("explicit mapping must not attempt a copied load on unsupported platforms");
    assert!(
        matches!(error, QnnError::InvalidConfig { field: "context_binary", reason }
        if reason.contains("Windows ARM64 HTP") && reason.contains("from_binary_file"))
    );
}

fn create_qnn_context(runtime: &QnnRuntime) -> Result<Qnn_ContextHandle_t> {
    let create_fn = runtime
        .vtable()
        .contextCreate
        .ok_or_else(|| QnnError::MissingVtableEntry {
            backend: runtime.backend(),
            entry: "contextCreate",
        })?;
    let mut ctx_handle: Qnn_ContextHandle_t = std::ptr::null_mut();

    let status = match runtime.backend() {
        QnnBackendKind::Htp => {
            let htp = &runtime.config().htp;
            let mut htp_customs: Vec<QnnHtpContext_CustomConfig_t> = Vec::with_capacity(3);
            if htp.weight_sharing_enabled {
                htp_customs.push(htp_context_weight_sharing(true));
            }
            if htp.io_mem_estimation {
                htp_customs.push(htp_context_io_mem_estimation(true));
            }
            if !htp_customs.is_empty() {
                let ctx_cfgs: Vec<QnnContext_Config_t> = htp_customs
                    .iter_mut()
                    .map(|c| QnnContext_Config_t {
                        option: QNN_CONTEXT_CONFIG_OPTION_CUSTOM,
                        __bindgen_anon_1: QnnContext_Config_t__bindgen_ty_1 {
                            customConfig: (c as *mut QnnHtpContext_CustomConfig_t).cast(),
                        },
                    })
                    .collect();
                let mut ptrs: Vec<*const QnnContext_Config_t> =
                    ctx_cfgs.iter().map(|c| c as *const _).collect();
                ptrs.push(std::ptr::null());
                // SAFETY: `htp_customs`, `ctx_cfgs`, and `ptrs` stay alive for the synchronous call.
                unsafe {
                    create_fn(
                        runtime.backend_handle(),
                        runtime.device_handle(),
                        ptrs.as_mut_ptr(),
                        &mut ctx_handle,
                    )
                }
            } else {
                // SAFETY: NULL config creates default context.
                unsafe {
                    create_fn(
                        runtime.backend_handle(),
                        runtime.device_handle(),
                        std::ptr::null_mut(),
                        &mut ctx_handle,
                    )
                }
            }
        }
        QnnBackendKind::Gpu => {
            let perf_hint = match runtime.config().gpu.performance_hint {
                GpuPerformanceHint::High => QNN_GPU_CONTEXT_PERF_HINT_HIGH,
                GpuPerformanceHint::Normal => QNN_GPU_CONTEXT_PERF_HINT_NORMAL,
                GpuPerformanceHint::Low => QNN_GPU_CONTEXT_PERF_HINT_LOW,
            };
            let repo_cstr = match &runtime.config().gpu.kernel_repo_dir {
                Some(dir) => {
                    Some(CString::new(dir.to_string_lossy().as_bytes()).map_err(|_| {
                        QnnError::InvalidConfig {
                            field: "gpu.kernel_repo_dir",
                            reason: "path contains an interior NUL byte".into(),
                        }
                    })?)
                }
                None => None,
            };
            let mut gpu_customs: Vec<QnnGpuContext_CustomConfig_t> = Vec::with_capacity(2);
            gpu_customs.push(QnnGpuContext_CustomConfig_t {
                option: QNN_GPU_CONTEXT_CONFIG_OPTION_PERF_HINT,
                __bindgen_anon_1: QnnGpuContext_CustomConfig_t__bindgen_ty_1 {
                    perfHint: perf_hint,
                },
            });
            if let Some(ref cs) = repo_cstr {
                gpu_customs.push(QnnGpuContext_CustomConfig_t {
                    option: QNN_GPU_CONTEXT_CONFIG_OPTION_KERNEL_REPO_DIR,
                    __bindgen_anon_1: QnnGpuContext_CustomConfig_t__bindgen_ty_1 {
                        kernelRepoDir: cs.as_ptr(),
                    },
                });
            }
            let ctx_cfgs: Vec<QnnContext_Config_t> = gpu_customs
                .iter_mut()
                .map(|c| QnnContext_Config_t {
                    option: QNN_CONTEXT_CONFIG_OPTION_CUSTOM,
                    __bindgen_anon_1: QnnContext_Config_t__bindgen_ty_1 {
                        customConfig: (c as *mut QnnGpuContext_CustomConfig_t).cast(),
                    },
                })
                .collect();
            let mut ptrs: Vec<*const QnnContext_Config_t> =
                ctx_cfgs.iter().map(|c| c as *const _).collect();
            ptrs.push(std::ptr::null());
            // SAFETY: `repo_cstr`, `gpu_customs`, `ctx_cfgs`, `ptrs` are all alive during call.
            unsafe {
                create_fn(
                    runtime.backend_handle(),
                    runtime.device_handle(),
                    ptrs.as_mut_ptr(),
                    &mut ctx_handle,
                )
            }
        }
    };

    if status != QNN_SUCCESS || ctx_handle.is_null() {
        return Err(QnnError::from_status(
            runtime.backend(),
            "QnnContext_create",
            status,
            runtime.format_error_detail(status),
        ));
    }
    Ok(ctx_handle)
}

fn create_graph_with_backend_config(
    runtime: &QnnRuntime,
    create_fn: unsafe extern "C" fn(
        Qnn_ContextHandle_t,
        *const std::ffi::c_char,
        *mut *const QnnGraph_Config_t,
        *mut Qnn_GraphHandle_t,
    ) -> crate::ffi::Qnn_ErrorHandle_t,
    context_handle: Qnn_ContextHandle_t,
    cname: &CString,
    out_graph: &mut Qnn_GraphHandle_t,
) -> crate::ffi::Qnn_ErrorHandle_t {
    match runtime.backend() {
        QnnBackendKind::Htp => {
            let htp = &runtime.config().htp;
            let mut customs: Vec<QnnHtpGraph_CustomConfig_t> = Vec::with_capacity(6);
            if htp.optimization_level > 0 {
                customs.push(htp_graph_optimization_level(f32::from(
                    htp.optimization_level.clamp(1, 3),
                )));
            }
            if htp.precision == HtpPrecision::Float16 {
                customs.push(htp_graph_precision(QNN_PRECISION_FLOAT16));
            }
            if htp.enable_high_precision_sigmoid {
                customs.push(QnnHtpGraph_CustomConfig_t {
                    option: crate::ffi::QNN_HTP_GRAPH_CONFIG_OPTION_HIGH_PRECISION_SIGMOID,
                    __bindgen_anon_1: crate::ffi::QnnHtpGraph_CustomConfig_t__bindgen_ty_1 {
                        highPrecisionSigmoid: true,
                    },
                });
            }
            if let Some(vtcm) = htp.vtcm_size_mb {
                customs.push(htp_graph_vtcm_size_mb(vtcm));
            }
            if let Some(hvx) = htp.num_hvx_threads {
                customs.push(htp_graph_num_hvx_threads(u64::from(hvx)));
            }
            if htp.enable_dlbc {
                customs.push(htp_graph_enable_dlbc(true));
            }
            if htp.enable_dlbc_weights {
                customs.push(htp_graph_enable_dlbc_weights(true));
            }
            if htp.weights_packing {
                customs.push(htp_graph_weights_packing(true));
            }
            if htp.advanced_activation_fusion {
                customs.push(htp_graph_advanced_activation_fusion(true));
            }
            if htp.enable_slc_allocator {
                customs.push(htp_graph_enable_slc_allocator(true));
            }
            if htp.enable_vtcm_retention {
                customs.push(htp_graph_enable_vtcm_retention(true));
            }
            if htp.enable_cached_weights {
                customs.push(htp_graph_enable_cached_weights(true));
            }
            if customs.is_empty() {
                // SAFETY: NULL config requests default HTP graph settings.
                return unsafe {
                    create_fn(
                        context_handle,
                        cname.as_ptr(),
                        std::ptr::null_mut(),
                        out_graph,
                    )
                };
            }
            let graph_cfgs: Vec<QnnGraph_Config_t> = customs
                .iter_mut()
                .map(|c| QnnGraph_Config_t {
                    option: QNN_GRAPH_CONFIG_OPTION_CUSTOM,
                    __bindgen_anon_1: QnnGraph_Config_t__bindgen_ty_1 {
                        customConfig: (c as *mut QnnHtpGraph_CustomConfig_t).cast(),
                    },
                })
                .collect();
            let mut ptrs: Vec<*const QnnGraph_Config_t> =
                graph_cfgs.iter().map(|c| c as *const _).collect();
            ptrs.push(std::ptr::null());
            // SAFETY: `customs`, `graph_cfgs`, and `ptrs` remain live for the synchronous call.
            unsafe { create_fn(context_handle, cname.as_ptr(), ptrs.as_mut_ptr(), out_graph) }
        }
        QnnBackendKind::Gpu => {
            let gpu = &runtime.config().gpu;
            let precision = match gpu.precision {
                GpuPrecision::Float32 => QNN_GPU_PRECISION_FP32,
                GpuPrecision::Float16 => QNN_GPU_PRECISION_FP16,
                GpuPrecision::Hybrid => QNN_GPU_PRECISION_HYBRID,
                GpuPrecision::UserProvided => QNN_GPU_PRECISION_USER_PROVIDED,
            };
            let mut gpu_custom = QnnGpuGraph_CustomConfig_t {
                precision,
                disableMemoryOptimizations: u8::from(gpu.disable_memory_optimizations),
                disableNodeOptimizations: u8::from(gpu.disable_node_optimizations),
                disableQueueRecording: u8::from(gpu.disable_queue_recording),
            };
            let graph_cfg = QnnGraph_Config_t {
                option: QNN_GRAPH_CONFIG_OPTION_CUSTOM,
                __bindgen_anon_1: QnnGraph_Config_t__bindgen_ty_1 {
                    customConfig: (&mut gpu_custom as *mut QnnGpuGraph_CustomConfig_t).cast(),
                },
            };
            let mut ptrs: [*const QnnGraph_Config_t; 2] = [&graph_cfg, std::ptr::null()];
            // SAFETY: `gpu_custom`, `graph_cfg`, and `ptrs` stay alive for the synchronous call.
            unsafe { create_fn(context_handle, cname.as_ptr(), ptrs.as_mut_ptr(), out_graph) }
        }
    }
}
