//! CUDA operator kernels keyed by op type and domain. Kernels use runtime
//! shapes and node attributes, not model-specific constants.
//! See `docs/execution/CUDA_COVERAGE.md` for supported operators and backends.

use std::sync::Arc;

use nxrt_ep_api::{OpKey, OpRegistry};

use crate::runtime::CudaRuntime;

/// Capability required to extract a sealed allocation's device address for a
/// kernel launch.
///
/// The type is visible to the provider module so it can constrain the sealed
/// allocation API, but only descendants of `kernels` can mint a value. Safe
/// external callers therefore cannot turn an admitted bank back into a mutable
/// `DeviceBuffer` or raw address.
pub(crate) struct SealedLaunchAccess(());

impl SealedLaunchAccess {
    fn new() -> Self {
        Self(())
    }
}

pub mod activations;
pub(crate) mod affine_moe;
pub mod argreduce;
pub mod attention;
pub mod batch_normalization;
pub mod bit_cast;
mod bit_packing;
pub mod bitwise;
pub mod block_quant;
pub mod block_quantized_matmul;
pub mod block_quantized_moe;
pub mod cast;
pub mod causal_conv_with_state;
pub mod compressed_sparse_attention;
pub mod constant;
pub mod constant_of_shape;
pub mod conv;
pub mod conv_transpose;
mod conv_transpose_ort;
pub mod csa_checkpoint;
mod csa_layout;
pub mod csa_state_group;
pub mod cumprod;
pub mod cumsum;
pub mod data_transform;
pub(crate) mod deform_conv;
mod dequantize_packed;
mod dequantize_packed_gather;
mod det;
pub(crate) mod device_argmax;
pub(crate) mod device_token_writer;
pub mod dft;
pub mod dropout;
pub mod dsa_index_select;
pub mod einsum;
pub mod elementwise;
pub mod expert_route_telemetry;
mod flash_attention;
pub mod fused_gelu;
pub mod fused_gemm;
pub mod gather;
pub mod gather_block_quantized;
pub mod gemm;
pub mod global_reduction;
mod gqa_decode;
mod gqa_decode_bf16;
mod gqa_decode_fp16;
pub mod grid_sample;
mod grid_sample_ort;
pub mod group_normalization;
pub mod group_query_attention;
mod grouped_matmul;
pub use grouped_matmul::PACKED_GROUPED_CAPTURE_ERROR_ROUTE;
pub mod hardmax;
pub mod index_share;
pub mod index_transform;
pub mod indexing;
pub mod kv_cache_capacity_append;
pub(crate) mod kv_stride;
pub mod linalg_ops;
pub mod linear_attention;
pub mod log_softmax;
pub mod marlin_gemm;
pub mod matmul;
pub mod matmul_nbits;
mod max_roi_pool;
mod max_unpool;
mod mean_variance_normalization;
mod metadata_workspace;
pub mod mod_op;
pub mod movement;
pub mod multi_head_attention;
pub mod nary;
mod negative_log_likelihood_loss;
pub mod non_max_suppression;
pub mod nonzero;
pub mod normalization;
pub mod onehot;
mod packed_validation;
pub mod packed_varlen_attention;
pub mod pad;
pub mod paged_attention;
pub mod planar_block_decode;
pub mod planar_block_moe;
pub mod pointwise;
pub mod pooling;
pub mod prelu;
pub mod qlinear_matmul;
pub mod qmoe;
mod qmoe_gemm;
mod qmoe_grouping;
pub mod quantization;
mod random;
pub mod range;
pub mod reduce;
pub mod resize;
mod reverse_sequence;
mod rnn;
mod roi_align;
pub mod rotary_embedding;
pub mod shape;
pub mod size;
pub mod softmax;
pub mod sparse_kv_gather;
pub mod standard_attention;
pub(crate) mod standard_claims;
pub mod stft;
pub mod structural;
pub mod tensor_scatter;
pub mod topk;
pub mod trilu;
pub mod unary_predicate;
pub mod unique;
pub mod varlen_attention;
mod varlen_workspace;
pub mod where_op;
pub mod window;

use activations::ActivationFactory;
use elementwise::{BinaryFactory, BinaryOp, StandardGeluFactory, UnaryFactory, UnaryOp};
use pointwise::{
    CmpFactory, CmpOp, LogicalFactory, LogicalOp, NotFactory, UnaryMathFactory, UnaryMathOp,
};

/// The ops the CUDA EP implements today.
///
/// * **GEMM family** — `MatMul`, `Gemm`, `FusedMatMulBias`, and `FusedGemm`
///   (cuBLASLt; the fused ops use native bias/activation epilogues).
/// * **Elementwise unary** — `Relu`, `Sqrt`, `Erf`, `Tanh` (+ `Sigmoid`),
///   standard and `com.microsoft` `Gelu`, and `com.microsoft` `Silu`, via
///   runtime-compiled NVRTC kernels (`Silu` matches the CPU EP's f32 coverage;
///   the others support f32/f16/bf16).
/// * **Elementwise binary (NumPy broadcasting)** — `Add`, `Sub`, `Mul`, `Div`,
///   `Pow`, `Min`, `Max`, via f32/f16/bf16 NVRTC kernels.
/// * **Attention** — the SDPA/GQA baseline (`com.microsoft` domain; cuBLAS
///   batched GEMM + NVRTC softmax), the §13.3 binding a cuDNN-fused SDPA /
///   FlashAttention-3 shim drops in behind.
/// * **Softmax** — cuDNN `cudnnSoftmaxForward` (f32/f16/bf16; legacy
///   coerce-to-2D at opset ≤ 12, per-axis at opset ≥ 13), with f32 NVRTC fallback.
/// * **Normalization** — fused NVRTC `LayerNormalization` (ai.onnx +
///   `com.microsoft`), `RMSNormalization` / `SimplifiedLayerNormalization`, and
///   `SkipLayerNormalization` and `SkipSimplifiedLayerNormalization` (residual add fused into the norm).
/// * **Cast / CastLike** — NVRTC element-wise dtype conversion (f32/f64/f16/bf16/
///   int8-64/uint8-64/bool).
/// * **Reductions** — cuDNN `ReduceSum`/`ReduceMean` (f32/f16/bf16, f32 NVRTC
///   fallback) plus NVRTC `ReduceMax`/`ReduceMin`, and the f32 NVRTC family
///   `ReduceProd`, `ReduceSumSquare`, `ReduceL1`, `ReduceL2`, `ReduceLogSum`,
///   `ReduceLogSumExp`; arbitrary axes and keepdims.
/// * **Pooling** — cuDNN `MaxPool`/undilated `AveragePool` for 2-D NCHW;
///   NVRTC for dilated N-D `AveragePool` and `LpPool`.
/// * **Pointwise unary math** — `Abs`, `Neg`, `Reciprocal`, `Exp`, `Log`,
///   `Sign`, `Floor`, `Ceil`, `Round`, `Sin`, `Cos`, `Softplus`, and the
///   trigonometric/hyperbolic family `Tan`, `Sinh`, `Cosh`, `Asin`, `Acos`,
///   `Atan`, `Asinh`, `Acosh`, `Atanh` (NVRTC f32/f16/bf16, formulas matched to
///   the CPU EP `unary_math.rs`).
/// * **Logical** — `Not` (bool), `And`, `Or`, `Xor` (bool, broadcasting).
/// * **Comparison** — `Equal`, `Greater`, `Less`, `GreaterOrEqual`,
///   `LessOrEqual` (f32/i32/i64 operands → bool, broadcasting; `Equal` also
///   accepts bool operands).
/// * **Movement/construction** — `Concat`, `Expand`, `Pad`, `Range`, `Reshape`, `Slice`, `Split`,
///   `Squeeze`, `Tile`, `Transpose`, `Unsqueeze`, `Identity`, `Flatten`, plus
///   broadcasting `Where` and triangular-mask `Trilu`.
/// * **Metadata** — `Shape`, `Size` (host-computed Int64, uploaded to device).
/// * **Activations (extended)** — `Swish` (opset 24) and `ThresholdedRelu`
///   (opset 10), attribute-driven f32/f16/bf16.
/// * **Variadic elementwise** — `Sum` and `Mean` (f32/f16/bf16, NumPy
///   broadcasting across a variadic input list).
/// * **Modulo** — `Mod` (f32 with `fmod=1`, plus i32/i64 truncated and
///   floor modulo).
/// * **Bitwise** — `BitwiseAnd`, `BitwiseOr`, `BitwiseXor`, `BitwiseNot`
///   (all integer dtypes, broadcasting) and native integer `BitShift` from
///   opset 11, matched to the CPU EP.
/// * **LogSoftmax / Hardmax** — numerically-stable axis-reduction ops
///   (f32/f16/bf16), matched to the CPU EP; `LogSoftmax` uses the stable
///   shifted-logsumexp formulation.
/// * **Fused GELU (`com.microsoft`)** — `BiasGelu` (exact GELU of `X+bias`),
///   `FastGelu` (tanh GELU of `X`+ optional bias), and `QuickGelu`
///   (`X·sigmoid(alpha·X)`), f32/f16/bf16, matched to the CPU EP
///   `contrib_fused.rs` (GELU evaluated in `double`).
/// * **CumProd** — deterministic per-lane cumulative product with the
///   `exclusive`/`reverse` attributes, mirroring the `CumSum` scan.
/// * **ArgMax / ArgMin** — axis reduction to `Int64` indices (f32/f16/bf16)
///   honouring `keepdims` and `select_last_index`, matched to the CPU EP
///   `selection.rs` tie-breaking.
///
/// See `docs/execution/CUDA_COVERAGE.md` for the full op → backend mapping matrix and the
/// prioritised list of remaining / custom-kernel ops.
pub const CUDA_COVERED_OPS: &[&str] = &[
    "MatMul",
    "Einsum",
    "SwiGLU",
    "GeGLU",
    "Expm1",
    "Log1p",
    "LogCumSumExp",
    "Pack",
    "Unpack",
    "GroupedMatMul",
    "AffineQuantizedGroupedMatMul",
    "PackedGroupedMatMul",
    "AffineQuantizedGather",
    "DequantizePackedGather",
    "MatMulNBits",
    "QMoE",
    "BlockQuantizedMatMul",
    "BlockQuantizedMoE",
    "SparseKvGather",
    "CompressedSparseAttention",
    "IndexShare",
    "DsaIndexSelect",
    "KvCacheCapacityAppend",
    "PackedVarlenAttention",
    "VarlenAttention",
    "Gemm",
    "FusedMatMulBias",
    "FusedGemm",
    "Conv",
    "DFT",
    "Det",
    "STFT",
    "MaxPool",
    "MaxUnpool",
    "AveragePool",
    "LpPool",
    "Relu",
    "Sqrt",
    "Erf",
    "Tanh",
    "Sigmoid",
    "Gelu",
    "Silu",
    "Add",
    "Sub",
    "Mul",
    "Div",
    "Pow",
    "Min",
    "Max",
    "Attention",
    "GroupQueryAttention",
    "MultiHeadAttention",
    "PagedAttention",
    "RotaryEmbedding",
    "Softmax",
    "LayerNormalization",
    "SkipLayerNormalization",
    "SkipSimplifiedLayerNormalization",
    "SimplifiedLayerNormalization",
    "RMSNormalization",
    "Cast",
    "CastLike",
    "BitCast",
    "ReduceSum",
    "ReduceMean",
    nxrt_ep_api::negative_log_likelihood_loss::OP,
    "ReduceMax",
    "ReduceMin",
    "ReduceProd",
    "ReduceSumSquare",
    "ReduceL1",
    "ReduceL2",
    "ReduceLogSum",
    "ReduceLogSumExp",
    "Abs",
    "Neg",
    "Reciprocal",
    "Exp",
    "Log",
    "Sign",
    "Floor",
    "Ceil",
    "Round",
    "Sin",
    "Cos",
    "Softplus",
    "Mish",
    "Tan",
    "Sinh",
    "Cosh",
    "Asin",
    "Acos",
    "Atan",
    "Asinh",
    "Acosh",
    "Atanh",
    "Not",
    "And",
    "Or",
    "Xor",
    "Equal",
    "Greater",
    "Less",
    "GreaterOrEqual",
    "LessOrEqual",
    "LeakyRelu",
    "Elu",
    "HardSigmoid",
    "Clip",
    "Softsign",
    "Selu",
    "Celu",
    "Gather",
    "Shape",
    "Constant",
    "ConstantOfShape",
    "RandomNormal",
    "RandomNormalLike",
    "RandomUniform",
    "RandomUniformLike",
    "Concat",
    "Expand",
    "Reshape",
    "Slice",
    "Split",
    "Squeeze",
    "Tile",
    "Transpose",
    "Unsqueeze",
    "Where",
    "TopK",
    "CumSum",
    "GatherElements",
    "ScatterElements",
    "OneHot",
    "Identity",
    "Flatten",
    "Size",
    "Trilu",
    "Swish",
    "ThresholdedRelu",
    "Sum",
    "Mean",
    "Mod",
    "IsInf",
    "IsNaN",
    "PRelu",
    "BitwiseAnd",
    "BitwiseOr",
    "BitwiseXor",
    "BitwiseNot",
    "BitShift",
    "LogSoftmax",
    "Hardmax",
    "BiasGelu",
    "FastGelu",
    "QuickGelu",
    "CumProd",
    "ArgMax",
    "ArgMin",
    "GatherND",
    "DepthToSpace",
    "SpaceToDepth",
    "ReverseSequence",
    "EyeLike",
    "Pad",
    "Range",
    "RNN",
    "GRU",
    "LSTM",
    "ScatterND",
    "TensorScatter",
    "HannWindow",
    "HammingWindow",
    "BlackmanWindow",
    "QuantizeLinear",
    "DequantizeLinear",
    "DequantizePacked",
    "Dropout",
    "NonZero",
    "NonMaxSuppression",
    "Unique",
    "AffineGrid",
    "BatchNormalization",
    "Compress",
    "DynamicQuantizeLinear",
    "GlobalAveragePool",
    "GlobalLpPool",
    "GlobalMaxPool",
    "LpNormalization",
    "InstanceNormalization",
    "GroupNormalization",
    "MeanVarianceNormalization",
    "CenterCropPad",
    "Col2Im",
    "QLinearMatMul",
    "Resize",
    "ConvTranspose",
    "DeformConv",
    "MaxRoiPool",
    "GridSample",
    "RoiAlign",
    "GatherBlockQuantized",
    "CausalConvWithState",
    "LinearAttention",
    "linalg_inv",
    "linalg_cholesky_ex",
    "linalg_solve_triangular",
    "linalg_lu_factor_ex",
    "linalg_lu_solve",
    "linalg_qr",
    "linalg_svd",
    "linalg_eigh",
];

// ─── Kernel-registry descriptor derivation (plugin-EP advertisement) ──────────
//
// The ORT plugin cdylib must advertise each kernel to ORT under its *real*
// `(op_type, domain)` — a `com.microsoft` node can never match a kernel
// advertised in the default (`""`) domain. Rather than hand-maintain a second
// flat list that can drift from the kernels (the `CUDA_COVERED_OPS` names carry
// no domain), the descriptors below are derived from the same `OpRegistry` the
// EP dispatches on, so the advertised `(op_type, domain, since_version)` is the
// registration by construction. Mirrors the CPU EP's
// `build_cpu_registry_with_descriptors` pattern.

use nxrt_ir::DataType;
use nxrt_ir::opset26::{BIT_CAST_TYPES, CUM_PROD_TYPES};

/// Descriptor of one registered CUDA op for plugin kernel-registry
/// advertisement. Derived from the real [`OpRegistry`] registration keys — not
/// hand-maintained.
#[derive(Clone, Debug)]
pub struct CudaOpDescriptor {
    pub op_type: String,
    pub domain: String,
    pub since_version: u64,
    pub end_version: u64,
    /// Element types advertised for the op's type constraints. The plugin's
    /// claim filter checks *every* input and output dtype against this set, so
    /// it must be the union of all element types the kernel legitimately
    /// receives — including quantized weights (`Uint8` for `MatMulNBits`) and
    /// integer auxiliary inputs (`Int32` seqlens for `GroupQueryAttention`).
    /// Fail closed to the float compute set for unknown ops.
    pub supported_dtypes: &'static [DataType],
}

/// Float compute types the CUDA kernels handle (cuBLASLt + custom kernels).
static CUDA_FLOAT_DTYPES: &[DataType] = &[DataType::Float32, DataType::Float16, DataType::BFloat16];
const CELU28_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Float64,
];

fn celu_dtypes(opset: u64) -> &'static [DataType] {
    if opset >= 28 {
        CELU28_DTYPES
    } else {
        CUDA_FLOAT_DTYPES
    }
}

/// DFT data/output are f32; its optional length and axis inputs are i64.
static CUDA_DFT_DTYPES: &[DataType] = &[DataType::Float32, DataType::Int64];

/// STFT data/output/window are f32; frame scalars may be i32 or i64.
static CUDA_STFT_DTYPES: &[DataType] = &[DataType::Float32, DataType::Int32, DataType::Int64];

/// Every element type the CUDA EP can move byte-for-byte through a structural
/// op (Reshape, Transpose, Gather, Concat, Cast, Shape, …). These kernels do
/// not compute on the values, so they accept the full dtype set. Matches the
/// CPU EP's `ALL_DTYPES` category.
static CUDA_ALL_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
    DataType::Uint8,
    DataType::Uint16,
    DataType::Uint32,
    DataType::Uint64,
    DataType::Bool,
];

/// Element types the CUDA arithmetic/elementwise kernels handle: the float
/// compute set plus the integer types (`Add`, `Sub`, `Mul`, reductions on
/// integer tensors, comparisons). Matches the CPU EP's `ARITH_DTYPES`.
static CUDA_ARITH_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
    DataType::Uint8,
    DataType::Uint16,
    DataType::Uint32,
    DataType::Uint64,
];

/// Integer element types for bitwise ops.
static CUDA_BITWISE_DTYPES: &[DataType] = &[
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
    DataType::Uint8,
    DataType::Uint16,
    DataType::Uint32,
    DataType::Uint64,
];

/// Boolean element type for logical ops.
static CUDA_BOOL_DTYPES: &[DataType] = &[DataType::Bool];

/// Float activations plus the quantized-weight and index types a block-quantized
/// GEMM receives: `MatMulNBits`/`QMoE` take an f16/f32 activation, a `Uint8`
/// packed-int4 weight, f16/f32 scales, and (optionally) `Int8`/`Int32` zero
/// points. Without the integer types in the set the claim filter rejects the
/// node on its weight input.
static CUDA_QUANT_MATMUL_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Uint8,
    DataType::Int8,
    DataType::Int32,
];

/// Float activations plus the integer index/scale types a
/// `GatherBlockQuantized` receives: `Uint8` packed data, `Int64`/`Int32`
/// indices, f16/f32 scales.
static CUDA_GATHER_QUANT_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Uint8,
    DataType::Int8,
    DataType::Int32,
    DataType::Int64,
];

/// Float compute plus the integer auxiliary inputs an attention op receives:
/// `GroupQueryAttention`/`Attention` take `Int32` `seqlens_k` /
/// `total_sequence_length` (and some variants `Int64`) alongside f16/bf16 Q/K/V.
static CUDA_ATTENTION_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Int32,
    DataType::Int64,
];

/// Bounded CUDA Unique preserves the input dtype and produces i64 metadata.
static CUDA_UNIQUE_DTYPES: &[DataType] = &[DataType::Float32, DataType::BFloat16, DataType::Int64];
static CUDA_NMS_DTYPES: &[DataType] = &[DataType::Float32, DataType::Int64];
static CUDA_EINSUM_DTYPES: &[DataType] = &[
    DataType::Float16,
    DataType::Float32,
    DataType::Float64,
    DataType::BFloat16,
    DataType::Uint8,
    DataType::Uint16,
    DataType::Uint32,
    DataType::Uint64,
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
];

/// Element types the CUDA EP advertises for `(op_type, domain)`.
///
/// The plugin's claim filter checks *every* input and output dtype of *every*
/// node in a (convex) claim, and drops the whole claim if any node fails — so
/// this advertisement must match, for each registered op, the union of element
/// types the kernel legitimately receives. A set narrower than what the EP's
/// registry actually claims (e.g. float-only for an integer `Cast`/`Shape`)
/// silently sinks the entire partition it lands in. The categories mirror the
/// CPU EP's `supported_dtypes_for_op`, widened for CUDA's quantized/attention
/// kernels. Fail closed to the float compute set for unrecognised ops.
pub fn cuda_supported_dtypes_for_op(op_type: &str, domain: &str) -> &'static [DataType] {
    match (op_type, domain) {
        ("Gemm", "" | "ai.onnx") => gemm::DTYPES,
        ("BitCast", "") => BIT_CAST_TYPES,
        ("CumProd", "") => CUM_PROD_TYPES,
        ("DFT", "") => CUDA_DFT_DTYPES,
        ("Det", "") => nxrt_ep_api::det::DTYPES,
        (
            "linalg_inv" | "linalg_solve_triangular" | "linalg_qr" | "linalg_svd" | "linalg_eigh",
            nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN,
        ) => nxrt_ir::linalg_ops::FLOAT_DTYPES,
        (
            "linalg_cholesky_ex" | "linalg_lu_factor_ex" | "linalg_lu_solve",
            nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN,
        ) => linalg_ops::LINALG_FLOAT_AND_INT32_DTYPES,
        ("STFT", "") => CUDA_STFT_DTYPES,
        ("ReverseSequence", "" | "ai.onnx") => nxrt_ep_api::reverse_sequence::DTYPES,
        ("RNN" | "GRU" | "LSTM", "") => nxrt_ep_api::rnn::DTYPES,
        ("Resize", "") => &[
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float64,
            DataType::Int64,
        ],
        ("Unique", "") => CUDA_UNIQUE_DTYPES,
        ("NonMaxSuppression", "") => CUDA_NMS_DTYPES,
        ("Einsum", "") => CUDA_EINSUM_DTYPES,
        ("DeformConv", "") => nxrt_ir::deform_conv::DTYPES,
        ("MaxRoiPool", "") => nxrt_ir::max_roi_pool::DTYPES,
        ("RoiAlign", "") => nxrt_ir::roi_align::DTYPES,
        ("DequantizePacked", "") => nxrt_ir::dequantize_packed::DTYPES,
        ("DequantizePackedGather", nxrt_ir::RUNTIME_DOMAIN) => &[
            DataType::Uint8,
            DataType::Int32,
            DataType::Int64,
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Float64,
        ],
        (
            "PackedGroupedMatMul" | "AffineQuantizedGroupedMatMul",
            nxrt_ir::RUNTIME_DOMAIN,
        ) => &[DataType::Float32, DataType::Uint8, DataType::Int32, DataType::Int64],
        ("AffineQuantizedGather", nxrt_ir::RUNTIME_DOMAIN) => &[
            DataType::Float32,
            DataType::Int8,
            DataType::Uint8,
            DataType::Int32,
            DataType::Int64,
        ],
        ("Pack", "") => &[DataType::Uint8],
        ("Unpack", "") => nxrt_ir::packed_routed::WORD_DTYPES,
        ("GroupedMatMul", "") => nxrt_ir::standard_math::DTYPES,
        (nxrt_ep_api::negative_log_likelihood_loss::OP, "") =>
            nxrt_ep_api::negative_log_likelihood_loss::EDGE_DTYPES,
        (name, "") if nxrt_ir::standard_math::OPS.iter().any(|&(op, _)| op == name) =>
            nxrt_ir::standard_math::DTYPES,

        // Block-quantized GEMM / MoE: f16/f32 activation + Uint8 packed weight.
        ("MatMulNBits", "com.microsoft")
        | ("QMoE", "com.microsoft")
        | ("BlockQuantizedMatMul", _)
        | ("BlockQuantizedMoE", _)
        | ("QLinearMatMul", _)
        | ("QuantizeLinear", _)
        | ("DynamicQuantizeLinear", _) => CUDA_QUANT_MATMUL_DTYPES,
        ("DequantizeLinear", _) => &[
            DataType::Float32, DataType::Int8, DataType::Uint8, DataType::Int4, DataType::Uint4,
        ],

        // Quantized gather: Uint8 data + Int64/Int32 indices + f16 scales.
        ("GatherBlockQuantized", _) => CUDA_GATHER_QUANT_DTYPES,

        // Attention family: f16/bf16 Q/K/V + Int32 seqlens.
        // `PackedMultiHeadAttention` is deliberately absent — see the non-gap
        // note in `docs/execution/CUDA_COVERAGE.md`. It had an arm here while
        // having no factory and no `CUDA_COVERED_OPS` entry, which is the
        // five-place registration contract half-wired: harmless today because
        // this function is only reached for ops the EP actually claims, but it
        // would let a future kernel look more registered than it is.
        ("Attention", _)
        | ("GroupQueryAttention", _)
        | ("MultiHeadAttention", _)
        | ("PagedAttention", _)
        | ("PackedVarlenAttention", _)
        | ("VarlenAttention", _)
        | ("CompressedSparseAttention", _)
        | ("SparseKvGather", _)
        | ("DsaIndexSelect", _)
        | ("LinearAttention", _) => CUDA_ATTENTION_DTYPES,

        ("Transpose", "") => nxrt_ir::transpose::DTYPES,

        // Byte-mover / structural ops: dtype-agnostic (copy/select, no
        // arithmetic on the values). Must advertise the full set so an integer
        // `Cast`/`Gather`/`Shape` in a partition does not sink it.
        ("Identity", _)
        | ("Reshape", _)
        | ("Flatten", _)
        | ("Squeeze", _)
        | ("Unsqueeze", _)
        | ("Expand", _)
        | ("Concat", _)
        | ("Slice", _)
        | ("Split", _)
        | ("Gather", _)
        | ("GatherElements", _)
        | ("GatherND", _)
        | ("ScatterElements", _)
        | ("ScatterND", _)
        // `TensorScatter` moves bytes into a fixed-capacity cache, so the
        // kernel is dtype-agnostic like the other byte movers.
        | ("TensorScatter", _)
        | ("Shape", _)
        | ("Size", _)
        | ("Pad", _)
        | ("ConstantOfShape", _)
        | ("Constant", _)
        | ("Tile", _)
        | ("Compress", _)
        | ("Trilu", _)
        | ("OneHot", _)
        | ("Dropout", _)
        | ("NonZero", _)
        | ("Where", _)
        | ("Cast", _)
        | ("CastLike", _) => CUDA_ALL_DTYPES,
        ("TopK", _) => crate::kernels::topk::TOPK_VALUE_DTYPES,
        ("EyeLike", "") => nxrt_ir::eye_like::DTYPES,
        ("MeanVarianceNormalization", "") => nxrt_ep_api::mean_variance_normalization::DTYPES,
        ("Range", "") => &[
            DataType::Float32, DataType::Float64, DataType::Float16, DataType::BFloat16,
            DataType::Int16, DataType::Int32, DataType::Int64,
        ],

        // Logical ops: boolean.
        ("And", _) | ("Or", _) | ("Xor", _) | ("Not", _) => CUDA_BOOL_DTYPES,

        // Bitwise ops: integer.
        ("BitwiseAnd", _)
        | ("BitwiseOr", _)
        | ("BitwiseXor", _)
        | ("BitwiseNot", _)
        | ("BitShift", _) => CUDA_BITWISE_DTYPES,

        // Arithmetic / elementwise / comparison / reduction: float compute plus
        // integer element types (e.g. i64 `Sub`/`ReduceSum` index math).
        ("Add", _)
        | ("Sub", _)
        | ("Mul", _)
        | ("Div", _)
        | ("Mod", _)
        | ("Pow", _)
        | ("Min", _)
        | ("Max", _)
        | ("Sum", _)
        | ("Mean", _)
        | ("Equal", _)
        | ("Greater", _)
        | ("Less", _)
        | ("GreaterOrEqual", _)
        | ("LessOrEqual", _)
        | ("Clip", _)
        | ("ArgMax", _)
        | ("ArgMin", _)
        | ("CumSum", _)
        | ("ReduceSum", _)
        | ("ReduceMean", _)
        | ("ReduceMax", _)
        | ("ReduceMin", _)
        | ("ReduceProd", _)
        | ("ReduceSumSquare", _)
        | ("ReduceL1", _)
        | ("ReduceL2", _)
        | ("ReduceLogSum", _)
        | ("ReduceLogSumExp", _) => CUDA_ARITH_DTYPES,

        // Everything else (transcendental math, norms, softmax, gelu, conv,
        // pool, matmul/gemm, elementwise float activations): fail closed to the
        // float compute set — matches the EP's real compute dtypes.
        _ => CUDA_FLOAT_DTYPES,
    }
}

/// Derive kernel-registry descriptors from the ORT plugin's CUDA [`OpRegistry`].
///
/// One descriptor per plugin-eligible `(op_type, domain, since_version)` key, with
/// the domain taken verbatim from the registry (so `com.microsoft` kernels are
/// advertised in `com.microsoft`, not the default domain) and dtypes from
/// [`cuda_supported_dtypes_for_op`]. The caller supplies its actual dispatch
/// registry so the advertised kernel versions match the constructed provider.
pub fn build_cuda_registry_descriptors(registry: &OpRegistry) -> Vec<CudaOpDescriptor> {
    let mut descriptors: Vec<CudaOpDescriptor> = registry
        .plugin_keys()
        // These ROI kernels are supported only in standalone nxrt.
        .filter(|key| {
            !(key.domain.is_empty() && matches!(key.op_type.as_str(), "RoiAlign" | "MaxRoiPool"))
        })
        .map(|key| {
            let supported_dtypes = if key.op_type == "BitShift" && key.domain.is_empty() {
                nxrt_ep_api::bitshift::ORT_DTYPES
            } else if key.op_type == "Conv"
                && key.domain.is_empty()
                && key.since_version < nxrt_ir::conv::SCHEMA_BF16_SINCE_OPSET
            {
                nxrt_ir::conv::SCHEMA_PRE_BF16_DTYPES
            } else if key.op_type == "Mod" && key.domain.is_empty() {
                if key.since_version >= nxrt_ir::modulo::FLOAT_FLOOR_SINCE {
                    nxrt_ir::modulo::DTYPES
                } else if registry.explicit_end_version(key) < u64::MAX {
                    mod_op::LEGACY_DTYPES
                } else {
                    cuda_supported_dtypes_for_op(&key.op_type, &key.domain)
                }
            } else {
                cuda_supported_dtypes_for_op(&key.op_type, &key.domain)
            };
            CudaOpDescriptor {
                op_type: key.op_type.clone(),
                domain: key.domain.clone(),
                since_version: key.since_version,
                end_version: registry.explicit_end_version(key),
                supported_dtypes,
            }
        })
        .collect();
    // Deterministic order so the advertisement is stable across runs.
    descriptors.sort_by(|a, b| {
        (a.domain.as_str(), a.op_type.as_str(), a.since_version).cmp(&(
            b.domain.as_str(),
            b.op_type.as_str(),
            b.since_version,
        ))
    });
    descriptors
}

/// Build an [`OpRegistry`] populated with the CUDA kernel factories.
///
/// The shared [`CudaRuntime`] (context + stream + cuBLASLt handle) is threaded
/// into every factory so kernels submit onto the EP's single stream.
pub fn build_cuda_registry(runtime: Arc<CudaRuntime>) -> OpRegistry {
    build_cuda_registry_with_metrics(
        runtime,
        Arc::new(csa_checkpoint::CsaMetrics::default()),
        Arc::new(qmoe::RouteTelemetrySourceRegistry::default()),
    )
}

// Internal standalone rewrite targets must not enter the ORT registry descriptor projection.
pub(crate) fn register_standalone_kernels(reg: &mut OpRegistry, runtime: Arc<CudaRuntime>) {
    reg.register_native_only(
        OpKey::new(nxrt_ir::storage_attention::OP, nxrt_ir::RUNTIME_DOMAIN, 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(standard_attention::StorageAttentionFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register_native_only(
        OpKey::new(elementwise::DECOMPOSED_SILU_OP, crate::CUDA_DOMAIN, 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::UnaryFactory {
            op: elementwise::UnaryOp::DecomposedSilu,
            runtime: runtime.clone(),
        }),
    );
    reg.register_native_only(
        OpKey::new("FusedMatMulBias", crate::CUDA_DOMAIN, 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(fused_gemm::FusedMatMulBiasFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register_native_only(
        OpKey::new("FusedGemm", crate::CUDA_DOMAIN, 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(fused_gemm::FusedGemmFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register_native_only(
        OpKey::new("SkipSimplifiedLayerNormalization", crate::CUDA_DOMAIN, 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(normalization::SkipSimplifiedLayerNormFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register_native_only(
        OpKey::new(normalization::FP32_RESIDUAL_RMS_OP, crate::CUDA_DOMAIN, 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(normalization::Fp32ResidualRmsFactory(runtime.clone())),
    );
    for (name, op) in [
        ("BiasGelu", fused_gelu::FusedGeluOp::Bias),
        ("FastGelu", fused_gelu::FusedGeluOp::Fast),
    ] {
        reg.register_native_only(
            OpKey::new(name, crate::CUDA_DOMAIN, 1),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(fused_gelu::FusedGeluFactory {
                op,
                runtime: runtime.clone(),
            }),
        );
    }
    reg.register(
        OpKey::new(
            nxrt_ir::routed_moe::softmax_first::OP,
            nxrt_ir::RUNTIME_DOMAIN,
            1,
        ),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(affine_moe::Factory(runtime)),
    );
}

/// Like [`build_cuda_registry`] but threads a shared [`CsaMetrics`] telemetry
/// surface (§8) into the CSA factory so the owning EP can read per-layer CSA
/// observability after execution, and a shared
/// [`RouteTelemetrySourceRegistry`](qmoe::RouteTelemetrySourceRegistry) into the
/// `QMoE` factory so the EP owns the live route-telemetry producer sources for
/// the route-residency boundary install seam (issue #1810 Slice 7E).
///
/// [`CsaMetrics`]: csa_checkpoint::CsaMetrics
pub fn build_cuda_registry_with_metrics(
    runtime: Arc<CudaRuntime>,
    csa_metrics: Arc<csa_checkpoint::CsaMetrics>,
    telemetry_registry: Arc<qmoe::RouteTelemetrySourceRegistry>,
) -> OpRegistry {
    build_cuda_registry_for_contract(
        runtime,
        csa_metrics,
        telemetry_registry,
        conv_transpose::Contract::Standalone,
    )
}

pub(crate) fn build_cuda_registry_for_contract(
    runtime: Arc<CudaRuntime>,
    csa_metrics: Arc<csa_checkpoint::CsaMetrics>,
    telemetry_registry: Arc<qmoe::RouteTelemetrySourceRegistry>,
    conv_transpose_contract: conv_transpose::Contract,
) -> OpRegistry {
    let mut reg = OpRegistry::new();
    reg.register(
        OpKey::new(nxrt_ir::quantized_grouped::OP, nxrt_ir::RUNTIME_DOMAIN, 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(grouped_matmul::AffineFactory(runtime.clone())),
    );
    nxrt_ep_ops::ops::register_private_op(
        &mut reg,
        nxrt_ep_ops::ops::PrivateOp::PackedGroupedMatMul,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(grouped_matmul::PackedFactory(runtime.clone())),
    );
    reg.register(
        OpKey::new(nxrt_ir::affine_gather::OP, nxrt_ir::RUNTIME_DOMAIN, 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(gather::GatherFactory {
            runtime: runtime.clone(),
        }),
    );
    for name in ["Pack", "Unpack"] {
        reg.register(
            OpKey::new(name, "", 29),
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(bit_packing::Factory(runtime.clone())),
        );
    }

    reg.register(
        OpKey::new("GroupedMatMul", "", 29),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(grouped_matmul::Factory(runtime.clone())),
    );
    for (name, since) in nxrt_ir::standard_math::OPS {
        let factory: Box<dyn nxrt_ep_api::KernelFactory> = match name {
            "Expm1" | "Log1p" => Box::new(elementwise::StableUnaryFactory(runtime.clone())),
            "SwiGLU" | "GeGLU" => Box::new(activations::GatedActivationFactory(runtime.clone())),
            "LogCumSumExp" => Box::new(cumsum::LogCumSumExpFactory(runtime.clone())),
            _ => unreachable!("unregistered standard math family for {name}"),
        };
        reg.register(
            OpKey::new(name, "", since),
            nxrt_ep_api::WorkspacePlanning::None,
            factory,
        );
    }

    let fft_plans = Arc::new(crate::cufft::CufftPlanCache::default());
    reg.register(
        OpKey::new("Det", "", 11),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(det::Factory(runtime.clone())),
    );
    for &name in nxrt_ir::linalg_ops::OPS {
        reg.register_through(
            OpKey::new(
                name,
                nxrt_ir::linalg_ops::TORCH_ATEN_DOMAIN,
                nxrt_ir::linalg_ops::OPSET,
            ),
            nxrt_ir::linalg_ops::OPSET,
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(linalg_ops::Factory(runtime.clone())),
        );
    }
    reg.register(
        OpKey::new("DFT", "", 17),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(dft::DftFactory {
            runtime: runtime.clone(),
            plans: fft_plans.clone(),
        }),
    );
    reg.register(
        OpKey::new("STFT", "", 17),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(stft::StftFactory {
            runtime: runtime.clone(),
            plans: fft_plans,
        }),
    );

    // GEMM family (cuBLASLt).
    reg.register(
        OpKey::new("MatMul", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(matmul::MatMulFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("Einsum", "", 12),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(einsum::EinsumFactory {
            runtime: runtime.clone(),
        }),
    );
    // Metadata / indexed data movement. Shape and Constant construct their small
    // results on the host and upload them; Gather is an NVRTC indexed-copy kernel.
    reg.register(
        OpKey::new("Gather", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(gather::GatherFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("GatherElements", "", 11),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(indexing::GatherElementsFactory {
            runtime: runtime.clone(),
        }),
    );
    for opset in [11, 16, 18, 29] {
        reg.register(
            OpKey::new("ScatterElements", "", opset),
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(indexing::ScatterElementsFactory {
                runtime: runtime.clone(),
                opset,
            }),
        );
    }
    for opset in [11, 16, 18, 29] {
        reg.register(
            OpKey::new("ScatterND", "", opset),
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(indexing::ScatterNdFactory {
                runtime: runtime.clone(),
                opset,
            }),
        );
    }
    // TensorScatter (opset 24) standardizes the KV-cache update.
    reg.register(
        OpKey::new("TensorScatter", "", 24),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(tensor_scatter::TensorScatterFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("CumSum", "", 11),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(cumsum::CumSumFactory {
            runtime: runtime.clone(),
        }),
    );
    for op in ["RNN", "GRU", "LSTM"] {
        for since in [14, 22] {
            reg.register(
                OpKey::new(op, "", since),
                nxrt_ep_api::WorkspacePlanning::Metadata,
                Box::new(rnn::Factory {
                    runtime: runtime.clone(),
                }),
            );
        }
    }
    reg.register(
        OpKey::new("CumProd", "", 26),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(cumprod::CumProdFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("BitCast", "", 26),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(bit_cast::BitCastFactory(runtime.clone())),
    );
    reg.register(
        OpKey::new("ArgMax", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(argreduce::ArgReduceFactory {
            op: argreduce::ArgOp::Max,
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("ArgMin", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(argreduce::ArgReduceFactory {
            op: argreduce::ArgOp::Min,
            runtime: runtime.clone(),
        }),
    );
    for opset in [11, 29] {
        reg.register(
            OpKey::new("GatherND", "", opset),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(structural::GatherNdFactory {
                runtime: runtime.clone(),
            }),
        );
    }
    for version in nxrt_ep_api::reverse_sequence::VERSIONS {
        reg.register(
            OpKey::new("ReverseSequence", "", version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(reverse_sequence::ReverseSequenceFactory {
                runtime: runtime.clone(),
                version,
            }),
        );
    }
    let standalone = matches!(
        conv_transpose_contract,
        conv_transpose::Contract::Standalone
    );
    if standalone {
        for op in ["DepthToSpace", "SpaceToDepth"] {
            reg.register(
                OpKey::new(op, "", 1),
                nxrt_ep_api::WorkspacePlanning::None,
                Box::new(structural::SpaceDepthFactory {
                    runtime: runtime.clone(),
                    standalone,
                }),
            );
        }
    } else {
        reg.register(
            OpKey::new("SpaceToDepth", "", 13),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(structural::SpaceDepthFactory {
                runtime: runtime.clone(),
                standalone,
            }),
        );
    }
    reg.register(
        OpKey::new("EyeLike", "", 9),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(structural::EyeLikeFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("AffineGrid", "", 20),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(data_transform::AffineGridFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("Compress", "", 11),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(data_transform::CompressFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("BatchNormalization", "", 7),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(batch_normalization::BatchNormalizationFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("LpNormalization", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(global_reduction::LpNormalizationFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("InstanceNormalization", "", 6),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(group_normalization::InstanceNormalizationFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("MeanVarianceNormalization", "", 29),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(
            mean_variance_normalization::MeanVarianceNormalizationFactory {
                runtime: runtime.clone(),
            },
        ),
    );
    for since_version in [18, 21] {
        reg.register(
            OpKey::new("GroupNormalization", "", since_version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(group_normalization::GroupNormalizationFactory {
                runtime: runtime.clone(),
                since_version,
            }),
        );
    }
    for (op, kind) in [
        (
            "GlobalAveragePool",
            global_reduction::GlobalPoolKind::Average,
        ),
        ("GlobalMaxPool", global_reduction::GlobalPoolKind::Max),
    ] {
        reg.register(
            OpKey::new(op, "", 1),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(global_reduction::GlobalPoolFactory {
                kind,
                runtime: runtime.clone(),
            }),
        );
    }
    reg.register(
        OpKey::new("GlobalLpPool", "", 2),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(global_reduction::GlobalPoolFactory {
            kind: global_reduction::GlobalPoolKind::Lp(2),
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("Pad", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(pad::PadFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register_through(
        OpKey::new("Range", "", 11),
        26,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(range::RangeFactory {
            runtime: runtime.clone(),
            v27: false,
        }),
    );
    reg.register(
        OpKey::new("Range", "", 27),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(range::RangeFactory {
            runtime: runtime.clone(),
            v27: true,
        }),
    );
    quantization::register_linear_quantization(
        &mut reg,
        &runtime,
        matches!(
            conv_transpose_contract,
            conv_transpose::Contract::Standalone
        ),
    );
    reg.register(
        OpKey::new("DequantizePacked", "", 29),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(dequantize_packed::Factory(runtime.clone())),
    );
    nxrt_ep_ops::ops::register_private_op(
        &mut reg,
        nxrt_ep_ops::ops::PrivateOp::DequantizePackedGather,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(dequantize_packed_gather::Factory(runtime.clone())),
    );
    reg.register(
        OpKey::new("DynamicQuantizeLinear", "", 11),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(quantization::DynamicQuantizeLinearFactory {
            runtime: runtime.clone(),
        }),
    );
    let scale_support = qlinear_matmul::scale_support(conv_transpose_contract);
    let versions: &[u64] = if scale_support == nxrt_ir::qlinear_matmul::ScaleSupport::FloatAndHalf {
        &[10, nxrt_ir::qlinear_matmul::HALF_SCALE_SINCE_VERSION]
    } else {
        &[10]
    };
    for &since_version in versions {
        reg.register(
            OpKey::new("QLinearMatMul", "", since_version),
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(qlinear_matmul::QLinearMatMulFactory {
                runtime: runtime.clone(),
                scale_support,
            }),
        );
    }
    reg.register(
        OpKey::new("Resize", "", 10),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(resize::ResizeFactory {
            runtime: runtime.clone(),
            since_version: 10,
        }),
    );
    reg.register(
        OpKey::new("Resize", "", 11),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(resize::ResizeFactory {
            runtime: runtime.clone(),
            since_version: 11,
        }),
    );
    for &since_version in conv_transpose_contract.versions() {
        reg.register(
            OpKey::new("ConvTranspose", "", since_version),
            nxrt_ep_api::WorkspacePlanning::None,
            conv_transpose_contract.factory(runtime.clone(), since_version),
        );
    }
    for version in [19, 22] {
        reg.register(
            OpKey::new("DeformConv", "", version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(deform_conv::Factory {
                runtime: runtime.clone(),
                version,
            }),
        );
    }
    for version in [1, 22] {
        reg.register(
            OpKey::new("MaxRoiPool", "", version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(max_roi_pool::Factory {
                runtime: runtime.clone(),
                version,
            }),
        );
    }
    let grid_sample_versions: &[u32] = match conv_transpose_contract {
        conv_transpose::Contract::Standalone => &[16, 20, 22],
        conv_transpose::Contract::OrtPlugin => &[16, 20],
    };
    for &since_version in grid_sample_versions {
        let factory: Box<dyn nxrt_ep_api::KernelFactory> = match conv_transpose_contract {
            conv_transpose::Contract::Standalone => Box::new(grid_sample::GridSampleFactory {
                runtime: runtime.clone(),
                since_version,
            }),
            conv_transpose::Contract::OrtPlugin => Box::new(grid_sample_ort::GridSampleFactory {
                runtime: runtime.clone(),
                since_version,
            }),
        };
        reg.register(
            OpKey::new("GridSample", "", u64::from(since_version)),
            nxrt_ep_api::WorkspacePlanning::None,
            factory,
        );
    }
    for version in nxrt_ir::roi_align::VERSIONS {
        reg.register(
            OpKey::new("RoiAlign", "", version),
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(roi_align::Factory(runtime.clone(), version)),
        );
    }
    for version in [13, 22] {
        reg.register(
            OpKey::new("Dropout", "", version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(dropout::DropoutFactory {
                runtime: runtime.clone(),
                opset: version,
            }),
        );
    }
    reg.register(
        OpKey::new("NonZero", "", 9),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(nonzero::NonZeroFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("Unique", "", 11),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(unique::UniqueFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("NonMaxSuppression", "", 10),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(non_max_suppression::NonMaxSuppressionFactory {
            runtime: runtime.clone(),
        }),
    );
    for (op_type, kind) in [
        ("HannWindow", window::WindowKind::Hann),
        ("BlackmanWindow", window::WindowKind::Blackman),
    ] {
        reg.register(
            OpKey::new(op_type, "", 17),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(window::WindowFactory {
                kind,
                since_version: 17,
                runtime: runtime.clone(),
            }),
        );
    }
    reg.register_through(
        OpKey::new("HammingWindow", "", 17),
        28,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(window::WindowFactory {
            kind: window::WindowKind::Hamming,
            since_version: 17,
            runtime: runtime.clone(),
        }),
    );
    reg.register_native_only(
        OpKey::new("HammingWindow", "", 29),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(window::WindowFactory {
            kind: window::WindowKind::Hamming,
            since_version: 29,
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("TopK", "", 10),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(topk::TopKFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("Shape", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(shape::ShapeFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("Size", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(size::SizeFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("Trilu", "", 14),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(trilu::TriluFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("Constant", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(constant::ConstantFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("ConstantOfShape", "", 9),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(constant_of_shape::ConstantOfShapeFactory {
            runtime: runtime.clone(),
        }),
    );
    for op in nxrt_ep_api::random::OPS {
        for version in nxrt_ep_api::random::VERSIONS {
            reg.register(
                OpKey::new(op, "", version),
                nxrt_ep_api::WorkspacePlanning::None,
                Box::new(random::RandomFactory {
                    runtime: runtime.clone(),
                    version,
                }),
            );
        }
    }
    // OneHot-28 reuses the v11 factory through version-floor lookup.
    for (opset, wrap_negative) in [(9, false), (11, true)] {
        reg.register(
            OpKey::new("OneHot", "", opset),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(onehot::OneHotFactory {
                runtime: runtime.clone(),
                wrap_negative,
            }),
        );
    }
    for (op_type, factory) in [
        (
            "Concat",
            Box::new(movement::ConcatFactory {
                runtime: runtime.clone(),
            }) as Box<dyn nxrt_ep_api::KernelFactory>,
        ),
        (
            "Expand",
            Box::new(movement::ExpandFactory {
                runtime: runtime.clone(),
            }),
        ),
        (
            "Identity",
            Box::new(movement::IdentityFactory {
                runtime: runtime.clone(),
            }),
        ),
        (
            "Flatten",
            Box::new(movement::FlattenFactory {
                runtime: runtime.clone(),
            }),
        ),
        (
            "Reshape",
            Box::new(movement::ReshapeFactory {
                runtime: runtime.clone(),
            }),
        ),
        (
            "Slice",
            Box::new(movement::SliceFactory {
                runtime: runtime.clone(),
            }),
        ),
        (
            "Split",
            Box::new(movement::SplitFactory {
                runtime: runtime.clone(),
            }),
        ),
        (
            "Squeeze",
            Box::new(movement::SqueezeFactory {
                runtime: runtime.clone(),
            }),
        ),
        (
            "Transpose",
            Box::new(movement::TransposeFactory {
                runtime: runtime.clone(),
            }),
        ),
        (
            "Unsqueeze",
            Box::new(movement::UnsqueezeFactory {
                runtime: runtime.clone(),
            }),
        ),
        (
            "Where",
            Box::new(where_op::WhereFactory {
                runtime: runtime.clone(),
            }),
        ),
    ] {
        reg.register(
            OpKey::new(op_type, "", 1),
            nxrt_ep_api::WorkspacePlanning::None,
            factory,
        );
    }
    reg.register(
        OpKey::new("Tile", "", 6),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(movement::TileFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("MatMulNBits", "com.microsoft", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(matmul_nbits::MatMulNBitsFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("GatherBlockQuantized", "com.microsoft", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(gather_block_quantized::GatherBlockQuantizedFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("CausalConvWithState", "com.microsoft", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(causal_conv_with_state::CausalConvWithStateFactory {
            runtime: runtime.clone(),
        }),
    );
    // The factory resolves the versioned dilation attribute for the standard op.
    reg.register_through(
        OpKey::new("CausalConvWithState", "", 27),
        28,
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(causal_conv_with_state::CausalConvWithStateFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("CausalConvWithState", "", 29),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(causal_conv_with_state::CausalConvWithStateFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("LinearAttention", "com.microsoft", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(linear_attention::LinearAttentionFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register_through(
        OpKey::new("LinearAttention", "", 27),
        28,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(linear_attention::LinearAttentionFactory {
            runtime: runtime.clone(),
        }),
    );
    // Both operators use the registry profile selected by the CUDA provider constructor.
    if matches!(
        conv_transpose_contract,
        conv_transpose::Contract::Standalone
    ) {
        reg.register(
            OpKey::new("LinearAttention", "", 29),
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(linear_attention::LinearAttentionFactory {
                runtime: runtime.clone(),
            }),
        );
    }
    reg.register(
        OpKey::new("QMoE", "com.microsoft", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(qmoe::QMoEFactory {
            runtime: runtime.clone(),
            telemetry_registry: Arc::clone(&telemetry_registry),
        }),
    );
    reg.register(
        OpKey::new("BlockQuantizedMatMul", nxrt_ir::RUNTIME_DOMAIN, 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(block_quantized_matmul::BlockQuantizedMatMulFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("BlockQuantizedMoE", nxrt_ir::RUNTIME_DOMAIN, 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(block_quantized_moe::BlockQuantizedMoEFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("SparseKvGather", nxrt_ir::RUNTIME_DOMAIN, 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(sparse_kv_gather::SparseKvGatherFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("CompressedSparseAttention", nxrt_ir::RUNTIME_DOMAIN, 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(
            compressed_sparse_attention::CompressedSparseAttentionFactory {
                runtime: runtime.clone(),
                metrics: csa_metrics.clone(),
            },
        ),
    );
    reg.register(
        OpKey::new("IndexShare", nxrt_ir::RUNTIME_DOMAIN, 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(index_share::IndexShareFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("DsaIndexSelect", nxrt_ir::RUNTIME_DOMAIN, 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(dsa_index_select::DsaIndexSelectFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("KvCacheCapacityAppend", nxrt_ir::RUNTIME_DOMAIN, 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(kv_cache_capacity_append::KvCacheCapacityAppendFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("PackedVarlenAttention", nxrt_ir::RUNTIME_DOMAIN, 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(packed_varlen_attention::PackedVarlenAttentionFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("VarlenAttention", nxrt_ir::RUNTIME_DOMAIN, 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(varlen_attention::VarlenAttentionFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("Gemm", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(gemm::GemmFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("FusedMatMulBias", "com.microsoft", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(fused_gemm::FusedMatMulBiasFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("FusedGemm", "com.microsoft", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(fused_gemm::FusedGemmFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register_through(
        OpKey::new("Conv", "", 1),
        nxrt_ir::conv::SCHEMA_BF16_SINCE_OPSET - 1,
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(conv::ConvFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("Conv", "", nxrt_ir::conv::SCHEMA_BF16_SINCE_OPSET),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(conv::ConvFactory {
            runtime: runtime.clone(),
        }),
    );
    for (op_type, kind) in [
        ("MaxPool", pooling::PoolKind::Max),
        ("AveragePool", pooling::PoolKind::Average),
    ] {
        reg.register(
            OpKey::new(op_type, "", 1),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(pooling::PoolFactory {
                kind,
                runtime: runtime.clone(),
                average_supports_dilation: false,
            }),
        );
    }
    for version in [19, 22] {
        reg.register(
            OpKey::new("AveragePool", "", version),
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(pooling::PoolFactory {
                kind: pooling::PoolKind::Average,
                runtime: runtime.clone(),
                average_supports_dilation: true,
            }),
        );
    }
    reg.register(
        OpKey::new("MaxPool", "", 22),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(pooling::PoolFactory {
            kind: pooling::PoolKind::Max,
            runtime: runtime.clone(),
            average_supports_dilation: false,
        }),
    );
    reg.register(
        OpKey::new("LpPool", "", 18),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(pooling::LpPoolFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("CenterCropPad", "", 18),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(index_transform::CenterCropPadFactory {
            runtime: runtime.clone(),
        }),
    );
    for version in [9, 11, 22] {
        reg.register(
            OpKey::new("MaxUnpool", "", version),
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(max_unpool::MaxUnpoolFactory {
                version,
                runtime: runtime.clone(),
            }),
        );
    }
    reg.register(
        OpKey::new("Col2Im", "", 18),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(index_transform::Col2ImFactory {
            runtime: runtime.clone(),
        }),
    );

    // Elementwise unary activations (NVRTC pointwise). The loop includes the
    // contrib Gelu/Silu forms; standard Gelu is registered separately below so
    // its `approximate` attribute can select exact-erf or tanh semantics.
    for (op_type, domain, op) in [
        ("Relu", "", UnaryOp::Relu),
        ("Sqrt", "", UnaryOp::Sqrt),
        ("Erf", "", UnaryOp::Erf),
        ("Tanh", "", UnaryOp::Tanh),
        ("Sigmoid", "", UnaryOp::Sigmoid),
        ("Gelu", "com.microsoft", UnaryOp::Gelu),
        ("Silu", "com.microsoft", UnaryOp::Silu),
    ] {
        reg.register(
            OpKey::new(op_type, domain, 1),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(UnaryFactory {
                op,
                runtime: runtime.clone(),
            }),
        );
    }
    reg.register(
        OpKey::new("Gelu", "", 20),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(StandardGeluFactory {
            runtime: runtime.clone(),
        }),
    );

    // Fused GELU activations (`com.microsoft`): BiasGelu / FastGelu add a
    // broadcast bias before an exact / tanh GELU; QuickGelu is x*sigmoid(alpha*x).
    for (op_type, op) in [
        ("BiasGelu", fused_gelu::FusedGeluOp::Bias),
        ("FastGelu", fused_gelu::FusedGeluOp::Fast),
        ("QuickGelu", fused_gelu::FusedGeluOp::Quick),
    ] {
        reg.register(
            OpKey::new(op_type, "com.microsoft", 1),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(fused_gelu::FusedGeluFactory {
                op,
                runtime: runtime.clone(),
            }),
        );
    }

    // CUDA Wave 4 — attribute-driven f32/f16/bf16 activations.
    for op_type in [
        "LeakyRelu",
        "Elu",
        "HardSigmoid",
        "Clip",
        "Softsign",
        "Selu",
    ] {
        reg.register(
            OpKey::new(op_type, "", 1),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(ActivationFactory {
                name: op_type,
                runtime: runtime.clone(),
            }),
        );
    }
    reg.register(
        OpKey::new("ThresholdedRelu", "", 10),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(ActivationFactory {
            name: "ThresholdedRelu",
            runtime: runtime.clone(),
        }),
    );
    let celu12 = OpKey::new("Celu", "", 12);
    let legacy = Box::new(ActivationFactory {
        name: "Celu",
        runtime: runtime.clone(),
    });
    if matches!(
        conv_transpose_contract,
        conv_transpose::Contract::Standalone
    ) {
        reg.register_through(celu12, 27, nxrt_ep_api::WorkspacePlanning::None, legacy);
        reg.register(
            OpKey::new("Celu", "", 28),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(activations::Celu28Factory {
                runtime: runtime.clone(),
            }),
        );
    } else {
        reg.register(celu12, nxrt_ep_api::WorkspacePlanning::None, legacy);
    }
    reg.register(
        OpKey::new("Swish", "", 24),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(ActivationFactory {
            name: "Swish",
            runtime: runtime.clone(),
        }),
    );
    for (op_type, op) in [
        ("Add", BinaryOp::Add),
        ("Sub", BinaryOp::Sub),
        ("Mul", BinaryOp::Mul),
        ("Div", BinaryOp::Div),
        ("Pow", BinaryOp::Pow),
        ("Min", BinaryOp::Min),
        ("Max", BinaryOp::Max),
    ] {
        reg.register(
            OpKey::new(op_type, "", 1),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(BinaryFactory {
                op,
                runtime: runtime.clone(),
            }),
        );
    }

    // Attention (fused prefill with a cuBLASLt/softmax fallback).
    reg.register(
        OpKey::new("Attention", "com.microsoft", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(attention::AttentionFactory {
            runtime: runtime.clone(),
        }),
    );
    for opset in [23, 24, 25] {
        reg.register(
            OpKey::new("Attention", "", opset),
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(standard_attention::StandardAttentionFactory {
                runtime: runtime.clone(),
                since_version: opset as u32,
            }),
        );
    }
    reg.register(
        OpKey::new("RotaryEmbedding", "", 23),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(rotary_embedding::RotaryEmbeddingFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("RotaryEmbedding", "com.microsoft", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(rotary_embedding::RotaryEmbeddingContribFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("GroupQueryAttention", "com.microsoft", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(group_query_attention::GroupQueryAttentionFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("PagedAttention", "com.microsoft", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(paged_attention::PagedAttentionFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("MultiHeadAttention", "com.microsoft", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(multi_head_attention::MultiHeadAttentionFactory {
            runtime: runtime.clone(),
        }),
    );

    // ── CUDA Wave 2 — transformer-critical ops (see docs/execution/CUDA_COVERAGE.md) ──

    // Softmax (cuDNN, with f32 NVRTC fallback). Legacy coerce-to-2D at opset
    // ≤ 12, per-axis at opset ≥ 13.
    reg.register(
        OpKey::new("Softmax", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(softmax::SoftmaxLegacyFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("Softmax", "", 13),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(softmax::SoftmaxFactory {
            runtime: runtime.clone(),
        }),
    );

    // LayerNormalization (fused NVRTC). Standard domain + the optimizer's
    // `com.microsoft` fused form share identical semantics.
    for domain in ["", "com.microsoft"] {
        reg.register(
            OpKey::new("LayerNormalization", domain, 1),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(normalization::LayerNormFactory {
                runtime: runtime.clone(),
            }),
        );
    }

    // RMSNormalization (fused NVRTC, no mean subtraction): both CPU-registered
    // SimplifiedLayerNormalization domains and ai.onnx RMSNormalization share
    // the same computation.
    for domain in ["", "com.microsoft"] {
        reg.register(
            OpKey::new("SimplifiedLayerNormalization", domain, 1),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(normalization::RmsNormFactory {
                runtime: runtime.clone(),
            }),
        );
    }
    reg.register(
        OpKey::new("RMSNormalization", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(normalization::RmsNormFactory {
            runtime: runtime.clone(),
        }),
    );

    // SkipLayerNormalization (fused residual add + layernorm).
    reg.register(
        OpKey::new("SkipLayerNormalization", "com.microsoft", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(normalization::SkipLayerNormFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("SkipSimplifiedLayerNormalization", "com.microsoft", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(normalization::SkipSimplifiedLayerNormFactory {
            runtime: runtime.clone(),
        }),
    );

    // Cast / CastLike (NVRTC element-wise dtype conversion).
    for (op_type, version, opset) in [("Cast", 1, 1), ("CastLike", 1, 15), ("Cast", 28, 28)] {
        reg.register(
            OpKey::new(op_type, "", version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(cast::CastFactory {
                runtime: runtime.clone(),
                opset,
            }),
        );
    }
    for op_type in ["Cast", "CastLike"] {
        for opset in [19, 24] {
            reg.register_native_only(
                OpKey::new(op_type, "", opset),
                nxrt_ep_api::WorkspacePlanning::None,
                Box::new(cast::CastFactory {
                    runtime: runtime.clone(),
                    opset,
                }),
            );
        }
    }

    // Reductions (sum/mean cuDNN with f32 NVRTC fallback; max/min NVRTC).
    reg.register(
        OpKey::new("ReduceSum", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(reduce::ReduceSumFactory {
            runtime: runtime.clone(),
        }),
    );
    for version in nxrt_ep_api::negative_log_likelihood_loss::VERSIONS {
        reg.register(
            OpKey::new(nxrt_ep_api::negative_log_likelihood_loss::OP, "", version),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(negative_log_likelihood_loss::Factory(
                runtime.clone(),
                version,
            )),
        );
    }
    reg.register(
        OpKey::new("ReduceMean", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(reduce::ReduceMeanFactory {
            runtime: runtime.clone(),
        }),
    );
    // Keep the ORT plugin descriptors unchanged. Native BOOL admission uses
    // the node's effective opset, independently of the factory's start version.
    reg.register(
        OpKey::new("ReduceMax", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(reduce::ReduceMaxFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("ReduceMin", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(reduce::ReduceMinFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("ReduceProd", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(reduce::ReduceProdFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("ReduceSumSquare", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(reduce::ReduceSumSquareFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("ReduceL1", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(reduce::ReduceL1Factory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("ReduceL2", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(reduce::ReduceL2Factory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("ReduceLogSum", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(reduce::ReduceLogSumFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("ReduceLogSumExp", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(reduce::ReduceLogSumExpFactory {
            runtime: runtime.clone(),
        }),
    );

    // Variadic elementwise (nary.rs) — Sum/Mean, f32/f16/bf16 broadcasting.
    reg.register(
        OpKey::new("Sum", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(nary::NaryFactory {
            is_mean: false,
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("Mean", "", 1),
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(nary::NaryFactory {
            is_mean: true,
            runtime: runtime.clone(),
        }),
    );

    let mod_28 = nxrt_ir::modulo::FLOAT_FLOOR_SINCE;
    let standalone = matches!(
        conv_transpose_contract,
        conv_transpose::Contract::Standalone
    );
    reg.register_through(
        OpKey::new("Mod", "", 10),
        if standalone { mod_28 - 1 } else { u64::MAX },
        nxrt_ep_api::WorkspacePlanning::Metadata,
        Box::new(mod_op::ModFactory {
            runtime: runtime.clone(),
            since_version: 10,
        }),
    );
    if standalone {
        reg.register(
            OpKey::new("Mod", "", mod_28),
            nxrt_ep_api::WorkspacePlanning::Metadata,
            Box::new(mod_op::ModFactory {
                runtime: runtime.clone(),
                since_version: mod_28,
            }),
        );
    }

    // ── CUDA Wave 3 — pointwise math / logical / comparison (pointwise.rs) ──

    // Pointwise unary math (NVRTC f32/f16/bf16; formulas matched to the CPU EP
    // `unary_math.rs`). Standard domain, single input/output, equal shape.
    for (op_type, op) in [
        ("Abs", UnaryMathOp::Abs),
        ("Neg", UnaryMathOp::Neg),
        ("Reciprocal", UnaryMathOp::Reciprocal),
        ("Exp", UnaryMathOp::Exp),
        ("Log", UnaryMathOp::Log),
        ("Sign", UnaryMathOp::Sign),
        ("Floor", UnaryMathOp::Floor),
        ("Ceil", UnaryMathOp::Ceil),
        ("Round", UnaryMathOp::Round),
        ("Sin", UnaryMathOp::Sin),
        ("Cos", UnaryMathOp::Cos),
        ("Softplus", UnaryMathOp::Softplus),
        // Mish (opset 22) is attribute-free and shape-preserving, so it rides
        // the same channel rather than needing its own factory.
        ("Mish", UnaryMathOp::Mish),
        ("Tan", UnaryMathOp::Tan),
        ("Sinh", UnaryMathOp::Sinh),
        ("Cosh", UnaryMathOp::Cosh),
        ("Asin", UnaryMathOp::Asin),
        ("Acos", UnaryMathOp::Acos),
        ("Atan", UnaryMathOp::Atan),
        ("Asinh", UnaryMathOp::Asinh),
        ("Acosh", UnaryMathOp::Acosh),
        ("Atanh", UnaryMathOp::Atanh),
    ] {
        reg.register(
            OpKey::new(op_type, "", 1),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(UnaryMathFactory {
                op,
                runtime: runtime.clone(),
            }),
        );
    }

    // Logical `Not` (bool → bool; matched to the CPU EP `logical.rs`).
    reg.register(
        OpKey::new("Not", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(NotFactory {
            runtime: runtime.clone(),
        }),
    );

    // Logical binary (bool operands → bool; NumPy broadcasting).
    for (op_type, op) in [
        ("And", LogicalOp::And),
        ("Or", LogicalOp::Or),
        ("Xor", LogicalOp::Xor),
    ] {
        reg.register(
            OpKey::new(op_type, "", 1),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(LogicalFactory {
                op,
                runtime: runtime.clone(),
            }),
        );
    }

    // Comparison (f32 operands → bool; NumPy broadcasting).
    for (op_type, op) in [
        ("Equal", CmpOp::Equal),
        ("Greater", CmpOp::Greater),
        ("Less", CmpOp::Less),
        ("GreaterOrEqual", CmpOp::GreaterOrEqual),
        ("LessOrEqual", CmpOp::LessOrEqual),
    ] {
        reg.register(
            OpKey::new(op_type, "", 1),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(CmpFactory {
                op,
                runtime: runtime.clone(),
            }),
        );
    }

    // ── CUDA op-coverage batch 3 (issue #67) ──

    // Unary float predicates (f32/f64/f16/bf16 → bool). `IsInf` honours the
    // detect_positive/detect_negative attributes; formulas mirror the CPU EP
    // (`is_inf.rs`/`is_nan.rs`).
    reg.register(
        OpKey::new("IsInf", "", 10),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_predicate::PredicateFactory {
            op: unary_predicate::PredicateOp::IsInf,
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("IsNaN", "", 9),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(unary_predicate::PredicateFactory {
            op: unary_predicate::PredicateOp::IsNaN,
            runtime: runtime.clone(),
        }),
    );

    // PRelu (f32/f16/bf16, NumPy-broadcastable slope; matches the CPU EP
    // `norm_ops.rs::prelu_typed`).
    reg.register(
        OpKey::new("PRelu", "", 16),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(prelu::PReluFactory {
            runtime: runtime.clone(),
        }),
    );

    // ── CUDA op-coverage batch 4 (issue #67) ──

    // Integer bitwise binary (same-dtype operands → same-dtype output; NumPy
    // broadcasting). Matches the CPU EP `bitwise.rs` across every integer dtype.
    for (op_type, op) in [
        ("BitwiseAnd", bitwise::BitwiseBinaryOp::And),
        ("BitwiseOr", bitwise::BitwiseBinaryOp::Or),
        ("BitwiseXor", bitwise::BitwiseBinaryOp::Xor),
    ] {
        reg.register(
            OpKey::new(op_type, "", 18),
            nxrt_ep_api::WorkspacePlanning::None,
            Box::new(bitwise::BitwiseBinaryFactory {
                op,
                runtime: runtime.clone(),
            }),
        );
    }
    reg.register(
        OpKey::new("BitwiseNot", "", 18),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(bitwise::BitwiseNotFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("BitShift", "", nxrt_ep_api::bitshift::SINCE_VERSION),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(bitwise::BitShiftFactory {
            runtime: runtime.clone(),
        }),
    );

    // LogSoftmax (numerically-stable shifted-logsumexp NVRTC kernel). Shares
    // Softmax's opset split: legacy coerce-to-2D at opset ≤ 12, per-axis at
    // opset ≥ 13.
    reg.register(
        OpKey::new("LogSoftmax", "", 1),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(log_softmax::LogSoftmaxLegacyFactory {
            runtime: runtime.clone(),
        }),
    );
    reg.register(
        OpKey::new("LogSoftmax", "", 13),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(log_softmax::LogSoftmaxFactory {
            runtime: runtime.clone(),
        }),
    );

    // Hardmax (first-argmax one-hot along `axis`, opset ≥ 13 semantics).
    reg.register(
        OpKey::new("Hardmax", "", 13),
        nxrt_ep_api::WorkspacePlanning::None,
        Box::new(hardmax::HardmaxFactory {
            runtime: runtime.clone(),
        }),
    );

    reg
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use nxrt_ir::DataType;

    use super::{
        CUDA_COVERED_OPS, CUDA_DFT_DTYPES, CUDA_FLOAT_DTYPES, CUDA_NMS_DTYPES, CUDA_STFT_DTYPES,
        build_cuda_registry, build_cuda_registry_descriptors, cuda_supported_dtypes_for_op,
    };

    fn coverage_matrix(doc: &str) -> &str {
        const START: &str = "<!-- CUDA_COVERAGE_MATRIX_START -->";
        const END: &str = "<!-- CUDA_COVERAGE_MATRIX_END -->";

        let (_, after_start) = doc
            .split_once(START)
            .expect("CUDA coverage document must retain the matrix start marker");
        after_start
            .split_once(END)
            .expect("CUDA coverage document must retain the matrix end marker")
            .0
    }

    fn coverage_matrix_pairs(matrix: &str) -> BTreeSet<(String, String)> {
        let mut pairs = BTreeSet::new();
        for line in matrix.lines().filter(|line| line.starts_with("| `")) {
            let mut cells = line.trim_matches('|').split('|').map(str::trim);
            let ops = cells.next().expect("matrix row has an op cell");
            let domain_cell = cells.next().expect("matrix row has a domain cell");
            let status = cells.next().expect("matrix row has a status cell");
            if status != "✅" {
                continue;
            }
            assert!(
                !domain_cell.contains('/') && domain_cell != "standard",
                "CUDA coverage matrix domains must be exact and unambiguous, not \
                 {domain_cell:?}, in row {line:?}; split multi-domain rows"
            );
            let domain = if domain_cell == "``" {
                ""
            } else {
                domain_cell
                    .strip_prefix('`')
                    .and_then(|value| value.strip_suffix('`'))
                    .unwrap_or_else(|| {
                        panic!(
                            "CUDA coverage matrix domain must be `` or one backticked domain, \
                             got {domain_cell:?} in row {line:?}"
                        )
                    })
            };

            let mut op_count = 0;
            let mut spans = ops.split('`');
            while let Some(_before) = spans.next() {
                let Some(op) = spans.next() else {
                    break;
                };
                assert!(
                    !op.is_empty(),
                    "CUDA coverage matrix contains an empty op name in row {line:?}"
                );
                pairs.insert((domain.to_string(), op.to_string()));
                op_count += 1;
            }
            assert!(
                op_count > 0,
                "CUDA coverage matrix row has no backticked op names: {line:?}"
            );
        }
        assert!(
            !pairs.is_empty(),
            "CUDA coverage matrix parser found no (domain, name) pairs"
        );
        pairs
    }

    /// Every operator the CPU EP registers but CUDA does not must be named in
    /// the coverage document.
    ///
    /// This is a **set** check, not a count check, for the reason recorded in
    /// #1923: a count detects that a number changed, and nothing else. It does
    /// not detect a rename, and — the failure that produced this test — it does
    /// not detect a *new* gap arriving while some other number happens to stay
    /// plausible. `ai.onnx::DFT` sat in exactly that blind spot: registered on
    /// CPU, absent from CUDA, mentioned nowhere in the document, while the
    /// document simultaneously asserted "the 2 remaining CPU `ai.onnx` gaps are
    /// `NonMaxSuppression` and `Unique`". Both the omission and the false claim
    /// survived because the numbers beside them were hand-maintained prose.
    ///
    /// A gap is allowed to exist. What is not allowed is a gap nobody wrote
    /// down, because that is indistinguishable from an oversight and gets
    /// rediscovered by whoever next audits the registries.
    ///
    /// Two ways this could pass while proving nothing, both closed below:
    ///
    /// * **A bare substring match.** `DOC.contains("Pad")` is satisfied 32 times
    ///   over by the word "padding", so a future gap with a short or common name
    ///   would be waved through. The match is therefore delimited: the name must
    ///   appear as `` `Name` `` or `` `domain::Name` ``, which is how this
    ///   document writes operators.
    /// * **An empty registry.** If `build_cpu_registry` ever returned nothing,
    ///   the difference would be empty and this test would go green having
    ///   checked nothing. A floor guards that.
    ///
    /// Deliberately GPU-free: it reads `CUDA_COVERED_OPS`, which is a const, and
    /// builds only the CPU registry, so it runs on every lane rather than the
    /// CUDA ones alone. The GPU-lane
    /// `cuda_registry_census_is_bidirectional` test separately compares that
    /// const with the real factory table built by `build_cuda_registry`.
    #[test]
    fn every_cpu_only_op_is_named_in_the_coverage_doc() {
        const DOC: &str = include_str!("../../../../docs/execution/CUDA_COVERAGE.md");
        // The CPU EP registers well over a hundred operators; anything near zero
        // means the registry failed to build rather than that the gap closed.
        const MIN_PLAUSIBLE_CPU_OPS: usize = 100;

        let cpu_registry = nxrt_ep_cpu::kernels::build_cpu_registry().unwrap();
        let mut cpu_ops: Vec<String> = cpu_registry.keys().map(|key| key.op_type.clone()).collect();
        cpu_ops.sort();
        cpu_ops.dedup();
        assert!(
            cpu_ops.len() >= MIN_PLAUSIBLE_CPU_OPS,
            "CPU registry has only {} operators, which means it failed to build: \
             this test would otherwise pass by comparing an empty set",
            cpu_ops.len()
        );

        // Delimited, not substring: this document writes operators as `Name` or
        // `domain::Name`, and a bare `contains` would let "Pad" be satisfied by
        // "padding".
        let documented =
            |op: &str| DOC.contains(&format!("`{op}`")) || DOC.contains(&format!("::{op}`"));

        let undocumented: Vec<&String> = cpu_ops
            .iter()
            .filter(|op| !CUDA_COVERED_OPS.contains(&op.as_str()))
            .filter(|op| !documented(op))
            .collect();

        assert!(
            undocumented.is_empty(),
            "these operators are registered on CPU, absent from CUDA, and named \
             nowhere in docs/execution/CUDA_COVERAGE.md: {undocumented:?}\n\
             Either implement them on CUDA, or document why the gap is deliberate \
             (see the MoE and PackedMultiHeadAttention entries for the shape of \
             that write-up). A gap is fine; an undocumented one is not."
        );
    }

    /// Every standalone CUDA name must appear in the current matrix, not only
    /// in a historical wave note elsewhere in the document.
    fn cpu_only_gap_pairs(doc: &str) -> BTreeSet<(String, String)> {
        const GAP_START: &str = "<!-- CUDA_CPU_ONLY_GAPS_START -->";
        const GAP_END: &str = "<!-- CUDA_CPU_ONLY_GAPS_END -->";
        let (_, after_gap_start) = doc
            .split_once(GAP_START)
            .expect("CUDA coverage document must retain the CPU-only gap start marker");
        let (gap_section, _) = after_gap_start
            .split_once(GAP_END)
            .expect("CUDA coverage document must retain the CPU-only gap end marker");
        gap_section
            .split('`')
            .filter_map(|span| span.split_once("::"))
            .map(|(domain, op)| {
                (
                    if domain == "ai.onnx" { "" } else { domain }.to_string(),
                    op.to_string(),
                )
            })
            .collect()
    }

    #[test]
    fn documented_cpu_only_gap_pairs_match_cpu_registry_minus_coverage_matrix() {
        const DOC: &str = include_str!("../../../../docs/execution/CUDA_COVERAGE.md");
        let matrix_pairs = coverage_matrix_pairs(coverage_matrix(DOC));
        let cpu_pairs: BTreeSet<(String, String)> = nxrt_ep_cpu::kernels::build_cpu_registry()
            .unwrap()
            .keys()
            .map(|key| (key.domain.clone(), key.op_type.clone()))
            .collect();
        let expected_gaps: BTreeSet<(String, String)> =
            cpu_pairs.difference(&matrix_pairs).cloned().collect();
        let documented_gaps = cpu_only_gap_pairs(DOC);
        let missing: Vec<_> = expected_gaps.difference(&documented_gaps).collect();
        let extra: Vec<_> = documented_gaps.difference(&expected_gaps).collect();
        assert!(
            missing.is_empty() && extra.is_empty(),
            "CPU-only gap pairs (cpu_registry - coverage_matrix) diverged from CUDA_CPU_ONLY_GAPS: \
             missing={missing:?}; extra={extra:?}"
        );
    }

    #[test]
    fn every_cuda_covered_op_is_named_in_current_coverage_matrix() {
        const DOC: &str = include_str!("../../../../docs/execution/CUDA_COVERAGE.md");
        let matrix_pairs = coverage_matrix_pairs(coverage_matrix(DOC));
        assert!(
            !CUDA_COVERED_OPS.is_empty(),
            "CUDA_COVERED_OPS unexpectedly empty; matrix check would be vacuous"
        );

        let covered_names: BTreeSet<&str> = CUDA_COVERED_OPS.iter().copied().collect();
        let matrix_names: BTreeSet<&str> = matrix_pairs.iter().map(|(_, op)| op.as_str()).collect();
        assert_eq!(
            matrix_names, covered_names,
            "CUDA_COVERED_OPS names and current coverage-matrix names diverged"
        );
    }

    #[test]
    fn coverage_matrix_domain_mutation_changes_the_guarded_pair_set() {
        const DOC: &str = include_str!("../../../../docs/execution/CUDA_COVERAGE.md");
        let matrix = coverage_matrix(DOC);
        let expected = coverage_matrix_pairs(matrix);
        let needle = "| `GatherBlockQuantized` | `com.microsoft` |";
        assert!(
            matrix.contains(needle),
            "GatherBlockQuantized must be documented in its registered com.microsoft domain"
        );
        let mutated = matrix.replacen(
            needle,
            "| `GatherBlockQuantized` | `pkg.nxrt._private` |",
            1,
        );
        let actual = coverage_matrix_pairs(&mutated);
        assert_ne!(
            actual, expected,
            "changing only an operator domain must change the guarded pair set"
        );
        assert!(
            !actual.contains(&(
                "com.microsoft".to_string(),
                "GatherBlockQuantized".to_string()
            )),
            "the wrong-domain mutation unexpectedly retained the registered pair"
        );
    }

    /// Source-derived CUDA registration census and bidirectional list check.
    ///
    /// No expected count is stored here: the command is the source of a fresh
    /// count, while the set equality catches either side drifting.
    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
    )]
    #[test]
    fn cuda_registry_census_is_bidirectional() {
        use std::collections::{BTreeMap, BTreeSet};
        use std::sync::Arc;

        let runtime = Arc::new(
            crate::runtime::CudaRuntime::new(0)
                .expect("CUDA registry census requires a usable CUDA device 0"),
        );
        let registry = build_cuda_registry(runtime);
        let descriptors = build_cuda_registry_descriptors(&registry);
        let shifts: Vec<_> = descriptors
            .iter()
            .filter(|d| d.domain.is_empty() && d.op_type == "BitShift")
            .collect();
        assert_eq!(shifts.len(), 1);
        assert_eq!(
            (shifts[0].since_version, shifts[0].end_version),
            (11, u64::MAX)
        );
        assert_eq!(
            shifts[0].supported_dtypes,
            &[
                DataType::Uint8,
                DataType::Uint16,
                DataType::Uint32,
                DataType::Uint64
            ]
        );
        let pairs: BTreeSet<(String, String)> = registry
            .keys()
            .map(|key| (key.domain.clone(), key.op_type.clone()))
            .collect();
        let described: BTreeSet<_> = build_cuda_registry_descriptors(&registry)
            .into_iter()
            .map(|descriptor| (descriptor.domain, descriptor.op_type))
            .collect();
        let expected_described: BTreeSet<_> = pairs
            .iter()
            .filter(|(domain, op)| {
                !(domain.is_empty() && matches!(op.as_str(), "RoiAlign" | "MaxRoiPool"))
            })
            .cloned()
            .collect();
        assert_eq!(expected_described, described);
        assert!(
            !pairs.is_empty(),
            "CUDA registry unexpectedly empty; census would be vacuous"
        );

        let registry_names: BTreeSet<&str> = pairs.iter().map(|(_, op)| op.as_str()).collect();
        let covered_names: BTreeSet<&str> = CUDA_COVERED_OPS.iter().copied().collect();
        assert_eq!(
            registry_names, covered_names,
            "CUDA_COVERED_OPS and the actual CUDA registry name set diverged"
        );

        const DOC: &str = include_str!("../../../../docs/execution/CUDA_COVERAGE.md");
        let documented_pairs = coverage_matrix_pairs(coverage_matrix(DOC));
        let missing_from_matrix: Vec<_> = pairs.difference(&documented_pairs).collect();
        let absent_from_registry: Vec<_> = documented_pairs.difference(&pairs).collect();
        assert!(
            missing_from_matrix.is_empty() && absent_from_registry.is_empty(),
            "the actual CUDA registry and coverage-matrix (domain, name) sets diverged: \
             missing from matrix={missing_from_matrix:?}; absent from registry={absent_from_registry:?}"
        );

        let cpu_pairs: BTreeSet<(String, String)> = nxrt_ep_cpu::kernels::build_cpu_registry()
            .unwrap()
            .keys()
            .map(|key| (key.domain.clone(), key.op_type.clone()))
            .collect();
        let cpu_only: BTreeSet<(String, String)> = cpu_pairs.difference(&pairs).cloned().collect();
        let documented_cpu_only = cpu_only_gap_pairs(DOC);
        assert_eq!(
            cpu_only, documented_cpu_only,
            "the source-derived CPU-only (domain, op) set and the documented gap set diverged"
        );

        let mut domains_by_name: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
        for (domain, op) in &pairs {
            domains_by_name
                .entry(op)
                .or_default()
                .insert(if domain.is_empty() { "ai.onnx" } else { domain });
        }
        let dual_domain: Vec<(&str, Vec<&str>)> = domains_by_name
            .into_iter()
            .filter_map(|(op, domains)| {
                (domains.len() > 1).then(|| (op, domains.into_iter().collect()))
            })
            .collect();

        println!(
            "CUDA registry census: names={} pairs={} dual_domain={} {:?}; cpu_only={:?}",
            covered_names.len(),
            pairs.len(),
            dual_domain.len(),
            dual_domain,
            cpu_only
        );
    }

    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires CUDA device; enable the gpu-tests feature on a CUDA runner"
    )]
    #[test]
    fn cuda_plugin_descriptors_exclude_standalone_roi_kernels() {
        let runtime = std::sync::Arc::new(
            crate::runtime::CudaRuntime::new(0)
                .expect("CUDA plugin descriptor test requires a usable CUDA device 0"),
        );
        let registry = build_cuda_registry(runtime);
        let descriptors = build_cuda_registry_descriptors(&registry);
        assert!(
            !descriptors.is_empty(),
            "CUDA plugin descriptors unexpectedly empty; exclusion check would be vacuous"
        );
        for op in ["RoiAlign", "MaxRoiPool"] {
            assert!(
                registry
                    .keys()
                    .any(|key| { key.op_type == op && nxrt_ir::is_default_domain(&key.domain) }),
                "standalone CUDA registry must contain ONNX {op} before testing plugin exclusion"
            );
            assert!(
                !descriptors.iter().any(|descriptor| {
                    descriptor.op_type == op && nxrt_ir::is_default_domain(&descriptor.domain)
                }),
                "standalone-only ONNX {op} must not be advertised by the CUDA ORT plugin"
            );
        }
        let cast_versions = descriptors
            .iter()
            .filter(|descriptor| descriptor.op_type == "Cast")
            .map(|descriptor| descriptor.since_version)
            .collect::<Vec<_>>();
        let cast_like_versions = descriptors
            .iter()
            .filter(|descriptor| descriptor.op_type == "CastLike")
            .map(|descriptor| descriptor.since_version)
            .collect::<Vec<_>>();
        assert_eq!(
            cast_versions,
            vec![1, 28],
            "standalone packed Cast dtypes must not change CUDA ORT plugin revisions"
        );
        assert_eq!(
            cast_like_versions,
            vec![1],
            "standalone packed CastLike dtypes must not change CUDA ORT plugin revisions"
        );
        for descriptor in descriptors
            .iter()
            .filter(|descriptor| matches!(descriptor.op_type.as_str(), "Cast" | "CastLike"))
        {
            for packed in [
                DataType::Uint4,
                DataType::Int4,
                DataType::Uint2,
                DataType::Int2,
            ] {
                assert!(
                    !descriptor.supported_dtypes.contains(&packed),
                    "CUDA ORT plugin descriptor {:?} must keep rejecting packed dtype {packed:?}",
                    descriptor.op_type
                );
            }
        }
    }

    #[test]
    fn wave2_ops_are_listed_in_coverage() {
        for op in [
            "Softmax",
            "LayerNormalization",
            "SkipLayerNormalization",
            "SkipSimplifiedLayerNormalization",
            "SimplifiedLayerNormalization",
            "RMSNormalization",
            "Cast",
            "CastLike",
            "ReduceSum",
            "ReduceMean",
            "ReduceMax",
            "ReduceMin",
        ] {
            assert!(
                CUDA_COVERED_OPS.contains(&op),
                "{op} missing from CUDA_COVERED_OPS"
            );
        }
    }

    #[test]
    fn coverage_batch3_ops_are_listed_in_coverage() {
        for op in ["IsInf", "IsNaN", "PRelu"] {
            assert!(
                CUDA_COVERED_OPS.contains(&op),
                "{op} missing from CUDA_COVERED_OPS"
            );
        }
    }

    #[test]
    fn coverage_batch4_ops_are_listed_in_coverage() {
        for op in [
            "BitwiseAnd",
            "BitwiseOr",
            "BitwiseXor",
            "BitwiseNot",
            "BitShift",
            "LogSoftmax",
            "Hardmax",
        ] {
            assert!(
                CUDA_COVERED_OPS.contains(&op),
                "{op} missing from CUDA_COVERED_OPS"
            );
        }
    }

    #[test]
    fn covered_ops_have_no_duplicates() {
        let unique_ops = CUDA_COVERED_OPS
            .iter()
            .copied()
            .collect::<std::collections::HashSet<_>>();
        assert_eq!(
            CUDA_COVERED_OPS.len(),
            unique_ops.len(),
            "CUDA_COVERED_OPS contains duplicate entries"
        );
    }

    /// `com.microsoft::PackedMultiHeadAttention` is a *documented non-gap*, not
    /// an oversight — this test pins that decision so nobody re-opens it.
    ///
    /// Upstream emits it only from ORT's **opt-in packing-mode conversion**
    /// (`python/tools/transformers/convert_to_packing_mode.py`), a separate
    /// tool a user runs deliberately — not part of default graph optimization,
    /// so it cannot arrive through ordinary export. It never appears on the
    /// decoder-only LLM path this project targets (which uses `Attention` /
    /// `MultiHeadAttention` / `GroupQueryAttention`, plus the runtime-invented
    /// `pkg.nxrt._private::PackedVarlenAttention` for packed sequences). The real
    /// Qwen3.5-0.8B hybrid decode graph places on CUDA with zero declines, and
    /// the only producer anywhere in the repo is a synthetic CPU-EP fixture.
    /// See the non-gap write-up in `docs/execution/CUDA_COVERAGE.md`, which
    /// records the exact condition that would flip this decision.
    ///
    /// This checks both halves of the registration state, because half-wiring
    /// is the failure this file is prone to: an op present in one of the five
    /// registration places and absent from the others is silently declined at
    /// runtime rather than reported.
    ///
    /// If a real target model ever emits this op, implement it as an adapter
    /// over the packed varlen SDPA core (`packed_varlen_attention.rs`), add it
    /// to the five-place registration contract, and delete this test.
    #[test]
    fn packed_multi_head_attention_is_a_documented_non_gap() {
        assert!(
            !CUDA_COVERED_OPS.contains(&"PackedMultiHeadAttention"),
            "PackedMultiHeadAttention was added to CUDA_COVERED_OPS: if this is a \
             real implementation, remove this non-gap test and update \
             docs/execution/CUDA_COVERAGE.md; if it is accidental, revert it"
        );
        assert_eq!(
            cuda_supported_dtypes_for_op("PackedMultiHeadAttention", "com.microsoft"),
            CUDA_FLOAT_DTYPES,
            "PackedMultiHeadAttention gained an attention-family dtype arm without a \
             kernel: that is the registration contract half-wired, and it makes an \
             unregistered op look registered"
        );
    }

    #[test]
    fn dft_registration_advertises_only_implemented_input_types() {
        assert!(CUDA_COVERED_OPS.contains(&"DFT"));
        assert_eq!(
            cuda_supported_dtypes_for_op("DFT", ""),
            CUDA_DFT_DTYPES,
            "DFT must advertise f32 data plus its Int64 scalar inputs"
        );
    }

    #[test]
    fn stft_registration_advertises_only_implemented_input_types() {
        assert!(CUDA_COVERED_OPS.contains(&"STFT"));
        assert_eq!(
            cuda_supported_dtypes_for_op("STFT", ""),
            CUDA_STFT_DTYPES,
            "STFT must advertise f32 data/window plus Int32/Int64 scalar inputs"
        );
    }

    #[test]
    fn reverse_sequence_cuda_registration_advertises_complex_and_lengths() {
        use nxrt_ir::DataType;

        let advertised = cuda_supported_dtypes_for_op("ReverseSequence", "");
        assert!(advertised.contains(&DataType::Complex128));
        assert!(advertised.contains(&DataType::Int64));
        assert!(!advertised.contains(&DataType::String));
    }

    #[test]
    fn nms_registration_advertises_only_implemented_input_types() {
        assert!(CUDA_COVERED_OPS.contains(&"NonMaxSuppression"));
        assert_eq!(
            cuda_supported_dtypes_for_op("NonMaxSuppression", ""),
            CUDA_NMS_DTYPES
        );
    }

    #[test]
    fn indexing_and_scan_ops_are_listed_in_coverage() {
        for op in [
            "TopK",
            "CumSum",
            "GatherElements",
            "ScatterElements",
            "OneHot",
        ] {
            assert!(CUDA_COVERED_OPS.contains(&op));
        }
    }

    #[test]
    fn group_query_attention_is_listed_in_coverage() {
        assert!(CUDA_COVERED_OPS.contains(&"GroupQueryAttention"));
    }

    #[test]
    fn coverage_batch2_ops_are_listed_in_coverage() {
        for op in [
            "ReduceProd",
            "ReduceSumSquare",
            "ReduceL1",
            "ReduceL2",
            "ReduceLogSum",
            "ReduceLogSumExp",
            "Swish",
            "ThresholdedRelu",
            "Sum",
            "Mean",
            "Mod",
        ] {
            assert!(
                CUDA_COVERED_OPS.contains(&op),
                "{op} missing from CUDA_COVERED_OPS"
            );
        }
    }

    #[test]
    fn wave3_pointwise_ops_are_listed_in_coverage() {
        for op in [
            "Abs",
            "Neg",
            "Reciprocal",
            "Exp",
            "Log",
            "Sign",
            "Floor",
            "Ceil",
            "Round",
            "Sin",
            "Cos",
            "Softplus",
            "Not",
            "And",
            "Or",
            "Xor",
            "Equal",
            "Greater",
            "Less",
            "GreaterOrEqual",
            "LessOrEqual",
        ] {
            assert!(
                CUDA_COVERED_OPS.contains(&op),
                "{op} missing from CUDA_COVERED_OPS"
            );
        }
    }

    #[test]
    fn movement_and_where_ops_are_listed_in_coverage() {
        for op in [
            "Concat",
            "Expand",
            "Reshape",
            "Slice",
            "Split",
            "Squeeze",
            "Tile",
            "Transpose",
            "Unsqueeze",
            "Where",
        ] {
            assert!(
                CUDA_COVERED_OPS.contains(&op),
                "{op} missing from CUDA_COVERED_OPS"
            );
        }
    }

    #[test]
    fn wave4_activations_are_listed_in_coverage() {
        for op in [
            "LeakyRelu",
            "Elu",
            "HardSigmoid",
            "Clip",
            "Softsign",
            "Selu",
            "Celu",
        ] {
            assert!(
                CUDA_COVERED_OPS.contains(&op),
                "{op} missing from CUDA_COVERED_OPS"
            );
        }
    }

    #[test]
    fn cudnn_pooling_ops_are_listed_in_coverage() {
        for op in ["MaxPool", "AveragePool"] {
            assert!(
                CUDA_COVERED_OPS.contains(&op),
                "{op} missing from CUDA_COVERED_OPS"
            );
        }
    }

    #[test]
    fn fused_epilogue_ops_are_listed_in_coverage() {
        for op in ["FusedMatMulBias", "FusedGemm"] {
            assert!(
                CUDA_COVERED_OPS.contains(&op),
                "{op} missing from CUDA_COVERED_OPS"
            );
        }
    }

    #[test]
    fn capture_error_description_names_each_operator_and_unknown_bits() {
        assert_eq!(super::describe_capture_error(0), None);
        let q8 = super::describe_capture_error(super::Q8_CAPTURE_ERROR_ARITHMETIC).unwrap();
        assert!(
            q8.contains("activation_arithmetic")
                && q8.contains("NXRT_PACKED_ACTIVATION_ARITHMETIC")
                && q8.contains("ONNX_GENAI_DEFER_EAGER_SYNC=0"),
            "{q8}"
        );
        let mixed = super::describe_capture_error(
            super::PACKED_GROUPED_CAPTURE_ERROR_ROUTE
                | super::group_query_attention::GQA_CAPTURE_ERROR_POSITION
                | super::gather::GATHER_CAPTURE_ERROR_INDEX
                | super::reduce::REDUCE_CAPTURE_ERROR_AXES
                | super::index_share::INDEX_SHARE_CAPTURE_ERROR_INDEX
                | (1 << 30),
        )
        .unwrap();
        assert!(
            mixed.contains("PackedGroupedMatMul expert id")
                && mixed.contains("GroupQueryAttention")
                && mixed.contains("DequantizePackedGather")
                && mixed.contains("differs from the axes recorded")
                && mixed.contains("non-increasing")
                && mixed.contains("unrecognized bits 0x40000000"),
            "{mixed}"
        );
    }

    #[test]
    fn standard_attention_and_rope_are_listed_in_coverage() {
        for op in ["Attention", "RotaryEmbedding"] {
            assert!(
                CUDA_COVERED_OPS.contains(&op),
                "{op} missing from CUDA_COVERED_OPS"
            );
        }
    }

    #[test]
    fn trig_hyperbolic_unary_ops_are_listed_in_coverage() {
        for op in [
            "Tan", "Sinh", "Cosh", "Asin", "Acos", "Atan", "Asinh", "Acosh", "Atanh",
        ] {
            assert!(
                CUDA_COVERED_OPS.contains(&op),
                "{op} missing from CUDA_COVERED_OPS"
            );
        }
    }

    #[test]
    fn shape_movement_ops_are_listed_in_coverage() {
        for op in ["Identity", "Flatten", "Size", "Trilu"] {
            assert!(
                CUDA_COVERED_OPS.contains(&op),
                "{op} missing from CUDA_COVERED_OPS"
            );
        }
    }

    #[test]
    fn torch_aten_linalg_ops_registration_matches_ir_contract() {
        use nxrt_ir::linalg_ops::{FLOAT_DTYPES, OPS, TORCH_ATEN_DOMAIN};

        const DOC: &str = include_str!("../../../../docs/execution/CUDA_COVERAGE.md");
        let matrix_pairs = coverage_matrix_pairs(coverage_matrix(DOC));

        for &op in OPS {
            assert!(
                CUDA_COVERED_OPS.contains(&op),
                "{op} missing from CUDA_COVERED_OPS"
            );
            assert!(
                matrix_pairs.contains(&(TORCH_ATEN_DOMAIN.to_string(), op.to_string())),
                "{TORCH_ATEN_DOMAIN}::{op} missing from docs/execution/CUDA_COVERAGE.md coverage matrix"
            );
            let advertised = cuda_supported_dtypes_for_op(op, TORCH_ATEN_DOMAIN);
            for &dt in FLOAT_DTYPES {
                assert!(
                    advertised.contains(&dt),
                    "{op} in {TORCH_ATEN_DOMAIN} must advertise {dt:?}"
                );
            }
            let expects_i32 = matches!(
                op,
                "linalg_cholesky_ex" | "linalg_lu_factor_ex" | "linalg_lu_solve"
            );
            assert_eq!(
                advertised.contains(&DataType::Int32),
                expects_i32,
                "{op} Int32 advertisement mismatch"
            );
            // Must not advertise linalg float64/int32 extensions under com.microsoft.
            assert_eq!(
                cuda_supported_dtypes_for_op(op, "com.microsoft"),
                CUDA_FLOAT_DTYPES,
                "{op} must not be wired under com.microsoft"
            );
        }
    }
}

mod packed_arithmetic;
pub(crate) use packed_arithmetic::validate as validate_packed_arithmetic;
mod exp_cr;
mod q8_projection;
pub use q8_projection::Q8_CAPTURE_ERROR_ARITHMETIC;
pub(crate) use q8_projection::implements as implements_packed_arithmetic;

/// Describe the runtime capture-error latch `flags` in operator terms. Some
/// bits are shared by several kernels; each description names every kernel
/// that can set it.
pub(crate) fn describe_capture_error(flags: u32) -> Option<String> {
    if flags == 0 {
        return None;
    }
    let gqa_bits = group_query_attention::GQA_CAPTURE_ERROR_TOTAL_OVERFLOW
        | group_query_attention::GQA_CAPTURE_ERROR_PAST_NEGATIVE
        | group_query_attention::GQA_CAPTURE_ERROR_QUERY_NEGATIVE
        | group_query_attention::GQA_CAPTURE_ERROR_PAST_CAPACITY
        | group_query_attention::GQA_CAPTURE_ERROR_PRESENT_CAPACITY
        | group_query_attention::GQA_CAPTURE_ERROR_POSITION;
    let table: [(u32, &str); 11] = [
        (
            gather::GATHER_CAPTURE_ERROR_INDEX,
            "Gather or DequantizePackedGather index outside the gathered axis",
        ),
        (
            reduce::REDUCE_CAPTURE_ERROR_AXES,
            "Reduce axes tensor differs from the axes recorded when the graph was captured (recapture with the new axes)",
        ),
        (
            indexing::SCATTER_CAPTURE_ERROR_INDEX,
            "ScatterElements index or RotaryEmbedding position_ids outside its range",
        ),
        (
            index_share::INDEX_SHARE_CAPTURE_ERROR_INDEX,
            "IndexShare selected_indices row invalid (index outside [0, total_seq), duplicate or non-increasing index, index after -1 padding, index below -1, or an all-padding row)",
        ),
        (
            indexing::GATHER_ELEMENTS_CAPTURE_ERROR_INDEX,
            "GatherElements index outside the data axis",
        ),
        (
            gather_block_quantized::GATHER_BLOCK_QUANTIZED_CAPTURE_ERROR_INDEX,
            "GatherBlockQuantized index outside the table",
        ),
        (4_096, "GatherND index tuple outside the data shape"),
        (
            indexing::SCATTER_ND_CAPTURE_ERROR_INDEX,
            "ScatterND index outside the data shape",
        ),
        (
            kv_cache_capacity_append::KV_CAPACITY_APPEND_CAPTURE_ERROR_POSITION,
            "KvCacheCapacityAppend position beyond the cache capacity or TensorScatter index outside its range",
        ),
        (
            PACKED_GROUPED_CAPTURE_ERROR_ROUTE,
            "PackedGroupedMatMul expert id outside [0, experts)",
        ),
        (
            Q8_CAPTURE_ERROR_ARITHMETIC,
            "BlockQuantizedMatMul integer activation_arithmetic (q8_k/q8_0) saw a non-finite activation, an activation block scale not representable as finite nonzero f16, or a non-finite q8_0 weight scale; use activation_arithmetic='float32' (unset NXRT_PACKED_ACTIVATION_ARITHMETIC) for such inputs",
        ),
    ];
    let mut causes = Vec::new();
    let mut known = 0;
    if flags & gqa_bits != 0 {
        known |= gqa_bits;
        if let Some(detail) = group_query_attention::gqa_capture_error_description(flags & gqa_bits)
        {
            causes.push(format!("GroupQueryAttention: {detail}"));
        }
    }
    for (bit, cause) in table {
        known |= bit;
        if flags & bit != 0 {
            causes.push(cause.to_string());
        }
    }
    if flags & !known != 0 {
        causes.push(format!("unrecognized bits 0x{:x}", flags & !known));
    }
    Some(format!(
        "{}; rerun with ONNX_GENAI_DEFER_EAGER_SYNC=0 and graph capture disabled (ONNX_GENAI_CUDA_GRAPH=0) to report the failing operator synchronously",
        causes.join("; ")
    ))
}
