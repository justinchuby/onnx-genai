//! CPU kernels for the Phase-1 BERT-on-CPU correctness milestone (`docs/architecture/ORT2.md`
//! §4.4). One [`onnx_runtime_ep_api::Kernel`] per ONNX op, keyed purely by op type — there are **no**
//! model-specific shapes or names anywhere in this crate; BERT is only the
//! validation target.
//!
//! ## Pure-Rust reference kernels (architecture decision)
//!
//! These are straightforward, **correct** pure-Rust kernels — the ops other than
//! the GEMM hot spot use naive loops with no FFI or `cc` build dependency. The
//! MatMul GEMM went through the Phase-1.5 perf pass (`docs/architecture/ORT2.md` §25.2): its
//! default backend is a blocked, register-tiled, rayon-parallelized pure-Rust
//! kernel. Every kernel sits behind the
//! [`onnx_runtime_ep_api::Kernel`] trait, so backends swap in **without touching the EP contract or
//! the session**. The seam is [`onnx_runtime_ep_api::Kernel`] itself; see [`matmul`] for the hot spot
//! and [`crate::backend`] for backend selection.
//!
//! ## Strided inputs
//!
//! Kernels accept non-contiguous inputs by reading through
//! [`to_dense_f32`]/[`to_dense_i64`], which materialize a view (applying its
//! strides and byte offset) into a dense row-major buffer. This keeps the
//! per-kernel `unsafe` surface to the two element accessors in this module.

use onnx_runtime_ep_api::{EpError, OpKey, OpRegistry, Result, TensorMut, TensorView};
use onnx_runtime_ir::DataType;
use onnx_runtime_ir::opset26::{BIT_CAST_TYPES, CUM_PROD_TYPES};

use crate::strided::{elem_offset, next_index, numel};

// ─── Kernel registry entry derivation ────────────────────────────────────────

/// Descriptor of one registered op for the plugin kernel-registry advertisement.
/// Derived from the real `OpRegistry` registration calls — not hand-maintained.
#[derive(Clone, Debug)]
pub struct CpuOpDescriptor {
    pub op_type: String,
    pub domain: String,
    pub since_version: u64,
    pub end_version: u64,
    /// Supported element types for the "T" type-constraint. Derived from the
    /// kernel's actual dtype dispatch — fail closed (f32-only) when unknown.
    pub supported_dtypes: &'static [DataType],
    /// Whether this kernel can execute through the fixed-width raw tensor ABI.
    ///
    /// Managed host-string kernels remain in the native registry but must not
    /// become ORT plugin `KernelRegistryEntry`s: that ABI has no string payload
    /// representation.
    pub supports_raw_tensor_abi: bool,
}

// ── Dtype categories ─────────────────────────────────────────────────────────
//
// Derived from actual kernel dispatch macros/implementations:
// - `dispatch_arith!` → ARITH_DTYPES (f32,f16,bf16,f64,i8..u64)
// - `dispatch_float!` → FLOAT_DTYPES (f32,f16,bf16,f64)
// - byte-movers (Identity,Reshape,etc.) → ALL_DTYPES
// - f32-only kernels → F32_ONLY
// - comparison/logical → handled per-op

/// All dtypes the CPU EP can physically handle (byte-mover ops).
static ALL_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Float64,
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

/// Signed arithmetic types supported by `Neg`.
static SIGNED_ARITH_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Float64,
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
];

/// Dtypes supported by `dispatch_arith!` (arithmetic ops).
static ARITH_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Float64,
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
    DataType::Uint8,
    DataType::Uint16,
    DataType::Uint32,
    DataType::Uint64,
];

/// Dtypes supported by `dispatch_float!` (transcendental/accumulate ops).
static FLOAT_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Float64,
];

/// Fail-closed default: only f32.
static F32_ONLY: &[DataType] = &[DataType::Float32];

/// Every dtype that appears on a `com.microsoft::MatMulNBits` edge.
///
/// This op is block-quantized, so it is *inherently* mixed-dtype: `A`, `scales`,
/// the optional `bias` and `Y` are float, `B` and the optional `zero_points` are
/// packed `uint8`, and the optional `g_idx` is `int32`. The plugin's node filter
/// (`node_passes_dtype_filter`) requires **every** input and output dtype of a
/// node to appear in this list, so declaring the float set alone silently
/// excluded the op from every claim: an int4 decode graph ran on ORT's CPU
/// kernels even when this EP was the selected one.
///
/// The float members are exactly what `require_float_compute_dtype` accepts for
/// `A`/`scales`/`Y` in `matmul_nbits::MatMulNBitsKernel::execute`, and the
/// integer members are exactly the `require_dtype` calls beside them, so this
/// list is derived from the kernel rather than widened to make a test pass.
static MATMUL_NBITS_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Uint8,
    DataType::Int32,
];

/// The float dtypes `require_float_compute_dtype` accepts.
///
/// Also what the MLAS-backed `Conv` accepts. Those kernels compute in f32 and
/// widen or narrow around it, so they cover f16 and bf16 but genuinely cannot
/// do f64 -- `ConvKernel::execute` rejects it outright. Distinct from
/// [`FLOAT_DTYPES`], which includes `Float64`.
///
/// Advertising `FLOAT_DTYPES` for such an op is an over-claim rather than a
/// harmless one: the plugin turns this list into the `KernelRegistryEntry`
/// dtype filter, so an f64 `Conv` would clear capability, get compiled, and
/// then fail at `Run` instead of being reported unsupported up front.
static FLOAT_COMPUTE_DTYPES: &[DataType] =
    &[DataType::Float32, DataType::Float16, DataType::BFloat16];

/// Union of native CPU Einsum dtypes across schema revisions.
///
/// The plugin registry can advertise only one static union. The provider's
/// schema-aware claim gate remains authoritative: BFloat16 is accepted only by
/// Einsum-28, while all other members are legal from Einsum-12 onward.
static EINSUM_DTYPES: &[DataType] = ARITH_DTYPES;

/// The two quantized storage dtypes `QLinearMatMul` operands may use.
static QUANTIZED_STORAGE_DTYPES: &[DataType] = &[DataType::Uint8, DataType::Int8];

static U8_ONLY: &[DataType] = &[DataType::Uint8];

static I32_ONLY: &[DataType] = &[DataType::Int32];
static I64_ONLY: &[DataType] = &[DataType::Int64];

/// Integer index/length inputs, matching `to_dense_i64`'s acceptance set.
static INDEX_DTYPES: &[DataType] = &[DataType::Int64, DataType::Int32];

/// DFT storage floats plus integer transform-length/axis controls. Per-slot
/// constraints prevent integer signals or outputs from entering the float kernel.
static DFT_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Float64,
    DataType::Int32,
    DataType::Int64,
];

/// STFT edges mix f32-compute signal/output tensors with integer scalar inputs.
static STFT_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Int32,
    DataType::Int64,
];

/// NonMaxSuppression mixes f32 geometry/thresholds with i64 limits/output.
static NMS_DTYPES: &[DataType] = &[DataType::Float32, DataType::Int64];
static STRING_ONLY: &[DataType] = &[DataType::String];
static STRING_BOOL_DTYPES: &[DataType] = &[DataType::String, DataType::Bool];
static STRING_I64_DTYPES: &[DataType] = &[DataType::String, DataType::Int64];
/// Exact dtype union for `pkg.nxrt._private::DsaIndexSelect` edges.
///
/// Inputs 0..=2 accept the three compute floats, input 3 is f32, and the sole
/// output is int64. Per-slot constraints below keep the input union from
/// widening the kernel contract.
static DSA_INDEX_SELECT_DTYPES: &[DataType] = &[
    DataType::Float32,
    DataType::Float16,
    DataType::BFloat16,
    DataType::Int64,
];

/// Per-input-slot dtype constraints for a mixed-dtype op.
///
/// `supported_dtypes_for_op` returns the *union* of the dtypes on an op's
/// edges, and the node filter tests membership in that union. For a uniform op
/// that is exact, but for a block-quantized op it is strictly weaker than the
/// kernel's own rule: `MatMulNBits`'s union contains both `float16` and
/// `uint8`, so a node with `float16` `zero_points` — which the ONNX contrib
/// spec permits, and which ORT's own kernel accepts — passes the union test
/// and is claimed, and then fails inside `execute` where the only outcome is a
/// run-time error.
///
/// These lists restore the missing precision. A slot listed here is checked
/// against its own set instead of the union; absent slots and slots not listed
/// keep the union rule. They must stay in step with the `require_dtype` calls
/// in the corresponding kernel's `execute`.
///
/// The same mechanism also fixes the *opposite* failure, which is the more
/// damaging one. `supported_dtypes_for_op` returns `FLOAT_DTYPES` for the
/// attention family, because that is what their tensor edges carry -- but
/// `RotaryEmbedding`'s `position_ids` is int64, and
/// `GroupQueryAttention`'s `seqlens_k` / `total_sequence_length` are int32. The
/// union test then rejects those slots and the node is silently handed to ORT's
/// CPU EP, even though our kernel runs it. That contradicts this EP's contract
/// (see `provider.rs::supports_op`): a node we can execute is never
/// delegated. Listing the integer slots explicitly is what makes the two most
/// important decode ops in the engine reachable at all;
/// `plugin_ort_e2e.rs::no_supported_node_is_ever_left_to_the_ort_cpu_ep` is the
/// falsifier, and it caught both of them.
pub fn input_dtype_constraints_for_op(
    op_type: &str,
    domain: &str,
) -> &'static [(usize, &'static [DataType])] {
    // A, B, scales, zero_points, g_idx, bias.
    static MATMUL_NBITS_SLOTS: &[(usize, &[DataType])] = &[
        (0, FLOAT_COMPUTE_DTYPES),
        (1, U8_ONLY),
        (2, FLOAT_COMPUTE_DTYPES),
        (3, U8_ONLY),
        (4, I32_ONLY),
        (5, FLOAT_COMPUTE_DTYPES),
    ];
    // Native packed projections use byte storage independently of activation arithmetic.
    static BLOCK_MATMUL_SLOTS: &[(usize, &[DataType])] = &[(1, U8_ONLY)];
    static BLOCK_MULTI_MATMUL_SLOTS: &[(usize, &[DataType])] = &[
        (1, U8_ONLY),
        (3, U8_ONLY),
        (5, U8_ONLY),
        (7, U8_ONLY),
        (9, U8_ONLY),
        (11, U8_ONLY),
        (13, U8_ONLY),
        (15, U8_ONLY),
    ];
    static BLOCK_SWIGLU_SLOTS: &[(usize, &[DataType])] =
        &[(1, U8_ONLY), (2, U8_ONLY), (3, U8_ONLY)];
    static BLOCK_SHORTCONV_SLOTS: &[(usize, &[DataType])] = &[(1, U8_ONLY), (4, U8_ONLY)];
    static BLOCK_MOE_SLOTS: &[(usize, &[DataType])] = &[(2, U8_ONLY), (4, U8_ONLY), (6, U8_ONLY)];
    // a, a_scale, a_zero_point, b, b_scale, b_zero_point, y_scale, y_zp.
    static QLINEAR_MATMUL_SLOTS: &[(usize, &[DataType])] = &[
        (0, QUANTIZED_STORAGE_DTYPES),
        (1, F32_ONLY),
        (2, QUANTIZED_STORAGE_DTYPES),
        (3, QUANTIZED_STORAGE_DTYPES),
        (4, F32_ONLY),
        (5, QUANTIZED_STORAGE_DTYPES),
        (6, F32_ONLY),
        (7, QUANTIZED_STORAGE_DTYPES),
    ];
    // X, position_ids, cos_cache, sin_cache.
    static MSFT_ROTARY_SLOTS: &[(usize, &[DataType])] = &[(1, INDEX_DTYPES)];
    // X, cos_cache, sin_cache, position_ids.
    static ONNX_ROTARY_SLOTS: &[(usize, &[DataType])] = &[(3, INDEX_DTYPES)];
    // query, key, value, past_key, past_value, seqlens_k, total_sequence_length,
    // cos_cache, sin_cache, position_ids. `seqlens_k` is strictly int32 (the
    // kernel rejects anything else); the other two go through `to_dense_i64`.
    // Slot 9 is optional and only present with `do_rotary`, but leaving it
    // unlisted made a `do_rotary` GQA node with explicit int64 positions fail
    // the float union and go to ORT -- the exact bug this table exists to stop.
    static GQA_SLOTS: &[(usize, &[DataType])] =
        &[(5, I32_ONLY), (6, INDEX_DTYPES), (9, INDEX_DTYPES)];
    // query, key, value, bias, key_padding_mask, attention_bias, past_key, past_value.
    static MHA_SLOTS: &[(usize, &[DataType])] = &[(4, INDEX_DTYPES)];
    // input, weights, bias, mask_index, past, attention_bias.
    static MSFT_ATTENTION_SLOTS: &[(usize, &[DataType])] = &[(3, INDEX_DTYPES)];
    // query, key, value, bias, token_offset, cumulative_sequence_length.
    // The last two are strictly int32 (`packed_multi_head_attention.rs`
    // rejects anything else). ORT has no CPU kernel for this op, so failing
    // the union here does not fall back -- it fails session creation.
    static PACKED_MHA_SLOTS: &[(usize, &[DataType])] = &[(4, I32_ONLY), (5, I32_ONLY)];
    // QMoE stores its experts int4/int8-packed in uint8, so the float union
    // rejects the weight and zero-point slots outright. Slot order:
    // input, router_probs, fc1_w, fc1_scales, fc1_bias, fc2_w, fc2_scales,
    // fc2_bias, fc3_w, fc3_scales, fc3_bias, fc1_zp, fc2_zp, fc3_zp,
    // router_weights. Mirrors the `require_dtype` calls in `qmoe.rs`.
    static QMOE_SLOTS: &[(usize, &[DataType])] = &[
        (2, U8_ONLY),
        (5, U8_ONLY),
        (8, U8_ONLY),
        (11, U8_ONLY),
        (12, U8_ONLY),
        (13, U8_ONLY),
    ];
    // signal, dft_length?, axis? (DFT-20 axis is strictly int64).
    static DFT_SLOTS: &[(usize, &[DataType])] =
        &[(0, FLOAT_DTYPES), (1, INDEX_DTYPES), (2, I64_ONLY)];
    // size (int32 or int64 scalar).
    static WINDOW_SLOTS: &[(usize, &[DataType])] = &[(0, INDEX_DTYPES)];
    // signal, frame_step, window?, frame_length?
    static STFT_SLOTS: &[(usize, &[DataType])] = &[
        (0, FLOAT_COMPUTE_DTYPES),
        (1, INDEX_DTYPES),
        (2, FLOAT_COMPUTE_DTYPES),
        (3, INDEX_DTYPES),
    ];
    // boxes, scores, max_output_boxes_per_class?, iou_threshold?, score_threshold?
    static NMS_SLOTS: &[(usize, &[DataType])] = &[
        (0, F32_ONLY),
        (1, F32_ONLY),
        (2, I64_ONLY),
        (3, F32_ONLY),
        (4, F32_ONLY),
    ];
    static DSA_INDEX_SELECT_SLOTS: &[(usize, &[DataType])] = &[
        (0, FLOAT_COMPUTE_DTYPES),
        (1, FLOAT_COMPUTE_DTYPES),
        (2, FLOAT_COMPUTE_DTYPES),
        (3, F32_ONLY),
    ];
    static TEXT_STRING_INPUT: &[(usize, &[DataType])] = &[(0, STRING_ONLY)];
    static STRING_CONCAT_INPUTS: &[(usize, &[DataType])] = &[(0, STRING_ONLY), (1, STRING_ONLY)];
    static LINALG_FLOAT_INPUT0: &[(usize, &[DataType])] = &[(0, FLOAT_DTYPES)];
    static LINALG_LU_SOLVE_INPUTS: &[(usize, &[DataType])] =
        &[(0, FLOAT_DTYPES), (1, I32_ONLY), (2, FLOAT_DTYPES)];
    match (op_type, domain) {
        (
            "linalg_cholesky_ex" | "linalg_lu_factor_ex",
            onnx_runtime_ir::linalg_ops::TORCH_ATEN_DOMAIN,
        ) => LINALG_FLOAT_INPUT0,
        ("linalg_lu_solve", onnx_runtime_ir::linalg_ops::TORCH_ATEN_DOMAIN) => {
            LINALG_LU_SOLVE_INPUTS
        }
        (onnx_runtime_ir::storage_attention::OP, onnx_runtime_ir::RUNTIME_DOMAIN) => {
            onnx_runtime_ir::storage_attention::INPUT_DTYPES
        }
        ("ReverseSequence", "") => onnx_runtime_ep_api::reverse_sequence::INPUT_DTYPES,
        ("DequantizePacked", "") => onnx_runtime_ir::dequantize_packed::INPUT_DTYPES,
        (onnx_runtime_ir::packed_matmul::OP, onnx_runtime_ir::RUNTIME_DOMAIN) => {
            packed_matmul::INPUT_DTYPES
        }
        (onnx_runtime_ir::packed_matmul::HALF_OP, onnx_runtime_ir::RUNTIME_DOMAIN) => {
            packed_matmul::HALF_INPUT_DTYPES
        }
        ("MatMulNBits", "com.microsoft") => MATMUL_NBITS_SLOTS,
        ("BlockQuantizedMatMul", onnx_runtime_ir::RUNTIME_DOMAIN) => BLOCK_MATMUL_SLOTS,
        ("BlockQuantizedMultiMatMul", onnx_runtime_ir::RUNTIME_DOMAIN) => BLOCK_MULTI_MATMUL_SLOTS,
        ("BlockQuantizedSwiGLU", onnx_runtime_ir::RUNTIME_DOMAIN) => BLOCK_SWIGLU_SLOTS,
        ("BlockQuantizedShortConv", onnx_runtime_ir::RUNTIME_DOMAIN) => BLOCK_SHORTCONV_SLOTS,
        ("BlockQuantizedMoE", onnx_runtime_ir::RUNTIME_DOMAIN) => BLOCK_MOE_SLOTS,
        ("QLinearMatMul", "") => QLINEAR_MATMUL_SLOTS,
        ("RotaryEmbedding", "com.microsoft") => MSFT_ROTARY_SLOTS,
        ("RotaryEmbedding", "") => ONNX_ROTARY_SLOTS,
        ("GroupQueryAttention", "com.microsoft") => GQA_SLOTS,
        ("MultiHeadAttention", "com.microsoft") => MHA_SLOTS,
        ("Attention", "com.microsoft") => MSFT_ATTENTION_SLOTS,
        ("PackedMultiHeadAttention", "com.microsoft") => PACKED_MHA_SLOTS,
        ("QMoE", "com.microsoft") => QMOE_SLOTS,
        ("DFT", "") => DFT_SLOTS,
        ("HannWindow", "") | ("HammingWindow", "") | ("BlackmanWindow", "") => WINDOW_SLOTS,
        ("STFT", "") => STFT_SLOTS,
        (onnx_runtime_ep_api::negative_log_likelihood_loss::OP, "") => {
            onnx_runtime_ep_api::negative_log_likelihood_loss::INPUT_DTYPES
        }
        ("CumProd", "") => onnx_runtime_ir::opset26::CUM_PROD_INPUT_TYPES,
        ("NonMaxSuppression", "") => NMS_SLOTS,
        ("DsaIndexSelect", onnx_runtime_ir::RUNTIME_DOMAIN) => DSA_INDEX_SELECT_SLOTS,
        (
            onnx_runtime_ir::routed_moe::OP | onnx_runtime_ir::routed_moe::softmax_first::OP,
            onnx_runtime_ir::RUNTIME_DOMAIN,
        ) => onnx_runtime_ir::routed_moe::INPUT_DTYPES,
        (onnx_runtime_ir::quantized_grouped::OP, onnx_runtime_ir::RUNTIME_DOMAIN) => {
            onnx_runtime_ir::quantized_grouped::INPUT_DTYPES
        }
        (onnx_runtime_ir::quantized_grouped::PACKED_OP, onnx_runtime_ir::RUNTIME_DOMAIN) => {
            onnx_runtime_ir::quantized_grouped::PACKED_INPUT_DTYPES
        }
        (onnx_runtime_ir::quantized_grouped::PACKED_SWIGLU_OP, onnx_runtime_ir::RUNTIME_DOMAIN) => {
            onnx_runtime_ir::quantized_grouped::PACKED_SWIGLU_INPUT_DTYPES
        }
        (
            onnx_runtime_ir::quantized_grouped::PACKED_EXPERT_MLP_OP,
            onnx_runtime_ir::RUNTIME_DOMAIN,
        ) => onnx_runtime_ir::quantized_grouped::PACKED_EXPERT_MLP_INPUT_DTYPES,
        ("RegexFullMatch", "") | ("StringSplit", "") => TEXT_STRING_INPUT,
        ("StringConcat", "") => STRING_CONCAT_INPUTS,
        _ => &[],
    }
}

/// Per-output-slot dtype constraints for mixed-dtype ops.
///
/// Unlisted outputs use the op-wide union from [`supported_dtypes_for_op`].
/// Listed slots mirror the corresponding kernel's execute-time output checks.
pub fn output_dtype_constraints_for_op(
    op_type: &str,
    domain: &str,
) -> &'static [(usize, &'static [DataType])] {
    static DFT_OUTPUTS: &[(usize, &[DataType])] = &[(0, FLOAT_DTYPES)];
    static WINDOW_OUTPUTS: &[(usize, &[DataType])] = &[(0, ARITH_DTYPES)];
    static DSA_INDEX_SELECT_OUTPUTS: &[(usize, &[DataType])] = &[(0, I64_ONLY)];
    static REGEX_OUTPUTS: &[(usize, &[DataType])] = &[(0, &[DataType::Bool])];
    static STRING_SPLIT_OUTPUTS: &[(usize, &[DataType])] = &[(0, STRING_ONLY), (1, I64_ONLY)];
    static LINALG_CHOLESKY_OUTPUTS: &[(usize, &[DataType])] = &[(0, FLOAT_DTYPES), (1, I32_ONLY)];
    static LINALG_LU_FACTOR_OUTPUTS: &[(usize, &[DataType])] =
        &[(0, FLOAT_DTYPES), (1, I32_ONLY), (2, I32_ONLY)];
    static LINALG_LU_SOLVE_OUTPUTS: &[(usize, &[DataType])] = &[(0, FLOAT_DTYPES)];
    match (op_type, domain) {
        ("linalg_cholesky_ex", onnx_runtime_ir::linalg_ops::TORCH_ATEN_DOMAIN) => {
            LINALG_CHOLESKY_OUTPUTS
        }
        ("linalg_lu_factor_ex", onnx_runtime_ir::linalg_ops::TORCH_ATEN_DOMAIN) => {
            LINALG_LU_FACTOR_OUTPUTS
        }
        ("linalg_lu_solve", onnx_runtime_ir::linalg_ops::TORCH_ATEN_DOMAIN) => {
            LINALG_LU_SOLVE_OUTPUTS
        }
        ("DFT", "") => DFT_OUTPUTS,
        ("HannWindow", "") | ("HammingWindow", "") | ("BlackmanWindow", "") => WINDOW_OUTPUTS,
        ("DequantizePacked", "") => onnx_runtime_ir::dequantize_packed::OUTPUT_DTYPES,
        (
            onnx_runtime_ir::packed_matmul::OP | onnx_runtime_ir::packed_matmul::HALF_OP,
            onnx_runtime_ir::RUNTIME_DOMAIN,
        ) => packed_matmul::OUTPUT_DTYPES,
        ("DsaIndexSelect", onnx_runtime_ir::RUNTIME_DOMAIN) => DSA_INDEX_SELECT_OUTPUTS,
        (
            onnx_runtime_ir::routed_moe::OP | onnx_runtime_ir::routed_moe::softmax_first::OP,
            onnx_runtime_ir::RUNTIME_DOMAIN,
        ) => onnx_runtime_ir::routed_moe::OUTPUT_DTYPES,
        (
            onnx_runtime_ir::quantized_grouped::OP
            | onnx_runtime_ir::quantized_grouped::PACKED_OP
            | onnx_runtime_ir::quantized_grouped::PACKED_SWIGLU_OP
            | onnx_runtime_ir::quantized_grouped::PACKED_EXPERT_MLP_OP,
            onnx_runtime_ir::RUNTIME_DOMAIN,
        ) => onnx_runtime_ir::quantized_grouped::OUTPUT_DTYPES,
        ("RegexFullMatch", "") => REGEX_OUTPUTS,
        ("StringSplit", "") => STRING_SPLIT_OUTPUTS,
        (onnx_runtime_ep_api::negative_log_likelihood_loss::OP, "") => {
            onnx_runtime_ep_api::negative_log_likelihood_loss::OUTPUT_DTYPES
        }
        _ => &[],
    }
}

/// Determine the supported dtypes for a given (op_type, domain) based on the
/// actual kernel dispatch implementation. Fail closed: unknown ops get f32 only.
pub fn supported_dtypes_for_op(op_type: &str, domain: &str) -> &'static [DataType] {
    // Byte-mover ops: dtype-agnostic (just copy bytes, no arithmetic).
    match (op_type, domain) {
        ("Transpose", "") => onnx_runtime_ir::transpose::DTYPES,
        ("Identity", "")
        | ("Reshape", "")
        | ("Flatten", "")
        | ("Squeeze", "")
        | ("Unsqueeze", "")
        | ("Expand", "")
        | ("Concat", "")
        | ("Slice", "")
        | ("Split", "")
        | ("Gather", "")
        | ("GatherElements", "")
        | ("GatherND", "")
        | ("ScatterElements", "")
        | ("ScatterND", "")
        | ("Shape", "")
        | ("Size", "")
        | ("Pad", "")
        | ("ConstantOfShape", "")
        | ("Constant", "")
        | ("Tile", "")
        | ("Compress", "")
        | ("Trilu", "")
        | ("OneHot", "")
        | ("Dropout", "")
        | ("Unique", "") => ALL_DTYPES,

        ("ReverseSequence", "") => onnx_runtime_ep_api::reverse_sequence::DTYPES,
        ("StringConcat", "") => STRING_ONLY,
        ("RegexFullMatch", "") => STRING_BOOL_DTYPES,
        ("StringSplit", "") => STRING_I64_DTYPES,

        // Arithmetic ops (dispatch_arith!): f32, f16, bf16, f64, int types.
        ("Add", "")
        | ("Sub", "")
        | ("Mul", "")
        | ("Div", "")
        | ("Mod", "")
        | ("Pow", "")
        | ("Min", "")
        | ("Max", "")
        | ("Sum", "")
        | ("Mean", "") => ARITH_DTYPES,

        // TensorScatter moves bytes rather than computing, but it is dispatched
        // through `dispatch_arith!`, so it claims exactly that set instead of
        // `ALL_DTYPES`. The claim has to be honest in both directions: the
        // plugin dtype filter requires *every* input and output dtype to be in
        // this set, and `write_indices` is Int64 — which ARITH_DTYPES covers, so
        // a real KV-cache node with an f16 cache and Int64 indices passes.
        ("TensorScatter", "") => ARITH_DTYPES,

        // MatMul/Gemm support f64 as well as the three native compute dtypes.
        ("MatMul", "") | ("Gemm", "") => FLOAT_DTYPES,

        // Static union across Einsum-12 and Einsum-28. The provider performs
        // the required opset-aware BFloat16 gate before claiming the node.
        ("Einsum", "") => EINSUM_DTYPES,
        ("Pack", "") => &[DataType::Uint8],
        ("Unpack", "") => onnx_runtime_ir::packed_routed::WORD_DTYPES,
        ("GroupedMatMul", "") => onnx_runtime_ir::standard_math::DTYPES,
        (onnx_runtime_ep_api::negative_log_likelihood_loss::OP, "") => {
            onnx_runtime_ep_api::negative_log_likelihood_loss::EDGE_DTYPES
        }
        (name, "")
            if onnx_runtime_ir::standard_math::OPS
                .iter()
                .any(|&(op, _)| op == name) =>
        {
            onnx_runtime_ir::standard_math::DTYPES
        }

        ("Abs", "") | ("Sign", "") => ARITH_DTYPES,
        ("Neg", "") => SIGNED_ARITH_DTYPES,

        // Float-only ops (dispatch_float! or explicit float handling).
        ("Sqrt", "")
        | ("Erf", "")
        | ("Tanh", "")
        | ("Exp", "")
        | ("Log", "")
        | ("Sigmoid", "")
        | ("Softplus", "")
        | ("Softsign", "")
        | ("Reciprocal", "")
        | ("Sin", "")
        | ("Cos", "")
        | ("Tan", "")
        | ("Acos", "")
        | ("Acosh", "")
        | ("Asin", "")
        | ("Asinh", "")
        | ("Atan", "")
        | ("Atanh", "")
        | ("Cosh", "")
        | ("Sinh", "")
        | ("Floor", "")
        | ("Ceil", "")
        | ("Round", "")
        | ("Relu", "")
        | ("Elu", "")
        | ("LeakyRelu", "")
        | ("HardSigmoid", "")
        | ("Selu", "")
        | ("ThresholdedRelu", "")
        | ("Celu", "")
        | ("Mish", "") => FLOAT_DTYPES,

        // Softmax, LogSoftmax, ReduceMean, LayerNorm, etc.: float-only.
        ("Softmax", "")
        | ("LogSoftmax", "")
        | ("ReduceMean", "")
        | ("ReduceSum", "")
        | ("ReduceMax", "")
        | ("ReduceMin", "")
        | ("ReduceProd", "")
        | ("ReduceSumSquare", "")
        | ("ReduceL1", "")
        | ("ReduceL2", "")
        | ("ReduceLogSum", "")
        | ("ReduceLogSumExp", "")
        | ("LayerNormalization", "")
        | ("Gelu", "")
        | ("RMSNormalization", "")
        | ("RotaryEmbedding", "")
        | ("Swish", "")
        | ("Attention", "")
        | ("LpNormalization", "")
        | ("Hardmax", "") => FLOAT_DTYPES,

        // Cast/CastLike handle all types.
        ("Cast", "") | ("CastLike", "") => ALL_DTYPES,

        // Clip, ArgMax, ArgMin, TopK: arithmetic types.
        ("Clip", "") | ("ArgMax", "") | ("ArgMin", "") | ("TopK", "") => ARITH_DTYPES,

        // Logical: bool/int inputs.
        ("And", "") | ("Or", "") | ("Xor", "") | ("Not", "") => &[DataType::Bool],
        ("Equal", "")
        | ("Greater", "")
        | ("GreaterOrEqual", "")
        | ("Less", "")
        | ("LessOrEqual", "") => ARITH_DTYPES,

        // Where: all types (condition is bool, data can be anything).
        ("Where", "") => ALL_DTYPES,

        // NonZero: all types.
        ("NonZero", "") => ALL_DTYPES,
        ("NonMaxSuppression", "") => NMS_DTYPES,

        // Bitwise: integer types.
        ("BitShift", "")
        | ("BitwiseAnd", "")
        | ("BitwiseOr", "")
        | ("BitwiseXor", "")
        | ("BitwiseNot", "") => &[
            DataType::Uint8,
            DataType::Uint16,
            DataType::Uint32,
            DataType::Uint64,
            DataType::Int8,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
        ],

        // IsInf, IsNaN: float inputs.
        ("IsInf", "") | ("IsNaN", "") => FLOAT_DTYPES,
        ("EyeLike", "") => onnx_runtime_ir::eye_like::DTYPES,
        ("Det", "") => onnx_runtime_ep_api::det::DTYPES,
        ("CDist" | "Inverse", "com.microsoft") => &[DataType::Float64],
        (
            "linalg_inv" | "linalg_solve_triangular" | "linalg_qr" | "linalg_svd" | "linalg_eigh",
            onnx_runtime_ir::linalg_ops::TORCH_ATEN_DOMAIN,
        ) => FLOAT_DTYPES,
        (
            "linalg_cholesky_ex" | "linalg_lu_factor_ex" | "linalg_lu_solve",
            onnx_runtime_ir::linalg_ops::TORCH_ATEN_DOMAIN,
        ) => &[
            DataType::Float32,
            DataType::Float64,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Int32,
        ],

        // Quantization: specific types but advertise broad.
        ("DequantizePacked", "") => onnx_runtime_ir::dequantize_packed::DTYPES,
        (onnx_runtime_ir::packed_matmul::OP, onnx_runtime_ir::RUNTIME_DOMAIN) => &[
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Uint8,
        ],
        (onnx_runtime_ir::packed_matmul::HALF_OP, onnx_runtime_ir::RUNTIME_DOMAIN) => {
            &[DataType::Float32, DataType::Float16, DataType::BFloat16]
        }
        (
            onnx_runtime_ir::quantized_grouped::PACKED_OP
            | onnx_runtime_ir::quantized_grouped::PACKED_SWIGLU_OP
            | onnx_runtime_ir::quantized_grouped::PACKED_EXPERT_MLP_OP,
            onnx_runtime_ir::RUNTIME_DOMAIN,
        ) => &[
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Uint8,
            DataType::Int32,
            DataType::Int64,
        ],
        ("DequantizeLinear", "") => &[
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Int4,
            DataType::Uint4,
            DataType::Int8,
            DataType::Uint8,
            DataType::Int32,
        ],
        ("QuantizeLinear", "") | ("DynamicQuantizeLinear", "") | ("QLinearMatMul", "") => {
            ARITH_DTYPES
        }

        // Sequence/range ops.
        ("Range", "") => &[
            DataType::Float32,
            DataType::Float64,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Int16,
            DataType::Int32,
            DataType::Int64,
        ],
        ("CumSum", "") => ARITH_DTYPES,
        ("RNN", "") | ("GRU", "") | ("LSTM", "") => onnx_runtime_ep_api::rnn::DTYPES,
        ("CumProd", "") => CUM_PROD_TYPES,
        ("BitCast", "") => BIT_CAST_TYPES,

        // Window functions: size input is int32/int64 (slot 0), output is any
        // numeric dtype (ARITH_DTYPES) per ONNX schema and dispatch_arith!.
        ("HannWindow", "") | ("HammingWindow", "") | ("BlackmanWindow", "") => ARITH_DTYPES,
        ("DFT", "") => DFT_DTYPES,
        ("STFT", "") => STFT_DTYPES,

        // com.microsoft contrib ops.
        ("LayerNormalization", "com.microsoft")
        | ("FusedMatMulBias", "com.microsoft")
        | ("FusedGemm", "com.microsoft")
        | ("FusedAttention", "com.microsoft")
        | ("GroupQueryAttention", "com.microsoft")
        | ("MultiHeadAttention", "com.microsoft")
        | ("Attention", "com.microsoft")
        | ("Gelu", "com.microsoft")
        | ("BiasGelu", "com.microsoft")
        | ("FastGelu", "com.microsoft")
        | ("QuickGelu", "com.microsoft")
        | ("Silu", "com.microsoft")
        | ("SkipLayerNormalization", "com.microsoft")
        | ("SimplifiedLayerNormalization", "com.microsoft")
        | ("SkipSimplifiedLayerNormalization", "com.microsoft")
        | ("RotaryEmbedding", "com.microsoft")
        | ("CausalConvWithState", "com.microsoft")
        | ("LinearAttention", "com.microsoft")
        | ("GatherBlockQuantized", "com.microsoft") => FLOAT_DTYPES,

        ("SimplifiedLayerNormalization", "") => FLOAT_DTYPES,
        ("LinearAttention", "") | ("CausalConvWithState", "") => FLOAT_COMPUTE_DTYPES,

        ("MatMulNBits", "com.microsoft") => MATMUL_NBITS_DTYPES,
        // `moe.rs` widens f16/bf16 to f32, computes, and narrows on the way
        // out, so advertising f32 alone declined every realistic MoE node --
        // production mixtures are exported in half precision. `QMoE` is f32 in
        // and out with the experts carried as packed uint8, whose slots are
        // listed in `input_dtype_constraints_for_op`.
        ("MoE", "com.microsoft") => FLOAT_COMPUTE_DTYPES,
        ("QMoE", "com.microsoft") => F32_ONLY,

        ("DsaIndexSelect", onnx_runtime_ir::RUNTIME_DOMAIN) => DSA_INDEX_SELECT_DTYPES,
        (onnx_runtime_ir::storage_attention::OP, onnx_runtime_ir::RUNTIME_DOMAIN) => {
            onnx_runtime_ir::storage_attention::DTYPES
        }

        // Remaining pkg.nxrt._private custom ops: f32-only (fail closed).
        (_, onnx_runtime_ir::RUNTIME_DOMAIN) => F32_ONLY,

        // CNN ops (feature-gated). `Conv` computes through MLAS in f32 and
        // rejects f64 in `ConvKernel::execute`, so it must not advertise it.
        ("Conv", "") => onnx_runtime_ir::conv::DTYPES,
        ("DeformConv", "") => onnx_runtime_ir::deform_conv::DTYPES,
        ("MaxRoiPool", "") => onnx_runtime_ir::max_roi_pool::DTYPES,
        ("RoiAlign", "") => onnx_runtime_ir::roi_align::DTYPES,

        // The rest of the CNN family dispatches through `dispatch_float!` and
        // does handle f64.
        ("ConvTranspose", "")
        | ("AveragePool", "")
        | ("MaxPool", "")
        | ("MaxUnpool", "")
        | ("GlobalAveragePool", "")
        | ("GlobalMaxPool", "")
        | ("LpPool", "")
        | ("GlobalLpPool", "")
        | ("Resize", "")
        | ("GridSample", "")
        | ("AffineGrid", "")
        | ("Col2Im", "")
        | ("CenterCropPad", "")
        | ("SpaceToDepth", "")
        | ("BatchNormalization", "")
        | ("InstanceNormalization", "")
        | ("GroupNormalization", "")
        | ("PRelu", "") => FLOAT_DTYPES,
        ("MeanVarianceNormalization", "") => {
            onnx_runtime_ep_api::mean_variance_normalization::DTYPES
        }

        // NCHWC domain ops: f32-only.

        // Fail closed: unknown op → f32 only.
        _ => F32_ONLY,
    }
}

pub mod activations;
pub mod add;
pub(crate) mod affine_bank;
pub mod attention;
pub mod bit_cast;
mod bit_packing;
pub mod bitshift;
pub mod bitwise;
pub mod block_dequant;
pub mod block_quantized_fused;
pub mod block_quantized_matmul;
pub mod block_quantized_moe;
pub mod cast;
pub mod causal_conv;
pub mod compress;
pub mod compressed_sparse_attention;
pub mod concat;
pub mod constant;
pub mod constant_of_shape;
pub mod contrib_fused;
pub mod dense_elementwise;
mod det;
pub mod dft;
pub mod dropout;
pub mod dsa_index_select;
pub mod einsum;
pub mod elementwise;
pub mod expand;
pub mod eye_like;
pub(crate) mod flops;
pub mod fused_attention;
pub mod fused_gemm;
pub mod fused_matmul_bias;
pub mod gather;
pub mod gather_block_quantized;
pub mod gelu;
pub mod gemm;
pub mod group_query_attention;
mod half_gemm;
mod packed_bank;
mod random;
pub(crate) mod routed_moe;
// The GEMV is an F16C/AVX2 kernel with no portable body: off x86 the decode
// path is unchanged, so the module is not compiled at all rather than left as
// dead code.
mod dequantize_packed;
mod dequantize_packed_gather;
mod expert_shapes;
mod ggml_im2col_back;
mod ggml_normalization;
mod ggml_packed_add;
mod ggml_reduction;
mod ggml_selection;
mod ggml_unary;
mod ggml_upscale;
pub mod governed_weight_cache;
mod grouped_matmul;
#[cfg(any(target_arch = "x86", target_arch = "x86_64", target_arch = "aarch64"))]
mod half_gemv;
pub mod hardmax;
mod host_rows;
pub mod identity;
pub mod index_share;
pub mod indexing;
pub(crate) mod int4_nibble;
pub mod is_inf;
pub mod is_nan;
pub mod layernorm;
mod linalg_ops;
pub mod linear_attention;
pub mod log_softmax;
pub mod logical;
pub mod lp_normalization;
pub mod matmul;
pub mod matmul_nbits;
mod matrix_ops;
pub mod moe;
pub mod movement_ops;
pub mod msft_attention;
pub mod multi_head_attention;
mod negative_log_likelihood_loss;

mod packed_matmul;
pub mod packed_multi_head_attention;
pub mod packed_varlen_attention;
pub mod pad;
pub mod planar_block_quant;
pub(crate) mod qgemm_native;
pub mod qlinear_matmul;
pub mod qmoe;
pub mod quantization;
pub mod reduce;
pub mod reduce_ops;
pub mod relu;
pub mod reshape;
mod reverse_sequence;
pub mod rmsnorm;
mod rnn;
pub mod rotary_embedding;
pub mod sdpa;
pub mod selection;
pub mod sequence;
pub mod shape;
pub mod simd_activations;
pub mod simd_normalize;
pub mod simd_quant;
pub mod simd_sumsq;
pub mod skip_simplified_layernorm;
pub mod slice;
pub mod softmax;
mod softmax_geometry;
pub mod sparse_kv_gather;
pub mod split;
pub mod stft;
pub mod tensor_scatter;
pub mod text;
pub mod transpose;
mod typed_workspace;
pub mod unary_math;
pub mod unique;
pub mod unsqueeze;
pub mod varlen_attention;
pub mod weight_transpose;
pub mod where_op;
pub mod window;

macro_rules! operator_group_modules {
    ($feature:literal; $($module:ident),+ $(,)?) => {
        $(
            #[cfg(feature = $feature)]
            pub mod $module;
        )+
    };
}

operator_group_modules!(
    "ops-cnn";
    affine_grid,
    batch_normalization,
    center_crop_pad,
    col2im,
    conv_transpose,
    deform_conv,
    grid_sample,
    max_roi_pool,
    max_unpool,
    mean_variance_normalization,
    norm_ops,
    pooling,
    resize,
    roi_align,
    space_depth,
);

#[cfg(feature = "ops-cnn")]
#[path = "conv_ref.rs"]
pub mod conv;
#[cfg(feature = "ops-cnn")]
mod conv_rank;

/// The set of ops the CPU EP implements for the Phase-1 BERT-on-CPU milestone.
pub const PHASE1_OPS: &[&str] = &[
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
    "Add",
    "Relu",
    "Reshape",
    "Transpose",
    "Gather",
    "LayerNormalization",
    // Elementwise binary (numpy broadcasting).
    "Sub",
    "Mul",
    "Div",
    "Mod",
    "Pow",
    "Min",
    "Max",
    "Sum",
    "Mean",
    // Elementwise unary.
    "Sqrt",
    "Erf",
    "Tanh",
    "Cast",
    "CastLike",
    // Additional elementwise unary math (unary_math.rs).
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
    "Sigmoid",
    "Softplus",
    "Softsign",
    "Acos",
    "Acosh",
    "Asin",
    "Asinh",
    "Atan",
    "Atanh",
    "Cosh",
    "Sinh",
    "Tan",
    "Elu",
    "LeakyRelu",
    "HardSigmoid",
    "Celu",
    "Mish",
    // Logical / selection.
    "And",
    "Or",
    "Xor",
    "Not",
    "BitShift",
    "Equal",
    "Greater",
    "GreaterOrEqual",
    "Less",
    "LessOrEqual",
    "Where",
    // Reduction / normalization.
    "ReduceMean",
    "ReduceSum",
    "ReduceMax",
    "ReduceMin",
    "ReduceProd",
    "ReduceSumSquare",
    "ReduceL1",
    "ReduceL2",
    "ReduceLogSum",
    "ReduceLogSumExp",
    "Softmax",
    "LogSoftmax",
    // Shape / data movement.
    "Shape",
    "Unsqueeze",
    "Expand",
    "Slice",
    "Constant",
    "Identity",
    "Concat",
    "Flatten",
    "Squeeze",
    "Split",
    "Unique",
    "Pad",
    "ConstantOfShape",
    "RandomNormal",
    "RandomNormalLike",
    "RandomUniform",
    "RandomUniformLike",
    "Size",
    "Trilu",
    "GatherElements",
    "GatherND",
    "ScatterElements",
    "ScatterND",
    "OneHot",
    "Compress",
    "Tile",
    "Range",
    "RNN",
    "GRU",
    "LSTM",
    "CumSum",
    "Clip",
    "ArgMax",
    "ArgMin",
    "TopK",
    "NonZero",
    "NonMaxSuppression",
    "Det",
    // GEMM.
    "Gemm",
    "QuantizeLinear",
    "DequantizeLinear",
    "DynamicQuantizeLinear",
    "QLinearMatMul",
    "Dropout",
];

/// Whether `op_type` is one of the Phase-1 ops the CPU EP can run.
pub fn is_phase1_op(op_type: &str) -> bool {
    PHASE1_OPS.contains(&op_type)
}

macro_rules! register_operator_group {
    ($function:ident, $feature:literal, |$registry:ident, $backend:ident| $body:block) => {
        #[cfg(feature = $feature)]
        fn $function($registry: &mut OpRegistry, $backend: crate::CpuBackend) $body

        #[cfg(not(feature = $feature))]
        fn $function(_: &mut OpRegistry, _: crate::CpuBackend) {}
    };
}

register_operator_group!(register_cnn_ops, "ops-cnn", |registry, backend| {
    registry.register(
        OpKey::new("GridSample", "", 16),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(grid_sample::GridSampleFactory { since_version: 16 }),
    );
    registry.register(
        OpKey::new("GridSample", "", 20),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(grid_sample::GridSampleFactory { since_version: 20 }),
    );
    for version in onnx_runtime_ir::roi_align::VERSIONS {
        registry.register(
            OpKey::new("RoiAlign", "", version),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(roi_align::Factory(version)),
        );
    }
    registry.register(
        OpKey::new("Resize", "", 10),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(resize::ResizeFactory { since_version: 10 }),
    );
    registry.register(
        OpKey::new("Resize", "", 11),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(resize::ResizeFactory { since_version: 11 }),
    );
    registry.register(
        OpKey::new("AffineGrid", "", 20),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(affine_grid::AffineGridFactory),
    );
    for version in [9, 11, 22] {
        registry.register(
            OpKey::new("MaxUnpool", "", version),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(max_unpool::MaxUnpoolFactory(version)),
        );
    }
    registry.register(
        OpKey::new("Col2Im", "", 18),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(col2im::Col2ImFactory),
    );
    registry.register(
        OpKey::new("ConvTranspose", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(conv_transpose::ConvTransposeFactory),
    );
    for version in [19, 22] {
        registry.register(
            OpKey::new("DeformConv", "", version),
            onnx_runtime_ep_api::WorkspacePlanning::Metadata,
            Box::new(deform_conv::Factory(version, backend)),
        );
    }
    for version in [1, 22] {
        registry.register(
            OpKey::new("MaxRoiPool", "", version),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(max_roi_pool::Factory(version)),
        );
    }
    registry.register_through(
        OpKey::new("Conv", "", 1),
        onnx_runtime_ir::conv::SCHEMA_BF16_SINCE_OPSET - 1,
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(conv::ConvFactory::new(backend)),
    );
    registry.register(
        OpKey::new("Conv", "", onnx_runtime_ir::conv::SCHEMA_BF16_SINCE_OPSET),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(conv::ConvFactory::new(backend)),
    );
    registry.register(
        OpKey::new("CenterCropPad", "", 18),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(center_crop_pad::CenterCropPadFactory),
    );
    for version in [1, 7, 10, 11, 19, 22] {
        registry.register(
            OpKey::new("AveragePool", "", version),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(pooling::AveragePoolFactory),
        );
    }
    for version in [1, 8, 10, 11, 12, 22] {
        registry.register(
            OpKey::new("MaxPool", "", version),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(pooling::MaxPoolFactory),
        );
    }
    registry.register(
        OpKey::new("GlobalAveragePool", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(pooling::GlobalAveragePoolFactory),
    );
    registry.register(
        OpKey::new("GlobalMaxPool", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(pooling::GlobalMaxPoolFactory),
    );
    registry.register(
        OpKey::new("LpPool", "", 18),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(pooling::LpPoolFactory),
    );
    registry.register(
        OpKey::new("GlobalLpPool", "", 2),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(pooling::GlobalLpPoolFactory),
    );
    registry.register(
        OpKey::new(
            onnx_runtime_ir::ai_ggml::POOL_2D_BACK,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(pooling::Pool2dBackFactory),
    );
    registry.register(
        OpKey::new("SpaceToDepth", "", 13),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(space_depth::LegacySpaceToDepthFactory),
    );
    // BatchNormalization inference semantics are stable since opset 7, when
    // the legacy `is_test` attribute was removed.
    registry.register(
        OpKey::new("BatchNormalization", "", 7),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(batch_normalization::BatchNormalizationFactory),
    );
    registry.register(
        OpKey::new("InstanceNormalization", "", 6),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(norm_ops::InstanceNormFactory),
    );
    registry.register(
        OpKey::new("MeanVarianceNormalization", "", 29),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(mean_variance_normalization::MeanVarianceNormalizationFactory),
    );
    registry.register(
        OpKey::new("GroupNormalization", "", 18),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(norm_ops::GroupNormFactory { since_version: 18 }),
    );
    registry.register(
        OpKey::new("GroupNormalization", "", 21),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(norm_ops::GroupNormFactory { since_version: 21 }),
    );
    registry.register(
        OpKey::new("PRelu", "", 16),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(norm_ops::PReluFactory),
    );
});

/// Build an [`OpRegistry`] populated with every Phase-1 CPU kernel factory.
///
/// The provider consults this to instantiate kernels, and Track D (session) can
/// reuse the same registry for its own placement/lookup. All ops are registered
/// under the default domain (`""`) at `since_version` 1; the registry's
/// `lookup` picks the highest applicable version, so future opset-specialized
/// kernels can be added alongside these.
pub fn build_cpu_registry() -> onnx_runtime_ep_api::Result<OpRegistry> {
    Ok(build_cpu_registry_with_resources(
        crate::CpuMemoryResources::default(),
        true,
        crate::CpuBackend::from_env()?,
    ))
}

/// Build the CPU registry AND return its plugin-visible registrations for
/// kernel-registry type-constraint advertisement. Native-only revisions remain
/// dispatchable without changing the shipped ORT plugin contract.
pub fn build_cpu_registry_with_descriptors()
-> onnx_runtime_ep_api::Result<(OpRegistry, Vec<CpuOpDescriptor>)> {
    Ok(build_cpu_registry_with_descriptors_and_backend(
        crate::CpuBackend::from_env()?,
    ))
}

/// Describe a registry using an already resolved backend, without reading settings.
pub fn build_cpu_registry_with_descriptors_and_backend(
    backend: crate::CpuBackend,
) -> (OpRegistry, Vec<CpuOpDescriptor>) {
    let reg =
        build_cpu_registry_with_resources(crate::CpuMemoryResources::default(), false, backend);
    let descriptors = descriptors_from_registry(&reg);
    (reg, descriptors)
}

/// Derive one [`CpuOpDescriptor`] per plugin-visible entry in `reg`.
///
/// Reads the registry itself rather than a list accumulated during
/// registration. Those two had drifted: `register_cnn_ops` takes `&mut
/// OpRegistry` and so writes past the recording wrapper, which left 18 ops --
/// `PRelu`, `BatchNormalization`, `InstanceNormalization`,
/// `GroupNormalization`, `Conv`, and the pooling and resize family -- present
/// in the registry but absent from the descriptors.
///
/// That gap was not cosmetic. The plugin turns these descriptors into the
/// `KernelRegistryEntry` list, and `node_passes_dtype_filter` fails closed on
/// an op with no entry, so every one of those 18 was claimed by `supports_op`
/// and then dropped at capability time -- handing it to ORT's CPU EP, which is
/// exactly what this EP must never do. Deriving from [`OpRegistry::plugin_keys`]
/// keeps ordinary registrations aligned while allowing explicit native-only
/// revisions whose storage ABI the shipped plugin must not advertise.
fn descriptors_from_registry(reg: &OpRegistry) -> Vec<CpuOpDescriptor> {
    let mut descriptors: Vec<CpuOpDescriptor> = reg
        .plugin_keys()
        // These ROI kernels are supported only in standalone nxrt.
        .filter(|key| {
            !(key.domain.is_empty() && matches!(key.op_type.as_str(), "RoiAlign" | "MaxRoiPool"))
        })
        .map(|key| {
            let supports_raw_tensor_abi = input_dtype_constraints_for_op(&key.op_type, &key.domain)
                .iter()
                .chain(output_dtype_constraints_for_op(&key.op_type, &key.domain))
                .all(|(_, dtypes)| {
                    dtypes
                        .iter()
                        .any(|dtype| !matches!(dtype, DataType::String | DataType::Undefined))
                });
            let supported_dtypes = if key.op_type == "BitShift" && key.domain.is_empty() {
                onnx_runtime_ep_api::bitshift::ORT_DTYPES
            } else if key.op_type == "Conv"
                && key.domain.is_empty()
                && key.since_version < onnx_runtime_ir::conv::SCHEMA_BF16_SINCE_OPSET
            {
                onnx_runtime_ir::conv::SCHEMA_PRE_BF16_DTYPES
            } else {
                supported_dtypes_for_op(&key.op_type, &key.domain)
            };
            CpuOpDescriptor {
                op_type: key.op_type.clone(),
                domain: key.domain.clone(),
                since_version: key.since_version,
                end_version: reg.explicit_end_version(key),
                supported_dtypes,
                supports_raw_tensor_abi,
            }
        })
        .collect();
    // `OpRegistry` iterates a hash map, so fix an order: callers leak these
    // into a `'static` slice ORT reads, and an unstable order makes any
    // downstream diff or snapshot test flap.
    descriptors.sort_by(|a, b| {
        (&a.domain, &a.op_type, a.since_version).cmp(&(&b.domain, &b.op_type, b.since_version))
    });
    descriptors
}

/// Build all factories against one immutable set of session memory resources.
pub(crate) fn build_cpu_registry_with_resources(
    resources: crate::CpuMemoryResources,
    standalone: bool,
    backend: crate::CpuBackend,
) -> OpRegistry {
    let host_cache = resources.expert_cache().clone();
    let derived_weights = resources.weight_memory().clone();
    let dense_weight_cache_bytes = resources.weight_cache_limits().dense_bytes;
    let mut rec = OpRegistry::new();
    rec.register(
        OpKey::new(
            onnx_runtime_ir::routed_moe::softmax_first::OP,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(routed_moe::softmax_first::Factory),
    );
    rec.register(
        OpKey::new(
            onnx_runtime_ir::routed_moe::OP,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(routed_moe::Factory),
    );
    rec.register(
        OpKey::new(
            onnx_runtime_ir::quantized_grouped::OP,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(grouped_matmul::AffineFactory),
    );
    onnx_runtime_ep_nxrt_ops::ops::register_private_op(
        &mut rec,
        onnx_runtime_ep_nxrt_ops::ops::PrivateOp::PackedMatMul,
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(packed_matmul::Factory),
    );
    onnx_runtime_ep_nxrt_ops::ops::register_private_op(
        &mut rec,
        onnx_runtime_ep_nxrt_ops::ops::PrivateOp::HalfWeightMatMul,
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(packed_matmul::HalfFactory),
    );
    onnx_runtime_ep_nxrt_ops::ops::register_private_op(
        &mut rec,
        onnx_runtime_ep_nxrt_ops::ops::PrivateOp::PackedGroupedMatMul,
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(grouped_matmul::PackedFactory),
    );
    onnx_runtime_ep_nxrt_ops::ops::register_private_op(
        &mut rec,
        onnx_runtime_ep_nxrt_ops::ops::PrivateOp::PackedGroupedSwiGLU,
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(grouped_matmul::PackedSwiGLUFactory),
    );
    onnx_runtime_ep_nxrt_ops::ops::register_private_op(
        &mut rec,
        onnx_runtime_ep_nxrt_ops::ops::PrivateOp::PackedExpertMlp,
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(grouped_matmul::PackedExpertMlpFactory),
    );
    rec.register(
        OpKey::new(
            onnx_runtime_ir::affine_gather::OP,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(gather::AffineGatherFactory),
    );
    for name in ["Pack", "Unpack"] {
        rec.register(
            OpKey::new(name, "", 29),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(bit_packing::Factory),
        );
    }
    for name in ["CDist", "Inverse"] {
        rec.register(
            OpKey::new(name, "com.microsoft", 1),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(matrix_ops::Factory),
        );
    }
    for &name in onnx_runtime_ir::linalg_ops::OPS {
        rec.register(
            OpKey::new(name, onnx_runtime_ir::linalg_ops::TORCH_ATEN_DOMAIN, 1),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(linalg_ops::Factory),
        );
    }
    rec.register(
        OpKey::new("GroupedMatMul", "", 29),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(grouped_matmul::Factory),
    );
    for (name, since) in onnx_runtime_ir::standard_math::OPS {
        let factory: Box<dyn onnx_runtime_ep_api::KernelFactory> = match name {
            "Expm1" | "Log1p" => Box::new(unary_math::StableUnaryFactory),
            "SwiGLU" | "GeGLU" => Box::new(activations::GatedActivationFactory),
            "LogCumSumExp" => Box::new(sequence::LogCumSumExpFactory),
            _ => unreachable!("unregistered standard math family for {name}"),
        };
        rec.register(
            OpKey::new(name, "", since),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            factory,
        );
    }
    register_cnn_ops(&mut rec, backend);
    #[cfg(feature = "ops-cnn")]
    if standalone {
        for (op, version) in [
            ("DepthToSpace", 1),
            ("SpaceToDepth", 1),
            ("SpaceToDepth", 13),
        ] {
            rec.register(
                OpKey::new(op, "", version),
                onnx_runtime_ep_api::WorkspacePlanning::None,
                Box::new(space_depth::SpaceDepthFactory),
            );
        }
    }
    #[cfg(not(feature = "ops-cnn"))]
    let _ = standalone;
    rec.register(
        OpKey::new("MatMul", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(matmul::MatMulFactory::new(resources.clone(), backend)),
    );
    rec.register(
        OpKey::new("Einsum", "", 12),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(einsum::EinsumFactory::new_with_native_dtype_extensions(
            resources.clone(),
            standalone,
            backend,
        )),
    );
    rec.register(
        OpKey::new("MatMulNBits", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(matmul_nbits::MatMulNBitsFactory::new(
            resources.clone(),
            backend,
        )),
    );
    rec.register(
        OpKey::new("BlockQuantizedMatMul", onnx_runtime_ir::RUNTIME_DOMAIN, 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(block_quantized_matmul::BlockQuantizedMatMulFactory::new(
            derived_weights.clone(),
            dense_weight_cache_bytes,
            backend,
        )),
    );
    rec.register(
        OpKey::new(
            block_quantized_fused::OP_MULTI,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(
            block_quantized_fused::BlockQuantizedMultiMatMulFactory::new(derived_weights.clone()),
        ),
    );
    rec.register(
        OpKey::new(
            block_quantized_fused::OP_SWIGLU,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(block_quantized_fused::BlockQuantizedSwiGluFactory::new(
            derived_weights.clone(),
        )),
    );
    rec.register(
        OpKey::new(
            block_quantized_fused::OP_SHORTCONV,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(block_quantized_fused::BlockQuantizedShortConvFactory::new(
            derived_weights.clone(),
        )),
    );
    rec.register(
        OpKey::new("BlockQuantizedMoE", onnx_runtime_ir::RUNTIME_DOMAIN, 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(block_quantized_moe::BlockQuantizedMoEFactory::new(
            derived_weights.clone(),
            dense_weight_cache_bytes,
        )),
    );
    rec.register(
        OpKey::new("IndexShare", onnx_runtime_ir::RUNTIME_DOMAIN, 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(index_share::IndexShareFactory),
    );
    rec.register(
        OpKey::new("DsaIndexSelect", onnx_runtime_ir::RUNTIME_DOMAIN, 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(dsa_index_select::DsaIndexSelectFactory),
    );
    rec.register(
        OpKey::new("VarlenAttention", onnx_runtime_ir::RUNTIME_DOMAIN, 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(varlen_attention::VarlenAttentionFactory),
    );
    rec.register(
        OpKey::new("PackedVarlenAttention", onnx_runtime_ir::RUNTIME_DOMAIN, 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(packed_varlen_attention::PackedVarlenAttentionFactory),
    );
    rec.register(
        OpKey::new("PackedMultiHeadAttention", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(packed_multi_head_attention::PackedMultiHeadAttentionFactory),
    );
    rec.register(
        OpKey::new("SparseKvGather", onnx_runtime_ir::RUNTIME_DOMAIN, 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(sparse_kv_gather::SparseKvGatherFactory),
    );
    rec.register(
        OpKey::new(
            "CompressedSparseAttention",
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(compressed_sparse_attention::CompressedSparseAttentionFactory),
    );
    rec.register(
        OpKey::new("Add", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(add::AddFactory),
    );
    rec.register(
        OpKey::new("Relu", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(relu::ReluFactory),
    );
    rec.register(
        OpKey::new("Reshape", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(reshape::ReshapeFactory),
    );
    rec.register(
        OpKey::new("Transpose", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(transpose::TransposeFactory),
    );
    rec.register(
        OpKey::new("Gather", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(gather::GatherFactory),
    );
    rec.register(
        OpKey::new("LayerNormalization", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(layernorm::LayerNormFactory),
    );
    // The optimizer emits fused `LayerNormalization` in the private contrib
    // domain (`com.microsoft`); bind the same kernel there so dispatch resolves
    // the fused op by (domain, op_type). The default-domain registration above
    // still serves standard ONNX `LayerNormalization`.
    rec.register(
        OpKey::new("LayerNormalization", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(layernorm::LayerNormFactory),
    );
    // The optimizer's `MatMul + Add(bias)` fusion emits `FusedMatMulBias` in the
    // contrib domain; bind its kernel there so dispatch resolves the fused op by
    // (domain, op_type). It reuses the shared MatMul GEMM + broadcast-Add.
    rec.register(
        OpKey::new("FusedMatMulBias", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(fused_matmul_bias::FusedMatMulBiasFactory::new(
            resources.clone(),
            backend,
        )),
    );
    // The optimizer's `MatMul + Add(bias) + Relu` fusion emits `FusedGemm` in
    // the contrib domain; bind its kernel there so dispatch resolves the fused
    // op by (domain, op_type). It reuses the shared MatMul GEMM + broadcast-Add
    // + elementwise Relu.
    rec.register(
        OpKey::new("FusedGemm", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(fused_gemm::FusedGemmFactory::new(
            resources.clone(),
            backend,
        )),
    );
    // The optimizer's SDPA-core fusion (MatMul(QKᵀ) → scale → [+mask] → Softmax
    // → MatMul(·V)) emits `FusedAttention` in the contrib domain; bind its
    // kernel there so dispatch resolves the fused op by (domain, op_type). It
    // reuses the shared MatMul GEMM (twice), broadcast-Add (mask) and the
    // extracted last-axis softmax helper.
    rec.register(
        OpKey::new("FusedAttention", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(fused_attention::FusedAttentionFactory::new(backend)),
    );
    rec.register(
        OpKey::new("GroupQueryAttention", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(group_query_attention::GroupQueryAttentionFactory),
    );
    rec.register(
        OpKey::new("CompactGroupQueryAttention", "nxrt.internal", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(group_query_attention::CompactGqaFactory),
    );
    // `com.microsoft::MultiHeadAttention` (opset 1): scaled dot-product
    // attention with separate Q/K/V inputs (value head size may differ from the
    // query/key head size), an optional Q/K/V bias, key_padding_mask, additive
    // attention_bias, causal (`unidirectional`) masking, and an in-op KV cache
    // (`past_*` → `present_*`). f32 reference kernel matching ORT 1.26.0.
    rec.register(
        OpKey::new("MultiHeadAttention", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(multi_head_attention::MultiHeadAttentionFactory),
    );
    // `com.microsoft::Attention` (opset 1): the packed-QKV BERT/GPT attention
    // op. Takes the raw hidden state plus a merged Q/K/V projection weight and
    // bias, projects `input @ weights + bias`, splits into Q/K/V, then runs the
    // same SDPA math as MHA. Supports `mask_index` (raw/key-length forms),
    // `attention_bias`, `unidirectional` causal masking, `qkv_hidden_sizes`,
    // an explicit `scale`, and the `past`→`present` KV cache. f32 reference
    // kernel matching ORT 1.26.0; unblocks Whisper's packed-QKV encoder.
    rec.register(
        OpKey::new("Attention", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(msft_attention::MsftAttentionFactory),
    );
    // `com.microsoft::CausalConvWithState` and `com.microsoft::LinearAttention`:
    // the hybrid linear-attention (Gated DeltaNet) primitives used by Qwen3.5 /
    // Qwen3-Next. Shape-driven and gate-configurable (no model-specific dims).
    rec.register(
        OpKey::new("CausalConvWithState", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(causal_conv::CausalConvWithStateFactory),
    );
    // The factory resolves the versioned dilation attribute for the standard op.
    rec.register_through(
        OpKey::new("CausalConvWithState", "", 27),
        28,
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(causal_conv::CausalConvWithStateFactory),
    );
    rec.register(
        OpKey::new("CausalConvWithState", "", 29),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(causal_conv::CausalConvWithStateFactory),
    );
    rec.register(
        OpKey::new("LinearAttention", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(linear_attention::LinearAttentionFactory),
    );
    rec.register_through(
        OpKey::new("LinearAttention", "", 27),
        28,
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(linear_attention::LinearAttentionFactory),
    );
    if standalone {
        rec.register(
            OpKey::new("LinearAttention", "", 29),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(linear_attention::LinearAttentionFactory),
        );
    }
    // `com.microsoft::GatherBlockQuantized`: block-quantized embedding gather
    // (the Qwen3.5 `embed_tokens` table is uint8 with `bits = 8`). Shape-driven,
    // dequantizes on the fly to the graph's activation dtype.
    rec.register(
        OpKey::new("GatherBlockQuantized", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(gather_block_quantized::GatherBlockQuantizedFactory),
    );
    // Standard `ai.onnx::Attention`: the richer SDPA op with 3D/4D inputs,
    // GQA/MQA head sharing, a KV cache (`past_*`/`present_*`), causal masking,
    // softcap, and up to four outputs. Distinct from the contrib
    // `FusedAttention` above. The registry selects the newest revision at or
    // below the model opset; external KV lengths start at 24, windows at 25.
    for since_version in onnx_runtime_ir::storage_attention::SOURCE_VERSIONS {
        rec.register(
            OpKey::new("Attention", "", u64::from(since_version)),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(attention::AttentionFactory { since_version }),
        );
    }
    rec.register(
        OpKey::new(
            onnx_runtime_ir::storage_attention::OP,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(attention::StorageAttentionFactory),
    );
    // The optimizer's exact-GELU fusion emits `com.microsoft::Gelu`; bind its
    // CPU kernel in the same contrib domain (there is no standard-domain `Gelu`
    // op, so it is registered only under `com.microsoft`).
    rec.register(
        OpKey::new("Gelu", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(gelu::GeluFactory),
    );
    rec.register(
        OpKey::new("BiasGelu", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(contrib_fused::BiasGeluFactory),
    );
    rec.register(
        OpKey::new("FastGelu", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(contrib_fused::FastGeluFactory),
    );
    rec.register(
        OpKey::new("QuickGelu", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(contrib_fused::QuickGeluFactory),
    );
    rec.register(
        OpKey::new("Silu", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(activations::SiluFactory),
    );
    rec.register(
        OpKey::new("SkipLayerNormalization", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(contrib_fused::SkipLayerNormFactory),
    );
    rec.register(
        OpKey::new("SimplifiedLayerNormalization", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(contrib_fused::SimplifiedLayerNormFactory),
    );
    rec.register(
        OpKey::new("SimplifiedLayerNormalization", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(contrib_fused::SimplifiedLayerNormFactory),
    );
    rec.register(
        OpKey::new("SkipSimplifiedLayerNormalization", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(skip_simplified_layernorm::SkipSimplifiedLayerNormFactory),
    );
    rec.register(
        OpKey::new("MoE", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(moe::MoEFactory),
    );
    rec.register(
        OpKey::new("QMoE", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(qmoe::QMoEFactory::new(host_cache)),
    );
    // Standard-domain LLM/transformer primitives (ai.onnx). Registered at their
    // ONNX since_version; the registry resolves the highest since_version <=
    // model opset.
    //
    // `ai.onnx::Gelu` was added at opset 20 with the `approximate` attribute
    // ("none" = exact erf, "tanh" = tanh approximation). Distinct from the
    // com.microsoft::Gelu contrib op above.
    rec.register(
        OpKey::new("Gelu", "", 20),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(gelu::StdGeluFactory),
    );
    // `ai.onnx::RMSNormalization` added at opset 23.
    rec.register(
        OpKey::new("RMSNormalization", "", 23),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(rmsnorm::RmsNormFactory),
    );
    rec.register(
        OpKey::new("LpNormalization", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(lp_normalization::LpNormalizationFactory),
    );
    // `ai.onnx::RotaryEmbedding` added at opset 23.
    rec.register(
        OpKey::new("RotaryEmbedding", "", 23),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(rotary_embedding::RotaryEmbeddingFactory),
    );
    // `com.microsoft::RotaryEmbedding` contrib op: same rotation math, but the
    // inputs are ordered `(X, position_ids, cos_cache, sin_cache)`.
    rec.register(
        OpKey::new("RotaryEmbedding", "com.microsoft", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(rotary_embedding::RotaryEmbeddingContribFactory),
    );
    // `ai.onnx::Swish` added at opset 24: y = x·sigmoid(alpha·x).
    rec.register(
        OpKey::new("Swish", "", 24),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(activations::SwishFactory),
    );
    // Elementwise binary broadcasting ops.
    rec.register(
        OpKey::new("Sub", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::SubFactory),
    );
    rec.register(
        OpKey::new("Mul", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::MulFactory),
    );
    rec.register(
        OpKey::new("Div", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::DivFactory),
    );
    let mod_28 = onnx_runtime_ir::modulo::FLOAT_FLOOR_SINCE;
    rec.register_through(
        OpKey::new("Mod", "", 10),
        if standalone { mod_28 - 1 } else { u64::MAX },
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::ModFactory { since_version: 10 }),
    );
    if standalone {
        rec.register(
            OpKey::new("Mod", "", mod_28),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(elementwise::ModFactory {
                since_version: mod_28,
            }),
        );
    }
    rec.register(
        OpKey::new("Pow", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::PowFactory),
    );
    rec.register(
        OpKey::new("IsInf", "", 10),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(is_inf::IsInfFactory),
    );
    rec.register(
        OpKey::new("IsNaN", "", 9),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(is_nan::IsNaNFactory),
    );
    rec.register(
        OpKey::new("EyeLike", "", 9),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(eye_like::EyeLikeFactory),
    );
    rec.register(
        OpKey::new("Min", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::MinFactory),
    );
    rec.register(
        OpKey::new("Max", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::MaxFactory),
    );
    rec.register(
        OpKey::new("Sum", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::SumFactory),
    );
    rec.register(
        OpKey::new("Mean", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::MeanFactory),
    );
    // Elementwise unary ops.
    rec.register(
        OpKey::new("Sqrt", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::SqrtFactory),
    );
    rec.register(
        OpKey::new("Erf", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::ErfFactory),
    );
    rec.register(
        OpKey::new("Tanh", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(elementwise::TanhFactory),
    );
    for opset in [1, 28] {
        rec.register(
            OpKey::new("Cast", "", opset),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(cast::CastFactory { opset }),
        );
    }
    rec.register(
        OpKey::new("CastLike", "", 15),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(cast::CastLikeFactory { opset: 15 }),
    );
    for opset in [19, 24] {
        rec.register_native_only(
            OpKey::new("Cast", "", opset),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(cast::CastFactory { opset }),
        );
        rec.register_native_only(
            OpKey::new("CastLike", "", opset),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(cast::CastLikeFactory { opset }),
        );
    }
    rec.register(
        OpKey::new("BitCast", "", 26),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(bit_cast::BitCastFactory),
    );
    // Identity: dtype-agnostic passthrough (raw byte copy).
    rec.register(
        OpKey::new("Identity", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(identity::IdentityFactory),
    );
    rec.register(
        OpKey::new("ReduceMean", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(reduce::ReduceMeanFactory),
    );
    for version in onnx_runtime_ep_api::negative_log_likelihood_loss::VERSIONS {
        rec.register(
            OpKey::new(
                onnx_runtime_ep_api::negative_log_likelihood_loss::OP,
                "",
                version,
            ),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(negative_log_likelihood_loss::Factory(version)),
        );
    }
    // Softmax: legacy coerce-to-2D at opset ≤ 12, per-axis at opset ≥ 13. The
    // provider's opset-aware lookup selects the version-correct kernel.
    rec.register(
        OpKey::new("Softmax", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(softmax::SoftmaxLegacyFactory),
    );
    rec.register(
        OpKey::new("Softmax", "", 13),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(softmax::SoftmaxFactory),
    );
    // LogSoftmax shares Softmax's opset split: legacy flattened trailing axes
    // through opset 12, then one-axis normalization from opset 13.
    rec.register(
        OpKey::new("LogSoftmax", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(log_softmax::LogSoftmaxLegacyFactory),
    );
    rec.register(
        OpKey::new("LogSoftmax", "", 13),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(log_softmax::LogSoftmaxFactory),
    );
    // Shape / data movement.
    rec.register(
        OpKey::new("Shape", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(shape::ShapeFactory),
    );
    rec.register(
        OpKey::new("Unsqueeze", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unsqueeze::UnsqueezeFactory),
    );
    rec.register(
        OpKey::new("Expand", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(expand::ExpandFactory),
    );
    rec.register(
        OpKey::new("RegexFullMatch", "", 20),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(text::RegexFullMatchFactory),
    );
    rec.register(
        OpKey::new("StringConcat", "", 20),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(text::StringConcatFactory),
    );
    rec.register(
        OpKey::new("StringSplit", "", 20),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(text::StringSplitFactory),
    );
    rec.register(
        OpKey::new("Slice", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(slice::SliceFactory),
    );
    rec.register(
        OpKey::new("Split", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(split::SplitFactory),
    );
    rec.register(
        OpKey::new("Split", "", 18),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(split::SplitFactory),
    );
    rec.register(
        OpKey::new("Unique", "", 11),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unique::UniqueFactory),
    );
    for version in [13, 22] {
        rec.register(
            OpKey::new("Dropout", "", version),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(dropout::DropoutFactory { opset: version }),
        );
    }
    rec.register(
        OpKey::new("Pad", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(pad::PadFactory),
    );
    rec.register(
        OpKey::new("ConstantOfShape", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(constant_of_shape::ConstantOfShapeFactory),
    );
    for op in onnx_runtime_ep_api::random::OPS {
        for version in onnx_runtime_ep_api::random::VERSIONS {
            rec.register(
                OpKey::new(op, "", version),
                onnx_runtime_ep_api::WorkspacePlanning::None,
                Box::new(random::RandomFactory(version)),
            );
        }
    }
    rec.register(
        OpKey::new("Constant", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(constant::ConstantFactory),
    );
    // GEMM.
    rec.register(
        OpKey::new("Gemm", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(gemm::GemmFactory::new(resources.clone(), backend)),
    );
    quantization::register_linear_quantization(&mut rec, standalone);
    rec.register(
        OpKey::new("DequantizePacked", "", 29),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(dequantize_packed::Factory),
    );
    rec.register(
        OpKey::new(
            onnx_runtime_ir::dequantize_packed_gather::OP,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(dequantize_packed_gather::Factory),
    );
    rec.register(
        OpKey::new(
            onnx_runtime_ir::ai_ggml::PACKED_ADD,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(ggml_packed_add::Factory),
    );
    rec.register(
        OpKey::new(
            onnx_runtime_ir::ai_ggml::movement::PACKED_CPY,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(ggml_packed_add::CopyFactory),
    );
    rec.register(
        OpKey::new(
            onnx_runtime_ir::ai_ggml::GET_ROWS_BACK,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(ggml_reduction::GetRowsBackFactory),
    );
    rec.register(
        OpKey::new(
            onnx_runtime_ir::ai_ggml::REPEAT_BACK,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(ggml_reduction::RepeatBackFactory),
    );
    rec.register(
        OpKey::new(
            onnx_runtime_ir::ai_ggml::IM2COL_BACK,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(ggml_im2col_back::Factory),
    );
    for op in onnx_runtime_ir::ai_ggml::reduction::Reduction::ALL {
        rec.register(
            OpKey::new(op.name(), onnx_runtime_ir::RUNTIME_DOMAIN, 1),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(ggml_reduction::Factory),
        );
    }
    for op in [
        onnx_runtime_ir::ai_ggml::selection::TOP_K,
        onnx_runtime_ir::ai_ggml::selection::ARG_SORT,
    ] {
        rec.register(
            OpKey::new(op, onnx_runtime_ir::RUNTIME_DOMAIN, 1),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(ggml_selection::Factory),
        );
    }
    rec.register(
        OpKey::new(
            onnx_runtime_ir::ai_ggml::geometry::UPSCALE,
            onnx_runtime_ir::RUNTIME_DOMAIN,
            1,
        ),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(ggml_upscale::Factory),
    );
    for kind in onnx_runtime_ir::ai_ggml::normalization::Kind::ALL {
        rec.register(
            OpKey::new(kind.name(), onnx_runtime_ir::RUNTIME_DOMAIN, 1),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(ggml_normalization::Factory),
        );
    }
    for &kind in onnx_runtime_ir::ai_ggml::unary::Kind::ALL {
        if !kind.direct() {
            rec.register(
                OpKey::new(kind.name(), onnx_runtime_ir::RUNTIME_DOMAIN, 1),
                onnx_runtime_ep_api::WorkspacePlanning::None,
                Box::new(ggml_unary::Factory),
            );
        }
    }
    rec.register(
        OpKey::new("DynamicQuantizeLinear", "", 11),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(quantization::DynamicQuantizeLinearFactory),
    );
    rec.register(
        OpKey::new("QLinearMatMul", "", 10),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(
            qlinear_matmul::QLinearMatMulFactory::new().with_scale_support(
                onnx_runtime_ir::qlinear_matmul::ScaleSupport::for_standalone(standalone),
            ),
        ),
    );
    if standalone {
        let version = onnx_runtime_ir::qlinear_matmul::HALF_SCALE_SINCE_VERSION;
        rec.register(
            OpKey::new("QLinearMatMul", "", version),
            onnx_runtime_ep_api::WorkspacePlanning::Metadata,
            Box::new(
                qlinear_matmul::QLinearMatMulFactory::new().with_scale_support(
                    onnx_runtime_ir::qlinear_matmul::ScaleSupport::FloatAndHalf,
                ),
            ),
        );
    }
    // --- Additional ep-cpu op coverage (op-coverage wave) ---------------------
    // Elementwise unary math (f32). Additive, default-domain-only registrations.
    rec.register(
        OpKey::new("Abs", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::AbsFactory),
    );
    rec.register(
        OpKey::new("Neg", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::NegFactory),
    );
    rec.register(
        OpKey::new("Reciprocal", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::ReciprocalFactory),
    );
    rec.register(
        OpKey::new("Exp", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::ExpFactory),
    );
    rec.register(
        OpKey::new("Log", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::LogFactory),
    );
    rec.register(
        OpKey::new("Sign", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::SignFactory),
    );
    rec.register(
        OpKey::new("Floor", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::FloorFactory),
    );
    rec.register(
        OpKey::new("Ceil", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::CeilFactory),
    );
    rec.register(
        OpKey::new("Round", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::RoundFactory),
    );
    rec.register(
        OpKey::new("Sin", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::SinFactory),
    );
    rec.register(
        OpKey::new("Cos", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::CosFactory),
    );
    rec.register(
        OpKey::new("Sigmoid", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::SigmoidFactory),
    );
    rec.register(
        OpKey::new("Softplus", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::SoftplusFactory),
    );
    rec.register(
        OpKey::new("Softsign", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::SoftsignFactory),
    );
    rec.register(
        OpKey::new("Acos", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::AcosFactory),
    );
    rec.register(
        OpKey::new("Acosh", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::AcoshFactory),
    );
    rec.register(
        OpKey::new("Asin", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::AsinFactory),
    );
    rec.register(
        OpKey::new("Asinh", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::AsinhFactory),
    );
    rec.register(
        OpKey::new("Atan", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::AtanFactory),
    );
    rec.register(
        OpKey::new("Atanh", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::AtanhFactory),
    );
    rec.register(
        OpKey::new("Cosh", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::CoshFactory),
    );
    rec.register(
        OpKey::new("Sinh", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::SinhFactory),
    );
    rec.register(
        OpKey::new("Tan", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(unary_math::TanFactory),
    );
    rec.register(
        OpKey::new("Elu", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(activations::EluFactory),
    );
    // Celu is opset 12, Mish opset 18 -- registering at their introducing
    // opset keeps older models routing to whatever handled them before.
    let celu12 = OpKey::new("Celu", "", 12);
    let legacy = Box::new(activations::CeluFactory {
        require_same_dtype: standalone,
    });
    if standalone {
        rec.register_through(
            celu12,
            27,
            onnx_runtime_ep_api::WorkspacePlanning::None,
            legacy,
        );
        rec.register(
            OpKey::new("Celu", "", 28),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(activations::Celu28Factory),
        );
    } else {
        rec.register(celu12, onnx_runtime_ep_api::WorkspacePlanning::None, legacy);
    }
    rec.register(
        OpKey::new("Mish", "", 18),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(activations::MishFactory),
    );
    rec.register(
        OpKey::new("LeakyRelu", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(activations::LeakyReluFactory),
    );
    rec.register(
        OpKey::new("HardSigmoid", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(activations::HardSigmoidFactory),
    );
    rec.register(
        OpKey::new("Selu", "", 6),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(activations::SeluFactory),
    );
    rec.register(
        OpKey::new("ThresholdedRelu", "", 10),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(activations::ThresholdedReluFactory),
    );
    // Logical / selection.
    rec.register(
        OpKey::new("And", "", 7),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(logical::AndFactory),
    );
    rec.register(
        OpKey::new("Or", "", 7),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(logical::OrFactory),
    );
    rec.register(
        OpKey::new("Xor", "", 7),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(logical::XorFactory),
    );
    rec.register(
        OpKey::new("Not", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(logical::NotFactory),
    );
    rec.register(
        OpKey::new("Equal", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(logical::EqualFactory),
    );
    rec.register(
        OpKey::new("Greater", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(logical::GreaterFactory),
    );
    rec.register(
        OpKey::new("GreaterOrEqual", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(logical::GreaterOrEqualFactory),
    );
    rec.register(
        OpKey::new("Less", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(logical::LessFactory),
    );
    rec.register(
        OpKey::new("LessOrEqual", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(logical::LessOrEqualFactory),
    );
    rec.register(
        OpKey::new("Where", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(where_op::WhereFactory),
    );
    // Reductions (axes attribute or opset-13/18 axes input).
    rec.register(
        OpKey::new("ReduceSum", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceSumFactory),
    );
    rec.register(
        OpKey::new("ReduceMax", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceMaxFactory),
    );
    rec.register(
        OpKey::new("ReduceMin", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceMinFactory),
    );
    rec.register(
        OpKey::new("ReduceProd", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceProdFactory),
    );
    rec.register(
        OpKey::new("ReduceSumSquare", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceSumSquareFactory),
    );
    rec.register(
        OpKey::new("ReduceL1", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceL1Factory),
    );
    rec.register(
        OpKey::new("ReduceL2", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceL2Factory),
    );
    rec.register(
        OpKey::new("ReduceLogSum", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceLogSumFactory),
    );
    rec.register(
        OpKey::new("ReduceLogSumExp", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceLogSumExpFactory),
    );
    rec.register(
        OpKey::new("ReduceLogSumExp", "", 18),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(reduce_ops::ReduceLogSumExpFactory),
    );
    // Shape / data movement (dtype-agnostic byte movers).
    rec.register(
        OpKey::new("Concat", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(concat::ConcatFactory),
    );
    rec.register(
        OpKey::new("Flatten", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(movement_ops::FlattenFactory),
    );
    rec.register(
        OpKey::new("Squeeze", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(movement_ops::SqueezeFactory),
    );
    rec.register(
        OpKey::new("Size", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(movement_ops::SizeFactory),
    );
    rec.register(
        OpKey::new("Trilu", "", 14),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(movement_ops::TriluFactory),
    );
    // Indexed data movement and sequence construction.
    for version in onnx_runtime_ep_api::reverse_sequence::VERSIONS {
        rec.register(
            OpKey::new("ReverseSequence", "", version),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(reverse_sequence::ReverseSequenceFactory(version)),
        );
    }
    rec.register(
        OpKey::new("GatherElements", "", 11),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(indexing::GatherElementsFactory),
    );
    for version in [11, 29] {
        rec.register(
            OpKey::new("GatherND", "", version),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(indexing::GatherNDFactory),
        );
    }
    for version in [11, 16, 18, 29] {
        rec.register(
            OpKey::new("ScatterElements", "", version),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(indexing::ScatterElementsFactory(version)),
        );
    }
    // ScatterND gained reduction at opset 16 and max/min reductions at opset 18.
    for version in [11, 16, 18, 29] {
        rec.register(
            OpKey::new("ScatterND", "", version),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(indexing::ScatterNDFactory(version)),
        );
    }
    rec.register(
        OpKey::new("OneHot", "", 9),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(indexing::OneHotFactory {
            wrap_negative_indices: false,
        }),
    ); // TensorScatter (opset 24) standardizes the KV-cache update that GenAI
    // decoders previously expressed as ScatterND or a contrib op.
    rec.register(
        OpKey::new("TensorScatter", "", 24),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(tensor_scatter::TensorScatterFactory),
    );
    // OneHot-28 reuses this factory through version-floor lookup.
    rec.register(
        OpKey::new("OneHot", "", 11),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(indexing::OneHotFactory {
            wrap_negative_indices: true,
        }),
    );
    rec.register(
        OpKey::new("BitShift", "", onnx_runtime_ep_api::bitshift::SINCE_VERSION),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(bitshift::BitShiftFactory),
    );
    rec.register(
        OpKey::new("Compress", "", 11),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(compress::CompressFactory),
    );
    rec.register(
        OpKey::new("Tile", "", 6),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(sequence::TileFactory),
    );
    rec.register_through(
        OpKey::new("Range", "", 11),
        26,
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(sequence::RangeFactory),
    );
    rec.register(
        OpKey::new("Range", "", 27),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(sequence::Range27Factory),
    );
    rec.register(
        OpKey::new("CumSum", "", 14),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(sequence::CumSumFactory),
    );
    for op in ["RNN", "GRU", "LSTM"] {
        rec.register_through(
            OpKey::new(op, "", 14),
            21,
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(rnn::Factory),
        );
        rec.register(
            OpKey::new(op, "", 22),
            onnx_runtime_ep_api::WorkspacePlanning::None,
            Box::new(rnn::Factory),
        );
    }
    rec.register(
        OpKey::new("CumProd", "", 26),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(sequence::CumProdFactory),
    );
    rec.register(
        OpKey::new("HannWindow", "", 17),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(window::HannWindowFactory),
    );
    rec.register_through(
        OpKey::new("HammingWindow", "", 17),
        28,
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(window::HammingWindowFactory { since_version: 17 }),
    );
    rec.register(
        OpKey::new("HammingWindow", "", 29),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(window::HammingWindowFactory { since_version: 29 }),
    );
    rec.register(
        OpKey::new("BlackmanWindow", "", 17),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(window::BlackmanWindowFactory),
    );
    rec.register(
        OpKey::new("Det", "", 11),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(det::Factory),
    );
    rec.register(
        OpKey::new("DFT", "", 17),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(dft::DftFactory),
    );
    rec.register(
        OpKey::new("STFT", "", 17),
        onnx_runtime_ep_api::WorkspacePlanning::Metadata,
        Box::new(stft::StftFactory),
    );
    rec.register(
        OpKey::new("BitwiseAnd", "", 18),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(bitwise::BitwiseAndFactory),
    );
    rec.register(
        OpKey::new("BitwiseOr", "", 18),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(bitwise::BitwiseOrFactory),
    );
    rec.register(
        OpKey::new("BitwiseXor", "", 18),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(bitwise::BitwiseXorFactory),
    );
    rec.register(
        OpKey::new("BitwiseNot", "", 18),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(bitwise::BitwiseNotFactory),
    );
    // Value selection.
    rec.register(
        OpKey::new("Clip", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(selection::ClipFactory),
    );
    rec.register(
        OpKey::new("ArgMax", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(selection::ArgMaxFactory),
    );
    rec.register(
        OpKey::new("ArgMin", "", 1),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(selection::ArgMinFactory),
    );
    rec.register(
        OpKey::new("TopK", "", 10),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(selection::TopKFactory),
    );
    rec.register(
        OpKey::new("NonMaxSuppression", "", 10),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(selection::NonMaxSuppressionFactory),
    );
    rec.register(
        OpKey::new("NonZero", "", 9),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(selection::NonZeroFactory),
    );
    rec.register(
        OpKey::new("Hardmax", "", 13),
        onnx_runtime_ep_api::WorkspacePlanning::None,
        Box::new(hardmax::HardmaxFactory),
    );
    rec
}

// ---------------------------------------------------------------------------
// Shared view accessors — the only `unsafe` in the kernel layer.
// ---------------------------------------------------------------------------

/// Materialize an `f32` view into a dense, row-major `Vec<f32>`, applying the
/// view's strides and byte offset. Rejects non-`Float32` views.
pub fn to_dense_f32(view: &TensorView) -> Result<Vec<f32>> {
    view.validate()?;
    require_dtype(view.dtype, DataType::Float32, "f32 kernel input")?;
    if !view.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "CPU f32 read requires Host-accessible input storage, got {:?}; transfer the tensor to CPU first",
                view.device
            ),
        });
    }
    let (n, byte_len) = checked_dense_byte_len(view.shape, std::mem::size_of::<f32>())?;
    if n == 0 {
        return Ok(Vec::new());
    }
    if byte_len > isize::MAX as usize {
        return Err(EpError::KernelFailed(format!(
            "CPU f32 read: shape {:?} ({byte_len} bytes) exceeds addressable allocation limit; reduce tensor dimensions",
            view.shape
        )));
    }
    let mut out = Vec::<f32>::new();
    out.try_reserve_exact(n).map_err(|_| {
        EpError::KernelFailed(format!(
            "CPU f32 read: failed to allocate {n} f32 elements for shape {:?}",
            view.shape
        ))
    })?;
    let origin = view.data_ptr::<f32>();
    if view.is_contiguous() {
        // Contiguous row-major: the element origin addresses `n` consecutive
        // f32, so a single bulk copy replaces the per-element strided walk. This
        // is the common decode/prefill case (dense activations) and the strided
        // loop below is a serial, non-vectorized per-element hot path otherwise.
        //
        // SAFETY: identical read assumptions to the strided loop below -- the
        // validated host-accessible view describes `n` readable, contiguous f32
        // starting at `origin`, bounds-checked against the backing allocation by
        // the owning EP (ep-api safety invariant #1). `f32` has no invalid bit
        // patterns.
        // Copy bytes so a valid byte-backed view need not also satisfy f32
        // reference alignment. Vec capacity proves the destination byte extent;
        // every f32 bit pattern is valid, and the new allocation cannot alias.
        unsafe {
            std::ptr::copy_nonoverlapping(
                origin.cast::<u8>(),
                out.as_mut_ptr().cast::<u8>(),
                byte_len,
            );
            out.set_len(n);
        }
        return Ok(out);
    }
    let mut idx = vec![0usize; view.shape.len()];
    loop {
        let off = elem_offset(view.strides, &idx);
        // SAFETY: `origin` is the element origin of a validated view; `off` is
        // an in-shape element offset (each index component is `< shape[d]`), so
        // the address lies within the range the view describes. The owning EP
        // has already checked that range against the backing allocation via
        // `strided::view_in_bounds` (ep-api safety invariant #1). We never read
        // past the addressed extent, and `f32` has no invalid bit patterns.
        out.push(unsafe { origin.offset(off).read_unaligned() });
        if !next_index(view.shape, &mut idx) {
            break;
        }
    }
    Ok(out)
}

/// Borrow a contiguous host `Float32` tensor without materializing it.
pub(crate) fn contiguous_f32_slice<'a>(view: &'a TensorView<'_>) -> Result<&'a [f32]> {
    view.validate()?;
    require_dtype(view.dtype, DataType::Float32, "f32 kernel input")?;
    if !view.device.is_host_accessible() || !view.is_contiguous() {
        return Err(EpError::InvalidTensorView {
            reason: "direct f32 slice requires a contiguous host-accessible tensor".into(),
        });
    }
    if view.shape.contains(&0) {
        return Ok(&[]);
    }
    let elements = view
        .shape
        .iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim));
    let len = elements.ok_or_else(|| EpError::InvalidTensorView {
        reason: "direct f32 slice element count overflow".into(),
    })?;
    len.checked_mul(std::mem::size_of::<f32>())
        .filter(|&bytes| bytes <= isize::MAX as usize)
        .ok_or_else(|| EpError::InvalidTensorView {
            reason: "direct f32 slice byte count overflow or exceeds isize::MAX".into(),
        })?;
    if !view.data_ptr::<f32>().is_aligned() {
        return Err(EpError::InvalidTensorView {
            reason: "direct f32 slice requires an aligned element origin; use the owned conversion for byte-backed unaligned storage".into(),
        });
    }
    // SAFETY: the validated contiguous host view covers `len` readable f32
    // values, the byte extent is addressable, and its element origin is aligned.
    Ok(unsafe { std::slice::from_raw_parts(view.data_ptr::<f32>(), len) })
}

/// Materialize an integer index view (`Int64` or `Int32`) into a dense
/// `Vec<i64>`. Used for `Gather` indices.
pub fn to_dense_i64(view: &TensorView) -> Result<Vec<i64>> {
    view.validate()?;
    if !view.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "CPU index read requires Host-accessible input storage, got {:?}; transfer the tensor to CPU first",
                view.device
            ),
        });
    }
    let (n, byte_len) = checked_dense_byte_len(view.shape, std::mem::size_of::<i64>())?;
    if n == 0 {
        return Ok(Vec::new());
    }
    if byte_len > isize::MAX as usize {
        return Err(EpError::KernelFailed(format!(
            "CPU index read: shape {:?} ({byte_len} bytes) exceeds allocation limit; reduce tensor dimensions",
            view.shape
        )));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(n).map_err(|_| {
        EpError::KernelFailed(format!(
            "CPU index read: failed to allocate {n} i64 elements for shape {:?}",
            view.shape
        ))
    })?;
    let mut idx = vec![0usize; view.shape.len()];
    match view.dtype {
        DataType::Int64 => {
            let origin = view.data_ptr::<i64>();
            loop {
                let off = elem_offset(view.strides, &idx);
                // SAFETY: see `to_dense_f32` — in-shape offset over a validated,
                // bounds-checked view; `i64` has no invalid bit patterns.
                out.push(unsafe { origin.offset(off).read_unaligned() });
                if !next_index(view.shape, &mut idx) {
                    break;
                }
            }
        }
        DataType::Int32 => {
            let origin = view.data_ptr::<i32>();
            loop {
                let off = elem_offset(view.strides, &idx);
                // SAFETY: as above, for a 4-byte element type.
                out.push(unsafe { origin.offset(off).read_unaligned() } as i64);
                if !next_index(view.shape, &mut idx) {
                    break;
                }
            }
        }
        other => {
            return Err(EpError::InvalidTensorView {
                reason: format!("index tensor must be Int64 or Int32, got {other:?}"),
            });
        }
    }
    Ok(out)
}

/// Write a dense, row-major `f32` slice into `out`, applying the output view's
/// strides and byte offset. `data.len()` must equal the output element count.
pub fn write_dense_f32(out: &mut TensorMut, data: &[f32]) -> Result<()> {
    out.validate()?;
    require_dtype(out.dtype, DataType::Float32, "f32 kernel output")?;
    if !out.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "CPU f32 write requires Host-accessible output storage, got {:?}; allocate the output on CPU",
                out.device
            ),
        });
    }
    let (n, _) = checked_dense_byte_len(out.shape, std::mem::size_of::<f32>())?;
    if data.len() != n {
        return Err(EpError::KernelFailed(format!(
            "output element count {n} does not match produced {}",
            data.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    let origin = out.data_ptr_mut::<f32>();
    if out.is_contiguous() {
        // Contiguous row-major output: write `n` consecutive f32 in one bulk
        // copy instead of the per-element strided walk. This is the common
        // decode/prefill case and keeps the write off the serial hot path.
        //
        // SAFETY: identical write assumptions to the strided loop below -- the
        // validated host-accessible output describes `n` writable, contiguous
        // f32 starting at `origin`, bounds-checked against the backing
        // allocation by the owning EP (ep-api safety invariant #1). `data.len()`
        // was checked to equal `n` above, so every element is written once.
        // Byte copying preserves the bulk path for unaligned storage without
        // constructing an invalid typed reference. As with copy_from_slice,
        // the caller must not alias the source and destination storage.
        unsafe {
            std::ptr::copy_nonoverlapping(
                data.as_ptr().cast::<u8>(),
                origin.cast::<u8>(),
                std::mem::size_of_val(data),
            );
        }
        return Ok(());
    }
    let strides = out.strides;
    let shape = out.shape;
    let mut idx = vec![0usize; shape.len()];
    let mut i = 0usize;
    loop {
        let off = elem_offset(strides, &idx);
        // SAFETY: `origin` is the element origin of a validated output view;
        // `off` is an in-shape offset, so it lies within the extent the view
        // describes (bounds-checked against the backing allocation by the EP
        // per invariant #1). Each address is written exactly once because the
        // row-major walk visits every logical index once.
        unsafe {
            origin.offset(off).write_unaligned(data[i]);
        }
        i += 1;
        if !next_index(shape, &mut idx) {
            break;
        }
    }
    Ok(())
}

/// The fixed element byte-width of `dtype`. Errors for variable-width
/// ([`DataType::String`]) and sub-byte-packed (`Int4`/`Uint4`) types, which the
/// dtype-generic byte movers below cannot address one-element-at-a-time.
pub fn elem_size(dtype: DataType) -> Result<usize> {
    let size = dtype.byte_size();
    if size == 0 {
        return Err(EpError::InvalidTensorView {
            reason: format!("dtype {dtype:?} has no fixed-width byte layout"),
        });
    }
    Ok(size)
}

/// Fill `count` consecutive `fill.len()`-byte elements at `dst` with repeated
/// copies of `fill`. Uses `write_bytes` (`memset`) when every byte of `fill`
/// is identical (including all-zero fills and 1-byte dtypes), and doubling
/// `copy_nonoverlapping` otherwise.
///
/// # Safety
/// - `count * fill.len()` must not overflow `usize` (callers verify byte length
///   up front).
/// - `dst` must be writable for `count * fill.len()` bytes (need not be
///   initialized) and disjoint from `fill`.
pub(super) unsafe fn fill_dense_elements(dst: *mut u8, count: usize, fill: &[u8]) {
    if count == 0 || fill.is_empty() {
        return;
    }
    let esize = fill.len();
    let total_bytes = count * esize;
    if fill.iter().all(|&b| b == fill[0]) {
        // SAFETY: `dst` covers `total_bytes` writable bytes.
        unsafe { std::ptr::write_bytes(dst, fill[0], total_bytes) };
        return;
    }
    // SAFETY: `dst` covers at least `esize` writable bytes disjoint from `fill`.
    unsafe { std::ptr::copy_nonoverlapping(fill.as_ptr(), dst, esize) };
    let mut filled = esize;
    while filled < total_bytes {
        let chunk = filled.min(total_bytes - filled);
        // SAFETY: `[dst, dst + chunk)` is initialized and disjoint from
        // `[dst + filled, dst + filled + chunk)` because `chunk <= filled`.
        unsafe { std::ptr::copy_nonoverlapping(dst, dst.add(filled), chunk) };
        filled += chunk;
    }
}

pub(super) fn checked_dense_byte_len(shape: &[usize], esize: usize) -> Result<(usize, usize)> {
    if shape.contains(&0) {
        return Ok((0, 0));
    }
    let elems = shape.iter().try_fold(1usize, |acc, &d| {
        acc.checked_mul(d).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "tensor shape {shape:?} element count overflows addressable capacity; reduce tensor dimensions"
            ))
        })
    })?;
    let bytes = elems.checked_mul(esize).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "tensor shape {shape:?} ({elems} elements * {esize} bytes) overflows addressable capacity; reduce tensor dimensions"
        ))
    })?;
    Ok((elems, bytes))
}

/// Conservatively check whether `input`'s addressed byte span (accounting for
/// arbitrary/negative strides) may overlap `output`'s addressed byte span.
///
/// Empty views never overlap; if either dtype has zero byte width or range
/// arithmetic overflows, conservatively returns `true` so callers take a
/// snapshot before writing.
fn tensor_byte_span(
    base: usize,
    byte_offset: usize,
    shape: &[usize],
    strides: &[i64],
    esize: usize,
) -> Option<Option<(i128, i128)>> {
    if shape.contains(&0) {
        return Some(None);
    }
    if esize == 0 {
        return None;
    }
    let Some(range) = onnx_runtime_ir::ViewElementRange::new(shape, strides).ok()? else {
        return Some(None);
    };
    // Reject wrapped `base + byte_offset` or spans outside native address
    // space (`[0, usize::MAX + 1]`) by returning `None` (conservative overlap).
    let origin_usize = base.checked_add(byte_offset)?;
    let origin = i128::try_from(origin_usize).ok()?;
    let esize = i128::try_from(esize).ok()?;
    let start = origin.checked_add(range.minimum().checked_mul(esize)?)?;
    let end = origin
        .checked_add(range.maximum().checked_mul(esize)?)?
        .checked_add(esize)?;
    let addr_limit = i128::try_from(usize::MAX).ok()?.checked_add(1)?;
    if start < 0 || end > addr_limit {
        return None;
    }
    Some(Some((start, end)))
}

fn spans_may_overlap(a: Option<Option<(i128, i128)>>, b: Option<Option<(i128, i128)>>) -> bool {
    let (Some(a_span), Some(b_span)) = (a, b) else {
        return true;
    };
    match (a_span, b_span) {
        (Some((a_start, a_end)), Some((b_start, b_end))) => a_start < b_end && b_start < a_end,
        _ => false,
    }
}

pub(super) fn view_may_overlap_output(input: &TensorView, output: &TensorMut) -> bool {
    let in_span = tensor_byte_span(
        input.data.0 as usize,
        input.byte_offset,
        input.shape,
        input.strides,
        input.dtype.byte_size(),
    );
    let out_span = tensor_byte_span(
        output.data.0 as usize,
        output.byte_offset,
        output.shape,
        output.strides,
        output.dtype.byte_size(),
    );
    spans_may_overlap(in_span, out_span)
}

pub(super) fn outputs_may_overlap(a: &TensorMut, b: &TensorMut) -> bool {
    let a_span = tensor_byte_span(
        a.data.0 as usize,
        a.byte_offset,
        a.shape,
        a.strides,
        a.dtype.byte_size(),
    );
    let b_span = tensor_byte_span(
        b.data.0 as usize,
        b.byte_offset,
        b.shape,
        b.strides,
        b.dtype.byte_size(),
    );
    spans_may_overlap(a_span, b_span)
}

/// Exact element-level byte-overlap check for two outputs whose bounding spans
/// intersect (`outputs_may_overlap(a, b) == true`). Returns `true` when any
/// addressed byte is written by both outputs (or when address arithmetic cannot
/// prove disjointness), and `false` for genuinely disjoint interleaved strided
/// views (e.g. slots `{0, 3}` vs `{1, 2}`).
pub(super) fn outputs_actually_overlap(a: &TensorMut, b: &TensorMut) -> bool {
    if !outputs_may_overlap(a, b) {
        return false;
    }
    if a.is_contiguous() && b.is_contiguous() {
        return true;
    }
    let (a_esize, b_esize) = (a.dtype.byte_size(), b.dtype.byte_size());
    if a_esize == 0 || b_esize == 0 {
        return true;
    }
    // Fast O(1) check on element 0 of each output before allocating intervals.
    if let (Some(a0), Some(b0)) = (
        (a.data.0 as usize).checked_add(a.byte_offset),
        (b.data.0 as usize).checked_add(b.byte_offset),
    ) && let (Ok(a0), Ok(b0), Ok(ae), Ok(be)) = (
        i128::try_from(a0),
        i128::try_from(b0),
        i128::try_from(a_esize),
        i128::try_from(b_esize),
    ) && let (Some(a0_end), Some(b0_end)) = (a0.checked_add(ae), b0.checked_add(be))
        && a0 < b0_end
        && b0 < a0_end
    {
        return true;
    }
    fn collect_intervals(out: &TensorMut) -> Option<Vec<(i128, i128)>> {
        // Bound exact element-level interval enumeration so huge strided views
        // (e.g. forward vs reversed 100M-element aliases) cannot exhaust memory;
        // views above this cap conservatively report overlap (`None` -> `true`).
        const MAX_EXACT_OVERLAP_ELEMENTS: usize = 65_536;
        let esize = out.dtype.byte_size();
        if esize == 0 {
            return None;
        }
        let n = onnx_runtime_ir::checked_numel(out.shape)?;
        if n > MAX_EXACT_OVERLAP_ELEMENTS {
            return None;
        }
        let origin = i128::try_from((out.data.0 as usize).checked_add(out.byte_offset)?).ok()?;
        let esize_i = i128::try_from(esize).ok()?;
        let mut intervals = Vec::new();
        intervals.try_reserve_exact(n).ok()?;
        let rank = out.shape.len();
        let mut coords = vec![0usize; rank];
        for _ in 0..n {
            let mut elem_off = 0i128;
            for (&c, &s) in coords.iter().zip(out.strides) {
                elem_off =
                    elem_off.checked_add(i128::try_from(c).ok()?.checked_mul(i128::from(s))?)?;
            }
            let start = origin.checked_add(elem_off.checked_mul(esize_i)?)?;
            let end = start.checked_add(esize_i)?;
            intervals.push((start, end));
            for d in (0..rank).rev() {
                coords[d] += 1;
                if coords[d] < out.shape[d] {
                    break;
                }
                coords[d] = 0;
            }
        }
        intervals.sort_unstable_by_key(|&(s, _)| s);
        Some(intervals)
    }

    let (Some(a_iv), Some(b_iv)) = (collect_intervals(a), collect_intervals(b)) else {
        return true;
    };
    let (mut i, mut j) = (0usize, 0usize);
    while i < a_iv.len() && j < b_iv.len() {
        let (as_, ae) = a_iv[i];
        let (bs, be) = b_iv[j];
        if as_ < be && bs < ae {
            return true;
        }
        if ae <= bs {
            i += 1;
        } else {
            j += 1;
        }
    }
    false
}

/// Materialize any fixed-width view into a dense, row-major byte buffer,
/// applying the view's strides and byte offset. This is the dtype-agnostic
/// counterpart to [`to_dense_f32`]: it copies raw element bytes without
/// interpreting them, so it serves the pure data-movement ops (Unsqueeze,
/// Expand, Slice, Cast source read) uniformly across dtypes.
pub fn to_dense_bytes(view: &TensorView) -> Result<Vec<u8>> {
    view.validate()?;
    if !view.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "CPU byte read requires Host-accessible input storage, got {:?}; transfer the tensor to CPU first",
                view.device
            ),
        });
    }
    let esize = elem_size(view.dtype)?;
    let (n, total_bytes) = checked_dense_byte_len(view.shape, esize)?;
    if n == 0 {
        return Ok(Vec::new());
    }
    if total_bytes > isize::MAX as usize {
        return Err(EpError::KernelFailed(format!(
            "CPU byte read: shape {:?} ({total_bytes} bytes) exceeds addressable allocation limit; reduce tensor dimensions",
            view.shape
        )));
    }
    let mut out = Vec::new();
    out.try_reserve_exact(total_bytes).map_err(|_| {
        EpError::KernelFailed(format!(
            "CPU byte read: failed to allocate {total_bytes} bytes for shape {:?}",
            view.shape
        ))
    })?;
    out.resize(total_bytes, 0u8);
    // Byte origin of the element at logical index 0 (applies `byte_offset`).
    let origin = view.data_ptr::<u8>();
    if view.is_contiguous() {
        // Contiguous row-major: the byte origin addresses `n * esize`
        // consecutive bytes, so one bulk copy replaces the per-element strided
        // walk. The walk below costs an `elem_offset` dot product, a
        // one-element `copy_nonoverlapping`, and a `next_index` carry chain per
        // element, which dominates whole-tensor reads of large weights -- a
        // 3584x3584 `Uint8` operand is 12.8M iterations of that loop. This
        // mirrors the fast paths `to_dense_f32` and `write_dense_bytes` already
        // have; `to_dense_bytes` was the one whole-tensor mover missing it.
        //
        // SAFETY: identical read assumptions to the strided loop below -- the
        // validated view describes `total_bytes` readable, contiguous bytes
        // starting at `origin`, bounds-checked against the backing allocation by
        // the owning EP (ep-api safety invariant #1). `u8` has no invalid bit
        // patterns and `out` is a fresh, uniquely-owned buffer of the same
        // length, so the regions cannot overlap.
        let src = unsafe { std::slice::from_raw_parts(origin, total_bytes) };
        out.copy_from_slice(src);
        return Ok(out);
    }
    let mut idx = vec![0usize; view.shape.len()];
    let mut w = 0usize;
    loop {
        let elem_off = elem_offset(view.strides, &idx);
        let byte_off = elem_off * esize as isize;
        // SAFETY: `origin` is the byte origin of a validated view; `elem_off` is
        // an in-shape element offset, so `byte_off .. byte_off + esize` lies
        // within the extent the view describes (bounds-checked against the
        // backing allocation by the EP per invariant #1). `out[w..w + esize]` is
        // a fresh, uniquely-owned buffer. The regions do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(origin.offset(byte_off), out.as_mut_ptr().add(w), esize);
        }
        w += esize;
        if !next_index(view.shape, &mut idx) {
            break;
        }
    }
    Ok(out)
}

/// Write a dense, row-major byte buffer into `out`, applying the output view's
/// strides and byte offset. `data.len()` must equal `numel(out) * elem_size`.
/// The dtype-agnostic counterpart to [`write_dense_f32`].
pub fn write_dense_bytes(out: &mut TensorMut, data: &[u8]) -> Result<()> {
    out.validate()?;
    if !out.device.is_host_accessible() {
        return Err(EpError::InvalidTensorView {
            reason: format!(
                "CPU byte write requires Host-accessible output storage, got {:?}; allocate the output on CPU",
                out.device
            ),
        });
    }
    let esize = elem_size(out.dtype)?;
    let (n, total_bytes) = checked_dense_byte_len(out.shape, esize)?;
    if data.len() != total_bytes {
        return Err(EpError::KernelFailed(format!(
            "output byte count {total_bytes} does not match produced {}",
            data.len()
        )));
    }
    if n == 0 {
        return Ok(());
    }
    let origin = out.data_ptr_mut::<u8>();
    if out.is_contiguous() {
        // Contiguous row-major output: write `n * esize` consecutive bytes in
        // one bulk copy instead of the per-element strided walk below, which
        // costs an `elem_offset` dot product, a one-element
        // `copy_nonoverlapping`, and a `next_index` carry chain per element.
        // Counterpart to the fast path in `to_dense_bytes`.
        //
        // SAFETY: identical write assumptions to the strided loop below -- the
        // validated output view describes `n * esize` writable, contiguous bytes
        // starting at `origin`, bounds-checked against the backing allocation by
        // the owning EP (ep-api safety invariant #1). `data.len()` was checked to
        // equal `n * esize` above, and writing through raw pointers avoids
        // requiring `origin` to be pre-initialized (e.g. fresh `HostAllocator` memory).
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), origin, data.len());
        }
        return Ok(());
    }
    let strides = out.strides;
    let shape = out.shape;
    let mut idx = vec![0usize; shape.len()];
    let mut r = 0usize;
    loop {
        let elem_off = elem_offset(strides, &idx);
        let byte_off = elem_off * esize as isize;
        // SAFETY: `origin` is the byte origin of a validated output view;
        // `byte_off .. byte_off + esize` is an in-shape offset lying within the
        // extent the view describes (bounds-checked by the EP per invariant #1).
        // Each destination range is written exactly once because the row-major
        // walk visits every logical index once; source and destination buffers
        // are distinct.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr().add(r), origin.offset(byte_off), esize);
        }
        r += esize;
        if !next_index(shape, &mut idx) {
            break;
        }
    }
    Ok(())
}

/// Error out unless `got == want`.
fn require_dtype(got: DataType, want: DataType, ctx: &str) -> Result<()> {
    if got != want {
        return Err(EpError::InvalidTensorView {
            reason: format!("{ctx} requires {want:?}, got {got:?}"),
        });
    }
    Ok(())
}

/// Normalize a signed ONNX axis against `rank` without overflowing on `i64::MIN`.
#[inline]
pub(super) fn try_resolve_axis(raw: i64, rank: usize) -> Option<usize> {
    let rank_i64 = i64::try_from(rank).ok()?;
    let normalized = if raw < 0 {
        raw.checked_add(rank_i64)?
    } else {
        raw
    };
    usize::try_from(normalized).ok().filter(|&a| a < rank)
}

/// Normalize a signed ONNX axis against `rank`, returning an actionable error
/// naming `op`, `raw`, and the valid range `[-rank, rank)`.
#[inline]
pub(super) fn resolve_axis(op: &str, raw: i64, rank: usize) -> Result<usize> {
    try_resolve_axis(raw, rank).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{op}: axis {raw} is out of range for rank {rank}; use an axis in [-{rank}, {rank})"
        ))
    })
}

/// Validate the arity of a kernel's input/output slices.
fn check_arity(
    op: &str,
    inputs: &[TensorView],
    outputs: &[TensorMut],
    min_inputs: usize,
    max_inputs: usize,
    outputs_wanted: usize,
) -> Result<()> {
    if inputs.len() < min_inputs || inputs.len() > max_inputs {
        return Err(EpError::KernelFailed(format!(
            "{op}: expected {min_inputs}..={max_inputs} inputs, got {}",
            inputs.len()
        )));
    }
    if outputs.len() < outputs_wanted {
        return Err(EpError::KernelFailed(format!(
            "{op}: expected at least {outputs_wanted} output(s), got {}",
            outputs.len()
        )));
    }
    Ok(())
}

#[cfg(test)]
pub(crate) mod testutil {
    //! Helpers to build owning-buffer-backed views for kernel unit tests.

    use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use onnx_runtime_ir::{DataType, DeviceId, compute_contiguous_strides};

    /// Dense fixed-width fixture materialized with padded, reversed or packed
    /// origins. Input shapes are positive and source bytes are canonical dense.
    pub(crate) struct Repacked {
        backing: Vec<u128>,
        shape: Vec<usize>,
        strides: Vec<i64>,
        base: usize,
        offset: usize,
        dtype: DataType,
    }
    impl Repacked {
        pub(crate) fn new(source: &Owned, mode: usize) -> Self {
            let shape = source.shape.clone();
            let width = source.dtype.byte_size();
            let mut strides = compute_contiguous_strides(&shape)
                .expect("fixture shape has representable contiguous strides");
            if matches!(mode, 1..=3 | 5) {
                let mut step = if mode == 2 { 2 } else { 1 };
                for (axis, &dim) in shape.iter().enumerate().rev() {
                    strides[axis] = step;
                    step = step * dim as i64 + 3;
                }
            }
            let extent = shape
                .iter()
                .zip(&strides)
                .map(|(&d, &s)| (d - 1) * s as usize)
                .sum::<usize>();
            let offset = if mode == 3 {
                extent * width
            } else if mode == 5 {
                (shape[0] - 1) * strides[0] as usize * width
            } else {
                0
            };
            if mode == 3 {
                strides.iter_mut().for_each(|s| *s = -*s);
            }
            if mode == 5 {
                strides[0] = -strides[0];
            }
            let base = usize::from(mode == 4);
            let len = (extent + 1) * width + base;
            let mut backing = vec![0xccccccccccccccccccccccccccccccccu128; len.div_ceil(16)];
            let storage = unsafe {
                std::slice::from_raw_parts_mut(
                    backing.as_mut_ptr().cast::<u8>(),
                    backing.len() * 16,
                )
            };
            for (logical, value) in source.bytes.chunks_exact(width).enumerate() {
                let mut n = logical;
                let mut at = (offset + base) as i64;
                for (axis, &dim) in shape.iter().enumerate().rev() {
                    let coordinate = n % dim;
                    n /= dim;
                    at += coordinate as i64 * strides[axis] * width as i64;
                }
                let at = at as usize;
                storage[at..at + width].copy_from_slice(value);
            }
            Self {
                backing,
                shape,
                strides,
                base,
                offset,
                dtype: source.dtype,
            }
        }
        pub(crate) fn view(&self) -> TensorView<'_> {
            TensorView::new(
                DevicePtr(unsafe { self.backing.as_ptr().cast::<u8>().add(self.base).cast() }),
                self.dtype,
                &self.shape,
                &self.strides,
                DeviceId::cpu(),
            )
            .with_byte_offset(self.offset)
        }
    }

    pub trait InitialWorkspaceForTest {
        fn initial_requirement(
            self,
        ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspaceRequirement>;
    }
    impl InitialWorkspaceForTest for onnx_runtime_ep_api::WorkspaceExecutionPreparation {
        fn initial_requirement(
            self,
        ) -> onnx_runtime_ep_api::Result<onnx_runtime_ep_api::WorkspaceRequirement> {
            match self {
                Self::Ready(requirement) => Ok(requirement),
                Self::HostAdmission(minimum) => Ok(minimum.requirement()),
                Self::Bind(_) => Err(onnx_runtime_ep_api::EpError::KernelFailed("test geometry requires a bound workspace refinement; resolve its prefix with a real owner".into())),
            }
        }
    }

    pub trait PreparedTestKernel: onnx_runtime_ep_api::Kernel {
        fn execute_prepared(
            &self,
            inputs: &[onnx_runtime_ep_api::TensorView],
            outputs: &mut [onnx_runtime_ep_api::TensorMut],
        ) -> onnx_runtime_ep_api::Result<()>;
    }
    fn execute_test_kernel(
        kernel: &dyn onnx_runtime_ep_api::Kernel,
        inputs: &[onnx_runtime_ep_api::TensorView],
        outputs: &mut [onnx_runtime_ep_api::TensorMut],
    ) -> onnx_runtime_ep_api::Result<()> {
        use onnx_runtime_ep_api::{
            ExecutionProvider, WorkspaceAdmissionRequest, WorkspaceTightFloor,
        };
        let metadata = inputs
            .iter()
            .map(|input| {
                onnx_runtime_ep_api::TensorMetadata::new(
                    input.dtype,
                    input.shape,
                    !input.is_absent(),
                )
            })
            .collect::<Vec<_>>();
        let output_metadata = outputs
            .iter()
            .map(onnx_runtime_ep_api::OutputMetadata::from_view)
            .collect::<Vec<_>>();
        let preparation = kernel.workspace_requirement_for_execution(
            inputs,
            outputs,
            &metadata,
            &output_metadata,
            None,
        )?;
        let provider = matches!(
            preparation,
            onnx_runtime_ep_api::WorkspaceExecutionPreparation::HostAdmission(_)
        )
        .then(|| crate::CpuExecutionProvider::new().unwrap());
        let host = provider
            .as_ref()
            .and_then(|provider| provider.synchronous_host_workspace())
            .map(|service| service.execution_proof());
        let mut backing = Vec::<u128>::new();
        let resolved = preparation.resolve_execution(kernel, inputs, host, WorkspaceTightFloor::Unresolved, |request| {
            if let WorkspaceAdmissionRequest::Upgrade { .. } = request {
                return Ok((!backing.is_empty()).then(|| onnx_runtime_ep_api::WorkspaceView::new(onnx_runtime_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()),backing.len()*16)));
            }
            let WorkspaceAdmissionRequest::Fit(requirement) = request else {
                return Err(onnx_runtime_ep_api::EpError::KernelFailed("test Vec workspace has no governed tight-replacement service; use a real CPU pool fixture to test retirement".into()));
            };
            assert!(requirement.alignment <= std::mem::align_of::<u128>());
            backing.resize((requirement.capacity.preferred() as usize).div_ceil(16), 0);
            Ok((!backing.is_empty()).then(|| onnx_runtime_ep_api::WorkspaceView::new(
                onnx_runtime_ep_api::DevicePtrMut(backing.as_mut_ptr().cast()), backing.len() * 16)))
        })?;
        kernel.execute_in_context(
            inputs,
            outputs,
            onnx_runtime_ep_api::resources::KernelExecutionContext::new(resolved.view(), None),
        )
    }
    impl<T: onnx_runtime_ep_api::Kernel> PreparedTestKernel for T {
        fn execute_prepared(
            &self,
            inputs: &[onnx_runtime_ep_api::TensorView],
            outputs: &mut [onnx_runtime_ep_api::TensorMut],
        ) -> onnx_runtime_ep_api::Result<()> {
            execute_test_kernel(self, inputs, outputs)
        }
    }
    impl PreparedTestKernel for dyn onnx_runtime_ep_api::Kernel + '_ {
        fn execute_prepared(
            &self,
            inputs: &[onnx_runtime_ep_api::TensorView],
            outputs: &mut [onnx_runtime_ep_api::TensorMut],
        ) -> onnx_runtime_ep_api::Result<()> {
            execute_test_kernel(self, inputs, outputs)
        }
    }

    #[test]
    fn prepared_test_adapter_keeps_host_admission_guard_through_success_error_and_unwind() {
        use onnx_runtime_ep_api::{
            HostAdmissionAttempt, HostAdmissionDecision, HostAdmissionRequirement,
            HostWorkspaceOffer, Kernel, TensorMetadata, WorkspaceExecutionPreparation,
            WorkspaceRequirement,
        };
        struct Probe {
            pending: std::cell::Cell<bool>,
            discarded: std::cell::Cell<usize>,
            exit: u8,
        }
        impl Kernel for Probe {
            fn workspace_requirement_for_execution(
                &self,
                _: &[TensorView],
                _: &[TensorMut],
                _: &[TensorMetadata<'_>],
                _: &[onnx_runtime_ep_api::OutputMetadata<'_>],
                _: Option<onnx_runtime_ep_api::WorkspacePreparation>,
            ) -> onnx_runtime_ep_api::Result<WorkspaceExecutionPreparation> {
                Ok(WorkspaceExecutionPreparation::HostAdmission(
                    HostAdmissionRequirement::new(WorkspaceRequirement {
                        capacity: onnx_runtime_ep_api::CapacityRange::exact(16),
                        alignment: 16,
                        ..WorkspaceRequirement::NONE
                    })?,
                ))
            }
            fn prepare_host_workspace_admission(
                &self,
                _: &[TensorView],
                offer: HostWorkspaceOffer,
                _: HostAdmissionAttempt,
            ) -> onnx_runtime_ep_api::Result<HostAdmissionDecision> {
                assert_eq!(offer.bytes(), 16);
                assert!(offer.tight_target().is_none());
                assert!(!self.pending.replace(true));
                Ok(HostAdmissionDecision::Ready)
            }
            fn discard_host_workspace_admission(&self) {
                assert!(self.pending.replace(false));
                self.discarded.set(self.discarded.get() + 1);
            }
            fn execute(
                &self,
                _: &[TensorView],
                _: &mut [TensorMut],
            ) -> onnx_runtime_ep_api::Result<()> {
                panic!("test adapter bypassed its workspace execution route")
            }
            fn execute_in_context(
                &self,
                _: &[TensorView],
                _: &mut [TensorMut],
                kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<
                    '_,
                >,
            ) -> onnx_runtime_ep_api::Result<()> {
                let workspace = kernel_execution_context.workspace();

                assert!(
                    self.pending.get(),
                    "cleanup guard must remain live through execution"
                );
                assert_eq!(workspace.unwrap().bytes(), 16);
                match self.exit {
                    0 => Ok(()),
                    1 => Err(onnx_runtime_ep_api::EpError::KernelFailed(
                        "injected test adapter execution refusal".into(),
                    )),
                    _ => panic!("injected test adapter execution unwind"),
                }
            }
        }
        for exit in 0..3 {
            let probe = Probe {
                pending: std::cell::Cell::new(false),
                discarded: std::cell::Cell::new(0),
                exit,
            };
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let kernel: &dyn Kernel = &probe;
                kernel.execute_prepared(&[], &mut [])
            }));
            match exit {
                0 => result.unwrap().unwrap(),
                1 => assert!(
                    result
                        .unwrap()
                        .unwrap_err()
                        .to_string()
                        .contains("execution refusal")
                ),
                _ => assert!(result.is_err()),
            }
            assert!(!probe.pending.get());
            assert_eq!(probe.discarded.get(), 1);
        }
    }

    /// Observe real issuer callbacks, including zero-byte requests, while
    /// keeping the ledger's pressure/retry protocol intact.
    #[derive(Clone)]
    pub struct RecordingGovernor(std::sync::Arc<RecordingBooks>);
    #[derive(Debug)]
    struct RecordingBooks {
        governor: onnx_runtime_memory_governor::LedgerGovernor,
        claims: std::sync::atomic::AtomicUsize,
        releases: std::sync::atomic::AtomicUsize,
    }
    impl RecordingGovernor {
        pub fn new(host_bytes: u64) -> Self {
            Self(std::sync::Arc::new(RecordingBooks {
                governor: onnx_runtime_memory_governor::LedgerGovernor::new(
                    onnx_runtime_memory_governor::LeaseLedger::new(0, host_bytes, 0),
                ),
                claims: std::sync::atomic::AtomicUsize::new(0),
                releases: std::sync::atomic::AtomicUsize::new(0),
            }))
        }
        pub fn new_host(host_bytes: u64) -> Self {
            Self(std::sync::Arc::new(RecordingBooks {
                governor: onnx_runtime_memory_governor::LedgerGovernor::new(
                    onnx_runtime_memory_governor::LeaseLedger::new_for_device(
                        onnx_runtime_memory_api::DeviceKey::HOST,
                        0,
                        host_bytes,
                        0,
                    ),
                ),
                claims: std::sync::atomic::AtomicUsize::new(0),
                releases: std::sync::atomic::AtomicUsize::new(0),
            }))
        }
        /// Probe the actual test issuer; MemoryLease deliberately skips a
        /// zero-byte drop, so that wrapper cannot falsify this counter itself.
        pub fn probe_zero_release(&self) {
            onnx_runtime_memory_governor::LeaseAccounting::release(
                self.0.as_ref(),
                onnx_runtime_memory_api::Tier::Host,
                0,
            );
        }
        pub fn claims(&self) -> usize {
            self.0.claims.load(std::sync::atomic::Ordering::Relaxed)
        }
        pub fn releases(&self) -> usize {
            self.0.releases.load(std::sync::atomic::Ordering::Relaxed)
        }
        pub fn weight_memory(
            &self,
            holder: onnx_runtime_memory_governor::HolderId,
        ) -> crate::DerivedWeightMemory {
            crate::DerivedWeightMemory::governed(self, holder).unwrap()
        }
    }
    impl onnx_runtime_memory_governor::LeaseAccounting for RecordingBooks {
        fn authority_id(&self) -> Option<onnx_runtime_memory_governor::MemoryAuthorityId> {
            Some(onnx_runtime_memory_governor::MemoryGovernor::authority_id(
                &self.governor,
                onnx_runtime_memory_api::Tier::Host,
            ))
        }
        fn try_claim(
            &self,
            tier: onnx_runtime_memory_api::Tier,
            bytes: u64,
            role: onnx_runtime_memory_api::MemoryRole,
        ) -> std::result::Result<(), onnx_runtime_memory_api::MemoryError> {
            self.claims
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            self.governor.ledger().try_claim(tier, bytes, role)
        }
        fn release(&self, tier: onnx_runtime_memory_api::Tier, bytes: u64) {
            self.releases
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            onnx_runtime_memory_governor::LeaseAccounting::release(
                self.governor.ledger().as_ref(),
                tier,
                bytes,
            );
        }
    }
    impl onnx_runtime_memory_governor::MemoryGovernor for RecordingGovernor {
        fn authority_id(
            &self,
            tier: onnx_runtime_memory_api::Tier,
        ) -> onnx_runtime_memory_governor::MemoryAuthorityId {
            self.0.governor.authority_id(tier)
        }
        fn reserve(
            &self,
            tier: onnx_runtime_memory_api::Tier,
            bytes: u64,
            role: onnx_runtime_memory_api::MemoryRole,
            holder: onnx_runtime_memory_governor::HolderId,
        ) -> std::result::Result<
            onnx_runtime_memory_governor::MemoryLease,
            onnx_runtime_memory_api::MemoryError,
        > {
            onnx_runtime_memory_governor::LeaseAccounting::try_claim(
                self.0.as_ref(),
                tier,
                bytes,
                role,
            )?;
            Ok(onnx_runtime_memory_governor::MemoryLease::new(
                tier,
                bytes,
                role,
                holder,
                self.0.clone(),
            ))
        }
        fn available(&self, tier: onnx_runtime_memory_api::Tier) -> u64 {
            self.0.governor.available(tier)
        }
        fn used(&self, tier: onnx_runtime_memory_api::Tier) -> u64 {
            self.0.governor.used(tier)
        }
        fn pressure_registry(
            &self,
            tier: onnx_runtime_memory_api::Tier,
        ) -> Option<onnx_runtime_memory_governor::PressureRegistry> {
            self.0.governor.pressure_registry(tier)
        }
    }

    /// A dense f32 buffer plus the shape/stride metadata a view needs.
    #[derive(Debug)]
    pub struct Owned {
        pub bytes: Vec<u8>,
        pub shape: Vec<usize>,
        pub strides: Vec<i64>,
        pub dtype: DataType,
    }

    impl Owned {
        pub fn f32(shape: &[usize], data: &[f32]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::Float32,
            }
        }

        pub fn f64(shape: &[usize], data: &[f64]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let mut bytes = Vec::with_capacity(data.len() * 8);
            for v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::Float64,
            }
        }

        pub fn i64(shape: &[usize], data: &[i64]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let mut bytes = Vec::with_capacity(data.len() * 8);
            for v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::Int64,
            }
        }

        pub fn i32(shape: &[usize], data: &[i32]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let mut bytes = Vec::with_capacity(data.len() * 4);
            for v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::Int32,
            }
        }

        /// An f16 buffer built by rounding `data` (given in f32) to half.
        pub fn f16(shape: &[usize], data: &[f32]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let mut bytes = Vec::with_capacity(data.len() * 2);
            for &v in data {
                bytes.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
            }
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::Float16,
            }
        }

        /// An f16 buffer built from raw 16-bit patterns (for adversarial
        /// NaN/inf/denormal cases that must survive without f32-reinterpret).
        pub fn f16_bits(shape: &[usize], bits: &[u16]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let mut bytes = Vec::with_capacity(bits.len() * 2);
            for &b in bits {
                bytes.extend_from_slice(&b.to_le_bytes());
            }
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::Float16,
            }
        }

        /// A bf16 buffer built by rounding `data` (given in f32) to bfloat16.
        pub fn bf16(shape: &[usize], data: &[f32]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let mut bytes = Vec::with_capacity(data.len() * 2);
            for &v in data {
                bytes.extend_from_slice(&half::bf16::from_f32(v).to_le_bytes());
            }
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::BFloat16,
            }
        }

        /// A bf16 buffer built from raw 16-bit patterns.
        pub fn bf16_bits(shape: &[usize], bits: &[u16]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let mut bytes = Vec::with_capacity(bits.len() * 2);
            for &b in bits {
                bytes.extend_from_slice(&b.to_le_bytes());
            }
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::BFloat16,
            }
        }

        /// A u8 buffer.
        pub fn u8(shape: &[usize], data: &[u8]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            Self {
                bytes: data.to_vec(),
                shape: shape.to_vec(),
                strides,
                dtype: DataType::Uint8,
            }
        }

        pub fn bool_(shape: &[usize], data: &[bool]) -> Self {
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            let bytes = data.iter().map(|&b| b as u8).collect();
            Self {
                bytes,
                shape: shape.to_vec(),
                strides,
                dtype: DataType::Bool,
            }
        }

        /// A zero-filled f32 output buffer of `shape`.
        pub fn zeros_f32(shape: &[usize]) -> Self {
            let n: usize = shape.iter().product();
            Self::f32(shape, &vec![0.0; n])
        }

        /// A zero-filled output buffer of `shape` with element type `dtype`.
        pub fn zeros(dtype: DataType, shape: &[usize]) -> Self {
            let n: usize = shape.iter().product();
            let strides = compute_contiguous_strides(shape)
                .expect("fixture shape has representable contiguous strides");
            Self {
                bytes: vec![0u8; dtype.storage_bytes(n)],
                shape: shape.to_vec(),
                strides,
                dtype,
            }
        }

        /// Override strides/shape to expose the same bytes as a strided view
        /// (e.g. a transpose without copying).
        pub fn with_view(mut self, shape: &[usize], strides: &[i64]) -> Self {
            self.shape = shape.to_vec();
            self.strides = strides.to_vec();
            self
        }

        pub fn view(&self) -> TensorView<'_> {
            TensorView::new(
                DevicePtr(self.bytes.as_ptr() as *const std::ffi::c_void),
                self.dtype,
                &self.shape,
                &self.strides,
                DeviceId::cpu(),
            )
        }

        pub fn view_mut(&mut self) -> TensorMut<'_> {
            TensorMut::new(
                DevicePtrMut(self.bytes.as_mut_ptr() as *mut std::ffi::c_void),
                self.dtype,
                &self.shape,
                &self.strides,
                DeviceId::cpu(),
            )
        }

        pub fn to_f32(&self) -> Vec<f32> {
            self.bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        pub fn to_f64(&self) -> Vec<f64> {
            self.bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| f64::from_le_bytes(*c))
                .collect()
        }

        pub fn to_i64(&self) -> Vec<i64> {
            self.bytes
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c))
                .collect()
        }

        pub fn to_i32(&self) -> Vec<i32> {
            self.bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect()
        }

        pub fn to_bool(&self) -> Vec<bool> {
            self.bytes.iter().map(|&b| b != 0).collect()
        }

        /// Widen an f16 buffer to f32 for comparison.
        pub fn to_f16_as_f32(&self) -> Vec<f32> {
            self.bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::f16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()
        }

        /// The raw 16-bit patterns of an f16/bf16 buffer (to assert no
        /// f32-reinterpret corruption of NaN/inf/denormal inputs).
        pub fn to_u16_bits(&self) -> Vec<u16> {
            self.bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect()
        }

        /// Widen a bf16 buffer to f32 for comparison.
        pub fn to_bf16_as_f32(&self) -> Vec<f32> {
            self.bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| half::bf16::from_le_bytes([c[0], c[1]]).to_f32())
                .collect()
        }

        pub fn to_u8(&self) -> Vec<u8> {
            self.bytes.clone()
        }
    }
}

#[cfg(test)]
mod tests {

    #[test]
    fn dsa_index_select_advertises_exact_mixed_edge_dtypes() {
        let dtypes = supported_dtypes_for_op("DsaIndexSelect", onnx_runtime_ir::RUNTIME_DOMAIN);
        assert_eq!(
            dtypes,
            &[
                DataType::Float32,
                DataType::Float16,
                DataType::BFloat16,
                DataType::Int64,
            ]
        );

        let constraints =
            input_dtype_constraints_for_op("DsaIndexSelect", onnx_runtime_ir::RUNTIME_DOMAIN);
        assert_eq!(constraints.len(), 4);
        assert_eq!(constraints[0], (0, FLOAT_COMPUTE_DTYPES));
        assert_eq!(constraints[1], (1, FLOAT_COMPUTE_DTYPES));
        assert_eq!(constraints[2], (2, FLOAT_COMPUTE_DTYPES));
        assert_eq!(constraints[3], (3, F32_ONLY));

        assert_eq!(
            output_dtype_constraints_for_op("DsaIndexSelect", onnx_runtime_ir::RUNTIME_DOMAIN),
            &[(0, I64_ONLY)]
        );
    }

    /// The plugin EP's node filter refuses a node unless *every* input and
    /// output dtype appears in this list, so a list written from the compute
    /// dtype alone silently excludes the whole op. `MatMulNBits` carries a
    /// `uint8` packed weight, an optional `uint8` zero-point and an optional
    /// `int32` `g_idx` alongside its float activation.
    #[test]
    fn matmul_nbits_advertises_its_quantized_edge_dtypes() {
        let dtypes = supported_dtypes_for_op("MatMulNBits", "com.microsoft");
        for required in [
            DataType::Float32,
            DataType::Float16,
            DataType::BFloat16,
            DataType::Uint8,
            DataType::Int32,
        ] {
            assert!(
                dtypes.contains(&required),
                "MatMulNBits must advertise {required:?}; without it the plugin EP's \
                 dtype filter drops every node and ORT runs the op instead"
            );
        }
    }

    /// Same trap, other quantized matmul: `QLinearMatMul` mixes `uint8`/`int8`
    /// operands with `float` scales.
    #[test]
    fn qlinear_matmul_advertises_its_quantized_edge_dtypes() {
        let dtypes = supported_dtypes_for_op("QLinearMatMul", "");
        for required in [DataType::Float32, DataType::Uint8, DataType::Int8] {
            assert!(
                dtypes.contains(&required),
                "QLinearMatMul must advertise {required:?}"
            );
        }
    }

    #[test]
    fn dft_advertises_floating_signal_output_and_integer_control_roles() {
        assert_eq!(supported_dtypes_for_op("DFT", ""), DFT_DTYPES);
        assert_eq!(
            input_dtype_constraints_for_op("DFT", ""),
            [(0, FLOAT_DTYPES), (1, INDEX_DTYPES), (2, I64_ONLY),]
        );
        assert_eq!(
            output_dtype_constraints_for_op("DFT", ""),
            [(0, FLOAT_DTYPES)]
        );
    }

    #[test]
    fn stft_advertises_only_its_f32_compute_and_scalar_edge_dtypes() {
        let dtypes = supported_dtypes_for_op("STFT", "");
        assert_eq!(dtypes, STFT_DTYPES);
        assert!(!dtypes.contains(&DataType::Float64));

        let slots = input_dtype_constraints_for_op("STFT", "");
        assert_eq!(slots[0], (0, FLOAT_COMPUTE_DTYPES));
        assert_eq!(slots[1], (1, INDEX_DTYPES));
        assert_eq!(slots[2], (2, FLOAT_COMPUTE_DTYPES));
        assert_eq!(slots[3], (3, INDEX_DTYPES));
    }

    #[test]
    fn nms_advertises_exact_mixed_edge_dtypes() {
        assert_eq!(supported_dtypes_for_op("NonMaxSuppression", ""), NMS_DTYPES);
        assert_eq!(
            input_dtype_constraints_for_op("NonMaxSuppression", ""),
            [
                (0, F32_ONLY),
                (1, F32_ONLY),
                (2, I64_ONLY),
                (3, F32_ONLY),
                (4, F32_ONLY),
            ]
        );
    }

    use super::*;
    use crate::strided::view_in_bounds;
    use testutil::Owned;

    #[cfg(not(feature = "ops-cnn"))]
    #[test]
    fn minimal_registry_excludes_deselected_cnn_group() {
        use onnx_runtime_operator_selection::CPU_OPERATOR_CATALOG;

        let registry = build_cpu_registry().unwrap();
        assert!(registry.lookup("MatMul", "ai.onnx", 21).is_some());
        for entry in CPU_OPERATOR_CATALOG
            .iter()
            .filter(|entry| entry.group.feature == "ops-cnn")
        {
            assert!(
                registry
                    .lookup(entry.op_type, entry.domain, entry.since_version)
                    .is_none(),
                "{}::{} should be excluded without ops-cnn",
                entry.domain,
                entry.op_type
            );
        }
    }

    #[test]
    fn shared_numeric_accessors_accept_unaligned_origins_and_strides() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;

        let floats = [f32::from_bits(0x7fc0_1234), -0., -3.5];
        for dtype in [DataType::Float32, DataType::Int32, DataType::Int64] {
            let encoded: Vec<Vec<u8>> = match dtype {
                DataType::Float32 => floats.iter().map(|v| v.to_le_bytes().to_vec()).collect(),
                DataType::Int32 => [-7i32, 0, 99]
                    .iter()
                    .map(|v| v.to_le_bytes().to_vec())
                    .collect(),
                _ => [-7i64, 0, 99]
                    .iter()
                    .map(|v| v.to_le_bytes().to_vec())
                    .collect(),
            };
            let size = dtype.byte_size();
            for stride in [1i64, 2, -2] {
                let strides = [stride];
                for offset in [0, size] {
                    // Aligned backing + one byte establishes misalignment even
                    // under allocators that normally overalign small objects.
                    let mut backing = [0u64; 8];
                    let len = std::mem::size_of_val(&backing);
                    // SAFETY: unique byte access to live all-bits-valid u64 storage.
                    let bytes = unsafe {
                        std::slice::from_raw_parts_mut(backing.as_mut_ptr().cast::<u8>(), len)
                    };
                    bytes.fill(0xa5);
                    let origin = offset + if stride < 0 { 4 * size } else { 0 };
                    let positions: Vec<usize> = (0..3)
                        .map(|i| (1 + origin) as isize + i * stride as isize * size as isize)
                        .map(|i| i as usize)
                        .collect();
                    let mut touched = vec![false; bytes.len()];
                    for (&start, value) in positions.iter().zip(&encoded) {
                        bytes[start..start + size].copy_from_slice(value);
                        touched[start..start + size].fill(true);
                    }
                    {
                        let view = TensorView::new(
                            DevicePtr(bytes.as_ptr().wrapping_add(1).cast()),
                            dtype,
                            &[3],
                            &strides,
                            DeviceId::cpu(),
                        )
                        .with_byte_offset(origin);
                        if dtype == DataType::Float32 {
                            assert_eq!(
                                to_dense_f32(&view)
                                    .unwrap()
                                    .iter()
                                    .map(|v| v.to_bits())
                                    .collect::<Vec<_>>(),
                                floats.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
                            );
                        } else {
                            assert_eq!(to_dense_i64(&view).unwrap(), [-7, 0, 99]);
                        }
                    }
                    if dtype == DataType::Float32 {
                        for &start in &positions {
                            bytes[start..start + size].fill(0);
                        }
                        let mut out = TensorMut::new(
                            DevicePtrMut(bytes.as_mut_ptr().wrapping_add(1).cast()),
                            dtype,
                            &[3],
                            &strides,
                            DeviceId::cpu(),
                        )
                        .with_byte_offset(origin);
                        write_dense_f32(&mut out, &floats).unwrap();
                        for (&start, value) in positions.iter().zip(&encoded) {
                            assert_eq!(&bytes[start..start + size], value);
                        }
                    }
                    for (&byte, touched) in bytes.iter().zip(touched) {
                        if !touched {
                            assert_eq!(byte, 0xa5);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn direct_f32_borrow_checks_alignment_but_accepts_empty_byte_storage() {
        use onnx_runtime_ep_api::DevicePtr;
        use onnx_runtime_ir::DeviceId;
        let storage = [0u64; 2];
        let pointer = storage.as_ptr().cast::<u8>().wrapping_add(1);
        let view = TensorView::new(
            DevicePtr(pointer.cast()),
            DataType::Float32,
            &[1],
            &[1],
            DeviceId::cpu(),
        );
        let error = contiguous_f32_slice(&view).unwrap_err().to_string();
        assert!(
            error.contains("aligned element origin") && error.contains("owned conversion"),
            "{error}"
        );
        let empty = TensorView::new(
            DevicePtr(pointer.cast()),
            DataType::Float32,
            &[0],
            &[1],
            DeviceId::cpu(),
        );
        assert!(contiguous_f32_slice(&empty).unwrap().is_empty());
        let floats = [1f32, 2.];
        let aligned = TensorView::new(
            DevicePtr(floats.as_ptr().cast()),
            DataType::Float32,
            &[2],
            &[1],
            DeviceId::cpu(),
        );
        let borrowed = contiguous_f32_slice(&aligned).unwrap();
        assert_eq!(borrowed.as_ptr(), floats.as_ptr());
        assert_eq!(borrowed, floats);
    }

    #[test]
    fn dense_roundtrip_contiguous() {
        let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]);
        let v = a.view();
        assert_eq!(to_dense_f32(&v).unwrap(), vec![1., 2., 3., 4., 5., 6.]);
    }

    #[test]
    fn dense_reads_transposed_view() {
        // Backing [2,3] row-major; expose as transposed [3,2] with strides [1,3].
        let a = Owned::f32(&[2, 3], &[1., 2., 3., 4., 5., 6.]).with_view(&[3, 2], &[1, 3]);
        let v = a.view();
        // Transpose of [[1,2,3],[4,5,6]] is [[1,4],[2,5],[3,6]].
        assert_eq!(to_dense_f32(&v).unwrap(), vec![1., 4., 2., 5., 3., 6.]);
    }

    #[test]
    fn write_dense_contiguous_bulk_copies() {
        // Contiguous output takes the bulk-copy fast path.
        let mut backing = Owned::f32(&[2, 3], &[0.0; 6]);
        let mut out = backing.view_mut();
        write_dense_f32(&mut out, &[1., 2., 3., 4., 5., 6.]).unwrap();
        assert_eq!(backing.to_f32(), vec![1., 2., 3., 4., 5., 6.]);
    }

    /// Transcription of the pre-bulk-copy `to_dense_bytes` body: the
    /// per-element strided walk with no contiguity fast path. This is the
    /// oracle the bulk-copy path must reproduce byte for byte.
    fn to_dense_bytes_via_strided_walk(view: &TensorView) -> Vec<u8> {
        let esize = elem_size(view.dtype).unwrap();
        let n = numel(view.shape);
        let mut out = vec![0u8; n * esize];
        if n == 0 {
            return out;
        }
        let origin = view.data_ptr::<u8>();
        let mut idx = vec![0usize; view.shape.len()];
        let mut w = 0usize;
        loop {
            let byte_off = elem_offset(view.strides, &idx) * esize as isize;
            // SAFETY: same in-shape, in-bounds read as the production walk.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    origin.offset(byte_off),
                    out.as_mut_ptr().add(w),
                    esize,
                );
            }
            w += esize;
            if !next_index(view.shape, &mut idx) {
                break;
            }
        }
        out
    }

    #[test]
    fn to_dense_bytes_bulk_copy_matches_the_strided_walk() {
        // The contiguous fast path must be byte-identical to the walk it
        // replaces. Odd dimensions and a rank-3 shape exercise the carry chain;
        // the payload spans the full `u8` range so a truncation or sign bug
        // could not hide.
        for shape in [
            vec![7usize],
            vec![3, 5],
            vec![2, 3, 7],
            vec![1, 41],
            vec![41, 1],
        ] {
            let n: usize = shape.iter().product();
            let data: Vec<u8> = (0..n).map(|i| (i.wrapping_mul(37) % 256) as u8).collect();
            let owned = Owned::u8(&shape, &data);
            let view = owned.view();
            assert!(view.is_contiguous(), "{shape:?} should be contiguous");
            assert_eq!(
                to_dense_bytes(&view).unwrap(),
                to_dense_bytes_via_strided_walk(&view),
                "bulk copy diverged from the strided walk for {shape:?}"
            );
            assert_eq!(to_dense_bytes(&view).unwrap(), data, "payload changed");
        }
    }

    #[test]
    fn to_dense_bytes_still_gathers_a_strided_view() {
        // Backing [2,3] row-major exposed as transposed [3,2] with strides
        // [1,3]: not contiguous, so the fast path must be skipped and the
        // gather must still apply the strides. Without this the fast path could
        // be reached unconditionally and every test above would still pass.
        let owned = Owned::u8(&[2, 3], &[1, 2, 3, 4, 5, 6]).with_view(&[3, 2], &[1, 3]);
        let view = owned.view();
        assert!(!view.is_contiguous());
        assert_eq!(to_dense_bytes(&view).unwrap(), vec![1, 4, 2, 5, 3, 6]);
        assert_eq!(
            to_dense_bytes(&view).unwrap(),
            to_dense_bytes_via_strided_walk(&view)
        );
    }

    #[test]
    fn to_dense_bytes_reads_multi_byte_elements_whole() {
        // `esize > 1` is where a byte/element unit mix-up in the bulk copy
        // shows up: it must copy `n * esize` bytes, not `n`.
        let data: Vec<i64> = vec![-1, 0, i64::MAX, i64::MIN, 7, -9];
        let owned = Owned::i64(&[2, 3], &data);
        let view = owned.view();
        let dense = to_dense_bytes(&view).unwrap();
        assert_eq!(dense.len(), 6 * 8);
        assert_eq!(dense, to_dense_bytes_via_strided_walk(&view));
        assert_eq!(dense, owned.bytes);
    }

    #[test]
    fn write_dense_bytes_bulk_copy_and_scatter_agree_with_their_layouts() {
        // The same payload written through a contiguous output (fast path) and
        // through a transposed output (strided scatter) must land in storage
        // the way each layout dictates, so the fast path cannot be taken
        // unconditionally.
        let payload: Vec<u8> = (1..=6u8).collect();

        let mut contiguous = Owned::u8(&[2, 3], &[0; 6]);
        write_dense_bytes(&mut contiguous.view_mut(), &payload).unwrap();
        assert_eq!(contiguous.bytes, payload);

        let mut strided = Owned::u8(&[2, 3], &[0; 6]).with_view(&[3, 2], &[1, 3]);
        write_dense_bytes(&mut strided.view_mut(), &payload).unwrap();
        assert_eq!(strided.bytes, vec![1, 3, 5, 2, 4, 6]);
    }

    #[test]
    fn write_dense_bytes_round_trips_multi_byte_elements() {
        let data: Vec<i64> = vec![-1, 0, i64::MAX, i64::MIN, 7, -9];
        let source = Owned::i64(&[2, 3], &data);
        let dense = to_dense_bytes(&source.view()).unwrap();

        let mut sink = Owned::i64(&[2, 3], &[0; 6]);
        write_dense_bytes(&mut sink.view_mut(), &dense).unwrap();
        assert_eq!(sink.to_i64(), data);
        assert_eq!(sink.bytes, source.bytes);
    }

    #[test]
    fn to_dense_bytes_honors_a_nonzero_byte_offset() {
        // The fast path must read from the *element origin*
        // (`data + byte_offset`), not from the allocation base. `Owned::view`
        // builds a zero-offset view, so construct the offset view directly.
        // Both paths route through `data_ptr`, but nothing else here pins that
        // down for the bulk copy.
        let backing = Owned::u8(&[6], &[10, 20, 30, 40, 50, 60]);
        let shape = [3usize];
        let strides = [1i64];
        let mut view = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(backing.bytes.as_ptr() as *const std::ffi::c_void),
            DataType::Uint8,
            &shape,
            &strides,
            onnx_runtime_ir::DeviceId::cpu(),
        );
        view.byte_offset = 2;
        assert!(view.is_contiguous());
        assert_eq!(to_dense_bytes(&view).unwrap(), vec![30, 40, 50]);
        assert_eq!(
            to_dense_bytes(&view).unwrap(),
            to_dense_bytes_via_strided_walk(&view)
        );
    }

    #[test]
    fn to_dense_bytes_handles_a_rank_zero_scalar() {
        // `numel([]) == 1` and `is_contiguous([], [])` is true, so a scalar
        // takes the fast path with `n * esize == esize`.
        let owned = Owned::i64(&[], &[-7]);
        let view = owned.view();
        assert!(view.is_contiguous());
        let dense = to_dense_bytes(&view).unwrap();
        assert_eq!(dense.len(), 8);
        assert_eq!(dense, to_dense_bytes_via_strided_walk(&view));

        let mut sink = Owned::i64(&[], &[0]);
        write_dense_bytes(&mut sink.view_mut(), &dense).unwrap();
        assert_eq!(sink.to_i64(), vec![-7]);
    }

    #[test]
    fn write_dense_strided_matches_logical_order() {
        // Backing [2,3] row-major exposed as transposed [3,2] with strides
        // [1,3] so the write must scatter through the non-contiguous stride
        // walk. `to_f32` reads raw storage order to confirm the scatter.
        let mut backing = Owned::f32(&[2, 3], &[0.0; 6]).with_view(&[3, 2], &[1, 3]);
        let mut out = backing.view_mut();
        // Logical [[1,2],[3,4],[5,6]] over strides [1,3] lands in storage as
        // [1,3,5, 2,4,6].
        write_dense_f32(&mut out, &[1., 2., 3., 4., 5., 6.]).unwrap();
        assert_eq!(backing.to_f32(), vec![1., 3., 5., 2., 4., 6.]);
    }

    #[cfg(feature = "full")]
    #[test]
    fn registry_has_all_phase1_ops() {
        let reg = build_cpu_registry().unwrap();
        // Every Phase-1 op has at least one factory at the current opset.
        // `Softmax` is registered twice (legacy v1 + per-axis
        // v13), and `LayerNormalization`, `FusedMatMulBias`, `FusedGemm`,
        // `FusedAttention` and the fused exact-GELU `Gelu` add contrib
        // (`com.microsoft`) entries. Standard `ai.onnx::Attention` is registered
        // at opsets 23, 24 and 25 (three default-domain entries not in
        // `PHASE1_OPS`). The standard LLM primitives `Gelu` (opset 20),
        // `RMSNormalization` (23), `RotaryEmbedding` (23) and `Swish` (24) add
        // four more default-domain entries not in `PHASE1_OPS`; `Softmax` and
        // `LogSoftmax` each have a legacy and an opset-13 entry. Five contrib
        // (`com.microsoft`) fused transformer entries (BiasGelu, FastGelu,
        // QuickGelu, Silu, SkipLayerNormalization, SimplifiedLayerNormalization,
        // SkipSimplifiedLayerNormalization) add seven more; `MoE`, `QMoE`, and
        // `GroupQueryAttention` add one contrib entry each.
        // QuantizeLinear and DequantizeLinear each add six versioned entries,
        // while DynamicQuantizeLinear and QLinearMatMul add one each
        // (twenty-nine over the
        // op-name count). Pooling adds fourteen more versioned entries: six each
        // for AveragePool and MaxPool, plus the two global pool operators, for
        // forty-two over the op-name count. ScatterElements also has distinct
        // opset-11 and opset-16 registrations. BatchNormalization,
        // InstanceNormalization and PRelu add one registration each, while
        // GroupNormalization adds opset-18 and opset-21 entries, for forty-seven
        // registrations over the Phase-1 op-name count in total. ScatterND has
        // opset-11, -16, and -18 entries, adding two more.
        // ReduceLogSumExp adds a separate opset-18 axes-input registration.
        // BitwiseAnd,
        // BitwiseOr, BitwiseXor, BitwiseNot, and Hardmax add five more.
        // MatMulNBits, BlockQuantizedMatMul, BlockQuantizedMoE, IndexShare,
        // DsaIndexSelect (the GLM-5.2 DSA query-dependent index-selection
        // counterpart to IndexShare),
        // VarlenAttention, PackedVarlenAttention, PackedMultiHeadAttention,
        // SparseKvGather, CompressedSparseAttention, and GroupQueryAttention add
        // private/contrib registrations.
        // CumProd and the three standard window generators add four more
        // default-domain entries beyond the original Phase-1 set.
        // GridSample has separate opset-16 and opset-20 registrations.
        // `CausalConvWithState` and `LinearAttention` (Qwen3.5 hybrid
        // linear-attention primitives) add two more contrib entries, and
        // `LinearAttention` is additionally registered under the standard ONNX
        // domain (onnx/onnx#7689), reusing the same kernel, for one more entry.
        // `GatherBlockQuantized` (block-quantized embedding gather) adds one,
        // the `com.microsoft::RotaryEmbedding` contrib alias adds one,
        // `com.microsoft::MultiHeadAttention` (separate-QKV SDPA) adds one, and
        // `com.microsoft::Attention` (packed-QKV SDPA) adds one.
        // Standard Conv is registered twice so schema-governed descriptors can
        // Conv is registered twice so schema-governed plugin descriptors can
        // advertise opsets 1-21 and 22+ accurately. Standalone execution uses
        // the same factory for both ranges and may accept additional
        // kernel-supported dtypes when the operator semantics are unchanged.
        // `IsNaN` (opset-9 float NaN predicate) adds one default-domain entry.
        // `TensorScatter` (opset-24 KV-cache update) adds one more, and the
        // standard-domain `CausalConvWithState` (opsets 27 and 29) adds two alongside
        // its `com.microsoft` spelling.
        // `STFT` and `DequantizePacked` each add a standard-domain registration.
        // The EP-owned affine and GGUF Gather and grouped-projection fusions each add one.
        // DeformConv and MaxRoiPool each add two schema-version entries.
        // Opset 29 adds the three indexing revisions; ScatterElements also
        // gets a distinct opset 18 registration for max/min.
        // Opset-28 Cast, standalone Celu, and standalone Mod each add one registration.
        // MeanVarianceNormalization-29 adds one registration.
        // Cast and CastLike each add FP8 registrations at opsets 19 and 24.
        // Opset-29 LinearAttention adds one standalone registration.
        // Standalone QLinearMatMul-21 adds one registration.
        // RNN, GRU, and LSTM each have separate opset-14-through-21 and opset-22 registrations.
        // HammingWindow adds an opset-29 registration with alpha/beta defaults (0.54/0.46).
        // The four random generators each have a second (opset-22) revision.
        // NegativeLogLikelihoodLoss adds opset 12, 13, and 22 entries.
        // Det and ReverseSequence add one registration each, while MaxUnpool
        // adds three schema-version registrations.
        // Contrib CDist and Inverse each add one registration, and the eight
        // pkg.torch.aten linalg ops add eight more.
        // The typed softmax-first routed-MoE fusion adds one runtime-domain
        // registration beyond the previously counted private routed-MoE entry.
        // PackedMatMul adds a private packed dense projection.
        assert_eq!(
            reg.keys()
                .filter(|key| {
                    key.domain == onnx_runtime_ir::RUNTIME_DOMAIN
                        && key.op_type == onnx_runtime_ir::routed_moe::softmax_first::OP
                })
                .map(|key| key.since_version)
                .collect::<Vec<_>>(),
            [1],
        );
        assert_eq!(
            reg.len(),
            PHASE1_OPS.len()
                + 173
                + 9 // Fixed pkg.gguf movement, selection, geometry and backward ops.
                + onnx_runtime_ir::ai_ggml::reduction::Reduction::ALL.len()
                + onnx_runtime_ir::ai_ggml::normalization::Kind::ALL.len()
                + onnx_runtime_ir::ai_ggml::unary::Kind::ALL
                    .iter()
                    .filter(|kind| !kind.direct())
                    .count()
                + onnx_runtime_ir::roi_align::VERSIONS.len()
                + onnx_runtime_ep_api::reverse_sequence::VERSIONS.len()
                + onnx_runtime_ep_api::negative_log_likelihood_loss::VERSIONS.len()
        );
        for op in PHASE1_OPS {
            let since = reg
                .earliest_since_version(op, "")
                .unwrap_or_else(|| panic!("no standard-domain registration for {op}"));
            let opset = 21.max(since);
            assert!(
                reg.lookup(op, "", opset).is_some(),
                "missing factory for {op} at opset {opset}"
            );
        }
        // Softmax selects legacy at opset ≤ 12 and per-axis at opset ≥ 13.
        assert!(reg.lookup("Softmax", "", 12).is_some());
        assert!(reg.lookup("Softmax", "", 13).is_some());
        assert!(reg.lookup("LogSoftmax", "", 12).is_some());
        assert!(reg.lookup("LogSoftmax", "", 13).is_some());
        assert!(reg.lookup("ReduceLogSumExp", "", 17).is_some());
        assert!(reg.lookup("ReduceLogSumExp", "", 18).is_some());
        assert!(reg.lookup("CumSum", "", 14).is_some());
        assert!(reg.lookup("CumProd", "", 26).is_some());
        assert!(reg.lookup("BitCast", "", 25).is_none());
        assert!(reg.lookup("BitCast", "", 26).is_some());
        assert!(reg.lookup("HannWindow", "", 17).is_some());
        assert!(reg.lookup("HammingWindow", "", 17).is_some());
        assert!(reg.lookup("BlackmanWindow", "", 17).is_some());
        assert!(reg.lookup("DFT", "", 17).is_some());
        assert!(reg.lookup("STFT", "", 17).is_some());
        assert!(reg.lookup("Conv", "", 22).is_some());
        assert!(reg.lookup("AveragePool", "", 22).is_some());
        assert!(reg.lookup("MaxPool", "", 22).is_some());
        assert!(reg.lookup("LpPool", "", 18).is_some());
        assert!(reg.lookup("GlobalLpPool", "", 2).is_some());
        assert!(reg.lookup("SpaceToDepth", "", 13).is_some());
        assert!(reg.lookup("Split", "", 18).is_some());
        assert!(reg.lookup("Unique", "", 11).is_some());
        assert!(reg.lookup("Dropout", "", 13).is_some());
        assert!(reg.lookup("Dropout", "", 22).is_some());
        assert!(reg.lookup("GridSample", "", 16).is_some());
        assert!(reg.lookup("GridSample", "", 20).is_some());
        assert!(reg.lookup("Resize", "", 10).is_some());
        assert!(reg.lookup("Resize", "", 25).is_some());
        assert!(reg.lookup("ConvTranspose", "", 22).is_some());
        assert!(reg.lookup("ScatterND", "", 18).is_some());
        assert!(reg.lookup("QLinearMatMul", "", 10).is_some());
        assert!(reg.lookup("MatMulNBits", "com.microsoft", 1).is_some());
        assert!(reg.lookup("QMoE", "com.microsoft", 1).is_some());
        assert_eq!(onnx_runtime_ir::RUNTIME_DOMAIN, "pkg.nxrt._private");
        for key in reg
            .keys()
            .filter(|key| key.domain == onnx_runtime_ir::RUNTIME_DOMAIN)
        {
            assert!(
                reg.lookup(&key.op_type, "pkg.nxrt", key.since_version)
                    .is_none(),
                "old private domain must not alias {} at opset {}",
                key.op_type,
                key.since_version
            );
        }
        assert!(reg.lookup("MoE", "com.microsoft", 1).is_some());
        assert!(reg.lookup("GroupedMatMul", "", 29).is_some());
        assert!(
            reg.lookup("BlockQuantizedMatMul", onnx_runtime_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(
            reg.lookup(
                block_quantized_fused::OP_MULTI,
                onnx_runtime_ir::RUNTIME_DOMAIN,
                1
            )
            .is_some()
        );
        assert!(
            reg.lookup(
                block_quantized_fused::OP_SWIGLU,
                onnx_runtime_ir::RUNTIME_DOMAIN,
                1
            )
            .is_some()
        );
        assert!(
            reg.lookup(
                block_quantized_fused::OP_SHORTCONV,
                onnx_runtime_ir::RUNTIME_DOMAIN,
                1
            )
            .is_some()
        );
        assert!(
            reg.lookup("BlockQuantizedMoE", onnx_runtime_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(
            reg.lookup("IndexShare", onnx_runtime_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(
            reg.lookup("VarlenAttention", onnx_runtime_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(
            reg.lookup("PackedVarlenAttention", onnx_runtime_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(
            reg.lookup("PackedMultiHeadAttention", "com.microsoft", 1)
                .is_some()
        );
        assert!(
            reg.lookup("SparseKvGather", onnx_runtime_ir::RUNTIME_DOMAIN, 1)
                .is_some()
        );
        assert!(
            reg.lookup(
                "CompressedSparseAttention",
                onnx_runtime_ir::RUNTIME_DOMAIN,
                1
            )
            .is_some()
        );
        assert!(reg.lookup("Conv", "", 21).is_some());
        assert!(
            reg.lookup("GroupQueryAttention", "com.microsoft", 1)
                .is_some()
        );
        assert!(
            reg.lookup("MultiHeadAttention", "com.microsoft", 1)
                .is_some()
        );
        assert!(
            reg.lookup("CausalConvWithState", "com.microsoft", 1)
                .is_some()
        );
        assert!(reg.lookup("LinearAttention", "com.microsoft", 1).is_some());
        for op in ["LinearAttention", "CausalConvWithState"] {
            assert!(!reg.supports(op, "", 26));
            assert!(reg.supports(op, "ai.onnx", 28));
            assert!(reg.supports(op, "", 29));
            assert!(reg.lookup(op, "", 29).is_some());
        }
        assert!(
            reg.lookup("GatherBlockQuantized", "com.microsoft", 1)
                .is_some()
        );
        assert!(reg.lookup("SimplifiedLayerNormalization", "", 21).is_some());
        // The fused contrib-domain LayerNormalization resolves to the same
        // kernel as the standard default-domain op.
        assert!(
            reg.lookup("LayerNormalization", "com.microsoft", 1)
                .is_some()
        );
        assert!(reg.supports("LayerNormalization", "com.microsoft", 1));
        assert!(reg.supports("MatMul", "ai.onnx", 1));
        // The `MatMul + Add` fusion's contrib op now has a CPU kernel.
        assert!(reg.supports("FusedMatMulBias", "com.microsoft", 1));
        // The `MatMul + Add + Relu` fusion's contrib op now has a CPU kernel.
        assert!(reg.supports("FusedGemm", "com.microsoft", 1));
        assert!(reg.lookup("FusedGemm", "com.microsoft", 1).is_some());
        // The exact-GELU fusion's contrib op has a CPU kernel (contrib-only).
        assert!(reg.supports("Gelu", "com.microsoft", 1));
        assert!(reg.supports("MoE", "com.microsoft", 1));
        assert!(reg.lookup("Gelu", "com.microsoft", 1).is_some());
        for op in [
            "BiasGelu",
            "FastGelu",
            "QuickGelu",
            "Silu",
            "SkipLayerNormalization",
            "SimplifiedLayerNormalization",
            "SkipSimplifiedLayerNormalization",
        ] {
            assert!(
                reg.lookup(op, "com.microsoft", 1).is_some(),
                "missing contrib factory for {op}"
            );
        }
        // Standard `ai.onnx::Gelu` (opset 20) is now registered in the default
        // domain; it resolves at opset ≥ 20 but not below its since-version.
        assert!(reg.lookup("Gelu", "", 21).is_some());
        assert!(reg.lookup("Gelu", "", 20).is_some());
        assert!(reg.lookup("Gelu", "", 19).is_none());
        // Standard LLM primitives resolve at/after their since-versions.
        assert!(reg.lookup("RMSNormalization", "", 23).is_some());
        assert!(reg.lookup("RMSNormalization", "", 22).is_none());
        assert!(reg.lookup("BatchNormalization", "", 15).is_some());
        assert!(reg.lookup("BatchNormalization", "", 7).is_some());
        assert!(reg.lookup("BatchNormalization", "", 6).is_none());
        assert!(reg.lookup("InstanceNormalization", "", 6).is_some());
        assert!(reg.lookup("MeanVarianceNormalization", "", 29).is_some());
        assert!(reg.lookup("MeanVarianceNormalization", "", 28).is_none());
        assert!(reg.lookup("GroupNormalization", "", 18).is_some());
        assert!(reg.lookup("GroupNormalization", "", 21).is_some());
        assert!(reg.lookup("GroupNormalization", "", 17).is_none());
        assert!(reg.lookup("PRelu", "", 16).is_some());
        assert!(reg.lookup("PRelu", "", 15).is_none());
        assert!(reg.lookup("LpNormalization", "", 1).is_some());
        assert!(reg.lookup("Selu", "", 6).is_some());
        assert!(reg.lookup("Selu", "", 5).is_none());
        assert!(reg.lookup("ThresholdedRelu", "", 10).is_some());
        assert!(reg.lookup("ThresholdedRelu", "", 9).is_none());
        assert!(reg.lookup("RotaryEmbedding", "", 23).is_some());
        assert!(reg.lookup("RotaryEmbedding", "com.microsoft", 1).is_some());
        for &op in onnx_runtime_ir::linalg_ops::OPS {
            assert!(
                reg.lookup(op, onnx_runtime_ir::linalg_ops::TORCH_ATEN_DOMAIN, 1)
                    .is_some(),
                "missing factory for pkg.torch.aten::{op}"
            );
        }
        assert!(reg.lookup("RotaryEmbedding", "", 22).is_none());
        assert!(reg.lookup("Swish", "", 24).is_some());
        assert!(reg.lookup("Swish", "", 23).is_none());
        // Standard ai.onnx::Attention resolves at opsets 23–26 (default domain
        // and the `ai.onnx` alias), but not below its since-version. Opset 23
        // resolves to the v23 kernel; 24 to v24; 25/26 to v25.
        assert!(reg.lookup("Attention", "", 23).is_some());
        assert!(reg.lookup("Attention", "", 24).is_some());
        assert!(reg.lookup("Attention", "", 25).is_some());
        assert!(reg.lookup("Attention", "", 26).is_some());
        assert!(reg.lookup("Attention", "ai.onnx", 23).is_some());
        assert!(reg.lookup("Attention", "ai.onnx", 26).is_some());
        assert!(reg.lookup("Attention", "", 22).is_none());
        assert!(reg.supports("Attention", "", 23));
    }

    #[test]
    fn dense_read_stays_in_bounds() {
        let a = Owned::f32(&[3, 2], &[1., 4., 2., 5., 3., 6.]);
        let v = a.view();
        view_in_bounds(v.shape, v.strides, v.byte_offset, 4, a.bytes.len()).unwrap();
    }

    // ─── Registry-entry derivation tests ─────────────────────────────────

    /// Shared fixture: build the registry + descriptors once for all
    /// descriptor-related tests, avoiding ~8 redundant full-registry
    /// constructions that inflate peak memory and wall-clock time.
    fn shared_registry_with_descriptors() -> &'static (OpRegistry, Vec<CpuOpDescriptor>) {
        use std::sync::OnceLock;
        static FIXTURE: OnceLock<(OpRegistry, Vec<CpuOpDescriptor>)> = OnceLock::new();
        FIXTURE.get_or_init(|| build_cpu_registry_with_descriptors().unwrap())
    }

    #[test]
    fn build_cpu_registry_with_descriptors_returns_nonempty() {
        let (_reg, descriptors) = shared_registry_with_descriptors();
        assert!(
            descriptors.len() > 100,
            "expected >100 descriptors, got {}",
            descriptors.len()
        );
    }

    #[test]
    fn descriptors_include_add_with_f16_bf16() {
        let (_reg, descriptors) = shared_registry_with_descriptors();
        let add_entries: Vec<_> = descriptors
            .iter()
            .filter(|d| d.op_type == "Add" && d.domain.is_empty())
            .collect();
        assert!(!add_entries.is_empty(), "Add must appear in descriptors");
        for entry in &add_entries {
            assert!(
                entry.supported_dtypes.contains(&DataType::Float16),
                "Add must advertise Float16"
            );
            assert!(
                entry.supported_dtypes.contains(&DataType::BFloat16),
                "Add must advertise BFloat16"
            );
        }
    }

    #[test]
    fn descriptors_include_matmul_with_f16_bf16() {
        let (_reg, descriptors) = shared_registry_with_descriptors();
        let matmul_entries: Vec<_> = descriptors
            .iter()
            .filter(|d| d.op_type == "MatMul" && d.domain.is_empty())
            .collect();
        assert!(
            !matmul_entries.is_empty(),
            "MatMul must appear in descriptors"
        );
        for entry in &matmul_entries {
            assert!(
                entry.supported_dtypes.contains(&DataType::Float16),
                "MatMul must advertise Float16"
            );
            assert!(
                entry.supported_dtypes.contains(&DataType::BFloat16),
                "MatMul must advertise BFloat16"
            );
        }
    }

    #[test]
    fn fail_closed_unknown_op_gets_f32_only() {
        // An op not in our dtype mapping should get only f32.
        let dtypes = supported_dtypes_for_op("TotallyFakeOp", "");
        assert_eq!(dtypes, &[DataType::Float32]);
        assert!(
            !dtypes.contains(&DataType::Float16),
            "unknown op must not advertise Float16"
        );
    }

    #[test]
    fn fail_closed_pkg_nxrt_ops_get_f32_only() {
        let dtypes =
            supported_dtypes_for_op("BlockQuantizedMatMul", onnx_runtime_ir::RUNTIME_DOMAIN);
        assert_eq!(dtypes, &[DataType::Float32]);
    }

    #[test]
    fn descriptors_derived_from_real_registry_not_hand_maintained() {
        // Every plugin-visible registration must have a descriptor.
        //
        // This used to allow a delta of up to 50 and documented CNN ops as the
        // expected difference. That tolerance was hiding a real bug: the plugin
        // builds its `KernelRegistryEntry` list from these descriptors and
        // `node_passes_dtype_filter` fails closed on an op with no entry, so
        // each of the 18 missing ops (`PRelu`, `BatchNormalization`,
        // `InstanceNormalization`, `GroupNormalization`, `Conv`, pooling,
        // `Resize`, ...) was claimed by `supports_op` and then silently handed
        // back to ORT's CPU EP at capability time.
        let provider = crate::CpuExecutionProvider::new().unwrap();
        let reg = provider.registry();
        let (_reg2, descriptors) = shared_registry_with_descriptors();

        let described: std::collections::BTreeSet<(&str, &str, u64)> = descriptors
            .iter()
            .map(|d| (d.op_type.as_str(), d.domain.as_str(), d.since_version))
            .collect();
        let missing: std::collections::BTreeSet<_> = reg
            .keys()
            .filter(|k| {
                !described.contains(&(k.op_type.as_str(), k.domain.as_str(), k.since_version))
            })
            .map(|k| (k.op_type.as_str(), k.domain.as_str(), k.since_version))
            .collect();
        let expected: std::collections::BTreeSet<_> = [
            ("Mod", "", onnx_runtime_ir::modulo::FLOAT_FLOOR_SINCE),
            ("LinearAttention", "", 29),
            ("Cast", "", 19),
            ("Cast", "", 24),
            ("CastLike", "", 19),
            ("CastLike", "", 24),
            (
                "QLinearMatMul",
                "",
                onnx_runtime_ir::qlinear_matmul::HALF_SCALE_SINCE_VERSION,
            ),
            ("Celu", "", 28),
        ]
        .into_iter()
        .chain(
            onnx_runtime_ir::roi_align::VERSIONS
                .into_iter()
                .map(|version| ("RoiAlign", "", version))
                .chain([("DepthToSpace", "", 1), ("SpaceToDepth", "", 1)])
                .chain([("MaxRoiPool", "", 1), ("MaxRoiPool", "", 22)])
                .filter(|_| cfg!(feature = "ops-cnn")),
        )
        .collect();
        assert_eq!(missing, expected);
        assert_eq!(
            descriptors.len() + missing.len(),
            reg.len(),
            "plugin descriptors plus standalone-only entries must match the registry exactly"
        );
    }

    #[test]
    fn bitshift_plugin_descriptor_keeps_open_ended_unsigned_coverage() {
        let (_, descriptors) = shared_registry_with_descriptors();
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
    }

    /// Advertised dtypes must be what the kernel accepts, not a superset.
    ///
    /// The plugin turns these into the `KernelRegistryEntry` dtype filter, so
    /// an over-claim is not harmless: ORT routes the node to us, capability
    /// passes, and it fails at `Run` instead of being declined up front.
    /// `Conv` is the live case -- it computes through MLAS in f32 and
    /// `ConvKernel::execute` rejects f64 outright, so it must advertise
    /// `FLOAT_COMPUTE_DTYPES` and not `FLOAT_DTYPES`.
    #[test]
    fn conv_does_not_advertise_a_dtype_its_kernel_rejects() {
        let dtypes = supported_dtypes_for_op("Conv", "");
        assert!(
            !dtypes.contains(&DataType::Float64),
            "Conv advertises f64 but ConvKernel::execute rejects it: {dtypes:?}"
        );
        for want in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            assert!(dtypes.contains(&want), "Conv must still advertise {want:?}");
        }
    }

    #[test]
    fn conv_descriptors_advertise_bf16_only_from_opset_22() {
        let (_, descriptors) = shared_registry_with_descriptors();
        let conv = descriptors
            .iter()
            .filter(|descriptor| descriptor.domain.is_empty() && descriptor.op_type == "Conv")
            .collect::<Vec<_>>();
        assert_eq!(conv.len(), 2);
        assert_eq!((conv[0].since_version, conv[0].end_version), (1, 21));
        assert_eq!(
            conv[0].supported_dtypes,
            onnx_runtime_ir::conv::SCHEMA_PRE_BF16_DTYPES
        );
        assert_eq!((conv[1].since_version, conv[1].end_version), (22, u64::MAX));
        assert_eq!(conv[1].supported_dtypes, onnx_runtime_ir::conv::DTYPES);
    }

    #[test]
    fn einsum_descriptor_matches_the_canonical_kernel_dtype_contract() {
        let dtypes = supported_dtypes_for_op("Einsum", "");
        assert_eq!(dtypes, ARITH_DTYPES);
        assert!(dtypes.contains(&DataType::BFloat16));
    }

    #[test]
    fn abs_neg_sign_descriptors_advertise_supported_integers() {
        assert_eq!(supported_dtypes_for_op("Abs", ""), ARITH_DTYPES);
        assert_eq!(supported_dtypes_for_op("Sign", ""), ARITH_DTYPES);
        assert_eq!(supported_dtypes_for_op("Neg", ""), SIGNED_ARITH_DTYPES);

        let (_reg, descriptors) = build_cpu_registry_with_descriptors().unwrap();
        let neg = descriptors
            .iter()
            .find(|d| d.domain.is_empty() && d.op_type == "Neg")
            .unwrap();
        assert!(neg.supported_dtypes.contains(&DataType::Int8));
        assert!(neg.supported_dtypes.contains(&DataType::Int16));
        assert!(!neg.supported_dtypes.contains(&DataType::Uint8));

        let sign = descriptors
            .iter()
            .find(|d| d.domain.is_empty() && d.op_type == "Sign")
            .unwrap();
        assert!(sign.supported_dtypes.contains(&DataType::Int16));
        assert!(sign.supported_dtypes.contains(&DataType::Uint8));
    }

    /// The descriptor order is leaked into a `'static` slice handed to ORT, so
    /// it must not depend on hash-map iteration order.
    #[test]
    fn descriptors_are_deterministically_ordered() {
        let (_r, a) = build_cpu_registry_with_descriptors().unwrap();
        let (_r2, b) = build_cpu_registry_with_descriptors().unwrap();
        let key = |d: &CpuOpDescriptor| (d.domain.clone(), d.op_type.clone(), d.since_version);
        assert_eq!(
            a.iter().map(key).collect::<Vec<_>>(),
            b.iter().map(key).collect::<Vec<_>>()
        );
    }

    #[test]
    fn packed_cast_dtypes_do_not_expand_plugin_descriptors() {
        let (registry, descriptors) = build_cpu_registry_with_descriptors().unwrap();
        for opset in [21, 25] {
            assert!(registry.supports("Cast", "", opset));
            assert!(registry.supports("CastLike", "", opset));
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
        assert_eq!(cast_versions, vec![1, 28]);
        assert_eq!(cast_like_versions, vec![15]);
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
                    "CPU ORT plugin descriptor {:?} must not advertise standalone packed dtype {packed:?}",
                    descriptor.op_type
                );
            }
        }
    }

    #[test]
    fn dense_byte_helpers_reject_non_host_and_avoid_empty_shape_overflow() {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};
        use onnx_runtime_ir::DeviceId;

        let gpu_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[2],
            &[1],
            DeviceId::cuda(0),
        );
        let err = to_dense_bytes(&gpu_in).unwrap_err().to_string();
        assert!(err.contains("Host-accessible"), "{err}");

        let mut gpu_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[2],
            &[1],
            DeviceId::cuda(0),
        );
        let err = write_dense_bytes(&mut gpu_out, &[0u8; 8])
            .unwrap_err()
            .to_string();
        assert!(err.contains("Host-accessible"), "{err}");

        // Huge non-zero axes paired with a zero axis must return empty without overflowing.
        let huge = 1usize << (usize::BITS / 2 + 1);
        let empty_shape = [huge, huge, 0];
        let empty_in = TensorView::new(
            DevicePtr(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Float32,
            &empty_shape,
            &[0, 0, 1],
            DeviceId::cpu(),
        );
        assert!(to_dense_bytes(&empty_in).unwrap().is_empty());

        let mut empty_out = TensorMut::new(
            DevicePtrMut(std::ptr::NonNull::<u8>::dangling().as_ptr().cast()),
            DataType::Float32,
            &empty_shape,
            &[0, 0, 1],
            DeviceId::cpu(),
        );
        write_dense_bytes(&mut empty_out, &[]).unwrap();

        // Broadcast view whose materialized byte count exceeds isize::MAX must
        // return a clean error rather than panicking inside `vec!`.
        let mut one = 7u8;
        let giant_shape = [1usize << (usize::BITS - 2), 2];
        let giant = TensorView::new(
            DevicePtr((&raw mut one).cast()),
            DataType::Uint8,
            &giant_shape,
            &[0, 0],
            DeviceId::cpu(),
        );
        let err = to_dense_bytes(&giant).unwrap_err().to_string();
        assert!(err.contains("allocation limit"), "{err}");

        // `to_dense_f32` and `write_dense_f32` share the same host & empty-shape guards.
        assert!(
            to_dense_f32(&gpu_in)
                .unwrap_err()
                .to_string()
                .contains("Host-accessible")
        );
        assert!(
            write_dense_f32(&mut gpu_out, &[0.0, 0.0])
                .unwrap_err()
                .to_string()
                .contains("Host-accessible")
        );
        assert!(to_dense_f32(&empty_in).unwrap().is_empty());
        assert!(contiguous_f32_slice(&empty_in).unwrap().is_empty());
        write_dense_f32(&mut empty_out, &[]).unwrap();
    }
}

mod decoded_projection;
mod packed_bytes;
mod packed_projection;
mod projection_input;
pub(crate) mod routing_workspace;
pub(crate) mod weight_cache;
