//! ORT-style plugin callbacks backed by an explicitly selected ML Drift library.

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use onnx_runtime_ep_api::{
    DeviceBuffer, EpConfig, EpError, ExecutionProvider, Fence, GraphKernelCompiler, Kernel,
    KernelMatch, Result, TensorMut, TensorView, WorkspacePlanning,
};
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::{DataType, DeviceId, DeviceType, Node, Shape, TensorLayout, as_static_shape};

mod affine_grid;
mod affine_quantization;
mod arg_reduce;
mod array_feature_extractor;
mod attention;
mod attention_vjp;
mod axis_math;
mod bit_cast;
mod bitwise;
mod block_fp4_matmul;
mod block_fp_matmul;
mod causal_conv;
mod col2im;
mod compress;
mod deform_conv;
mod det;
mod dft;
mod dropout;
mod einsum;
mod elementary_contrib;
mod eye_like;
mod feature_vectorizer;
mod fourier;
mod fused_matmul;
mod gather_block_quantized;
mod grid_sample;
mod group_query_attention;
mod grouped_matmul;
mod image_decoder;
mod label_encoder;
mod layer_normalization;
mod linear_attention;
mod loss;
mod lowering_add;
mod matmul_integer;
mod matmul_nbits;
mod matrix_ops;
mod max_roi_pool;
mod max_unpool;
mod mel_weight_matrix;
mod ml_linear;
mod ml_preprocess;
mod multi_head_attention;
mod non_max_suppression;
mod nonzero;
mod one_hot;
mod one_hot_encoder;
mod packed_attention;
mod packed_binary;
mod packed_codecs;
mod packed_decode_inventory;
mod packed_gather;
mod packed_matmul;
mod packed_ssm;
mod packed_unary;
mod paged_attention;
mod qmoe;
mod quantized_conv;
mod random;
mod range;
mod recurrent;
mod reduction;
mod region;
mod resize;
mod reverse_sequence;
mod roi_align;
mod rotary;
mod sampler;
mod scatter;
mod semantic_state;
mod slice;
mod stable_unary;
mod stft;
mod sum_to_shape;
mod tfidf;
mod top_k;
mod transpose;
mod unique;
mod window;
mod word_buffer;
mod word_concat;
mod word_gather;

pub mod shared_tensor;

const BACKEND_PATH: &str = "NXRT_ML_DRIFT_BACKEND_LIBRARY";

#[repr(C)]
struct DriftNode {
    op: u32,
    left: u32,
    right: u32,
}

type Compile = unsafe extern "C" fn(
    *const i32,
    usize,
    u32,
    *const DriftNode,
    usize,
    *const u32,
    usize,
    *mut c_char,
    usize,
) -> *mut c_void;
type CompileTrilu =
    unsafe extern "C" fn(i32, i32, i32, u32, u32, *mut c_char, usize) -> *mut c_void;
type CompileMatMul =
    unsafe extern "C" fn(i32, i32, i32, i32, i32, *mut c_char, usize) -> *mut c_void;
type CompileBroadcast =
    unsafe extern "C" fn(u32, *const i32, *const i32, *mut c_char, usize) -> *mut c_void;
type CompileLayout =
    unsafe extern "C" fn(u32, *const i32, *const i32, *mut c_char, usize) -> *mut c_void;
type CompileSelect =
    unsafe extern "C" fn(u32, *const i32, *const i32, *mut c_char, usize) -> *mut c_void;
type CompileConcat =
    unsafe extern "C" fn(*const i32, usize, i32, *mut c_char, usize) -> *mut c_void;
type CompileGather =
    unsafe extern "C" fn(i32, i32, i32, *const f32, *mut c_char, usize) -> *mut c_void;
type CompileGatherElements =
    unsafe extern "C" fn(i32, i32, *const i32, *const i32, *mut c_char, usize) -> *mut c_void;
type Run = unsafe extern "C" fn(
    *mut c_void,
    *const *const c_void,
    *const *mut c_void,
    *mut c_char,
    usize,
) -> i32;
type Release = unsafe extern "C" fn(*mut c_void);

type CompileRegion = unsafe extern "C" fn(
    *const region::RegionInput,
    usize,
    *const *const f32,
    *const region::RegionNode,
    usize,
    *const u32,
    usize,
    lowering_add::LowerRegionAdd,
    *mut c_char,
    usize,
) -> *mut c_void;

struct Backend {
    name: String,
    compile: Compile,
    compile_region: CompileRegion,
    compile_matmul: CompileMatMul,
    compile_matmul_integer: matmul_integer::Compile,
    compile_quantized_conv: quantized_conv::Compile,
    compile_block_fp4_matmul: block_fp4_matmul::Compile,
    compile_dequantize_packed: packed_codecs::CompileDequantize,
    compile_packing: packed_codecs::CompilePacking,
    compile_grouped_matmul: grouped_matmul::Compile,
    compile_packed_grouped_matmul: grouped_matmul::Compile,
    compile_packed_gather: packed_gather::Compile,
    compile_qmoe: qmoe::Compile,
    compile_block_fp8_matmul: block_fp_matmul::Compile,
    compile_matmul_nbits: matmul_nbits::Compile,
    compile_resident_gather_block_quantized: gather_block_quantized::Compile,
    compile_rotary: rotary::Compile,
    compile_mrotary: rotary::Compile,
    compile_mrotary_packed: rotary::Compile,
    compile_attention: attention::Compile,
    compile_multi_head_attention: attention::Compile,
    compile_packed_attention: packed_attention::Compile,
    compile_paged_attention: paged_attention::Compile,
    compile_trilu: CompileTrilu,
    compile_gather: CompileGather,
    compile_gather_elements: CompileGatherElements,
    compile_concat: CompileConcat,
    compile_word_concat: word_concat::Compile,
    compile_select: CompileSelect,
    compile_eye_like: eye_like::Compile,
    compile_one_hot: one_hot::Compile,
    compile_one_hot_encoder: one_hot_encoder::Compile,
    compile_window: window::Compile,
    compile_affine_grid: affine_grid::Compile,
    compile_col2im: col2im::Compile,
    compile_grid_sample: grid_sample::Compile,
    compile_resize: resize::Compile,
    compile_roi_pool: roi_align::Compile,
    compile_word_gather: word_gather::Compile,
    compile_nonzero: nonzero::Compile,
    compile_nms: non_max_suppression::Compile,
    compile_fourier: fourier::Compile,
    compile_tfidf: tfidf::Compile,
    compile_linear_regressor: ml_linear::Compile,
    compile_linear_classifier: ml_linear::CompileClassifier,
    compile_svm_regressor: ml_linear::CompileSvm,
    compile_svm_classifier: ml_linear::CompileSvmClassifier,
    compile_feature_vectorizer: feature_vectorizer::Compile,
    compile_ml_preprocess: ml_preprocess::Compile,
    compile_label_encoder: label_encoder::Compile,
    compile_stable_unary: stable_unary::Compile,
    compile_log_cum_sum_exp: axis_math::Compile,
    compile_lp_normalization: axis_math::CompilePackedNormalization,
    compile_softmax: axis_math::CompilePackedNormalization,
    compile_layer_normalization: layer_normalization::Compile,
    compile_rms_normalization: layer_normalization::Compile,
    compile_simplified_rms_normalization: layer_normalization::Compile,
    compile_instance_normalization: layer_normalization::Compile,
    compile_group_normalization: layer_normalization::Compile,
    compile_attention_vjp: unsafe extern "C" fn(*const i32, *mut c_char, usize) -> *mut c_void,
    compile_sum_to_shape: sum_to_shape::Compile,
    compile_det: det::Compile,
    compile_varlen_conv: packed_ssm::Compile,
    compile_gated_delta: packed_ssm::Compile,
    compile_cdist: matrix_ops::Compile,
    compile_inverse: matrix_ops::Compile,
    compile_causal_conv: causal_conv::Compile,
    compile_linear_attention: linear_attention::Compile,
    compile_elementary_contrib: elementary_contrib::Compile,
    compile_deform_conv: deform_conv::Compile,
    compile_random: random::Compile,
    compile_loss: loss::Compile,
    compile_sampler: sampler::Compile,
    compile_einsum: einsum::Compile,
    compile_fused_matmul: fused_matmul::Compile,
    compile_recurrent: recurrent::Compile,
    compile_mel_weight_matrix: mel_weight_matrix::Compile,
    compile_range: range::Compile,
    compile_dropout: dropout::Compile,
    compile_indexed_copy: compress::Compile,
    compile_scatter_elements: scatter::Compile,
    compile_reverse_sequence: reverse_sequence::Compile,
    compile_affine_quantization: affine_quantization::Compile,
    compile_broadcast: CompileBroadcast,
    compile_packed_binary: packed_binary::Compile,
    compile_packed_mean: reduction::CompilePackedMean,
    compile_packed_unary: packed_unary::Compile,
    compile_word_fill: unsafe extern "C" fn(i32, i32, *mut c_char, usize) -> *mut c_void,
    compile_word_expand:
        unsafe extern "C" fn(*const i32, *const i32, i32, *mut c_char, usize) -> *mut c_void,
    compile_layout: CompileLayout,
    compile_slice: slice::CompileSlice,
    compile_word_permutation: transpose::Compile,
    compile_expand: unsafe extern "C" fn(*const i32, *const i32, *mut c_char, usize) -> *mut c_void,
    cast_i64: unsafe extern "C" fn(i32, *mut c_char, usize) -> *mut c_void,
    cast_numeric: unsafe extern "C" fn(i32, i32, i32, *mut c_char, usize) -> *mut c_void,
    copy_words: unsafe extern "C" fn(i32, *mut c_char, usize) -> *mut c_void,
    run: Run,
    release: Release,
    _library: libloading::Library,
}

impl Backend {
    fn load(path: &Path) -> Result<Self> {
        // SAFETY: a plugin library explicitly supplied by the caller must honor
        // the ABI in drift_backend.h. The owned library outlives every symbol.
        unsafe {
            let library =
                libloading::Library::new(path).map_err(|error| EpError::EpLoadFailed {
                    path: path.to_path_buf(),
                    reason: format!(
                        "select a built ML Drift backend using {BACKEND_PATH}: {error}"
                    ),
                })?;
            let symbol_error = |error| EpError::EpLoadFailed {
                path: path.to_path_buf(),
                reason: format!("rebuild the ML Drift backend with drift_backend.h: {error}"),
            };
            let query_name: libloading::Symbol<unsafe extern "C" fn() -> *const c_char> = library
                .get(b"nxrt_drift_backend_name")
                .map_err(symbol_error)?;
            let name = query_name();
            if name.is_null() {
                return Err(EpError::EpLoadFailed {
                    path: path.to_path_buf(),
                    reason: "ML Drift backend did not report its identity; rebuild the library"
                        .into(),
                });
            }
            let name = CStr::from_ptr(name).to_string_lossy().into_owned();
            Ok(Self {
                name,
                compile_region: *library
                    .get(b"nxrt_drift_compile_typed_region_v2")
                    .map_err(symbol_error)?,
                compile: *library.get(b"nxrt_drift_compile").map_err(symbol_error)?,
                compile_attention: *library
                    .get(b"nxrt_drift_compile_attention")
                    .map_err(symbol_error)?,
                compile_paged_attention: *library
                    .get(b"nxrt_drift_compile_paged_attention_stage")
                    .map_err(symbol_error)?,
                compile_packed_attention: *library
                    .get(b"nxrt_drift_compile_packed_attention")
                    .map_err(symbol_error)?,
                compile_multi_head_attention: *library
                    .get(b"nxrt_drift_compile_multi_head_attention")
                    .map_err(symbol_error)?,
                compile_mrotary: *library
                    .get(b"nxrt_drift_compile_mrotary")
                    .map_err(symbol_error)?,
                compile_mrotary_packed: *library
                    .get(b"nxrt_drift_compile_mrotary_packed")
                    .map_err(symbol_error)?,
                compile_rotary: *library
                    .get(b"nxrt_drift_compile_rotary")
                    .map_err(symbol_error)?,
                compile_block_fp4_matmul: *library
                    .get(b"nxrt_drift_compile_block_fp4_matmul")
                    .map_err(symbol_error)?,
                compile_grouped_matmul: *library
                    .get(b"nxrt_drift_compile_grouped_matmul")
                    .map_err(symbol_error)?,
                compile_packed_grouped_matmul: *library
                    .get(b"nxrt_drift_compile_packed_grouped_matmul")
                    .map_err(symbol_error)?,
                compile_packed_gather: *library
                    .get(b"nxrt_drift_compile_packed_gather")
                    .map_err(symbol_error)?,
                compile_packing: *library
                    .get(b"nxrt_drift_compile_packing")
                    .map_err(symbol_error)?,
                compile_dequantize_packed: *library
                    .get(b"nxrt_drift_compile_dequantize_packed")
                    .map_err(symbol_error)?,
                compile_qmoe: *library
                    .get(b"nxrt_drift_compile_qmoe")
                    .map_err(symbol_error)?,
                compile_block_fp8_matmul: *library
                    .get(b"nxrt_drift_compile_block_fp8_matmul")
                    .map_err(symbol_error)?,
                compile_matmul_nbits: *library
                    .get(b"nxrt_drift_compile_matmul_nbits")
                    .map_err(symbol_error)?,
                compile_resident_gather_block_quantized: *library
                    .get(b"nxrt_drift_compile_resident_gather_block_quantized")
                    .map_err(symbol_error)?,
                compile_matmul_integer: *library
                    .get(b"nxrt_drift_compile_matmul_integer")
                    .map_err(symbol_error)?,
                compile_quantized_conv: *library
                    .get(b"nxrt_drift_compile_quantized_conv")
                    .map_err(symbol_error)?,
                compile_matmul: *library
                    .get(b"nxrt_drift_compile_matmul")
                    .map_err(symbol_error)?,
                compile_affine_quantization: *library
                    .get(b"nxrt_drift_compile_affine_quantization")
                    .map_err(symbol_error)?,
                compile_reverse_sequence: *library
                    .get(b"nxrt_drift_compile_reverse_sequence")
                    .map_err(symbol_error)?,
                compile_scatter_elements: *library
                    .get(b"nxrt_drift_compile_scatter_elements")
                    .map_err(symbol_error)?,
                compile_indexed_copy: *library
                    .get(b"nxrt_drift_compile_indexed_copy")
                    .map_err(symbol_error)?,
                compile_dropout: *library
                    .get(b"nxrt_drift_compile_dropout")
                    .map_err(symbol_error)?,
                compile_range: *library
                    .get(b"nxrt_drift_compile_range")
                    .map_err(symbol_error)?,
                compile_loss: *library
                    .get(b"nxrt_drift_compile_loss")
                    .map_err(symbol_error)?,
                compile_ml_preprocess: *library
                    .get(b"nxrt_drift_compile_ml_preprocess")
                    .map_err(symbol_error)?,
                compile_label_encoder: *library
                    .get(b"nxrt_drift_compile_label_encoder")
                    .map_err(symbol_error)?,
                compile_svm_classifier: *library
                    .get(b"nxrt_drift_compile_svm_classifier")
                    .map_err(symbol_error)?,
                compile_svm_regressor: *library
                    .get(b"nxrt_drift_compile_svm_regressor")
                    .map_err(symbol_error)?,
                compile_linear_classifier: *library
                    .get(b"nxrt_drift_compile_linear_classifier")
                    .map_err(symbol_error)?,
                compile_linear_regressor: *library
                    .get(b"nxrt_drift_compile_linear_regressor")
                    .map_err(symbol_error)?,
                compile_feature_vectorizer: *library
                    .get(b"nxrt_drift_compile_feature_vectorizer")
                    .map_err(symbol_error)?,
                compile_tfidf: *library
                    .get(b"nxrt_drift_compile_tfidf")
                    .map_err(symbol_error)?,
                compile_group_normalization: *library
                    .get(b"nxrt_drift_compile_group_normalization")
                    .map_err(symbol_error)?,
                compile_instance_normalization: *library
                    .get(b"nxrt_drift_compile_instance_normalization")
                    .map_err(symbol_error)?,
                compile_simplified_rms_normalization: *library
                    .get(b"nxrt_drift_compile_simplified_rms_normalization")
                    .map_err(symbol_error)?,
                compile_rms_normalization: *library
                    .get(b"nxrt_drift_compile_rms_normalization")
                    .map_err(symbol_error)?,
                compile_layer_normalization: *library
                    .get(b"nxrt_drift_compile_layer_normalization")
                    .map_err(symbol_error)?,
                compile_softmax: *library
                    .get(b"nxrt_drift_compile_softmax")
                    .map_err(symbol_error)?,
                compile_lp_normalization: *library
                    .get(b"nxrt_drift_compile_lp_normalization")
                    .map_err(symbol_error)?,
                compile_log_cum_sum_exp: *library
                    .get(b"nxrt_drift_compile_log_cum_sum_exp")
                    .map_err(symbol_error)?,
                compile_stable_unary: *library
                    .get(b"nxrt_drift_compile_stable_unary")
                    .map_err(symbol_error)?,
                compile_attention_vjp: *library
                    .get(b"nxrt_drift_compile_attention_vjp")
                    .map_err(symbol_error)?,
                compile_sum_to_shape: *library
                    .get(b"nxrt_drift_compile_sum_to_shape")
                    .map_err(symbol_error)?,
                compile_det: *library
                    .get(b"nxrt_drift_compile_determinant")
                    .map_err(symbol_error)?,
                compile_cdist: *library
                    .get(b"nxrt_drift_compile_cdist")
                    .map_err(symbol_error)?,
                compile_inverse: *library
                    .get(b"nxrt_drift_compile_inverse")
                    .map_err(symbol_error)?,
                compile_linear_attention: *library
                    .get(b"nxrt_drift_compile_linear_attention")
                    .map_err(symbol_error)?,
                compile_varlen_conv: *library
                    .get(b"nxrt_drift_compile_varlen_conv")
                    .map_err(symbol_error)?,
                compile_gated_delta: *library
                    .get(b"nxrt_drift_compile_gated_delta")
                    .map_err(symbol_error)?,
                compile_causal_conv: *library
                    .get(b"nxrt_drift_compile_causal_conv")
                    .map_err(symbol_error)?,
                compile_elementary_contrib: *library
                    .get(b"nxrt_drift_compile_elementary_contrib")
                    .map_err(symbol_error)?,
                compile_deform_conv: *library
                    .get(b"nxrt_drift_compile_deform_convolution")
                    .map_err(symbol_error)?,
                compile_recurrent: *library
                    .get(b"nxrt_drift_compile_recurrent")
                    .map_err(symbol_error)?,
                compile_random: *library
                    .get(b"nxrt_drift_compile_random")
                    .map_err(symbol_error)?,
                compile_sampler: *library
                    .get(b"nxrt_drift_compile_sampler")
                    .map_err(symbol_error)?,
                compile_einsum: *library
                    .get(b"nxrt_drift_compile_einsum")
                    .map_err(symbol_error)?,
                compile_fused_matmul: *library
                    .get(b"nxrt_drift_compile_fused_matmul")
                    .map_err(symbol_error)?,
                compile_fourier: *library
                    .get(b"nxrt_drift_compile_fourier")
                    .map_err(symbol_error)?,
                compile_nms: *library
                    .get(b"nxrt_drift_compile_nms")
                    .map_err(symbol_error)?,
                compile_nonzero: *library
                    .get(b"nxrt_drift_compile_nonzero")
                    .map_err(symbol_error)?,
                compile_word_gather: *library
                    .get(b"nxrt_drift_compile_word_gather")
                    .map_err(symbol_error)?,
                compile_roi_pool: *library
                    .get(b"nxrt_drift_compile_roi_pool")
                    .map_err(symbol_error)?,
                compile_resize: *library
                    .get(b"nxrt_drift_compile_resize")
                    .map_err(symbol_error)?,
                compile_grid_sample: *library
                    .get(b"nxrt_drift_compile_grid_sample")
                    .map_err(symbol_error)?,
                compile_col2im: *library
                    .get(b"nxrt_drift_compile_col2im")
                    .map_err(symbol_error)?,
                compile_affine_grid: *library
                    .get(b"nxrt_drift_compile_affine_grid")
                    .map_err(symbol_error)?,
                compile_mel_weight_matrix: *library
                    .get(b"nxrt_drift_compile_mel_weight_matrix")
                    .map_err(symbol_error)?,
                compile_window: *library
                    .get(b"nxrt_drift_compile_window")
                    .map_err(symbol_error)?,
                compile_one_hot_encoder: *library
                    .get(b"nxrt_drift_compile_one_hot_encoder")
                    .map_err(symbol_error)?,
                compile_one_hot: *library
                    .get(b"nxrt_drift_compile_one_hot")
                    .map_err(symbol_error)?,
                compile_eye_like: *library
                    .get(b"nxrt_drift_compile_eye_like")
                    .map_err(symbol_error)?,
                compile_select: *library
                    .get(b"nxrt_drift_compile_select")
                    .map_err(symbol_error)?,
                compile_concat: *library
                    .get(b"nxrt_drift_compile_concat")
                    .map_err(symbol_error)?,
                compile_word_concat: *library
                    .get(b"nxrt_drift_compile_word_concat")
                    .map_err(symbol_error)?,
                compile_trilu: *library
                    .get(b"nxrt_drift_compile_trilu_v2")
                    .map_err(symbol_error)?,
                compile_gather: *library
                    .get(b"nxrt_drift_compile_gather_rows")
                    .map_err(symbol_error)?,
                compile_gather_elements: *library
                    .get(b"nxrt_drift_compile_gather_elements")
                    .map_err(symbol_error)?,
                compile_broadcast: *library
                    .get(b"nxrt_drift_compile_broadcast")
                    .map_err(symbol_error)?,
                compile_packed_binary: *library
                    .get(b"nxrt_drift_compile_packed_binary")
                    .map_err(symbol_error)?,
                compile_packed_mean: *library
                    .get(b"nxrt_drift_compile_packed_mean")
                    .map_err(symbol_error)?,
                compile_packed_unary: *library
                    .get(b"nxrt_drift_compile_packed_unary")
                    .map_err(symbol_error)?,
                compile_word_fill: *library
                    .get(b"nxrt_drift_compile_word_fill")
                    .map_err(symbol_error)?,
                compile_word_expand: *library
                    .get(b"nxrt_drift_compile_word_expand")
                    .map_err(symbol_error)?,
                compile_word_permutation: *library
                    .get(b"nxrt_drift_compile_word_permutation")
                    .map_err(symbol_error)?,
                compile_slice: *library
                    .get(b"nxrt_drift_compile_slice")
                    .map_err(symbol_error)?,
                compile_expand: *library
                    .get(b"nxrt_drift_compile_expand")
                    .map_err(symbol_error)?,
                compile_layout: *library
                    .get(b"nxrt_drift_compile_layout")
                    .map_err(symbol_error)?,
                cast_i64: *library
                    .get(b"nxrt_drift_compile_i64_to_f32")
                    .map_err(symbol_error)?,
                cast_numeric: *library
                    .get(b"nxrt_drift_compile_numeric_cast")
                    .map_err(symbol_error)?,
                copy_words: *library
                    .get(b"nxrt_drift_compile_copy_words")
                    .map_err(symbol_error)?,
                run: *library.get(b"nxrt_drift_run").map_err(symbol_error)?,
                release: *library.get(b"nxrt_drift_release").map_err(symbol_error)?,
                _library: library,
            })
        }
    }
}

fn diagnostic(action: &str, error: &[c_char]) -> EpError {
    // SAFETY: the buffer is initially zeroed and the backend writes with snprintf.
    let detail = unsafe { CStr::from_ptr(error.as_ptr()) }.to_string_lossy();
    EpError::KernelFailed(format!("ML Drift {action}: {detail}"))
}

#[derive(Clone, Copy)]
enum Lowering {
    Elementwise { code: u32, inputs: usize },
    MatMul,
    Concat,
    Layout(LayoutOp),
}

#[derive(Clone, Copy)]
#[repr(u32)]
enum LayoutOp {
    Transpose = 0,
    Softmax = 1,
    Mean = 2,
    LogSoftmax = 16,
    Hardmax = 17,
    LpNormalization = 21,
    LrnHeight = 22,
    LrnWidth = 23,
    LrnChannels = 24,
    MeanVarianceNormalization = 26,
    Shrink = 27,
}

#[cfg(test)]
impl Lowering {
    fn code(self) -> Option<u32> {
        match self {
            Self::Elementwise { code, .. } => Some(code),
            Self::MatMul | Self::Concat | Self::Layout(_) => None,
        }
    }
}

const ADD_CODE: u32 = 0;
const MUL_CODE: u32 = 1;
const DIV_CODE: u32 = 2;
const POW_CODE: u32 = 3;
const SQRT_CODE: u32 = 8;
const SUB_CODE: u32 = 29;

fn opcode(node: &Node, opset: u64) -> Option<Lowering> {
    let (lowering, minimum) = match node.op_type.as_str() {
        "Add" => (
            Lowering::Elementwise {
                code: ADD_CODE,
                inputs: 2,
            },
            7,
        ),
        "Mul" => (
            Lowering::Elementwise {
                code: MUL_CODE,
                inputs: 2,
            },
            7,
        ),
        "Div" => (
            Lowering::Elementwise {
                code: DIV_CODE,
                inputs: 2,
            },
            7,
        ),
        "Pow" => (
            Lowering::Elementwise {
                code: POW_CODE,
                inputs: 2,
            },
            7,
        ),
        "Cos" => (Lowering::Elementwise { code: 4, inputs: 1 }, 7),
        "Sin" => (Lowering::Elementwise { code: 5, inputs: 1 }, 7),
        "Neg" => (Lowering::Elementwise { code: 6, inputs: 1 }, 6),
        "Sigmoid" => (Lowering::Elementwise { code: 7, inputs: 1 }, 6),
        "Sqrt" => (
            Lowering::Elementwise {
                code: SQRT_CODE,
                inputs: 1,
            },
            6,
        ),
        "Abs" => (
            Lowering::Elementwise {
                code: 20,
                inputs: 1,
            },
            6,
        ),
        "Exp" => (
            Lowering::Elementwise {
                code: 21,
                inputs: 1,
            },
            6,
        ),
        "Log" => (
            Lowering::Elementwise {
                code: 22,
                inputs: 1,
            },
            6,
        ),
        "Tanh" => (
            Lowering::Elementwise {
                code: 23,
                inputs: 1,
            },
            6,
        ),
        "Ceil" => (
            Lowering::Elementwise {
                code: 24,
                inputs: 1,
            },
            6,
        ),
        "Floor" => (
            Lowering::Elementwise {
                code: 25,
                inputs: 1,
            },
            6,
        ),
        "Relu" => (
            Lowering::Elementwise {
                code: 26,
                inputs: 1,
            },
            6,
        ),
        "HardSwish" => (
            Lowering::Elementwise {
                code: 27,
                inputs: 1,
            },
            14,
        ),
        "Sign" => (
            Lowering::Elementwise {
                code: 28,
                inputs: 1,
            },
            9,
        ),
        "Mish" => (
            Lowering::Elementwise {
                code: 30,
                inputs: 1,
            },
            18,
        ),
        "Reciprocal" => (
            Lowering::Elementwise {
                code: 31,
                inputs: 1,
            },
            6,
        ),
        "Softsign" => (
            Lowering::Elementwise {
                code: 32,
                inputs: 1,
            },
            1,
        ),
        "Tan" => (
            Lowering::Elementwise {
                code: 33,
                inputs: 1,
            },
            7,
        ),
        "Sinh" => (
            Lowering::Elementwise {
                code: 34,
                inputs: 1,
            },
            9,
        ),
        "Cosh" => (
            Lowering::Elementwise {
                code: 35,
                inputs: 1,
            },
            9,
        ),
        "Atan" => (
            Lowering::Elementwise {
                code: 36,
                inputs: 1,
            },
            7,
        ),
        "Asinh" => (
            Lowering::Elementwise {
                code: 37,
                inputs: 1,
            },
            9,
        ),
        "Asin" => (
            Lowering::Elementwise {
                code: 64,
                inputs: 1,
            },
            7,
        ),
        "Acos" => (
            Lowering::Elementwise {
                code: 65,
                inputs: 1,
            },
            7,
        ),
        "Acosh" => (
            Lowering::Elementwise {
                code: 66,
                inputs: 1,
            },
            9,
        ),
        "Atanh" => (
            Lowering::Elementwise {
                code: 67,
                inputs: 1,
            },
            9,
        ),
        "Erf" => (
            Lowering::Elementwise {
                code: 68,
                inputs: 1,
            },
            9,
        ),
        "Shrink"
            if node.attributes.iter().all(|(name, value)| {
                matches!(name.as_str(), "bias" | "lambd") && value.as_float().is_some()
            }) =>
        {
            (Lowering::Layout(LayoutOp::Shrink), 9)
        }
        "Round" => (
            Lowering::Elementwise {
                code: 50,
                inputs: 1,
            },
            11,
        ),
        "Softplus" => (
            Lowering::Elementwise {
                code: 51,
                inputs: 1,
            },
            1,
        ),
        "Gelu" if node.attributes.keys().all(|key| key == "approximate") => {
            let code = match node.attr("approximate") {
                None => 38,
                Some(value) if value.as_str() == Some("none") => 38,
                Some(value) if value.as_str() == Some("tanh") => 39,
                _ => return None,
            };
            (Lowering::Elementwise { code, inputs: 1 }, 20)
        }
        "Sub" => (
            Lowering::Elementwise {
                code: SUB_CODE,
                inputs: 2,
            },
            7,
        ),
        "Concat"
            if node.attributes.len() == 1
                && node.attr("axis").and_then(|a| a.as_int()).is_some() =>
        {
            (Lowering::Concat, 4)
        }
        "Transpose"
            if node.attributes.iter().all(|(name, value)| {
                name == "perm" && matches!(value, onnx_runtime_ir::Attribute::Ints(_))
            }) =>
        {
            (Lowering::Layout(LayoutOp::Transpose), 1)
        }
        "Softmax" | "LogSoftmax" | "Hardmax"
            if node
                .attributes
                .iter()
                .all(|(name, value)| name == "axis" && value.as_int().is_some()) =>
        {
            let op = match node.op_type.as_str() {
                "LogSoftmax" => LayoutOp::LogSoftmax,
                "Hardmax" => LayoutOp::Hardmax,
                _ => LayoutOp::Softmax,
            };
            let minimum = if node.op_type == "LogSoftmax" { 1 } else { 13 };
            (Lowering::Layout(op), minimum)
        }
        "LRN" => (Lowering::Layout(LayoutOp::LrnHeight), 1),
        "LpNormalization"
            if node
                .attributes
                .iter()
                .all(|(name, value)| match name.as_str() {
                    "axis" => value.as_int().is_some(),
                    "p" => matches!(value.as_int(), Some(1 | 2)),
                    _ => false,
                }) =>
        {
            (Lowering::Layout(LayoutOp::LpNormalization), 1)
        }
        "MeanVarianceNormalization"
            if node
                .attributes
                .keys()
                .all(|name| matches!(name.as_str(), "axes" | "epsilon")) =>
        {
            (Lowering::Layout(LayoutOp::MeanVarianceNormalization), 29)
        }
        "ReduceMean"
            if opset <= 17
                && node
                    .attributes
                    .iter()
                    .all(|(name, value)| match name.as_str() {
                        "axes" => matches!(value, onnx_runtime_ir::Attribute::Ints(_)),
                        "keepdims" => matches!(value.as_int(), Some(0 | 1)),
                        _ => false,
                    }) =>
        {
            (Lowering::Layout(LayoutOp::Mean), 1)
        }
        "MatMul" => (Lowering::MatMul, 1),
        _ => return None,
    };
    let inputs = match lowering {
        Lowering::Elementwise { inputs, .. } => inputs,
        Lowering::MatMul => 2,
        Lowering::Layout(_) => 1,
        Lowering::Concat => node.inputs.len(),
    };
    if !matches!(node.domain.as_str(), "" | "ai.onnx")
        || opset < minimum
        || inputs == 0
        || node.inputs.len() != inputs
        || node.inputs.iter().any(Option::is_none)
        || node.outputs.len() != 1
        || (!matches!(lowering, Lowering::Concat | Lowering::Layout(_))
            && node.op_type != "Gelu"
            && !node.attributes.is_empty())
    {
        return None;
    }
    Some(lowering)
}

fn drift_shape(shapes: &[Vec<usize>]) -> Option<Vec<i32>> {
    let (first, rest) = shapes.split_first()?;
    if rest.iter().any(|shape| shape != first) {
        return None;
    }
    checked_dims(first)
}

fn checked_dims(shape: &[usize]) -> Option<Vec<i32>> {
    let mut elements = 1usize;
    shape
        .iter()
        .map(|&dim| {
            elements = elements.checked_mul(dim)?;
            (dim > 0 && elements <= (i32::MAX - 3) as usize).then_some(dim as i32)
        })
        .collect()
}

fn bhwc(shape: &[usize]) -> Option<[i32; 4]> {
    let mut padded = [1; 4];
    padded
        .get_mut(4usize.checked_sub(shape.len())?..)?
        .copy_from_slice(&checked_dims(shape)?);
    Some(padded)
}

struct ConcatShape {
    inputs: Vec<[i32; 4]>,
    output: Vec<usize>,
    axis: i32,
}

fn concat_output_shape(node: &Node, shapes: &[Vec<usize>]) -> Option<(Vec<usize>, usize)> {
    let first = shapes.first()?;
    let rank = first.len();
    if !(1..=4).contains(&rank) {
        return None;
    }
    let axis = node.attr("axis")?.as_int()?;
    let axis = usize::try_from(if axis < 0 { axis + rank as i64 } else { axis }).ok()?;
    let mut output = first.clone();
    *output.get_mut(axis)? = 0;
    for shape in shapes {
        if shape.len() != rank
            || shape
                .iter()
                .zip(first)
                .enumerate()
                .any(|(dim, (a, b))| dim != axis && a != b)
        {
            return None;
        }
        output[axis] = output[axis].checked_add(shape[axis])?;
    }
    Some((output, axis))
}

fn concat_shape(node: &Node, shapes: &[Vec<usize>]) -> Option<ConcatShape> {
    let (output, axis) = concat_output_shape(node, shapes)?;
    let inputs = shapes
        .iter()
        .filter(|shape| shape[axis] > 0)
        .map(|shape| bhwc(shape))
        .collect::<Option<Vec<_>>>()?;
    bhwc(&output)?;
    Some(ConcatShape {
        inputs,
        axis: (4 - output.len() + axis) as i32,
        output,
    })
}

struct LayoutShape {
    input: [i32; 4],
    permutation: [i32; 4],
    output: Vec<usize>,
    native_op: LayoutOp,
}

fn layout_shape(
    op: LayoutOp,
    node: &Node,
    opset: u64,
    shapes: &[Vec<usize>],
) -> Option<LayoutShape> {
    use onnx_runtime_ir::Attribute;
    let [shape] = shapes else { return None };
    let input = bhwc(shape)?;
    let rank = shape.len();
    let mut permutation = [0, 1, 2, 3];
    let mut output = shape.clone();
    let mut native_op = op;
    let is_last = |axis: i64| rank != 0 && (axis == -1 || axis == rank as i64 - 1);
    match op {
        LayoutOp::Transpose => {
            let axes = match node.attr("perm") {
                Some(Attribute::Ints(axes)) => axes.clone(),
                None => (0..rank as i64).rev().collect(),
                _ => return None,
            };
            if axes.len() != rank {
                return None;
            }
            let mut seen = [false; 4];
            for (output_axis, axis) in axes.into_iter().enumerate() {
                let axis = usize::try_from(axis).ok()?;
                let dim = *shape.get(axis)?;
                if seen[axis] {
                    return None;
                }
                seen[axis] = true;
                output[output_axis] = dim;
                permutation[4 - rank + output_axis] = (4 - rank + axis) as i32;
            }
        }
        LayoutOp::Softmax => {
            if !is_last(node.attr("axis").and_then(Attribute::as_int).unwrap_or(-1)) {
                return None;
            }
        }
        LayoutOp::LogSoftmax | LayoutOp::Hardmax => {
            let default_axis = if opset < 13 { 1 } else { -1 };
            let raw_axis = node
                .attr("axis")
                .and_then(Attribute::as_int)
                .unwrap_or(default_axis);
            let axis = onnx_runtime_ir::squeeze::normalize_axes(&[raw_axis], rank).ok()?[0];
            permutation = if opset < 13 {
                let extent = |dims: &[usize]| {
                    i32::try_from(
                        dims.iter()
                            .try_fold(1_usize, |n, dim| n.checked_mul(*dim))?,
                    )
                    .ok()
                };
                [3, extent(&shape[..axis])?, extent(&shape[axis..])?, 0]
            } else {
                [(4 - rank + axis) as i32, 0, 0, 0]
            };
        }
        LayoutOp::LrnHeight | LayoutOp::LrnWidth | LayoutOp::LrnChannels => {
            native_op = match rank {
                4 => LayoutOp::LrnHeight,
                3 => LayoutOp::LrnWidth,
                2 => LayoutOp::LrnChannels,
                _ => return None,
            };
            let mut size = None;
            let mut alpha = 0.0001_f32;
            let mut beta = 0.75_f32;
            let mut bias = 1.0_f32;
            for (name, attr) in &node.attributes {
                match name.as_str() {
                    "size" => size = i32::try_from(attr.as_int()?).ok().filter(|&n| n > 0),
                    "alpha" => alpha = attr.as_float()?,
                    "beta" => beta = attr.as_float()?,
                    "bias" => bias = attr.as_float()?,
                    _ => return None,
                }
            }
            permutation = [
                size?,
                alpha.to_bits() as i32,
                beta.to_bits() as i32,
                bias.to_bits() as i32,
            ];
        }
        LayoutOp::LpNormalization => {
            let axis = node.attr("axis").and_then(Attribute::as_int).unwrap_or(-1);
            let axis = onnx_runtime_ir::squeeze::normalize_axes(&[axis], rank).ok()?[0];
            let power = node.attr("p").and_then(Attribute::as_int).unwrap_or(2);
            permutation = [(4 - rank + axis) as i32, i32::try_from(power).ok()?, 0, 0];
        }
        LayoutOp::MeanVarianceNormalization => {
            use onnx_runtime_ep_api::mean_variance_normalization::Attributes;
            let attributes = Attributes::parse(node).ok()?;
            let axes = attributes.reduction_mask(rank).ok()?;
            let mut mask = 0;
            for (axis, reduce) in axes.into_iter().enumerate() {
                mask |= i32::from(reduce) << (4 - rank + axis);
            }
            // The scalar's single element is its own reduction group.
            permutation = [mask.max(1), attributes.epsilon.to_bits() as i32, 0, 0];
        }
        LayoutOp::Shrink => {
            let bias = node
                .attr("bias")
                .and_then(Attribute::as_float)
                .unwrap_or(0.0);
            let lambd = node
                .attr("lambd")
                .and_then(Attribute::as_float)
                .unwrap_or(0.5);
            permutation = [bias.to_bits() as i32, lambd.to_bits() as i32, 0, 0];
        }
        LayoutOp::Mean => {
            match node.attr("axes") {
                Some(Attribute::Ints(axes)) if axes.len() == 1 && is_last(axes[0]) => {}
                Some(Attribute::Ints(axes)) if axes.is_empty() && rank == 1 => {}
                None if rank == 1 => {}
                _ => return None,
            }
            output.pop()?;
            if node
                .attr("keepdims")
                .and_then(Attribute::as_int)
                .unwrap_or(1)
                == 1
            {
                output.push(1);
            }
        }
    }
    Some(LayoutShape {
        input,
        permutation,
        output,
        native_op,
    })
}

struct BroadcastShape {
    left: [i32; 4],
    right: [i32; 4],
    output: Vec<usize>,
}

fn broadcast_shape(shapes: &[Vec<usize>]) -> Option<BroadcastShape> {
    let [lhs, rhs] = shapes else { return None };
    let rank = lhs.len().max(rhs.len());
    if rank > 4 {
        return None;
    }
    let left = bhwc(lhs)?;
    let right = bhwc(rhs)?;
    let output = left
        .into_iter()
        .zip(right)
        .skip(4 - rank)
        .map(|(a, b)| (a == b || a == 1 || b == 1).then_some(a.max(b) as usize))
        .collect::<Option<Vec<_>>>()?;
    checked_dims(&output)?;
    Some(BroadcastShape {
        left,
        right,
        output,
    })
}

struct MatMulShape {
    batch: i32,
    right_batch: i32,
    rows: i32,
    inner: i32,
    columns: i32,
    output: Vec<usize>,
}

fn matmul_shape(shapes: &[Vec<usize>]) -> Option<MatMulShape> {
    let [left, right] = shapes else { return None };
    let [prefix @ .., rows, inner] = left.as_slice() else {
        return None;
    };
    let [right_prefix @ .., right_inner, columns] = right.as_slice() else {
        return None;
    };
    let right_is_shared =
        right_prefix.len() <= prefix.len() && right_prefix.iter().all(|dim| *dim == 1);
    if inner != right_inner || (!right_is_shared && prefix != right_prefix) {
        return None;
    }
    checked_dims(left)?;
    checked_dims(right)?;
    let mut output = prefix.to_vec();
    output.extend([*rows, *columns]);
    checked_dims(&output)?;
    let batch = i32::try_from(prefix.iter().product::<usize>()).ok()?;
    Some(MatMulShape {
        batch,
        right_batch: if right_is_shared { 1 } else { batch },
        rows: *rows as i32,
        inner: *inner as i32,
        columns: *columns as i32,
        output,
    })
}

struct GatherShape {
    outer: i32,
    rows: i32,
    columns: i32,
    indices: i32,
    output: Vec<usize>,
    embedding: bool,
}

impl GatherShape {
    fn parse(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type != "Gather"
            || !node.is_default_domain()
            || opset < 1
            || node.inputs.len() != 2
            || node.inputs.iter().any(Option::is_none)
            || node.outputs.len() != 1
            || node.attributes.keys().any(|name| name != "axis")
        {
            return None;
        }
        let [data, indices] = shapes else { return None };
        let axis = match node.attr("axis") {
            Some(value) => value.as_int()?,
            None => 0,
        };
        let axis = onnx_runtime_ir::squeeze::normalize_axes(&[axis], data.len()).ok()?[0];
        let count = |dims: &[usize]| {
            let count = onnx_runtime_ir::checked_numel(dims)?;
            (count <= (i32::MAX - 3) as usize).then_some(count as i32)
        };
        let outer = count(&data[..axis])?;
        let rows = count(&data[axis..=axis])?;
        let columns = count(&data[axis + 1..])?;
        let index_count = count(indices)?;
        count(data)?;
        let mut output = data[..axis].to_vec();
        output.extend_from_slice(indices);
        output.extend_from_slice(&data[axis + 1..]);
        count(&output)?;
        Some(Self {
            outer,
            rows,
            columns,
            indices: index_count,
            output,
            embedding: data.len() == 2 && axis == 0,
        })
    }

    fn geometry(&self, dtype: DataType) -> Option<[i32; 4]> {
        let columns = self.columns.checked_mul(words_per_element(dtype)?)?;
        let outer_columns = i64::from(self.outer) * i64::from(columns);
        let rows = i64::from(self.rows.max(self.indices));
        (outer_columns <= i64::from(i32::MAX - 3) / rows.max(1)).then_some([
            self.outer,
            self.rows,
            columns,
            self.indices,
        ])
    }

    fn supports(&self, dtypes: &[DataType]) -> bool {
        matches!(dtypes, [dtype, DataType::Int32 | DataType::Int64]
            if matches!(dtype.byte_size(), 1 | 2) || self.geometry(*dtype).is_some())
    }
}

/// Adapter tensors at the plugin ABI are host allocations. GPU computation and
/// internal tensors are owned by the selected ML Drift library.
struct DriftProvider {
    backend: Arc<Backend>,
    host: Arc<CpuExecutionProvider>,
    graph_compiler: Option<onnx_runtime_session::NativeGraphCompiler>,
}

fn is_control_flow(node: &Node) -> bool {
    node.is_default_domain() && matches!(node.op_type.as_str(), "If" | "Loop" | "Scan")
}

impl DriftProvider {
    fn control_flow_leaf(&self) -> Self {
        // The nested executor owns native control flow and delegates its tensor
        // work to this same Drift backend. Turning off graph compilation in
        // that executor prevents the enclosing control-flow node re-claiming
        // itself while its graph kernel is still being built.
        Self {
            backend: Arc::clone(&self.backend),
            host: Arc::clone(&self.host),
            graph_compiler: None,
        }
    }
}

impl ExecutionProvider for DriftProvider {
    fn name(&self) -> &str {
        "ml_drift"
    }
    fn device_type(&self) -> DeviceType {
        DeviceType::Cpu
    }
    fn device_id(&self) -> DeviceId {
        DeviceId::cpu()
    }
    fn initialize(&mut self, _: &EpConfig) -> Result<()> {
        Ok(())
    }
    fn shutdown(&mut self) -> Result<()> {
        Ok(())
    }

    fn custom_passes(&self) -> Vec<Box<dyn onnx_runtime_ir::graph_rewrite::OptimizationPass>> {
        vec![
            Box::new(
                onnx_runtime_optimizer::packed_matmul::PackedMatMulFusion::selecting(
                    packed_matmul::accepts_rewrite,
                ),
            ),
            Box::new(
                onnx_runtime_optimizer::quantized_grouped::QuantizedGroupedFusion::selecting(
                    grouped_matmul::accepts_packed_rewrite,
                ),
            ),
            Box::new(
                onnx_runtime_optimizer::dequantize_packed_gather::DequantizePackedGatherFusion::selecting(
                    packed_gather::accepts_rewrite,
                ),
            ),
            Box::new(region::FuseRegions),
        ]
    }

    fn claim_graph(&self, graph: &onnx_runtime_ir::Graph) -> Result<Vec<onnx_runtime_ir::NodeId>> {
        let mut claims: Vec<_> = graph
            .nodes
            .values()
            .filter(|node| {
                region::is_region(node)
                    || region::is_cast_view(node)
                    || causal_conv::claims_dilated(node, graph)
                    || nonzero::claims(node, graph, graph.effective_opset(node).unwrap_or(0))
                    || elementary_contrib::Spec::claim(
                        node,
                        graph,
                        graph.effective_opset(node).unwrap_or(0),
                    )
                    .is_some()
                    || layer_normalization::Spec::claim_rms(
                        node,
                        graph,
                        graph.effective_opset(node).unwrap_or(0),
                    )
                    .is_some()
                    || layer_normalization::Spec::claim_channel(
                        node,
                        graph,
                        graph.effective_opset(node).unwrap_or(0),
                    )
                    .is_some()
                    || fused_matmul::claims_fp16_matmul(
                        node,
                        graph,
                        graph.effective_opset(node).unwrap_or(0),
                    )
                    || word_concat::claims(node, graph, graph.effective_opset(node).unwrap_or(0))
                    || axis_math::packed_normalization(
                        node,
                        graph,
                        graph.effective_opset(node).unwrap_or(0),
                    )
                    .is_some()
                    || image_decoder::claim(node, graph, graph.effective_opset(node).unwrap_or(0))
                        .is_some()
            })
            .map(|node| node.id)
            .collect();
        if let Some(compiler) = &self.graph_compiler {
            claims.extend(compiler.claim_graph(graph, &self.control_flow_leaf())?);
        }
        Ok(claims)
    }

    fn get_graph_kernel(
        &self,
        request: onnx_runtime_ep_api::GraphKernelRequest<'_>,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        if is_control_flow(request.node) {
            let compiler = self.graph_compiler.as_ref().ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift {} requires the enclosing native graph compiler",
                    request.node.op_type
                ))
            })?;
            return compiler.compile(request, Arc::new(self.control_flow_leaf()), shapes, opset);
        }
        if causal_conv::claims_dilated(request.node, request.graph) {
            return Ok(
                causal_conv::Spec::parse(request.node, opset)?.prepare(Arc::clone(&self.backend))
            );
        }
        if nonzero::claims(request.node, request.graph, opset) {
            return Ok(nonzero::prepare(Arc::clone(&self.backend), opset));
        }
        if let Some(spec) = elementary_contrib::Spec::claim(request.node, request.graph, opset) {
            return Ok(spec.prepare(Arc::clone(&self.backend)));
        }
        if let Some(spec) = layer_normalization::Spec::claim_rms(request.node, request.graph, opset)
        {
            return Ok(spec.prepare(Arc::clone(&self.backend)));
        }
        if let Some(spec) =
            layer_normalization::Spec::claim_channel(request.node, request.graph, opset)
        {
            return Ok(spec.prepare(Arc::clone(&self.backend)));
        }
        if fused_matmul::claims_fp16_matmul(request.node, request.graph, opset) {
            return fused_matmul::prepare(request.node, Arc::clone(&self.backend));
        }
        if word_concat::claims(request.node, request.graph, opset) {
            return word_concat::prepare(request.node, request.graph, Arc::clone(&self.backend));
        }
        if let Some(op) = axis_math::packed_normalization(request.node, request.graph, opset) {
            return Ok(op.prepare(Arc::clone(&self.backend)));
        }
        if let Some(format) = image_decoder::claim(request.node, request.graph, opset) {
            return Ok(Box::new(format));
        }
        if region::is_cast_view(request.node) {
            let [Some(input)] = request.node.inputs.as_slice() else {
                return Err(EpError::KernelFailed(
                    "ML Drift cast view requires one INT64 input".into(),
                ));
            };
            let [Some(output)] = request.node.outputs.as_slice() else {
                return Err(EpError::KernelFailed(
                    "ML Drift cast view requires one FP32 output".into(),
                ));
            };
            let source = request.graph.value(*input);
            let result = request.graph.value(*output);
            let output_shape = as_static_shape(&result.shape).ok_or_else(|| {
                EpError::KernelFailed("ML Drift cast view requires a static output shape".into())
            })?;
            if source.dtype != DataType::Int64 || result.dtype != DataType::Float32 {
                return Err(EpError::KernelFailed(
                    "ML Drift cast view requires INT64 to FP32".into(),
                ));
            }
            return CastF32Kernel::compile(&self.backend, shapes, output_shape);
        }
        region::compile(&self.backend, request.graph, request.node, shapes)
    }

    fn supports_op(
        &self,
        node: &Node,
        opset: u64,
        shapes: &[Shape],
        dtypes: &[DataType],
        layouts: &[TensorLayout],
    ) -> KernelMatch {
        // These operators only inspect tensor descriptors. Keep their work
        // in the Session's host metadata path without moving activation data.
        if metadata_op(node, opset) {
            return self.host.supports_op(node, opset, shapes, dtypes, layouts);
        }
        if multi_head_attention::matches(node, opset) {
            if !multi_head_attention::admits(node, opset, shapes, dtypes) {
                return KernelMatch::unsupported(
                    "ML Drift MultiHeadAttention requires FP32 activations and compatible Q/K/V, mask, and cache ranks",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs.len()],
            };
        }
        if block_fp4_matmul::matches(node, opset) {
            if let Err(error) = block_fp4_matmul::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if paged_attention::matches(node, opset) {
            if let Err(error) = paged_attention::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous(); 3],
            };
        }
        if packed_attention::matches(node, opset) {
            if let Err(error) = packed_attention::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if rotary::is_multimodal(node, opset) {
            if let Err(error) = rotary::admit_multimodal(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); 4]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if linear_attention::matches(node, opset) {
            if let Err(error) = linear_attention::Spec::parse(node, opset)
                .and_then(|spec| spec.validate(shapes, dtypes))
            {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs.len()],
            };
        }
        if packed_ssm::matches(node, opset) {
            if let Err(error) = packed_ssm::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs.len()],
            };
        }
        if causal_conv::matches(node, opset) {
            if let Err(error) =
                causal_conv::Spec::parse(node, opset).and_then(|spec| spec.validate(shapes, dtypes))
            {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs.len()],
            };
        }
        if deform_conv::matches(node) {
            if let Err(error) = deform_conv::validate(node, opset, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if onnx_runtime_ep_api::rnn::CellKind::from_node(node).is_some() {
            if let Err(error) = recurrent::admit(node, shapes, dtypes, opset) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs.len()],
            };
        }
        if random::matches(node) {
            if let Err(error) = random::validate(node, opset, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if sampler::matches(node) {
            if dtypes != [DataType::Float32] {
                return KernelMatch::unsupported("ML Drift samplers require a single FP32 input");
            }
            if let Err(error) =
                sampler::Sampler::parse(node, opset, shapes.first().map_or(0, Vec::len))
                    .and_then(|_| onnx_runtime_ep_api::random::CounterStream::from_node(node))
            {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "STFT" {
            if !stft::supports(node, dtypes)
                || stft::parse(node, opset, shapes.first().map_or(0, Vec::len)).is_none()
            {
                return KernelMatch::unsupported(
                    "ML Drift STFT needs a rank-3 FP32 signal, a positive integer frame step and valid frame controls",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "Einsum" {
            if let Err(error) = einsum::admit(node, shapes, dtypes, opset) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if onnx_runtime_ep_api::negative_log_likelihood_loss::is_loss(node) {
            if let Err(error) = loss::admit(node, opset, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs.len()],
            };
        }
        if packed_gather::matches(node) {
            if let Err(error) = packed_gather::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs.len()],
            };
        }
        if packed_matmul::matches(node) {
            if let Err(error) = packed_matmul::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs.len()],
            };
        }
        if grouped_matmul::matches_packed(node) {
            if let Err(error) = grouped_matmul::admit_packed(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs.len()],
            };
        }
        if grouped_matmul::matches(node) {
            if let Err(error) = grouped_matmul::admit(node, opset, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if packed_codecs::is_packing(node, opset) {
            if !packed_codecs::packing_admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(
                    "ML Drift Pack/Unpack requires valid radix and word geometry",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if packed_codecs::is_dequantize(node, opset) {
            if !packed_codecs::dequantize_admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(
                    "ML Drift DequantizePacked needs a supported GGUF format and float output",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if layer_normalization::matches(node) && opset >= 17 {
            if let Err(error) = layer_normalization::admit(node, opset, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs.len()],
            };
        }
        if axis_math::matches_scan(node) {
            if let Err(error) =
                axis_math::validate_scan(node, opset, shapes.first().map_or(0, Vec::len), dtypes)
            {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if fused_matmul::matches(node, opset) {
            if let Err(error) = fused_matmul::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); 2]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if stable_unary::opcode(node, opset).is_some() {
            return if matches!(dtypes, [dtype] if stable_unary::supports(*dtype)) {
                KernelMatch::Supported {
                    workspace_planning: WorkspacePlanning::Metadata,
                    cost: onnx_runtime_ep_api::Cost::ZERO,
                    required_input_layouts: Some(vec![TensorLayout::contiguous()]),
                    output_layouts: vec![TensorLayout::contiguous()],
                }
            } else {
                KernelMatch::unsupported("ML Drift Expm1/Log1p requires FP32, FP16 or BF16 input")
            };
        }
        if qmoe::matches(node, opset) {
            if !qmoe::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(
                    "ML Drift QMoE requires matching symmetric INT4/INT8 expert geometry and float inputs",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if ml_linear::matches(node, opset) {
            if let Err(error) = ml_linear::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if feature_vectorizer::matches(node, opset) {
            if let Err(error) = feature_vectorizer::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if array_feature_extractor::matches(node, opset) {
            if let Err(error) = array_feature_extractor::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); 2]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if ml_preprocess::matches(node, opset) {
            if let Err(error) = ml_preprocess::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if one_hot_encoder::matches(node, opset) {
            if let Err(error) = one_hot_encoder::admit(node, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if label_encoder::matches(node, opset) {
            if let Err(error) = label_encoder::admit(node, opset, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == tfidf::OP {
            if let Err(error) = tfidf::admit(node, opset, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if let Some(kind) = matrix_ops::Kind::of(node, opset) {
            if let Err(error) = kind.admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if let Some(config) = attention_vjp::config(node, opset) {
            if let Err(error) = attention_vjp::admit(&config, node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs.len()],
            };
        }
        if sum_to_shape::matches(node, opset) {
            if let Err(error) = sum_to_shape::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); 2]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "Det" {
            if opset < 11
                || !matches!(dtypes, [dtype] if det::Storage::from_dtype(*dtype).is_some())
            {
                return KernelMatch::unsupported(
                    "ML Drift Det needs opset 11+ and FP16 or FP32 input",
                );
            }
            if let Some(reason) =
                onnx_runtime_ep_api::det::unsupported_reason(node, opset, shapes, dtypes)
            {
                return KernelMatch::unsupported(reason);
            }
            let [input_shape] = shapes else {
                return KernelMatch::unsupported(
                    "ML Drift Det needs one input shape with rank at least two",
                );
            };
            if let Some(shape) = as_static_shape(input_shape)
                && let Err(reason) = onnx_runtime_ep_api::det::Geometry::from_shape(&shape)
                    .and_then(det::checked_geometry)
            {
                return KernelMatch::unsupported(reason.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "DFT" {
            if !dft::Dft::supports(node, dtypes)
                || shapes
                    .first()
                    .and_then(|shape| dft::Dft::parse(node, opset, shape.len()))
                    .is_none()
            {
                return KernelMatch::unsupported(
                    "ML Drift DFT needs FP32 signal with rank at least 2 and valid integer controls",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "Unique" {
            if !unique::supports(node, opset, dtypes) {
                return KernelMatch::unsupported(
                    "ML Drift Unique requires a supported fixed-width numeric or boolean input and valid attributes",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs.len()],
            };
        }
        if node.is_default_domain() && node.op_type == "NonMaxSuppression" {
            let ranks: Vec<_> = shapes.iter().map(Vec::len).collect();
            if non_max_suppression::parse(node, opset).is_none()
                || !non_max_suppression::supports(node, dtypes, &ranks)
            {
                return KernelMatch::unsupported(
                    "ML Drift NonMaxSuppression needs rank-3 FP32 boxes and scores and valid optional threshold inputs",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "MaxUnpool" {
            use onnx_runtime_ir::max_unpool as rules;
            if let Err(reason) = rules::validate_claim(node, opset, dtypes).and_then(|()| {
                rules::Geometry::from_node(node, shapes.first().map_or(0, Vec::len)).map(|_| ())
            }) {
                return KernelMatch::unsupported(reason);
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "MaxRoiPool" {
            if dtypes != [DataType::Float32, DataType::Float32] {
                return KernelMatch::unsupported("ML Drift MaxRoiPool needs FP32 X and rois");
            }
            if let Err(reason) =
                onnx_runtime_ir::max_roi_pool::validate_claim(node, opset, shapes, dtypes)
            {
                return KernelMatch::unsupported(reason);
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); 2]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "RoiAlign" {
            use onnx_runtime_ir::roi_align::RoiAlign;
            if dtypes != [DataType::Float32, DataType::Float32, DataType::Int64] {
                return KernelMatch::unsupported(
                    "ML Drift RoiAlign needs FP32 X and rois and INT64 batch_indices",
                );
            }
            let [x, rois, indices] = shapes else {
                return KernelMatch::unsupported(
                    "ML Drift RoiAlign needs X, rois and batch_indices",
                );
            };
            if let Err(reason) = RoiAlign::parse(node, opset).and_then(|_| {
                RoiAlign::validate_shapes(Some(x), Some(rois), Some(indices), |dim| dim.as_static())
            }) {
                return KernelMatch::unsupported(reason);
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); 3]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if resize::is_sampling(node) {
            if !resize::supports(node, dtypes, opset)
                || shapes
                    .first()
                    .and_then(|shape| resize::parse(node, opset, shape.len()))
                    .is_none()
            {
                return KernelMatch::unsupported(
                    "ML Drift Resize/Upsample needs rank 1–4 FP32, FP16 or BF16 data, valid shape controls and antialias=0",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "GridSample" {
            let ranks: Vec<_> = shapes.iter().map(Vec::len).collect();
            if dtypes != [DataType::Float32, DataType::Float32]
                || grid_sample::GridSample::parse(node, opset, &ranks).is_none()
            {
                return KernelMatch::unsupported(
                    "ML Drift GridSample needs two FP32 tensors with compatible spatial ranks and sampling attributes",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: onnx_runtime_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); 2]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        let shapes = shapes
            .iter()
            .map(|shape| as_static_shape(shape))
            .collect::<Option<Vec<_>>>();
        let supported = shapes.as_deref().is_some_and(|shapes| {
            let float_inputs = dtypes.len() == node.inputs.len()
                && dtypes.iter().all(|dtype| *dtype == DataType::Float32);
            if region::GatedOperation::parse(node, opset, shapes).is_some() {
                return float_inputs;
            }
            if region::LinearAttentionGate::parse(node, opset, shapes).is_some() {
                return dtypes.len() == node.inputs.len()
                    && dtypes
                        .iter()
                        .zip(&node.inputs)
                        .all(|(dtype, slot)| slot.is_none() || *dtype == DataType::Float32);
            }
            if constant_fill(node, opset).is_some() {
                return dtypes == [DataType::Int64] && fill_rank(shapes).is_some();
            }
            if let Some(scatter) = scatter::Scatter::parse(node, opset, shapes) {
                return scatter.supports(dtypes);
            }
            if let Some(compress) = compress::Compress::parse(node, opset, shapes) {
                return compress.supports(dtypes);
            }
            if let Some(dropout) = dropout::Dropout::parse(node, opset, shapes) {
                return dropout.supports(dtypes);
            }
            if range::matches(node, opset, shapes) {
                return range::supports(dtypes);
            }
            if col2im::Col2Im::parse(node, opset, shapes).is_some() {
                return col2im::Col2Im::supports(dtypes);
            }
            if affine_grid::AffineGrid::parse(node, opset, shapes).is_some() {
                return affine_grid::AffineGrid::supports(dtypes);
            }
            if mel_weight_matrix::matches(node, opset, shapes) {
                return mel_weight_matrix::supports(dtypes);
            }
            if window::Window::parse(node, opset, shapes).is_some() {
                return window::Window::supports(dtypes);
            }
            if one_hot::OneHot::parse(node, opset, shapes).is_some() {
                return one_hot::OneHot::supports(dtypes);
            }
            if let Some(eye) = eye_like::EyeLike::parse(node, opset, shapes) {
                return eye.supports(dtypes);
            }
            if let Some(reverse) = reverse_sequence::ReverseSequence::parse(node, opset, shapes) {
                return reverse.supports(dtypes);
            }
            if let Some(bit_cast) = bit_cast::BitCast::parse(node, opset, shapes) {
                return bit_cast.supports(dtypes);
            }
            if let Some(bitwise) = bitwise::Bitwise::parse(node, opset, shapes) {
                return bitwise.supports(dtypes);
            }
            if let Some(select) = SelectOp::for_node(node, opset) {
                return dtypes == select.inputs() && select_shape(shapes).is_some();
            }
            if let Some(trilu) = Trilu::for_node(node, opset) {
                return trilu.accepts_dtypes(dtypes)
                    && trilu.geometry(shapes).zip(dtypes.first()).is_some_and(
                        |(geometry, dtype)| trilu.storage_bytes(geometry, *dtype).is_some(),
                    );
            }
            if slice::is_slice(node, opset) {
                return slice::supports(node, shapes, dtypes);
            }
            if is_expand(node, opset) || is_tile(node, opset) {
                let dtype_supported = match dtypes {
                    [DataType::Float32, DataType::Int64] => true,
                    [data, DataType::Int64] if is_expand(node, opset) => {
                        word_expand_width(*data).is_some()
                    }
                    _ => false,
                };
                return dtype_supported
                    && expand_input_shape(shapes).is_some()
                    && (!is_tile(node, opset) || shapes[1] == [shapes[0].len()]);
            }
            if is_cast_like(node, opset) {
                return match (shapes, dtypes) {
                    ([data, _], [from, to]) if from == to => WordLayout::Identity
                        .word_count(std::slice::from_ref(data), *from)
                        .is_some(),
                    ([data, _], [DataType::Int64 | DataType::Bool, DataType::Float32]) => {
                        cfg!(target_endian = "little")
                            && cast_elements(std::slice::from_ref(data)).is_some()
                    }
                    _ => false,
                };
            }
            if let Some(target) = cast_target(node, opset) {
                return matches!(dtypes, [source] if cast_supported(*source, target))
                    && cast_elements_or_empty(shapes).is_some();
            }
            if let Some(layout) = WordLayout::for_node(node, opset) {
                return match dtypes {
                    [data, DataType::Int64] if layout.has_parameters() => {
                        layout.word_count(shapes, *data).is_some()
                    }
                    [data] if !layout.has_parameters() => {
                        layout.word_count(shapes, *data).is_some()
                    }
                    _ => false,
                };
            }
            if let Some(reduction) = reduction::Reduction::for_node(node, opset) {
                return reduction.supports(shapes, dtypes);
            }
            if node.op_type == "GroupQueryAttention" {
                return group_query_attention::GroupQueryAttention::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if node.op_type == "Attention" {
                return attention::Attention::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if node.op_type == "RotaryEmbedding" {
                return rotary::Rotary::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if node.op_type == "GatherBlockQuantized" {
                return gather_block_quantized::Gather::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if node.op_type == block_fp_matmul::OP {
                return block_fp_matmul::Spec::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if node.op_type == "MatMulNBits" {
                return matmul_nbits::MatMulNBits::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if matches!(node.op_type.as_str(), "MatMulInteger" | "QLinearMatMul") {
                return matmul_integer::MatMulInteger::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if matches!(node.op_type.as_str(), "ConvInteger" | "QLinearConv") {
                return quantized_conv::QuantizedConv::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if node.op_type == "DynamicQuantizeLinear" {
                return dtypes == [DataType::Float32]
                    && affine_quantization::DynamicQuantize::parse(node, opset, shapes).is_some();
            }
            if matches!(node.op_type.as_str(), "DequantizeLinear" | "QuantizeLinear") {
                return affine_quantization::AffineQuantization::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if node.op_type == "TopK" {
                return top_k::TopK::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(node, opset, dtypes));
            }
            if matches!(node.op_type.as_str(), "ArgMax" | "ArgMin") {
                return float_inputs
                    && arg_reduce::ArgReduction::parse(node, opset, shapes).is_some();
            }
            if node.op_type == "BiasGelu" {
                return float_inputs && region::BiasGelu::new(node, opset, shapes).is_some();
            }
            if node.op_type == "Gemm" {
                return float_inputs && region::Gemm::new(node, opset, shapes).is_some();
            }
            if matches!(node.op_type.as_str(), "Sum" | "Mean" | "Max" | "Min") {
                return float_inputs && region::Variadic::new(node, opset, shapes).is_some();
            }
            if let Some(skip) = region::SkipNormalization::parse(node, opset, shapes) {
                return skip.supports(dtypes);
            }
            if matches!(
                node.op_type.as_str(),
                "LayerNormalization"
                    | "RMSNormalization"
                    | "SimplifiedLayerNormalization"
                    | "BatchNormalization"
                    | "InstanceNormalization"
                    | "GroupNormalization"
            ) {
                return float_inputs && region::Normalization::new(node, opset, shapes).is_some();
            }
            if node.op_type == "Clip" {
                return region::Clip::new(node, opset, shapes)
                    .is_some_and(|clip| clip.accepts_dtypes(dtypes));
            }
            if matches!(
                node.op_type.as_str(),
                "Swish"
                    | "SwiGLU"
                    | "HardSigmoid"
                    | "LeakyRelu"
                    | "PRelu"
                    | "Elu"
                    | "Celu"
                    | "ThresholdedRelu"
                    | "Selu"
            ) {
                return float_inputs && region::Activation::new(node, opset, shapes).is_some();
            }
            if node.op_type == "Conv" {
                return float_inputs && region::Conv2d::new(node, opset, shapes).is_some();
            }
            if matches!(node.op_type.as_str(), "DepthToSpace" | "SpaceToDepth") {
                return transpose::FlatTranspose::space_depth(node, opset, shapes)
                    .is_some_and(|spec| spec.admits(dtypes));
            }
            if node.op_type == "GatherElements" {
                return GatherElements::new(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if matches!(node.op_type.as_str(), "AveragePool" | "MaxPool" | "LpPool") {
                return float_inputs && region::WindowPool::new(node, opset, shapes).is_some();
            }
            if node.op_type == "GatherND" {
                return GatherNd::new(node, opset, shapes)
                    .is_some_and(|spec| spec.supports(dtypes));
            }
            if node.op_type == "Split" {
                return onnx_runtime_ir::split::Split::parse(node, opset)
                    .ok()
                    .is_some_and(|spec| region::SplitKernel::admits(&spec, shapes, dtypes));
            }
            if node.op_type == "CenterCropPad" {
                return dtypes == [DataType::Float32, DataType::Int64]
                    && region::CenterCropPad::parse(node, opset, shapes).is_some();
            }
            if node.op_type == "Pad" {
                return onnx_runtime_ir::pad::Parameters::parse(node, opset)
                    .ok()
                    .is_some_and(|spec| region::PadKernel::admits(&spec, shapes, dtypes));
            }
            if node.op_type == "ConvTranspose" {
                return float_inputs && region::Deconvolution::new(node, shapes).is_some();
            }
            if node.op_type == "Transpose" {
                return transpose::FlatTranspose::parse(node, opset, shapes)
                    .is_some_and(|spec| spec.admits(dtypes));
            }
            if let Some(gather) = GatherShape::parse(node, opset, shapes) {
                return gather.supports(dtypes);
            }
            match opcode(node, opset) {
                Some(Lowering::Concat) => float_inputs && concat_shape(node, shapes).is_some(),
                Some(Lowering::MatMul) => float_inputs && matmul_shape(shapes).is_some(),
                Some(Lowering::Layout(op)) => {
                    float_inputs && layout_shape(op, node, opset, shapes).is_some()
                }
                Some(Lowering::Elementwise { code, inputs }) => {
                    (float_inputs
                        && (drift_shape(shapes).is_some()
                            || (inputs == 2 && broadcast_shape(shapes).is_some())))
                        || (inputs == 2 && packed_binary::supports(code, shapes, dtypes))
                        || (inputs == 1 && packed_unary::supports(code, shapes, dtypes))
                }
                None => false,
            }
        });
        if !supported {
            if matches!(
                opcode(node, opset),
                Some(Lowering::Elementwise {
                    code: SQRT_CODE,
                    inputs: 1
                })
            ) && dtypes == [DataType::BFloat16]
            {
                return KernelMatch::unsupported(
                    "ML Drift BF16 Sqrt cannot yet preserve subnormals on all GPUs; use FP16/FP32 or permit CPU fallback",
                );
            }
            if matches!(
                opcode(node, opset),
                Some(Lowering::Elementwise {
                    code: POW_CODE,
                    inputs: 2
                })
            ) && dtypes == [DataType::BFloat16, DataType::BFloat16]
            {
                return KernelMatch::unsupported(
                    "ML Drift BF16 Pow cannot yet preserve subnormals on all GPUs; use FP16/FP32 or permit CPU fallback",
                );
            }
            return KernelMatch::unsupported(
                "ML Drift needs a supported dtype and representable static input shapes",
            );
        }
        KernelMatch::Supported {
            workspace_planning: WorkspacePlanning::Metadata,
            cost: onnx_runtime_ep_api::Cost::ZERO,
            required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs.len()]),
            output_layouts: vec![TensorLayout::contiguous(); node.outputs.len()],
        }
    }

    fn get_kernel(
        &self,
        node: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        if metadata_op(node, opset) {
            return self.host.get_kernel(node, shapes, opset);
        }
        if linear_attention::matches(node, opset) {
            return Ok(
                linear_attention::Spec::parse(node, opset)?.prepare(Arc::clone(&self.backend))
            );
        }
        if packed_ssm::matches(node, opset) {
            return packed_ssm::prepare(node, Arc::clone(&self.backend));
        }
        if causal_conv::matches(node, opset) {
            return Ok(causal_conv::Spec::parse(node, opset)?.prepare(Arc::clone(&self.backend)));
        }
        if deform_conv::matches(node) {
            return deform_conv::prepare(node, opset, Arc::clone(&self.backend));
        }
        if random::matches(node) {
            return random::prepare(node, opset, Arc::clone(&self.backend));
        }
        if sampler::matches(node) {
            return sampler::Sampler::parse(node, opset, shapes.first().map_or(0, Vec::len))?
                .prepare(node, Arc::clone(&self.backend));
        }
        if let Some(value) = constant_fill(node, opset) {
            let rank = fill_rank(shapes).ok_or_else(|| {
                EpError::KernelFailed(format!("ML Drift cannot fill a constant for {shapes:?}"))
            })?;
            return Ok(Box::new(FillKernel {
                backend: Arc::clone(&self.backend),
                rank,
                value,
                compiled: Mutex::new(None),
            }));
        }
        if let Some(scatter) = scatter::Scatter::parse(node, opset, shapes) {
            return Ok(scatter.prepare(Arc::clone(&self.backend)));
        }
        if let Some(compress) = compress::Compress::parse(node, opset, shapes) {
            return Ok(compress.prepare(Arc::clone(&self.backend)));
        }
        if let Some(dropout) = dropout::Dropout::parse(node, opset, shapes) {
            return Ok(dropout.prepare(Arc::clone(&self.backend)));
        }
        if range::matches(node, opset, shapes) {
            return Ok(range::prepare(Arc::clone(&self.backend)));
        }
        if onnx_runtime_ep_api::rnn::CellKind::from_node(node).is_some() {
            return recurrent::prepare(node, Arc::clone(&self.backend));
        }
        if node.is_default_domain() && node.op_type == "STFT" {
            let mode =
                stft::parse(node, opset, shapes.first().map_or(0, Vec::len)).ok_or_else(|| {
                    EpError::KernelFailed(
                        "ML Drift STFT needs valid attributes and rank-3 signal".into(),
                    )
                })?;
            return Ok(stft::prepare(mode, Arc::clone(&self.backend)));
        }
        if node.is_default_domain() && node.op_type == "Einsum" {
            return Ok(einsum::prepare(node, opset, Arc::clone(&self.backend)));
        }
        if onnx_runtime_ep_api::negative_log_likelihood_loss::is_loss(node) && opset >= 12 {
            return loss::prepare(node, opset, Arc::clone(&self.backend));
        }
        if packed_gather::matches(node) {
            return packed_gather::prepare(node, Arc::clone(&self.backend));
        }
        if packed_matmul::matches(node) {
            return packed_matmul::prepare(node, Arc::clone(&self.backend));
        }
        if grouped_matmul::matches_packed(node) {
            return grouped_matmul::prepare_packed(node, Arc::clone(&self.backend));
        }
        if grouped_matmul::matches(node) {
            return grouped_matmul::prepare(node, opset, Arc::clone(&self.backend));
        }
        if packed_codecs::is_packing(node, opset) {
            return packed_codecs::prepare_packing(node, Arc::clone(&self.backend));
        }
        if packed_codecs::is_dequantize(node, opset) {
            return packed_codecs::prepare_dequantize(node, Arc::clone(&self.backend));
        }
        if layer_normalization::matches(node) && opset >= 17 {
            return layer_normalization::prepare(
                node,
                opset,
                shapes.first().map_or(0, Vec::len),
                Arc::clone(&self.backend),
            );
        }
        if axis_math::matches_scan(node) {
            return axis_math::prepare_scan(
                node,
                opset,
                shapes.first().map_or(0, Vec::len),
                Arc::clone(&self.backend),
            );
        }
        if fused_matmul::matches(node, opset) {
            return fused_matmul::prepare(node, Arc::clone(&self.backend));
        }
        if let Some(op) = stable_unary::opcode(node, opset) {
            return Ok(stable_unary::prepare(op, Arc::clone(&self.backend)));
        }
        if qmoe::matches(node, opset) {
            return Ok(qmoe::prepare(node, Arc::clone(&self.backend)));
        }
        if ml_linear::matches(node, opset) {
            return ml_linear::prepare(node, Arc::clone(&self.backend));
        }
        if feature_vectorizer::matches(node, opset) {
            return feature_vectorizer::prepare(node, Arc::clone(&self.backend));
        }
        if array_feature_extractor::matches(node, opset) {
            return Ok(array_feature_extractor::prepare(Arc::clone(&self.backend)));
        }
        if ml_preprocess::matches(node, opset) {
            return ml_preprocess::prepare(node, Arc::clone(&self.backend));
        }
        if one_hot_encoder::matches(node, opset) {
            return one_hot_encoder::prepare(node, Arc::clone(&self.backend));
        }
        if label_encoder::matches(node, opset) {
            return label_encoder::prepare(node, opset, Arc::clone(&self.backend));
        }
        if node.is_default_domain() && node.op_type == tfidf::OP && opset >= 9 {
            return tfidf::prepare(node, Arc::clone(&self.backend));
        }
        if let Some(kind) = matrix_ops::Kind::of(node, opset) {
            return kind.prepare(node, Arc::clone(&self.backend));
        }
        if let Some(config) = attention_vjp::config(node, opset) {
            return Ok(attention_vjp::prepare(
                config,
                node,
                Arc::clone(&self.backend),
            ));
        }
        if sum_to_shape::matches(node, opset) {
            return Ok(sum_to_shape::prepare(Arc::clone(&self.backend)));
        }
        if node.is_default_domain() && node.op_type == "Det" && opset >= 11 {
            return Ok(det::prepare(
                Arc::clone(&self.backend),
                node.version.unwrap_or(11),
            ));
        }
        if node.is_default_domain() && node.op_type == "DFT" {
            let spec = dft::Dft::parse(node, opset, shapes.first().map_or(0, Vec::len))
                .ok_or_else(|| {
                    EpError::KernelFailed(
                        "ML Drift DFT needs valid attributes and signal rank".into(),
                    )
                })?;
            return Ok(spec.prepare(Arc::clone(&self.backend)));
        }
        if node.is_default_domain() && node.op_type == "Unique" {
            return unique::prepare(node, opset, Arc::clone(&self.backend));
        }
        if let Some(center) = non_max_suppression::parse(node, opset) {
            return Ok(non_max_suppression::prepare(
                center,
                Arc::clone(&self.backend),
            ));
        }
        if node.is_default_domain() && node.op_type == "MaxUnpool" {
            return max_unpool::prepare(
                node,
                opset,
                shapes.first().map_or(0, Vec::len),
                Arc::clone(&self.backend),
            );
        }
        if node.is_default_domain() && node.op_type == "MaxRoiPool" {
            let attrs = onnx_runtime_ir::max_roi_pool::Attributes::parse(node)
                .map_err(EpError::KernelFailed)?;
            return Ok(max_roi_pool::prepare(attrs, Arc::clone(&self.backend)));
        }
        if node.is_default_domain() && node.op_type == "RoiAlign" {
            let spec = onnx_runtime_ir::roi_align::RoiAlign::parse(node, opset)
                .map_err(EpError::KernelFailed)?;
            return Ok(roi_align::prepare(spec, Arc::clone(&self.backend)));
        }
        if resize::is_sampling(node) {
            let plan = shapes
                .first()
                .and_then(|shape| resize::parse(node, opset, shape.len()))
                .ok_or_else(|| {
                    EpError::KernelFailed(
                        "ML Drift Resize/Upsample needs supported attributes and rank 1–4".into(),
                    )
                })?;
            return Ok(resize::prepare(plan, Arc::clone(&self.backend)));
        }
        if node.is_default_domain() && node.op_type == "GridSample" {
            let ranks: Vec<_> = shapes.iter().map(Vec::len).collect();
            let grid = grid_sample::GridSample::parse(node, opset, &ranks).ok_or_else(|| {
                EpError::KernelFailed("ML Drift GridSample requires supported sampling attributes and matching 2-D or 3-D tensors".into())
            })?;
            return Ok(grid.prepare(Arc::clone(&self.backend)));
        }
        if let Some(col2im) = col2im::Col2Im::parse(node, opset, shapes) {
            return Ok(col2im.prepare(Arc::clone(&self.backend)));
        }
        if let Some(grid) = affine_grid::AffineGrid::parse(node, opset, shapes) {
            return Ok(grid.prepare(Arc::clone(&self.backend)));
        }
        if mel_weight_matrix::matches(node, opset, shapes) {
            return Ok(mel_weight_matrix::prepare(Arc::clone(&self.backend)));
        }
        if let Some(window) = window::Window::parse(node, opset, shapes) {
            return Ok(window.prepare(Arc::clone(&self.backend)));
        }
        if let Some(one_hot) = one_hot::OneHot::parse(node, opset, shapes) {
            return Ok(one_hot.prepare(Arc::clone(&self.backend)));
        }
        if let Some(eye) = eye_like::EyeLike::parse(node, opset, shapes) {
            return Ok(eye.prepare(Arc::clone(&self.backend)));
        }
        if let Some(reverse) = reverse_sequence::ReverseSequence::parse(node, opset, shapes) {
            return Ok(reverse.prepare(Arc::clone(&self.backend)));
        }
        if let Some(bit_cast) = bit_cast::BitCast::parse(node, opset, shapes) {
            return bit_cast.compile(&self.backend);
        }
        if let Some(bitwise) = bitwise::Bitwise::parse(node, opset, shapes) {
            return Ok(bitwise.prepare(Arc::clone(&self.backend)));
        }
        if let Some(select) = SelectOp::for_node(node, opset) {
            let (output_shape, input_dims, output_dims) =
                select_shape(shapes).ok_or_else(|| {
                    EpError::KernelFailed(format!("ML Drift cannot broadcast {shapes:?}"))
                })?;
            let mut error = [0; 1024];
            // SAFETY: the shape arrays contain the validated BHWC descriptors.
            let handle = unsafe {
                (self.backend.compile_select)(
                    select as u32,
                    input_dims.as_ptr().cast(),
                    output_dims.as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            return Ok(Box::new(SelectKernel {
                graph: DeviceGraph {
                    handle: NonNull::new(handle)
                        .ok_or_else(|| diagnostic("compile comparison or selection", &error))?,
                    backend: Arc::clone(&self.backend),
                },
                select,
                input_shapes: shapes.to_vec(),
                output_shape,
            }));
        }
        if let Some(trilu) = Trilu::for_node(node, opset) {
            let [matrices, rows, columns] = trilu.geometry(shapes).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift Trilu needs a static matrix and optional scalar k within backend limits, got {shapes:?}"
                ))
            })?;
            let graph = if matrices == 0 {
                None
            } else {
                let mut error = [0; 1024];
                // SAFETY: dimensions are positive and within the backend's index range.
                let handle = unsafe {
                    (self.backend.compile_trilu)(
                        matrices,
                        rows,
                        columns,
                        4,
                        u32::from(trilu.upper),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                Some(DeviceGraph {
                    handle: NonNull::new(handle)
                        .ok_or_else(|| diagnostic("compile Trilu", &error))?,
                    backend: Arc::clone(&self.backend),
                })
            };
            return Ok(Box::new(TriluKernel {
                graph,
                packed_graph: Mutex::new(None),
                spec: trilu,
                shape: shapes[0].clone(),
                matrices,
                rows,
                columns,
            }));
        }
        if slice::is_slice(node, opset) {
            return Ok(Box::new(slice::SliceKernel::new(
                node,
                shapes,
                Arc::clone(&self.backend),
            )?));
        }
        if is_expand(node, opset) || is_tile(node, opset) {
            let input_dims = expand_input_shape(shapes).ok_or_else(|| {
                EpError::KernelFailed(format!("ML Drift cannot expand inputs {shapes:?}"))
            })?;
            return Ok(Box::new(RepeatKernel {
                tile: is_tile(node, opset),
                backend: Arc::clone(&self.backend),
                input_shape: shapes[0].clone(),
                input_dims,
                rank: shapes[1][0],
                compiled: Mutex::new(None),
                word_compiled: Mutex::new(None),
            }));
        }
        if is_cast_like(node, opset) {
            let [data, _] = shapes else {
                return Err(EpError::KernelFailed(
                    "ML Drift CastLike requires two input shapes".into(),
                ));
            };
            let elements = WordLayout::Identity
                .elements(std::slice::from_ref(data))
                .ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "ML Drift CastLike cannot represent input shape {data:?}"
                    ))
                })?;
            return Ok(Box::new(CastLikeKernel {
                copy: WordLayoutKernel {
                    backend: Arc::clone(&self.backend),
                    compiled: Mutex::new(None),
                    elements,
                    layout: WordLayout::Identity,
                    input_shape: data.clone(),
                    parameter_count: None,
                },
                convert: Mutex::new(None),
            }));
        }
        if let Some(target) = cast_target(node, opset) {
            let [input_shape] = shapes else {
                return Err(EpError::KernelFailed(
                    "ML Drift Cast requires one input shape".into(),
                ));
            };
            return Ok(Box::new(CastKernel {
                backend: Arc::clone(&self.backend),
                shape: input_shape.clone(),
                target,
                compiled: Mutex::new(None),
            }));
        }
        if let Some(layout) = WordLayout::for_node(node, opset) {
            let elements = layout.elements(shapes).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift cannot copy {} inputs {shapes:?}",
                    node.op_type
                ))
            })?;
            return Ok(Box::new(WordLayoutKernel {
                layout,
                backend: Arc::clone(&self.backend),
                compiled: Mutex::new(None),
                elements,
                input_shape: shapes[0].clone(),
                parameter_count: layout.has_parameters().then(|| shapes[1][0]),
            }));
        }
        if let Some(gate) = region::GatedOperation::parse(node, opset, shapes) {
            return gate.compile(&self.backend, shapes);
        }
        if let Some(gate) = region::LinearAttentionGate::parse(node, opset, shapes) {
            return gate.compile(&self.backend, shapes);
        }
        if let Some(reduction) = reduction::Reduction::for_node(node, opset) {
            return reduction.compile(Arc::clone(&self.backend), shapes);
        }
        if multi_head_attention::matches(node, opset) {
            return Ok(multi_head_attention::prepare(
                node,
                Arc::clone(&self.backend),
            ));
        }
        if let Some(spec) = group_query_attention::GroupQueryAttention::parse(node, opset, shapes) {
            return Ok(spec.prepare(Arc::clone(&self.backend)));
        }
        if let Some(spec) = attention::Attention::parse(node, opset, shapes) {
            return spec.compile(Arc::clone(&self.backend));
        }
        if block_fp4_matmul::matches(node, opset) {
            return block_fp4_matmul::prepare(node, Arc::clone(&self.backend));
        }
        if paged_attention::matches(node, opset) {
            return paged_attention::prepare(node, Arc::clone(&self.backend));
        }
        if packed_attention::matches(node, opset) {
            return packed_attention::prepare(node, Arc::clone(&self.backend));
        }
        if rotary::is_multimodal(node, opset) {
            return Ok(rotary::prepare_multimodal(node, Arc::clone(&self.backend)));
        }
        if let Some(spec) = rotary::Rotary::parse(node, opset, shapes) {
            return spec.compile(Arc::clone(&self.backend));
        }
        if let Some(spec) = gather_block_quantized::Gather::parse(node, opset, shapes) {
            return spec.compile(&self.backend);
        }
        if let Some(spec) = block_fp_matmul::Spec::parse(node, opset, shapes) {
            return Ok(spec.prepare(Arc::clone(&self.backend)));
        }
        if let Some(spec) = matmul_nbits::MatMulNBits::parse(node, opset, shapes) {
            return spec.compile(Arc::clone(&self.backend));
        }
        if let Some(spec) = matmul_integer::MatMulInteger::parse(node, opset, shapes) {
            return spec.compile(Arc::clone(&self.backend));
        }
        if let Some(spec) = quantized_conv::QuantizedConv::parse(node, opset, shapes) {
            return spec.compile(Arc::clone(&self.backend));
        }
        if let Some(spec) = affine_quantization::DynamicQuantize::parse(node, opset, shapes) {
            return spec.compile(Arc::clone(&self.backend));
        }
        if let Some(spec) = affine_quantization::AffineQuantization::parse(node, opset, shapes) {
            return spec.compile(Arc::clone(&self.backend));
        }
        if let Some(top_k) = top_k::TopK::parse(node, opset, shapes) {
            return Ok(top_k.prepare(Arc::clone(&self.backend), &shapes[0]));
        }
        if let Some(arg) = arg_reduce::ArgReduction::parse(node, opset, shapes) {
            return arg.compile(Arc::clone(&self.backend), shapes[0].clone());
        }
        if let Some(bias_gelu) = region::BiasGelu::new(node, opset, shapes) {
            return bias_gelu.compile(&self.backend, shapes);
        }
        if let Some(gemm) = region::Gemm::new(node, opset, shapes) {
            return gemm.compile(&self.backend, shapes);
        }
        if let Some(variadic) = region::Variadic::new(node, opset, shapes) {
            return variadic.compile(&self.backend, shapes);
        }
        if let Some(skip) = region::SkipNormalization::parse(node, opset, shapes) {
            return skip.compile(&self.backend);
        }
        if let Some(normalization) = region::Normalization::new(node, opset, shapes) {
            return normalization.compile(&self.backend, shapes);
        }
        if let Some(clip) = region::Clip::new(node, opset, shapes) {
            return clip.compile(&self.backend);
        }
        if let Some(activation) = region::Activation::new(node, opset, shapes) {
            return activation.compile(&self.backend, shapes);
        }
        if let Some(convolution) = region::Conv2d::new(node, opset, shapes) {
            return convolution.compile(&self.backend, shapes);
        }
        if let Some(permutation) = transpose::FlatTranspose::space_depth(node, opset, shapes) {
            return Ok(permutation.prepare(Arc::clone(&self.backend)));
        }
        if let Some(elements) = GatherElements::new(node, opset, shapes) {
            return elements.compile(&self.backend, shapes);
        }
        if let Some(pool) = region::WindowPool::new(node, opset, shapes) {
            return pool.compile(&self.backend, shapes);
        }
        if let Some(gather_nd) = GatherNd::new(node, opset, shapes) {
            return gather_nd.compile(&self.backend, shapes);
        }
        if node.op_type == "Split" {
            let spec = onnx_runtime_ir::split::Split::parse(node, opset)
                .map_err(|reason| EpError::KernelFailed(reason.into()))?;
            return region::SplitKernel::prepare(Arc::clone(&self.backend), spec, shapes);
        }
        if let Some(crop) = region::CenterCropPad::parse(node, opset, shapes) {
            return Ok(crop.prepare(Arc::clone(&self.backend)));
        }
        if node.op_type == "Pad" {
            let spec = onnx_runtime_ir::pad::Parameters::parse(node, opset)
                .map_err(|reason| EpError::KernelFailed(reason.into()))?;
            return region::PadKernel::prepare(Arc::clone(&self.backend), spec, shapes);
        }
        if let Some(transposed) = region::Deconvolution::new(node, shapes) {
            return transposed.compile(&self.backend, shapes);
        }
        if let Some(shape) = GatherShape::parse(node, opset, shapes) {
            return Ok(Box::new(GatherKernel {
                backend: Arc::clone(&self.backend),
                compiled: Mutex::new(None),
                narrow: word_gather::WordGather::new(Arc::clone(&self.backend)),
                shape,
                input_shapes: shapes.to_vec(),
                immutable_table: false,
            }));
        }
        let lowering = opcode(node, opset).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift cannot compile {} at opset {opset}",
                node.op_type
            ))
        })?;
        if matches!(lowering, Lowering::Concat) {
            let shape = concat_shape(node, shapes).ok_or_else(|| {
                EpError::KernelFailed(format!("ML Drift cannot concatenate inputs {shapes:?}"))
            })?;
            let mut error = [0; 1024];
            // SAFETY: the shape array has one positive BHWC descriptor per native input.
            let handle = unsafe {
                (self.backend.compile_concat)(
                    shape.inputs.as_ptr().cast(),
                    shape.inputs.len(),
                    shape.axis,
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            return Ok(Box::new(DriftKernel {
                handle: NonNull::new(handle).ok_or_else(|| diagnostic("compile Concat", &error))?,
                output_shapes: vec![Some(shape.output)],
                input_shapes: shapes.to_vec(),
                backend: Arc::clone(&self.backend),
            }));
        }
        if let Some(transpose) = transpose::FlatTranspose::parse(node, opset, shapes) {
            return Ok(transpose.prepare(Arc::clone(&self.backend)));
        }
        if let Lowering::Layout(op) = lowering {
            let shape = layout_shape(op, node, opset, shapes).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift cannot lower {} with these attributes and input shapes {shapes:?}",
                    node.op_type
                ))
            })?;
            let mut error = [0; 1024];
            // SAFETY: the backend borrows two four-element layout descriptors.
            let handle = unsafe {
                (self.backend.compile_layout)(
                    shape.native_op as u32,
                    shape.input.as_ptr(),
                    shape.permutation.as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            return Ok(Box::new(DriftKernel {
                handle: NonNull::new(handle)
                    .ok_or_else(|| diagnostic("compile layout operation", &error))?,
                output_shapes: vec![Some(shape.output)],
                input_shapes: shapes.to_vec(),
                backend: Arc::clone(&self.backend),
            }));
        }
        let Lowering::Elementwise { code, inputs } = lowering else {
            let shape = matmul_shape(shapes).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift does not support MatMul input shapes {shapes:?}"
                ))
            })?;
            let mut error = [0; 1024];
            // SAFETY: all dimensions are positive and products fit Drift's index type.
            let handle = unsafe {
                (self.backend.compile_matmul)(
                    shape.batch,
                    shape.right_batch,
                    shape.rows,
                    shape.inner,
                    shape.columns,
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            return Ok(Box::new(DriftKernel {
                handle: NonNull::new(handle).ok_or_else(|| diagnostic("compile MatMul", &error))?,
                output_shapes: vec![Some(shape.output)],
                input_shapes: shapes.to_vec(),
                backend: Arc::clone(&self.backend),
            }));
        };
        if inputs == 2 && shapes.len() == 2 && shapes[0] != shapes[1] {
            let shape = broadcast_shape(shapes).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift cannot broadcast {} inputs {shapes:?}",
                    node.op_type
                ))
            })?;
            let mut error = [0; 1024];
            // SAFETY: the backend borrows two positive four-element shapes.
            let handle = unsafe {
                (self.backend.compile_broadcast)(
                    code,
                    shape.left.as_ptr(),
                    shape.right.as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            };
            let kernel = Box::new(DriftKernel {
                handle: NonNull::new(handle)
                    .ok_or_else(|| diagnostic("compile broadcast", &error))?,
                output_shapes: vec![Some(shape.output)],
                input_shapes: shapes.to_vec(),
                backend: Arc::clone(&self.backend),
            });
            return Ok(packed_binary::prepare(
                code,
                shapes,
                Arc::clone(&self.backend),
                kernel,
            ));
        }
        let shape = drift_shape(shapes).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift {} requires equal nonempty inputs, got {shapes:?}",
                node.op_type
            ))
        })?;
        let program = DriftNode {
            op: code,
            left: 0,
            right: 1,
        };
        let output = inputs as u32;
        let mut error = [0; 1024];
        // SAFETY: this call borrows the descriptors only during compilation.
        let handle = unsafe {
            (self.backend.compile)(
                shape.as_ptr(),
                shape.len(),
                inputs as u32,
                &program,
                1,
                &output,
                1,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        let kernel = Box::new(DriftKernel {
            handle: NonNull::new(handle).ok_or_else(|| diagnostic("compile", &error))?,
            output_shapes: vec![Some(shapes[0].clone())],
            input_shapes: shapes.to_vec(),
            backend: Arc::clone(&self.backend),
        });
        if inputs == 2 {
            Ok(packed_binary::prepare(
                code,
                shapes,
                Arc::clone(&self.backend),
                kernel,
            ))
        } else {
            Ok(packed_unary::prepare(
                code,
                shapes,
                Arc::clone(&self.backend),
                kernel,
            ))
        }
    }

    fn allocate(&self, size: usize, alignment: usize) -> Result<DeviceBuffer> {
        self.host.allocate(size, alignment)
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> Result<()> {
        self.host.deallocate(buffer)
    }
    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<()> {
        self.host.copy(src, dst, size)
    }
    fn copy_async(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<Fence> {
        self.host.copy_async(src, dst, size)
    }
    fn sync(&self) -> Result<()> {
        Ok(())
    }
}

fn metadata_op(node: &Node, opset: u64) -> bool {
    node.is_default_domain()
        && opset >= 1
        && matches!(node.inputs.as_slice(), [Some(_)])
        && matches!(node.outputs.as_slice(), [Some(_)])
        && match node.op_type.as_str() {
            "Shape" => node.attributes.iter().all(|(name, value)| {
                opset >= 15 && matches!(name.as_str(), "start" | "end") && value.as_int().is_some()
            }),
            "Size" => node.attributes.is_empty(),
            _ => false,
        }
}

enum FillValue {
    Float32(f32),
    Words {
        dtype: DataType,
        pattern: [u32; 2],
        pattern_words: i32,
    },
}

impl FillValue {
    fn dtype(&self) -> DataType {
        match self {
            Self::Float32(_) => DataType::Float32,
            Self::Words { dtype, .. } => *dtype,
        }
    }
}

fn constant_fill(node: &Node, opset: u64) -> Option<FillValue> {
    if !node.is_default_domain()
        || node.op_type != "ConstantOfShape"
        || opset < 9
        || !matches!(node.inputs.as_slice(), [Some(_)])
        || node.outputs.len() != 1
        || node.attributes.len() > 1
    {
        return None;
    }
    if node.attributes.is_empty() {
        return Some(FillValue::Float32(0.0));
    }
    let onnx_runtime_ir::Attribute::Tensor(value) = node.attr("value")? else {
        return None;
    };
    if value.dims != [1] {
        return None;
    }
    if value.dtype == DataType::Float32 {
        return Some(FillValue::Float32(f32::from_le_bytes(
            (&value.data[..]).try_into().ok()?,
        )));
    }
    let width = value.dtype.byte_size();
    if !cfg!(target_endian = "little")
        || value.dtype.is_complex()
        || !matches!(width, 1 | 2 | 4 | 8)
        || value.data.len() != width
    {
        return None;
    }
    let pattern_words = width.div_ceil(4);
    let mut pattern = [0; 2];
    for (word, dst) in pattern.iter_mut().take(pattern_words).enumerate() {
        let bytes = std::array::from_fn(|byte| value.data[(word * 4 + byte) % width]);
        *dst = u32::from_le_bytes(bytes);
    }
    Some(FillValue::Words {
        dtype: value.dtype,
        pattern,
        pattern_words: pattern_words as i32,
    })
}

fn fill_rank(shapes: &[Vec<usize>]) -> Option<usize> {
    let [shape] = shapes else { return None };
    let [rank] = shape.as_slice() else {
        return None;
    };
    (*rank <= 4).then_some(*rank)
}

struct FillKernel {
    backend: Arc<Backend>,
    rank: usize,
    value: FillValue,
    compiled: Mutex<Option<(FillGeometry, DeviceGraph)>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum FillGeometry {
    Float32([i32; 4]),
    Words(i32),
}

impl Kernel for FillKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([shape], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift ConstantOfShape requires one shape and one output; provide both tensors"
                    .into(),
            ));
        };
        let source = shape.data_ptr::<i64>();
        if shape.dtype != DataType::Int64
            || shape.shape != [self.rank]
            || !shape.device.device_type.is_host_accessible()
            || !shape.is_contiguous()
            || shape.is_absent()
            || (self.rank > 0 && (source.is_null() || !source.is_aligned()))
            || output.shape.len() != self.rank
            || output.dtype != self.value.dtype()
            || !output.device.device_type.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift ConstantOfShape requires a dense INT64 shape and {:?} output; provide matching host tensors",
                self.value.dtype()
            )));
        }
        shape.validate()?;
        output.validate()?;
        let values = if self.rank == 0 {
            &[]
        } else {
            // SAFETY: the validated shape view spans the compiled number of INT64 values.
            unsafe { std::slice::from_raw_parts(source, self.rank) }
        };
        if !values
            .iter()
            .zip(output.shape)
            .all(|(&requested, &actual)| usize::try_from(requested) == Ok(actual))
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift ConstantOfShape requested dimensions {values:?} do not match output {:?}; provide nonnegative dimensions and a matching output",
                output.shape
            )));
        }
        if output.shape.contains(&0) {
            return Ok(());
        }
        let dims = bhwc(output.shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift cannot fill output {:?}; use at most four dimensions within GPU indexing limits",
                output.shape
            ))
        })?;
        let destination = output.data_ptr_mut::<u8>();
        if destination.is_null()
            || (matches!(self.value, FillValue::Float32(_))
                && !destination.cast::<f32>().is_aligned())
        {
            return Err(EpError::KernelFailed(
                "ML Drift ConstantOfShape output is null or unaligned; provide a valid host buffer"
                    .into(),
            ));
        }
        let geometry = match &self.value {
            FillValue::Float32(_) => FillGeometry::Float32(dims),
            FillValue::Words { .. } => {
                validate_disjoint_buffers(
                    "ConstantOfShape",
                    source.cast(),
                    shape.byte_size(),
                    destination,
                    output.byte_size(),
                )?;
                let words = i32::try_from(output.byte_size().div_ceil(4))
                    .ok()
                    .filter(|&words| words <= i32::MAX - 3)
                    .ok_or_else(|| {
                        EpError::KernelFailed(
                            "ML Drift ConstantOfShape output exceeds GPU word indexing limits; use a smaller shape".into(),
                        )
                    })?;
                FillGeometry::Words(words)
            }
        };
        let mut cache = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(
                "ML Drift ConstantOfShape graph lock was poisoned; recreate the Session".into(),
            )
        })?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == geometry => graph,
            _ => {
                // SAFETY: the dimensions, word count, pattern width and error buffer are valid.
                let handle = unsafe {
                    match (&self.value, geometry) {
                        (FillValue::Float32(_), FillGeometry::Float32(dims)) => {
                            (self.backend.compile_expand)(
                                [1; 4].as_ptr(),
                                dims.as_ptr(),
                                error.as_mut_ptr(),
                                error.len(),
                            )
                        }
                        (
                            FillValue::Words { pattern_words, .. },
                            FillGeometry::Words(words),
                        ) => (self.backend.compile_word_fill)(
                            words,
                            *pattern_words,
                            error.as_mut_ptr(),
                            error.len(),
                        ),
                        _ => return Err(EpError::KernelFailed(
                            "ML Drift ConstantOfShape compiled inconsistent output geometry; recreate the Session".into(),
                        )),
                    }
                };
                &cache
                    .insert((
                        geometry,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile ConstantOfShape", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        match &self.value {
            FillValue::Float32(value) => {
                // SAFETY: the fill scalar and validated output remain live through the call.
                let status = unsafe {
                    (graph.backend.run)(
                        graph.handle.as_ptr(),
                        [std::ptr::from_ref(value).cast::<c_void>()].as_ptr(),
                        [destination.cast::<c_void>()].as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                if status != 0 {
                    return Err(diagnostic("execute ConstantOfShape", &error));
                }
                Ok(())
            }
            FillValue::Words { pattern, .. } => {
                // SAFETY: the validated output is writable and disjoint from the shape input.
                unsafe {
                    word_buffer::with_word_output(destination, output.byte_size(), |dst| {
                        let status = (graph.backend.run)(
                            graph.handle.as_ptr(),
                            [pattern.as_ptr().cast()].as_ptr(),
                            [dst.cast()].as_ptr(),
                            error.as_mut_ptr(),
                            error.len(),
                        );
                        if status != 0 {
                            return Err(diagnostic("execute ConstantOfShape", &error));
                        }
                        Ok(())
                    })
                }
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
enum SelectOp {
    Equal = 0,
    Where = 1,
    Less = 2,
    LessOrEqual = 3,
    Greater = 4,
    GreaterOrEqual = 5,
    And = 6,
    Or = 7,
    Xor = 8,
    Not = 9,
    IsNaN = 10,
    IsInf = 11,
    IsPositiveInf = 12,
    IsNegativeInf = 13,
    IsNeitherInf = 14,
}

impl SelectOp {
    fn for_node(node: &Node, opset: u64) -> Option<Self> {
        if !node.is_default_domain()
            || node.outputs.len() != 1
            || node.inputs.iter().any(Option::is_none)
            || (node.op_type != "IsInf" && !node.attributes.is_empty())
        {
            return None;
        }
        match (node.op_type.as_str(), node.inputs.len()) {
            ("Equal", 2) if opset >= 11 => Some(Self::Equal),
            ("Where", 3) if opset >= 9 => Some(Self::Where),
            ("Less", 2) if opset >= 7 => Some(Self::Less),
            ("LessOrEqual", 2) if opset >= 12 => Some(Self::LessOrEqual),
            ("Greater", 2) if opset >= 7 => Some(Self::Greater),
            ("GreaterOrEqual", 2) if opset >= 12 => Some(Self::GreaterOrEqual),
            ("And", 2) if opset >= 7 => Some(Self::And),
            ("Or", 2) if opset >= 7 => Some(Self::Or),
            ("Xor", 2) if opset >= 7 => Some(Self::Xor),
            ("Not", 1) if opset >= 1 => Some(Self::Not),
            ("IsNaN", 1) if opset >= 9 => Some(Self::IsNaN),
            ("IsInf", 1) if opset >= 10 => {
                if node
                    .attributes
                    .keys()
                    .any(|key| !matches!(key.as_str(), "detect_positive" | "detect_negative"))
                {
                    return None;
                }
                let flag = |name| match node.attr(name) {
                    None => Some(true),
                    Some(value) => match value.as_int()? {
                        0 => Some(false),
                        1 => Some(true),
                        _ => None,
                    },
                };
                Some(match (flag("detect_positive")?, flag("detect_negative")?) {
                    (true, true) => Self::IsInf,
                    (true, false) => Self::IsPositiveInf,
                    (false, true) => Self::IsNegativeInf,
                    (false, false) => Self::IsNeitherInf,
                })
            }
            _ => None,
        }
    }

    fn inputs(self) -> &'static [DataType] {
        match self {
            Self::And | Self::Or | Self::Xor => &[DataType::Bool; 2],
            Self::Not => &[DataType::Bool],
            Self::IsNaN
            | Self::IsInf
            | Self::IsPositiveInf
            | Self::IsNegativeInf
            | Self::IsNeitherInf => &[DataType::Float32],
            Self::Equal | Self::Less | Self::LessOrEqual | Self::Greater | Self::GreaterOrEqual => {
                &[DataType::Float32; 2]
            }
            Self::Where => &[DataType::Bool, DataType::Float32, DataType::Float32],
        }
    }

    fn output(self) -> DataType {
        match self {
            Self::Where => DataType::Float32,
            _ => DataType::Bool,
        }
    }
}

type SelectShape = (Vec<usize>, Vec<[i32; 4]>, [i32; 4]);

fn select_shape(shapes: &[Vec<usize>]) -> Option<SelectShape> {
    let inputs = shapes
        .iter()
        .map(|shape| bhwc(shape))
        .collect::<Option<Vec<_>>>()?;
    let output = shapes.iter().try_fold(Vec::new(), |output, input| {
        onnx_runtime_ir::broadcast_shapes(&output, input).ok()
    })?;
    let dims = bhwc(&output)?;
    Some((output, inputs, dims))
}

struct SelectKernel {
    graph: DeviceGraph,
    select: SelectOp,
    input_shapes: Vec<Vec<usize>>,
    output_shape: Vec<usize>,
}

impl Kernel for SelectKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let [output] = outputs else {
            return Err(EpError::KernelFailed(
                "ML Drift comparison or selection needs one output".into(),
            ));
        };
        if inputs.len() != self.input_shapes.len()
            || inputs
                .iter()
                .zip(&self.input_shapes)
                .zip(self.select.inputs())
                .any(|((input, shape), dtype)| {
                    input.shape != shape
                        || input.dtype != *dtype
                        || !input.is_contiguous()
                        || input.is_absent()
                        || !input.device.device_type.is_host_accessible()
                })
            || output.dtype != self.select.output()
            || output.shape != self.output_shape
            || !output.is_contiguous()
            || output.is_absent()
            || !output.device.device_type.is_host_accessible()
        {
            return Err(EpError::KernelFailed(
                "ML Drift comparison or selection needs dense host tensors matching the compiled signature"
                    .into(),
            ));
        }
        let mut predicates = Vec::new();
        let mut source = Vec::with_capacity(inputs.len());
        for (input, dtype) in inputs.iter().zip(self.select.inputs()) {
            if *dtype == DataType::Bool {
                let data = input.data_ptr::<u8>();
                if data.is_null() {
                    return Err(EpError::KernelFailed(
                        "ML Drift predicate input is null".into(),
                    ));
                }
                // SAFETY: this dense BOOL input contains one byte per element.
                let bytes =
                    unsafe { std::slice::from_raw_parts(data, input.shape.iter().product()) };
                let lanes: Vec<i32> = bytes.iter().map(|&value| i32::from(value != 0)).collect();
                source.push(lanes.as_ptr().cast::<c_void>());
                predicates.push(lanes);
            } else {
                let ptr = input.data_ptr::<f32>();
                if ptr.is_null() || !ptr.is_aligned() {
                    return Err(EpError::KernelFailed(
                        "ML Drift comparison or selection input is null or unaligned".into(),
                    ));
                }
                source.push(ptr.cast::<c_void>());
            }
        }
        let mut bool_lanes = Vec::new();
        let destination = if self.select.output() == DataType::Bool {
            bool_lanes.resize(self.output_shape.iter().product(), 0i32);
            bool_lanes.as_mut_ptr().cast::<c_void>()
        } else {
            let ptr = output.data_ptr_mut::<f32>();
            if ptr.is_null() || !ptr.is_aligned() {
                return Err(EpError::KernelFailed(
                    "ML Drift Where output is null or unaligned".into(),
                ));
            }
            ptr.cast::<c_void>()
        };
        let mut error = [0; 1024];
        // SAFETY: all storage covers the compiled shapes and remains alive for this call.
        let status = unsafe {
            (self.graph.backend.run)(
                self.graph.handle.as_ptr(),
                source.as_ptr(),
                [destination].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute comparison or selection", &error));
        }
        if self.select.output() == DataType::Bool {
            let ptr = output.data_ptr_mut::<u8>();
            if ptr.is_null() {
                return Err(EpError::KernelFailed(
                    "ML Drift predicate output is null".into(),
                ));
            }
            // SAFETY: the dense BOOL output has one byte for every wire-format lane.
            let output_bytes = unsafe { std::slice::from_raw_parts_mut(ptr, bool_lanes.len()) };
            for (byte, lane) in output_bytes.iter_mut().zip(bool_lanes) {
                *byte = lane as u8;
            }
        }
        Ok(())
    }
}

fn is_expand(node: &Node, opset: u64) -> bool {
    node.is_default_domain()
        && node.op_type == "Expand"
        && opset >= 8
        && matches!(node.inputs.as_slice(), [Some(_), Some(_)])
        && node.outputs.len() == 1
        && node.attributes.is_empty()
}

fn is_tile(node: &Node, opset: u64) -> bool {
    node.is_default_domain()
        && node.op_type == "Tile"
        && opset >= 6
        && matches!(node.inputs.as_slice(), [Some(_), Some(_)])
        && node.outputs.len() == 1
        && node.attributes.is_empty()
}

fn expand_input_shape(shapes: &[Vec<usize>]) -> Option<[i32; 4]> {
    let [input, target] = shapes else { return None };
    let [rank] = target.as_slice() else {
        return None;
    };
    if *rank > 5 {
        return None;
    }
    expand_bhwc(input)
}

fn expand_bhwc(shape: &[usize]) -> Option<[i32; 4]> {
    match shape {
        [1, rest @ ..] if rest.len() == 4 => bhwc(rest),
        _ => bhwc(shape),
    }
}

fn word_expand_width(dtype: DataType) -> Option<usize> {
    let width = dtype.byte_size();
    (cfg!(target_endian = "little")
        && dtype != DataType::Float32
        && matches!(width, 1 | 2 | 4 | 8 | 16))
    .then_some(width)
}

struct RepeatKernel {
    tile: bool,
    backend: Arc<Backend>,
    input_shape: Vec<usize>,
    input_dims: [i32; 4],
    rank: usize,
    compiled: Mutex<Option<DriftKernel>>,
    word_compiled: Mutex<Option<(Vec<usize>, usize, DeviceGraph)>>,
}

impl RepeatKernel {
    fn execute_word_expand(
        &self,
        input: &TensorView,
        target: &TensorView,
        outputs: &mut [TensorMut],
        output_shape: &[usize],
    ) -> Result<()> {
        let [output] = outputs else {
            return Err(EpError::KernelFailed(
                "ML Drift word Expand requires one output; provide a matching output tensor".into(),
            ));
        };
        let width = word_expand_width(input.dtype).filter(|_| !self.tile).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift word Expand cannot use {:?}; choose a supported byte-aligned fixed-width dtype",
                input.dtype
            ))
        })?;
        if input.is_absent()
            || output.is_absent()
            || input.shape != self.input_shape
            || output.shape != output_shape
            || output.dtype != input.dtype
            || !input.is_contiguous()
            || !output.is_contiguous()
            || !input.device.is_host_accessible()
            || !output.device.is_host_accessible()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift word Expand needs dense host-accessible {:?} tensors with shapes {:?} and {output_shape:?}; provide matching input and output buffers",
                input.dtype, self.input_shape
            )));
        }
        input.validate()?;
        output.validate()?;
        if output_shape.contains(&0) {
            return Ok(());
        }
        let output_dims = expand_bhwc(output_shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift word Expand cannot represent output shape {output_shape:?}; use at most four dimensions or a leading singleton for rank five"
            ))
        })?;
        let input_bytes = input.byte_size();
        let output_bytes = output.byte_size();
        if input_bytes.div_ceil(4) > (i32::MAX - 3) as usize
            || output_bytes.div_ceil(4) > (i32::MAX - 3) as usize
        {
            return Err(EpError::KernelFailed(
                "ML Drift word Expand exceeds GPU word indexing limits; use smaller shapes".into(),
            ));
        }
        let source = input.data_ptr::<u8>();
        let destination = output.data_ptr_mut::<u8>();
        validate_disjoint_buffers("Expand", source, input_bytes, destination, output_bytes)?;
        validate_disjoint_buffers(
            "Expand shape",
            target.data_ptr::<u8>(),
            target.byte_size(),
            destination,
            output_bytes,
        )?;
        let mut cache = self.word_compiled.lock().map_err(|_| {
            EpError::KernelFailed(
                "ML Drift word Expand graph lock was poisoned; recreate the Session".into(),
            )
        })?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((shape, cached_width, graph))
                if shape == output_shape && *cached_width == width =>
            {
                graph
            }
            _ => {
                // SAFETY: both descriptors contain four checked dimensions and width is supported.
                let handle = unsafe {
                    (self.backend.compile_word_expand)(
                        self.input_dims.as_ptr(),
                        output_dims.as_ptr(),
                        width as i32,
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &cache
                    .insert((
                        output_shape.to_vec(),
                        width,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile word Expand", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .2
            }
        };
        // SAFETY: the validated dense input and output are disjoint and live through the run.
        unsafe {
            let source = std::slice::from_raw_parts(source, input_bytes);
            word_buffer::with_word_buffers(source, destination, output_bytes, |src, dst| {
                let status = (graph.backend.run)(
                    graph.handle.as_ptr(),
                    [src.cast()].as_ptr(),
                    [dst.cast()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if status != 0 {
                    return Err(diagnostic("execute word Expand", &error));
                }
                Ok(())
            })
        }
    }
}

impl Kernel for RepeatKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let operator = if self.tile { "Tile" } else { "Expand" };
        let [input, target] = inputs else {
            return Err(EpError::KernelFailed(format!(
                "ML Drift {operator} requires data and an INT64 shape parameter"
            )));
        };
        let data = target.data_ptr::<i64>();
        if target.dtype != DataType::Int64
            || target.shape != [self.rank]
            || !target.device.device_type.is_host_accessible()
            || !target.is_contiguous()
            || target.is_absent()
            || (self.rank > 0 && (data.is_null() || !data.is_aligned()))
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift {operator} requires a dense rank-one INT64 parameter"
            )));
        }
        if input.dtype != DataType::Float32 {
            target.validate()?;
        }
        let values = if self.rank == 0 {
            &[]
        } else {
            // SAFETY: the validated dense INT64 view provides exactly rank elements.
            unsafe { std::slice::from_raw_parts(data, self.rank) }
        };
        let target_shape = values
            .iter()
            .map(|&dim| {
                usize::try_from(dim).map_err(|_| {
                    EpError::KernelFailed(format!(
                        "ML Drift {operator} parameter {dim} is out of range"
                    ))
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let output_shape = if self.tile {
            if target_shape.len() != self.input_shape.len() {
                return Err(EpError::KernelFailed(
                    "ML Drift Tile repeat count must match the input rank".into(),
                ));
            }
            self.input_shape.iter().zip(&target_shape).map(|(&extent, &repeat)| {
                extent.checked_mul(repeat).filter(|&value| value > 0).ok_or_else(|| {
                    EpError::KernelFailed(format!("ML Drift Tile cannot repeat extent {extent} by {repeat} on this GPU"))
                })
            }).collect::<Result<Vec<_>>>()?
        } else {
            onnx_runtime_ir::broadcast_shapes(&self.input_shape, &target_shape)
                .map_err(|error| EpError::KernelFailed(error.to_string()))?
        };
        if input.dtype != DataType::Float32 {
            return self.execute_word_expand(input, target, outputs, &output_shape);
        }
        let output_dims = expand_bhwc(&output_shape).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift {operator} needs positive dimensions and a leading singleton for rank five: {output_shape:?}"
            ))
        })?;
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| EpError::KernelFailed("ML Drift Expand graph lock was poisoned".into()))?;
        if let Some(kernel) = cache.as_ref().filter(|kernel| {
            kernel.output_shapes.first().and_then(Option::as_ref) == Some(&output_shape)
        }) {
            return kernel.execute(&inputs[..1], outputs);
        }
        let mut error = [0; 1024];
        // SAFETY: both descriptors hold four positive BHWC dimensions.
        let handle = unsafe {
            if self.tile {
                (self.backend.compile_layout)(
                    14,
                    self.input_dims.as_ptr(),
                    output_dims.as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            } else {
                (self.backend.compile_expand)(
                    self.input_dims.as_ptr(),
                    output_dims.as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                )
            }
        };
        let kernel = cache.insert(DriftKernel {
            handle: NonNull::new(handle).ok_or_else(|| {
                diagnostic(
                    if self.tile {
                        "compile Tile"
                    } else {
                        "compile Expand"
                    },
                    &error,
                )
            })?,
            output_shapes: vec![Some(output_shape)],
            input_shapes: vec![self.input_shape.clone()],
            backend: Arc::clone(&self.backend),
        });
        kernel.execute(&inputs[..1], outputs)
    }
}

#[derive(Clone, Copy)]
struct Trilu {
    upper: bool,
    has_diagonal: bool,
}

impl Trilu {
    fn for_node(node: &Node, opset: u64) -> Option<Self> {
        if !node.is_default_domain()
            || node.op_type != "Trilu"
            || opset < 14
            || node.outputs.len() != 1
        {
            return None;
        }
        let has_diagonal = match node.inputs.as_slice() {
            [Some(_)] | [Some(_), None] => false,
            [Some(_), Some(_)] => true,
            _ => return None,
        };
        let upper = match node.attributes.len() {
            0 => true,
            1 => match node.attr("upper")?.as_int()? {
                0 => false,
                1 => true,
                _ => return None,
            },
            _ => return None,
        };
        Some(Self {
            upper,
            has_diagonal,
        })
    }

    fn accepts_dtypes(self, dtypes: &[DataType]) -> bool {
        match (self.has_diagonal, dtypes) {
            (true, [_, DataType::Int64]) | (false, [_] | [_, _]) => true,
            _ => false,
        }
    }

    fn storage_bytes(self, [matrices, rows, columns]: [i32; 3], dtype: DataType) -> Option<usize> {
        let width = dtype.byte_size();
        // E8M0 has no zero encoding for masked elements.
        if matrices < 0
            || rows < 0
            || columns < 0
            || !matches!(width, 1 | 2 | 4 | 8 | 16)
            || dtype == DataType::Float8E8M0
            || (width != 4 && !cfg!(target_endian = "little"))
        {
            return None;
        }
        let bytes = (matrices as usize)
            .checked_mul(rows as usize)?
            .checked_mul(columns as usize)?
            .checked_mul(width)?;
        let words = bytes.checked_add(3)? / 4;
        (bytes <= isize::MAX as usize && words <= (i32::MAX - 3) as usize).then_some(bytes)
    }

    fn geometry(self, shapes: &[Vec<usize>]) -> Option<[i32; 3]> {
        let shape = match (self.has_diagonal, shapes) {
            (true, [matrix, diagonal]) if diagonal.is_empty() => matrix,
            (false, [matrix]) => matrix,
            (false, [matrix, absent]) if absent.is_empty() => matrix,
            _ => return None,
        };
        if shape.len() < 2 {
            return None;
        }
        if shape.contains(&0) {
            return Some([0, 0, 0]);
        }
        let dimensions = checked_dims(shape)?;
        let [leading @ .., rows, columns] = dimensions.as_slice() else {
            return None;
        };
        Some([leading.iter().product(), *rows, *columns])
    }

    fn diagonal(self, inputs: &[TensorView], rows: i32, columns: i32) -> Result<i32> {
        let bad_diagonal = || {
            EpError::KernelFailed(
                "ML Drift Trilu k must be an aligned dense host scalar INT64 tensor".into(),
            )
        };
        if !self.has_diagonal {
            return match inputs {
                [_] => Ok(0),
                [_, absent] if absent.is_absent() => Ok(0),
                _ => Err(bad_diagonal()),
            };
        }
        let [_, input] = inputs else {
            return Err(bad_diagonal());
        };
        let value = input.data_ptr::<i64>();
        if input.dtype != DataType::Int64
            || !input.shape.is_empty()
            || !input.device.device_type.is_host_accessible()
            || input.is_absent()
            || value.is_null()
            || !value.is_aligned()
        {
            return Err(bad_diagonal());
        }
        // SAFETY: the checked, live scalar contains one aligned INT64.
        let k = unsafe { *value };
        // Every actual col - row is strictly between these bounds. Clamping
        // outside them preserves both inequalities, including INT64 extrema.
        Ok(k.clamp(-i64::from(rows), i64::from(columns)) as i32)
    }
}

struct TriluKernel {
    graph: Option<DeviceGraph>,
    packed_graph: Mutex<Option<(usize, DeviceGraph)>>,
    spec: Trilu,
    shape: Vec<usize>,
    matrices: i32,
    rows: i32,
    columns: i32,
}

impl TriluKernel {
    unsafe fn dispatch(
        graph: &DeviceGraph,
        source: *const u32,
        destination: *mut u32,
        diagonal: i32,
    ) -> Result<()> {
        let mut error = [0; 1024];
        // SAFETY: the caller supplies live word-aligned buffers covering the graph's ports.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [
                    source.cast::<c_void>(),
                    (&raw const diagonal).cast::<c_void>(),
                ]
                .as_ptr(),
                [destination.cast::<c_void>()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute Trilu", &error));
        }
        Ok(())
    }
}

impl Kernel for TriluKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let (Some(input), [output]) = (inputs.first(), outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift Trilu requires one matrix input and output".into(),
            ));
        };
        let bytes = self
            .spec
            .storage_bytes([self.matrices, self.rows, self.columns], input.dtype)
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift Trilu cannot represent {:?} input with shape {:?}; use a supported fixed-width dtype and smaller tensor",
                    input.dtype, self.shape
                ))
            })?;
        if output.dtype != input.dtype
            || input.shape != self.shape
            || output.shape != self.shape
            || !input.device.device_type.is_host_accessible()
            || !output.device.device_type.is_host_accessible()
            || !input.is_contiguous()
            || !output.is_contiguous()
            || input.is_absent()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Trilu requires dense host input and output of the same dtype and shape {:?}; got {:?} and {:?}",
                self.shape, input.dtype, output.dtype,
            )));
        }
        input.validate()?;
        output.validate()?;
        let diagonal = self.spec.diagonal(inputs, self.rows, self.columns)?;
        if bytes == 0 {
            return Ok(());
        }
        let base_graph = self.graph.as_ref().ok_or_else(|| {
            EpError::KernelFailed(
                "ML Drift Trilu has no graph for a nonempty tensor; rebuild the Session and retry"
                    .into(),
            )
        })?;
        let source = input.data_ptr::<u8>();
        let destination = output.data_ptr_mut::<u8>();
        let width = input.dtype.byte_size();
        if width == 4 && source.cast::<u32>().is_aligned() && destination.cast::<u32>().is_aligned()
        {
            // SAFETY: validated four-byte tensors cover the existing graph's ports.
            return unsafe {
                Self::dispatch(base_graph, source.cast(), destination.cast(), diagonal)
            };
        }
        validate_disjoint_buffers("Trilu", source, bytes, destination, bytes)?;
        let mut packed = self.packed_graph.lock().map_err(|_| {
            EpError::KernelFailed(
                "ML Drift Trilu graph cache is poisoned; rebuild the Session and retry".into(),
            )
        })?;
        let graph = if width == 4 {
            base_graph
        } else {
            match packed.as_ref() {
                Some((cached_width, graph)) if *cached_width == width => graph,
                _ => {
                    let mut error = [0; 1024];
                    // SAFETY: geometry, width and the error buffer were validated.
                    let handle = unsafe {
                        (base_graph.backend.compile_trilu)(
                            self.matrices,
                            self.rows,
                            self.columns,
                            width as u32,
                            u32::from(self.spec.upper),
                            error.as_mut_ptr(),
                            error.len(),
                        )
                    };
                    &packed
                        .insert((
                            width,
                            DeviceGraph {
                                handle: NonNull::new(handle)
                                    .ok_or_else(|| diagnostic("compile packed Trilu", &error))?,
                                backend: Arc::clone(&base_graph.backend),
                            },
                        ))
                        .1
                }
            }
        };
        // SAFETY: validated host views cover the logical bytes and are disjoint;
        // staging pads partial words and the backend finishes synchronously.
        unsafe {
            let source = std::slice::from_raw_parts(source, bytes);
            word_buffer::with_word_buffers(source, destination, bytes, |source, destination| {
                Self::dispatch(graph, source, destination, diagonal)
            })
        }
    }
}

fn is_cast_like(node: &Node, opset: u64) -> bool {
    node.is_default_domain()
        && node.op_type == "CastLike"
        && opset >= 15
        && matches!(node.inputs.as_slice(), [Some(_), Some(_)])
        && matches!(node.outputs.as_slice(), [Some(_)])
        && node.attributes.iter().all(|(name, attr)| {
            opset >= 19 && name == "saturate" && matches!(attr.as_int(), Some(0 | 1))
        })
}

struct CastLikeKernel {
    copy: WordLayoutKernel,
    convert: Mutex<Option<Box<dyn Kernel>>>,
}

impl Kernel for CastLikeKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([source, target], [output]) = (inputs, &*outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift CastLike needs data, a type template, and one output".into(),
            ));
        };
        if target.is_absent() || target.dtype != output.dtype {
            return Err(EpError::KernelFailed(format!(
                "ML Drift CastLike output dtype {:?} must match its type template {:?}",
                output.dtype, target.dtype
            )));
        }
        let input = std::slice::from_ref(source);
        if source.dtype == target.dtype {
            return self.copy.execute(input, outputs);
        }
        if !cfg!(target_endian = "little")
            || !matches!(
                (source.dtype, target.dtype),
                (DataType::Int64 | DataType::Bool, DataType::Float32)
            )
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift CastLike does not support converting {:?} to {:?}",
                source.dtype, target.dtype
            )));
        }
        let mut cached = self.convert.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift CastLike conversion cache lock is poisoned".into())
        })?;
        let shape = &self.copy.input_shape;
        let kernel = match cached.as_ref() {
            Some(kernel) => kernel,
            None => cached.insert(CastF32Kernel::compile(
                &self.copy.backend,
                std::slice::from_ref(shape),
                shape.clone(),
            )?),
        };
        kernel.execute(input, outputs)
    }
}

fn cast_target(node: &Node, opset: u64) -> Option<DataType> {
    if !cfg!(target_endian = "little")
        || !node.is_default_domain()
        || node.op_type != "Cast"
        || opset < 6
        || !matches!(node.inputs.as_slice(), [Some(_)])
        || node.outputs.len() != 1
        || !node.attributes.iter().all(|(name, attr)| {
            name == "to"
                || (opset >= 19 && name == "saturate" && matches!(attr.as_int(), Some(0 | 1)))
        })
    {
        return None;
    }
    let target = i32::try_from(node.attr("to")?.as_int()?).ok()?;
    DataType::from_onnx(target)
}

fn is_f32_cast(node: &Node, opset: u64) -> bool {
    cast_target(node, opset) == Some(DataType::Float32)
}

fn cast_supported(source: DataType, target: DataType) -> bool {
    matches!(
        (source, target),
        (
            DataType::Int64
                | DataType::Int32
                | DataType::Bool
                | DataType::Float16
                | DataType::BFloat16,
            DataType::Float32
        ) | (DataType::Float32, DataType::Float16 | DataType::BFloat16)
    )
}

fn cast_elements(shapes: &[Vec<usize>]) -> Option<i32> {
    let [shape] = shapes else { return None };
    let size = shape
        .iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim))?;
    (size > 0 && size <= ((i32::MAX - 3) / 4) as usize).then_some(size as i32)
}

fn cast_elements_or_empty(shapes: &[Vec<usize>]) -> Option<i32> {
    let [shape] = shapes else { return None };
    if shape.contains(&0) {
        Some(0)
    } else {
        cast_elements(shapes)
    }
}

struct CastKernel {
    backend: Arc<Backend>,
    shape: Vec<usize>,
    target: DataType,
    compiled: Mutex<Option<(DataType, Box<dyn Kernel>)>>,
}

impl Kernel for CastKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, &*outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift Cast requires one input and one output".into(),
            ));
        };
        if !cast_supported(input.dtype, self.target)
            || output.dtype != self.target
            || input.shape != self.shape
            || output.shape != self.shape
            || !input.device.device_type.is_host_accessible()
            || !output.device.device_type.is_host_accessible()
            || !input.is_contiguous()
            || !output.is_contiguous()
            || input.is_absent()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Cast requires dense host input {:?} and output {:?} with shape {:?}; \
                 select a supported conversion or enable CPU fallback",
                input.dtype, self.target, self.shape
            )));
        }
        input.validate()?;
        output.validate()?;
        let count = cast_elements_or_empty(std::slice::from_ref(&self.shape)).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift Cast shape {:?} exceeds GPU limits; reduce the tensor size or enable CPU fallback",
                self.shape
            ))
        })?;
        if count == 0 {
            return Ok(());
        }
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed(
                "ML Drift Cast cache lock is poisoned; rebuild the Session and retry".into(),
            )
        })?;
        if compiled
            .as_ref()
            .is_none_or(|(dtype, _)| *dtype != input.dtype)
        {
            let kernel = if matches!(input.dtype, DataType::Int64 | DataType::Bool) {
                CastF32Kernel::compile(
                    &self.backend,
                    std::slice::from_ref(&self.shape),
                    self.shape.clone(),
                )?
            } else {
                NumericCastKernel::compile(
                    &self.backend,
                    count,
                    self.shape.clone(),
                    input.dtype,
                    self.target,
                )?
            };
            *compiled = Some((input.dtype, kernel));
        }
        compiled
            .as_ref()
            .expect("Cast was compiled")
            .1
            .execute(inputs, outputs)
    }
}

struct NumericCastKernel {
    graph: DeviceGraph,
    shape: Vec<usize>,
    source: DataType,
    target: DataType,
}

fn validate_disjoint_buffers(
    op: &str,
    source: *const u8,
    source_bytes: usize,
    destination: *mut u8,
    destination_bytes: usize,
) -> Result<()> {
    let start = source as usize;
    let output_start = destination as usize;
    let end = start.checked_add(source_bytes);
    let output_end = output_start.checked_add(destination_bytes);
    match (end, output_end) {
        (Some(end), Some(output_end))
            if source_bytes == 0
                || destination_bytes == 0
                || end <= output_start
                || output_end <= start =>
        {
            Ok(())
        }
        _ => Err(EpError::KernelFailed(format!(
            "ML Drift {op} input and output buffers overlap or overflow; use separate valid buffers"
        ))),
    }
}

impl NumericCastKernel {
    fn compile(
        backend: &Arc<Backend>,
        count: i32,
        shape: Vec<usize>,
        source: DataType,
        target: DataType,
    ) -> Result<Box<dyn Kernel>> {
        let mut error = [0; 1024];
        // SAFETY: count and the type pair were validated before compilation.
        let handle = unsafe {
            (backend.cast_numeric)(
                count,
                source as i32,
                target as i32,
                error.as_mut_ptr(),
                error.len(),
            )
        };
        Ok(Box::new(Self {
            graph: DeviceGraph {
                handle: NonNull::new(handle).ok_or_else(|| diagnostic("compile Cast", &error))?,
                backend: Arc::clone(backend),
            },
            shape,
            source,
            target,
        }))
    }
}

impl Kernel for NumericCastKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift Cast requires one input and one output".into(),
            ));
        };
        if input.dtype != self.source
            || output.dtype != self.target
            || input.shape != self.shape
            || output.shape != self.shape
        {
            return Err(EpError::KernelFailed(
                "ML Drift Cast input or output differs from the compiled conversion".into(),
            ));
        }
        let source_ptr = input.data_ptr::<u8>();
        let source_bytes = input.byte_size();
        let output_bytes = output.byte_size();
        let output_ptr = output.data_ptr_mut::<u8>();
        validate_disjoint_buffers("Cast", source_ptr, source_bytes, output_ptr, output_bytes)?;
        // SAFETY: the enclosing Cast validated the nonempty dense host input.
        let source = unsafe { std::slice::from_raw_parts(source_ptr, source_bytes) };
        let mut error = [0; 1024];
        // SAFETY: the output is writable, disjoint and lives through the synchronous run.
        unsafe {
            word_buffer::with_word_buffers(source, output_ptr, output_bytes, |src, dst| {
                let status = (self.graph.backend.run)(
                    self.graph.handle.as_ptr(),
                    [src.cast::<c_void>()].as_ptr(),
                    [dst.cast::<c_void>()].as_ptr(),
                    error.as_mut_ptr(),
                    error.len(),
                );
                if status != 0 {
                    return Err(diagnostic("execute Cast", &error));
                }
                Ok(())
            })
        }
    }
}

struct CastF32Kernel {
    graph: DeviceGraph,
    shape: Vec<usize>,
    output_shape: Vec<usize>,
}

impl CastF32Kernel {
    fn compile(
        backend: &Arc<Backend>,
        shapes: &[Vec<usize>],
        output_shape: Vec<usize>,
    ) -> Result<Box<dyn Kernel>> {
        let count = cast_elements(shapes).ok_or_else(|| {
            EpError::KernelFailed(format!("ML Drift cannot cast input shapes {shapes:?}"))
        })?;
        if output_shape
            .iter()
            .try_fold(1usize, |count, &dim| count.checked_mul(dim))
            != Some(count as usize)
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift cast output {output_shape:?} does not match the input element count"
            )));
        }
        let mut error = [0; 1024];
        // SAFETY: count is positive and was checked against the backend's bound.
        let handle = unsafe { (backend.cast_i64)(count, error.as_mut_ptr(), error.len()) };
        Ok(Box::new(Self {
            graph: DeviceGraph {
                handle: NonNull::new(handle).ok_or_else(|| diagnostic("compile Cast", &error))?,
                backend: Arc::clone(backend),
            },
            shape: shapes[0].clone(),
            output_shape,
        }))
    }
}

impl Kernel for CastF32Kernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([input], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift Cast requires one input and one output".into(),
            ));
        };
        let source = input.data_ptr::<u8>();
        let destination = output.data_ptr_mut::<f32>();
        if !matches!(input.dtype, DataType::Int64 | DataType::Bool)
            || output.dtype != DataType::Float32
            || input.shape != self.shape
            || output.shape != self.output_shape
            || !input.device.device_type.is_host_accessible()
            || !output.device.device_type.is_host_accessible()
            || !input.is_contiguous()
            || !output.is_contiguous()
            || input.is_absent()
            || output.is_absent()
            || source.is_null()
            || destination.is_null()
            || (input.dtype == DataType::Int64 && !source.cast::<i64>().is_aligned())
            || !destination.is_aligned()
        {
            return Err(EpError::KernelFailed(
                "ML Drift Cast requires dense INT64 or BOOL input and FP32 output".into(),
            ));
        }
        let bool_words = if input.dtype == DataType::Bool {
            // SAFETY: a validated dense BOOL view provides one byte per element.
            let bytes = unsafe { std::slice::from_raw_parts(source, self.shape.iter().product()) };
            // Pack the predicates as canonical integer words for the GPU cast.
            bytes.iter().map(|&value| i64::from(value != 0)).collect()
        } else {
            Vec::new()
        };
        let source = if input.dtype == DataType::Bool {
            bool_words.as_ptr().cast::<c_void>()
        } else {
            source.cast::<c_void>()
        };
        let mut error = [0; 1024];
        // SAFETY: each little-endian INT64 provides two 32-bit words in the input.
        // Both views span all compiled elements and outlive the synchronous call.
        let status = unsafe {
            (self.graph.backend.run)(
                self.graph.handle.as_ptr(),
                [source].as_ptr(),
                [destination.cast::<c_void>()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute Cast", &error));
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum WordLayout {
    Unsqueeze,
    Squeeze,
    SqueezeAll,
    Flatten { axis: i64 },
    Identity,
    Reshape { allow_zero: bool },
}

impl WordLayout {
    fn for_node(node: &Node, opset: u64) -> Option<Self> {
        if !node.is_default_domain() || node.outputs.len() != 1 {
            return None;
        }
        if matches!(node.inputs.as_slice(), [Some(_)]) {
            return match node.op_type.as_str() {
                "Squeeze" if opset >= 1 && node.attributes.is_empty() => Some(Self::SqueezeAll),
                "Identity" if opset >= 1 && node.attributes.is_empty() => Some(Self::Identity),
                "Flatten" if opset >= 1 => {
                    let axis = match node.attr("axis") {
                        None if node.attributes.is_empty() => 1,
                        Some(axis) if node.attributes.len() == 1 => axis.as_int()?,
                        _ => return None,
                    };
                    Some(Self::Flatten { axis })
                }
                _ => None,
            };
        }
        if !matches!(node.inputs.as_slice(), [Some(_), Some(_)]) {
            return None;
        }
        match node.op_type.as_str() {
            "Unsqueeze" if opset >= 13 && node.attributes.is_empty() => Some(Self::Unsqueeze),
            "Squeeze" if opset >= 13 && node.attributes.is_empty() => Some(Self::Squeeze),
            "Reshape" if opset >= 5 && node.attributes.is_empty() => {
                Some(Self::Reshape { allow_zero: false })
            }
            "Reshape" if opset >= 14 && node.attributes.len() == 1 => {
                let allow_zero = match node.attr("allowzero")?.as_int()? {
                    0 => false,
                    1 => true,
                    _ => return None,
                };
                Some(Self::Reshape { allow_zero })
            }
            _ => None,
        }
    }

    fn has_parameters(self) -> bool {
        matches!(self, Self::Unsqueeze | Self::Squeeze | Self::Reshape { .. })
    }

    fn word_count(self, shapes: &[Vec<usize>], dtype: DataType) -> Option<i32> {
        layout_words(self.elements(shapes)?, dtype)
    }

    fn elements(self, shapes: &[Vec<usize>]) -> Option<usize> {
        let data = match (self.has_parameters(), shapes) {
            (false, [data]) => {
                self.output_shape(data, &[])?;
                data
            }
            (true, [data, params]) => {
                let [count] = params.as_slice() else {
                    return None;
                };
                if matches!(self, Self::Unsqueeze) {
                    if *count == 0 {
                        return None;
                    }
                    i64::try_from(data.len().checked_add(*count)?).ok()?;
                }
                data
            }
            _ => return None,
        };
        let elements = data.iter().try_fold(1usize, |a, &b| a.checked_mul(b))?;
        layout_words(elements, DataType::Float32)?;
        Some(elements)
    }

    fn output_shape(self, input: &[usize], params: &[i64]) -> Option<Vec<usize>> {
        match self {
            Self::Unsqueeze => {
                let rank = input.len() + params.len();
                let mut inserted = vec![false; rank];
                for &axis in params {
                    let axis = if axis < 0 { axis + rank as i64 } else { axis };
                    let slot = inserted.get_mut(usize::try_from(axis).ok()?)?;
                    if std::mem::replace(slot, true) {
                        return None;
                    }
                }
                let mut dims = input.iter().copied();
                inserted
                    .into_iter()
                    .map(|insert| if insert { Some(1) } else { dims.next() })
                    .collect()
            }
            Self::Identity => Some(input.to_vec()),
            Self::SqueezeAll => Some(
                input
                    .iter()
                    .copied()
                    .filter(|&extent| extent != 1)
                    .collect(),
            ),
            Self::Flatten { axis } => {
                let rank = i64::try_from(input.len()).ok()?;
                let axis = if axis < 0 {
                    axis.checked_add(rank)?
                } else {
                    axis
                };
                let (before, after) = input.split_at_checked(usize::try_from(axis).ok()?)?;
                let count =
                    |extents: &[usize]| extents.iter().try_fold(1usize, |n, &x| n.checked_mul(x));
                Some(vec![count(before)?, count(after)?])
            }
            Self::Squeeze => {
                let axes = onnx_runtime_ir::squeeze::normalize_axes(params, input.len()).ok()?;
                for &axis in &axes {
                    onnx_runtime_ir::squeeze::validate_extent(axis, Some(input[axis] as i128))
                        .ok()?;
                }
                Some(
                    input
                        .iter()
                        .enumerate()
                        .filter_map(|(axis, &extent)| (!axes.contains(&axis)).then_some(extent))
                        .collect(),
                )
            }
            Self::Reshape { allow_zero } => {
                let elements = input.iter().product::<usize>();
                let mut inferred = None;
                let mut output = Vec::with_capacity(params.len());
                for (axis, &dim) in params.iter().enumerate() {
                    let resolved = match dim {
                        -1 if inferred.is_none() => {
                            inferred = Some(axis);
                            1
                        }
                        0 if !allow_zero => *input.get(axis)?,
                        _ => usize::try_from(dim).ok()?,
                    };
                    output.push(resolved);
                }
                let known = output.iter().try_fold(1usize, |a, &b| a.checked_mul(b))?;
                if let Some(axis) = inferred {
                    output[axis] = elements.checked_div(known)?;
                }
                (output.iter().product::<usize>() == elements).then_some(output)
            }
        }
    }
}

struct DeviceGraph {
    handle: NonNull<c_void>,
    backend: Arc<Backend>,
}

// SAFETY: backend runs serialize and retain neither input nor output pointers.
unsafe impl Send for DeviceGraph {}
// SAFETY: shared references access the graph only through that serialized API.
unsafe impl Sync for DeviceGraph {}

impl Drop for DeviceGraph {
    fn drop(&mut self) {
        // SAFETY: one owning handle, with the backend kept alive.
        unsafe { (self.backend.release)(self.handle.as_ptr()) }
    }
}

fn layout_words(elements: usize, dtype: DataType) -> Option<i32> {
    let words = match dtype {
        DataType::Float32 => elements,
        DataType::Int64 => elements.checked_mul(2)?,
        _ => return None,
    };
    (words > 0 && words <= (i32::MAX - 3) as usize).then_some(words as i32)
}

struct WordLayoutKernel {
    backend: Arc<Backend>,
    compiled: Mutex<Option<(i32, DeviceGraph)>>,
    elements: usize,
    layout: WordLayout,
    input_shape: Vec<usize>,
    parameter_count: Option<usize>,
}

impl Kernel for WordLayoutKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let valid = |input: &TensorView| {
            input.device.device_type.is_host_accessible()
                && input.is_contiguous()
                && !input.is_absent()
        };
        let arity_error = || {
            EpError::KernelFailed(
                "ML Drift layout copy input count does not match the compiled operator".into(),
            )
        };
        let [output] = outputs else {
            return Err(arity_error());
        };
        let (data, values) = match (self.parameter_count, inputs) {
            (None, [data]) => (data, &[][..]),
            (Some(count), [data, params]) => {
                let pointer = params.data_ptr::<i64>();
                if !valid(params)
                    || params.dtype != DataType::Int64
                    || params.shape != [count]
                    || (count > 0 && (pointer.is_null() || !pointer.is_aligned()))
                {
                    return Err(EpError::KernelFailed(format!(
                        "ML Drift layout copy requires a dense host INT64 parameter vector of length {count}"
                    )));
                }
                let values = if count == 0 {
                    &[]
                } else {
                    // SAFETY: the contiguous parameter tensor has the validated INT64 length.
                    unsafe { std::slice::from_raw_parts(pointer, count) }
                };
                (data, values)
            }
            _ => return Err(arity_error()),
        };
        let source = data.data_ptr::<u32>();
        let destination = output.data_ptr_mut::<u32>();
        if !valid(data)
            || data.shape != self.input_shape
            || output.dtype != data.dtype
            || !output.device.device_type.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
            || source.is_null()
            || !source.is_aligned()
            || destination.is_null()
            || !destination.is_aligned()
        {
            return Err(EpError::KernelFailed(
                "ML Drift layout copy requires dense host tensors".into(),
            ));
        }
        let expected = self
            .layout
            .output_shape(&self.input_shape, values)
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "ML Drift layout copy parameters describe an invalid output shape".into(),
                )
            })?;
        if output.shape != expected {
            return Err(EpError::KernelFailed(format!(
                "ML Drift layout copy output shape {:?} differs from {expected:?}",
                output.shape
            )));
        }
        let words = layout_words(self.elements, data.dtype).ok_or_else(|| {
            EpError::KernelFailed("ML Drift layout copy requires FP32 or INT64 data".into())
        })?;
        let mut cache = self
            .compiled
            .lock()
            .map_err(|_| EpError::KernelFailed("ML Drift layout graph lock was poisoned".into()))?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((count, graph)) if *count == words => graph,
            _ => {
                // SAFETY: the count is positive and within the backend's index range.
                let handle =
                    unsafe { (self.backend.copy_words)(words, error.as_mut_ptr(), error.len()) };
                &cache
                    .insert((
                        words,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile layout copy", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: these layouts preserve the number and physical order of all
        // words. The backend copies exactly the compiled number of words.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [source.cast::<c_void>()].as_ptr(),
                [destination.cast::<c_void>()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute layout copy", &error));
        }
        Ok(())
    }
}

struct DriftKernel {
    handle: NonNull<c_void>,
    output_shapes: Vec<Option<Vec<usize>>>,
    input_shapes: Vec<Vec<usize>>,
    backend: Arc<Backend>,
}

// SAFETY: the backend contract serializes concurrent runs on the handle and
// all calls complete before returning. The owned backend outlives the handle.
unsafe impl Send for DriftKernel {}
// SAFETY: identical to Send, with no Rust mutable state behind shared references.
unsafe impl Sync for DriftKernel {}

impl Drop for DriftKernel {
    fn drop(&mut self) {
        // SAFETY: the handle is owned and released exactly once here.
        unsafe { (self.backend.release)(self.handle.as_ptr()) }
    }
}

fn words_per_element(dtype: DataType) -> Option<i32> {
    if matches!(dtype, DataType::Undefined | DataType::String) {
        return None;
    }
    match dtype.bit_size() {
        32 => Some(1),
        64 => Some(2),
        128 => Some(4),
        _ => None,
    }
}

struct GatherElements {
    data: [i32; 4],
    indices: [i32; 4],
    axis: usize,
}

impl GatherElements {
    fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type != "GatherElements"
            || !node.is_default_domain()
            || opset < 11
            || !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
            || node.outputs.len() != 1
            || node.attributes.keys().any(|key| key != "axis")
        {
            return None;
        }
        let [data, indices] = shapes else { return None };
        if data.len() != indices.len() {
            return None;
        }
        let raw_axis = match node.attr("axis") {
            Some(axis) => axis.as_int()?,
            None => 0,
        };
        let axis = onnx_runtime_ir::squeeze::normalize_axes(&[raw_axis], data.len()).ok()?[0];
        if data
            .iter()
            .zip(indices)
            .enumerate()
            .any(|(dim, (source, index))| dim != axis && index > source)
        {
            return None;
        }
        Some(Self {
            data: bhwc(data)?,
            indices: bhwc(indices)?,
            axis: axis + 4 - data.len(),
        })
    }

    fn words(&self, dtype: DataType) -> Option<i32> {
        let words = words_per_element(dtype)?;
        [self.data, self.indices]
            .iter()
            .all(|shape| {
                shape.iter().map(|&d| i64::from(d)).product::<i64>() * i64::from(words)
                    <= i64::from(i32::MAX - 3)
            })
            .then_some(words)
    }

    fn supports(&self, dtypes: &[DataType]) -> bool {
        matches!(dtypes, [data, DataType::Int32 | DataType::Int64] if self.words(*data).is_some())
    }

    fn compile(self, backend: &Arc<Backend>, shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(GatherElementsKernel {
            backend: Arc::clone(backend),
            compiled: Mutex::new(None),
            spec: self,
            shapes: shapes.to_vec(),
        }))
    }
}

struct GatherElementsKernel {
    backend: Arc<Backend>,
    compiled: Mutex<Option<(i32, DeviceGraph)>>,
    spec: GatherElements,
    shapes: Vec<Vec<usize>>,
}

impl Kernel for GatherElementsKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([data, indices], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift GatherElements requires data, indices and one output".into(),
            ));
        };
        let valid = |input: &TensorView| {
            input.device.device_type.is_host_accessible()
                && input.is_contiguous()
                && !input.is_absent()
        };
        if !valid(data)
            || !valid(indices)
            || data.shape != self.shapes[0]
            || indices.shape != self.shapes[1]
            || !matches!(indices.dtype, DataType::Int32 | DataType::Int64)
            || !self.spec.supports(&[data.dtype, indices.dtype])
            || output.shape != self.shapes[1]
            || output.dtype != data.dtype
            || !output.device.device_type.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed("ML Drift GatherElements requires the compiled host buffer shapes and matching whole-word data and output types".into()));
        }
        let word_width = self.spec.words(data.dtype).ok_or_else(|| {
            EpError::KernelFailed("ML Drift GatherElements exceeds backend word capacity".into())
        })?;
        data.validate()?;
        indices.validate()?;
        output.validate()?;
        let data = data.data_ptr::<u32>();
        let destination = output.data_ptr_mut::<u32>();
        if data.is_null()
            || !data.is_aligned()
            || destination.is_null()
            || !destination.is_aligned()
        {
            return Err(EpError::KernelFailed(
                "ML Drift GatherElements data or output is null or unaligned".into(),
            ));
        }
        let indices =
            normalize_indices(indices, self.spec.data[self.spec.axis]).map_err(|error| {
                EpError::KernelFailed(format!("ML Drift GatherElements indices: {error}"))
            })?;
        let sources = [data.cast(), indices.as_ptr().cast()];
        let mut compiled = self.compiled.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift GatherElements graph cache lock is poisoned".into())
        })?;
        let mut error = [0; 1024];
        let graph = match compiled.as_ref() {
            Some((cached, graph)) if *cached == word_width => graph,
            _ => {
                // SAFETY: both descriptors and the word width were validated against backend limits.
                let handle = unsafe {
                    (self.backend.compile_gather_elements)(
                        self.spec.axis as i32,
                        word_width,
                        self.spec.data.as_ptr(),
                        self.spec.indices.as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &compiled
                    .insert((
                        word_width,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile GatherElements", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: validated dense tensors and the normalized indices remain live through the call.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                sources.as_ptr(),
                [destination.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute GatherElements", &error));
        }
        Ok(())
    }
}

struct GatherNd {
    axes: Vec<usize>,
    opset: u64,
    rows: i32,
    columns: i32,
    tuples: usize,
    tuples_per_batch: usize,
    rows_per_batch: usize,
    output: Vec<usize>,
}

impl GatherNd {
    fn new(node: &Node, opset: u64, shapes: &[Vec<usize>]) -> Option<Self> {
        if node.op_type != "GatherND"
            || !node.is_default_domain()
            || opset < 11
            || !matches!(node.inputs.as_slice(), [Some(_), Some(_)])
            || node.outputs.len() != 1
            || node.attributes.keys().any(|key| key != "batch_dims")
        {
            return None;
        }
        let batch_dims = match node.attr("batch_dims") {
            None => 0,
            Some(value) if opset >= 12 => usize::try_from(value.as_int()?).ok()?,
            _ => return None,
        };
        let [data, indices] = shapes else { return None };
        let (&tuple_width, index_prefix) = indices.split_last()?;
        let end = batch_dims.checked_add(tuple_width)?;
        if tuple_width == 0
            || batch_dims > index_prefix.len()
            || end > data.len()
            || data[..batch_dims] != index_prefix[..batch_dims]
        {
            return None;
        }
        checked_dims(data)?;
        checked_dims(indices)?;
        let axes = data[batch_dims..end].to_vec();
        let tuples = index_prefix.iter().product::<usize>();
        let mut output = index_prefix.to_vec();
        output.extend_from_slice(&data[end..]);
        checked_dims(&output)?;
        Some(Self {
            opset,
            rows: data[..end].iter().product::<usize>() as i32,
            columns: data[end..].iter().product::<usize>() as i32,
            tuples,
            tuples_per_batch: index_prefix[batch_dims..].iter().product(),
            rows_per_batch: axes.iter().product(),
            axes,
            output,
        })
    }

    fn columns_in_words(&self, dtype: DataType) -> Option<i32> {
        let width = words_per_element(dtype)?;
        let columns = self.columns.checked_mul(width)?;
        let rows = i64::from(self.rows).max(self.tuples as i64);
        (rows * i64::from(columns) <= i64::from(i32::MAX - 3)).then_some(columns)
    }

    fn supports(&self, dtypes: &[DataType]) -> bool {
        matches!(dtypes, [data, indices] if self.columns_in_words(*data).is_some()
            && onnx_runtime_ir::scatter::validate_nd_index_type("GatherND", self.opset, *indices).is_ok())
    }

    fn compile(self, backend: &Arc<Backend>, shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(GatherNdKernel {
            backend: Arc::clone(backend),
            graph: Mutex::new(None),
            spec: self,
            shapes: shapes.to_vec(),
        }))
    }
}

struct GatherNdKernel {
    backend: Arc<Backend>,
    graph: Mutex<Option<(i32, DeviceGraph)>>,
    spec: GatherNd,
    shapes: Vec<Vec<usize>>,
}

impl Kernel for GatherNdKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([data, indices], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift GatherND requires data, indices and one output".into(),
            ));
        };
        let valid = |input: &TensorView| {
            input.device.device_type.is_host_accessible()
                && input.is_contiguous()
                && !input.is_absent()
        };
        if !valid(data)
            || !valid(indices)
            || data.shape != self.shapes[0]
            || indices.shape != self.shapes[1]
            || !self.spec.supports(&[data.dtype, indices.dtype])
            || output.shape != self.spec.output
            || output.dtype != data.dtype
            || !output.device.device_type.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(
                "ML Drift GatherND requires dense whole-word data and supported integer tuple indices"
                    .into(),
            ));
        }
        data.validate()?;
        indices.validate()?;
        output.validate()?;
        let source = data.data_ptr::<u32>();
        let destination = output.data_ptr_mut::<u32>();
        if !source.is_aligned() || !destination.is_aligned() {
            return Err(EpError::KernelFailed(
                "ML Drift GatherND received a null or unaligned tensor buffer".into(),
            ));
        }
        let k = self.spec.axes.len();
        let mut rows = Vec::with_capacity(self.spec.tuples);
        for tuple in 0..self.spec.tuples {
            let mut row = 0;
            for (axis, &extent) in self.spec.axes.iter().enumerate() {
                let slot = tuple * k + axis;
                // SAFETY: indices is a validated contiguous integer tensor and slot lies within its shape.
                let coord = unsafe {
                    if indices.dtype == DataType::Int64 {
                        indices.data_ptr::<i64>().add(slot).read_unaligned()
                    } else {
                        i64::from(indices.data_ptr::<i32>().add(slot).read_unaligned())
                    }
                };
                let end = extent as i64;
                if coord < -end || coord >= end {
                    return Err(EpError::KernelFailed(format!(
                        "ML Drift GatherND tuple {tuple} coordinate {axis} value {coord} is outside [{}, {end})",
                        -end
                    )));
                }
                let index = if coord < 0 { coord + end } else { coord };
                row = row * extent + index as usize;
            }
            let batch = tuple / self.spec.tuples_per_batch;
            rows.push((batch * self.spec.rows_per_batch + row) as i32);
        }
        let columns = self.spec.columns_in_words(data.dtype).ok_or_else(|| {
            EpError::KernelFailed("ML Drift GatherND exceeds backend word capacity".into())
        })?;
        let mut cache = self.graph.lock().map_err(|_| {
            EpError::KernelFailed("ML Drift GatherND graph cache lock is poisoned".into())
        })?;
        let mut error = [0; 1024];
        let graph = match cache.as_ref() {
            Some((cached, graph)) if *cached == columns => graph,
            _ => {
                let geometry = [1, self.spec.rows, columns, self.spec.tuples as i32];
                // SAFETY: geometry is a validated descriptor for one outer slice.
                let handle = unsafe {
                    (self.backend.compile_indexed_copy)(
                        geometry.as_ptr(),
                        error.as_mut_ptr(),
                        error.len(),
                    )
                };
                &cache
                    .insert((
                        columns,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile GatherND", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        // SAFETY: source, resolved row indices and output span the compiled dense matrices.
        let status = unsafe {
            (graph.backend.run)(
                graph.handle.as_ptr(),
                [source.cast(), rows.as_ptr().cast()].as_ptr(),
                [destination.cast()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute GatherND", &error));
        }
        Ok(())
    }
}

fn normalize_indices(input: &TensorView, bound: i32) -> Result<Vec<i32>> {
    let count = input.shape.iter().product();
    let convert = |index: i64| -> Result<i32> {
        let bound = i64::from(bound);
        if index < -bound || index >= bound {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Gather index {index} is outside [{}, {bound}); provide an index within the table",
                -bound
            )));
        }
        Ok(if index < 0 {
            (index + bound) as i32
        } else {
            index as i32
        })
    };
    if input.dtype == DataType::Int64 {
        let data = input.data_ptr::<i64>();
        if !data.is_null() && data.is_aligned() {
            // SAFETY: runtime validated the dense host view against the compiled shape.
            return unsafe { std::slice::from_raw_parts(data, count) }
                .iter()
                .copied()
                .map(convert)
                .collect();
        }
    } else {
        let data = input.data_ptr::<i32>();
        if !data.is_null() && data.is_aligned() {
            // SAFETY: runtime validated the dense host view against the compiled shape.
            return unsafe { std::slice::from_raw_parts(data, count) }
                .iter()
                .map(|&index| convert(i64::from(index)))
                .collect();
        }
    }
    Err(EpError::KernelFailed(
        "ML Drift Gather index tensor is null or unaligned".into(),
    ))
}

struct GatherKernel {
    backend: Arc<Backend>,
    compiled: Mutex<Option<((bool, i32), DeviceGraph)>>,
    narrow: word_gather::WordGather,
    shape: GatherShape,
    input_shapes: Vec<Vec<usize>>,
    immutable_table: bool,
}

fn validate_gather_word_buffers(table: *const f32, output: *mut f32) -> Result<()> {
    if table.is_null() || !table.is_aligned() || output.is_null() || !output.is_aligned() {
        return Err(EpError::KernelFailed(
            "ML Drift Gather requires non-null, 4-byte-aligned table and output buffers; \
             supply aligned host buffers"
                .into(),
        ));
    }
    Ok(())
}

impl Kernel for GatherKernel {
    fn set_constant_inputs(&mut self, constants: &[bool]) {
        self.immutable_table = constants.first() == Some(&true);
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([table, indices], [output]) = (inputs, outputs) else {
            return Err(EpError::KernelFailed(
                "ML Drift Gather requires two inputs and one output".into(),
            ));
        };
        if !self.shape.supports(&[table.dtype, indices.dtype])
            || inputs.iter().zip(&self.input_shapes).any(|(input, shape)| {
                input.shape != shape
                    || !input.device.device_type.is_host_accessible()
                    || !input.is_contiguous()
                    || input.is_absent()
            })
            || output.dtype != table.dtype
            || output.shape != self.shape.output
            || !output.device.device_type.is_host_accessible()
            || !output.is_contiguous()
            || output.is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift Gather requires dense host inputs {:?} and same-type output {:?}",
                self.input_shapes, self.shape.output
            )));
        }
        table.validate()?;
        indices.validate()?;
        output.validate()?;
        let normalized = if self.shape.indices == 0 {
            Vec::new()
        } else {
            normalize_indices(indices, self.shape.rows)?
        };
        if self.shape.output.contains(&0) {
            return Ok(());
        }
        if matches!(table.dtype.byte_size(), 1 | 2) {
            // SAFETY: the validated, nonempty dense host buffers remain live
            // and disjoint through the synchronous word gather.
            let source =
                unsafe { std::slice::from_raw_parts(table.data_ptr::<u8>(), table.byte_size()) };
            let output_len = output.byte_size();
            let destination =
                unsafe { std::slice::from_raw_parts_mut(output.data_ptr_mut::<u8>(), output_len) };
            return self.narrow.run(
                source,
                destination,
                [
                    self.shape.outer as usize,
                    self.shape.rows as usize,
                    self.shape.columns as usize,
                ],
                &normalized,
                table.dtype.byte_size(),
            );
        }
        let geometry = self.shape.geometry(table.dtype).ok_or_else(|| {
            EpError::KernelFailed("ML Drift Gather exceeds GPU word capacity".into())
        })?;
        let embedding = self.shape.embedding && table.dtype == DataType::Float32;
        let immutable = embedding && self.immutable_table;
        let key = (embedding, geometry[2]);
        let table = table.data_ptr::<f32>();
        let output = output.data_ptr_mut::<f32>();
        validate_gather_word_buffers(table, output)?;
        let mut compiled = self
            .compiled
            .lock()
            .map_err(|_| EpError::KernelFailed("ML Drift Gather graph lock was poisoned".into()))?;
        let mut error = [0; 1024];
        let graph = match compiled.as_ref() {
            Some((cached_key, graph)) if *cached_key == key => graph,
            _ => {
                // SAFETY: both descriptors are validated. The embedding compiler
                // copies an immutable table before returning.
                let handle = unsafe {
                    if embedding {
                        (self.backend.compile_gather)(
                            self.shape.rows,
                            self.shape.columns,
                            self.shape.indices,
                            if immutable { table } else { std::ptr::null() },
                            error.as_mut_ptr(),
                            error.len(),
                        )
                    } else {
                        (self.backend.compile_indexed_copy)(
                            geometry.as_ptr(),
                            error.as_mut_ptr(),
                            error.len(),
                        )
                    }
                };
                &compiled
                    .insert((
                        key,
                        DeviceGraph {
                            handle: NonNull::new(handle)
                                .ok_or_else(|| diagnostic("compile Gather", &error))?,
                            backend: Arc::clone(&self.backend),
                        },
                    ))
                    .1
            }
        };
        let sources = [table.cast::<c_void>(), normalized.as_ptr().cast::<c_void>()];
        let inputs = if immutable {
            &sources[1..]
        } else {
            &sources[..]
        };
        // SAFETY: the live inputs and output match the graph's compiled signature.
        let status = unsafe {
            (self.backend.run)(
                graph.handle.as_ptr(),
                inputs.as_ptr(),
                [output.cast::<c_void>()].as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute Gather", &error));
        }
        Ok(())
    }
}

impl Kernel for DriftKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.len() != self.input_shapes.len() {
            return Err(EpError::KernelFailed(format!(
                "ML Drift expected {} inputs, got {}",
                self.input_shapes.len(),
                inputs.len()
            )));
        }
        if inputs.iter().zip(&self.input_shapes).any(|(input, shape)| {
            input.dtype != DataType::Float32
                || input.shape != shape
                || !input.device.device_type.is_host_accessible()
                || !input.is_contiguous()
                || input.is_absent()
        }) || outputs.len() != self.output_shapes.len()
            || outputs
                .iter()
                .zip(&self.output_shapes)
                .any(|(output, shape)| match shape {
                    None => !output.is_absent(),
                    Some(shape) => {
                        output.dtype != DataType::Float32
                            || output.shape != shape
                            || !output.device.device_type.is_host_accessible()
                            || !output.is_contiguous()
                            || output.is_absent()
                    }
                })
        {
            return Err(EpError::KernelFailed(format!(
                "ML Drift expected dense host tensors with input shapes {:?} and FP32 output shapes {:?}",
                self.input_shapes, self.output_shapes
            )));
        }
        let mut source = Vec::<*const c_void>::with_capacity(inputs.len());
        for (input, shape) in inputs.iter().zip(&self.input_shapes) {
            if shape.contains(&0) {
                continue;
            }
            let data = input.data_ptr::<f32>();
            if data.is_null() || !data.is_aligned() {
                return Err(EpError::KernelFailed(
                    "ML Drift FP32 input is null or unaligned".into(),
                ));
            }
            source.push(data.cast());
        }
        let mut destination = Vec::<*mut c_void>::with_capacity(outputs.len());
        for (output, shape) in outputs.iter_mut().zip(&self.output_shapes) {
            if shape.is_none() {
                continue;
            }
            let data = output.data_ptr_mut::<f32>();
            if data.is_null() || !data.is_aligned() {
                return Err(EpError::KernelFailed(
                    "ML Drift FP32 output is null or unaligned".into(),
                ));
            }
            destination.push(data.cast());
        }
        let mut error = [0; 1024];
        // SAFETY: the checked live contiguous views cover the compiled shape;
        // the backend neither retains these pointers nor writes to the inputs.
        let status = unsafe {
            (self.backend.run)(
                self.handle.as_ptr(),
                source.as_ptr(),
                destination.as_ptr(),
                error.as_mut_ptr(),
                error.len(),
            )
        };
        if status != 0 {
            return Err(diagnostic("execute", &error));
        }
        Ok(())
    }
}

use onnx_runtime_ep_plugin::onnx_genai_ort_sys as ort;

// The factory can fail before the shared EP helper stores the host API.
unsafe fn factory_error(api_base: *const ort::OrtApiBase, error: &str) -> *mut ort::OrtStatus {
    // SAFETY: a non-null pointer to the API base and its returned table are
    // owned by the calling ORT host for the lifetime of the plugin.
    let create_status = unsafe {
        api_base
            .as_ref()
            .and_then(|base| base.GetApi)
            .and_then(|get| get(ort::ORT_API_VERSION).as_ref())
            .and_then(|api| api.CreateStatus)
    };
    let Some(create_status) = create_status else {
        return std::ptr::null_mut();
    };
    let message = std::ffi::CString::new(error.replace('\0', "")).expect("removed embedded NUL");
    // SAFETY: ORT copies the NUL-terminated diagnostic during the call.
    unsafe { create_status(ort::ORT_FAIL, message.as_ptr()) }
}

fn selected_backend(
    registration: Option<&CStr>,
) -> std::result::Result<(PathBuf, Backend), String> {
    let path = std::env::var_os(BACKEND_PATH)
        .map(PathBuf::from)
        .ok_or_else(|| format!("Set {BACKEND_PATH} to a built ML Drift backend library"))?;
    let backend = Backend::load(&path).map_err(|error| error.to_string())?;
    if let Some(expected) = registration.and_then(|name| name.to_bytes().strip_prefix(b"ml_drift:"))
        && expected != backend.name.as_bytes()
    {
        return Err(format!(
            "Requested ML Drift backend '{}' but {BACKEND_PATH} points to '{}'; select the matching library",
            String::from_utf8_lossy(expected),
            backend.name,
        ));
    }
    Ok((path, backend))
}

/// # Safety
/// The caller provides a live protobuf buffer of `length` bytes for this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_plugin_retain_model_function(
    function: *const u8,
    length: usize,
    opset: u64,
) -> u8 {
    if opset != 1 || function.is_null() || length == 0 || length > 16 * 1024 {
        return 0;
    }
    // SAFETY: the configured host guarantees a live readable protobuf buffer.
    let declaration = unsafe { std::slice::from_raw_parts(function, length) };
    onnx_runtime_ir::onnax::classify_verified_serialized_function(declaration)
}

/// # Safety
/// All arguments must satisfy the ORT plugin C ABI.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn CreateEpFactories(
    registration: *const c_char,
    api_base: *const ort::OrtApiBase,
    _logger: *const ort::OrtLogger,
    factories: *mut *mut ort::OrtEpFactory,
    capacity: usize,
    count: *mut usize,
) -> *mut ort::OrtStatus {
    let result = std::panic::catch_unwind(|| {
        // SAFETY: count and api_base are supplied by the ABI caller.
        if !count.is_null() {
            unsafe { *count = 0 };
        }
        // SAFETY: the ABI caller supplies a null registration or a live C string.
        let registration = unsafe { registration.as_ref().map(|_| CStr::from_ptr(registration)) };
        let provider = selected_backend(registration).and_then(|(_, backend)| {
            let host = CpuExecutionProvider::new().map_err(|error| error.to_string())?;
            Ok(DriftProvider {
                backend: Arc::new(backend),
                host: Arc::new(host),
                graph_compiler: Some(onnx_runtime_session::NativeGraphCompiler::default()),
            })
        });
        match provider {
            Ok(provider) => unsafe {
                onnx_runtime_ep_plugin::factory::create_ep_factories_for_shared_ep(
                    api_base,
                    factories,
                    capacity,
                    count,
                    "ml_drift",
                    Arc::new(std::sync::Mutex::new(Box::new(provider))),
                    Vec::new(),
                    onnx_runtime_ep_plugin::device::DeviceSupport::cpu_only(),
                    std::ptr::null_mut(),
                )
            },
            // SAFETY: api_base belongs to the ABI caller.
            Err(error) => unsafe { factory_error(api_base, &error) },
        }
    });
    // SAFETY: api_base belongs to the ABI caller.
    result.unwrap_or_else(|_| unsafe { factory_error(api_base, "ML Drift factory panicked") })
}

/// # Safety
/// The factory must be a live pointer returned by CreateEpFactories.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn ReleaseEpFactory(factory: *mut ort::OrtEpFactory) -> *mut ort::OrtStatus {
    std::panic::catch_unwind(|| unsafe {
        onnx_runtime_ep_plugin::factory::release_ep_factory(factory)
    })
    .unwrap_or_else(|_| {
        onnx_runtime_ep_plugin::panic_to_fail_status("ML Drift factory release panicked")
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{Attribute, NodeId, TensorData, ValueId};

    #[test]
    fn word_fill_admission_rejects_invalid_values() {
        let mut node = Node::new(
            NodeId(0),
            "ConstantOfShape",
            vec![Some(ValueId(0))],
            vec![ValueId(1)],
        );
        for (dtype, dims, bytes) in [
            (DataType::Float16, vec![1], vec![0xe2]),
            (DataType::Float16, vec![2], vec![0xe2, 0xf0, 0xe2, 0xf0]),
            (DataType::Int4, vec![1], vec![0x0d]),
            (DataType::Complex64, vec![1], vec![0; 8]),
            (DataType::Complex128, vec![1], vec![0; 16]),
            (DataType::String, vec![1], vec![]),
        ] {
            node.attributes.insert(
                "value".into(),
                Attribute::Tensor(TensorData::from_raw(dtype, dims, bytes)),
            );
            assert!(constant_fill(&node, 25).is_none(), "{dtype:?}");
        }
    }

    #[test]
    #[ignore = "requires a built Drift GPU backend library"]
    fn word_fill_stages_unaligned_and_rejects_bad_views()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};

        let backend_path = std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .ok_or("set NXRT_ML_DRIFT_BACKEND_LIBRARY to a built Drift GPU backend")?;
        let kernel = FillKernel {
            backend: Arc::new(Backend::load(Path::new(&backend_path))?),
            rank: 1,
            value: FillValue::Words {
                dtype: DataType::Uint8,
                pattern: [0xa5a5_a5a5, 0],
                pattern_words: 1,
            },
            compiled: Mutex::new(None),
        };
        let requested = [5_i64];
        let shape_shape = [1];
        let shape_strides = [1];
        let input = TensorView::new(
            DevicePtr(requested.as_ptr().cast()),
            DataType::Int64,
            &shape_shape,
            &shape_strides,
            DeviceId::cpu(),
        );
        let mut storage = [0xa5_u32; 3];
        // SAFETY: the slice spans the live exclusively borrowed storage.
        let bytes =
            unsafe { std::slice::from_raw_parts_mut(storage.as_mut_ptr().cast::<u8>(), 12) };
        bytes.fill(0x5a);
        assert!(!bytes[1..].as_ptr().cast::<u32>().is_aligned());
        let output_shape = [5];
        let output_strides = [1];
        let mut output = [TensorMut::new(
            DevicePtrMut(bytes[1..].as_mut_ptr().cast()),
            DataType::Uint8,
            &output_shape,
            &output_strides,
            DeviceId::cpu(),
        )];
        kernel.execute(&[input], &mut output)?;
        assert_eq!(&bytes[1..6], &[0xa5; 5]);
        assert_eq!(bytes[0], 0x5a);
        assert_eq!(&bytes[6..], &[0x5a; 6]);

        let wrong_shape = [4];
        let mut output = [TensorMut::new(
            DevicePtrMut(bytes[1..].as_mut_ptr().cast()),
            DataType::Uint8,
            &wrong_shape,
            &output_strides,
            DeviceId::cpu(),
        )];
        let error = kernel
            .execute(&[input], &mut output)
            .unwrap_err()
            .to_string();
        assert!(error.contains("requested dimensions") && error.contains("matching output"));

        let mut output = [TensorMut::new(
            DevicePtrMut(bytes[1..].as_mut_ptr().cast()),
            DataType::Int8,
            &output_shape,
            &output_strides,
            DeviceId::cpu(),
        )];
        let error = kernel
            .execute(&[input], &mut output)
            .unwrap_err()
            .to_string();
        assert!(error.contains("Uint8") && error.contains("matching host tensors"));

        let mut shared = [5_i64];
        let input = TensorView::new(
            DevicePtr(shared.as_ptr().cast()),
            DataType::Int64,
            &shape_shape,
            &shape_strides,
            DeviceId::cpu(),
        );
        let mut output = [TensorMut::new(
            DevicePtrMut(shared.as_mut_ptr().cast()),
            DataType::Uint8,
            &output_shape,
            &output_strides,
            DeviceId::cpu(),
        )];
        let error = kernel
            .execute(&[input], &mut output)
            .unwrap_err()
            .to_string();
        assert!(error.contains("overlap") && error.contains("separate valid buffers"));
        Ok(())
    }

    #[test]
    fn word_expand_admission_requires_byte_aligned_storage() {
        for dtype in [
            DataType::Int4,
            DataType::Float4E2M1,
            DataType::String,
            DataType::Undefined,
        ] {
            assert!(word_expand_width(dtype).is_none(), "{dtype:?}");
        }
        for dtype in [
            DataType::Float16,
            DataType::BFloat16,
            DataType::Complex64,
            DataType::Complex128,
        ] {
            assert_eq!(
                word_expand_width(dtype),
                cfg!(target_endian = "little").then_some(dtype.byte_size()),
                "{dtype:?}"
            );
        }
    }

    #[test]
    #[ignore = "requires a built Drift GPU backend library"]
    fn word_expand_rejects_overlapping_views() -> std::result::Result<(), Box<dyn std::error::Error>>
    {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};

        let backend_path = std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .ok_or("set NXRT_ML_DRIFT_BACKEND_LIBRARY to a built Drift GPU backend")?;
        let kernel = RepeatKernel {
            tile: false,
            backend: Arc::new(Backend::load(Path::new(&backend_path))?),
            input_shape: vec![1],
            input_dims: [1; 4],
            rank: 1,
            compiled: Mutex::new(None),
            word_compiled: Mutex::new(None),
        };
        let one = [1];
        let three = [3];
        let strides = [1];
        let target_values = [3_i64];
        let target = TensorView::new(
            DevicePtr(target_values.as_ptr().cast()),
            DataType::Int64,
            &one,
            &strides,
            DeviceId::cpu(),
        );
        let mut storage = [0x7d01_u16, 0, 0];
        let input = TensorView::new(
            DevicePtr(storage.as_ptr().cast()),
            DataType::Float16,
            &one,
            &strides,
            DeviceId::cpu(),
        );
        let mut output = [TensorMut::new(
            DevicePtrMut(storage.as_mut_ptr().cast()),
            DataType::Float16,
            &three,
            &strides,
            DeviceId::cpu(),
        )];
        let error = kernel
            .execute(&[input, target], &mut output)
            .unwrap_err()
            .to_string();
        assert!(error.contains("overlap") && error.contains("separate valid buffers"));

        let input_values = [0x7d01_u16];
        let input = TensorView::new(
            DevicePtr(input_values.as_ptr().cast()),
            DataType::Float16,
            &one,
            &strides,
            DeviceId::cpu(),
        );
        let mut shared_target = [3_i64];
        let target = TensorView::new(
            DevicePtr(shared_target.as_ptr().cast()),
            DataType::Int64,
            &one,
            &strides,
            DeviceId::cpu(),
        );
        let mut output = [TensorMut::new(
            DevicePtrMut(shared_target.as_mut_ptr().cast()),
            DataType::Float16,
            &three,
            &strides,
            DeviceId::cpu(),
        )];
        let error = kernel
            .execute(&[input, target], &mut output)
            .unwrap_err()
            .to_string();
        assert!(error.contains("Expand shape") && error.contains("overlap"));
        Ok(())
    }

    #[test]
    fn trilu_admission_checks_dtypes_and_word_capacity() {
        let trilu = Trilu {
            upper: true,
            has_diagonal: true,
        };
        assert!(trilu.accepts_dtypes(&[DataType::Float16, DataType::Int64]));
        assert!(!trilu.accepts_dtypes(&[DataType::Float16, DataType::Float32]));
        assert_eq!(
            trilu.storage_bytes([2, 3, 5], DataType::Int64),
            cfg!(target_endian = "little").then_some(240)
        );
        assert!(trilu.storage_bytes([1, 3, 3], DataType::String).is_none());
        assert!(trilu.storage_bytes([1, 3, 3], DataType::Int4).is_none());
        assert!(
            trilu
                .storage_bytes([1, 3, 3], DataType::Float8E8M0)
                .is_none()
        );
        assert_eq!(trilu.storage_bytes([1, 0, 3], DataType::Float32), Some(0));
        assert_eq!(trilu.geometry(&[vec![0, 5], vec![]]), Some([0, 0, 0]));
        assert!(trilu.geometry(&[vec![0], vec![]]).is_none());
        let mut bytes = [0_u8; 8];
        let pointer = bytes.as_mut_ptr();
        let error = validate_disjoint_buffers("Trilu", pointer, 8, pointer, 8)
            .unwrap_err()
            .to_string();
        assert!(error.contains("Trilu") && error.contains("separate valid buffers"));
        assert!(
            trilu
                .storage_bytes([1, i32::MAX - 3, 1], DataType::Int64)
                .is_none()
        );
    }

    #[test]
    fn numeric_cast_rejects_overlapping_or_overflowing_buffers() {
        let mut bytes = [0_u8; 16];
        let start = bytes.as_mut_ptr();
        assert!(validate_disjoint_buffers("Cast", start, 8, start.wrapping_add(8), 8).is_ok());
        let error = validate_disjoint_buffers("Cast", start, 8, start.wrapping_add(6), 4)
            .unwrap_err()
            .to_string();
        assert!(error.contains("buffers overlap") && error.contains("separate valid buffers"));
        assert!(
            validate_disjoint_buffers("Cast", usize::MAX as *const u8, 2, start, 1)
                .unwrap_err()
                .to_string()
                .contains("overflow")
        );
    }

    #[test]
    fn checked_shape_rejects_broadcast_empty_and_unrepresentable_channels() {
        assert_eq!(drift_shape(&[vec![1, 5], vec![1, 5]]), Some(vec![1, 5]));
        assert_eq!(drift_shape(&[vec![], vec![]]), Some(vec![]));
        assert_eq!(drift_shape(&[vec![2, 5], vec![1, 5]]), None);
        assert_eq!(drift_shape(&[vec![0, 5], vec![0, 5]]), None);
        let oversized = vec![i32::MAX as usize];
        assert_eq!(drift_shape(&[oversized.clone(), oversized]), None);
    }

    #[test]
    fn matmul_admits_matching_batches_or_shared_right_matrices() {
        let shape = matmul_shape(&[vec![2, 5, 3], vec![3, 7]]).unwrap();
        assert_eq!(shape.output, [2, 5, 7]);
        assert_eq!(shape.right_batch, 1);
        let shape = matmul_shape(&[vec![1, 2, 5, 3], vec![1, 2, 3, 7]]).unwrap();
        assert_eq!(shape.output, [1, 2, 5, 7]);
        assert_eq!(shape.right_batch, 2);
        assert!(matmul_shape(&[vec![2, 5, 3], vec![3, 3, 7]]).is_none());
        assert!(matmul_shape(&[vec![2, 5, 3], vec![2, 4, 7]]).is_none());
    }

    #[test]
    fn gather_claims_narrow_elements_for_partial_rows() {
        let mut shape = GatherShape {
            outer: 2,
            rows: 3,
            columns: 4,
            indices: 2,
            output: vec![2, 2, 4],
            embedding: false,
        };
        assert!(shape.supports(&[DataType::Float16, DataType::Int64]));
        assert!(shape.supports(&[DataType::BFloat16, DataType::Int64]));
        assert!(shape.supports(&[DataType::Uint8, DataType::Int64]));
        assert_eq!(shape.geometry(DataType::Float32), Some([2, 3, 4, 2]));
        shape.columns = 3;
        assert!(shape.supports(&[DataType::Float16, DataType::Int64]));
        assert!(shape.supports(&[DataType::Uint8, DataType::Int64]));
        assert!(!shape.supports(&[DataType::Float4E2M1, DataType::Int64]));
    }

    #[test]
    fn gather_reports_unaligned_word_buffers() {
        let data = [0_u32; 2];
        let mut output = [0_u32; 2];
        let table = data.as_ptr().cast::<f32>();
        let target = output.as_mut_ptr().cast::<f32>();
        assert!(validate_gather_word_buffers(table, target).is_ok());
        let unaligned = data.as_ptr().cast::<u8>().wrapping_add(2).cast::<f32>();
        let error = validate_gather_word_buffers(unaligned, target)
            .unwrap_err()
            .to_string();
        assert!(error.contains("4-byte-aligned") && error.contains("supply aligned host buffers"));
    }

    #[test]
    #[ignore = "requires a built Drift GPU backend library"]
    fn gather_stages_unaligned_narrow_buffers()
    -> std::result::Result<(), Box<dyn std::error::Error>> {
        use onnx_runtime_ep_api::{DevicePtr, DevicePtrMut};

        let backend_path = std::env::var_os("NXRT_ML_DRIFT_BACKEND_LIBRARY")
            .ok_or("set NXRT_ML_DRIFT_BACKEND_LIBRARY to a built Drift GPU backend")?;
        let backend = Arc::new(Backend::load(Path::new(&backend_path))?);
        let kernel = GatherKernel {
            backend: Arc::clone(&backend),
            compiled: Mutex::new(None),
            narrow: word_gather::WordGather::new(backend),
            shape: GatherShape {
                outer: 1,
                rows: 3,
                columns: 3,
                indices: 3,
                output: vec![1, 3, 3],
                embedding: false,
            },
            input_shapes: vec![vec![1, 3, 3], vec![3]],
            immutable_table: false,
        };
        let mut source = [0_u32; 3];
        let mut destination = [0_u32; 3];
        // SAFETY: both slices cover their live, exclusively borrowed u32 arrays.
        let source =
            unsafe { std::slice::from_raw_parts_mut(source.as_mut_ptr().cast::<u8>(), 12) };
        let destination =
            unsafe { std::slice::from_raw_parts_mut(destination.as_mut_ptr().cast::<u8>(), 12) };
        source[1..10].copy_from_slice(&[0, 1, 2, 3, 4, 5, 6, 7, 8]);
        destination.fill(0xa5);
        assert!(!source[1..].as_ptr().cast::<u32>().is_aligned());
        assert!(!destination[1..].as_ptr().cast::<u32>().is_aligned());
        let indices = [-1_i64, 0, 1];
        let shape = [1, 3, 3];
        let strides = [9, 3, 1];
        let indices_shape = [3];
        let indices_strides = [1];
        let inputs = [
            TensorView::new(
                DevicePtr(source[1..].as_ptr().cast()),
                DataType::Uint8,
                &shape,
                &strides,
                DeviceId::cpu(),
            ),
            TensorView::new(
                DevicePtr(indices.as_ptr().cast()),
                DataType::Int64,
                &indices_shape,
                &indices_strides,
                DeviceId::cpu(),
            ),
        ];
        let mut output = [TensorMut::new(
            DevicePtrMut(destination[1..].as_mut_ptr().cast()),
            DataType::Uint8,
            &shape,
            &strides,
            DeviceId::cpu(),
        )];
        kernel.execute(&inputs, &mut output)?;
        assert_eq!(&destination[1..10], &[6, 7, 8, 0, 1, 2, 3, 4, 5]);
        assert_eq!(destination[0], 0xa5);
        assert_eq!(&destination[10..], &[0xa5; 2]);
        Ok(())
    }

    #[test]
    fn lowering_requires_the_matching_standard_schema() {
        let mut node = Node::new(
            NodeId(0),
            "Add",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2)],
        );
        assert_eq!(opcode(&node, 7).and_then(Lowering::code), Some(0));
        assert!(opcode(&node, 6).is_none());
        node.domain = "private".into();
        assert!(opcode(&node, 18).is_none());
        node.domain.clear();
        node.op_type = "Mul".into();
        assert_eq!(opcode(&node, 18).and_then(Lowering::code), Some(1));
        node.attributes
            .insert("legacy_axis".into(), Attribute::Int(0));
        assert!(opcode(&node, 18).is_none());
    }
}
