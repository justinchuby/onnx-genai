//! ORT-style plugin callbacks backed by an explicitly selected ML Drift library.

use std::ffi::{CStr, c_char, c_void};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use nxrt_ep_api::{
    DeviceBuffer, EpConfig, EpError, ExecutionProvider, Fence, GraphKernelCompiler,
    GraphKernelScope, Kernel, KernelMatch, Result, TensorMut, TensorView, WorkspacePlanning,
    resources::ExecutionResources,
};
use nxrt_ep_ops::tensor_metadata::TensorMetadataQuery;
use nxrt_ir::{DataType, DeviceId, DeviceType, Node, Shape, TensorLayout, as_static_shape};
use nxrt_memory_api::DeviceAllocator;

#[path = "operators/affine_grid.rs"]
mod affine_grid;
#[path = "operators/affine_quantization.rs"]
mod affine_quantization;
#[path = "operators/arg_reduce.rs"]
mod arg_reduce;
#[path = "operators/array_feature_extractor.rs"]
mod array_feature_extractor;
#[path = "operators/attention/mod.rs"]
mod attention;
#[path = "operators/attention_vjp.rs"]
mod attention_vjp;
#[path = "operators/axis_math.rs"]
mod axis_math;
mod binary_shader;
#[path = "operators/bit_cast.rs"]
mod bit_cast;
#[path = "operators/bitwise.rs"]
mod bitwise;
#[path = "operators/block_fp4_matmul.rs"]
mod block_fp4_matmul;
#[path = "operators/block_fp_matmul.rs"]
mod block_fp_matmul;
#[path = "operators/causal_conv/mod.rs"]
mod causal_conv;
#[path = "operators/col2im.rs"]
mod col2im;
#[path = "operators/compress.rs"]
mod compress;
#[path = "operators/concat.rs"]
mod concat;
#[path = "operators/deform_conv.rs"]
mod deform_conv;
#[path = "operators/det.rs"]
mod det;
#[path = "operators/dft.rs"]
mod dft;
// The primitive ABI is shared by the native and browser backends.
#[allow(dead_code)]
mod drift;
#[path = "operators/dropout.rs"]
mod dropout;
#[path = "operators/einsum.rs"]
mod einsum;
#[path = "operators/elementary_contrib.rs"]
mod elementary_contrib;
#[path = "operators/elementwise.rs"]
mod elementwise;
#[path = "operators/eye_like.rs"]
mod eye_like;
#[path = "operators/feature_vectorizer.rs"]
mod feature_vectorizer;
#[path = "operators/fourier.rs"]
mod fourier;
#[path = "operators/fused_matmul.rs"]
mod fused_matmul;
#[path = "operators/gather_block_quantized.rs"]
mod gather_block_quantized;
#[path = "operators/gather_elements.rs"]
mod gather_elements;
#[path = "operators/gather_rows.rs"]
mod gather_rows;
#[path = "operators/grid_sample.rs"]
mod grid_sample;
#[path = "operators/group_query_attention.rs"]
mod group_query_attention;
#[path = "operators/grouped_matmul.rs"]
mod grouped_matmul;
#[path = "operators/image_decoder.rs"]
mod image_decoder;
#[path = "operators/label_encoder.rs"]
mod label_encoder;
#[path = "operators/layer_normalization.rs"]
mod layer_normalization;
#[path = "operators/linear_attention/mod.rs"]
mod linear_attention;
#[path = "operators/loss.rs"]
mod loss;
mod lowering_binary;
#[path = "operators/matmul_integer.rs"]
mod matmul_integer;
#[path = "operators/matmul_nbits.rs"]
mod matmul_nbits;
#[path = "operators/matrix_ops.rs"]
mod matrix_ops;
#[path = "operators/max_roi_pool.rs"]
mod max_roi_pool;
#[path = "operators/max_unpool.rs"]
mod max_unpool;
#[path = "operators/mel_weight_matrix.rs"]
mod mel_weight_matrix;
#[path = "operators/ml_linear.rs"]
mod ml_linear;
#[path = "operators/ml_preprocess.rs"]
mod ml_preprocess;
#[path = "operators/multi_head_attention.rs"]
mod multi_head_attention;
#[path = "operators/non_max_suppression.rs"]
mod non_max_suppression;
#[path = "operators/nonzero.rs"]
mod nonzero;
mod numeric_lookup;
#[path = "operators/one_hot.rs"]
mod one_hot;
#[path = "operators/one_hot_encoder.rs"]
mod one_hot_encoder;
#[path = "operators/packed_attention.rs"]
mod packed_attention;
#[path = "operators/packed_codecs.rs"]
mod packed_codecs;
#[path = "operators/packed_grouped/mod.rs"]
mod packed_grouped;
#[path = "operators/packed_matmul.rs"]
mod packed_matmul;
mod packed_shader;
#[path = "operators/packed_ssm.rs"]
mod packed_ssm;
#[path = "operators/paged_attention.rs"]
mod paged_attention;
#[path = "operators/qmoe.rs"]
mod qmoe;
#[path = "operators/quantized_conv.rs"]
mod quantized_conv;
#[path = "operators/random.rs"]
mod random;
#[path = "operators/range.rs"]
mod range;
#[path = "operators/recurrent.rs"]
mod recurrent;
#[path = "operators/reduction/mod.rs"]
mod reduction;
mod region;
#[path = "operators/resize.rs"]
mod resize;
#[path = "operators/reverse_sequence.rs"]
mod reverse_sequence;
#[path = "operators/roi_align.rs"]
mod roi_align;
#[path = "operators/rotary.rs"]
mod rotary;
#[path = "operators/sample_logits.rs"]
mod sample_logits;
#[path = "operators/sampler.rs"]
mod sampler;
#[path = "operators/scatter.rs"]
mod scatter;
mod select_shader;
mod semantic_state;
#[path = "operators/slice.rs"]
mod slice;
#[path = "operators/stable_unary.rs"]
mod stable_unary;
#[path = "operators/stft.rs"]
mod stft;
#[path = "operators/sum_to_shape.rs"]
mod sum_to_shape;
#[path = "operators/tfidf.rs"]
mod tfidf;
#[path = "operators/top_k.rs"]
mod top_k;
#[path = "operators/transpose.rs"]
mod transpose;
mod trilu_shader;
mod unary_shader;
#[path = "operators/unique.rs"]
mod unique;
#[path = "operators/window.rs"]
mod window;
mod word_buffer;
#[path = "operators/word_gather.rs"]
mod word_gather;

#[path = "operators/runtime_geometry.rs"]
mod runtime_geometry;
pub mod shared_tensor;
#[path = "operators/shrink.rs"]
mod shrink;

#[path = "operators/cast.rs"]
mod cast;
#[path = "operators/constant_of_shape.rs"]
mod constant_of_shape;
#[path = "operators/gather.rs"]
mod gather;
#[path = "operators/matmul.rs"]
mod matmul;
#[path = "operators/repeat.rs"]
mod repeat;
#[path = "operators/select.rs"]
mod select;
#[path = "operators/trilu.rs"]
mod trilu;
#[path = "operators/word_layout.rs"]
mod word_layout;

use cast::*;
use constant_of_shape::*;
use gather::*;
use matmul::*;
use repeat::*;
use select::*;
use trilu::*;
use word_layout::*;

fn whole_partition_enabled() -> bool {
    std::env::var_os("NXRT_DRIFT_COMPILE_PARTITION").as_deref() != Some(std::ffi::OsStr::new("0"))
}

fn whole_partition_strict() -> bool {
    std::env::var_os("NXRT_DRIFT_COMPILE_PARTITION").as_deref() == Some(std::ffi::OsStr::new("1"))
}

pub(crate) fn allow_dynamic_kv() -> bool {
    std::env::var_os("NXRT_DRIFT_ALLOW_DYNAMIC_KV").as_deref() == Some(std::ffi::OsStr::new("1"))
}

const BACKEND_PATH: &str = "NXRT_ML_DRIFT_BACKEND_LIBRARY";
const MAX_HOST_LAYOUT_BYTES: usize = 32 * 1024;

#[derive(Clone, Copy)]
#[repr(C)]
struct DriftNode {
    op: u32,
    left: u32,
    right: u32,
}

use mldrift_sys::v5::NxrtDriftInputMapping as InputMapping;

struct Backend {
    primitive_api: drift::Api,
    name: String,
    builder_api: region::builder::Api,
    whole_graph_supported: std::sync::OnceLock<bool>,
}

impl Backend {
    fn supports_mapped_run(&self) -> bool {
        self.primitive_api.table().run_host_mapped.is_some()
    }

    fn supports_filled_run(&self) -> bool {
        self.primitive_api.table().run_host_filled.is_some()
    }

    fn supports_whole_graph(&self) -> bool {
        *self
            .whole_graph_supported
            .get_or_init(|| drift::graph::backend_supports_whole_graph(&self.primitive_api))
    }

    fn load(path: &Path) -> Result<Self> {
        // SAFETY: a plugin library explicitly supplied by the caller must honor
        // the ABI in mldrift.h. The owned library outlives every symbol.
        unsafe {
            let library =
                libloading::Library::new(path).map_err(|error| EpError::EpLoadFailed {
                    path: path.to_path_buf(),
                    reason: format!(
                        "select a built ML Drift backend using {BACKEND_PATH}: {error}"
                    ),
                })?;
            let library = Arc::new(library);
            let primitive_api = drift::Api::query(Arc::clone(&library), path)?
                .ok_or_else(|| EpError::EpLoadFailed {
                    path: path.to_path_buf(),
                    reason: "backend does not export nxrt_drift_api_v5; rebuild the matching plugin and ML Drift backend".into(),
                })?;
            let missing = |entry| EpError::EpLoadFailed {
                path: path.to_path_buf(),
                reason: format!("ML Drift v5 omits {entry}; rebuild the matching backend"),
            };
            let table = primitive_api.table();
            let name = table.backend_name.ok_or_else(|| missing("backend_name"))?();
            if name.is_null() {
                return Err(missing("a backend name"));
            }
            let name = CStr::from_ptr(name).to_string_lossy().into_owned();
            table.run_host.ok_or_else(|| missing("run_host"))?;
            let builder_api =
                region::builder::Api::new(primitive_api.clone(), &name).map_err(|error| {
                    EpError::EpLoadFailed {
                        path: path.to_path_buf(),
                        reason: format!("query ML Drift v5 builder capabilities: {error}"),
                    }
                })?;
            Ok(Self {
                primitive_api,
                name,
                builder_api,
                whole_graph_supported: std::sync::OnceLock::new(),
            })
        }
    }
}

fn native_detail(error: &[c_char]) -> std::borrow::Cow<'_, str> {
    // SAFETY: c_char and u8 are one-byte types with identical valid bit patterns.
    // Keep the byte view bounded by the supplied buffer, even without a terminator.
    let bytes = unsafe { std::slice::from_raw_parts(error.as_ptr().cast(), error.len()) };
    let length = bytes
        .iter()
        .position(|&byte| byte == 0)
        .unwrap_or(bytes.len());
    if length == 0 {
        "backend supplied no diagnostic".into()
    } else {
        String::from_utf8_lossy(&bytes[..length])
    }
}

fn diagnostic(action: &str, error: &[c_char]) -> EpError {
    EpError::KernelFailed(format!("ML Drift {action}: {}", native_detail(error)))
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
        "Mul" => (Lowering::Elementwise { code: 1, inputs: 2 }, 7),
        "Div" => (Lowering::Elementwise { code: 2, inputs: 2 }, 7),
        "Pow" => (Lowering::Elementwise { code: 3, inputs: 2 }, 7),
        "Cos" => (Lowering::Elementwise { code: 4, inputs: 1 }, 7),
        "Sin" => (Lowering::Elementwise { code: 5, inputs: 1 }, 7),
        "Neg" => (Lowering::Elementwise { code: 6, inputs: 1 }, 6),
        "Sigmoid" => (Lowering::Elementwise { code: 7, inputs: 1 }, 6),
        "Sqrt" => (Lowering::Elementwise { code: 8, inputs: 1 }, 6),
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
                code: unary_shader::SOFTPLUS_OPCODE,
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
                name == "perm" && matches!(value, nxrt_ir::Attribute::Ints(_))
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
                        "axes" => matches!(value, nxrt_ir::Attribute::Ints(_)),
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
        Lowering::Concat => node.inputs().len(),
    };
    if !matches!(node.domain(), "" | "ai.onnx")
        || opset < minimum
        || inputs == 0
        || node.inputs().len() != inputs
        || node.inputs().iter().any(Option::is_none)
        || node.outputs().len() != 1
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
    output: Vec<usize>,
    axis: i32,
}

fn concat_shape(node: &Node, shapes: &[Vec<usize>]) -> Option<ConcatShape> {
    let (axis, output) = concat::output_shape(node.attr("axis")?.as_int()?, shapes)?;
    bhwc(&output)?;
    Some(ConcatShape {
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
    use nxrt_ir::Attribute;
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
            let axis = nxrt_ir::squeeze::normalize_axes(&[raw_axis], rank).ok()?[0];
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
            let axis = nxrt_ir::squeeze::normalize_axes(&[axis], rank).ok()?[0];
            let power = node.attr("p").and_then(Attribute::as_int).unwrap_or(2);
            permutation = [(4 - rank + axis) as i32, i32::try_from(power).ok()?, 0, 0];
        }
        LayoutOp::MeanVarianceNormalization => {
            use nxrt_ep_api::mean_variance_normalization::Attributes;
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
    output_bhwc: [i32; 4],
    output: Vec<usize>,
}

fn broadcast_shape(shapes: &[impl AsRef<[usize]>]) -> Option<BroadcastShape> {
    let [lhs, rhs] = shapes else { return None };
    let (lhs, rhs) = (lhs.as_ref(), rhs.as_ref());
    if lhs == rhs {
        // Preserve the original flat layout for equal-shaped binaries, including
        // ONNX ranks beyond the four-dimensional Drift broadcast geometry.
        let dimensions = checked_dims(lhs)?;
        let flat = [1, 1, 1, dimensions.into_iter().product()];
        return Some(BroadcastShape {
            left: flat,
            right: flat,
            output_bhwc: flat,
            output: lhs.to_vec(),
        });
    }
    let rank = lhs.len().max(rhs.len());
    if rank > 4 {
        return None;
    }
    let left = bhwc(lhs)?;
    let right = bhwc(rhs)?;
    let output_bhwc = lowering_binary::broadcast_output(left, right).ok()?;
    let output = output_bhwc
        .into_iter()
        .skip(4 - rank)
        .map(|dim| dim as usize)
        .collect::<Vec<_>>();
    checked_dims(&output)?;
    Some(BroadcastShape {
        left,
        right,
        output_bhwc,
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

/// Adapter tensors at the plugin ABI are host allocations. GPU computation and
/// internal tensors are owned by the selected ML Drift library.
struct DriftProvider {
    backend: Arc<Backend>,
    host_backing: Arc<dyn DeviceAllocator>,
    row_host: Arc<dyn ExecutionProvider>,
    graph_compiler: Option<Arc<dyn GraphKernelCompiler>>,
}

fn is_control_flow(node: &Node) -> bool {
    node.is_default_domain() && matches!(node.op_type.as_str(), "If" | "Loop" | "Scan")
}

impl DriftProvider {
    fn new(backend: Backend, graph_compiler: Option<Arc<dyn GraphKernelCompiler>>) -> Result<Self> {
        let host_backing = Arc::new(nxrt_memory_governor::LargeAllocCache::default());
        let row_host = drift::row_host::RowHost::new(nxrt_tensor::host_allocator_with_cache(
            Arc::clone(&host_backing),
        ));
        Ok(Self {
            backend: Arc::new(backend),
            host_backing,
            row_host: Arc::new(row_host),
            graph_compiler,
        })
    }

    fn prepare_graph(
        &self,
        graph: &nxrt_ir::Graph,
        execution_resources: Option<&Arc<ExecutionResources>>,
        scope: GraphKernelScope,
    ) -> Result<Box<dyn Kernel>> {
        let row_compiler = self
            .graph_compiler
            .as_ref()
            .map(|compiler| drift::RowIndexCompiler {
                compiler: Arc::clone(compiler),
                host: Arc::clone(&self.row_host),
                execution_resources: execution_resources.cloned(),
                scope,
            });
        drift::graph::prepare_partition(
            self.backend.primitive_api.clone(),
            graph,
            packed_codecs::PACKED_ROW_CHUNK_LIMIT,
            row_compiler,
        )
    }

    fn control_flow_leaf(&self) -> Self {
        // The nested executor owns native control flow and delegates its tensor
        // work to this same Drift backend. Turning off graph compilation in
        // that executor prevents the enclosing control-flow node re-claiming
        // itself while its graph kernel is still being built.
        Self {
            backend: Arc::clone(&self.backend),
            host_backing: Arc::clone(&self.host_backing),
            row_host: Arc::clone(&self.row_host),
            graph_compiler: None,
        }
    }
}

fn accepts_specialized_gguf(is_metal: bool, specialized: &Node, dtypes: &[DataType]) -> bool {
    if packed_matmul::matches(specialized) {
        return is_metal && packed_matmul::accepts_dtypes(specialized, dtypes);
    }
    if packed_grouped::matches(specialized) {
        return is_metal && packed_grouped::accepts_dtypes(specialized, dtypes);
    }
    if packed_codecs::is_dequantize_gather(specialized, 1) {
        return packed_codecs::dequantize_gather_retains(specialized, dtypes);
    }
    if packed_codecs::is_dequantize(specialized, 29) {
        return packed_codecs::dequantize_retains(specialized, dtypes);
    }
    false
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

    fn retains_model_function(
        &self,
        node: &Node,
        opset: u64,
        dtypes: &[DataType],
        function: &nxrt_ir::onnx::FunctionProto,
        has_local_calls: bool,
    ) -> bool {
        if !has_local_calls
            && let Some(specialized) = nxrt_ep_ops::gguf::specialize_for_function(node, function)
        {
            if accepts_specialized_gguf(self.backend.name == "metal", &specialized, dtypes) {
                return true;
            }
            if packed_matmul::matches(&specialized)
                || packed_grouped::matches(&specialized)
                || packed_codecs::is_dequantize_gather(&specialized, 1)
                || packed_codecs::is_dequantize(&specialized, 29)
            {
                return false;
            }
            let specialized_opset = if specialized.is_default_domain() {
                29
            } else {
                1
            };
            return self
                .supports_op(&specialized, specialized_opset, &[], dtypes, &[])
                .is_supported();
        }
        self.supports_op(node, opset, &[], dtypes, &[])
            .is_supported()
    }

    fn custom_passes(&self) -> Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> {
        let mut passes: Vec<Box<dyn nxrt_ir::graph_rewrite::OptimizationPass>> = Vec::new();
        let is_metal = self.backend.name == "metal";
        passes.push(Box::new(
            nxrt_ep_ops::gguf::SpecializeGgufFunctions::selecting_with_dtypes(
                move |node, dtypes| accepts_specialized_gguf(is_metal, node, dtypes),
            ),
        ));
        if self.backend.name == "metal" {
            passes.push(Box::new(
                nxrt_optimizer::linear_attention_readout::StreamAttentionFusion,
            ));
        }
        passes.push(Box::new(
            nxrt_optimizer::linear_attention_readout::LinearAttentionReadoutFusion,
        ));
        if self.backend.name == "metal" {
            passes.push(Box::new(
                nxrt_optimizer::packed_matmul::ParallelPackedMatMulFusion::selecting(
                    packed_matmul::parallel::accepts,
                ),
            ));
            passes.push(Box::new(
                nxrt_optimizer::packed_matmul::PackedMatMulFusion::selecting(
                    packed_matmul::accepts,
                ),
            ));
            passes.push(Box::new(
                nxrt_optimizer::quantized_grouped::QuantizedGroupedFusion::selecting(
                    packed_grouped::accepts,
                ),
            ));
            passes.push(Box::new(
                nxrt_optimizer::quantized_grouped::PackedGroupedSwiGluFusion::selecting(
                    packed_grouped::accepts,
                ),
            ));
        }
        if self.backend.builder_api.supports_subgroup() {
            passes.push(Box::new(region::HalfConvFusion));
            passes.push(Box::new(drift::transpose_matmul::Fuse));
        }
        passes.push(Box::new(region::FuseRegions));
        passes.push(Box::new(elementwise::FuseSigmoidMul));
        passes
    }

    fn claim_graph(&self, graph: &nxrt_ir::Graph) -> Result<Vec<nxrt_ir::NodeId>> {
        let mut claims: Vec<_> = graph
            .nodes()
            .values()
            .filter(|node| {
                region::is_region(node)
                    || region::is_cast_view(node)
                    || elementwise::claims_sigmoid_mul(node, graph)
                    || elementwise::claims_narrow_add(
                        node,
                        graph,
                        graph.effective_opset(node).unwrap_or(0),
                    )
                    || causal_conv::claims_dilated(node, graph)
                    || fused_matmul::claims_private(graph, node)
                    || fused_matmul::claims_onnx_matrix_product(graph, node)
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
                    || axis_math::packed_normalization(
                        node,
                        graph,
                        graph.effective_opset(node).unwrap_or(0),
                    )
                    .is_some()
                    || image_decoder::claim(node, graph, graph.effective_opset(node).unwrap_or(0))
                        .is_some()
            })
            .map(|node| node.id())
            .collect();
        if let Some(compiler) = &self.graph_compiler {
            claims.extend(compiler.claim_graph(graph, &self.control_flow_leaf())?);
        }
        Ok(claims)
    }

    fn admits_whole_partition(&self, graph: &nxrt_ir::Graph) -> bool {
        let trace = std::env::var_os("NXRT_DRIFT_METAL_TIMING").is_some();
        if !whole_partition_enabled() {
            return false;
        }
        if !drift::graph::admits_source_on_backend(graph, || self.backend.supports_whole_graph()) {
            if trace && graph.nodes().len() > 20 {
                eprintln!(
                    "drift-admits-whole-rejected stage=admits_source nodes={} detail={}",
                    graph.nodes().len(),
                    drift::graph::diagnose_source_rejection(graph)
                );
            }
            return false;
        }
        if whole_partition_strict() {
            return true;
        }
        if !self.backend.supports_whole_graph() {
            if trace && graph.nodes().len() > 20 {
                eprintln!(
                    "drift-admits-whole-rejected stage=backend_supports_whole_graph nodes={}",
                    graph.nodes().len()
                );
            }
            return false;
        }
        if !drift::graph::admits_default_whole_partition(graph) {
            if trace && graph.nodes().len() > 20 {
                eprintln!(
                    "drift-admits-whole-rejected stage=admits_default_whole_partition nodes={} detail={}",
                    graph.nodes().len(),
                    drift::graph::diagnose_default_rejection(graph)
                );
            }
            return false;
        }
        true
    }

    fn compile_claimed_partition(&self, graph: &nxrt_ir::Graph) -> Result<Option<Box<dyn Kernel>>> {
        if !self.admits_whole_partition(graph) {
            return Ok(None);
        }
        match self.prepare_graph(graph, None, GraphKernelScope::Unscoped) {
            Ok(kernel) => Ok(Some(kernel)),
            Err(err) if whole_partition_strict() => Err(err),
            Err(err) => {
                if std::env::var_os("NXRT_DRIFT_METAL_TIMING").is_some() {
                    eprintln!(
                        "drift-whole-partition-declined nodes={} reason={err}",
                        graph.nodes().len()
                    );
                }
                Ok(None)
            }
        }
    }

    fn get_tensor_body_kernel(
        &self,
        request: nxrt_ep_api::TensorBodyRequest<'_>,
    ) -> Result<Box<dyn Kernel>> {
        if request.output_storage != nxrt_ep_api::TensorBodyOutputStorage::CallerProvided {
            return Err(EpError::KernelFailed(
                "ML Drift tensor body requires caller-provided boundary outputs".into(),
            ));
        }
        let graph = request.isolate()?;
        self.prepare_graph(&graph, request.execution_resources, request.scope)
    }

    fn get_graph_kernel(
        &self,
        request: nxrt_ep_api::GraphKernelRequest<'_>,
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
        if fused_matmul::is_private(request.node, opset) {
            return fused_matmul::prepare(request.node, Arc::clone(&self.backend));
        }
        if fused_matmul::claims_onnx_matrix_product(request.graph, request.node) {
            return Ok(fused_matmul::prepare_onnx(Arc::clone(&self.backend)));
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
        if let Some(op) = axis_math::packed_normalization(request.node, request.graph, opset) {
            return Ok(op.prepare(Arc::clone(&self.backend)));
        }
        if let Some(format) = image_decoder::claim(request.node, request.graph, opset) {
            return Ok(Box::new(format));
        }
        if let Some(slot) = elementwise::sigmoid_mul_slot(request.node, opset) {
            return Ok(elementwise::prepare_sigmoid_mul(
                Arc::clone(&self.backend),
                slot,
            ));
        }
        // Graph-backed dispatch invokes the kernel's checked metadata sizing
        // instead of the generic ONNX broadcast shape rule.
        if elementwise::claims_narrow_add(request.node, request.graph, opset) {
            return Ok(elementwise::prepare(
                Arc::clone(&self.backend),
                request.node.op_type.clone(),
                ADD_CODE,
                2,
            ));
        }
        if region::is_cast_view(request.node) {
            let [Some(input)] = request.node.inputs() else {
                return Err(EpError::KernelFailed(
                    "ML Drift cast view requires one INT64 input".into(),
                ));
            };
            let [Some(output)] = request.node.outputs() else {
                return Err(EpError::KernelFailed(
                    "ML Drift cast view requires one FP32 output".into(),
                ));
            };
            let source = request.graph.value(*input);
            let result = request.graph.value(*output);
            let output_shape = as_static_shape(result.shape()).ok_or_else(|| {
                EpError::KernelFailed("ML Drift cast view requires a static output shape".into())
            })?;
            if source.dtype() != DataType::Int64 || result.dtype() != DataType::Float32 {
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
        _layouts: &[TensorLayout],
    ) -> KernelMatch {
        // These operators only inspect tensor descriptors. Keep their work
        // in the Session's host metadata path without moving activation data.
        if TensorMetadataQuery::for_node(node, opset).is_some() {
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::None,
                cost: nxrt_ep_api::Cost::ZERO
                    .with_bytes_moved(nxrt_ep_api::structural_input_bytes(shapes, dtypes)),
                required_input_layouts: None,
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if multi_head_attention::matches(node, opset) {
            if !multi_head_attention::admits(node, opset, shapes, dtypes) {
                return KernelMatch::unsupported(
                    "ML Drift MultiHeadAttention requires FP32 activations and compatible Q/K/V, mask, and cache ranks",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs().len()],
            };
        }
        if block_fp4_matmul::matches(node, opset) {
            if let Err(error) = block_fp4_matmul::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if paged_attention::matches(node, opset) {
            if let Err(error) = paged_attention::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous(); 3],
            };
        }
        if packed_attention::matches(node, opset) {
            if let Err(error) = packed_attention::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if rotary::is_multimodal(node, opset) {
            if let Err(error) = rotary::admit_multimodal(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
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
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs().len()],
            };
        }
        if packed_ssm::matches(node, opset) {
            if let Err(error) = packed_ssm::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs().len()],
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
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs().len()],
            };
        }
        if deform_conv::matches(node) {
            if let Err(error) = deform_conv::validate(node, opset, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if nxrt_ep_api::rnn::CellKind::from_node(node).is_some() {
            if let Err(error) = recurrent::admit(node, shapes, dtypes, opset) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs().len()],
            };
        }
        if random::matches(node) {
            if let Err(error) = random::validate(node, opset, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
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
                    .and_then(|_| nxrt_ep_api::random::CounterStream::from_node(node))
            {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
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
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "Einsum" {
            if let Err(error) = einsum::admit(node, shapes, dtypes, opset) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if nxrt_ep_api::negative_log_likelihood_loss::is_loss(node) {
            if let Err(error) = loss::admit(node, opset, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs().len()],
            };
        }
        if grouped_matmul::matches(node) {
            if let Err(error) = grouped_matmul::admit(node, opset, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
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
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if sample_logits::matches(node) {
            if self.backend.name != "metal" {
                return KernelMatch::unsupported("ML Drift SampleLogits requires Metal");
            }
            return if sample_logits::admit(shapes, dtypes) {
                KernelMatch::Supported {
                    workspace_planning: WorkspacePlanning::Metadata,
                    cost: nxrt_ep_api::Cost::ZERO,
                    required_input_layouts: Some(vec![
                        TensorLayout::contiguous();
                        node.inputs().len()
                    ]),
                    output_layouts: vec![TensorLayout::contiguous()],
                }
            } else {
                KernelMatch::unsupported(
                    "SampleLogits requires single-row FP32 logits and [6] FP32 params",
                )
            };
        }
        if region::is_half_conv(node) {
            if !self.backend.builder_api.supports_subgroup() {
                return KernelMatch::unsupported(
                    "ML Drift HalfConv requires subgroup Metal support",
                );
            }
            return if region::supports_half_conv(node, shapes, dtypes) {
                KernelMatch::Supported {
                    workspace_planning: WorkspacePlanning::Metadata,
                    cost: nxrt_ep_api::Cost::ZERO,
                    required_input_layouts: Some(vec![
                        TensorLayout::contiguous();
                        node.inputs().len()
                    ]),
                    output_layouts: vec![TensorLayout::contiguous()],
                }
            } else {
                KernelMatch::unsupported(
                    "ML Drift HalfConv requires rank-5 FP32 activation and word-aligned BF16/FP16 Conv3d weights",
                )
            };
        }
        if packed_matmul::parallel::matches(node) {
            if self.backend.name != "metal" {
                return KernelMatch::unsupported("ML Drift parallel PackedMatMul requires Metal");
            }
            return match packed_matmul::parallel::admit(node, shapes, dtypes) {
                Ok(()) => KernelMatch::Supported {
                    workspace_planning: WorkspacePlanning::Metadata,
                    cost: nxrt_ep_api::Cost::ZERO,
                    required_input_layouts: Some(vec![
                        TensorLayout::contiguous();
                        node.inputs().len()
                    ]),
                    output_layouts: vec![TensorLayout::contiguous(); node.outputs().len()],
                },
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        let gguf_projection = nxrt_ep_ops::gguf::specialize_packed_mul_mat(node);
        let packed_node = gguf_projection.as_ref().unwrap_or(node);
        if packed_matmul::matches(packed_node) {
            if self.backend.name != "metal" {
                return KernelMatch::unsupported("ML Drift packed MatMul requires Metal");
            }
            return match packed_matmul::admit(packed_node, shapes, dtypes) {
                Ok(()) => contiguous_matmul(),
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        let gguf_mlp = nxrt_ep_ops::gguf::specialize_packed_expert_mlp(node)
            .or_else(|| nxrt_ep_ops::gguf::specialize_packed_routed(node));
        let expert_node = gguf_mlp.as_ref().unwrap_or(node);
        if gguf_mlp.is_some() && shapes.first().is_none_or(|shape| shape.len() != 2) {
            return KernelMatch::unsupported(
                "pkg.gguf canonical expert projection requires rank-two activation",
            );
        }
        if packed_grouped::matches(expert_node) {
            if self.backend.name != "metal" {
                return KernelMatch::unsupported(
                    "ML Drift packed grouped projections require Metal",
                );
            }
            return match packed_grouped::admit(expert_node, shapes, dtypes) {
                Ok(()) => KernelMatch::Supported {
                    workspace_planning: WorkspacePlanning::Metadata,
                    cost: nxrt_ep_api::Cost::ZERO,
                    required_input_layouts: Some(vec![TensorLayout::contiguous(); shapes.len()]),
                    output_layouts: vec![TensorLayout::contiguous()],
                },
                Err(error) => KernelMatch::unsupported(error.to_string()),
            };
        }
        let gguf_get_rows = nxrt_ep_ops::gguf::specialize_packed_get_rows(node);
        let gather_node = gguf_get_rows.as_ref().unwrap_or(node);
        let gather_opset = if gguf_get_rows.is_some() { 1 } else { opset };
        if packed_codecs::is_dequantize_gather(gather_node, gather_opset)
            && packed_codecs::dequantize_gather_admit(gather_node, shapes, dtypes)
        {
            return contiguous_matmul();
        }
        if packed_codecs::is_gather(node, opset) {
            if !packed_codecs::gather_admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(
                    "ML Drift packed row gather needs a supported rank-two GGUF bank and integer vector indices",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); 2]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        let gguf_dequant = nxrt_ep_ops::gguf::specialize_packed_dequantize(node);
        let dequant_node = gguf_dequant.as_ref().unwrap_or(node);
        let dequant_opset = if gguf_dequant.is_some() { 29 } else { opset };
        if packed_codecs::is_dequantize(dequant_node, dequant_opset) {
            if !packed_codecs::dequantize_admit(dequant_node, shapes, dtypes) {
                return KernelMatch::unsupported(
                    "ML Drift DequantizePacked needs a supported GGUF format and float output",
                );
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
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
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs().len()],
            };
        }
        if axis_math::matches_scan(node) {
            if !self.backend.builder_api.supports_multi_output()
                || dtypes != [DataType::Float32]
                    && !self.backend.builder_api.supports_multi_output()
            {
                return KernelMatch::unsupported(
                    "ML Drift LogCumSumExp requires the multi-output shader and packed float conversion primitives",
                );
            }
            if let Err(error) =
                axis_math::validate_scan(node, opset, shapes.first().map_or(0, Vec::len), dtypes)
            {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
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
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); 2]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if stable_unary::operation(node, opset).is_some() {
            if matches!(dtypes, [DataType::Float16 | DataType::BFloat16])
                && !self.backend.builder_api.supports_multi_output()
            {
                return KernelMatch::unsupported(
                    "ML Drift Expm1/Log1p packed inputs require the float16 word conversion primitive",
                );
            }
            return if matches!(dtypes, [dtype] if stable_unary::supports(*dtype)) {
                KernelMatch::Supported {
                    workspace_planning: WorkspacePlanning::Metadata,
                    cost: nxrt_ep_api::Cost::ZERO,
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
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if ml_linear::matches(node, opset) {
            if let Err(error) = ml_linear::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if feature_vectorizer::matches(node, opset) {
            if let Err(error) = feature_vectorizer::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if array_feature_extractor::matches(node, opset) {
            if let Err(error) = array_feature_extractor::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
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
                cost: nxrt_ep_api::Cost::ZERO,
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
                cost: nxrt_ep_api::Cost::ZERO,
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
                cost: nxrt_ep_api::Cost::ZERO,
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
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        match matrix_ops::Spec::resolve(node, opset) {
            Ok(Some(spec)) => {
                if let Err(error) = spec.admit(shapes, dtypes) {
                    return KernelMatch::unsupported(error.to_string());
                }
                return KernelMatch::Supported {
                    workspace_planning: WorkspacePlanning::Metadata,
                    cost: nxrt_ep_api::Cost::ZERO,
                    required_input_layouts: Some(vec![
                        TensorLayout::contiguous();
                        node.inputs().len()
                    ]),
                    output_layouts: vec![TensorLayout::contiguous()],
                };
            }
            Ok(None) => {}
            Err(error) => return KernelMatch::unsupported(error.to_string()),
        }
        if let Some(config) = attention_vjp::config(node, opset) {
            if let Err(error) = attention_vjp::admit(&config, node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs().len()],
            };
        }
        if sum_to_shape::matches(node, opset) {
            if let Err(error) = sum_to_shape::admit(node, shapes, dtypes) {
                return KernelMatch::unsupported(error.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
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
            if let Some(reason) = nxrt_ep_api::det::unsupported_reason(node, opset, shapes, dtypes)
            {
                return KernelMatch::unsupported(reason);
            }
            let [input_shape] = shapes else {
                return KernelMatch::unsupported(
                    "ML Drift Det needs one input shape with rank at least two",
                );
            };
            if let Some(shape) = as_static_shape(input_shape)
                && let Err(reason) =
                    nxrt_ep_api::det::Geometry::from_shape(&shape).and_then(det::checked_geometry)
            {
                return KernelMatch::unsupported(reason.to_string());
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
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
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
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
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous()]),
                output_layouts: vec![TensorLayout::contiguous(); node.outputs().len()],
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
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "MaxUnpool" {
            use nxrt_ir::max_unpool as rules;
            if let Err(reason) = rules::validate_claim(node, opset, dtypes).and_then(|()| {
                rules::Geometry::from_node(node, shapes.first().map_or(0, Vec::len)).map(|_| ())
            }) {
                return KernelMatch::unsupported(reason);
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "MaxRoiPool" {
            if dtypes != [DataType::Float32, DataType::Float32] {
                return KernelMatch::unsupported("ML Drift MaxRoiPool needs FP32 X and rois");
            }
            if let Err(reason) = nxrt_ir::max_roi_pool::validate_claim(node, opset, shapes, dtypes)
            {
                return KernelMatch::unsupported(reason);
            }
            return KernelMatch::Supported {
                workspace_planning: WorkspacePlanning::Metadata,
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); 2]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if node.is_default_domain() && node.op_type == "RoiAlign" {
            use nxrt_ir::roi_align::RoiAlign;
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
                cost: nxrt_ep_api::Cost::ZERO,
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
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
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
                cost: nxrt_ep_api::Cost::ZERO,
                required_input_layouts: Some(vec![TensorLayout::contiguous(); 2]),
                output_layouts: vec![TensorLayout::contiguous()],
            };
        }
        if matches!(opcode(node, opset), Some(Lowering::MatMul))
            && dtypes == [DataType::Float32; 2]
            && let [left, right] = shapes
            && fused_matmul::supports_dynamic_fp32(left, right)
            && shapes.iter().flatten().any(|dim| dim.as_static().is_none())
        {
            return contiguous_matmul();
        }
        let dynamic_support = if bitwise::integer_arithmetic(node, opset).is_some()
            && dtypes == [DataType::Int64; 2]
        {
            Some((
                shapes.iter().all(|shape| shape.len() <= 4)
                    && elementwise::supports(2, shapes, &[DataType::Float32; 2]),
                "ML Drift INT64 arithmetic needs compatible broadcast shapes of rank at most four",
            ))
        } else if bitwise::Bitwise::opcode(node, opset).is_some()
            && shapes.iter().flatten().any(|dim| dim.as_static().is_none())
        {
            Some((
                bitwise::Bitwise::supports_shapes(node, opset, shapes, dtypes),
                "ML Drift bitwise and Mod need supported dtypes and compatible rank at most four",
            ))
        } else if bitwise::integer_arithmetic(node, opset).is_some()
            && dtypes == [DataType::Float32; 2]
        {
            Some((
                elementwise::supports(2, shapes, dtypes),
                "ML Drift FP32 pointwise arithmetic needs compatible broadcast shapes",
            ))
        } else if slice::is_slice(node, opset) {
            Some((
                slice::supports(node, shapes, dtypes),
                "ML Drift Slice needs rank 1–4 FP32 or INT64 data and equally sized INT64 bound vectors",
            ))
        } else if gather_elements::is_gather_elements(node, opset) {
            Some((
                gather_elements::supports(node, shapes, dtypes),
                "ML Drift GatherElements needs compatible rank 1–4 whole-word data and INT32 or INT64 indices",
            ))
        } else if scatter::is_scatter_elements(node, opset) {
            Some((
                scatter::supports_elements(node, opset, shapes, dtypes),
                "ML Drift ScatterElements needs compatible data, indices, updates and reduction",
            ))
        } else if let Some(reduction) = reduction::Reduction::for_node(node, opset) {
            Some((
                reduction.supports(shapes, dtypes),
                "ML Drift reduction needs supported data and compatible integer axes",
            ))
        } else if let Some(select) = SelectOp::for_node(node, opset) {
            Some((
                select.supports(shapes, dtypes),
                "ML Drift comparison or Where needs compatible broadcast inputs",
            ))
        } else if matches!(opcode(node, opset), Some(Lowering::Concat)) {
            Some((
                concat::supports(node, shapes, dtypes),
                "ML Drift Concat needs compatible rank 1–4 FP32 or INT64 inputs",
            ))
        } else if node.is_default_domain() && node.op_type == "RMSNormalization" {
            Some((
                layer_normalization::supports_rms_fp32(node, opset, shapes, dtypes),
                "ML Drift FP32 RMSNormalization needs a valid axis and scale broadcast",
            ))
        } else if elementwise::swish_alpha(node, opset).is_some() {
            Some((
                elementwise::supports(1, shapes, dtypes),
                "ML Drift Swish requires one FP32 input",
            ))
        } else if node.is_default_domain() && node.op_type == "TopK" {
            Some((
                shapes
                    .first()
                    .and_then(|shape| top_k::TopK::parse(node, opset, shape.len()))
                    .is_some_and(|top_k| top_k.supports(node, opset, shapes, dtypes)),
                "ML Drift TopK needs rank 1–4 supported data and an INT64 K",
            ))
        } else if matches!(
            opcode(node, opset),
            Some(Lowering::Layout(LayoutOp::Softmax))
        ) {
            Some((
                matches!(shapes, [data] if (1..=4).contains(&data.len())
                    && node.attr("axis").and_then(|value| value.as_int())
                        .is_none_or(|axis| axis == -1 || axis == data.len() as i64 - 1))
                    && dtypes == [DataType::Float32],
                "ML Drift Softmax needs rank 1–4 FP32 data and the final axis",
            ))
        } else if let Some(attention) = attention::AttentionSpec::parse(node, opset) {
            Some((
                attention.supports(shapes, dtypes),
                "ML Drift Attention needs valid FP32 activations and caches with an optional mask",
            ))
        } else if is_expand(node, opset) || is_tile(node, opset) {
            Some((
                repeat::supports(is_tile(node, opset), shapes, dtypes),
                "ML Drift Expand or Tile needs compatible floating-point or INT64 data and a rank-one INT64 shape",
            ))
        } else if constant_fill(node, opset).is_some() {
            Some((
                dtypes == [DataType::Int64]
                    && matches!(shapes, [shape] if shape.len() == 1 && shape[0].as_static().is_none_or(|rank| rank <= 4)),
                "ML Drift ConstantOfShape needs a rank-one INT64 shape",
            ))
        } else if node.is_default_domain() && node.op_type == "Clip" {
            Some((
                region::Clip::supports(node, opset, shapes, dtypes),
                "ML Drift Clip requires rank at most four FP32 data and scalar bounds",
            ))
        } else if node.is_default_domain() && node.op_type == "Gather" {
            Some((
                GatherShape::admit(node, opset, shapes, dtypes),
                "ML Drift Gather needs whole-word data and signed integer indices",
            ))
        } else if node.is_default_domain() && node.op_type == "GatherND" {
            Some((
                GatherNd::admit(node, opset, shapes, dtypes),
                "ML Drift GatherND needs whole-word data and supported signed tuple indices",
            ))
        } else if node.is_default_domain() && node.op_type == "Transpose" {
            Some((
                matches!(shapes, [input] if transpose::FlatTranspose::parse(
                    node, opset, &[input.iter().map(|dim| dim.as_static().unwrap_or(1)).collect()]
                ).is_some_and(|transpose| transpose.admits(dtypes))),
                "ML Drift Transpose needs a valid permutation and supported storage",
            ))
        } else if node.is_default_domain() && node.op_type == "Conv" {
            Some((
                region::supports_conv(node, opset, shapes, dtypes),
                "ML Drift Conv requires rank 3–5 FP32 data, matching weights, and supported padding/stride/dilation attributes",
            ))
        } else if node.is_default_domain() && node.op_type == "Pad" {
            Some((
                nxrt_ir::pad::Parameters::parse(node, opset)
                    .ok()
                    .is_some_and(|spec| region::PadKernel::supports(&spec, shapes, dtypes)),
                "ML Drift Pad needs rank at most four FP32 data and valid padding inputs",
            ))
        } else if let Some(target) = cast_target(node, opset) {
            Some((
                matches!(dtypes, [source] if cast_supported(*source, target))
                    && matches!(shapes, [input] if cast_elements_or_empty(
                        &[input.iter().map(|dim| dim.as_static().unwrap_or(1)).collect()]
                    ).is_some()),
                "ML Drift Cast needs a supported dtype conversion within GPU index capacity",
            ))
        } else if let Some(layout) = WordLayout::for_node(node, opset) {
            Some((
                layout.supports(shapes, dtypes),
                "ML Drift layout needs FP32, INT64 or BOOL data and a rank-one INT64 parameter tensor for parameterized views",
            ))
        } else if let Some(Lowering::Elementwise { inputs, .. }) = opcode(node, opset)
            && shapes
                .iter()
                .flatten()
                .any(|dim| dim.as_static().is_none_or(|size| size == 0))
        {
            Some((
                elementwise::supports(inputs, shapes, dtypes),
                "ML Drift dynamic elementwise requires compatible FP32 input shapes",
            ))
        } else {
            None
        };
        if let Some((supported, reason)) = dynamic_support {
            return if supported {
                KernelMatch::Supported {
                    workspace_planning: WorkspacePlanning::Metadata,
                    cost: nxrt_ep_api::Cost::ZERO,
                    required_input_layouts: Some(vec![
                        TensorLayout::contiguous();
                        node.inputs().len()
                    ]),
                    output_layouts: vec![TensorLayout::contiguous()],
                }
            } else {
                KernelMatch::unsupported(reason)
            };
        }
        let shapes = shapes
            .iter()
            .map(|shape| as_static_shape(shape))
            .collect::<Option<Vec<_>>>();
        let supported = shapes.as_deref().is_some_and(|shapes| {
            let float_inputs = dtypes.len() == node.inputs().len()
                && dtypes.iter().all(|dtype| *dtype == DataType::Float32);
            if region::GatedOperation::parse(node, opset, shapes).is_some() {
                return float_inputs;
            }
            if region::LinearAttentionGate::parse(node, opset, shapes).is_some() {
                return dtypes.len() == node.inputs().len()
                    && dtypes
                        .iter()
                        .zip(node.inputs())
                        .all(|(dtype, slot)| slot.is_none() || *dtype == DataType::Float32);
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
            if let Some(trilu) = Trilu::for_node(node, opset) {
                return trilu.accepts_dtypes(dtypes)
                    && trilu.geometry(shapes).zip(dtypes.first()).is_some_and(
                        |(geometry, dtype)| trilu.storage_bytes(geometry, *dtype).is_some(),
                    );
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
            if node.op_type == "GroupQueryAttention" {
                return group_query_attention::GroupQueryAttention::parse(node, opset, shapes)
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
            if matches!(
                node.op_type.as_str(),
                "SwiGLU"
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
                return float_inputs
                    && (region::Conv2d::new(node, opset, shapes).is_some()
                        || region::Conv3d::new(node, opset, shapes).is_some());
            }
            if matches!(node.op_type.as_str(), "DepthToSpace" | "SpaceToDepth") {
                return transpose::FlatTranspose::space_depth(node, opset, shapes)
                    .is_some_and(|spec| spec.admits(dtypes));
            }
            if matches!(node.op_type.as_str(), "AveragePool" | "MaxPool" | "LpPool") {
                return float_inputs && region::WindowPool::new(node, opset, shapes).is_some();
            }
            if node.op_type == "Split" {
                return nxrt_ir::split::Split::parse(node, opset)
                    .ok()
                    .is_some_and(|spec| region::SplitKernel::admits(&spec, shapes, dtypes));
            }
            if node.op_type == "CenterCropPad" {
                return dtypes == [DataType::Float32, DataType::Int64]
                    && region::CenterCropPad::parse(node, opset, shapes).is_some();
            }
            if node.op_type == "ConvTranspose" {
                return float_inputs && region::Deconvolution::new(node, shapes).is_some();
            }
            match opcode(node, opset) {
                Some(Lowering::Concat) => false,
                Some(Lowering::MatMul) => {
                    (float_inputs && matmul_shape(shapes).is_some())
                        || matmul::admits_empty_output(shapes, dtypes)
                }
                Some(Lowering::Layout(op)) => {
                    float_inputs && layout_shape(op, node, opset, shapes).is_some()
                }
                Some(Lowering::Elementwise { inputs: 2, .. }) => {
                    float_inputs && broadcast_shape(shapes).is_some()
                }
                Some(Lowering::Elementwise { .. }) => float_inputs && drift_shape(shapes).is_some(),
                None => false,
            }
        });
        if !supported {
            return KernelMatch::unsupported(
                "ML Drift needs a supported dtype and representable static input shapes",
            );
        }
        KernelMatch::Supported {
            workspace_planning: WorkspacePlanning::Metadata,
            cost: nxrt_ep_api::Cost::ZERO,
            required_input_layouts: Some(vec![TensorLayout::contiguous(); node.inputs().len()]),
            output_layouts: vec![TensorLayout::contiguous(); node.outputs().len()],
        }
    }

    fn get_kernel(
        &self,
        node: &Node,
        shapes: &[Vec<usize>],
        opset: u64,
    ) -> Result<Box<dyn Kernel>> {
        if let Some(arithmetic) = bitwise::integer_arithmetic(node, opset) {
            return Ok(elementwise::prepare_word_arithmetic(
                Arc::clone(&self.backend),
                node.op_type.clone(),
                arithmetic,
            ));
        }
        if let Some(query) = TensorMetadataQuery::for_node(node, opset) {
            return Ok(Box::new(query));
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
            return Ok(Box::new(FillKernel {
                backend: Arc::clone(&self.backend),
                value,
                compiled: Mutex::new(None),
            }));
        }
        if scatter::is_scatter_elements(node, opset)
            && shapes.iter().flatten().any(|&extent| extent == 0)
        {
            return Ok(scatter::prepare_elements(
                node,
                opset,
                Arc::clone(&self.backend),
            ));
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
        if nxrt_ep_api::rnn::CellKind::from_node(node).is_some() {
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
        if nxrt_ep_api::negative_log_likelihood_loss::is_loss(node) && opset >= 12 {
            return loss::prepare(node, opset, Arc::clone(&self.backend));
        }
        if grouped_matmul::matches(node) {
            return grouped_matmul::prepare(node, opset, Arc::clone(&self.backend));
        }
        if packed_codecs::is_packing(node, opset) {
            return packed_codecs::prepare_packing(node, Arc::clone(&self.backend));
        }
        if sample_logits::matches(node) {
            return sample_logits::prepare(node, Arc::clone(&self.backend));
        }
        if region::is_half_conv(node) {
            let backend = Arc::clone(&self.backend);
            let node = node.clone();
            let mapped: &'static [usize] = if backend.supports_mapped_run() {
                &[1]
            } else {
                &[]
            };
            return Ok(runtime_geometry::prepare_mapped(
                "HalfConv",
                mapped,
                move |shapes| region::compile_half_conv3d(&node, &backend, shapes),
            ));
        }
        if packed_matmul::parallel::matches(node) {
            return packed_matmul::parallel::prepare(node, Arc::clone(&self.backend));
        }
        let gguf_projection = nxrt_ep_ops::gguf::specialize_packed_mul_mat(node);
        let packed_node = gguf_projection.as_ref().unwrap_or(node);
        if packed_matmul::matches(packed_node) {
            return packed_matmul::prepare(packed_node, Arc::clone(&self.backend));
        }
        let gguf_mlp = nxrt_ep_ops::gguf::specialize_packed_expert_mlp(node)
            .or_else(|| nxrt_ep_ops::gguf::specialize_packed_routed(node));
        let expert_node = gguf_mlp.as_ref().unwrap_or(node);
        if packed_grouped::matches(expert_node) {
            return packed_grouped::prepare(expert_node, Arc::clone(&self.backend));
        }
        let gguf_get_rows = nxrt_ep_ops::gguf::specialize_packed_get_rows(node);
        let gather_node = gguf_get_rows.as_ref().unwrap_or(node);
        let gather_opset = if gguf_get_rows.is_some() { 1 } else { opset };
        if packed_codecs::is_dequantize_gather(gather_node, gather_opset) {
            return packed_codecs::prepare_dequantize_gather(
                gather_node,
                Arc::clone(&self.backend),
            );
        }
        if packed_codecs::is_gather(node, opset) {
            return packed_codecs::prepare_gather(node, Arc::clone(&self.backend));
        }
        let gguf_dequant = nxrt_ep_ops::gguf::specialize_packed_dequantize(node);
        let dequant_node = gguf_dequant.as_ref().unwrap_or(node);
        let dequant_opset = if gguf_dequant.is_some() { 29 } else { opset };
        if packed_codecs::is_dequantize(dequant_node, dequant_opset) {
            return packed_codecs::prepare_dequantize(dequant_node, Arc::clone(&self.backend));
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
        if let Some(op) = stable_unary::operation(node, opset) {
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
        if let Some(spec) = matrix_ops::Spec::resolve(node, opset)? {
            return Ok(spec.prepare(Arc::clone(&self.backend)));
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
            let attrs =
                nxrt_ir::max_roi_pool::Attributes::parse(node).map_err(EpError::KernelFailed)?;
            return Ok(max_roi_pool::prepare(attrs, Arc::clone(&self.backend)));
        }
        if node.is_default_domain() && node.op_type == "RoiAlign" {
            let spec =
                nxrt_ir::roi_align::RoiAlign::parse(node, opset).map_err(EpError::KernelFailed)?;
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
        if bitwise::Bitwise::opcode(node, opset).is_some() {
            let backend = Arc::clone(&self.backend);
            let node = node.clone();
            return Ok(runtime_geometry::prepare("bitwise or Mod", move |shapes| {
                let spec = bitwise::Bitwise::parse(&node, opset, shapes).ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "ML Drift {} cannot broadcast input shapes {shapes:?}",
                        node.op_type
                    ))
                })?;
                Ok(spec.prepare(Arc::clone(&backend)))
            }));
        }
        if let Some(select) = SelectOp::for_node(node, opset) {
            return Ok(select::prepare(select, Arc::clone(&self.backend)));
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
                Some(DeviceGraph {
                    handle: trilu_shader::compile(
                        &self.backend.builder_api,
                        [matrices, rows, columns],
                        4,
                        trilu.upper,
                    )?,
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
            return Ok(Box::new(RepeatKernel {
                tile: is_tile(node, opset),
                backend: Arc::clone(&self.backend),
                compiled: Mutex::new(None),
            }));
        }
        if is_cast_like(node, opset) {
            let [data, _] = shapes else {
                return Err(EpError::KernelFailed(
                    "ML Drift CastLike requires two input shapes".into(),
                ));
            };
            return Ok(Box::new(CastLikeKernel {
                input_shape: data.clone(),
                copy: WordLayoutKernel {
                    backend: Arc::clone(&self.backend),
                    compiled: Mutex::new(None),
                    layout: WordLayout::Identity,
                },
                convert: Mutex::new(None),
            }));
        }
        if let Some(target) = cast_target(node, opset) {
            let backend = Arc::clone(&self.backend);
            return Ok(runtime_geometry::prepare("Cast", move |shapes| {
                cast::prepare_conversion(Arc::clone(&backend), target, shapes)
            }));
        }
        if let Some(layout) = WordLayout::for_node(node, opset) {
            return Ok(Box::new(WordLayoutKernel {
                layout,
                backend: Arc::clone(&self.backend),
                compiled: Mutex::new(None),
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
        if let Some(spec) = attention::AttentionSpec::parse(node, opset) {
            return Ok(spec.prepare(Arc::clone(&self.backend)));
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
        if let Some(top_k) = shapes
            .first()
            .and_then(|shape| top_k::TopK::parse(node, opset, shape.len()))
        {
            return Ok(top_k.prepare(Arc::clone(&self.backend)));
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
        if node.is_default_domain()
            && node.op_type == "RMSNormalization"
            && let Some(spec) = shapes
                .first()
                .and_then(|shape| layer_normalization::Spec::rms(node, opset, shape.len()))
        {
            return Ok(spec.prepare(Arc::clone(&self.backend)));
        }
        if let Some(normalization) = region::Normalization::new(node, opset, shapes) {
            return normalization.compile(&self.backend, shapes);
        }
        if node.is_default_domain() && node.op_type == "Clip" {
            let node = node.clone();
            let backend = Arc::clone(&self.backend);
            return Ok(runtime_geometry::prepare("Clip", move |shapes| {
                region::Clip::new(&node, opset, shapes)
                    .ok_or_else(|| {
                        EpError::KernelFailed(format!(
                            "ML Drift Clip cannot bind shapes {shapes:?}"
                        ))
                    })?
                    .compile(&backend)
            }));
        }
        if let Some(alpha) = elementwise::swish_alpha(node, opset) {
            return Ok(elementwise::prepare_swish(Arc::clone(&self.backend), alpha));
        }
        if let Some(activation) = region::Activation::new(node, opset, shapes) {
            return activation.compile(&self.backend, shapes);
        }
        if let Some(convolution) = region::Conv2d::new(node, opset, shapes) {
            return convolution.compile(&self.backend, shapes);
        }
        if let Some(convolution) = region::Conv3d::new(node, opset, shapes) {
            return convolution.compile(&self.backend, shapes);
        }
        if node.is_default_domain() && node.op_type == "Conv" {
            let backend = Arc::clone(&self.backend);
            let node = node.clone();
            return Ok(runtime_geometry::prepare("Conv", move |shapes| {
                if let Some(convolution) = region::Conv2d::new(&node, opset, shapes) {
                    return convolution.compile(&backend, shapes);
                }
                if let Some(convolution) = region::Conv3d::new(&node, opset, shapes) {
                    return convolution.compile(&backend, shapes);
                }
                Err(EpError::KernelFailed(format!(
                    "ML Drift Conv does not support concrete shapes {shapes:?} and attributes {:?}",
                    node.attributes
                )))
            }));
        }
        if let Some(permutation) = transpose::FlatTranspose::space_depth(node, opset, shapes) {
            return Ok(permutation.prepare(Arc::clone(&self.backend)));
        }
        if gather_elements::is_gather_elements(node, opset) {
            return gather_elements::prepare(node, shapes, Arc::clone(&self.backend));
        }
        if let Some(pool) = region::WindowPool::new(node, opset, shapes) {
            return pool.compile(&self.backend, shapes);
        }
        if node.is_default_domain() && node.op_type == "GatherND" {
            let node = node.clone();
            let backend = Arc::clone(&self.backend);
            return Ok(runtime_geometry::prepare("GatherND", move |shapes| {
                GatherNd::new(&node, opset, shapes)
                    .ok_or_else(|| {
                        EpError::KernelFailed(format!(
                            "ML Drift GatherND cannot bind shapes {shapes:?}"
                        ))
                    })?
                    .compile(&backend, shapes)
            }));
        }
        if node.op_type == "Split" {
            let spec = nxrt_ir::split::Split::parse(node, opset)
                .map_err(|reason| EpError::KernelFailed(reason.into()))?;
            return region::SplitKernel::prepare(Arc::clone(&self.backend), spec, shapes);
        }
        if let Some(crop) = region::CenterCropPad::parse(node, opset, shapes) {
            return Ok(crop.prepare(Arc::clone(&self.backend)));
        }
        if node.op_type == "Pad" {
            let spec = nxrt_ir::pad::Parameters::parse(node, opset)
                .map_err(|reason| EpError::KernelFailed(reason.into()))?;
            let backend = Arc::clone(&self.backend);
            return Ok(runtime_geometry::prepare("Pad", move |shapes| {
                region::PadKernel::prepare(Arc::clone(&backend), spec.clone(), shapes)
            }));
        }
        if let Some(transposed) = region::Deconvolution::new(node, shapes) {
            return transposed.compile(&self.backend, shapes);
        }
        if !shapes.iter().flatten().any(|&extent| extent == 0)
            && let Some(shape) = GatherShape::parse(node, opset, shapes)
        {
            // A small integer vector (such as Shape output) already lives in
            // host memory. Copying at most 64 words there avoids a synchronous
            // device round trip for a metadata-sized operation.
            let host_lookup = matches!(shapes[0].as_slice(), [0..=64]) && shape.indices <= 64;
            return Ok(Box::new(GatherKernel {
                backend: Arc::clone(&self.backend),
                compiled: Mutex::new(None),
                shape,
                input_shapes: shapes.to_vec(),
                immutable_table: false,
                host_lookup,
            }));
        }
        if node.is_default_domain() && node.op_type == "Gather" {
            let node = node.clone();
            let backend = Arc::clone(&self.backend);
            return Ok(runtime_geometry::prepare("Gather", move |shapes| {
                let shape = GatherShape::parse(&node, opset, shapes).ok_or_else(|| {
                    EpError::KernelFailed(format!("ML Drift Gather cannot bind shapes {shapes:?}"))
                })?;
                Ok(Box::new(GatherKernel {
                    backend: Arc::clone(&backend),
                    compiled: Mutex::new(None),
                    shape,
                    input_shapes: shapes.to_vec(),
                    immutable_table: false,
                    host_lookup: false,
                }))
            }));
        }
        let lowering = opcode(node, opset).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "ML Drift cannot compile {} at opset {opset}",
                node.op_type
            ))
        })?;
        if matches!(lowering, Lowering::Concat) {
            return concat::prepare(node, Arc::clone(&self.backend));
        }
        if node.is_default_domain() && node.op_type == "Transpose" {
            let backend = Arc::clone(&self.backend);
            let node = node.clone();
            return Ok(runtime_geometry::prepare("Transpose", move |shapes| {
                let transpose =
                    transpose::FlatTranspose::parse(&node, opset, shapes).ok_or_else(|| {
                        EpError::KernelFailed(format!(
                            "ML Drift Transpose cannot bind permutation to shapes {shapes:?}"
                        ))
                    })?;
                Ok(transpose.prepare(Arc::clone(&backend)))
            }));
        }
        if matches!(lowering, Lowering::Layout(LayoutOp::Softmax)) {
            return Ok(elementwise::prepare_softmax(Arc::clone(&self.backend)));
        }
        if let Lowering::Layout(op) = lowering {
            let shape = layout_shape(op, node, opset, shapes).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "ML Drift cannot lower {} with these attributes and input shapes {shapes:?}",
                    node.op_type
                ))
            })?;
            use region::builder::LayoutPrimitive;
            let primitive = match shape.native_op {
                LayoutOp::Transpose => LayoutPrimitive::Transpose(shape.permutation),
                LayoutOp::Softmax => LayoutPrimitive::Softmax,
                LayoutOp::Mean => LayoutPrimitive::ChannelMean,
                LayoutOp::Shrink => {
                    LayoutPrimitive::Shrink(shrink::Threshold::from_geometry(shape.permutation))
                }
                op => LayoutPrimitive::Axis(op, shape.permutation),
            };
            let handle =
                region::builder::layout(&self.backend.builder_api, shape.input, primitive)?;
            return Ok(Box::new(DriftKernel {
                handle,
                output_shapes: vec![Some(shape.output)],
                input_shapes: shapes.to_vec(),
            }));
        }
        let Lowering::Elementwise { code, inputs } = lowering else {
            if let [left, right] = shapes
                && (left.contains(&0) || right.contains(&0))
            {
                return Ok(Box::new(DynamicMatMul {
                    backend: Arc::clone(&self.backend),
                    compiled: std::sync::Mutex::new(None),
                }));
            }
            return Ok(Box::new(compile_matmul(&self.backend, shapes)?));
        };
        if shapes.iter().flatten().any(|&extent| extent == 0) {
            return Ok(elementwise::prepare(
                Arc::clone(&self.backend),
                node.op_type.clone(),
                code,
                inputs,
            ));
        }
        Ok(Box::new(elementwise::compile(
            &self.backend,
            &node.op_type,
            code,
            inputs,
            shapes,
        )?))
    }

    fn allocate(&self, size: usize, alignment: usize) -> Result<DeviceBuffer> {
        // SAFETY: Both Drift instances and the row leaf share this backing.
        // Raw handles return to it with their original allocation layout.
        unsafe {
            nxrt_ep_api::host_buffer::allocate(
                self.host_backing.as_ref(),
                self.device_id(),
                size,
                alignment,
            )
        }
    }
    fn deallocate(&self, buffer: DeviceBuffer) -> Result<()> {
        if buffer.is_bound() && buffer.device() != self.device_id() {
            return Err(EpError::KernelFailed(format!(
                "cannot release bound {:?} storage through the Drift Host allocator; return it to its owning provider",
                buffer.device()
            )));
        }
        let buffer = match buffer.into_bound_ownership() {
            Ok(ownership) => return nxrt_ep_api::host_buffer::release_bound(ownership),
            Err(buffer) => buffer,
        };
        // SAFETY: the Host leaf shares the allocating context, and Drift
        // completes execution synchronously before a buffer is retired.
        unsafe {
            nxrt_ep_api::host_buffer::release_raw(&self.host_backing, self.device_id(), buffer)
        }
    }
    fn copy(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<()> {
        // SAFETY: Drift's public buffers are Host storage and its kernels
        // complete before returning. Device-private buffers do not enter here.
        unsafe { dst.copy_from_host_buffer(self.device_id(), src, size) }
    }
    fn copy_async(&self, src: &DeviceBuffer, dst: &mut DeviceBuffer, size: usize) -> Result<Fence> {
        self.copy(src, dst, size)?;
        Ok(Fence::default())
    }
    fn sync(&self) -> Result<()> {
        Ok(())
    }
}

struct DeviceGraph {
    handle: drift::HostExecutable,
    backend: Arc<Backend>,
}

// SAFETY: backend runs serialize and retain neither input nor output pointers.
unsafe impl Send for DeviceGraph {}
// SAFETY: shared references access the graph only through that serialized API.
unsafe impl Sync for DeviceGraph {}

struct DriftKernel {
    handle: drift::HostExecutable,
    output_shapes: Vec<Option<Vec<usize>>>,
    input_shapes: Vec<Vec<usize>>,
}

// SAFETY: the backend contract serializes concurrent runs on the handle and
// all calls complete before returning. The executable retains its backend library.
unsafe impl Send for DriftKernel {}
// SAFETY: identical to Send, with no Rust mutable state behind shared references.
unsafe impl Sync for DriftKernel {}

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
        let status = unsafe { self.handle.run(&source, &destination, &mut error) };
        if status != 0 {
            return Err(diagnostic("execute", &error));
        }
        Ok(())
    }
}

use nxrt_ep_plugin::nxrt_ort_sys as ort;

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
    nxrt_ir::onnax::classify_verified_serialized_function(declaration)
}

/// Unified versioned nxrt extension discovery table layered on top of ORT's EP ABI.
///
/// # Safety
/// `out` must point to a writable [`nxrt_ep_api::abi::extensions::NxrtEpExtensionsV1`]
/// whose leading `(struct_size, version)` header is initialized; when `error_buf`
/// is non-null, it must be writable for `error_capacity` bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nxrt_ep_query_extensions_v1(
    out: *mut nxrt_ep_api::abi::extensions::NxrtEpExtensionsV1,
    error_buf: *mut c_char,
    error_capacity: usize,
) -> i32 {
    use nxrt_ep_api::abi::extensions::{
        CAP_RETAIN_MODEL_FUNCTION_V1, CAP_SHARED_TENSOR_ALLOCATOR_V1, NxrtEpExtensionsV1,
        respond_extensions_v1,
    };
    let table = NxrtEpExtensionsV1 {
        capabilities: CAP_RETAIN_MODEL_FUNCTION_V1 | CAP_SHARED_TENSOR_ALLOCATOR_V1,
        retain_model_function: Some(nxrt_plugin_retain_model_function),
        get_shared_tensor_allocator: Some(shared_tensor::nxrt_get_shared_tensor_allocator),
        ..NxrtEpExtensionsV1::default()
    };
    // SAFETY: forwarded directly from caller contract.
    unsafe { respond_extensions_v1(out, error_buf, error_capacity, table) }
}

const _: nxrt_ep_api::abi::extensions::QueryEpExtensionsV1 = nxrt_ep_query_extensions_v1;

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
            DriftProvider::new(
                backend,
                Some(Arc::new(nxrt_executor::NativeGraphCompiler::default())),
            )
            .map_err(|error| error.to_string())
        });
        match provider {
            Ok(provider) => unsafe {
                nxrt_ep_plugin::factory::create_ep_factories_for_shared_ep(
                    api_base,
                    factories,
                    capacity,
                    count,
                    "ml_drift",
                    Arc::new(std::sync::Mutex::new(Box::new(provider))),
                    Vec::new(),
                    nxrt_ep_plugin::device::DeviceSupport::cpu_only(),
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
    std::panic::catch_unwind(|| unsafe { nxrt_ep_plugin::factory::release_ep_factory(factory) })
        .unwrap_or_else(|_| {
            nxrt_ep_plugin::panic_to_fail_status("ML Drift factory release panicked")
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, NodeId, ValueId};

    #[test]
    fn drift_specialized_gguf_gate_rejects_non_fp32_half_matmul_activation_or_output() {
        let make_half = |output_dtype: Option<DataType>| {
            let mut node = Node::new(
                NodeId(0),
                nxrt_ir::packed_matmul::HALF_OP,
                vec![Some(ValueId(0)), Some(ValueId(1))],
                vec![ValueId(2)],
            );
            node.set_domain(nxrt_ir::RUNTIME_DOMAIN);
            node.version = Some(1);
            node.attributes
                .insert("shape".into(), Attribute::Ints(vec![16, 16]));
            node.attributes.insert(
                "weight_dtype".into(),
                Attribute::Int(i64::from(DataType::Float16.to_onnx())),
            );
            if let Some(out) = output_dtype {
                node.attributes.insert(
                    "output_dtype".into(),
                    Attribute::Int(i64::from(out.to_onnx())),
                );
            }
            node
        };

        // FP32 activation + FP32 output (omitted or explicit) -> accepted on Metal only.
        let fp32_default = make_half(None);
        assert!(accepts_specialized_gguf(
            true,
            &fp32_default,
            &[DataType::Float32, DataType::Float16]
        ));
        assert!(!accepts_specialized_gguf(
            false,
            &fp32_default,
            &[DataType::Float32, DataType::Float16]
        ));

        // Non-FP32 activation dtype -> rejected so portable ONNX lowering runs.
        assert!(!accepts_specialized_gguf(
            true,
            &fp32_default,
            &[DataType::Float16, DataType::Float16]
        ));
        assert!(!accepts_specialized_gguf(
            true,
            &fp32_default,
            &[DataType::BFloat16, DataType::Float16]
        ));

        // Non-FP32 output dtype -> rejected even when activation is FP32.
        let fp16_out = make_half(Some(DataType::Float16));
        assert!(!accepts_specialized_gguf(
            true,
            &fp16_out,
            &[DataType::Float32, DataType::Float16]
        ));
        let bf16_out = make_half(Some(DataType::BFloat16));
        assert!(!accepts_specialized_gguf(
            true,
            &bf16_out,
            &[DataType::Float32, DataType::Float16]
        ));
    }

    #[cfg(target_os = "macos")]
    #[test]
    #[ignore = "requires a built Drift Metal backend and a Metal device"]
    fn mapped_input_rebinds_after_its_file_owner_drops() {
        use nxrt_ir::WeightRef;
        use nxrt_loader::WeightStore;

        let path = PathBuf::from(std::env::var_os(BACKEND_PATH).expect("select the Metal backend"));
        let backend = Arc::new(Backend::load(&path).unwrap());
        assert!(backend.supports_mapped_run());
        let words = 16_384;
        let bytes = words * size_of::<u32>();
        let mut error = [0; 1024];
        let handle = region::builder::copy_words(&backend.builder_api, words as i32).unwrap();
        let graph = DeviceGraph { backend, handle };
        let directory = tempfile::tempdir().unwrap();
        let mut output = vec![0_u32; words];
        let ordinary = vec![0x1234_abcd_u32; words];
        for fill in [7_u8, 129] {
            let file = directory.path().join(format!("weights-{fill}.bin"));
            let offset = 32;
            std::fs::write(&file, vec![fill; 2 * bytes]).unwrap();
            let mut store = WeightStore::new();
            store.map_external(&file).unwrap();
            let weight = WeightRef::External {
                path: file,
                offset,
                length: bytes,
                dtype: DataType::Uint8,
                dims: vec![bytes],
            };
            let (id, _, _) = store.external_mmap_provenance(&weight).unwrap();
            let backing = store.mmap_full_bytes(id).unwrap();
            let mapping = InputMapping {
                input_index: 0,
                base: backing.as_ptr().cast(),
                bytes: backing.len(),
            };
            let input = [backing[offset..offset + bytes].as_ptr().cast()];
            let destination = [output.as_mut_ptr().cast()];
            // SAFETY: the live file map and output cover the complete compiled port.
            let status = unsafe {
                graph
                    .handle
                    .run_mapped(&input, &destination, &mapping, &mut error)
            };
            assert_eq!(status, 0, "{}", diagnostic("bind mapped input", &error));
            assert!(
                output
                    .iter()
                    .all(|&word| word == u32::from_ne_bytes([fill; 4]))
            );
            drop(store);

            // SAFETY: these ordinary buffers cover the compiled ports. The
            // previously borrowed file range has already been unmapped.
            let status = unsafe {
                graph
                    .handle
                    .run(&[ordinary.as_ptr().cast()], &destination, &mut error)
            };
            assert_eq!(status, 0, "{}", diagnostic("rebind ordinary input", &error));
            assert_eq!(output, ordinary);
        }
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
    fn lowering_requires_the_matching_standard_schema() {
        let mut node = Node::new(
            NodeId(0),
            "Add",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2)],
        );
        assert_eq!(opcode(&node, 7).and_then(Lowering::code), Some(0));
        assert!(opcode(&node, 6).is_none());
        node.set_domain("private");
        assert!(opcode(&node, 18).is_none());
        node.set_domain("");
        node.op_type = "Mul".into();
        assert_eq!(opcode(&node, 18).and_then(Lowering::code), Some(1));
        node.attributes
            .insert("legacy_axis".into(), Attribute::Int(0));
        assert!(opcode(&node, 18).is_none());
    }
}
