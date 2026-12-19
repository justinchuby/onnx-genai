//! Attribute-driven f32/f16/bf16 activation kernels (CUDA Wave 4).

use std::ffi::c_void;
use std::sync::Arc;

use super::elementwise::{FloatMathSource, launch_float_math};
use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::{CaptureSupport, EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ir::standard_math::Math;
use nxrt_ir::{DataType, Node};

use crate::error::{driver_err, not_implemented};
use crate::runtime::{CudaRuntime, cuptr};

const BLOCK: u32 = 256;
const MODULE: &str = "wave4_activations_float_v5";

const SRC: &str = concat!(
    include_str!("exp_cr.cuh"),
    r#"
#if __has_include(<cuda_fp16.h>) && __has_include(<cuda_bf16.h>)
#define NXRT_HAS_CUDA_HALF_HEADERS 1
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#endif
template <typename T> __device__ float load_float(T value);
template <> __device__ float load_float<float>(float value) { return value; }
#ifdef NXRT_HAS_CUDA_HALF_HEADERS
template <> __device__ float load_float<__half>(__half value) { return __half2float(value); }
template <> __device__ float load_float<__nv_bfloat16>(__nv_bfloat16 value) { return __bfloat162float(value); }
#endif
template <typename T> __device__ T store_float(float value);
template <> __device__ float store_float<float>(float value) { return value; }
#ifdef NXRT_HAS_CUDA_HALF_HEADERS
template <> __device__ __half store_float<__half>(float value) { return __float2half_rn(value); }
template <> __device__ __nv_bfloat16 store_float<__nv_bfloat16>(float value) { return __float2bfloat16_rn(value); }
#endif

__device__ float op_leaky_relu(float v, float alpha, float unused) { return v >= 0.0f ? v : alpha * v; }
__device__ float op_elu(float v, float alpha, float unused) { return v >= 0.0f ? v : alpha * expm1f(v); }
__device__ float op_hard_sigmoid(float v, float alpha, float beta) {
    v = alpha * v + beta;
    return isnan(v) ? v : (v < 0.0f ? 0.0f : (v > 1.0f ? 1.0f : v));
}
__device__ float op_clip(float v, float min_value, float max_value) {
    return isnan(v) ? v : fminf(fmaxf(v, min_value), max_value);
}
__device__ float op_softsign(float v, float unused0, float unused1) { return v / (1.0f + fabsf(v)); }
__device__ float op_selu(float v, float alpha, float gamma) {
    return gamma * (v >= 0.0f ? v : alpha * expm1f(v));
}
__device__ float op_thresholded_relu(float v, float alpha, float unused) { return v > alpha ? v : 0.0f; }
// Celu(x) = max(0,x) + min(0, alpha*(exp(x/alpha)-1)).  NaN is propagated
// explicitly because CUDA's fmaxf/fminf (like Rust's f32::max/min) return the
// non-NaN operand when one argument is NaN, so both min/max terms would
// collapse to 0 and Celu(NaN) would come out 0.  The CPU scalar does the same
// isnan guard for the same reason.
__device__ float op_celu(float v, float alpha, float unused) {
    if (isnan(v)) return v;
    return fmaxf(v, 0.0f) + fminf(0.0f, alpha * (expf(v / alpha) - 1.0f));
}
__device__ float op_swish(float v, float alpha, float unused) {
    const float z = alpha * v;
    float s;
    if (z >= 0.0f) {
        s = 1.0f / (1.0f + nxrt_exp_cr(-z));
    } else {
        const float e = nxrt_exp_cr(z);
        s = e / (1.0f + e);
    }
    return v * s;
}

#define DEFINE_ACT(NAME, TYPE, SUFFIX) \
extern "C" __global__ void NAME##_##SUFFIX( \
    const TYPE* x, TYPE* y, const int n, const float p0, const float p1) { \
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) \
        y[i] = store_float<TYPE>(op_##NAME(load_float<TYPE>(x[i]), p0, p1)); \
}
#define DEFINE_FOR_TYPE(TYPE, SUFFIX) \
DEFINE_ACT(leaky_relu, TYPE, SUFFIX) \
DEFINE_ACT(elu, TYPE, SUFFIX) \
DEFINE_ACT(hard_sigmoid, TYPE, SUFFIX) \
DEFINE_ACT(clip, TYPE, SUFFIX) \
DEFINE_ACT(softsign, TYPE, SUFFIX) \
DEFINE_ACT(selu, TYPE, SUFFIX) \
DEFINE_ACT(thresholded_relu, TYPE, SUFFIX) \
DEFINE_ACT(celu, TYPE, SUFFIX) \
DEFINE_ACT(swish, TYPE, SUFFIX)
DEFINE_FOR_TYPE(float, f32)
#ifdef NXRT_HAS_CUDA_HALF_HEADERS
DEFINE_FOR_TYPE(__half, f16)
DEFINE_FOR_TYPE(__nv_bfloat16, bf16)
#endif

// Celu-28 materializes each intermediate in the tensor dtype. For 16-bit
// types, compute in float and explicitly round each node's result.
template <typename T> __device__ float round_celu(float v) {
    return load_float<T>(store_float<T>(v));
}

#define DEFINE_CELU28(TYPE, SUFFIX) \
extern "C" __global__ void celu28_##SUFFIX( \
    const TYPE* x, TYPE* y, const int n, const float alpha, const float unused) { \
    const float a = round_celu<TYPE>(alpha); \
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) { \
        const float z = round_celu<TYPE>(__fdiv_rn(load_float<TYPE>(x[i]), a)); \
        const float elu = z < 0.0f ? round_celu<TYPE>(round_celu<TYPE>(expf(z)) - 1.0f) : z; \
        y[i] = store_float<TYPE>(a * elu); \
    } \
}
DEFINE_CELU28(float, f32)
#ifdef NXRT_HAS_CUDA_HALF_HEADERS
DEFINE_CELU28(__half, f16)
DEFINE_CELU28(__nv_bfloat16, bf16)
#endif

extern "C" __global__ void celu28_f64(
    const double* x, double* y, const int n, const float alpha, const float unused) {
    const double a = (double)alpha;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const double z = __ddiv_rn(x[i], a);
        const double elu = z < 0.0 ? exp(z) - 1.0 : z;
        y[i] = a * elu;
    }
}
"#
);

// Integer Clip (opset-11 min/max arrive as inputs). Kept in a separate module
// from the float activation kernels because the clamp is exact in the integer
// domain — routing int32/int64 through the float `op_clip` above would lose
// precision for magnitudes beyond 2^24.
const INT_MODULE: &str = "clip_integer_v1";
const INT_SRC: &str = r#"
extern "C" __global__ void clip_i32(
    const int* x, int* y, const int n, const long long lo, const long long hi) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        long long v = (long long)x[i];
        v = v < lo ? lo : (v > hi ? hi : v);
        y[i] = (int)v;
    }
}
extern "C" __global__ void clip_i64(
    const long long* x, long long* y, const int n, const long long lo, const long long hi) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        long long v = x[i];
        y[i] = v < lo ? lo : (v > hi ? hi : v);
    }
}
"#;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FloatDtype {
    F32,
    F16,
    Bf16,
    F64,
}

impl FloatDtype {
    fn from_onnx(op: &str, name: &str, dtype: DataType) -> Result<Self> {
        match dtype {
            DataType::Float32 => Ok(Self::F32),
            DataType::Float16 => Ok(Self::F16),
            DataType::BFloat16 => Ok(Self::Bf16),
            other => Err(not_implemented(format!(
                "{op} with {name} dtype {other:?} (supported: Float32, Float16, BFloat16)"
            ))),
        }
    }

    fn suffix(self) -> &'static str {
        match self {
            Self::F32 => "f32",
            Self::F16 => "f16",
            Self::Bf16 => "bf16",
            Self::F64 => "f64",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ActivationOp {
    LeakyRelu { alpha: f32 },
    Elu { alpha: f32 },
    HardSigmoid { alpha: f32, beta: f32 },
    Clip { min: f32, max: f32 },
    Softsign,
    Selu { alpha: f32, gamma: f32 },
    ThresholdedRelu { alpha: f32 },
    Celu { alpha: f32 },
    Celu28 { alpha: f32 },
    Swish { alpha: f32 },
}

impl ActivationOp {
    fn stem(self) -> &'static str {
        match self {
            Self::LeakyRelu { .. } => "leaky_relu",
            Self::Elu { .. } => "elu",
            Self::HardSigmoid { .. } => "hard_sigmoid",
            Self::Clip { .. } => "clip",
            Self::Softsign => "softsign",
            Self::Selu { .. } => "selu",
            Self::ThresholdedRelu { .. } => "thresholded_relu",
            Self::Celu { .. } => "celu",
            Self::Celu28 { .. } => "celu28",
            Self::Swish { .. } => "swish",
        }
    }

    fn entry(self, dtype: FloatDtype) -> String {
        format!("{}_{}", self.stem(), dtype.suffix())
    }

    fn name(self) -> &'static str {
        match self {
            Self::LeakyRelu { .. } => "LeakyRelu",
            Self::Elu { .. } => "Elu",
            Self::HardSigmoid { .. } => "HardSigmoid",
            Self::Clip { .. } => "Clip",
            Self::Softsign => "Softsign",
            Self::Selu { .. } => "Selu",
            Self::ThresholdedRelu { .. } => "ThresholdedRelu",
            Self::Celu { .. } | Self::Celu28 { .. } => "Celu",
            Self::Swish { .. } => "Swish",
        }
    }

    fn params(self) -> (f32, f32) {
        match self {
            Self::LeakyRelu { alpha }
            | Self::Elu { alpha }
            | Self::ThresholdedRelu { alpha }
            | Self::Celu { alpha }
            | Self::Celu28 { alpha }
            | Self::Swish { alpha } => (alpha, 0.0),
            Self::HardSigmoid { alpha, beta } => (alpha, beta),
            Self::Clip { min, max } => (min, max),
            Self::Softsign => (0.0, 0.0),
            Self::Selu { alpha, gamma } => (alpha, gamma),
        }
    }
}

pub struct ActivationFactory {
    pub name: &'static str,
    pub runtime: Arc<CudaRuntime>,
}

pub struct Celu28Factory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for Celu28Factory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let alpha = match node.attr("alpha") {
            None => 1.0,
            Some(attr) => attr.as_float().ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep Celu-28: 'alpha' must be an ONNX FLOAT attribute".into(),
                )
            })?,
        };
        Ok(Box::new(ActivationKernel::new(
            ActivationOp::Celu28 { alpha },
            self.runtime.clone(),
        )))
    }
}

impl KernelFactory for ActivationFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let op = activation_from_node(self.name, node)?;
        Ok(Box::new(ActivationKernel::new(op, self.runtime.clone())))
    }
}

fn activation_from_node(name: &str, node: &Node) -> Result<ActivationOp> {
    Ok(match name {
        "LeakyRelu" => ActivationOp::LeakyRelu {
            alpha: node
                .attr("alpha")
                .and_then(|a| a.as_float())
                .unwrap_or(0.01),
        },
        "Elu" => ActivationOp::Elu {
            alpha: node.attr("alpha").and_then(|a| a.as_float()).unwrap_or(1.0),
        },
        "HardSigmoid" => ActivationOp::HardSigmoid {
            alpha: node.attr("alpha").and_then(|a| a.as_float()).unwrap_or(0.2),
            beta: node.attr("beta").and_then(|a| a.as_float()).unwrap_or(0.5),
        },
        "Clip" => ActivationOp::Clip {
            min: node
                .attr("min")
                .and_then(|a| a.as_float())
                .unwrap_or(f32::MIN),
            max: node
                .attr("max")
                .and_then(|a| a.as_float())
                .unwrap_or(f32::MAX),
        },
        "Softsign" => ActivationOp::Softsign,
        "Selu" => ActivationOp::Selu {
            alpha: node
                .attr("alpha")
                .and_then(|a| a.as_float())
                .unwrap_or(1.67326),
            gamma: node
                .attr("gamma")
                .and_then(|a| a.as_float())
                .unwrap_or(1.0507),
        },
        "ThresholdedRelu" => ActivationOp::ThresholdedRelu {
            alpha: node.attr("alpha").and_then(|a| a.as_float()).unwrap_or(1.0),
        },
        "Celu" => ActivationOp::Celu {
            alpha: node.attr("alpha").and_then(|a| a.as_float()).unwrap_or(1.0),
        },
        "Swish" => ActivationOp::Swish {
            alpha: node.attr("alpha").and_then(|a| a.as_float()).unwrap_or(1.0),
        },
        other => {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep: unknown activation factory {other}"
            )));
        }
    })
}

#[derive(Debug)]
struct ActivationKernel {
    op: ActivationOp,
    runtime: Arc<CudaRuntime>,
    clip: ClipBounds,
}

/// Clip's optional `min`/`max` inputs (slots 1 and 2). Graph-constant bounds
/// are decoded once from their immutable host bytes, so a warmed Clip launches
/// without a host readback and can be recorded into a CUDA graph.
#[derive(Debug, Default)]
struct ClipBounds {
    prepared: [Option<ClipBound>; 2],
    warmed: std::sync::atomic::AtomicBool,
    dynamic: std::sync::atomic::AtomicBool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum ClipBound {
    Float(f32),
    Int(i64),
}

impl ClipBound {
    fn decode(name: &str, input: &nxrt_ep_api::KernelConstantInput<'_>) -> Result<Self> {
        let elements: usize = input.shape.iter().product();
        let width = input.dtype.byte_size();
        if elements != 1 || input.bytes.len() != width {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Clip: constant {name} must hold one {:?} value, got shape {:?} with {} bytes",
                input.dtype,
                input.shape,
                input.bytes.len()
            )));
        }
        let b = input.bytes;
        Ok(match input.dtype {
            DataType::Float32 => Self::Float(f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            DataType::Float16 => {
                Self::Float(half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            }
            DataType::BFloat16 => {
                Self::Float(half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            }
            DataType::Int32 => Self::Int(i32::from_le_bytes([b[0], b[1], b[2], b[3]]) as i64),
            DataType::Int64 => Self::Int(i64::from_le_bytes(b.try_into().expect("8 bytes"))),
            other => {
                return Err(not_implemented(format!(
                    "Clip with a constant {name} of dtype {other:?} (expected a float or int32/int64 scalar)"
                )));
            }
        })
    }
}

impl ActivationKernel {
    fn new(op: ActivationOp, runtime: Arc<CudaRuntime>) -> Self {
        Self {
            op,
            runtime,
            clip: ClipBounds::default(),
        }
    }

    /// The bound in `slot` (1 = min, 2 = max): the prepared graph constant, or
    /// a host readback of a runtime value, which never runs during capture.
    fn clip_bound(
        &self,
        slot: usize,
        read: impl FnOnce() -> Result<ClipBound>,
    ) -> Result<ClipBound> {
        if let Some(bound) = self.clip.prepared[slot - 1] {
            return Ok(bound);
        }
        if self.runtime.is_capturing()? {
            return Err(EpError::KernelFailed(
                "cuda_ep Clip: a non-constant min/max must be read back to the host, which CUDA graph capture forbids; abort the capture and run this Clip eagerly".into(),
            ));
        }
        self.clip
            .dynamic
            .store(true, std::sync::atomic::Ordering::Relaxed);
        read()
    }

    fn read_scalar(&self, name: &str, input: &TensorView) -> Result<f32> {
        FloatDtype::from_onnx(self.op.name(), name, input.dtype)?;
        require_contiguous(self.op.name(), name, input.is_contiguous())?;
        if input.numel() != 1 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Clip: {name} must contain one floating-point value, got {}",
                input.numel()
            )));
        }
        let mut bytes = [0u8; 4];
        let width = input.dtype.byte_size();
        // SAFETY: dtype and numel checks prove the allocation covers one element.
        unsafe {
            self.runtime.dtoh(
                &mut bytes[..width],
                cuptr(input.data_ptr::<u8>() as *const c_void),
            )?
        };
        Ok(match input.dtype {
            DataType::Float32 => f32::from_ne_bytes(bytes),
            DataType::Float16 => {
                half::f16::from_bits(u16::from_ne_bytes([bytes[0], bytes[1]])).to_f32()
            }
            DataType::BFloat16 => {
                half::bf16::from_bits(u16::from_ne_bytes([bytes[0], bytes[1]])).to_f32()
            }
            _ => unreachable!("validated floating dtype"),
        })
    }

    /// Read a single Int32/Int64 clip bound scalar back to the host as i64.
    fn read_int_scalar(&self, name: &str, input: &TensorView) -> Result<i64> {
        require_contiguous("Clip", name, input.is_contiguous())?;
        if input.numel() != 1 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Clip: {name} must contain one integer value, got {}",
                input.numel()
            )));
        }
        let mut bytes = [0u8; 8];
        let width = input.dtype.byte_size();
        // SAFETY: dtype and numel checks prove the allocation covers one element.
        unsafe {
            self.runtime.dtoh(
                &mut bytes[..width],
                cuptr(input.data_ptr::<u8>() as *const c_void),
            )?
        };
        Ok(match input.dtype {
            DataType::Int32 => i32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as i64,
            DataType::Int64 => i64::from_ne_bytes(bytes),
            other => {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep Clip: {name} dtype {other:?} is not an integer"
                )));
            }
        })
    }

    /// Exact integer clamp for Int32/Int64 Clip (opset-11 min/max inputs).
    fn run_int_clip(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let x = &inputs[0];
        if outputs[0].dtype != x.dtype {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Clip: output dtype {:?} must equal input dtype {:?}",
                outputs[0].dtype, x.dtype
            )));
        }
        require_contiguous("Clip", "input", x.is_contiguous())?;
        require_contiguous("Clip", "output", outputs[0].is_contiguous())?;
        if outputs[0].shape != x.shape {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Clip: output shape {:?} must equal input shape {:?}",
                outputs[0].shape, x.shape
            )));
        }

        let (mut lo, mut hi) = (i64::MIN, i64::MAX);
        if let Some(min) = inputs.get(1).filter(|input| !input.is_absent()) {
            if min.dtype != x.dtype {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep Clip: min dtype {:?} must equal input dtype {:?}",
                    min.dtype, x.dtype
                )));
            }
            lo = match self
                .clip_bound(1, || self.read_int_scalar("min", min).map(ClipBound::Int))?
            {
                ClipBound::Int(value) => value,
                ClipBound::Float(_) => unreachable!("integer Clip caches integer bounds"),
            };
        }
        if let Some(max) = inputs.get(2).filter(|input| !input.is_absent()) {
            if max.dtype != x.dtype {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep Clip: max dtype {:?} must equal input dtype {:?}",
                    max.dtype, x.dtype
                )));
            }
            hi = match self
                .clip_bound(2, || self.read_int_scalar("max", max).map(ClipBound::Int))?
            {
                ClipBound::Int(value) => value,
                ClipBound::Float(_) => unreachable!("integer Clip caches integer bounds"),
            };
        }
        if lo > hi {
            return Err(EpError::KernelFailed(
                "cuda_ep Clip: min must not exceed max".into(),
            ));
        }

        let n = x.numel();
        let n_i = i32::try_from(n)
            .map_err(|_| EpError::KernelFailed(format!("cuda_ep Clip: {n} elements exceed i32")))?;
        let x_ptr = cuptr(x.data_ptr::<u8>() as *const c_void);
        let y_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        let entry = match x.dtype {
            DataType::Int32 => "clip_i32",
            DataType::Int64 => "clip_i64",
            _ => unreachable!("run_int_clip only reached for integer dtypes"),
        };
        let func = self.runtime.nvrtc_function(INT_MODULE, INT_SRC, entry)?;
        let cfg = LaunchConfig {
            grid_dim: (grid_for(n), 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        crate::trace::record_kernel_metrics(inputs, outputs, || n as u64);
        let mut builder = self.runtime.stream().launch_builder(&func);
        builder.arg(&x_ptr).arg(&y_ptr).arg(&n_i).arg(&lo).arg(&hi);
        // SAFETY: clip_i32/clip_i64 share the (x, y, n, lo, hi) signature; x/y
        // cover n contiguous elements of the validated integer dtype.
        unsafe { builder.launch(cfg) }.map_err(|e| driver_err(&format!("launch {entry}"), e))?;
        if self.runtime.is_capturing()? {
            return Ok(());
        }
        self.runtime.synchronize()
    }

    fn run(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let op = self.op.name();
        let valid_arity = if matches!(self.op, ActivationOp::Clip { .. }) {
            (1..=3).contains(&inputs.len())
        } else {
            inputs.len() == 1
        };
        if !valid_arity || outputs.len() != 1 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: expected {} input(s) and 1 output, got {} and {}",
                if op == "Clip" { "1-3" } else { "1" },
                inputs.len(),
                outputs.len()
            )));
        }

        // Integer Clip runs an exact integer clamp; every other activation (and
        // float Clip) uses the float kernels below.
        if matches!(self.op, ActivationOp::Clip { .. })
            && matches!(inputs[0].dtype, DataType::Int32 | DataType::Int64)
        {
            return self.run_int_clip(inputs, outputs);
        }

        let x = &inputs[0];
        let dtype = match (self.op, x.dtype) {
            (ActivationOp::Celu28 { .. }, DataType::Float64) => FloatDtype::F64,
            _ => FloatDtype::from_onnx(op, "input", x.dtype)?,
        };
        if matches!(dtype, FloatDtype::F16 | FloatDtype::Bf16) {
            self.runtime.require_nvrtc_half_headers(op)?;
        }
        if outputs[0].dtype != x.dtype {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: output dtype {:?} must equal input dtype {:?}",
                outputs[0].dtype, x.dtype
            )));
        }
        require_contiguous(op, "input", x.is_contiguous())?;
        require_contiguous(op, "output", outputs[0].is_contiguous())?;
        if outputs[0].shape != x.shape {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: output shape {:?} must equal input shape {:?}",
                outputs[0].shape, x.shape
            )));
        }

        let (mut p0, mut p1) = self.op.params();
        if matches!(self.op, ActivationOp::Clip { .. }) {
            // Optional inputs retain their positional slots, so max may be
            // present at index 2 while the min placeholder at index 1 is absent.
            if let Some(min) = inputs.get(1).filter(|input| !input.is_absent()) {
                if min.dtype != x.dtype {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep Clip: min dtype {:?} must equal input dtype {:?}",
                        min.dtype, x.dtype
                    )));
                }
                p0 = match self
                    .clip_bound(1, || self.read_scalar("min", min).map(ClipBound::Float))?
                {
                    ClipBound::Float(value) => value,
                    ClipBound::Int(_) => unreachable!("float Clip caches float bounds"),
                };
            }
            if let Some(max) = inputs.get(2).filter(|input| !input.is_absent()) {
                if max.dtype != x.dtype {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep Clip: max dtype {:?} must equal input dtype {:?}",
                        max.dtype, x.dtype
                    )));
                }
                p1 = match self
                    .clip_bound(2, || self.read_scalar("max", max).map(ClipBound::Float))?
                {
                    ClipBound::Float(value) => value,
                    ClipBound::Int(_) => unreachable!("float Clip caches float bounds"),
                };
            }
            if p0 > p1 {
                return Err(EpError::KernelFailed(
                    "cuda_ep Clip: min must not exceed max".into(),
                ));
            }
        }

        let n = x.numel();
        let n_i = i32::try_from(n)
            .map_err(|_| EpError::KernelFailed(format!("cuda_ep {op}: {n} elements exceed i32")))?;
        let x_ptr = cuptr(x.data_ptr::<u8>() as *const c_void);
        let y_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        let entry = self.op.entry(dtype);
        let func = self.runtime.nvrtc_function(MODULE, SRC, &entry)?;
        let cfg = LaunchConfig {
            grid_dim: (grid_for(n), 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            let per_element = match self.op {
                ActivationOp::LeakyRelu { .. }
                | ActivationOp::Clip { .. }
                | ActivationOp::ThresholdedRelu { .. } => 1,
                ActivationOp::HardSigmoid { .. } | ActivationOp::Softsign => 3,
                ActivationOp::Elu { .. } | ActivationOp::Selu { .. } => 4,
                // Celu: div + exp + sub + mul + max + min + add ≈ 5 flops
                ActivationOp::Celu { .. }
                | ActivationOp::Celu28 { .. }
                | ActivationOp::Swish { .. } => 5,
            };
            (n as u64).saturating_mul(per_element)
        });
        let mut builder = self.runtime.stream().launch_builder(&func);
        builder.arg(&x_ptr).arg(&y_ptr).arg(&n_i).arg(&p0).arg(&p1);
        // SAFETY: every entry in SRC has the same (x, y, n, p0, p1) signature;
        // x/y cover n contiguous elements of the validated dtype.
        unsafe { builder.launch(cfg) }.map_err(|e| driver_err(&format!("launch {entry}"), e))?;
        if self.runtime.is_capturing()? {
            return Ok(());
        }
        self.runtime.synchronize()
    }
}

impl Kernel for ActivationKernel {
    fn prepare_constant_inputs(
        &mut self,
        constants: &[Option<nxrt_ep_api::KernelConstantInput<'_>>],
        _: &dyn nxrt_ep_api::ExecutionProvider,
    ) -> Result<()> {
        if matches!(self.op, ActivationOp::Clip { .. }) {
            for (slot, name) in [(1, "min"), (2, "max")] {
                self.clip.prepared[slot - 1] = constants
                    .get(slot)
                    .and_then(Option::as_ref)
                    .map(|input| ClipBound::decode(name, input))
                    .transpose()?;
            }
        }
        Ok(())
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs)?;
        if matches!(self.op, ActivationOp::Clip { .. }) {
            self.clip
                .warmed
                .store(true, std::sync::atomic::Ordering::Relaxed);
        }
        Ok(())
    }

    fn supports_strided_input(&self, _idx: usize) -> bool {
        false
    }

    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        use std::sync::atomic::Ordering::Relaxed;
        if !matches!(self.op, ActivationOp::Clip { .. }) {
            return nxrt_ep_api::CaptureSupport::Supported;
        }
        if self.clip.dynamic.load(Relaxed) {
            nxrt_ep_api::CaptureSupport::unsupported(
                "Clip reads non-constant min/max scalars back to the host before launch",
            )
        } else if !self.clip.warmed.load(Relaxed) {
            nxrt_ep_api::CaptureSupport::unsupported(
                "Clip reads its constant min/max scalars in an eager warmup before capture",
            )
        } else {
            nxrt_ep_api::CaptureSupport::Supported
        }
    }
}

fn grid_for(n: usize) -> u32 {
    const MAX_BLOCKS: usize = 65_535;
    n.div_ceil(BLOCK as usize).clamp(1, MAX_BLOCKS) as u32
}

fn require_contiguous(op: &str, name: &str, contiguous: bool) -> Result<()> {
    if !contiguous {
        return Err(not_implemented(format!(
            "{op} with a non-contiguous (strided) {name}; materialise it before the op"
        )));
    }
    Ok(())
}

const GATED_ACTIVATIONS_SOURCE: &str = concat!(
    include_str!("float_math_prelude.cuh"),
    include_str!("gated_activations.cu")
);

pub(super) struct GatedActivationFactory(pub Arc<CudaRuntime>);

impl KernelFactory for GatedActivationFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(GatedActivationKernel {
            op: Math::from_node(node).map_err(EpError::KernelFailed)?,
            runtime: Arc::clone(&self.0),
        }))
    }
}

struct GatedActivationKernel {
    op: Math,
    runtime: Arc<CudaRuntime>,
}

impl Kernel for GatedActivationKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let (stem, alpha) = match self.op {
            Math::SwiGlu { alpha } => ("swiglu", alpha),
            Math::GeGlu { tanh: false } => ("geglu", 0.),
            Math::GeGlu { tanh: true } => ("geglu_tanh", 0.),
            _ => unreachable!("operator registered to its family"),
        };
        launch_float_math(
            &self.runtime,
            self.op,
            FloatMathSource {
                module: "gated_activations",
                source: GATED_ACTIVATIONS_SOURCE,
                stem,
                alpha,
            },
            inputs,
            outputs,
        )
    }

    fn capture_support(&self) -> CaptureSupport {
        CaptureSupport::Supported
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ir::{Attribute, NodeId};

    fn node(op: &str) -> Node {
        Node::new(NodeId(0), op, vec![], vec![])
    }

    /// Graph-constant Clip bounds come from their prepared host bytes, so a
    /// warmed Clip runs without readbacks and admits CUDA-graph capture; a
    /// runtime bound keeps the per-call readback and declines capture.
    #[test]
    fn constant_clip_bounds_are_read_once_and_admit_capture() {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut};
        use nxrt_ir::DeviceId;
        let Some((provider, runtime)) = crate::test_support::maybe_native_runtime() else {
            eprintln!("skipping Clip capture test: CUDA runtime unavailable");
            return;
        };
        let alloc = |values: &[f32]| {
            let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_ne_bytes()).collect();
            let ptr = runtime.alloc_raw(bytes.len()).unwrap();
            // SAFETY: the fresh allocation covers `bytes`.
            unsafe { runtime.htod(&bytes, ptr).unwrap() };
            ptr
        };
        let x = alloc(&[-3.0, -0.5, 0.25, 2.0]);
        let (lo, hi) = (alloc(&[-1.0]), alloc(&[1.0]));
        let y = runtime.alloc_raw(16).unwrap();
        let device = DeviceId::cuda(0);
        let view = |ptr: u64, shape: &'static [usize], strides: &'static [i64]| {
            TensorView::new(
                DevicePtr(ptr as usize as *const c_void),
                DataType::Float32,
                shape,
                strides,
                device,
            )
        };
        let run = |kernel: &ActivationKernel| {
            let inputs = [view(x, &[4], &[1]), view(lo, &[], &[]), view(hi, &[], &[])];
            let mut outputs = [TensorMut::new(
                DevicePtrMut(y as usize as *mut c_void),
                DataType::Float32,
                &[4],
                &[1],
                device,
            )];
            kernel.execute(&inputs, &mut outputs).unwrap();
            let mut bytes = [0u8; 16];
            // SAFETY: `y` holds four f32 outputs.
            unsafe { runtime.dtoh(&mut bytes, y).unwrap() };
            bytes
                .chunks_exact(4)
                .map(|c| f32::from_ne_bytes(c.try_into().unwrap()))
                .collect::<Vec<_>>()
        };
        let clip = || {
            ActivationKernel::new(
                ActivationOp::Clip {
                    min: f32::MIN,
                    max: f32::MAX,
                },
                runtime.clone(),
            )
        };

        fn scalar(bytes: &[u8]) -> nxrt_ep_api::KernelConstantInput<'_> {
            nxrt_ep_api::KernelConstantInput {
                dtype: DataType::Float32,
                shape: &[],
                bytes,
                immutable_owner: None,
            }
        }
        let (min_bytes, max_bytes) = ((-1.0f32).to_le_bytes(), 1.0f32.to_le_bytes());
        let mut constant = clip();
        constant
            .prepare_constant_inputs(
                &[None, Some(scalar(&min_bytes)), Some(scalar(&max_bytes))],
                &provider,
            )
            .unwrap();
        assert!(!constant.capture_support().is_supported());
        assert_eq!(run(&constant), [-1.0, -0.5, 0.25, 1.0]);
        assert!(constant.capture_support().is_supported());
        let readbacks = runtime.forced_synchronization_count();
        assert_eq!(run(&constant), [-1.0, -0.5, 0.25, 1.0]);
        // Only the test's own output readback synchronizes: the prepared
        // bounds are never read from the device.
        assert_eq!(runtime.forced_synchronization_count(), readbacks + 1);

        let dynamic = clip();
        assert_eq!(run(&dynamic), [-1.0, -0.5, 0.25, 1.0]);
        assert!(!dynamic.capture_support().is_supported());

        // SAFETY: the allocations are live and unused from here on.
        unsafe {
            for ptr in [x, lo, hi, y] {
                runtime.free_raw(ptr).unwrap();
            }
        }
    }

    #[test]
    fn entries_are_present_in_nvrtc_source() {
        for op in [
            ActivationOp::LeakyRelu { alpha: 0.01 },
            ActivationOp::Elu { alpha: 1.0 },
            ActivationOp::HardSigmoid {
                alpha: 0.2,
                beta: 0.5,
            },
            ActivationOp::Clip {
                min: f32::MIN,
                max: f32::MAX,
            },
            ActivationOp::Softsign,
            ActivationOp::Selu {
                alpha: 1.67326,
                gamma: 1.0507,
            },
            ActivationOp::ThresholdedRelu { alpha: 1.0 },
            ActivationOp::Celu { alpha: 1.0 },
            ActivationOp::Swish { alpha: 1.0 },
        ] {
            assert!(
                SRC.contains(&format!("DEFINE_ACT({},", op.stem())),
                "missing {}",
                op.stem()
            );
        }
    }

    #[test]
    fn defaults_and_attributes_match_cpu_references() {
        assert_eq!(
            activation_from_node("LeakyRelu", &node("LeakyRelu")).unwrap(),
            ActivationOp::LeakyRelu { alpha: 0.01 }
        );
        assert_eq!(
            activation_from_node("Elu", &node("Elu")).unwrap(),
            ActivationOp::Elu { alpha: 1.0 }
        );
        assert_eq!(
            activation_from_node("HardSigmoid", &node("HardSigmoid")).unwrap(),
            ActivationOp::HardSigmoid {
                alpha: 0.2,
                beta: 0.5
            }
        );
        assert_eq!(
            activation_from_node("Clip", &node("Clip")).unwrap(),
            ActivationOp::Clip {
                min: f32::MIN,
                max: f32::MAX
            }
        );
        assert_eq!(
            activation_from_node("Selu", &node("Selu")).unwrap(),
            ActivationOp::Selu {
                alpha: 1.67326,
                gamma: 1.0507
            }
        );
        let mut leaky = node("LeakyRelu");
        leaky
            .attributes
            .insert("alpha".into(), Attribute::Float(0.25));
        assert_eq!(
            activation_from_node("LeakyRelu", &leaky).unwrap(),
            ActivationOp::LeakyRelu { alpha: 0.25 }
        );

        let mut elu = node("Elu");
        elu.attributes
            .insert("alpha".into(), Attribute::Float(0.75));
        assert_eq!(
            activation_from_node("Elu", &elu).unwrap(),
            ActivationOp::Elu { alpha: 0.75 }
        );

        let mut hard = node("HardSigmoid");
        hard.attributes
            .insert("alpha".into(), Attribute::Float(0.3));
        hard.attributes.insert("beta".into(), Attribute::Float(0.4));
        assert_eq!(
            activation_from_node("HardSigmoid", &hard).unwrap(),
            ActivationOp::HardSigmoid {
                alpha: 0.3,
                beta: 0.4
            }
        );

        let mut clip = node("Clip");
        clip.attributes.insert("min".into(), Attribute::Float(-2.0));
        clip.attributes.insert("max".into(), Attribute::Float(3.0));
        assert_eq!(
            activation_from_node("Clip", &clip).unwrap(),
            ActivationOp::Clip {
                min: -2.0,
                max: 3.0
            }
        );

        let mut selu = node("Selu");
        selu.attributes
            .insert("alpha".into(), Attribute::Float(1.5));
        selu.attributes
            .insert("gamma".into(), Attribute::Float(1.1));
        assert_eq!(
            activation_from_node("Selu", &selu).unwrap(),
            ActivationOp::Selu {
                alpha: 1.5,
                gamma: 1.1
            }
        );

        assert_eq!(
            activation_from_node("ThresholdedRelu", &node("ThresholdedRelu")).unwrap(),
            ActivationOp::ThresholdedRelu { alpha: 1.0 }
        );
        let mut thresh = node("ThresholdedRelu");
        thresh
            .attributes
            .insert("alpha".into(), Attribute::Float(2.5));
        assert_eq!(
            activation_from_node("ThresholdedRelu", &thresh).unwrap(),
            ActivationOp::ThresholdedRelu { alpha: 2.5 }
        );

        assert_eq!(
            activation_from_node("Swish", &node("Swish")).unwrap(),
            ActivationOp::Swish { alpha: 1.0 }
        );
        let mut swish = node("Swish");
        swish
            .attributes
            .insert("alpha".into(), Attribute::Float(0.5));
        assert_eq!(
            activation_from_node("Swish", &swish).unwrap(),
            ActivationOp::Swish { alpha: 0.5 }
        );

        assert_eq!(
            activation_from_node("Celu", &node("Celu")).unwrap(),
            ActivationOp::Celu { alpha: 1.0 }
        );
        let mut celu = node("Celu");
        celu.attributes
            .insert("alpha".into(), Attribute::Float(2.0));
        assert_eq!(
            activation_from_node("Celu", &celu).unwrap(),
            ActivationOp::Celu { alpha: 2.0 }
        );
    }
}
