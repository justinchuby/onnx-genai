//! Fused **normalization** kernels on the GPU via runtime-compiled (NVRTC)
//! kernels: `LayerNormalization` (ai.onnx + `com.microsoft`),
//! `SkipLayerNormalization` and `SimplifiedLayerNormalization` /
//! `RMSNormalization` (`com.microsoft` / ai.onnx).
//!
//! ## Backend choice — custom fused NVRTC, and *why* (the "我们能优化的才自己写" case)
//!
//! A library path (cuDNN/cub reduction + several pointwise passes) reads the
//! activation from HBM multiple times. The **fused** kernel does the mean/variance
//! reduction, the normalize, and the affine (`γ·x̂ + β`) in **one** pass over a
//! single HBM read — the classic normalization fusion win, and PyTorch's own
//! `LayerNorm` CUDA kernel is fused for exactly this reason.
//! `SkipLayerNormalization` folds the residual add (`input + skip + bias`) into
//! the same kernel, saving an entire tensor round-trip. `RMSNormalization` drops
//! the mean subtraction (root-mean-square scale only) — the LLaMA-family norm.
//!
//! Numerics mirror `crates/nxrt-ep-cpu/src/kernels/layernorm.rs`:
//!
//! ```text
//! LayerNorm: y = (x - mean) / sqrt(var + eps) · scale + bias
//! RMSNorm:   y = x / sqrt(mean(x²) + eps) · scale
//! ```
//!
//! with `mean`/`var` the **population** statistics (divide by N) over the
//! normalized axes `[axis..]` (LayerNorm) or the last dimension (Skip/RMS).
//!
//! ## Limits (actionable errors, never panics — RULES.md #1)
//!
//! * activation dtype other than f32/f16/bf16 → deferred (names the dtype + op).
//! * `axis`/last-dim size 0, or a `scale`/`bias`/`gamma`/`beta` length that does
//!   not match the normalized size → rejected, naming the offending length.
//! * non-contiguous (strided) operands → "materialise first" error.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use cudarc::driver::sys::CUdeviceptr;
use cudarc::driver::{LaunchConfig, PushKernelArg};

use nxrt_ep_api::{
    DeviceGraphResource, DevicePtr, EpError, Kernel, KernelFactory, OutputMetadata, Result,
    TensorMetadata, TensorMut, TensorView, WorkspaceLayout, WorkspaceLifetime,
    WorkspacePreparation, WorkspaceRequirement, WorkspaceView,
};
use nxrt_ir::{DataType, Node};

use crate::device_metadata::{DeviceMetadataCache, publish_metadata_candidate};
use crate::error::{driver_err, not_implemented};
use crate::runtime::{CudaRuntime, cuptr, raw_ptr};

use super::softmax::resolve_axis;

/// NVRTC source for the fused f32 `LayerNormalization`. One block per group
/// (`group = prod(shape[..axis])`); the block reduces the mean then the variance
/// over `norm_size = prod(shape[axis..])` in shared memory, then writes the
/// normalized+affine output in a third pass. Optional `mean`/`inv_std` outputs
/// are written when the pointers are non-null.
const LAYERNORM_SRC: &str = r#"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float load_layernorm_param(
    const void* values, const int is_half, const int index) {
    return is_half
        ? __half2float(((const __half*)values)[index])
        : ((const float*)values)[index];
}

extern "C" __global__ void layernorm_f32(
    const float* x,
    const float* scale,
    const float* bias,        // null when absent
    float*       y,
    float*       mean_out,    // null when not requested
    float*       invstd_out,  // null when not requested
    const int    num_groups,
    const int    norm_size,
    const int    has_bias,
    const float  epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;

    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    // Pass 1: mean.
    float s = 0.0f;
    for (int j = tid; j < norm_size; j += nt) s += x[base + j];
    red[tid] = s;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float mean = red[0] / (float)norm_size;
    __syncthreads();

    // Pass 2: population variance.
    float v = 0.0f;
    for (int j = tid; j < norm_size; j += nt) {
        const float d = x[base + j] - mean;
        v += d * d;
    }
    red[tid] = v;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float var = red[0] / (float)norm_size;
    const float inv_std = 1.0f / sqrtf(var + epsilon);

    if (tid == 0) {
        if (mean_out)   mean_out[g]   = mean;
        if (invstd_out) invstd_out[g] = inv_std;
    }

    // Pass 3: normalize + affine.
    for (int j = tid; j < norm_size; j += nt) {
        const float xhat = (x[base + j] - mean) * inv_std;
        float o = xhat * scale[j];
        if (has_bias) o += bias[j];
        y[base + j] = o;
    }
}

extern "C" __global__ void layernorm_f16(
    const __half* x,
    const void*   scale,
    const void*   bias,
    __half*       y,
    float*        mean_out,
    float*        invstd_out,
    const int     num_groups,
    const int     norm_size,
    const int     scale_is_half,
    const int     bias_is_half,
    const int     has_bias,
    const float   epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;

    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int nt = blockDim.x;

    float s = 0.0f;
    for (int j = tid; j < norm_size; j += nt)
        s += __half2float(x[base + j]);
    red[tid] = s;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float mean = red[0] / (float)norm_size;
    __syncthreads();

    float v = 0.0f;
    for (int j = tid; j < norm_size; j += nt) {
        const float d = __half2float(x[base + j]) - mean;
        v += d * d;
    }
    red[tid] = v;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float inv_std =
        1.0f / sqrtf(red[0] / (float)norm_size + epsilon);
    if (tid == 0) {
        if (mean_out) mean_out[g] = mean;
        if (invstd_out) invstd_out[g] = inv_std;
    }

    for (int j = tid; j < norm_size; j += nt) {
        const float xhat = (__half2float(x[base + j]) - mean) * inv_std;
        float o = xhat * load_layernorm_param(scale, scale_is_half, j);
        if (has_bias)
            o += load_layernorm_param(bias, bias_is_half, j);
        y[base + j] = __float2half_rn(o);
    }
}

__device__ __forceinline__ float load_layernorm_bf16_param(
    const void* values, const int is_bf16, const int index) {
    return is_bf16
        ? __bfloat162float(((const __nv_bfloat16*)values)[index])
        : ((const float*)values)[index];
}

extern "C" __global__ void layernorm_bf16(
    const __nv_bfloat16* x,
    const void*          scale,
    const void*          bias,
    __nv_bfloat16*       y,
    float*               mean_out,
    float*               invstd_out,
    const int            num_groups,
    const int            norm_size,
    const int            scale_is_bf16,
    const int            bias_is_bf16,
    const int            has_bias,
    const float          epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;

    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int nt = blockDim.x;

    float s = 0.0f;
    for (int j = tid; j < norm_size; j += nt)
        s += __bfloat162float(x[base + j]);
    red[tid] = s;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float mean = red[0] / (float)norm_size;
    __syncthreads();

    float v = 0.0f;
    for (int j = tid; j < norm_size; j += nt) {
        const float d = __bfloat162float(x[base + j]) - mean;
        v += d * d;
    }
    red[tid] = v;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float inv_std =
        1.0f / sqrtf(red[0] / (float)norm_size + epsilon);
    if (tid == 0) {
        if (mean_out) mean_out[g] = mean;
        if (invstd_out) invstd_out[g] = inv_std;
    }

    for (int j = tid; j < norm_size; j += nt) {
        const float xhat = (__bfloat162float(x[base + j]) - mean) * inv_std;
        float o = xhat * load_layernorm_bf16_param(scale, scale_is_bf16, j);
        if (has_bias)
            o += load_layernorm_bf16_param(bias, bias_is_bf16, j);
        y[base + j] = __float2bfloat16_rn(o);
    }
}
"#;

/// NVRTC source for the fused f32 `RMSNormalization` /
/// `SimplifiedLayerNormalization`: no mean subtraction, scale by the inverse
/// root-mean-square.
const RMSNORM_SRC: &str = r#"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float load_rmsnorm_scale(
    const void* values, const int is_half, const int index) {
    return is_half
        ? __half2float(((const __half*)values)[index])
        : ((const float*)values)[index];
}

template <bool Residual>
__device__ __forceinline__ void rmsnorm_f32_body(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    float*       __restrict__ y,
    float*       __restrict__ invstd_out,  // null when not requested
    const float* __restrict__ skip,
    float*       __restrict__ sum_out,
    float*       red,
    const int    num_groups,
    const int    norm_size,
    const float  epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;
    float* __restrict__ y_row = y + base;
    float* sum_row = Residual ? sum_out + base : nullptr;
    const float* x_row = Residual ? sum_row : x + base;

    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    const bool vec4_ok = ((norm_size & 3) == 0)
        && ((((unsigned long long)x_row) & 15ull) == 0ull)
        && ((((unsigned long long)scale) & 15ull) == 0ull)
        && ((((unsigned long long)y_row) & 15ull) == 0ull);

    float ss = 0.0f;
    if (vec4_ok) {
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x_row);
        const int vec_n = norm_size >> 2;
        for (int j = tid; j < vec_n; j += nt) {
            float4 v;
            if (Residual) {
                const int c = j * 4;
                v = make_float4(
                    __fadd_rn(x[base+c], skip[base+c]),
                    __fadd_rn(x[base+c+1], skip[base+c+1]),
                    __fadd_rn(x[base+c+2], skip[base+c+2]),
                    __fadd_rn(x[base+c+3], skip[base+c+3]));
                reinterpret_cast<float4*>(sum_row)[j] = v;
            } else {
                v = x4[j];
            }
            ss = __fadd_rn(ss, __fmul_rn(v.x, v.x));
            ss = __fadd_rn(ss, __fmul_rn(v.y, v.y));
            ss = __fadd_rn(ss, __fmul_rn(v.z, v.z));
            ss = __fadd_rn(ss, __fmul_rn(v.w, v.w));
        }
    } else {
        for (int j = tid; j < norm_size; j += nt) {
            float xv;
            if (Residual) {
                xv = __fadd_rn(x[base+j], skip[base+j]);
                sum_row[j] = xv;
            } else {
                xv = x_row[j];
            }
            ss = __fadd_rn(ss, __fmul_rn(xv, xv));
        }
    }

    red[tid] = ss;
    __syncthreads();
    for (int offset = nt >> 1; offset >= 32; offset >>= 1) {
        if (tid < offset) red[tid] = __fadd_rn(red[tid], red[tid + offset]);
        __syncthreads();
    }
    if (tid < 32) {
        float v = (tid < nt) ? red[tid] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, o));
        }
        if (tid == 0) red[0] = v;
    }
    __syncthreads();

    const float ms = red[0] / (float)norm_size;
    const float inv_std = rsqrtf(ms + epsilon);
    if (tid == 0 && invstd_out) invstd_out[g] = inv_std;

    if (vec4_ok) {
        const float4* __restrict__ x4 = reinterpret_cast<const float4*>(x_row);
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(scale);
        float4* __restrict__ y4 = reinterpret_cast<float4*>(y_row);
        const int vec_n = norm_size >> 2;
        for (int j = tid; j < vec_n; j += nt) {
            const float4 xv = x4[j];
            const float4 sv = s4[j];
            y4[j] = make_float4(
                xv.x * inv_std * sv.x,
                xv.y * inv_std * sv.y,
                xv.z * inv_std * sv.z,
                xv.w * inv_std * sv.w);
        }
    } else {
        for (int j = tid; j < norm_size; j += nt) {
            y_row[j] = x_row[j] * inv_std * scale[j];
        }
    }
}

extern "C" __global__ void rmsnorm_f32(
    const float* __restrict__ x, const float* __restrict__ scale,
    float* __restrict__ y, float* __restrict__ invstd_out,
    int num_groups, int norm_size, float epsilon) {
    extern __shared__ float red[];
    rmsnorm_f32_body<false>(x, scale, y, invstd_out, nullptr, nullptr, red, num_groups, norm_size, epsilon);
}

extern "C" __global__ __launch_bounds__(1024) void residual_rmsnorm_f32_exact(
    const float* x, const float* skip, const float* scale, float* y, float* sum,
    int num_groups, int norm_size, float epsilon) {
    extern __shared__ float red[];
    rmsnorm_f32_body<true>(x, scale, y, nullptr, skip, sum, red, num_groups, norm_size, epsilon);
}

// Strict left-to-right serial f32 RMSNorm kept for ONNX_GENAI_CUDA_DISABLE_NORM_CAST_FOLD=1
// parity debugging/rollback (matches the original unfused cast->f32-norm->cast rounding).
extern "C" __global__ void rmsnorm_f32_strict(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    float*       __restrict__ y,
    float*       __restrict__ invstd_out,  // null when not requested
    const int    num_groups,
    const int    norm_size,
    const float  epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;

    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    if (tid == 0) {
        float ss = 0.0f;
        for (int j = 0; j < norm_size; ++j) {
            const float xv = x[base + j];
            ss = __fadd_rn(ss, __fmul_rn(xv, xv));
        }
        red[0] = ss;
    }
    __syncthreads();

    const float ms = red[0] / (float)norm_size;
    const float inv_std = 1.0f / sqrtf(ms + epsilon);
    if (tid == 0 && invstd_out) invstd_out[g] = inv_std;

    for (int j = tid; j < norm_size; j += nt) {
        y[base + j] = x[base + j] * inv_std * scale[j];
    }
}

extern "C" __global__ void rmsnorm_f16(
    const __half* x,
    const void*   scale,
    __half*       y,
    float*        invstd_out,
    const int     num_groups,
    const int     norm_size,
    const int     scale_is_half,
    const float   epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;

    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int nt = blockDim.x;

    float ss = 0.0f;
    for (int j = tid; j < norm_size; j += nt) {
        const float xv = __half2float(x[base + j]);
        ss += xv * xv;
    }
    red[tid] = ss;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float inv_std =
        1.0f / sqrtf(red[0] / (float)norm_size + epsilon);
    if (tid == 0 && invstd_out) invstd_out[g] = inv_std;

    for (int j = tid; j < norm_size; j += nt) {
        const float o = __half2float(x[base + j]) * inv_std
            * load_rmsnorm_scale(scale, scale_is_half, j);
        y[base + j] = __float2half_rn(o);
    }
}

__device__ __forceinline__ float load_rmsnorm_bf16_scale(
    const void* values, const int is_bf16, const int index) {
    return is_bf16
        ? __bfloat162float(((const __nv_bfloat16*)values)[index])
        : ((const float*)values)[index];
}

extern "C" __global__ void rmsnorm_bf16(
    const __nv_bfloat16* x,
    const void*          scale,
    __nv_bfloat16*       y,
    float*               invstd_out,
    const int            num_groups,
    const int            norm_size,
    const int            scale_is_bf16,
    const float          epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;

    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int nt = blockDim.x;

    // Parallel f32 tree reduction of the mean-square. The bf16 activations
    // upcast to f32 losslessly, then accumulate in f32 (matmul-free: just x*x),
    // so precision is full-f32 throughout; only the *summation order* differs
    // from the serial `rmsnorm_f32` reference (tree vs strict left-to-right).
    // A pairwise tree is at least as accurate as sequential accumulation (lower
    // error growth, O(log n) vs O(n)), and a per-element f64 oracle confirms the
    // tree result is within a couple of ulp of the f64 ground-truth RMS. Because
    // decode feeds an accuracy-level-4 int4 MatMulNBits (quantized activations),
    // a sub-ulp normalization difference can still flip a downstream int8
    // rounding boundary, so greedy token ids stay byte-exact for the first ~38
    // steps then exhibit expected sub-ulp greedy sensitivity. The strict
    // CPU-order serial path remains available via
    // ONNX_GENAI_CUDA_DISABLE_NORM_CAST_FOLD=1 (routes back to rmsnorm_f32).
    float ss = 0.0f;
    for (int j = tid; j < norm_size; j += nt) {
        const float xv = __bfloat162float(x[base + j]);
        ss += xv * xv;
    }
    red[tid] = ss;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float inv_std =
        1.0f / sqrtf(red[0] / (float)norm_size + epsilon);
    if (tid == 0 && invstd_out) invstd_out[g] = inv_std;

    for (int j = tid; j < norm_size; j += nt) {
        const float o = __bfloat162float(x[base + j]) * inv_std
            * load_rmsnorm_bf16_scale(scale, scale_is_bf16, j);
        y[base + j] = __float2bfloat16_rn(o);
    }
}

__device__ __forceinline__ float load_rmsnorm_value(
    const void* values, const int dtype, const size_t index) {
    if (dtype == 1) return __half2float(((const __half*)values)[index]);
    if (dtype == 2) return __bfloat162float(((const __nv_bfloat16*)values)[index]);
    return ((const float*)values)[index];
}

__device__ __forceinline__ float round_rmsnorm_storage(
    const float value, const int dtype) {
    if (dtype == 1) return __half2float(__float2half_rn(value));
    if (dtype == 2) return __bfloat162float(__float2bfloat16_rn(value));
    return value;
}

__device__ __forceinline__ void store_rmsnorm_value(
    void* values, const int dtype, const size_t index, const float value) {
    if (dtype == 1) {
        ((__half*)values)[index] = __float2half_rn(value);
    } else if (dtype == 2) {
        ((__nv_bfloat16*)values)[index] = __float2bfloat16_rn(value);
    } else {
        ((float*)values)[index] = value;
    }
}

__device__ __forceinline__ float round_rmsnorm_stash(
    const float value, const int stash_type) {
    return stash_type == 10
        ? __half2float(__float2half_rn(value))
        : __bfloat162float(__float2bfloat16_rn(value));
}

extern "C" __global__ void rmsnorm_staged(
    const void*  x,
    const void*  scale,
    void*        y,
    const int    num_groups,
    const int    norm_size,
    const int    x_dtype,
    const int    scale_dtype,
    const int    stash_type,
    const float  epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    extern __shared__ unsigned char scratch[];

    if (tid == 0) {
        if (stash_type == 11) {
            double sum = 0.0;
            for (int j = 0; j < norm_size; ++j) {
                const double xu = (double)load_rmsnorm_value(x, x_dtype, base + j);
                sum += xu * xu;
            }
            ((double*)scratch)[0] =
                sqrt(sum / (double)norm_size + (double)epsilon);
        } else {
            float sum = 0.0f;
            for (int j = 0; j < norm_size; ++j) {
                const float xu = round_rmsnorm_stash(
                    load_rmsnorm_value(x, x_dtype, base + j), stash_type);
                const float square = round_rmsnorm_stash(xu * xu, stash_type);
                sum += square;
            }
            const float mean =
                round_rmsnorm_stash(sum / (float)norm_size, stash_type);
            const float eps = round_rmsnorm_stash(epsilon, stash_type);
            const float with_epsilon =
                round_rmsnorm_stash(mean + eps, stash_type);
            ((float*)scratch)[0] =
                round_rmsnorm_stash(sqrtf(with_epsilon), stash_type);
        }
    }
    __syncthreads();

    for (int j = tid; j < norm_size; j += nt) {
        const size_t index = base + j;
        float normalized;
        if (stash_type == 11) {
            const double xu = (double)load_rmsnorm_value(x, x_dtype, index);
            normalized = (float)(xu / ((double*)scratch)[0]);
        } else {
            const float xu = round_rmsnorm_stash(
                load_rmsnorm_value(x, x_dtype, index), stash_type);
            normalized = round_rmsnorm_stash(
                xu / ((float*)scratch)[0], stash_type);
        }
        const float normalized_t = round_rmsnorm_storage(normalized, x_dtype);
        const float output =
            normalized_t * load_rmsnorm_value(scale, scale_dtype, j);
        store_rmsnorm_value(y, x_dtype, index, output);
    }
}
"#;

/// NVRTC source for `com.microsoft::SkipSimplifiedLayerNormalization`.
/// The residual sum supports right-aligned NumPy broadcasting for `skip`.
const SKIP_RMSNORM_SRC: &str = r#"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float load_skip_val(
    const void* values, const int is_half, const int index) {
    return is_half
        ? __half2float(((const __half*)values)[index])
        : ((const float*)values)[index];
}

// Warp-shuffle tail of the launch-invariant `red[tid]` power-of-two tree.
//
// Precondition: `red[tid]` already holds this thread's fp32 partial and the
// caller has executed a `__syncthreads()`. `nt` is a power of two (the block
// size chosen by `reduction_launch_config`).
//
// The inter-warp offsets (>= 32) combine threads living in DIFFERENT warps, so
// they must stay in shared memory with a `__syncthreads()` barrier. Once the
// tree has collapsed to `offset == 32`, `red[0..31]` hold the 32 per-warp
// partial sums. The remaining offsets 16,8,4,2,1 pair lane `tid` with lane
// `tid+offset` ENTIRELY inside warp 0 — exactly the pairing and order that
// `__shfl_down_sync(0xffffffff, v, offset)` produces — so warp 0 finishes the
// reduction in registers, dropping 5 `__syncthreads` + 5 shared read/write
// rounds. The accumulation order (and `__fadd_rn` round-to-nearest fp32 add) is
// BIT-IDENTICAL to the full shared-memory tree; see the `warp_reduce` unit tests
// which assert byte-for-byte equality of the `y` output flag-off vs flag-on.
//
// After this returns, `red[0]` holds the total for every thread to read.
__device__ __forceinline__ float skip_rmsnorm_warp_tail(
    float* red, const int tid, const int nt) {
    for (int offset = nt >> 1; offset >= 32; offset >>= 1) {
        if (tid < offset) red[tid] = __fadd_rn(red[tid], red[tid + offset]);
        __syncthreads();
    }
    if (tid < 32) {
        float v = (tid < nt) ? red[tid] : 0.0f;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            v = __fadd_rn(v, __shfl_down_sync(0xffffffffu, v, o));
        }
        if (tid == 0) red[0] = v;
    }
    __syncthreads();
    return red[0];
}

template <bool DenseSkip, bool WarpTail>
__device__ __forceinline__ void skip_rmsnorm_f32_tpl(
    const float* input,
    const float* skip,
    const float* gamma,
    const float* bias,          // null when absent
    float*       y,
    float*       sum_out,       // null when not requested
    float*       mean_out,      // null when not requested (always zero)
    float*       invstd_out,    // null when not requested
    const unsigned long long* metadata,
    const int    rank,
    const int    num_groups,
    const int    norm_size,
    const int    has_bias,
    const float  epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;
    const unsigned long long* shape = metadata;
    const unsigned long long* skip_strides = metadata + rank;

    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    float sum_squares = 0.0f;
    for (int j = tid; j < norm_size; j += nt) {
        unsigned long long skip_index = (unsigned long long)base + j;
        if (!DenseSkip) {
            unsigned long long linear = skip_index;
            skip_index = 0;
            for (int d = rank - 1; d >= 0; --d) {
                const unsigned long long coord = linear % shape[d];
                linear /= shape[d];
                skip_index += coord * skip_strides[d];
            }
        }
        float sv = input[base + j] + skip[skip_index];
        if (has_bias) sv += bias[j];
        y[base + j] = sv;
        if (sum_out) sum_out[base + j] = sv;
        sum_squares = __fadd_rn(sum_squares, __fmul_rn(sv, sv));
    }

    // Fixed block tree: every thread owns the same strided subsequence, then
    // power-of-two offsets combine partials in a launch-invariant order. With
    // WarpTail, the intra-warp offsets (<= 16) finish via __shfl_down_sync in
    // registers — bit-identical pairing/order to the full shared tree.
    red[tid] = sum_squares;
    __syncthreads();
    float reduced;
    if (WarpTail) {
        reduced = skip_rmsnorm_warp_tail(red, tid, nt);
    } else {
        for (int offset = nt >> 1; offset > 0; offset >>= 1) {
            if (tid < offset) {
                red[tid] = __fadd_rn(red[tid], red[tid + offset]);
            }
            __syncthreads();
        }
        reduced = red[0];
    }
    const float inv_std = 1.0f / sqrtf(reduced / (float)norm_size + epsilon);
    if (tid == 0) {
        if (mean_out) mean_out[g] = 0.0f;
        if (invstd_out) invstd_out[g] = inv_std;
    }
    __syncthreads();
    for (int j = tid; j < norm_size; j += nt)
        y[base + j] = (y[base + j] * inv_std) * gamma[j];
}

extern "C" __global__ void skip_rmsnorm_f32_dense(
    const float* input,
    const float* skip,
    const float* gamma,
    const float* bias,
    float* y,
    float* sum_out,
    float* mean_out,
    float* invstd_out,
    const unsigned long long* metadata,
    const int rank,
    const int num_groups,
    const int norm_size,
    const int has_bias,
    const float epsilon)
{
    skip_rmsnorm_f32_tpl<true, false>(input, skip, gamma, bias, y, sum_out, mean_out,
        invstd_out, metadata, rank, num_groups, norm_size, has_bias, epsilon);
}

extern "C" __global__ void skip_rmsnorm_f32_dense_warp(
    const float* input,
    const float* skip,
    const float* gamma,
    const float* bias,
    float* y,
    float* sum_out,
    float* mean_out,
    float* invstd_out,
    const unsigned long long* metadata,
    const int rank,
    const int num_groups,
    const int norm_size,
    const int has_bias,
    const float epsilon)
{
    skip_rmsnorm_f32_tpl<true, true>(input, skip, gamma, bias, y, sum_out, mean_out,
        invstd_out, metadata, rank, num_groups, norm_size, has_bias, epsilon);
}

extern "C" __global__ void skip_rmsnorm_f32(
    const float* input,
    const float* skip,
    const float* gamma,
    const float* bias,
    float* y,
    float* sum_out,
    float* mean_out,
    float* invstd_out,
    const unsigned long long* metadata,
    const int rank,
    const int num_groups,
    const int norm_size,
    const int has_bias,
    const float epsilon)
{
    skip_rmsnorm_f32_tpl<false, false>(input, skip, gamma, bias, y, sum_out, mean_out,
        invstd_out, metadata, rank, num_groups, norm_size, has_bias, epsilon);
}

extern "C" __global__ void skip_rmsnorm_f32_warp(
    const float* input,
    const float* skip,
    const float* gamma,
    const float* bias,
    float* y,
    float* sum_out,
    float* mean_out,
    float* invstd_out,
    const unsigned long long* metadata,
    const int rank,
    const int num_groups,
    const int norm_size,
    const int has_bias,
    const float epsilon)
{
    skip_rmsnorm_f32_tpl<false, true>(input, skip, gamma, bias, y, sum_out, mean_out,
        invstd_out, metadata, rank, num_groups, norm_size, has_bias, epsilon);
}

// ── bf16 fused Add→RMSNorm, byte-exact with standalone `Add(bf16)` +
// `rmsnorm_bf16`. Two invariants make it byte-exact:
//   (1) the residual sum is rounded to bf16 BEFORE the RMS reduction — exactly
//       what the standalone bf16 `Add` op writes (`__float2bfloat16_rn(
//       f32(input) + f32(skip))`), so the value stored to `y`/`sum_out` (the
//       residual reused by the next layer) is bit-identical, and the fp32
//       mean-square accumulates over the SAME bf16-rounded operand rmsnorm_bf16
//       would read back from DRAM;
//   (2) the reduction is the identical fixed block tree rmsnorm_bf16 uses
//       (strided per-thread partials over `blockDim.x` threads, then power-of-two
//       shared-memory combine), launched with the same NORM_BLOCK config, so the
//       summation ORDER matches bit-for-bit.
// gamma is only a final multiplicand (never in the fp32 variance), so an fp32 or
// bf16 gamma are both loaded at full precision.
__device__ __forceinline__ float load_skip_bf16_param(
    const void* values, const int is_bf16, const int index) {
    return is_bf16
        ? __bfloat162float(((const __nv_bfloat16*)values)[index])
        : ((const float*)values)[index];
}

template <bool WarpTail>
__device__ __forceinline__ void skip_rmsnorm_bf16_tpl(
    const __nv_bfloat16* input,
    const __nv_bfloat16* skip,
    const void*          gamma,
    const void*          bias,       // null when absent
    __nv_bfloat16*       y,
    __nv_bfloat16*       sum_out,    // null when not requested
    void*                mean_out,   // null when not requested (always zero)
    void*                invstd_out, // null when not requested
    const unsigned long long* metadata,
    const int     rank,
    const int     num_groups,
    const int     norm_size,
    const int     has_bias,
    const int     dense_skip,
    const int     gamma_is_bf16,
    const int     bias_is_bf16,
    const int     stat_bf16_mask,
    const float   epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;
    const unsigned long long* shape = metadata;
    const unsigned long long* skip_strides = metadata + rank;

    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    // Pass 1: residual sum (rounded to bf16, stored) + fp32 mean-square over the
    // rounded value. `ss += xv*xv` / `red[tid] += red[tid+off]` match rmsnorm_bf16
    // exactly (both compile to fadd.rn/fmul.rn).
    float ss = 0.0f;
    for (int j = tid; j < norm_size; j += nt) {
        unsigned long long skip_index = (unsigned long long)base + j;
        if (!dense_skip) {
            unsigned long long linear = skip_index;
            skip_index = 0;
            for (int d = rank - 1; d >= 0; --d) {
                const unsigned long long coord = linear % shape[d];
                linear /= shape[d];
                skip_index += coord * skip_strides[d];
            }
        }
        float sv = __bfloat162float(input[base + j]) + __bfloat162float(skip[skip_index]);
        if (has_bias) sv += load_skip_bf16_param(bias, bias_is_bf16, j);
        const __nv_bfloat16 svb = __float2bfloat16_rn(sv);
        y[base + j] = svb;
        if (sum_out) sum_out[base + j] = svb;
        const float rounded = __bfloat162float(svb);
        ss += rounded * rounded;
    }
    red[tid] = ss;
    __syncthreads();
    float reduced;
    if (WarpTail) {
        reduced = skip_rmsnorm_warp_tail(red, tid, nt);
    } else {
        for (int off = nt >> 1; off > 0; off >>= 1) {
            if (tid < off) red[tid] += red[tid + off];
            __syncthreads();
        }
        reduced = red[0];
    }
    const float inv_std = 1.0f / sqrtf(reduced / (float)norm_size + epsilon);
    if (tid == 0) {
        if (mean_out) {
            if (stat_bf16_mask & 1) ((__nv_bfloat16*)mean_out)[g] = __float2bfloat16_rn(0.0f);
            else ((float*)mean_out)[g] = 0.0f;
        }
        if (invstd_out) {
            if (stat_bf16_mask & 2) ((__nv_bfloat16*)invstd_out)[g] = __float2bfloat16_rn(inv_std);
            else ((float*)invstd_out)[g] = inv_std;
        }
    }
    __syncthreads();

    // Pass 2: scale by inv_std · gamma, round to bf16 — identical to rmsnorm_bf16.
    for (int j = tid; j < norm_size; j += nt) {
        const float o = __bfloat162float(y[base + j]) * inv_std
            * load_skip_bf16_param(gamma, gamma_is_bf16, j);
        y[base + j] = __float2bfloat16_rn(o);
    }
}

extern "C" __global__ void skip_rmsnorm_bf16(
    const __nv_bfloat16* input,
    const __nv_bfloat16* skip,
    const void*          gamma,
    const void*          bias,       // null when absent
    __nv_bfloat16*       y,
    __nv_bfloat16*       sum_out,    // null when not requested
    void*                mean_out,   // null when not requested (always zero)
    void*                invstd_out, // null when not requested
    const unsigned long long* metadata,
    const int     rank,
    const int     num_groups,
    const int     norm_size,
    const int     has_bias,
    const int     dense_skip,
    const int     gamma_is_bf16,
    const int     bias_is_bf16,
    const int     stat_bf16_mask,
    const float   epsilon)
{
    skip_rmsnorm_bf16_tpl<false>(input, skip, gamma, bias, y, sum_out, mean_out,
        invstd_out, metadata, rank, num_groups, norm_size, has_bias, dense_skip,
        gamma_is_bf16, bias_is_bf16, stat_bf16_mask, epsilon);
}

extern "C" __global__ void skip_rmsnorm_bf16_warp(
    const __nv_bfloat16* input,
    const __nv_bfloat16* skip,
    const void*          gamma,
    const void*          bias,       // null when absent
    __nv_bfloat16*       y,
    __nv_bfloat16*       sum_out,    // null when not requested
    void*                mean_out,   // null when not requested (always zero)
    void*                invstd_out, // null when not requested
    const unsigned long long* metadata,
    const int     rank,
    const int     num_groups,
    const int     norm_size,
    const int     has_bias,
    const int     dense_skip,
    const int     gamma_is_bf16,
    const int     bias_is_bf16,
    const int     stat_bf16_mask,
    const float   epsilon)
{
    skip_rmsnorm_bf16_tpl<true>(input, skip, gamma, bias, y, sum_out, mean_out,
        invstd_out, metadata, rank, num_groups, norm_size, has_bias, dense_skip,
        gamma_is_bf16, bias_is_bf16, stat_bf16_mask, epsilon);
}

union SkipHalf4 {
    unsigned long long raw;
    __half2 pair[2];
};

// One warp covers aligned half4 chunks. The launch predicate guarantees that
// norm_size is divisible by 32 lanes * 4 halves, so every lane owns the same
// number of complete chunks and no tail handling is needed.
extern "C" __global__ void skip_rmsnorm_f16_warp_half4(
    const __half* input,
    const __half* skip,
    const void*   gamma,
    const void*   bias,
    __half*       y,
    __half*       sum_out,
    void*         mean_out,
    void*         invstd_out,
    const unsigned long long* metadata,
    const int     rank,
    const int     num_groups,
    const int     norm_size,
    const int     has_bias,
    const int     dense_skip,
    const int     gamma_is_half,
    const int     bias_is_half,
    const int     stat_is_half,
    const float   epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;
    const int lane = threadIdx.x;
    const int chunks_per_lane = norm_size / (32 * 4);
    const unsigned long long* input4 =
        (const unsigned long long*)(input + base);
    const unsigned long long* skip4 =
        (const unsigned long long*)(skip + base);
    const unsigned long long* gamma4 =
        (const unsigned long long*)gamma;
    unsigned long long* y4 = (unsigned long long*)(y + base);
    unsigned long long* sum4 =
        sum_out ? (unsigned long long*)(sum_out + base) : 0;
    float ss0 = 0.0f;
    float ss1 = 0.0f;
    float ss2 = 0.0f;
    float ss3 = 0.0f;

    for (int item = 0; item < chunks_per_lane; ++item) {
        const int chunk = lane + item * 32;
        SkipHalf4 input_v;
        SkipHalf4 skip_v;
        SkipHalf4 residual;
        input_v.raw = input4[chunk];
        skip_v.raw = skip4[chunk];
        residual.pair[0] = __hadd2(input_v.pair[0], skip_v.pair[0]);
        residual.pair[1] = __hadd2(input_v.pair[1], skip_v.pair[1]);
        y4[chunk] = residual.raw;
        if (sum4) sum4[chunk] = residual.raw;
        const float2 rounded0 = __half22float2(residual.pair[0]);
        const float2 rounded1 = __half22float2(residual.pair[1]);
        ss0 += rounded0.x * rounded0.x;
        ss1 += rounded0.y * rounded0.y;
        ss2 += rounded1.x * rounded1.x;
        ss3 += rounded1.y * rounded1.y;
    }

    float ss = (ss0 + ss1) + (ss2 + ss3);
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    float inv_std = 0.0f;
    if (lane == 0) {
        inv_std = 1.0f / sqrtf(ss / (float)norm_size + epsilon);
        if (mean_out) {
            if (stat_is_half) ((__half*)mean_out)[g] = __float2half_rn(0.0f);
            else ((float*)mean_out)[g] = 0.0f;
        }
        if (invstd_out) {
            if (stat_is_half) ((__half*)invstd_out)[g] = __float2half_rn(inv_std);
            else ((float*)invstd_out)[g] = inv_std;
        }
    }
    inv_std = __shfl_sync(0xffffffffu, inv_std, 0);

    const float* gamma_f = (const float*)gamma;
    for (int item = 0; item < chunks_per_lane; ++item) {
        const int chunk = lane + item * 32;
        SkipHalf4 residual;
        SkipHalf4 output;
        residual.raw = y4[chunk];
        const float2 value0 = __half22float2(residual.pair[0]);
        const float2 value1 = __half22float2(residual.pair[1]);
        // gamma is only ever a final multiplicand (never part of the fp32
        // variance accumulation), so an fp32 gamma is loaded at full precision
        // while an fp16 gamma keeps the wide half4 load. This lets decoders that
        // export gamma in fp32 (e.g. Phi) still take the vectorized warp path.
        float scale0x, scale0y, scale1x, scale1y;
        if (gamma_is_half) {
            SkipHalf4 scale;
            scale.raw = gamma4[chunk];
            const float2 scale0 = __half22float2(scale.pair[0]);
            const float2 scale1 = __half22float2(scale.pair[1]);
            scale0x = scale0.x;
            scale0y = scale0.y;
            scale1x = scale1.x;
            scale1y = scale1.y;
        } else {
            const int j = chunk << 2;
            scale0x = gamma_f[j];
            scale0y = gamma_f[j + 1];
            scale1x = gamma_f[j + 2];
            scale1y = gamma_f[j + 3];
        }
        output.pair[0] = __floats2half2_rn(
            value0.x * inv_std * scale0x,
            value0.y * inv_std * scale0y);
        output.pair[1] = __floats2half2_rn(
            value1.x * inv_std * scale1x,
            value1.y * inv_std * scale1y);
        y4[chunk] = output.raw;
    }
}

// Decode-shaped variant of `skip_rmsnorm_f16_warp_half4`. The warp path runs one
// 32-lane warp per row, which saturates the machine only when there are many
// rows (prefill). At decode there is a single row (num_groups == 1), so a lone
// warp leaves the GPU almost entirely idle (measured 1.56% achieved occupancy,
// Grid 1 x Block 32) and stalls ~92% of cycles on Long-Scoreboard global-load
// latency with too few resident warps to hide it. This variant spreads the same
// half4 chunks of one row across a full multi-warp block and reduces the
// sum-of-squares through the file's launch-invariant `red[tid]` block tree, so
// many warps are resident to hide the load latency. Same launch predicate as the
// warp path (norm_size % 128 == 0, dense skip, no bias). The residual (`y` /
// `sum_out`) is written per-chunk by exactly one thread with the identical
// __hadd2 rounding, so it is byte-identical to the warp path; only the fp32
// sum-of-squares reduction order differs, perturbing the shared 1/rms by ULPs.
template <bool WarpTail>
__device__ __forceinline__ void skip_rmsnorm_f16_block_half4_tpl(
    const __half* input,
    const __half* skip,
    const void*   gamma,
    const void*   bias,
    __half*       y,
    __half*       sum_out,
    void*         mean_out,
    void*         invstd_out,
    const unsigned long long* metadata,
    const int     rank,
    const int     num_groups,
    const int     norm_size,
    const int     has_bias,
    const int     dense_skip,
    const int     gamma_is_half,
    const int     bias_is_half,
    const int     stat_is_half,
    const float   epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;
    const int tid = threadIdx.x;
    const int nt = blockDim.x;
    const int chunks = norm_size >> 2;
    const unsigned long long* input4 =
        (const unsigned long long*)(input + base);
    const unsigned long long* skip4 =
        (const unsigned long long*)(skip + base);
    const unsigned long long* gamma4 =
        (const unsigned long long*)gamma;
    unsigned long long* y4 = (unsigned long long*)(y + base);
    unsigned long long* sum4 =
        sum_out ? (unsigned long long*)(sum_out + base) : 0;

    extern __shared__ float red[];
    float ss = 0.0f;
    for (int chunk = tid; chunk < chunks; chunk += nt) {
        SkipHalf4 input_v;
        SkipHalf4 skip_v;
        SkipHalf4 residual;
        input_v.raw = input4[chunk];
        skip_v.raw = skip4[chunk];
        residual.pair[0] = __hadd2(input_v.pair[0], skip_v.pair[0]);
        residual.pair[1] = __hadd2(input_v.pair[1], skip_v.pair[1]);
        y4[chunk] = residual.raw;
        if (sum4) sum4[chunk] = residual.raw;
        const float2 rounded0 = __half22float2(residual.pair[0]);
        const float2 rounded1 = __half22float2(residual.pair[1]);
        ss += rounded0.x * rounded0.x;
        ss += rounded0.y * rounded0.y;
        ss += rounded1.x * rounded1.x;
        ss += rounded1.y * rounded1.y;
    }

    red[tid] = ss;
    __syncthreads();
    float reduced;
    if (WarpTail) {
        reduced = skip_rmsnorm_warp_tail(red, tid, nt);
    } else {
        for (int offset = nt >> 1; offset > 0; offset >>= 1) {
            if (tid < offset) red[tid] += red[tid + offset];
            __syncthreads();
        }
        reduced = red[0];
    }
    const float inv_std = 1.0f / sqrtf(reduced / (float)norm_size + epsilon);
    if (tid == 0) {
        if (mean_out) {
            if (stat_is_half) ((__half*)mean_out)[g] = __float2half_rn(0.0f);
            else ((float*)mean_out)[g] = 0.0f;
        }
        if (invstd_out) {
            if (stat_is_half) ((__half*)invstd_out)[g] = __float2half_rn(inv_std);
            else ((float*)invstd_out)[g] = inv_std;
        }
    }

    const float* gamma_f = (const float*)gamma;
    for (int chunk = tid; chunk < chunks; chunk += nt) {
        SkipHalf4 residual;
        SkipHalf4 output;
        residual.raw = y4[chunk];
        const float2 value0 = __half22float2(residual.pair[0]);
        const float2 value1 = __half22float2(residual.pair[1]);
        float scale0x, scale0y, scale1x, scale1y;
        if (gamma_is_half) {
            SkipHalf4 scale;
            scale.raw = gamma4[chunk];
            const float2 scale0 = __half22float2(scale.pair[0]);
            const float2 scale1 = __half22float2(scale.pair[1]);
            scale0x = scale0.x;
            scale0y = scale0.y;
            scale1x = scale1.x;
            scale1y = scale1.y;
        } else {
            const int j = chunk << 2;
            scale0x = gamma_f[j];
            scale0y = gamma_f[j + 1];
            scale1x = gamma_f[j + 2];
            scale1y = gamma_f[j + 3];
        }
        output.pair[0] = __floats2half2_rn(
            value0.x * inv_std * scale0x,
            value0.y * inv_std * scale0y);
        output.pair[1] = __floats2half2_rn(
            value1.x * inv_std * scale1x,
            value1.y * inv_std * scale1y);
        y4[chunk] = output.raw;
    }
}

extern "C" __global__ void skip_rmsnorm_f16_block_half4(
    const __half* input,
    const __half* skip,
    const void*   gamma,
    const void*   bias,
    __half*       y,
    __half*       sum_out,
    void*         mean_out,
    void*         invstd_out,
    const unsigned long long* metadata,
    const int     rank,
    const int     num_groups,
    const int     norm_size,
    const int     has_bias,
    const int     dense_skip,
    const int     gamma_is_half,
    const int     bias_is_half,
    const int     stat_is_half,
    const float   epsilon)
{
    skip_rmsnorm_f16_block_half4_tpl<false>(input, skip, gamma, bias, y, sum_out,
        mean_out, invstd_out, metadata, rank, num_groups, norm_size, has_bias,
        dense_skip, gamma_is_half, bias_is_half, stat_is_half, epsilon);
}

extern "C" __global__ void skip_rmsnorm_f16_block_half4_warp(
    const __half* input,
    const __half* skip,
    const void*   gamma,
    const void*   bias,
    __half*       y,
    __half*       sum_out,
    void*         mean_out,
    void*         invstd_out,
    const unsigned long long* metadata,
    const int     rank,
    const int     num_groups,
    const int     norm_size,
    const int     has_bias,
    const int     dense_skip,
    const int     gamma_is_half,
    const int     bias_is_half,
    const int     stat_is_half,
    const float   epsilon)
{
    skip_rmsnorm_f16_block_half4_tpl<true>(input, skip, gamma, bias, y, sum_out,
        mean_out, invstd_out, metadata, rank, num_groups, norm_size, has_bias,
        dense_skip, gamma_is_half, bias_is_half, stat_is_half, epsilon);
}

extern "C" __global__ void skip_rmsnorm_f16(
    const __half* input,
    const __half* skip,
    const void*   gamma,
    const void*   bias,         // null when absent
    __half*       y,
    __half*       sum_out,      // null when not requested
    void*         mean_out,     // null when not requested (always zero)
    void*         invstd_out,   // null when not requested
    const unsigned long long* metadata,
    const int     rank,
    const int     num_groups,
    const int     norm_size,
    const int     has_bias,
    const int     dense_skip,
    const int     gamma_is_half,
    const int     bias_is_half,
    const int     stat_is_half,
    const float   epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;
    const unsigned long long* shape = metadata;
    const unsigned long long* skip_strides = metadata + rank;

    const int lane = threadIdx.x;

    // fp32 accumulate over the fp16-rounded residual so the RMS matches the
    // residual value stored into `sum_out` and reused by the next layer.
    float ss = 0.0f;
    const bool vectorized = dense_skip && ((base & 1) == 0);
    if (vectorized) {
        const int pairs = norm_size >> 1;
        const __half2* input2 = (const __half2*)(input + base);
        const __half2* skip2 = (const __half2*)(skip + base);
        __half2* y2 = (__half2*)(y + base);
        __half2* sum2 = sum_out ? (__half2*)(sum_out + base) : 0;
        for (int pair = lane; pair < pairs; pair += 32) {
            const float2 input_v = __half22float2(input2[pair]);
            const float2 skip_v = __half22float2(skip2[pair]);
            const int j = pair << 1;
            float sv0 = input_v.x + skip_v.x;
            float sv1 = input_v.y + skip_v.y;
            if (has_bias) {
                sv0 += load_skip_val(bias, bias_is_half, j);
                sv1 += load_skip_val(bias, bias_is_half, j + 1);
            }
            const __half svh0 = __float2half_rn(sv0);
            const __half svh1 = __float2half_rn(sv1);
            const __half2 svh = __halves2half2(svh0, svh1);
            y2[pair] = svh;
            if (sum2) sum2[pair] = svh;
            const float2 rounded = __half22float2(svh);
            ss += rounded.x * rounded.x;
            ss += rounded.y * rounded.y;
        }
        if ((norm_size & 1) && lane == 0) {
            const int j = norm_size - 1;
            float sv = __half2float(input[base + j]) + __half2float(skip[base + j]);
            if (has_bias) sv += load_skip_val(bias, bias_is_half, j);
            const __half svh = __float2half_rn(sv);
            y[base + j] = svh;
            if (sum_out) sum_out[base + j] = svh;
            const float rounded = __half2float(svh);
            ss += rounded * rounded;
        }
    } else {
        for (int j = lane; j < norm_size; j += 32) {
            unsigned long long linear = (unsigned long long)base + j;
            unsigned long long skip_index = 0;
            for (int d = rank - 1; d >= 0; --d) {
                const unsigned long long coord = linear % shape[d];
                linear /= shape[d];
                skip_index += coord * skip_strides[d];
            }
            float sv = __half2float(input[base + j]) + __half2float(skip[skip_index]);
            if (has_bias) sv += load_skip_val(bias, bias_is_half, j);
            const __half svh = __float2half_rn(sv);
            y[base + j] = svh;
            if (sum_out) sum_out[base + j] = svh;
            const float rounded = __half2float(svh);
            ss += rounded * rounded;
        }
    }
    __syncwarp();
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_down_sync(0xffffffffu, ss, off);
    }
    float inv_std = 0.0f;
    if (lane == 0) {
        inv_std = 1.0f / sqrtf(ss / (float)norm_size + epsilon);
        if (mean_out) {
            if (stat_is_half) ((__half*)mean_out)[g] = __float2half_rn(0.0f);
            else ((float*)mean_out)[g] = 0.0f;
        }
        if (invstd_out) {
            if (stat_is_half) ((__half*)invstd_out)[g] = __float2half_rn(inv_std);
            else ((float*)invstd_out)[g] = inv_std;
        }
    }
    inv_std = __shfl_sync(0xffffffffu, inv_std, 0);
    if (vectorized) {
        const int pairs = norm_size >> 1;
        __half2* y2 = (__half2*)(y + base);
        for (int pair = lane; pair < pairs; pair += 32) {
            const float2 residual = __half22float2(y2[pair]);
            const int j = pair << 1;
            const float out0 = residual.x * inv_std
                * load_skip_val(gamma, gamma_is_half, j);
            const float out1 = residual.y * inv_std
                * load_skip_val(gamma, gamma_is_half, j + 1);
            y2[pair] = __floats2half2_rn(out0, out1);
        }
        if ((norm_size & 1) && lane == 0) {
            const int j = norm_size - 1;
            const float v = __half2float(y[base + j]) * inv_std
                * load_skip_val(gamma, gamma_is_half, j);
            y[base + j] = __float2half_rn(v);
        }
    } else {
        for (int j = lane; j < norm_size; j += 32) {
            const float v = __half2float(y[base + j]) * inv_std
                * load_skip_val(gamma, gamma_is_half, j);
            y[base + j] = __float2half_rn(v);
        }
    }
}
"#;

/// NVRTC source for the fused f32/f16/bf16 `SkipLayerNormalization`
/// (`com.microsoft`):
/// `y = LayerNorm(input + skip + bias) · gamma + beta`. The residual sum is
/// computed once into `y` (scratch) and optionally published to `sum_out`, then
/// the standard two-pass LayerNorm runs over it.
const SKIP_LAYERNORM_SRC: &str = r#"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float skip_ln_load(
    const void* data, size_t index, int dtype) {
    if (dtype == 0) return ((const float*)data)[index];
    if (dtype == 1) return __half2float(((const __half*)data)[index]);
    return __bfloat162float(((const __nv_bfloat16*)data)[index]);
}

__device__ __forceinline__ void skip_ln_store(
    void* data, size_t index, float value, int dtype) {
    if (dtype == 0) ((float*)data)[index] = value;
    else if (dtype == 1) ((__half*)data)[index] = __float2half_rn(value);
    else ((__nv_bfloat16*)data)[index] = __float2bfloat16_rn(value);
}

extern "C" __global__ void skip_layernorm(
    const void* input,
    const void* skip,
    const void* gamma,
    const void* beta,         // null when absent
    const void* bias,         // null when absent (per-channel, length norm_size)
    void*       y,
    void*       sum_out,      // null when not requested
    void*       mean_out,     // null when not requested
    void*       invstd_out,   // null when not requested
    const int    num_groups,
    const int    norm_size,
    const int    dtype,
    const int    gamma_dtype,
    const int    beta_dtype,
    const int    bias_dtype,
    const int    stat_dtype,
    const int    has_beta,
    const int    has_bias,
    const float  epsilon)
{
    const int g = blockIdx.x;
    if (g >= num_groups) return;
    const size_t base = (size_t)g * norm_size;

    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;

    // Residual sum s = input + skip (+ bias); stash in y and optionally sum_out.
    for (int j = tid; j < norm_size; j += nt) {
        float sv = skip_ln_load(input, base + j, dtype)
                 + skip_ln_load(skip, base + j, dtype);
        if (has_bias) sv += skip_ln_load(bias, j, bias_dtype);
        skip_ln_store(y, base + j, sv, dtype);
        if (sum_out) skip_ln_store(sum_out, base + j, sv, dtype);
    }
    __syncthreads();

    // Pass 1: mean of s.
    float s = 0.0f;
    for (int j = tid; j < norm_size; j += nt)
        s += skip_ln_load(y, base + j, dtype);
    red[tid] = s;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float mean = red[0] / (float)norm_size;
    __syncthreads();

    // Pass 2: population variance of s.
    float v = 0.0f;
    for (int j = tid; j < norm_size; j += nt) {
        const float d = skip_ln_load(y, base + j, dtype) - mean;
        v += d * d;
    }
    red[tid] = v;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float var = red[0] / (float)norm_size;
    const float inv_std = 1.0f / sqrtf(var + epsilon);
    if (tid == 0) {
        if (mean_out)   skip_ln_store(mean_out, g, mean, stat_dtype);
        if (invstd_out) skip_ln_store(invstd_out, g, inv_std, stat_dtype);
    }
    __syncthreads();

    // Pass 3: normalize + affine (gamma / optional beta).
    for (int j = tid; j < norm_size; j += nt) {
        const float xhat = (skip_ln_load(y, base + j, dtype) - mean) * inv_std;
        float o = xhat * skip_ln_load(gamma, j, gamma_dtype);
        if (has_beta) o += skip_ln_load(beta, j, beta_dtype);
        skip_ln_store(y, base + j, o, dtype);
    }
}
"#;

const LAYERNORM_MODULE: &str = "layernorm_bf16_v2";
const RMSNORM_MODULE: &str = "rmsnorm_bf16_v5_fp32_residual";
const SKIP_RMSNORM_MODULE: &str = "skip_rmsnorm_f16_warp_v6_block";

/// Max `num_groups` (rows) that routes the fp16 half4 skip-RMSNorm through the
/// multi-warp `skip_rmsnorm_f16_block_half4` variant instead of one warp per row.
/// At decode there is a single row, and speculative verify runs a small query
/// width (M<=8); both leave the one-warp-per-row grid so starved that the kernel
/// hits ~1.6% occupancy and stalls on global-load latency. Filling one row
/// across a whole block hides that latency. Above this many rows the warp path
/// already has enough resident warps (one per row) to saturate, so prefill keeps
/// the byte-for-byte warp kernel untouched.
pub(crate) const SKIP_RMSNORM_BLOCK_MAX_GROUPS: u32 = 8;

/// Threads per block for the decode `skip_rmsnorm_f16_block_half4` launch. Sized
/// to put many warps on the single active SM to hide the Long-Scoreboard load
/// latency; `reduction_launch_config` rounds this down to a device-legal power
/// of two and sizes the `red[tid]` reduction's dynamic shared memory.
const SKIP_RMSNORM_BLOCK_THREADS: u32 = 1024;

/// Environment opt-out for the decode multi-warp block skip-RMSNorm, mirroring
/// the other CUDA A/B switches. Any value other than unset/empty/`0` forces the
/// one-warp half4 kernel even at decode (for A/B measurement or rollback).
const SKIP_RMSNORM_BLOCK_DISABLE_ENV: &str = "ONNX_GENAI_CUDA_DISABLE_SKIP_RMSNORM_BLOCK";

fn skip_rmsnorm_block_disabled() -> bool {
    crate::bench_tuning::var_os(SKIP_RMSNORM_BLOCK_DISABLE_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty())
}

const SKIP_LAYERNORM_MODULE: &str = "skip_layernorm_typed_v2";

/// Threads per block for the norm reductions (power of two → exact tree reduce).
const NORM_BLOCK: u32 = 256;
const SKIP_RMSNORM_WARP_HALF4_MULTIPLE: usize = 32 * 4;

fn preferred_norm_block_threads(norm_size: usize, max_threads_per_block: u32) -> u32 {
    let reported_limit = max_threads_per_block.clamp(32, NORM_BLOCK);
    let device_limit = 1 << (31 - reported_limit.leading_zeros());
    let useful_threads = norm_size
        .max(32)
        .next_power_of_two()
        .min(NORM_BLOCK as usize) as u32;
    useful_threads.min(device_limit)
}

/// Threads per block for a norm reduction, widened when the launch is
/// grid-starved.
///
/// The grid is one block per group, so decode (`num_groups == 1`) puts a whole
/// row's reduction on a *single SM*. On Muse-Glimmer-30B (hidden 6656) that is
/// 209 launches per decode step, each measured at 13.4 us on one of an A100's
/// 108 SMs — ~9% of the step spent moving 13 KB. Nothing about that is
/// bandwidth; it is one block's worth of memory parallelism strided over 26
/// elements per thread at `NORM_BLOCK` threads.
///
/// Widening only helps while the grid cannot already fill the device: once
/// there is at least a block per SM, more threads per block would trade
/// block-level parallelism for thread-level and change the summation order for
/// no gain, so the starved case is the only one that moves.
///
/// The result is a pure function of shape and device, which is what lets the
/// two launch sites that must agree bit-for-bit (`rmsnorm` and the dense
/// skip-rmsnorm) keep agreeing: both size their block from here, so for a given
/// shape they still share one summation order.
fn norm_block_threads(
    norm_size: usize,
    num_groups: usize,
    multiprocessor_count: u32,
    max_threads_per_block: u32,
) -> u32 {
    let cap = if num_groups < multiprocessor_count.max(1) as usize {
        max_threads_per_block.max(NORM_BLOCK)
    } else {
        NORM_BLOCK
    };
    let reported_limit = max_threads_per_block.clamp(32, cap);
    let device_limit = 1 << (31 - reported_limit.leading_zeros());
    let useful_threads = norm_size.max(32).next_power_of_two().min(cap as usize) as u32;
    useful_threads.min(device_limit)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SkipRmsnormVariant {
    F32Dense,
    F32,
    F16Generic,
    F16WarpHalf4,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SkipRmsnormSelection {
    variant: SkipRmsnormVariant,
    entry: &'static str,
    reason: &'static str,
}

/// Environment opt-out for the fp32-gamma warp-half4 path, mirroring the other
/// CUDA A/B switches. Any value other than unset/empty/`0` forces an fp16
/// activation norm with an fp32 gamma back onto the generic warp kernel (for
/// A/B measurement or rollback); an fp16 gamma is unaffected.
const FP32_GAMMA_WARP_DISABLE_ENV: &str = "ONNX_GENAI_CUDA_DISABLE_FP32_GAMMA_WARP_NORM";

fn fp32_gamma_warp_disabled() -> bool {
    crate::bench_tuning::var_os(FP32_GAMMA_WARP_DISABLE_ENV)
        .is_some_and(|value| value != "0" && !value.is_empty())
}

/// Select the one-warp half4 path by its actual data-layout capabilities, never
/// by a model-specific hidden dimension.
fn select_skip_rmsnorm_variant(
    is_half: bool,
    dense_skip: bool,
    norm_size: usize,
    has_bias: bool,
    gamma_is_half: bool,
) -> SkipRmsnormSelection {
    // gamma is only a final multiplicand (never part of the fp32 variance
    // accumulation), so the vectorized warp path serves an fp32 gamma at full
    // precision too. The A/B switch keeps the pre-existing fp16-gamma-only gate.
    let gamma_ok = gamma_is_half || !fp32_gamma_warp_disabled();
    if is_half
        && dense_skip
        && norm_size.is_multiple_of(SKIP_RMSNORM_WARP_HALF4_MULTIPLE)
        && !has_bias
        && gamma_ok
    {
        SkipRmsnormSelection {
            variant: SkipRmsnormVariant::F16WarpHalf4,
            entry: "skip_rmsnorm_f16_warp_half4",
            reason: if gamma_is_half {
                "variant=warp_half4;dtype=fp16;dense_skip;bias=none;gamma=fp16;\
                 hidden%128==0;one_warp"
            } else {
                "variant=warp_half4;dtype=fp16;dense_skip;bias=none;gamma=fp32;\
                 hidden%128==0;one_warp"
            },
        }
    } else if is_half {
        SkipRmsnormSelection {
            variant: SkipRmsnormVariant::F16Generic,
            entry: "skip_rmsnorm_f16",
            reason: "variant=generic;dtype=fp16;not(dense_skip & bias=none & \
                     hidden%128==0)",
        }
    } else if dense_skip {
        SkipRmsnormSelection {
            variant: SkipRmsnormVariant::F32Dense,
            entry: "skip_rmsnorm_f32_dense",
            reason: "variant=parallel_block_tree;dtype=fp32;dense_skip;fixed_reduction_order",
        }
    } else {
        SkipRmsnormSelection {
            variant: SkipRmsnormVariant::F32,
            entry: "skip_rmsnorm_f32",
            reason: "variant=generic;dtype=fp32",
        }
    }
}

/// Reject any non-f32 tensor with an actionable, op-named error (RULES.md #1).
fn require_f32(op: &str, name: &str, dt: DataType) -> Result<()> {
    if dt != DataType::Float32 {
        return Err(not_implemented(format!(
            "{op} with {name} dtype {dt:?} (this slice is f32-only; f16/bf16 pending)"
        )));
    }
    Ok(())
}

fn require_float_storage(op: &str, name: &str, dt: DataType) -> Result<()> {
    if !matches!(
        dt,
        DataType::Float16 | DataType::BFloat16 | DataType::Float32
    ) {
        return Err(not_implemented(format!(
            "{op} with {name} dtype {dt:?} (expected f16, bf16, or f32)"
        )));
    }
    Ok(())
}

fn require_param_for_activation(
    op: &str,
    name: &str,
    activation: DataType,
    parameter: DataType,
) -> Result<()> {
    if parameter != DataType::Float32 && parameter != activation {
        return Err(not_implemented(format!(
            "{op} with {name} dtype {parameter:?} for {activation:?} activations \
             (expected matching storage dtype or f32)"
        )));
    }
    Ok(())
}

fn require_f16_or_f32(op: &str, name: &str, dt: DataType) -> Result<()> {
    if !matches!(dt, DataType::Float16 | DataType::Float32) {
        return Err(not_implemented(format!(
            "{op} with {name} dtype {dt:?} (expected f16 or f32)"
        )));
    }
    Ok(())
}

fn layernorm_entry(dtype: DataType) -> &'static str {
    match dtype {
        DataType::Float16 => "layernorm_f16",
        DataType::BFloat16 => "layernorm_bf16",
        DataType::Float32 => "layernorm_f32",
        _ => unreachable!("LayerNormalization dtype must be validated before dispatch"),
    }
}

fn rmsnorm_entry(dtype: DataType) -> &'static str {
    match dtype {
        DataType::Float16 => "rmsnorm_f16",
        DataType::BFloat16 => "rmsnorm_bf16",
        DataType::Float32 => "rmsnorm_f32",
        _ => unreachable!("RMSNormalization dtype must be validated before dispatch"),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum RmsNormStash {
    Float16,
    Float32,
    Float64,
    BFloat16,
}

impl RmsNormStash {
    fn from_onnx(value: i64) -> Result<Self> {
        match value {
            10 => Ok(Self::Float16),
            1 => Ok(Self::Float32),
            11 => Ok(Self::Float64),
            16 => Ok(Self::BFloat16),
            _ => Err(EpError::KernelFailed(format!(
                "RMSNormalization: stash_type {value} is invalid; expected FLOAT (1), FLOAT16 (10), DOUBLE (11), or BFLOAT16 (16)"
            ))),
        }
    }

    fn onnx_value(self) -> i32 {
        match self {
            Self::Float16 => 10,
            Self::Float32 => 1,
            Self::Float64 => 11,
            Self::BFloat16 => 16,
        }
    }
}

fn rmsnorm_storage_code(dtype: DataType) -> i32 {
    match dtype {
        DataType::Float32 => 0,
        DataType::Float16 => 1,
        DataType::BFloat16 => 2,
        _ => unreachable!("RMSNormalization dtype must be validated before dispatch"),
    }
}

/// Reject a strided view with a "materialise first" error.
fn require_contiguous(op: &str, name: &str, contiguous: bool) -> Result<()> {
    if !contiguous {
        return Err(not_implemented(format!(
            "{op} with a non-contiguous (strided) {name}; \
             insert an explicit copy to materialise it before the op"
        )));
    }
    Ok(())
}

fn dim_overflow(op: &str, name: &str, v: usize) -> EpError {
    EpError::KernelFailed(format!(
        "cuda_ep {op}: {name} ({v}) exceeds the i32 kernel bound"
    ))
}

// ───────────────────────────── LayerNormalization ──────────────────────────

/// Factory reading `axis` (default -1) and `epsilon` (default 1e-5).
pub struct LayerNormFactory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for LayerNormFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        if let Some(attribute) = node.attr("stash_type")
            && attribute.as_int() != Some(1)
        {
            return Err(EpError::KernelFailed(format!(
                "LayerNormalization: stash_type {attribute:?} is unsupported by this kernel; use FLOAT stash_type=1 or select an EP that implements the requested accumulation precision"
            )));
        }
        let axis = node.attr("axis").and_then(|a| a.as_int()).unwrap_or(-1);
        let epsilon = node
            .attr("epsilon")
            .and_then(|a| a.as_float())
            .unwrap_or(1e-5);
        Ok(Box::new(LayerNormKernel {
            axis,
            epsilon,
            runtime: self.runtime.clone(),
            warmed_signature: Mutex::new(None),
            last_call_capture_safe: AtomicBool::new(false),
        }))
    }
}

/// Fused f32/f16 LayerNormalization kernel.
#[derive(Debug)]
pub struct LayerNormKernel {
    axis: i64,
    epsilon: f32,
    runtime: Arc<CudaRuntime>,
    warmed_signature: Mutex<Option<NormCaptureSignature>>,
    last_call_capture_safe: AtomicBool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct NormCaptureSignature {
    activation_dtype: DataType,
    scale_dtype: DataType,
    bias_dtype: Option<DataType>,
    input_shape: Vec<usize>,
    output_dtypes_and_shapes: Vec<(DataType, Vec<usize>)>,
}

impl NormCaptureSignature {
    /// Build the exact-shape capture signature for a normalization launch.
    ///
    /// CUDA graph replay re-runs the recorded kernel verbatim, so the launch
    /// geometry — fixed by `num_groups` (`prod(input_shape[..axis])`) and the
    /// normalization size — together with every activation/scale/bias dtype and
    /// output dtype/shape must be byte-for-byte identical between the eager
    /// warmup and the captured step. Encoding all of them here lets the
    /// warmed-signature drift check reject any change during capture, so a
    /// fixed multi-group shape (e.g. Qwen3's per-head Q/K RMSNorm, 16 or 8
    /// groups per layer) is exactly as replayable as a single-group token norm:
    /// both resolve a deterministic launch config from the fixed shape with no
    /// host-side runtime-value branching or per-op allocation.
    fn build(
        activation_dtype: DataType,
        scale_dtype: DataType,
        bias_dtype: Option<DataType>,
        input_shape: &[usize],
        outputs: &[TensorMut],
    ) -> Self {
        Self {
            activation_dtype,
            scale_dtype,
            bias_dtype,
            input_shape: input_shape.to_vec(),
            output_dtypes_and_shapes: outputs
                .iter()
                .map(|output| (output.dtype, output.shape.to_vec()))
                .collect(),
        }
    }
}

impl LayerNormKernel {
    fn run(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.last_call_capture_safe.store(false, Ordering::Relaxed);
        if !(2..=3).contains(&inputs.len()) || outputs.is_empty() || outputs.len() > 3 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep LayerNormalization: expected 2-3 inputs (X, Scale[, B]) and \
                 1-3 outputs (Y[, Mean, InvStdDev]), got {} and {}",
                inputs.len(),
                outputs.len()
            )));
        }
        let x = &inputs[0];
        let scale = &inputs[1];
        let bias = inputs.get(2);
        require_float_storage("LayerNormalization", "X", x.dtype)?;
        if x.dtype == DataType::Float32 {
            require_f32("LayerNormalization", "Scale", scale.dtype)?;
        } else {
            require_param_for_activation("LayerNormalization", "Scale", x.dtype, scale.dtype)?;
        }
        if outputs[0].dtype != x.dtype {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep LayerNormalization: Y dtype {:?} must match X dtype {:?}",
                outputs[0].dtype, x.dtype
            )));
        }
        require_contiguous("LayerNormalization", "X", x.is_contiguous())?;
        require_contiguous("LayerNormalization", "Scale", scale.is_contiguous())?;
        require_contiguous("LayerNormalization", "Y", outputs[0].is_contiguous())?;

        let rank = x.shape.len();
        let axis = resolve_axis("LayerNormalization", self.axis, rank)?;
        let norm_size: usize = x.shape[axis..].iter().product();
        let num_groups: usize = x.shape[..axis].iter().product();
        if norm_size == 0 {
            return Err(EpError::KernelFailed(
                "cuda_ep LayerNormalization: empty normalization axis".into(),
            ));
        }
        if scale.numel() != norm_size {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep LayerNormalization: Scale has {} elements, expected {norm_size} \
                 (= prod(shape[axis..]))",
                scale.numel()
            )));
        }
        let bias_ptr = match bias {
            None => 0u64,
            Some(b) => {
                if x.dtype == DataType::Float32 {
                    require_f32("LayerNormalization", "B", b.dtype)?;
                } else {
                    require_param_for_activation("LayerNormalization", "B", x.dtype, b.dtype)?;
                }
                require_contiguous("LayerNormalization", "B", b.is_contiguous())?;
                if b.numel() != norm_size {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep LayerNormalization: B has {} elements, expected {norm_size}",
                        b.numel()
                    )));
                }
                cuptr(b.data_ptr::<u8>() as *const c_void)
            }
        };
        if outputs[0].shape != x.shape {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep LayerNormalization: Y shape {:?} must equal X shape {:?}",
                outputs[0].shape, x.shape
            )));
        }
        if num_groups == 0 {
            return Ok(());
        }
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            let elements = x.numel() as u64;
            let groups = num_groups as u64;
            let mut flops = elements
                .saturating_mul(7)
                .saturating_add(groups.saturating_mul(5));
            if bias.is_some() {
                flops = flops.saturating_add(elements);
            }
            flops
        });

        // Optional Mean / InvStdDev outputs (per group). Validate dtype only when
        // present; their length is num_groups.
        let x_ptr = cuptr(x.data_ptr::<u8>() as *const c_void);
        let scale_ptr = cuptr(scale.data_ptr::<u8>() as *const c_void);
        let y_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        let (mean_ptr, invstd_ptr) = optional_stat_ptrs("LayerNormalization", outputs, num_groups)?;

        let (groups_u, norm_i) = (
            u32::try_from(num_groups)
                .map_err(|_| dim_overflow("LayerNormalization", "num_groups", num_groups))?,
            i32::try_from(norm_size)
                .map_err(|_| dim_overflow("LayerNormalization", "norm_size", norm_size))?,
        );
        let has_bias: i32 = i32::from(bias_ptr != 0);
        let eps = self.epsilon;
        let groups_i = groups_u_i32(groups_u);
        let signature = NormCaptureSignature::build(
            x.dtype,
            scale.dtype,
            bias.map(|bias| bias.dtype),
            x.shape,
            outputs,
        );
        let capturing = self.runtime.is_capturing()?;
        let mut warmed_signature = self
            .warmed_signature
            .lock()
            .expect("cuda_ep LayerNormalization capture signature poisoned");
        if capturing && warmed_signature.as_ref() != Some(&signature) {
            return Err(EpError::KernelFailed(
                "cuda_ep LayerNormalization: dtype or shape changed during CUDA graph capture; warm the exact fixed-shape signature before capture"
                    .into(),
            ));
        }

        let entry = layernorm_entry(x.dtype);
        let func = self
            .runtime
            .nvrtc_function(LAYERNORM_MODULE, LAYERNORM_SRC, entry)?;
        let cfg = self.runtime.reduction_launch_config(
            &func,
            groups_u,
            NORM_BLOCK,
            std::mem::size_of::<f32>() as u32,
        )?;
        let stream = self.runtime.stream();
        let mut builder = stream.launch_builder(&func);
        let scale_is_half = i32::from(scale.dtype == DataType::Float16);
        let bias_is_half = i32::from(bias.is_some_and(|bias| bias.dtype == DataType::Float16));
        let scale_is_bf16 = i32::from(scale.dtype == DataType::BFloat16);
        let bias_is_bf16 = i32::from(bias.is_some_and(|bias| bias.dtype == DataType::BFloat16));
        builder
            .arg(&x_ptr)
            .arg(&scale_ptr)
            .arg(&bias_ptr)
            .arg(&y_ptr)
            .arg(&mean_ptr)
            .arg(&invstd_ptr)
            .arg(&groups_i)
            .arg(&norm_i);
        match x.dtype {
            DataType::Float16 => {
                builder
                    .arg(&scale_is_half)
                    .arg(&bias_is_half)
                    .arg(&has_bias)
                    .arg(&eps);
            }
            DataType::BFloat16 => {
                builder
                    .arg(&scale_is_bf16)
                    .arg(&bias_is_bf16)
                    .arg(&has_bias)
                    .arg(&eps);
            }
            DataType::Float32 => {
                builder.arg(&has_bias).arg(&eps);
            }
            _ => unreachable!("LayerNormalization dtype validated above"),
        }
        // SAFETY: `func` is the compiled layernorm entry; the argument list and
        // ABI match its signature; every non-null pointer is a live device
        // allocation sized as validated above (X/Y: num_groups·norm_size;
        // scale/bias: norm_size; mean/invstd: num_groups).
        unsafe { builder.launch(cfg) }.map_err(|e| driver_err(&format!("launch {entry}"), e))?;
        if !capturing {
            *warmed_signature = Some(signature.clone());
        }
        self.last_call_capture_safe.store(true, Ordering::Relaxed);
        Ok(())
    }
}

impl Kernel for LayerNormKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs)
    }
    fn supports_strided_input(&self, _idx: usize) -> bool {
        false
    }
    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        if self.last_call_capture_safe.load(Ordering::Relaxed) {
            nxrt_ep_api::CaptureSupport::Supported
        } else {
            nxrt_ep_api::CaptureSupport::unsupported(
                "LayerNormalization shape/dtype signature does not match the warmed fixed-shape capture signature",
            )
        }
    }
}

// ─────────────────────── RMSNorm / SimplifiedLayerNorm ──────────────────────

/// Factory reading `axis` (default -1) and `epsilon` (default 1e-5).
pub struct RmsNormFactory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for RmsNormFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let stash = RmsNormStash::from_onnx(
            node.attr("stash_type")
                .and_then(|attribute| attribute.as_int())
                .unwrap_or(1),
        )?;
        let axis = node.attr("axis").and_then(|a| a.as_int()).unwrap_or(-1);
        let epsilon = node
            .attr("epsilon")
            .and_then(|a| a.as_float())
            .unwrap_or(1e-5);
        Ok(Box::new(RmsNormKernel {
            axis,
            epsilon,
            stash,
            strict_f32_parity: crate::optimizer::norm_cast_fold_disabled(),
            runtime: self.runtime.clone(),
            warmed_signature: Mutex::new(None),
            last_call_capture_safe: AtomicBool::new(false),
        }))
    }
}

/// Fused f32/f16 RMSNormalization / SimplifiedLayerNormalization kernel.
#[derive(Debug)]
pub struct RmsNormKernel {
    axis: i64,
    epsilon: f32,
    stash: RmsNormStash,
    strict_f32_parity: bool,
    runtime: Arc<CudaRuntime>,
    warmed_signature: Mutex<Option<NormCaptureSignature>>,
    last_call_capture_safe: AtomicBool,
}

impl RmsNormKernel {
    fn run(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.last_call_capture_safe.store(false, Ordering::Relaxed);
        let op = "RMSNormalization";
        if inputs.len() != 2 || outputs.is_empty() || outputs.len() > 2 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: expected 2 inputs (X, Scale) and 1-2 outputs \
                 (Y[, InvStdDev]), got {} and {}",
                inputs.len(),
                outputs.len()
            )));
        }
        if self.stash != RmsNormStash::Float32 && outputs.len() != 1 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: stash_type={} supports only the schema-defined Y output; remove the extra InvStdDev output or use the default FLOAT stash",
                self.stash.onnx_value()
            )));
        }
        let x = &inputs[0];
        let scale = &inputs[1];
        require_float_storage(op, "X", x.dtype)?;
        if x.dtype == DataType::Float32 {
            require_f32(op, "Scale", scale.dtype)?;
        } else {
            require_param_for_activation(op, "Scale", x.dtype, scale.dtype)?;
        }
        if outputs[0].dtype != x.dtype {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: Y dtype {:?} must match X dtype {:?}",
                outputs[0].dtype, x.dtype
            )));
        }
        require_contiguous(op, "X", x.is_contiguous())?;
        require_contiguous(op, "Scale", scale.is_contiguous())?;
        require_contiguous(op, "Y", outputs[0].is_contiguous())?;

        let rank = x.shape.len();
        let axis = resolve_axis(op, self.axis, rank)?;
        let norm_size: usize = x.shape[axis..].iter().product();
        let num_groups: usize = x.shape[..axis].iter().product();
        if norm_size == 0 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: empty normalization axis"
            )));
        }
        if scale.numel() != norm_size {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: Scale has {} elements, expected {norm_size}",
                scale.numel()
            )));
        }
        if outputs[0].shape != x.shape {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: Y shape {:?} must equal X shape {:?}",
                outputs[0].shape, x.shape
            )));
        }
        if num_groups == 0 {
            return Ok(());
        }
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            let elements = x.numel() as u64;
            elements
                .saturating_mul(4)
                .saturating_add((num_groups as u64).saturating_mul(4))
        });

        let x_ptr = cuptr(x.data_ptr::<u8>() as *const c_void);
        let scale_ptr = cuptr(scale.data_ptr::<u8>() as *const c_void);
        let y_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        // Only one optional stat output (InvStdDev) for the simplified norm.
        let invstd_ptr = match outputs.get_mut(1) {
            None => 0u64,
            Some(t) => {
                require_f32(op, "InvStdDev", t.dtype)?;
                if t.numel() != num_groups {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep {op}: InvStdDev has {} elements, expected {num_groups}",
                        t.numel()
                    )));
                }
                cuptr(t.data_ptr_mut::<u8>() as *const c_void)
            }
        };

        let (groups_u, norm_i) = (
            u32::try_from(num_groups).map_err(|_| dim_overflow(op, "num_groups", num_groups))?,
            i32::try_from(norm_size).map_err(|_| dim_overflow(op, "norm_size", norm_size))?,
        );
        let eps = self.epsilon;
        let signature = NormCaptureSignature::build(x.dtype, scale.dtype, None, x.shape, outputs);
        let capturing = self.runtime.is_capturing()?;
        let mut warmed_signature = self
            .warmed_signature
            .lock()
            .expect("cuda_ep RMSNormalization capture signature poisoned");
        if capturing && warmed_signature.as_ref() != Some(&signature) {
            return Err(EpError::KernelFailed(
                "cuda_ep RMSNormalization: dtype or shape changed during CUDA graph capture; warm the exact fixed-shape signature before capture"
                    .into(),
            ));
        }

        let entry = if self.stash == RmsNormStash::Float32 {
            if x.dtype == DataType::Float32 && self.strict_f32_parity {
                "rmsnorm_f32_strict"
            } else {
                rmsnorm_entry(x.dtype)
            }
        } else {
            "rmsnorm_staged"
        };
        let func = self
            .runtime
            .nvrtc_function(RMSNORM_MODULE, RMSNORM_SRC, entry)?;
        let caps = self.runtime.capabilities();
        let cfg = self.runtime.reduction_launch_config(
            &func,
            groups_u,
            norm_block_threads(
                norm_size,
                groups_u as usize,
                caps.multiprocessor_count(),
                caps.max_threads_per_block(),
            ),
            if self.stash == RmsNormStash::Float32 {
                std::mem::size_of::<f32>() as u32
            } else {
                std::mem::size_of::<f64>() as u32
            },
        )?;
        let stream = self.runtime.stream();
        let mut builder = stream.launch_builder(&func);
        let groups_i = groups_u_i32(groups_u);
        let scale_is_half = i32::from(scale.dtype == DataType::Float16);
        let scale_is_bf16 = i32::from(scale.dtype == DataType::BFloat16);
        let x_dtype = rmsnorm_storage_code(x.dtype);
        let scale_dtype = rmsnorm_storage_code(scale.dtype);
        let stash_type = self.stash.onnx_value();
        if self.stash == RmsNormStash::Float32 {
            builder
                .arg(&x_ptr)
                .arg(&scale_ptr)
                .arg(&y_ptr)
                .arg(&invstd_ptr)
                .arg(&groups_i)
                .arg(&norm_i);
            match x.dtype {
                DataType::Float16 => {
                    builder.arg(&scale_is_half).arg(&eps);
                }
                DataType::BFloat16 => {
                    builder.arg(&scale_is_bf16).arg(&eps);
                }
                DataType::Float32 => {
                    builder.arg(&eps);
                }
                _ => unreachable!("RMSNormalization dtype validated above"),
            }
        } else {
            builder
                .arg(&x_ptr)
                .arg(&scale_ptr)
                .arg(&y_ptr)
                .arg(&groups_i)
                .arg(&norm_i)
                .arg(&x_dtype)
                .arg(&scale_dtype)
                .arg(&stash_type)
                .arg(&eps);
        }
        // SAFETY: `func` is the compiled rmsnorm entry; the argument list/ABI
        // match; pointers are live device allocations sized as validated.
        unsafe { builder.launch(cfg) }.map_err(|e| driver_err(&format!("launch {entry}"), e))?;
        if !capturing {
            *warmed_signature = Some(signature.clone());
        }
        self.last_call_capture_safe.store(true, Ordering::Relaxed);
        Ok(())
    }
}

pub(crate) const FP32_RESIDUAL_RMS_OP: &str = "ResidualRMSNormalizationF32";

pub(super) struct Fp32ResidualRmsFactory(pub Arc<CudaRuntime>);

impl KernelFactory for Fp32ResidualRmsFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        crate::optimizer::StandaloneCudaRewrite::validate(node)?;
        let epsilon = crate::optimizer::StandaloneCudaRewrite::epsilon(node)
            .filter(|value| value.is_finite() && *value >= 0.0)
            .ok_or_else(|| residual_rms_error("missing or unsupported sealed epsilon"))?;
        Ok(Box::new(Fp32ResidualRms {
            runtime: self.0.clone(),
            epsilon,
        }))
    }
}

struct Fp32ResidualRms {
    runtime: Arc<CudaRuntime>,
    epsilon: f32,
}

fn residual_rms_error(reason: &str) -> EpError {
    EpError::KernelFailed(format!(
        "CUDA {FP32_RESIDUAL_RMS_OP}: {reason}; use the original FP32 Add and RMSNormalization if the fusion contract cannot be met"
    ))
}

impl Kernel for Fp32ResidualRms {
    fn supports_metadata_output_shapes(&self) -> bool {
        true
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if let [a, b, scale] = inputs
            && [a, b, scale]
                .into_iter()
                .all(|t| t.present && t.dtype == DataType::Float32)
            && a.shape == b.shape
            && let Some((&width, _)) = a.shape.split_last()
            && width > 0
            && scale.shape == [width]
        {
            return Ok(Some(vec![a.shape.to_vec(), a.shape.to_vec()]));
        }
        Err(residual_rms_error(
            "expected equal dense FP32 residual shapes and a scale vector matching the final axis",
        ))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        let ([a, b, scale], [y, sum]) = (inputs, outputs) else {
            return Err(residual_rms_error(
                "expected ordered ports (a, b, scale) → (normalized, sum)",
            ));
        };
        let Some((&width, leading)) = a.shape.split_last() else {
            return Err(residual_rms_error(
                "residual input has no normalization axis",
            ));
        };
        if width == 0
            || a.shape != b.shape
            || scale.shape != [width]
            || y.shape != a.shape
            || sum.shape != a.shape
            || inputs
                .iter()
                .any(|t| t.is_absent() || !t.is_contiguous() || t.dtype != DataType::Float32)
            || [&*y, &*sum]
                .into_iter()
                .any(|t| !t.is_contiguous() || t.dtype != DataType::Float32)
        {
            return Err(residual_rms_error(
                "ports must be dense FP32 with matching residual/output shapes and one scale per last-axis element",
            ));
        }
        let groups = skip_norm_elements(leading, "residual batch")?;
        if groups == 0 {
            return Ok(());
        }
        let data_len = groups
            .checked_mul(width)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| residual_rms_error("residual byte extent exceeds addressable size"))?;
        let groups = i32::try_from(groups)
            .map_err(|_| residual_rms_error("too many residual rows for CUDA RMS normalization"))?;
        let size = i32::try_from(width)
            .map_err(|_| residual_rms_error("normalization axis exceeds signed CUDA indexing"))?;
        let (a_ptr, b_ptr, scale_ptr, y_ptr, sum_ptr) = (
            cuptr(a.data_ptr::<u8>().cast()),
            cuptr(b.data_ptr::<u8>().cast()),
            cuptr(scale.data_ptr::<u8>().cast()),
            cuptr(y.data_ptr_mut::<u8>().cast_const().cast()),
            cuptr(sum.data_ptr_mut::<u8>().cast_const().cast()),
        );
        let span = |pointer: u64, bytes: usize| {
            pointer
                .checked_add(bytes as u64)
                .filter(|_| pointer != 0 && pointer.is_multiple_of(4))
                .map(|end| (pointer, end))
                .ok_or_else(|| residual_rms_error("unaligned or overflowing FP32 device range"))
        };
        let y_span = span(y_ptr, data_len)?;
        let sum_span = span(sum_ptr, data_len)?;
        let overlaps = |(a, b), (c, d)| a < d && c < b;
        if overlaps(y_span, sum_span)
            || [
                span(a_ptr, data_len)?,
                span(b_ptr, data_len)?,
                span(scale_ptr, width * 4)?,
            ]
            .into_iter()
            .any(|input| overlaps(y_span, input) || overlaps(sum_span, input))
        {
            return Err(residual_rms_error(
                "normalized and sum outputs must be disjoint from one another and the inputs",
            ));
        }
        let original = self
            .runtime
            .nvrtc_function(RMSNORM_MODULE, RMSNORM_SRC, "rmsnorm_f32")?;
        let fused = self.runtime.nvrtc_function(
            RMSNORM_MODULE,
            RMSNORM_SRC,
            "residual_rmsnorm_f32_exact",
        )?;
        let caps = self.runtime.capabilities();
        let config = self.runtime.reduction_launch_config(
            &original,
            groups as u32,
            norm_block_threads(
                width,
                groups as usize,
                caps.multiprocessor_count(),
                caps.max_threads_per_block(),
            ),
            4,
        )?;
        let mut builder = self.runtime.stream().launch_builder(&fused);
        builder
            .arg(&a_ptr)
            .arg(&b_ptr)
            .arg(&scale_ptr)
            .arg(&y_ptr)
            .arg(&sum_ptr)
            .arg(&groups)
            .arg(&size)
            .arg(&self.epsilon);
        // The layout and disjoint output spans above establish the kernel's dense ABI.
        unsafe { builder.launch(config) }
            .map_err(|error| driver_err("launch residual_rmsnorm_f32_exact", error))?;
        Ok(())
    }
}

impl Kernel for RmsNormKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs)
    }
    fn supports_strided_input(&self, _idx: usize) -> bool {
        false
    }
    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        if self.last_call_capture_safe.load(Ordering::Relaxed) {
            nxrt_ep_api::CaptureSupport::Supported
        } else {
            nxrt_ep_api::CaptureSupport::unsupported(
                "SimplifiedLayerNormalization/RMSNorm shape/dtype signature does not match the warmed fixed-shape capture signature",
            )
        }
    }
}

// ───────────────────── SkipSimplifiedLayerNormalization ─────────────────────

/// Factory reading `epsilon` (default 1e-5) for the fused residual RMS norm.
pub struct SkipSimplifiedLayerNormFactory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for SkipSimplifiedLayerNormFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let private_rewrite = node.domain() == crate::CUDA_DOMAIN;
        if private_rewrite {
            crate::optimizer::StandaloneCudaRewrite::validate(node)?;
        }
        let epsilon = if private_rewrite {
            crate::optimizer::StandaloneCudaRewrite::epsilon(node).ok_or_else(|| {
                EpError::KernelFailed(
                    "CUDA private residual RMSNorm lacks its captured epsilon; rebuild from the original Add and RMSNormalization".into(),
                )
            })?
        } else {
            node.attr("epsilon")
                .and_then(|a| a.as_float())
                .unwrap_or(1e-5)
        };
        Ok(Box::new(SkipSimplifiedLayerNormKernel {
            epsilon,
            private_rewrite,
            runtime: self.runtime.clone(),
            metadata: Mutex::new(SkipBroadcastMetadataCache::new(self.runtime.clone())),
            native_bf16_available: self
                .runtime
                .require_nvrtc_half_headers("SkipSimplifiedLayerNormalization")
                .is_ok(),
            last_call_capture_safe: AtomicBool::new(false),
        }))
    }
}

/// Fused f32 `SkipSimplifiedLayerNormalization` kernel (`com.microsoft`).
#[derive(Debug)]
pub struct SkipSimplifiedLayerNormKernel {
    epsilon: f32,
    private_rewrite: bool,
    runtime: Arc<CudaRuntime>,
    metadata: Mutex<SkipBroadcastMetadataCache>,
    /// Cold capability selection is shared by planning and execution. Missing
    /// native support must never cause a late, unadmitted staging allocation.
    native_bf16_available: bool,
    last_call_capture_safe: AtomicBool,
}

/// Fixed scratch partitioning, never independent region grants or owners.
// Keep this bounded layout on the stack: boxing it would add a heap
// allocation to every staged dispatch just to shrink the zero-scratch variants.
#[allow(clippy::large_enum_variant)]
#[derive(Debug)]
enum SkipNormRoute {
    Direct,
    Bf16Native,
    Bf16Staged(WorkspaceLayout<8>),
}

impl SkipNormRoute {
    fn requirement(&self) -> WorkspaceRequirement {
        match self {
            Self::Bf16Staged(layout) if layout.bytes() != 0 => WorkspaceRequirement {
                capacity: nxrt_ep_api::CapacityRange::exact(layout.bytes() as u64),
                alignment: layout.alignment(),
                lifetime: WorkspaceLifetime::SessionPersistent,
            },
            _ => WorkspaceRequirement::NONE,
        }
    }
}

fn skip_norm_elements(shape: &[usize], label: &str) -> Result<usize> {
    if shape.contains(&0) {
        return Ok(0);
    }
    shape.iter().try_fold(1usize, |count, &dimension| count.checked_mul(dimension)).ok_or_else(|| EpError::KernelFailed(format!("cuda_ep SkipSimplifiedLayerNormalization: {label} shape {shape:?} element count exceeds usize; reduce the shape")))
}

/// The input geometry proves every present output's element count, even when
/// its declared shape is unresolved. Known output facts must agree with it.
fn skip_norm_route(
    inputs: &[TensorMetadata<'_>],
    outputs: &[OutputMetadata<'_>],
    native_bf16_available: bool,
) -> Result<SkipNormRoute> {
    if inputs
        .first()
        .is_none_or(|input| input.dtype != DataType::BFloat16)
    {
        return Ok(SkipNormRoute::Direct);
    }
    let error = |message: String| {
        EpError::KernelFailed(format!(
            "cuda_ep SkipSimplifiedLayerNormalization: {message}; check BF16 input/output geometry before preparing workspace"
        ))
    };
    if !(3..=4).contains(&inputs.len()) || outputs.is_empty() || outputs.len() > 4 {
        return Err(error(format!(
            "expected 3-4 inputs and 1-4 outputs, got {} and {}",
            inputs.len(),
            outputs.len()
        )));
    }
    for (index, input) in inputs[..3].iter().enumerate() {
        if !input.present {
            return Err(error(format!("required input slot {index} is absent")));
        }
    }
    let shape = inputs[0].shape;
    let hidden = *shape
        .last()
        .ok_or_else(|| error("input must have rank >= 1".into()))?;
    if hidden == 0 {
        return Err(error("empty hidden (last) dimension".into()));
    }
    if inputs[1].dtype != DataType::BFloat16 {
        return Err(error(format!(
            "skip dtype {:?} must match BF16 input",
            inputs[1].dtype
        )));
    }
    for (index, input) in inputs
        .iter()
        .enumerate()
        .skip(2)
        .filter(|(_, input)| input.present)
    {
        if !matches!(input.dtype, DataType::BFloat16 | DataType::Float32) || input.shape != [hidden]
        {
            return Err(error(format!(
                "parameter slot {index} must be BF16 or F32 with shape [{hidden}], got {:?} {:?}",
                input.dtype, input.shape
            )));
        }
    }
    let broadcast = nxrt_ir::broadcast_shapes(shape, inputs[1].shape).map_err(EpError::Ir)?;
    if broadcast != shape {
        return Err(error(format!(
            "skip shape {:?} does not broadcast to input {shape:?}",
            inputs[1].shape
        )));
    }
    let elements = skip_norm_elements(shape, "input")?;
    let groups = skip_norm_elements(&shape[..shape.len() - 1], "group")?;
    let mut output_counts = [0usize; 4];
    for (index, output) in outputs.iter().enumerate() {
        let (dtype, known) = match output {
            OutputMetadata::Absent if index == 0 => {
                return Err(error("required output slot 0 is absent".into()));
            }
            OutputMetadata::Absent => continue,
            OutputMetadata::Unresolved { dtype } => (*dtype, None),
            OutputMetadata::Tensor { dtype, shape } => (*dtype, Some(shape.as_ref())),
        };
        let count = if index == 0 || index == 3 {
            elements
        } else {
            groups
        };
        let dtype_valid = if index == 0 || index == 3 {
            dtype == DataType::BFloat16
        } else {
            matches!(dtype, DataType::BFloat16 | DataType::Float32)
        };
        if !dtype_valid {
            return Err(error(format!(
                "output slot {index} has unsupported dtype {dtype:?} for BF16 normalization"
            )));
        }
        if let Some(output_shape) = known
            && (skip_norm_elements(output_shape, &format!("output slot {index}"))? != count
                || ((index == 0 || index == 3) && output_shape != shape))
        {
            return Err(error(format!(
                "output slot {index} shape {output_shape:?} must contain {count} elements{}",
                if index == 0 || index == 3 {
                    " and equal the input shape"
                } else {
                    ""
                }
            )));
        }
        output_counts[index] = count;
    }
    if native_bf16_available
        && elements == skip_norm_elements(inputs[1].shape, "skip")?
        && inputs.get(3).is_none_or(|bias| !bias.present)
    {
        return Ok(SkipNormRoute::Bf16Native);
    }
    let mut regions = [std::alloc::Layout::from_size_align(0, 16).expect("fixed alignment"); 8];
    if elements != 0 {
        for (index, input) in inputs
            .iter()
            .enumerate()
            .filter(|(_, input)| input.present && input.dtype == DataType::BFloat16)
        {
            let bytes = skip_norm_elements(input.shape, &format!("input slot {index}"))?
                .checked_mul(4)
                .ok_or_else(|| {
                    error(format!(
                        "input slot {index} F32 staging byte count exceeds usize"
                    ))
                })?;
            regions[index] = std::alloc::Layout::from_size_align(bytes, 16).map_err(|_| {
                error(format!(
                    "input slot {index} F32 staging exceeds addressable capacity"
                ))
            })?;
        }
        for (index, count) in output_counts.into_iter().enumerate() {
            let bytes = count.checked_mul(4).ok_or_else(|| {
                error(format!(
                    "output slot {index} F32 staging byte count exceeds usize"
                ))
            })?;
            regions[index + 4] = std::alloc::Layout::from_size_align(bytes, 16).map_err(|_| {
                error(format!(
                    "output slot {index} F32 staging exceeds addressable capacity"
                ))
            })?;
        }
    }
    Ok(SkipNormRoute::Bf16Staged(WorkspaceLayout::new(regions)?))
}

fn skip_stat_bf16_mask(outputs: &[TensorMut]) -> i32 {
    [1, 2]
        .into_iter()
        .enumerate()
        .fold(0, |mask, (bit, index)| {
            mask | if outputs
                .get(index)
                .is_some_and(|output| !output.is_absent() && output.dtype == DataType::BFloat16)
            {
                1 << bit
            } else {
                0
            }
        })
}

#[derive(Debug)]
struct SkipBroadcastMetadataKey {
    input_shape: Vec<usize>,
    skip_shape: Vec<usize>,
}

#[derive(Clone, Debug)]
struct SkipBroadcastMetadataCache {
    storage: DeviceMetadataCache<SkipBroadcastMetadataKey>,
}

impl SkipBroadcastMetadataCache {
    fn new(runtime: Arc<CudaRuntime>) -> Self {
        Self {
            storage: DeviceMetadataCache::new(runtime),
        }
    }

    fn reserve(&mut self, input_shape: &[usize], skip_shape: &[usize]) -> Result<CUdeviceptr> {
        self.storage.get_or_prepare(
            "SkipSimplifiedLayerNorm broadcast metadata",
            |key| key.input_shape == input_shape && key.skip_shape == skip_shape,
            || {
                let metadata = skip_broadcast_metadata(input_shape, skip_shape)?;
                Ok((
                    SkipBroadcastMetadataKey {
                        input_shape: input_shape.to_vec(),
                        skip_shape: skip_shape.to_vec(),
                    },
                    u64_bytes(&metadata).to_vec(),
                ))
            },
        )
    }

    fn device_graph_resource(&self) -> Option<DeviceGraphResource> {
        self.storage.device_graph_resource()
    }
}

impl SkipSimplifiedLayerNormKernel {
    /// Borrow one caller-funded staging layout for the complete widen/compute/
    /// narrow sequence. The common lane retains capacity and capture ownership.
    fn run_bf16_via_f32(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        layout: WorkspaceLayout<8>,
        workspace: Option<WorkspaceView>,
        metadata: &mut SkipBroadcastMetadataCache,
    ) -> Result<bool> {
        let regions = layout.bind(workspace).map_err(|source| EpError::Backend {
            operation: "bind complete caller workspace for SkipSimplifiedLayerNormalization BF16 staging",
            source: Box::new(source),
        })?;
        if self.runtime.is_capturing()? && layout.bytes() != 0 {
            let used = WorkspaceView::new(
                workspace
                    .expect("nonempty layout binding required backing")
                    .ptr(),
                layout.bytes(),
            );
            self.runtime.require_registered_workspace_capture(
                used,
                "SkipSimplifiedLayerNormalization BF16 staging",
            )?;
        }
        let mut f32_inputs = Vec::with_capacity(inputs.len());
        for (index, input) in inputs.iter().enumerate() {
            if input.dtype == DataType::BFloat16
                && !input.is_absent()
                && regions[index].bytes() != 0
            {
                let ptr = cuptr(regions[index].ptr().0);
                super::cast::launch_cast_raw(
                    &self.runtime,
                    cuptr(input.data_ptr::<u8>().cast()),
                    DataType::BFloat16,
                    ptr,
                    DataType::Float32,
                    input.numel(),
                )?;
                f32_inputs.push(TensorView::new(
                    DevicePtr(raw_ptr(ptr).cast_const()),
                    DataType::Float32,
                    input.shape,
                    input.strides,
                    input.device,
                ));
            } else {
                // Empty BF16 views still need the F32 dispatch dtype; no bytes
                // are read and the direct body exits for an empty batch.
                let mut view = *input;
                if !view.is_absent() && view.dtype == DataType::BFloat16 {
                    view.dtype = DataType::Float32;
                }
                f32_inputs.push(view);
            }
        }
        let mut f32_outputs = outputs
            .iter()
            .enumerate()
            .map(|(index, output)| {
                let view = TensorMut::new(
                    regions[index + 4].ptr(),
                    DataType::Float32,
                    output.shape,
                    output.strides,
                    output.device,
                );
                if output.is_absent() {
                    view.mark_absent()
                } else {
                    view
                }
            })
            .collect::<Vec<_>>();
        let capture_safe = self.run_direct(&f32_inputs, &mut f32_outputs, metadata)?;
        for (index, output) in outputs.iter_mut().enumerate() {
            if !output.is_absent() && output.numel() != 0 {
                super::cast::launch_cast_raw(
                    &self.runtime,
                    cuptr(regions[index + 4].ptr().0),
                    DataType::Float32,
                    cuptr(output.data_ptr_mut::<u8>().cast()),
                    output.dtype,
                    output.numel(),
                )?;
            }
        }
        Ok(capture_safe)
    }

    /// Native byte-exact bf16 fused Skip-RMSNorm. Preconditions (checked by the
    /// caller): input is bf16, the skip is dense (same element count), there is
    /// no bias, and the bf16 NVRTC headers are available. Mirrors the f16 path's
    /// validation but launches `skip_rmsnorm_bf16` with the same block-tree
    /// reduction config as `rmsnorm_bf16`, so a folded `Add → RMSNorm` seam is
    /// bit-identical to running the standalone `Add(bf16)` + `rmsnorm_bf16`.
    fn run_bf16_native(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        metadata: &mut SkipBroadcastMetadataCache,
    ) -> Result<bool> {
        let op = "SkipSimplifiedLayerNormalization";
        let input = &inputs[0];
        let skip = &inputs[1];
        let gamma = &inputs[2];
        if skip.dtype != DataType::BFloat16 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: skip dtype {:?} must match input dtype BFloat16",
                skip.dtype
            )));
        }
        if outputs[0].dtype != DataType::BFloat16 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: output dtype {:?} must match input dtype BFloat16",
                outputs[0].dtype
            )));
        }
        require_param_for_activation(op, "gamma", DataType::BFloat16, gamma.dtype)?;
        require_contiguous(op, "input", input.is_contiguous())?;
        require_contiguous(op, "skip", skip.is_contiguous())?;
        require_contiguous(op, "gamma", gamma.is_contiguous())?;
        require_contiguous(op, "output", outputs[0].is_contiguous())?;
        self.runtime.require_nvrtc_half_headers(op)?;

        let rank = input.shape.len();
        if rank == 0 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: input must have rank >= 1"
            )));
        }
        let norm_size = input.shape[rank - 1];
        let num_groups: usize = input.shape[..rank - 1].iter().product();
        if norm_size == 0 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: empty hidden (last) dimension"
            )));
        }
        if gamma.shape != [norm_size] {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: gamma shape {:?} must equal [{norm_size}]",
                gamma.shape
            )));
        }
        let broadcast = nxrt_ir::broadcast_shapes(input.shape, skip.shape).map_err(EpError::Ir)?;
        if broadcast != input.shape {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: skip shape {:?} is not broadcastable to input shape {:?}",
                skip.shape, input.shape
            )));
        }
        if outputs[0].shape != input.shape {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: output shape {:?} must equal input shape {:?}",
                outputs[0].shape, input.shape
            )));
        }
        if num_groups == 0 {
            return Ok(false);
        }
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            let elements = input.numel() as u64;
            let groups = num_groups as u64;
            elements
                .saturating_mul(5)
                .saturating_add(groups.saturating_mul(4))
        });

        // Optional Mean/InvStdDev stat outputs may be declared in bf16 (they are
        // typically unused); track their precision so the kernel narrows.
        let mean_ptr = optional_bf16_stat_ptr(op, "Mean", outputs, 1, num_groups)?;
        let invstd_ptr = optional_bf16_stat_ptr(op, "InvStdDev", outputs, 2, num_groups)?;
        let stat_bf16_mask = skip_stat_bf16_mask(outputs);
        let sum_ptr = match outputs.get_mut(3).filter(|output| !output.is_absent()) {
            None => 0u64,
            Some(t) => {
                if t.dtype != DataType::BFloat16 {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep {op}: input_skip_bias_sum dtype {:?} must match input dtype BFloat16",
                        t.dtype
                    )));
                }
                if t.shape != input.shape {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep {op}: input_skip_bias_sum shape {:?} must equal input shape {:?}",
                        t.shape, input.shape
                    )));
                }
                cuptr(t.data_ptr_mut::<u8>() as *const c_void)
            }
        };
        let (groups_u, norm_i) = (
            u32::try_from(num_groups).map_err(|_| dim_overflow(op, "num_groups", num_groups))?,
            i32::try_from(norm_size).map_err(|_| dim_overflow(op, "norm_size", norm_size))?,
        );
        let rank_i = i32::try_from(rank).map_err(|_| dim_overflow(op, "rank", rank))?;
        let input_ptr = cuptr(input.data_ptr::<u8>() as *const c_void);
        let skip_ptr = cuptr(skip.data_ptr::<u8>() as *const c_void);
        let gamma_ptr = cuptr(gamma.data_ptr::<u8>() as *const c_void);
        let y_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        let metadata_ptr = metadata.reserve(input.shape, skip.shape)?;
        let dense_skip = i32::from(skip.numel() == input.numel());
        let bias_ptr = 0u64;
        let has_bias = 0i32;
        let gamma_is_bf16 = i32::from(gamma.dtype == DataType::BFloat16);
        let bias_is_bf16 = 0i32;
        let bf16_entry = "skip_rmsnorm_bf16_warp";
        nxrt_ep_api::record_kernel_variant!(
            "skip_rmsnorm_bf16",
            "SkipSimplifiedLayerNormalization hidden={norm_size}: native byte-exact bf16 \
             (bf16-rounded residual sum, rmsnorm_bf16 block-tree reduction)"
        );
        let func =
            self.runtime
                .nvrtc_function(SKIP_RMSNORM_MODULE, SKIP_RMSNORM_SRC, bf16_entry)?;
        let stream = self.runtime.stream();
        let mut builder = stream.launch_builder(&func);
        let groups_i = groups_u_i32(groups_u);
        builder
            .arg(&input_ptr)
            .arg(&skip_ptr)
            .arg(&gamma_ptr)
            .arg(&bias_ptr)
            .arg(&y_ptr)
            .arg(&sum_ptr)
            .arg(&mean_ptr)
            .arg(&invstd_ptr)
            .arg(&metadata_ptr)
            .arg(&rank_i)
            .arg(&groups_i)
            .arg(&norm_i)
            .arg(&has_bias)
            .arg(&dense_skip)
            .arg(&gamma_is_bf16)
            .arg(&bias_is_bf16)
            .arg(&stat_bf16_mask)
            .arg(&self.epsilon);
        // Match `rmsnorm_bf16` exactly (same block-tree reduction and f32
        // shared-memory bytes/thread) so the summation order is bit-identical:
        // both sides size their block from `norm_block_threads`, which is a pure
        // function of shape and device.
        let caps = self.runtime.capabilities();
        let cfg = self.runtime.reduction_launch_config(
            &func,
            groups_u,
            norm_block_threads(
                norm_size,
                groups_u as usize,
                caps.multiprocessor_count(),
                caps.max_threads_per_block(),
            ),
            std::mem::size_of::<f32>() as u32,
        )?;
        // SAFETY: all pointers reference validated device buffers; metadata holds
        // two rank-length u64 arrays (output shape and skip strides).
        unsafe { builder.launch(cfg) }.map_err(|e| driver_err("launch skip_rmsnorm_bf16", e))?;
        Ok(num_groups == 1)
    }

    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        self.last_call_capture_safe.store(false, Ordering::Relaxed);
        let mut candidate = self.metadata.lock().map_err(|_| EpError::KernelFailed(
            "cuda_ep SkipSimplifiedLayerNormalization metadata state is poisoned; rebuild the provider before warming again".into(),
        ))?.clone();
        let capture_safe = self.run_candidate(inputs, outputs, workspace, &mut candidate)?;
        publish_metadata_candidate(
            &self.metadata,
            candidate,
            "SkipSimplifiedLayerNormalization",
        )?;
        self.last_call_capture_safe
            .store(capture_safe, Ordering::Relaxed);
        Ok(())
    }

    fn run_candidate(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
        metadata: &mut SkipBroadcastMetadataCache,
    ) -> Result<bool> {
        let op = "SkipSimplifiedLayerNormalization";
        if !(3..=4).contains(&inputs.len()) || outputs.is_empty() || outputs.len() > 4 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: expected 3-4 inputs and 1-4 outputs, got {} and {}; preserve optional slots",
                inputs.len(),
                outputs.len()
            )));
        }
        if inputs[0].dtype == DataType::BFloat16 {
            let input_metadata: [_; 4] = std::array::from_fn(|index| {
                inputs.get(index).map_or(
                    TensorMetadata::new(DataType::Float32, &[], false),
                    |input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()),
                )
            });
            let output_metadata: [_; 4] = std::array::from_fn(|index| {
                outputs
                    .get(index)
                    .map_or(OutputMetadata::Absent, OutputMetadata::from_view)
            });
            let route = skip_norm_route(
                &input_metadata[..inputs.len()],
                &output_metadata[..outputs.len()],
                self.native_bf16_available,
            )?;
            for (index, input) in inputs
                .iter()
                .enumerate()
                .filter(|(_, input)| !input.is_absent())
            {
                require_contiguous(
                    op,
                    ["input", "skip", "gamma", "bias"][index],
                    input.is_contiguous(),
                )?;
            }
            for (index, output) in outputs
                .iter()
                .enumerate()
                .filter(|(_, output)| !output.is_absent())
            {
                require_contiguous(
                    op,
                    ["Y", "Mean", "InvStdDev", "residual sum"][index],
                    output.is_contiguous(),
                )?;
            }
            match route {
                SkipNormRoute::Bf16Native => self.run_bf16_native(inputs, outputs, metadata),
                SkipNormRoute::Bf16Staged(layout) => {
                    self.run_bf16_via_f32(inputs, outputs, layout, workspace, metadata)
                }
                SkipNormRoute::Direct => unreachable!("BF16 route classified above"),
            }
        } else {
            self.run_direct(inputs, outputs, metadata)
        }
    }

    fn run_direct(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        metadata: &mut SkipBroadcastMetadataCache,
    ) -> Result<bool> {
        let op = "SkipSimplifiedLayerNormalization";
        let input = &inputs[0];
        let skip = &inputs[1];
        let gamma = &inputs[2];
        let bias = inputs.get(3).filter(|bias| !bias.is_absent());
        require_f16_or_f32(op, "input", input.dtype)?;
        let is_half = input.dtype == DataType::Float16;
        if skip.dtype != input.dtype {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: skip dtype {:?} must match input dtype {:?}",
                skip.dtype, input.dtype
            )));
        }
        if outputs[0].dtype != input.dtype {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: output dtype {:?} must match input dtype {:?}",
                outputs[0].dtype, input.dtype
            )));
        }
        if is_half {
            require_f16_or_f32(op, "gamma", gamma.dtype)?;
        } else {
            require_f32(op, "gamma", gamma.dtype)?;
        }
        require_contiguous(op, "input", input.is_contiguous())?;
        require_contiguous(op, "skip", skip.is_contiguous())?;
        require_contiguous(op, "gamma", gamma.is_contiguous())?;
        require_contiguous(op, "output", outputs[0].is_contiguous())?;
        if is_half {
            self.runtime.require_nvrtc_half_headers(op)?;
        }

        let rank = input.shape.len();
        if rank == 0 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: input must have rank >= 1"
            )));
        }
        let norm_size = input.shape[rank - 1];
        let num_groups: usize = input.shape[..rank - 1].iter().product();
        if norm_size == 0 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: empty hidden (last) dimension"
            )));
        }
        if gamma.shape != [norm_size] {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: gamma shape {:?} must equal [{norm_size}]",
                gamma.shape
            )));
        }
        let bias_ptr = optional_norm_vec_ptr(op, "bias", bias, norm_size, is_half)?;
        let broadcast = nxrt_ir::broadcast_shapes(input.shape, skip.shape).map_err(EpError::Ir)?;
        if broadcast != input.shape {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: skip shape {:?} is not broadcastable to input shape {:?}",
                skip.shape, input.shape
            )));
        }
        if outputs[0].shape != input.shape {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: output shape {:?} must equal input shape {:?}",
                outputs[0].shape, input.shape
            )));
        }
        if num_groups == 0 {
            return Ok(false);
        }
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            let elements = input.numel() as u64;
            let groups = num_groups as u64;
            let mut flops = elements
                .saturating_mul(5)
                .saturating_add(groups.saturating_mul(4));
            if bias.is_some() {
                flops = flops.saturating_add(elements);
            }
            flops
        });

        // Optional Mean/InvStdDev stat outputs may be f16 in a half graph (they
        // are typically unused). Track their precision so the kernel narrows.
        let gamma_is_half = i32::from(gamma.dtype == DataType::Float16);
        let bias_is_half = i32::from(bias.is_some_and(|b| b.dtype == DataType::Float16));
        let (mean_ptr, invstd_ptr, stat_is_half) = if is_half {
            let mean = optional_half_stat_ptr(op, "Mean", outputs, 1, num_groups)?;
            let invstd = optional_half_stat_ptr(op, "InvStdDev", outputs, 2, num_groups)?;
            let stat_half = i32::from(
                outputs.get(1).is_some_and(|t| t.dtype == DataType::Float16)
                    || outputs.get(2).is_some_and(|t| t.dtype == DataType::Float16),
            );
            (mean, invstd, stat_half)
        } else {
            let (mean, invstd) = optional_stat_ptrs(op, outputs, num_groups)?;
            (mean, invstd, 0)
        };
        let sum_ptr = match outputs.get_mut(3).filter(|output| !output.is_absent()) {
            None => 0u64,
            Some(t) => {
                if t.dtype != input.dtype {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep {op}: input_skip_bias_sum dtype {:?} must match input dtype {:?}",
                        t.dtype, input.dtype
                    )));
                }
                if t.shape != input.shape {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep {op}: input_skip_bias_sum shape {:?} must equal input shape {:?}",
                        t.shape, input.shape
                    )));
                }
                cuptr(t.data_ptr_mut::<u8>() as *const c_void)
            }
        };
        let (groups_u, norm_i) = (
            u32::try_from(num_groups).map_err(|_| dim_overflow(op, "num_groups", num_groups))?,
            i32::try_from(norm_size).map_err(|_| dim_overflow(op, "norm_size", norm_size))?,
        );
        let rank_i = i32::try_from(rank).map_err(|_| dim_overflow(op, "rank", rank))?;
        let has_bias = i32::from(bias_ptr != 0);
        let input_ptr = cuptr(input.data_ptr::<u8>() as *const c_void);
        let skip_ptr = cuptr(skip.data_ptr::<u8>() as *const c_void);
        let gamma_ptr = cuptr(gamma.data_ptr::<u8>() as *const c_void);
        let y_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        let metadata_ptr = metadata.reserve(input.shape, skip.shape)?;
        let dense_skip = i32::from(skip.numel() == input.numel());
        let selection = select_skip_rmsnorm_variant(
            is_half,
            dense_skip != 0,
            norm_size,
            bias_ptr != 0,
            gamma_is_half != 0,
        );
        let variant_name = match selection.variant {
            SkipRmsnormVariant::F32Dense => "skip_rmsnorm_f32_dense",
            SkipRmsnormVariant::F32 => "skip_rmsnorm_f32",
            SkipRmsnormVariant::F16Generic => "skip_rmsnorm_f16_generic",
            SkipRmsnormVariant::F16WarpHalf4 => "skip_rmsnorm_f16_warp_half4",
        };
        // Decode/speculative-verify grids (few rows) route the one-warp half4
        // path through the multi-warp block kernel so the single row is spread
        // over a whole block, hiding the Long-Scoreboard global-load latency the
        // lone warp cannot. Prefill (many rows) keeps the byte-identical warp
        // kernel. The residual/sum outputs stay byte-identical either way; only
        // the fp32 sum-of-squares reduction order changes.
        let use_skip_block = matches!(selection.variant, SkipRmsnormVariant::F16WarpHalf4)
            && groups_u <= SKIP_RMSNORM_BLOCK_MAX_GROUPS
            && !skip_rmsnorm_block_disabled();
        // The block-tree kernels finish the intra-warp offsets (<= 16) of the
        // sum-of-squares reduction with `__shfl_down_sync` in registers rather
        // than through shared memory, dropping 5 `__syncthreads` and 5 shared
        // read/write rounds per row. The pairing/order (and `__fadd_rn`
        // rounding) is bit-identical to the shared tree, proven by the
        // `warp_reduce` byte-for-byte unit tests, so there is nothing to choose
        // between them and no lever to choose it with. The one-warp
        // `warp_half4` and generic `skip_rmsnorm_f16` paths already reduce via
        // `__shfl` and have no shared tail to hoist.
        let entry = if use_skip_block {
            "skip_rmsnorm_f16_block_half4_warp"
        } else {
            match selection.variant {
                SkipRmsnormVariant::F32Dense => "skip_rmsnorm_f32_dense_warp",
                SkipRmsnormVariant::F32 => "skip_rmsnorm_f32_warp",
                _ => selection.entry,
            }
        };
        nxrt_ep_api::record_kernel_variant!(
            variant_name,
            "SkipSimplifiedLayerNormalization hidden={norm_size}: {}",
            selection.reason
        );
        let func = self
            .runtime
            .nvrtc_function(SKIP_RMSNORM_MODULE, SKIP_RMSNORM_SRC, entry)?;
        let stream = self.runtime.stream();
        let mut builder = stream.launch_builder(&func);
        let groups_i = groups_u_i32(groups_u);
        builder
            .arg(&input_ptr)
            .arg(&skip_ptr)
            .arg(&gamma_ptr)
            .arg(&bias_ptr)
            .arg(&y_ptr)
            .arg(&sum_ptr)
            .arg(&mean_ptr)
            .arg(&invstd_ptr)
            .arg(&metadata_ptr)
            .arg(&rank_i)
            .arg(&groups_i)
            .arg(&norm_i)
            .arg(&has_bias);
        if is_half {
            builder
                .arg(&dense_skip)
                .arg(&gamma_is_half)
                .arg(&bias_is_half)
                .arg(&stat_is_half)
                .arg(&self.epsilon);
        } else {
            builder.arg(&self.epsilon);
        }
        // SAFETY: all pointers reference validated device buffers; metadata has
        // two rank-length u64 arrays describing the output shape and skip strides.
        let cfg = if use_skip_block {
            // Multi-warp block per row: `reduction_launch_config` sizes the
            // power-of-two thread count and the `red[tid]` dynamic shared memory.
            self.runtime.reduction_launch_config(
                &func,
                groups_u,
                SKIP_RMSNORM_BLOCK_THREADS,
                std::mem::size_of::<f32>() as u32,
            )?
        } else if is_half {
            LaunchConfig {
                grid_dim: (groups_u, 1, 1),
                block_dim: (32, 1, 1),
                shared_mem_bytes: 0,
            }
        } else {
            let preferred_threads = preferred_norm_block_threads(
                norm_size,
                self.runtime.capabilities().max_threads_per_block(),
            );
            self.runtime.reduction_launch_config(
                &func,
                groups_u,
                preferred_threads,
                std::mem::size_of::<f32>() as u32,
            )?
        };
        unsafe { builder.launch(cfg) }.map_err(|e| driver_err(&format!("launch {entry}"), e))?;
        // Capture-safety at query-width > 1 (speculative-decode M=K). The launch
        // grid is static (`groups_u` fixed for a fixed shape), no mid-kernel
        // sync / host read-back / device alloc-free happens on the hot path, and
        // the shape-keyed `SkipBroadcastMetadataCache` already rejects any
        // shape change (which includes a change in `num_groups`, since it keys on
        // the full input/skip shape) mid-capture — the same pre-warmed
        // cold-miss safety valve the Marlin repack cache uses. So a fixed,
        // pre-warmed M=K shape records and replays safely just like decode's
        // M=1; the earlier `num_groups == 1` restriction was conservative, not a
        // real capture hazard, and kept every batched (speculative-verify /
        // prefill) node declaring KernelCaptureUnsupported. BF16 staging binds
        // the admitted caller lane and verifies its real capture pin.
        Ok(true)
    }
}

impl Kernel for SkipSimplifiedLayerNormKernel {
    fn supports_metadata_output_shapes(&self) -> bool {
        self.private_rewrite
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if !self.private_rewrite {
            return Ok(None);
        }
        private_skip_rmsnorm_output_shapes(inputs).map(Some)
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.run(inputs, outputs, workspace)
    }
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        Ok(WorkspacePreparation::Ready(
            skip_norm_route(inputs, outputs, self.native_bf16_available)?.requirement(),
        ))
    }
    fn supports_strided_input(&self, _idx: usize) -> bool {
        false
    }
    fn device_graph_resources(&self) -> Vec<DeviceGraphResource> {
        let mut resources = Vec::with_capacity(1);
        if let Ok(metadata) = self.metadata.lock()
            && let Some(resource) = metadata.device_graph_resource()
        {
            resources.push(resource);
        }
        resources
    }
    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        if self.last_call_capture_safe.load(Ordering::Relaxed) {
            nxrt_ep_api::CaptureSupport::Supported
        } else {
            nxrt_ep_api::CaptureSupport::unsupported(
                "SkipSimplifiedLayerNormalization shape/dtype signature does not match the warmed capture signature (pre-warm the fixed M=K shape before capture)",
            )
        }
    }
}

fn private_skip_rmsnorm_output_shapes(inputs: &[TensorMetadata<'_>]) -> Result<Vec<Vec<usize>>> {
    if let [a, b, scale] = inputs
        && a.present
        && b.present
        && scale.present
        && a.shape == b.shape
        && let Some((width, leading)) = a.shape.split_last()
        && scale.shape == [*width]
    {
        return Ok(vec![
            a.shape.to_vec(),
            leading.to_vec(),
            leading.to_vec(),
            a.shape.to_vec(),
        ]);
    }
    Err(EpError::KernelFailed(
        "CUDA private residual RMSNorm requires equal residual shapes and a scale vector matching their last axis; rebuild from the original Add and RMSNormalization".into(),
    ))
}

// ─────────────────────────── SkipLayerNormalization ─────────────────────────

/// Factory reading `epsilon` (default 1e-5). SkipLayerNorm always normalizes the
/// last dimension (hidden size), so it takes no `axis`.
pub struct SkipLayerNormFactory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for SkipLayerNormFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let epsilon = node
            .attr("epsilon")
            .and_then(|a| a.as_float())
            .unwrap_or(1e-5);
        Ok(Box::new(SkipLayerNormKernel {
            epsilon,
            runtime: self.runtime.clone(),
            last_call_capture_safe: AtomicBool::new(false),
        }))
    }
}

/// Fused f32/f16/bf16 SkipLayerNormalization kernel (`com.microsoft`).
///
/// Inputs: `input`, `skip`, `gamma`, optional `beta`, optional `bias`.
/// Outputs: `output`, optional `mean`, optional `inv_std_var`, optional
/// `input_skip_bias_sum` (positional slots 1..=3).
#[derive(Debug)]
pub struct SkipLayerNormKernel {
    epsilon: f32,
    runtime: Arc<CudaRuntime>,
    last_call_capture_safe: AtomicBool,
}

impl SkipLayerNormKernel {
    fn run(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.last_call_capture_safe.store(false, Ordering::Relaxed);
        let op = "SkipLayerNormalization";
        if !(3..=5).contains(&inputs.len()) || outputs.is_empty() || outputs.len() > 4 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: expected 3-5 inputs (input, skip, gamma[, beta][, bias]) \
                 and 1-4 outputs, got {} and {}",
                inputs.len(),
                outputs.len()
            )));
        }
        let input = &inputs[0];
        let skip = &inputs[1];
        let gamma = &inputs[2];
        let beta = inputs.get(3);
        let bias = inputs.get(4);
        require_float_storage(op, "input", input.dtype)?;
        if skip.dtype != input.dtype || outputs[0].dtype != input.dtype {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: skip/output dtypes ({:?}/{:?}) must match input dtype {:?}",
                skip.dtype, outputs[0].dtype, input.dtype
            )));
        }
        require_param_for_activation(op, "gamma", input.dtype, gamma.dtype)?;
        require_contiguous(op, "input", input.is_contiguous())?;
        require_contiguous(op, "skip", skip.is_contiguous())?;
        require_contiguous(op, "gamma", gamma.is_contiguous())?;
        require_contiguous(op, "output", outputs[0].is_contiguous())?;

        let rank = input.shape.len();
        if rank == 0 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: input must have rank >= 1"
            )));
        }
        if skip.shape != input.shape {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: skip shape {:?} must equal input shape {:?}",
                skip.shape, input.shape
            )));
        }
        let norm_size = input.shape[rank - 1];
        let num_groups: usize = input.shape[..rank - 1].iter().product();
        if norm_size == 0 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: empty hidden (last) dimension"
            )));
        }
        if gamma.numel() != norm_size {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: gamma has {} elements, expected {norm_size} (hidden size)",
                gamma.numel()
            )));
        }
        let beta_ptr = optional_param_ptr(op, "beta", beta, norm_size, input.dtype)?;
        let bias_ptr = optional_param_ptr(op, "bias", bias, norm_size, input.dtype)?;
        if outputs[0].shape != input.shape {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: output shape {:?} must equal input shape {:?}",
                outputs[0].shape, input.shape
            )));
        }
        if num_groups == 0 {
            return Ok(());
        }
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            let elements = input.numel() as u64;
            let groups = num_groups as u64;
            let mut flops = elements
                .saturating_mul(8)
                .saturating_add(groups.saturating_mul(5));
            if beta_ptr != 0 {
                flops = flops.saturating_add(elements);
            }
            if bias_ptr != 0 {
                flops = flops.saturating_add(elements);
            }
            flops
        });

        let input_ptr = cuptr(input.data_ptr::<u8>() as *const c_void);
        let skip_ptr = cuptr(skip.data_ptr::<u8>() as *const c_void);
        let gamma_ptr = cuptr(gamma.data_ptr::<u8>() as *const c_void);
        let y_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);

        // Optional outputs: mean (slot 1), inv_std_var (slot 2) — length
        // num_groups; input_skip_bias_sum (slot 3) — length input.numel().
        let (mean_ptr, invstd_ptr, stat_dtype) =
            optional_stat_ptrs_typed(op, outputs, num_groups, input.dtype)?;
        let sum_ptr = optional_sum_ptr_typed(op, outputs, input.numel(), input.dtype)?;

        let (groups_u, norm_i) = (
            u32::try_from(num_groups).map_err(|_| dim_overflow(op, "num_groups", num_groups))?,
            i32::try_from(norm_size).map_err(|_| dim_overflow(op, "norm_size", norm_size))?,
        );
        let has_beta: i32 = i32::from(beta_ptr != 0);
        let has_bias: i32 = i32::from(bias_ptr != 0);
        let eps = self.epsilon;
        let dtype = storage_kind(input.dtype);
        let gamma_dtype = storage_kind(gamma.dtype);
        let beta_dtype = beta.map_or(dtype, |tensor| storage_kind(tensor.dtype));
        let bias_dtype = bias.map_or(dtype, |tensor| storage_kind(tensor.dtype));
        let stat_dtype_kind = storage_kind(stat_dtype);

        let func = self.runtime.nvrtc_function(
            SKIP_LAYERNORM_MODULE,
            SKIP_LAYERNORM_SRC,
            "skip_layernorm",
        )?;
        let cfg = self.runtime.reduction_launch_config(
            &func,
            groups_u,
            NORM_BLOCK,
            std::mem::size_of::<f32>() as u32,
        )?;
        let stream = self.runtime.stream();
        let mut builder = stream.launch_builder(&func);
        let groups_i = groups_u_i32(groups_u);
        builder
            .arg(&input_ptr)
            .arg(&skip_ptr)
            .arg(&gamma_ptr)
            .arg(&beta_ptr)
            .arg(&bias_ptr)
            .arg(&y_ptr)
            .arg(&sum_ptr)
            .arg(&mean_ptr)
            .arg(&invstd_ptr)
            .arg(&groups_i)
            .arg(&norm_i)
            .arg(&dtype)
            .arg(&gamma_dtype)
            .arg(&beta_dtype)
            .arg(&bias_dtype)
            .arg(&stat_dtype_kind)
            .arg(&has_beta)
            .arg(&has_bias)
            .arg(&eps);
        // SAFETY: `func` is the compiled skip-layernorm entry; argument list/ABI
        // match; each non-null pointer is a live device allocation sized as
        // validated (input/skip/output/sum: num_groups·norm_size; gamma/beta/
        // bias: norm_size; mean/invstd: num_groups).
        unsafe { builder.launch(cfg) }.map_err(|e| driver_err("launch skip_layernorm", e))?;
        // Kept single-group for capture on purpose: SkipLayerNorm normalizes the
        // hidden (last) axis per token, so the only captured phase (decode) is
        // always num_groups == 1 and a multi-group shape arises solely in the
        // uncaptured prefill. This kernel also carries no `NormCaptureSignature`
        // drift guard at all, so generalizing it would admit multi-group capture
        // with neither a decode benefit nor dtype/shape drift detection. Left
        // conservative by design.
        self.last_call_capture_safe
            .store(num_groups == 1, Ordering::Relaxed);
        Ok(())
    }
}

impl Kernel for SkipLayerNormKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs)
    }
    fn supports_strided_input(&self, _idx: usize) -> bool {
        false
    }
    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        if self.last_call_capture_safe.load(Ordering::Relaxed) {
            nxrt_ep_api::CaptureSupport::Supported
        } else {
            nxrt_ep_api::CaptureSupport::unsupported(
                "SkipLayerNormalization shape/dtype signature does not match the warmed single-group capture signature",
            )
        }
    }
}

// ───────────────────────────────── helpers ─────────────────────────────────

/// The kernels take `num_groups` as a signed `int`; convert the validated `u32`.
fn groups_u_i32(groups: u32) -> i32 {
    groups as i32
}

/// Resolve the optional per-group `Mean` (output slot 1) and `InvStdDev` (slot 2)
/// device pointers, validating f32 dtype and `num_groups` length when present.
fn skip_broadcast_metadata(input: &[usize], skip: &[usize]) -> Result<Vec<u64>> {
    let mut metadata = input.iter().map(|&dim| dim as u64).collect::<Vec<_>>();
    let contiguous = nxrt_ir::compute_contiguous_strides(skip)?;
    let leading = input.len() - skip.len();
    metadata.extend((0..input.len()).map(|axis| {
        if axis < leading || skip[axis - leading] == 1 {
            0
        } else {
            contiguous[axis - leading] as u64
        }
    }));
    Ok(metadata)
}

fn u64_bytes(values: &[u64]) -> &[u8] {
    // SAFETY: u64 is plain data and the byte slice retains the input lifetime.
    unsafe {
        std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
    }
}

fn optional_stat_ptrs(
    op: &str,
    outputs: &mut [TensorMut],
    num_groups: usize,
) -> Result<(CUdeviceptr, CUdeviceptr)> {
    let mean = optional_out_ptr(op, "Mean", outputs, 1, num_groups)?;
    let invstd = optional_out_ptr(op, "InvStdDev", outputs, 2, num_groups)?;
    Ok((mean, invstd))
}

fn storage_kind(dtype: DataType) -> i32 {
    match dtype {
        DataType::Float32 => 0,
        DataType::Float16 => 1,
        DataType::BFloat16 => 2,
        _ => unreachable!("normalization storage dtype must be validated before dispatch"),
    }
}

fn optional_stat_ptrs_typed(
    op: &str,
    outputs: &mut [TensorMut],
    num_groups: usize,
    dtype: DataType,
) -> Result<(CUdeviceptr, CUdeviceptr, DataType)> {
    // ORT's schema types `mean`/`inv_std_var` as float, but exporters commonly
    // emit these dangling training-only stats in the activation dtype. Accept
    // either and tell the kernel which storage to write.
    let mut stat_dtype = DataType::Float32;
    for idx in [1, 2] {
        if let Some(t) = outputs.get(idx).filter(|output| !output.is_absent()) {
            if t.dtype != DataType::Float32 && t.dtype != dtype {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep {op}: stat output {idx} dtype {:?} must be Float32 or the input dtype {dtype:?}",
                    t.dtype
                )));
            }
            stat_dtype = t.dtype;
        }
    }
    if let (Some(mean), Some(invstd)) = (
        outputs.get(1).filter(|output| !output.is_absent()),
        outputs.get(2).filter(|output| !output.is_absent()),
    ) && mean.dtype != invstd.dtype
    {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep {op}: Mean dtype {:?} and InvStdDev dtype {:?} must match",
            mean.dtype, invstd.dtype
        )));
    }
    let mean = optional_out_ptr_typed(op, "Mean", outputs, 1, num_groups, stat_dtype)?;
    let invstd = optional_out_ptr_typed(op, "InvStdDev", outputs, 2, num_groups, stat_dtype)?;
    Ok((mean, invstd, stat_dtype))
}

fn optional_sum_ptr_typed(
    op: &str,
    outputs: &mut [TensorMut],
    expect: usize,
    dtype: DataType,
) -> Result<CUdeviceptr> {
    match outputs.get_mut(3).filter(|output| !output.is_absent()) {
        None => Ok(0),
        Some(t) => {
            if t.dtype != dtype {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep {op}: input_skip_bias_sum dtype {:?} must match input dtype {dtype:?}",
                    t.dtype
                )));
            }
            if t.numel() != expect {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep {op}: input_skip_bias_sum has {} elements, expected {expect}",
                    t.numel()
                )));
            }
            Ok(cuptr(t.data_ptr_mut::<u8>() as *const c_void))
        }
    }
}

fn optional_out_ptr_typed(
    op: &str,
    name: &str,
    outputs: &mut [TensorMut],
    idx: usize,
    expect: usize,
    dtype: DataType,
) -> Result<CUdeviceptr> {
    match outputs.get_mut(idx).filter(|output| !output.is_absent()) {
        None => Ok(0),
        Some(t) => {
            if t.dtype != dtype {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep {op}: {name} dtype {:?} must match input dtype {dtype:?}",
                    t.dtype
                )));
            }
            if t.numel() != expect {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep {op}: {name} has {} elements, expected {expect}",
                    t.numel()
                )));
            }
            Ok(cuptr(t.data_ptr_mut::<u8>() as *const c_void))
        }
    }
}

fn optional_param_ptr(
    op: &str,
    name: &str,
    tensor: Option<&TensorView>,
    expect: usize,
    activation_dtype: DataType,
) -> Result<CUdeviceptr> {
    match tensor {
        None => Ok(0),
        Some(tensor) => {
            require_param_for_activation(op, name, activation_dtype, tensor.dtype)?;
            require_contiguous(op, name, tensor.is_contiguous())?;
            if tensor.numel() != expect {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep {op}: {name} has {} elements, expected {expect}",
                    tensor.numel()
                )));
            }
            Ok(cuptr(tensor.data_ptr::<u8>() as *const c_void))
        }
    }
}

fn optional_out_ptr(
    op: &str,
    name: &str,
    outputs: &mut [TensorMut],
    idx: usize,
    expect: usize,
) -> Result<CUdeviceptr> {
    match outputs.get_mut(idx).filter(|output| !output.is_absent()) {
        None => Ok(0),
        Some(t) => {
            require_f32(op, name, t.dtype)?;
            if t.numel() != expect {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep {op}: {name} has {} elements, expected {expect}",
                    t.numel()
                )));
            }
            Ok(cuptr(t.data_ptr_mut::<u8>() as *const c_void))
        }
    }
}

/// Optional length-`expect` input vector accepting either f16 or f32 (used by
/// the half normalization paths, which pass a per-tensor `*_is_half` flag).
fn optional_norm_vec_ptr(
    op: &str,
    name: &str,
    t: Option<&TensorView>,
    expect: usize,
    allow_half: bool,
) -> Result<CUdeviceptr> {
    match t {
        None => Ok(0),
        Some(v) => {
            if allow_half {
                require_f16_or_f32(op, name, v.dtype)?;
            } else {
                require_f32(op, name, v.dtype)?;
            }
            require_contiguous(op, name, v.is_contiguous())?;
            if v.numel() != expect {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep {op}: {name} has {} elements, expected {expect}",
                    v.numel()
                )));
            }
            Ok(cuptr(v.data_ptr::<u8>() as *const c_void))
        }
    }
}

/// Optional per-group stat output (Mean/InvStdDev) accepting f16 or f32. Half
/// graphs frequently declare these unused outputs in the model's activation
/// dtype; the kernel narrows the stat write to match.
fn optional_half_stat_ptr(
    op: &str,
    name: &str,
    outputs: &mut [TensorMut],
    idx: usize,
    expect: usize,
) -> Result<CUdeviceptr> {
    match outputs.get_mut(idx).filter(|output| !output.is_absent()) {
        None => Ok(0),
        Some(t) => {
            require_f16_or_f32(op, name, t.dtype)?;
            if t.numel() != expect {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep {op}: {name} has {} elements, expected {expect}",
                    t.numel()
                )));
            }
            Ok(cuptr(t.data_ptr_mut::<u8>() as *const c_void))
        }
    }
}

/// Optional per-group stat output (Mean/InvStdDev) accepting bf16 or f32. The
/// bf16 skip-RMSNorm path declares these unused outputs in the model's bf16
/// activation dtype; the kernel narrows the stat write to match.
fn optional_bf16_stat_ptr(
    op: &str,
    name: &str,
    outputs: &mut [TensorMut],
    idx: usize,
    expect: usize,
) -> Result<CUdeviceptr> {
    match outputs.get_mut(idx).filter(|output| !output.is_absent()) {
        None => Ok(0),
        Some(t) => {
            if !matches!(t.dtype, DataType::BFloat16 | DataType::Float32) {
                return Err(not_implemented(format!(
                    "{op} with {name} dtype {:?} (expected bf16 or f32)",
                    t.dtype
                )));
            }
            if t.numel() != expect {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep {op}: {name} has {} elements, expected {expect}",
                    t.numel()
                )));
            }
            Ok(cuptr(t.data_ptr_mut::<u8>() as *const c_void))
        }
    }
}

#[cfg(test)]
mod tests {
    use half::{bf16, f16};
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, ExecutionProvider};
    use nxrt_ir::{DeviceId, compute_contiguous_strides};

    use super::*;
    use crate::CudaExecutionProvider;

    #[test]
    fn private_residual_rmsnorm_sizes_outputs_at_each_batch() {
        let dtype = DataType::BFloat16;
        let scale = TensorMetadata::new(DataType::Float32, &[16], true);
        for batch in [1, 7] {
            let shape = [batch, 3, 16];
            let inputs = [
                TensorMetadata::new(dtype, &shape, true),
                TensorMetadata::new(dtype, &shape, true),
                scale.clone(),
            ];
            assert_eq!(
                private_skip_rmsnorm_output_shapes(&inputs).unwrap(),
                vec![
                    shape.to_vec(),
                    vec![batch, 3],
                    vec![batch, 3],
                    shape.to_vec()
                ],
            );
        }
        let inputs = [
            TensorMetadata::new(dtype, &[2, 3, 16], true),
            TensorMetadata::new(dtype, &[1, 3, 16], true),
            scale,
        ];
        assert!(private_skip_rmsnorm_output_shapes(&inputs).is_err());
    }

    #[test]
    fn skip_metadata_preserves_dimensions_and_right_aligned_broadcast_strides() {
        assert_eq!(
            skip_broadcast_metadata(&[1, 2, 4], &[2, 1])
                .expect("fixture shape has representable contiguous strides"),
            [1, 2, 4, 0, 1, 0]
        );
        assert_eq!(
            skip_broadcast_metadata(&[2, 1, 4], &[1, 4])
                .expect("fixture shape has representable contiguous strides"),
            [2, 1, 4, 0, 0, 1]
        );
        assert_eq!(
            skip_broadcast_metadata(&[2, 3], &[])
                .expect("fixture shape has representable contiguous strides"),
            [2, 3, 0, 0]
        );
    }

    #[test]
    fn skip_layer_norm_optional_outputs_ignore_absent_storage_dtypes() {
        let tensor_shape = [2usize, 4];
        let tensor_strides = [4i64, 1];
        let stat_shape = [2usize];
        let stat_strides = [1i64];
        let mut output = [0u8; 16];
        let mut mean = [0u8; 4];
        let mut invstd_scratch = [0u8; 8];
        let mut sum_scratch = [0u8; 16];
        let mut outputs = [
            TensorMut::new(
                DevicePtrMut(output.as_mut_ptr().cast()),
                DataType::Float16,
                &tensor_shape,
                &tensor_strides,
                DeviceId::cpu(),
            ),
            TensorMut::new(
                DevicePtrMut(mean.as_mut_ptr().cast()),
                DataType::Float16,
                &stat_shape,
                &stat_strides,
                DeviceId::cpu(),
            ),
            TensorMut::new(
                DevicePtrMut(invstd_scratch.as_mut_ptr().cast()),
                DataType::Float32,
                &stat_shape,
                &stat_strides,
                DeviceId::cpu(),
            )
            .mark_absent(),
            TensorMut::new(
                DevicePtrMut(sum_scratch.as_mut_ptr().cast()),
                DataType::Float16,
                &tensor_shape,
                &tensor_strides,
                DeviceId::cpu(),
            )
            .mark_absent(),
        ];

        let (mean_ptr, invstd_ptr, stat_dtype) =
            optional_stat_ptrs_typed("SkipLayerNormalization", &mut outputs, 2, DataType::Float16)
                .expect(
                    "an absent Float32 statistic must not conflict with a present f16 statistic",
                );
        assert_ne!(mean_ptr, 0);
        assert_eq!(invstd_ptr, 0);
        assert_eq!(stat_dtype, DataType::Float16);
        assert_eq!(
            optional_sum_ptr_typed(
                "SkipLayerNormalization",
                &mut outputs,
                tensor_shape.iter().product(),
                DataType::Float16,
            )
            .expect("an absent residual-sum slot must not expose scratch storage"),
            0
        );
    }

    #[test]
    fn sources_expose_their_entry_points() {
        assert!(LAYERNORM_SRC.contains("layernorm_f32"));
        assert!(LAYERNORM_SRC.contains("layernorm_f16"));
        assert!(LAYERNORM_SRC.contains("layernorm_bf16"));
        assert!(RMSNORM_SRC.contains("rmsnorm_f32"));
        assert!(RMSNORM_SRC.contains("rmsnorm_f16"));
        assert!(RMSNORM_SRC.contains("rmsnorm_bf16"));
        assert!(SKIP_LAYERNORM_SRC.contains("skip_layernorm"));
        assert!(SKIP_LAYERNORM_SRC.contains("__half"));
        assert!(SKIP_LAYERNORM_SRC.contains("__nv_bfloat16"));
        assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_f32"));
        assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_bf16"));
        assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_f32_dense"));
        assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_f16"));
        assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_f16_warp_half4"));
        assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_f16_block_half4"));
        assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_f16_block_half4_warp"));
        assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_f32_warp"));
        assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_f32_dense_warp"));
        assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_bf16_warp"));
        assert!(SKIP_RMSNORM_SRC.contains("skip_rmsnorm_warp_tail"));
    }

    #[test]
    fn norm_dispatch_preserves_existing_entries_and_adds_bf16() {
        assert_eq!(layernorm_entry(DataType::Float16), "layernorm_f16");
        assert_eq!(layernorm_entry(DataType::Float32), "layernorm_f32");
        assert_eq!(layernorm_entry(DataType::BFloat16), "layernorm_bf16");
        assert_eq!(rmsnorm_entry(DataType::Float16), "rmsnorm_f16");
        assert_eq!(rmsnorm_entry(DataType::Float32), "rmsnorm_f32");
        assert_eq!(rmsnorm_entry(DataType::BFloat16), "rmsnorm_bf16");
    }

    #[test]
    fn norm_block_width_respects_shape_and_device_limit() {
        assert_eq!(preferred_norm_block_threads(3584, 1024), 256);
        assert_eq!(preferred_norm_block_threads(96, 1024), 128);
        assert_eq!(preferred_norm_block_threads(3584, 128), 128);
        assert_eq!(preferred_norm_block_threads(17, 1024), 32);
    }

    #[test]
    fn norm_block_widens_only_when_the_grid_cannot_fill_the_device() {
        // Decode: one group, so 107 of an A100's 108 SMs sit idle no matter how
        // the block is sized. Spend the row on threads instead of leaving a
        // 6656-wide reduction at 26 elements per thread.
        assert_eq!(norm_block_threads(6656, 1, 108, 1024), 1024);
        // Prefill: the grid already covers the device, so widening would only
        // trade block parallelism for thread parallelism. Stay where we were.
        assert_eq!(norm_block_threads(6656, 108, 108, 1024), NORM_BLOCK);
        assert_eq!(norm_block_threads(6656, 4096, 108, 1024), NORM_BLOCK);
        // Exactly one block per SM is already "full": the boundary is inclusive
        // on the non-widening side.
        assert_eq!(norm_block_threads(6656, 107, 108, 1024), 1024);
    }

    #[test]
    fn norm_block_never_exceeds_what_the_shape_or_the_device_can_use() {
        // A narrow row cannot use more threads than it has elements, starved or
        // not: qk-norm at head_dim 128 stays at 128 even with 107 idle SMs.
        assert_eq!(norm_block_threads(128, 32, 108, 1024), 128);
        assert_eq!(norm_block_threads(17, 1, 108, 1024), 32);
        // A device that refuses 1024-thread blocks caps the widening.
        assert_eq!(norm_block_threads(6656, 1, 108, 512), 512);
        // Non-power-of-two device limits round down, since the block tree halves.
        assert_eq!(norm_block_threads(6656, 1, 108, 768), 512);
        // A device reporting no SM count must not divide by zero or widen wildly.
        assert_eq!(norm_block_threads(6656, 1, 0, 1024), NORM_BLOCK);
    }

    fn skip_rmsnorm_residuals(hidden: usize) -> (Vec<f16>, Vec<f16>) {
        let residual = (0..hidden)
            .map(|index| {
                let input = f16::from_f32(((index * 37 % 101) as f32 - 50.0) / 31.0);
                let skip = f16::from_f32(((index * 17 % 67) as f32 - 33.0) / 47.0);
                let bias = f16::from_f32(((index * 11 % 29) as f32 - 14.0) / 113.0);
                f16::from_f32(input.to_f32() + skip.to_f32() + bias.to_f32())
            })
            .collect();
        let gamma = (0..hidden)
            .map(|index| f16::from_f32(0.75 + (index * 13 % 41) as f32 / 64.0))
            .collect();
        (residual, gamma)
    }

    fn normalize_f16(residual: &[f16], gamma: &[f16], sum_squares: f32) -> Vec<f16> {
        let inv_std = 1.0 / (sum_squares / residual.len() as f32 + 1e-5).sqrt();
        residual
            .iter()
            .zip(gamma)
            .map(|(residual, gamma)| f16::from_f32(residual.to_f32() * inv_std * gamma.to_f32()))
            .collect()
    }

    fn previous_shared_tree_skip_rmsnorm(residual: &[f16], gamma: &[f16]) -> Vec<f16> {
        let mut lanes = [0.0f32; NORM_BLOCK as usize];
        for (lane, sum) in lanes.iter_mut().enumerate() {
            for value in residual.iter().skip(lane).step_by(NORM_BLOCK as usize) {
                let value = value.to_f32();
                *sum += value * value;
            }
        }
        let mut offset = lanes.len() / 2;
        while offset > 0 {
            for lane in 0..offset {
                lanes[lane] += lanes[lane + offset];
            }
            offset /= 2;
        }
        normalize_f16(residual, gamma, lanes[0])
    }

    fn generic_warp_shuffle_skip_rmsnorm(residual: &[f16], gamma: &[f16]) -> Vec<f16> {
        let mut lanes = [0.0f32; 32];
        let pairs = residual.len() / 2;
        for (lane, sum) in lanes.iter_mut().enumerate() {
            for pair in (lane..pairs).step_by(32) {
                let first = residual[pair * 2].to_f32();
                let second = residual[pair * 2 + 1].to_f32();
                *sum += first * first;
                *sum += second * second;
            }
        }
        if !residual.len().is_multiple_of(2) {
            let tail = residual[residual.len() - 1].to_f32();
            lanes[0] += tail * tail;
        }
        let mut offset = 16;
        while offset > 0 {
            let previous = lanes;
            for lane in 0..(32 - offset) {
                lanes[lane] += previous[lane + offset];
            }
            offset /= 2;
        }
        normalize_f16(residual, gamma, lanes[0])
    }

    fn half4_warp_skip_rmsnorm(residual: &[f16], gamma: &[f16]) -> Vec<f16> {
        assert!(
            residual
                .len()
                .is_multiple_of(SKIP_RMSNORM_WARP_HALF4_MULTIPLE)
        );
        let mut lanes = [0.0f32; 32];
        let chunks_per_lane = residual.len() / SKIP_RMSNORM_WARP_HALF4_MULTIPLE;
        for (lane, sum) in lanes.iter_mut().enumerate() {
            let mut ss0 = 0.0f32;
            let mut ss1 = 0.0f32;
            let mut ss2 = 0.0f32;
            let mut ss3 = 0.0f32;
            for item in 0..chunks_per_lane {
                let base = (lane + item * 32) * 4;
                let value0 = residual[base].to_f32();
                let value1 = residual[base + 1].to_f32();
                let value2 = residual[base + 2].to_f32();
                let value3 = residual[base + 3].to_f32();
                ss0 += value0 * value0;
                ss1 += value1 * value1;
                ss2 += value2 * value2;
                ss3 += value3 * value3;
            }
            *sum = (ss0 + ss1) + (ss2 + ss3);
        }
        let mut offset = 16;
        while offset > 0 {
            let previous = lanes;
            for lane in 0..(32 - offset) {
                lanes[lane] += previous[lane + offset];
            }
            offset /= 2;
        }
        normalize_f16(residual, gamma, lanes[0])
    }

    fn fixed_seven_half4_warp_skip_rmsnorm(residual: &[f16; 896], gamma: &[f16; 896]) -> Vec<f16> {
        let mut lanes = [0.0f32; 32];
        for (lane, sum) in lanes.iter_mut().enumerate() {
            let mut ss0 = 0.0f32;
            let mut ss1 = 0.0f32;
            let mut ss2 = 0.0f32;
            let mut ss3 = 0.0f32;
            for item in 0..7 {
                let base = (lane + item * 32) * 4;
                let value0 = residual[base].to_f32();
                let value1 = residual[base + 1].to_f32();
                let value2 = residual[base + 2].to_f32();
                let value3 = residual[base + 3].to_f32();
                ss0 += value0 * value0;
                ss1 += value1 * value1;
                ss2 += value2 * value2;
                ss3 += value3 * value3;
            }
            *sum = (ss0 + ss1) + (ss2 + ss3);
        }
        let mut offset = 16;
        while offset > 0 {
            let previous = lanes;
            for lane in 0..(32 - offset) {
                lanes[lane] += previous[lane + offset];
            }
            offset /= 2;
        }
        normalize_f16(residual, gamma, lanes[0])
    }

    #[test]
    fn warp_shuffle_skip_rmsnorm_matches_shared_tree_for_hidden_and_tail_sizes() {
        for hidden in [896, 1024, 2048, 4096, 5120] {
            let (residual, gamma) = skip_rmsnorm_residuals(hidden);
            let previous = previous_shared_tree_skip_rmsnorm(&residual, &gamma);
            let warp = half4_warp_skip_rmsnorm(&residual, &gamma);
            let max_error = previous
                .iter()
                .zip(&warp)
                .map(|(previous, warp)| (previous.to_f32() - warp.to_f32()).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_error <= 2.0e-3,
                "hidden={hidden} shared-tree/warp max fp16 error {max_error}"
            );
        }

        let hidden = 900;
        let (residual, gamma) = skip_rmsnorm_residuals(hidden);
        let previous = previous_shared_tree_skip_rmsnorm(&residual, &gamma);
        let generic = generic_warp_shuffle_skip_rmsnorm(&residual, &gamma);
        let max_error = previous
            .iter()
            .zip(&generic)
            .map(|(previous, generic)| (previous.to_f32() - generic.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_error <= 2.0e-3,
            "hidden={hidden} shared-tree/generic max fp16 error {max_error}"
        );
    }

    #[test]
    fn fp16_skip_rmsnorm_warp_selection_is_structural() {
        for hidden in [128, 256, 512, 896, 1024, 2048, 4096, 5120] {
            let selection = select_skip_rmsnorm_variant(true, true, hidden, false, true);
            assert_eq!(
                selection.variant,
                SkipRmsnormVariant::F16WarpHalf4,
                "hidden={hidden}: {}",
                selection.reason
            );
            assert!(selection.reason.contains("hidden%128==0"));
        }

        let tail = select_skip_rmsnorm_variant(true, true, 900, false, true);
        assert_eq!(tail.variant, SkipRmsnormVariant::F16Generic);
        assert!(tail.reason.contains("hidden%128==0"));
    }

    #[test]
    fn generalized_half4_warp_is_bit_identical_for_hidden_896() {
        let (residual, gamma) = skip_rmsnorm_residuals(896);
        let residual: [f16; 896] = residual.try_into().unwrap();
        let gamma: [f16; 896] = gamma.try_into().unwrap();
        let fixed = fixed_seven_half4_warp_skip_rmsnorm(&residual, &gamma);
        let generalized = half4_warp_skip_rmsnorm(&residual, &gamma);
        assert_eq!(
            fixed
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>(),
            generalized
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        );
    }

    fn f16_bytes(values: &[f16]) -> &[u8] {
        // SAFETY: f16 is plain two-byte data and the byte slice retains the input lifetime.
        unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
        }
    }

    fn run_fp16_skip_rmsnorm_gpu(
        ep: &CudaExecutionProvider,
        hidden: usize,
    ) -> (Vec<f16>, Vec<f16>, Vec<f16>) {
        let shape = [1, hidden];
        let strides = compute_contiguous_strides(&shape)
            .expect("fixture shape has representable contiguous strides");
        let gamma_shape = [hidden];
        let gamma_strides = compute_contiguous_strides(&gamma_shape)
            .expect("fixture shape has representable contiguous strides");
        let input = (0..hidden)
            .map(|index| f16::from_f32(((index * 37 % 101) as f32 - 50.0) / 31.0))
            .collect::<Vec<_>>();
        let skip = (0..hidden)
            .map(|index| f16::from_f32(((index * 17 % 67) as f32 - 33.0) / 47.0))
            .collect::<Vec<_>>();
        let gamma = (0..hidden)
            .map(|index| f16::from_f32(0.75 + (index * 13 % 41) as f32 / 64.0))
            .collect::<Vec<_>>();
        let residual = input
            .iter()
            .zip(&skip)
            .map(|(input, skip)| f16::from_f32(input.to_f32() + skip.to_f32()))
            .collect::<Vec<_>>();

        let input_buffer = ep
            .allocate(hidden * std::mem::size_of::<f16>(), 256)
            .unwrap();
        let skip_buffer = ep
            .allocate(hidden * std::mem::size_of::<f16>(), 256)
            .unwrap();
        let gamma_buffer = ep
            .allocate(hidden * std::mem::size_of::<f16>(), 256)
            .unwrap();
        let mut output_buffer = ep
            .allocate(hidden * std::mem::size_of::<f16>(), 256)
            .unwrap();
        let runtime = ep.runtime();
        unsafe {
            runtime
                .htod(f16_bytes(&input), cuptr(input_buffer.as_ptr()))
                .unwrap();
            runtime
                .htod(f16_bytes(&skip), cuptr(skip_buffer.as_ptr()))
                .unwrap();
            runtime
                .htod(f16_bytes(&gamma), cuptr(gamma_buffer.as_ptr()))
                .unwrap();
        }

        {
            let inputs = [
                TensorView::new(
                    DevicePtr(input_buffer.as_ptr()),
                    DataType::Float16,
                    &shape,
                    &strides,
                    ep.device_id(),
                ),
                TensorView::new(
                    DevicePtr(skip_buffer.as_ptr()),
                    DataType::Float16,
                    &shape,
                    &strides,
                    ep.device_id(),
                ),
                TensorView::new(
                    DevicePtr(gamma_buffer.as_ptr()),
                    DataType::Float16,
                    &gamma_shape,
                    &gamma_strides,
                    ep.device_id(),
                ),
            ];
            let output = TensorMut::new(
                DevicePtrMut(output_buffer.as_mut_ptr()),
                DataType::Float16,
                &shape,
                &strides,
                ep.device_id(),
            );
            let kernel = SkipSimplifiedLayerNormKernel {
                epsilon: 1e-5,
                runtime: runtime.clone(),
                metadata: Mutex::new(SkipBroadcastMetadataCache::new(runtime.clone())),
                private_rewrite: false,
                native_bf16_available: runtime
                    .require_nvrtc_half_headers("SkipSimplifiedLayerNormalization")
                    .is_ok(),
                last_call_capture_safe: AtomicBool::new(false),
            };
            kernel.run(&inputs, &mut [output], None).unwrap();
        }

        let mut output_bytes = vec![0u8; hidden * std::mem::size_of::<f16>()];
        unsafe {
            runtime
                .dtoh(&mut output_bytes, cuptr(output_buffer.as_ptr()))
                .unwrap();
        }
        let output = output_bytes
            .chunks_exact(2)
            .map(|raw| f16::from_bits(u16::from_ne_bytes(raw.try_into().unwrap())))
            .collect();
        ep.deallocate(input_buffer).unwrap();
        ep.deallocate(skip_buffer).unwrap();
        ep.deallocate(gamma_buffer).unwrap();
        ep.deallocate(output_buffer).unwrap();
        (output, residual, gamma)
    }

    fn f32_bytes(values: &[f32]) -> &[u8] {
        // SAFETY: f32 is plain-old-data; reinterpreting as bytes is sound.
        unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
        }
    }

    #[test]
    fn fp32_dense_skip_rmsnorm_matches_reference_and_optional_outputs() {
        let Ok(ep) = CudaExecutionProvider::new(0) else {
            eprintln!("skipping fp32 dense skip RMSNorm test: CUDA unavailable");
            return;
        };
        let hidden = 3584usize;
        let shape = [1, hidden];
        let strides = compute_contiguous_strides(&shape)
            .expect("fixture shape has representable contiguous strides");
        let gamma_shape = [hidden];
        let gamma_strides = compute_contiguous_strides(&gamma_shape)
            .expect("fixture shape has representable contiguous strides");
        let stat_shape = [1usize];
        let stat_strides = [1i64];
        let input = (0..hidden)
            .map(|index| ((index * 37 % 101) as f32 - 50.0) / 31.0)
            .collect::<Vec<_>>();
        let skip = (0..hidden)
            .map(|index| ((index * 17 % 67) as f32 - 33.0) / 47.0)
            .collect::<Vec<_>>();
        let gamma = (0..hidden)
            .map(|index| 0.75 + (index * 13 % 41) as f32 / 64.0)
            .collect::<Vec<_>>();
        let residual = input
            .iter()
            .zip(&skip)
            .map(|(input, skip)| input + skip)
            .collect::<Vec<_>>();
        let sum_squares = residual.iter().fold(0.0f64, |sum, value| {
            sum + f64::from(*value) * f64::from(*value)
        });
        let inverse_standard_deviation =
            (sum_squares / hidden as f64 + 1e-5f64).sqrt().recip() as f32;

        let allocate = |elements: usize| {
            ep.allocate(elements * std::mem::size_of::<f32>(), 256)
                .unwrap()
        };
        let input_buffer = allocate(hidden);
        let skip_buffer = allocate(hidden);
        let gamma_buffer = allocate(hidden);
        let mut output_buffer = allocate(hidden);
        let mut mean_buffer = allocate(1);
        let mut inverse_standard_deviation_buffer = allocate(1);
        let mut sum_buffer = allocate(hidden);
        let runtime = ep.runtime();
        unsafe {
            runtime
                .htod(f32_bytes(&input), cuptr(input_buffer.as_ptr()))
                .unwrap();
            runtime
                .htod(f32_bytes(&skip), cuptr(skip_buffer.as_ptr()))
                .unwrap();
            runtime
                .htod(f32_bytes(&gamma), cuptr(gamma_buffer.as_ptr()))
                .unwrap();
        }
        let inputs = [
            TensorView::new(
                DevicePtr(input_buffer.as_ptr()),
                DataType::Float32,
                &shape,
                &strides,
                ep.device_id(),
            ),
            TensorView::new(
                DevicePtr(skip_buffer.as_ptr()),
                DataType::Float32,
                &shape,
                &strides,
                ep.device_id(),
            ),
            TensorView::new(
                DevicePtr(gamma_buffer.as_ptr()),
                DataType::Float32,
                &gamma_shape,
                &gamma_strides,
                ep.device_id(),
            ),
        ];
        let mut outputs = [
            TensorMut::new(
                DevicePtrMut(output_buffer.as_mut_ptr()),
                DataType::Float32,
                &shape,
                &strides,
                ep.device_id(),
            ),
            TensorMut::new(
                DevicePtrMut(mean_buffer.as_mut_ptr()),
                DataType::Float32,
                &stat_shape,
                &stat_strides,
                ep.device_id(),
            ),
            TensorMut::new(
                DevicePtrMut(inverse_standard_deviation_buffer.as_mut_ptr()),
                DataType::Float32,
                &stat_shape,
                &stat_strides,
                ep.device_id(),
            ),
            TensorMut::new(
                DevicePtrMut(sum_buffer.as_mut_ptr()),
                DataType::Float32,
                &shape,
                &strides,
                ep.device_id(),
            ),
        ];
        let kernel = SkipSimplifiedLayerNormKernel {
            epsilon: 1e-5,
            runtime: runtime.clone(),
            metadata: Mutex::new(SkipBroadcastMetadataCache::new(runtime.clone())),
            private_rewrite: false,
            native_bf16_available: runtime
                .require_nvrtc_half_headers("SkipSimplifiedLayerNormalization")
                .is_ok(),
            last_call_capture_safe: AtomicBool::new(false),
        };
        kernel.run(&inputs, &mut outputs, None).unwrap();
        runtime.synchronize().unwrap();

        let mut output = vec![0.0f32; hidden];
        let mut mean = [f32::NAN];
        let mut got_inverse_standard_deviation = [f32::NAN];
        let mut sum = vec![0.0f32; hidden];
        unsafe {
            runtime
                .dtoh(f32_bytes_mut(&mut output), cuptr(output_buffer.as_ptr()))
                .unwrap();
            runtime
                .dtoh(f32_bytes_mut(&mut mean), cuptr(mean_buffer.as_ptr()))
                .unwrap();
            runtime
                .dtoh(
                    f32_bytes_mut(&mut got_inverse_standard_deviation),
                    cuptr(inverse_standard_deviation_buffer.as_ptr()),
                )
                .unwrap();
            runtime
                .dtoh(f32_bytes_mut(&mut sum), cuptr(sum_buffer.as_ptr()))
                .unwrap();
        }
        assert_eq!(mean[0], 0.0);
        assert_eq!(sum, residual);
        assert!((got_inverse_standard_deviation[0] - inverse_standard_deviation).abs() < 2e-6);
        for index in 0..hidden {
            let reference = residual[index] * inverse_standard_deviation * gamma[index];
            assert!(
                (output[index] - reference).abs() < 2e-5,
                "output mismatch at {index}: {} vs {reference}",
                output[index]
            );
        }
        for buffer in [
            input_buffer,
            skip_buffer,
            gamma_buffer,
            output_buffer,
            mean_buffer,
            inverse_standard_deviation_buffer,
            sum_buffer,
        ] {
            ep.deallocate(buffer).unwrap();
        }
    }

    /// Byte-exactness gate for the native bf16 fused Skip-RMSNorm: its output and
    /// residual sum must be bit-identical to the standalone decode path
    /// (`Add(bf16)` then `rmsnorm_bf16`) that `optimizer.rs` folds away. This is
    /// the numeric contract Chew gates: the fold only fires because the fused
    /// kernel rounds the residual sum to bf16 before the RMS reduction and reuses
    /// the identical block-tree summation, so no greedy token can diverge.
    fn assert_bf16_skip_byte_exact(gamma_bf16: bool, stat_dtypes: [DataType; 2]) {
        let Ok(ep) = CudaExecutionProvider::new(0) else {
            eprintln!("skipping bf16 skip RMSNorm byte-exactness test: CUDA unavailable");
            return;
        };
        let hidden = 6656usize; // Muse-Glimmer-30B hidden size.
        let shape = [1usize, hidden];
        let strides = compute_contiguous_strides(&shape)
            .expect("fixture shape has representable contiguous strides");
        let gamma_shape = [hidden];
        let gamma_strides = compute_contiguous_strides(&gamma_shape)
            .expect("fixture shape has representable contiguous strides");
        let runtime = ep.runtime();

        let input: Vec<bf16> = (0..hidden)
            .map(|i| bf16::from_f32(((i * 37 % 101) as f32 - 50.0) / 31.0))
            .collect();
        let skip: Vec<bf16> = (0..hidden)
            .map(|i| bf16::from_f32(((i * 17 % 67) as f32 - 33.0) / 47.0))
            .collect();
        // gamma as f32 values; uploaded as bf16 or f32 depending on the case.
        let gamma_f32: Vec<f32> = (0..hidden)
            .map(|i| 0.75 + (i * 13 % 41) as f32 / 64.0)
            .collect();

        // Standalone reference: `Add(bf16)` rounds each residual, then
        // `rmsnorm_bf16` normalizes it. Both are the exact production kernels.
        let residual_ref: Vec<bf16> = input
            .iter()
            .zip(&skip)
            .map(|(a, b)| bf16::from_f32(a.to_f32() + b.to_f32()))
            .collect();

        let bytes = std::mem::size_of_val(input.as_slice());
        let gamma_bytes = if gamma_bf16 {
            hidden * std::mem::size_of::<bf16>()
        } else {
            hidden * std::mem::size_of::<f32>()
        };
        let input_buffer = ep.allocate(bytes, 256).unwrap();
        let skip_buffer = ep.allocate(bytes, 256).unwrap();
        let residual_buffer = ep.allocate(bytes, 256).unwrap();
        let gamma_buffer = ep.allocate(gamma_bytes, 256).unwrap();
        let mut ref_out_buffer = ep.allocate(bytes, 256).unwrap();
        let mut y_buffer = ep.allocate(bytes, 256).unwrap();
        let mut sum_buffer = ep.allocate(bytes, 256).unwrap();
        let mut mean_buffer = ep.allocate(std::mem::size_of::<f32>(), 256).unwrap();
        let mut invstd_buffer = ep.allocate(std::mem::size_of::<f32>(), 256).unwrap();

        unsafe {
            runtime
                .htod(&f32::NAN.to_ne_bytes(), cuptr(mean_buffer.as_ptr()))
                .unwrap();
            runtime
                .htod(&f32::NAN.to_ne_bytes(), cuptr(invstd_buffer.as_ptr()))
                .unwrap();
        }
        let gamma_bf16_vec: Vec<bf16> = gamma_f32.iter().map(|v| bf16::from_f32(*v)).collect();
        unsafe {
            runtime
                .htod(bf16_bytes(&input), cuptr(input_buffer.as_ptr()))
                .unwrap();
            runtime
                .htod(bf16_bytes(&skip), cuptr(skip_buffer.as_ptr()))
                .unwrap();
            runtime
                .htod(bf16_bytes(&residual_ref), cuptr(residual_buffer.as_ptr()))
                .unwrap();
            if gamma_bf16 {
                runtime
                    .htod(bf16_bytes(&gamma_bf16_vec), cuptr(gamma_buffer.as_ptr()))
                    .unwrap();
            } else {
                runtime
                    .htod(f32_bytes(&gamma_f32), cuptr(gamma_buffer.as_ptr()))
                    .unwrap();
            }
        }

        let gamma_dtype = if gamma_bf16 {
            DataType::BFloat16
        } else {
            DataType::Float32
        };
        let gamma_view = TensorView::new(
            DevicePtr(gamma_buffer.as_ptr()),
            gamma_dtype,
            &gamma_shape,
            &gamma_strides,
            ep.device_id(),
        );

        // Reference: standalone rmsnorm_bf16 over the pre-rounded residual.
        RmsNormKernel {
            axis: -1,
            epsilon: 1e-5,
            stash: RmsNormStash::Float32,
            strict_f32_parity: false,
            runtime: runtime.clone(),
            warmed_signature: Mutex::new(None),
            last_call_capture_safe: AtomicBool::new(false),
        }
        .run(
            &[
                TensorView::new(
                    DevicePtr(residual_buffer.as_ptr()),
                    DataType::BFloat16,
                    &shape,
                    &strides,
                    ep.device_id(),
                ),
                gamma_view,
            ],
            &mut [TensorMut::new(
                DevicePtrMut(ref_out_buffer.as_mut_ptr()),
                DataType::BFloat16,
                &shape,
                &strides,
                ep.device_id(),
            )],
        )
        .unwrap();

        // Fused native bf16 skip kernel over the raw input/skip.
        let kernel = SkipSimplifiedLayerNormKernel {
            epsilon: 1e-5,
            runtime: runtime.clone(),
            metadata: Mutex::new(SkipBroadcastMetadataCache::new(runtime.clone())),
            private_rewrite: false,
            native_bf16_available: runtime
                .require_nvrtc_half_headers("SkipSimplifiedLayerNormalization")
                .is_ok(),
            last_call_capture_safe: AtomicBool::new(false),
        };
        kernel
            .run(
                &[
                    TensorView::new(
                        DevicePtr(input_buffer.as_ptr()),
                        DataType::BFloat16,
                        &shape,
                        &strides,
                        ep.device_id(),
                    ),
                    TensorView::new(
                        DevicePtr(skip_buffer.as_ptr()),
                        DataType::BFloat16,
                        &shape,
                        &strides,
                        ep.device_id(),
                    ),
                    gamma_view,
                ],
                &mut [
                    TensorMut::new(
                        DevicePtrMut(y_buffer.as_mut_ptr()),
                        DataType::BFloat16,
                        &shape,
                        &strides,
                        ep.device_id(),
                    ),
                    TensorMut::new(
                        DevicePtrMut(mean_buffer.as_mut_ptr()),
                        stat_dtypes[0],
                        &[1usize],
                        &[1i64],
                        ep.device_id(),
                    ),
                    TensorMut::new(
                        DevicePtrMut(invstd_buffer.as_mut_ptr()),
                        stat_dtypes[1],
                        &[1usize],
                        &[1i64],
                        ep.device_id(),
                    ),
                    TensorMut::new(
                        DevicePtrMut(sum_buffer.as_mut_ptr()),
                        DataType::BFloat16,
                        &shape,
                        &strides,
                        ep.device_id(),
                    ),
                ],
                None,
            )
            .unwrap();
        runtime.synchronize().unwrap();
        assert!(
            kernel.last_call_capture_safe.load(Ordering::Relaxed),
            "native bf16 skip must stay capture-safe at num_groups==1"
        );

        let expected_inv = 1.0
            / (residual_ref.iter().map(|v| v.to_f32().powi(2)).sum::<f32>() / hidden as f32 + 1e-5)
                .sqrt();
        for (index, buffer) in [&mean_buffer, &invstd_buffer].into_iter().enumerate() {
            let mut bytes = [0; 4];
            unsafe {
                runtime.dtoh(&mut bytes, cuptr(buffer.as_ptr())).unwrap();
            }
            let got = if stat_dtypes[index] == DataType::BFloat16 {
                assert_eq!(
                    &bytes[2..],
                    &f32::NAN.to_ne_bytes()[2..],
                    "BF16 stat must write exactly two bytes"
                );
                bf16::from_bits(u16::from_ne_bytes(bytes[..2].try_into().unwrap())).to_f32()
            } else {
                f32::from_ne_bytes(bytes)
            };
            let expected = if index == 0 { 0.0 } else { expected_inv };
            assert!(
                (got - expected).abs()
                    < if stat_dtypes[index] == DataType::BFloat16 {
                        0.01
                    } else {
                        2e-5
                    },
                "stat {index} {:?}: got {got}, expected {expected}",
                stat_dtypes[index]
            );
        }

        let read_bf16 = |buffer: &nxrt_ep_api::DeviceBuffer| -> Vec<u16> {
            let mut raw = vec![0u8; bytes];
            unsafe {
                runtime.dtoh(&mut raw, cuptr(buffer.as_ptr())).unwrap();
            }
            raw.chunks_exact(2)
                .map(|c| u16::from_ne_bytes(c.try_into().unwrap()))
                .collect()
        };
        let ref_bits = read_bf16(&ref_out_buffer);
        let y_bits = read_bf16(&y_buffer);
        let sum_bits = read_bf16(&sum_buffer);
        let residual_ref_bits: Vec<u16> = residual_ref.iter().map(|v| v.to_bits()).collect();

        assert_eq!(
            sum_bits, residual_ref_bits,
            "fused residual sum must be bit-identical to standalone Add(bf16) (gamma_bf16={gamma_bf16})"
        );
        assert_eq!(
            y_bits, ref_bits,
            "fused norm output must be bit-identical to standalone Add(bf16)+rmsnorm_bf16 (gamma_bf16={gamma_bf16})"
        );

        for buffer in [
            input_buffer,
            skip_buffer,
            residual_buffer,
            gamma_buffer,
            ref_out_buffer,
            y_buffer,
            sum_buffer,
            mean_buffer,
            invstd_buffer,
        ] {
            ep.deallocate(buffer).unwrap();
        }
    }

    #[test]
    fn bf16_native_skip_rmsnorm_is_byte_exact_with_bf16_gamma() {
        assert_bf16_skip_byte_exact(true, [DataType::Float32; 2]);
    }

    #[test]
    fn bf16_native_skip_rmsnorm_is_byte_exact_with_f32_gamma() {
        assert_bf16_skip_byte_exact(false, [DataType::Float32; 2]);
    }

    #[test]
    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires CUDA device; enable gpu-tests on a CUDA runner"
    )]
    fn bf16_native_skip_mixed_stat_widths_preserve_byte_exact_activations() {
        for stats in [
            [DataType::BFloat16, DataType::Float32],
            [DataType::Float32, DataType::BFloat16],
        ] {
            assert_bf16_skip_byte_exact(true, stats);
        }
    }

    fn f32_bytes_mut(values: &mut [f32]) -> &mut [u8] {
        // SAFETY: f32 is plain-old-data; reinterpreting as bytes is sound.
        unsafe {
            std::slice::from_raw_parts_mut(
                values.as_mut_ptr().cast::<u8>(),
                std::mem::size_of_val(values),
            )
        }
    }
    fn bf16_bytes(values: &[bf16]) -> &[u8] {
        // SAFETY: bf16 is plain two-byte data and the byte slice retains the input lifetime.
        unsafe {
            std::slice::from_raw_parts(values.as_ptr().cast::<u8>(), std::mem::size_of_val(values))
        }
    }

    fn run_bf16_norm_gpu(ep: &CudaExecutionProvider, layer_norm: bool) -> Vec<bf16> {
        let shape = [2, 5];
        let strides = compute_contiguous_strides(&shape)
            .expect("fixture shape has representable contiguous strides");
        let param_shape = [shape[1]];
        let param_strides = compute_contiguous_strides(&param_shape)
            .expect("fixture shape has representable contiguous strides");
        let input = (0..shape.iter().product())
            .map(|index| bf16::from_f32((index as f32 - 4.5) / 3.0))
            .collect::<Vec<_>>();
        let scale = (0..shape[1])
            .map(|index| bf16::from_f32(0.75 + index as f32 * 0.125))
            .collect::<Vec<_>>();
        let bias = (0..shape[1])
            .map(|index| bf16::from_f32((index as f32 - 2.0) / 16.0))
            .collect::<Vec<_>>();
        let bytes = std::mem::size_of_val(input.as_slice());
        let param_bytes = std::mem::size_of_val(scale.as_slice());
        let input_buffer = ep.allocate(bytes, 256).unwrap();
        let scale_buffer = ep.allocate(param_bytes, 256).unwrap();
        let bias_buffer = ep.allocate(param_bytes, 256).unwrap();
        let mut output_buffer = ep.allocate(bytes, 256).unwrap();
        let runtime = ep.runtime();
        unsafe {
            runtime
                .htod(bf16_bytes(&input), cuptr(input_buffer.as_ptr()))
                .unwrap();
            runtime
                .htod(bf16_bytes(&scale), cuptr(scale_buffer.as_ptr()))
                .unwrap();
            runtime
                .htod(bf16_bytes(&bias), cuptr(bias_buffer.as_ptr()))
                .unwrap();
        }

        let x = TensorView::new(
            DevicePtr(input_buffer.as_ptr()),
            DataType::BFloat16,
            &shape,
            &strides,
            ep.device_id(),
        );
        let scale_view = TensorView::new(
            DevicePtr(scale_buffer.as_ptr()),
            DataType::BFloat16,
            &param_shape,
            &param_strides,
            ep.device_id(),
        );
        let output = TensorMut::new(
            DevicePtrMut(output_buffer.as_mut_ptr()),
            DataType::BFloat16,
            &shape,
            &strides,
            ep.device_id(),
        );
        if layer_norm {
            let bias_view = TensorView::new(
                DevicePtr(bias_buffer.as_ptr()),
                DataType::BFloat16,
                &param_shape,
                &param_strides,
                ep.device_id(),
            );
            LayerNormKernel {
                axis: -1,
                epsilon: 1e-5,
                runtime: runtime.clone(),
                warmed_signature: Mutex::new(None),
                last_call_capture_safe: AtomicBool::new(false),
            }
            .run(&[x, scale_view, bias_view], &mut [output])
            .unwrap();
        } else {
            RmsNormKernel {
                axis: -1,
                epsilon: 1e-5,
                stash: RmsNormStash::Float32,
                strict_f32_parity: false,
                runtime: runtime.clone(),
                warmed_signature: Mutex::new(None),
                last_call_capture_safe: AtomicBool::new(false),
            }
            .run(&[x, scale_view], &mut [output])
            .unwrap();
        }

        let mut output_bytes = vec![0u8; bytes];
        unsafe {
            runtime
                .dtoh(&mut output_bytes, cuptr(output_buffer.as_ptr()))
                .unwrap();
        }
        let output = output_bytes
            .chunks_exact(2)
            .map(|raw| bf16::from_bits(u16::from_ne_bytes(raw.try_into().unwrap())))
            .collect();
        ep.deallocate(input_buffer).unwrap();
        ep.deallocate(scale_buffer).unwrap();
        ep.deallocate(bias_buffer).unwrap();
        ep.deallocate(output_buffer).unwrap();
        output
    }

    fn bf16_norm_reference(layer_norm: bool) -> Vec<bf16> {
        let groups = 2;
        let hidden = 5;
        let input = (0..groups * hidden)
            .map(|index| bf16::from_f32((index as f32 - 4.5) / 3.0).to_f32())
            .collect::<Vec<_>>();
        let scale = (0..hidden)
            .map(|index| bf16::from_f32(0.75 + index as f32 * 0.125).to_f32())
            .collect::<Vec<_>>();
        let bias = (0..hidden)
            .map(|index| bf16::from_f32((index as f32 - 2.0) / 16.0).to_f32())
            .collect::<Vec<_>>();
        let mut output = Vec::with_capacity(input.len());
        for group in input.chunks_exact(hidden) {
            if layer_norm {
                let mean = group.iter().sum::<f32>() / hidden as f32;
                let variance = group
                    .iter()
                    .map(|value| (value - mean) * (value - mean))
                    .sum::<f32>()
                    / hidden as f32;
                let inv_std = 1.0 / (variance + 1e-5).sqrt();
                output.extend((0..hidden).map(|index| {
                    bf16::from_f32((group[index] - mean) * inv_std * scale[index] + bias[index])
                }));
            } else {
                let mean_square =
                    group.iter().map(|value| value * value).sum::<f32>() / hidden as f32;
                let inv_std = 1.0 / (mean_square + 1e-5).sqrt();
                output.extend(
                    (0..hidden).map(|index| bf16::from_f32(group[index] * inv_std * scale[index])),
                );
            }
        }
        output
    }

    /// Run `SkipSimplifiedLayerNormalization` on the GPU with fp16 activations
    /// but an **fp32 gamma** (the shape Phi's cast-fold leaves behind), returning
    /// `(output, residual, gamma_f32)`.
    fn run_skip_rmsnorm_gpu_f32_gamma(
        ep: &CudaExecutionProvider,
        hidden: usize,
    ) -> (Vec<f16>, Vec<f16>, Vec<f32>) {
        let shape = [1, hidden];
        let strides = compute_contiguous_strides(&shape)
            .expect("fixture shape has representable contiguous strides");
        let gamma_shape = [hidden];
        let gamma_strides = compute_contiguous_strides(&gamma_shape)
            .expect("fixture shape has representable contiguous strides");
        let input = (0..hidden)
            .map(|index| f16::from_f32(((index * 37 % 101) as f32 - 50.0) / 31.0))
            .collect::<Vec<_>>();
        let skip = (0..hidden)
            .map(|index| f16::from_f32(((index * 17 % 67) as f32 - 33.0) / 47.0))
            .collect::<Vec<_>>();
        // fp32 gamma with sub-fp16 precision, so the full-precision multiply is
        // observable and an fp16 gamma round-trip would perturb the result.
        let gamma = (0..hidden)
            .map(|index| 0.7501 + (index % 41) as f32 * 0.012_345)
            .collect::<Vec<f32>>();
        let residual = input
            .iter()
            .zip(&skip)
            .map(|(input, skip)| f16::from_f32(input.to_f32() + skip.to_f32()))
            .collect::<Vec<_>>();

        let input_buffer = ep
            .allocate(hidden * std::mem::size_of::<f16>(), 256)
            .unwrap();
        let skip_buffer = ep
            .allocate(hidden * std::mem::size_of::<f16>(), 256)
            .unwrap();
        let gamma_buffer = ep
            .allocate(hidden * std::mem::size_of::<f32>(), 256)
            .unwrap();
        let mut output_buffer = ep
            .allocate(hidden * std::mem::size_of::<f16>(), 256)
            .unwrap();
        let runtime = ep.runtime();
        unsafe {
            runtime
                .htod(f16_bytes(&input), cuptr(input_buffer.as_ptr()))
                .unwrap();
            runtime
                .htod(f16_bytes(&skip), cuptr(skip_buffer.as_ptr()))
                .unwrap();
            runtime
                .htod(f32_bytes(&gamma), cuptr(gamma_buffer.as_ptr()))
                .unwrap();
        }
        {
            let inputs = [
                TensorView::new(
                    DevicePtr(input_buffer.as_ptr()),
                    DataType::Float16,
                    &shape,
                    &strides,
                    ep.device_id(),
                ),
                TensorView::new(
                    DevicePtr(skip_buffer.as_ptr()),
                    DataType::Float16,
                    &shape,
                    &strides,
                    ep.device_id(),
                ),
                TensorView::new(
                    DevicePtr(gamma_buffer.as_ptr()),
                    DataType::Float32,
                    &gamma_shape,
                    &gamma_strides,
                    ep.device_id(),
                ),
            ];
            let output = TensorMut::new(
                DevicePtrMut(output_buffer.as_mut_ptr()),
                DataType::Float16,
                &shape,
                &strides,
                ep.device_id(),
            );
            let kernel = SkipSimplifiedLayerNormKernel {
                epsilon: 1e-5,
                runtime: runtime.clone(),
                metadata: Mutex::new(SkipBroadcastMetadataCache::new(runtime.clone())),
                private_rewrite: false,
                native_bf16_available: runtime
                    .require_nvrtc_half_headers("SkipSimplifiedLayerNormalization")
                    .is_ok(),
                last_call_capture_safe: AtomicBool::new(false),
            };
            kernel.run(&inputs, &mut [output], None).unwrap();
        }
        let mut output_bytes = vec![0u8; hidden * std::mem::size_of::<f16>()];
        unsafe {
            runtime
                .dtoh(&mut output_bytes, cuptr(output_buffer.as_ptr()))
                .unwrap();
        }
        let output = output_bytes
            .chunks_exact(2)
            .map(|raw| f16::from_bits(u16::from_ne_bytes(raw.try_into().unwrap())))
            .collect();
        ep.deallocate(input_buffer).unwrap();
        ep.deallocate(skip_buffer).unwrap();
        ep.deallocate(gamma_buffer).unwrap();
        ep.deallocate(output_buffer).unwrap();
        (output, residual, gamma)
    }

    /// warp_half4 reduction order (fp32, four accumulators) with an fp32 gamma
    /// applied at full precision, matching the widened kernel.
    fn half4_warp_skip_rmsnorm_f32_gamma(residual: &[f16], gamma: &[f32]) -> Vec<f16> {
        let mut lanes = [0.0f32; 32];
        let chunks_per_lane = residual.len() / SKIP_RMSNORM_WARP_HALF4_MULTIPLE;
        for (lane, sum) in lanes.iter_mut().enumerate() {
            let (mut ss0, mut ss1, mut ss2, mut ss3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
            for item in 0..chunks_per_lane {
                let base = (lane + item * 32) * 4;
                let v0 = residual[base].to_f32();
                let v1 = residual[base + 1].to_f32();
                let v2 = residual[base + 2].to_f32();
                let v3 = residual[base + 3].to_f32();
                ss0 += v0 * v0;
                ss1 += v1 * v1;
                ss2 += v2 * v2;
                ss3 += v3 * v3;
            }
            *sum = (ss0 + ss1) + (ss2 + ss3);
        }
        let mut offset = 16;
        while offset > 0 {
            let previous = lanes;
            for lane in 0..(32 - offset) {
                lanes[lane] += previous[lane + offset];
            }
            offset /= 2;
        }
        let inv_std = 1.0 / (lanes[0] / residual.len() as f32 + 1e-5).sqrt();
        residual
            .iter()
            .zip(gamma)
            .map(|(r, g)| f16::from_f32(r.to_f32() * inv_std * g))
            .collect()
    }

    /// Same reduction but accumulating the sum-of-squares in fp16 (the broken
    /// contract). Used only as a mutation guard: the real kernel must diverge
    /// from this.
    fn f16_accumulation_skip_rmsnorm_f32_gamma(residual: &[f16], gamma: &[f32]) -> Vec<f16> {
        let mut ss = f16::from_f32(0.0);
        for r in residual {
            ss = f16::from_f32(ss.to_f32() + (r.to_f32() * r.to_f32()));
        }
        let inv_std = 1.0 / (ss.to_f32() / residual.len() as f32 + 1e-5).sqrt();
        residual
            .iter()
            .zip(gamma)
            .map(|(r, g)| f16::from_f32(r.to_f32() * inv_std * g))
            .collect()
    }

    #[test]
    fn f32_gamma_warp_selection_is_structural_and_gated() {
        // fp32 gamma now qualifies for the vectorized warp path (default on).
        for hidden in [128usize, 3072, 4096] {
            let sel = select_skip_rmsnorm_variant(true, true, hidden, false, false);
            assert_eq!(
                sel.variant,
                SkipRmsnormVariant::F16WarpHalf4,
                "hidden={hidden} fp32-gamma should take warp_half4"
            );
            assert!(sel.reason.contains("gamma=fp32"));
        }
        // fp16 gamma is unchanged.
        let half = select_skip_rmsnorm_variant(true, true, 3072, false, true);
        assert_eq!(half.variant, SkipRmsnormVariant::F16WarpHalf4);
        assert!(half.reason.contains("gamma=fp16"));
    }

    #[test]
    fn fp32_gamma_gpu_skip_rmsnorm_matches_warp_reference_at_phi_and_qwen_dims() {
        let ep = match CudaExecutionProvider::new_default() {
            Ok(ep) => ep,
            Err(error) => {
                eprintln!("skip: no CUDA GPU/runtime available ({error})");
                return;
            }
        };
        // 128 = Qwen-class small warp; 3072 = Phi-4-mini hidden (both %128==0).
        for hidden in [128usize, 3072] {
            let (output, residual, gamma) = run_skip_rmsnorm_gpu_f32_gamma(&ep, hidden);
            let reference = half4_warp_skip_rmsnorm_f32_gamma(&residual, &gamma);
            let max_error = output
                .iter()
                .zip(&reference)
                .map(|(got, want)| (got.to_f32() - want.to_f32()).abs())
                .fold(0.0f32, f32::max);
            // fp32-accum + fp32-gamma path is ULP-tight to the reference.
            let parity_tol = 1.0e-3f32;
            assert!(
                max_error <= parity_tol,
                "hidden={hidden} fp32-gamma warp GPU max error {max_error}"
            );

            // Mutation guard: a kernel that accumulated the sum-of-squares in
            // fp16 would exceed the parity bound above, so this test would catch
            // a broken accumulation dtype (proving the fp32 contract is real).
            let broken = f16_accumulation_skip_rmsnorm_f32_gamma(&residual, &gamma);
            let broken_error = reference
                .iter()
                .zip(&broken)
                .map(|(want, bad)| (want.to_f32() - bad.to_f32()).abs())
                .fold(0.0f32, f32::max);
            assert!(
                broken_error > parity_tol,
                "hidden={hidden} fp16-accumulation guard too weak ({broken_error}); \
                 test cannot detect a broken accumulation dtype"
            );
        }
    }

    #[test]
    fn fp16_skip_rmsnorm_gpu_is_generic_across_structural_hidden_sizes() {
        let ep = match CudaExecutionProvider::new_default() {
            Ok(ep) => ep,
            Err(error) => {
                eprintln!("skip: no CUDA GPU/runtime available ({error})");
                return;
            }
        };
        for hidden in [896, 1024, 2048, 4096, 5120] {
            let selection = select_skip_rmsnorm_variant(true, true, hidden, false, true);
            assert_eq!(selection.variant, SkipRmsnormVariant::F16WarpHalf4);
            let (output, residual, gamma) = run_fp16_skip_rmsnorm_gpu(&ep, hidden);
            let reference = previous_shared_tree_skip_rmsnorm(&residual, &gamma);
            let max_error = output
                .iter()
                .zip(&reference)
                .map(|(output, reference)| (output.to_f32() - reference.to_f32()).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_error <= 2.0e-3,
                "hidden={hidden} GPU half4/shared-tree max fp16 error {max_error}"
            );
        }

        let hidden = 900;
        let selection = select_skip_rmsnorm_variant(true, true, hidden, false, true);
        assert_eq!(selection.variant, SkipRmsnormVariant::F16Generic);
        let (output, residual, gamma) = run_fp16_skip_rmsnorm_gpu(&ep, hidden);
        let reference = previous_shared_tree_skip_rmsnorm(&residual, &gamma);
        let max_error = output
            .iter()
            .zip(&reference)
            .map(|(output, reference)| (output.to_f32() - reference.to_f32()).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_error <= 2.0e-3,
            "hidden={hidden} GPU generic/shared-tree max fp16 error {max_error}"
        );
    }

    #[test]
    fn fp16_skip_rmsnorm_source_uses_one_warp_without_shared_reduction() {
        // The prefill (many-rows) fp16 skip path stays one warp per row with a
        // pure warp-shuffle reduction. Scope the assertions to the warp kernel
        // body only — the decode `skip_rmsnorm_f16_block_half4` variant that
        // follows it deliberately uses a `__syncthreads` block-tree reduction.
        let warp_start = SKIP_RMSNORM_SRC
            .find("extern \"C\" __global__ void skip_rmsnorm_f16_warp_half4")
            .unwrap();
        let block_start = SKIP_RMSNORM_SRC
            .find("__device__ __forceinline__ void skip_rmsnorm_f16_block_half4_tpl")
            .unwrap();
        assert!(block_start > warp_start);
        let warp_body = &SKIP_RMSNORM_SRC[warp_start..block_start];
        assert!(warp_body.contains("__half2"));
        assert!(warp_body.contains("__shfl_down_sync"));
        assert!(!warp_body.contains("extern __shared__"));
        assert!(!warp_body.contains("__syncthreads"));

        // The decode block variant fans one row across a whole block and reduces
        // through the file's launch-invariant `red[tid]` block tree.
        let block_body = &SKIP_RMSNORM_SRC[block_start..];
        assert!(block_body.contains("extern __shared__ float red[]"));
        assert!(block_body.contains("__syncthreads"));
    }

    #[test]
    fn require_f32_names_op_and_dtype() {
        let e = require_f32("LayerNormalization", "Scale", DataType::Float16).unwrap_err();
        let msg = format!("{e}");
        assert!(msg.contains("LayerNormalization"), "{msg}");
        assert!(msg.contains("Float16"), "{msg}");
    }

    #[test]
    fn require_contiguous_is_actionable() {
        let e = require_contiguous("RMSNormalization", "X", false).unwrap_err();
        let msg = format!("{e}");
        assert!(msg.contains("non-contiguous"), "{msg}");
        assert!(msg.contains("materialise"), "{msg}");
    }

    #[test]
    fn norm_group_split_matches_axis() {
        // shape [4, 8], axis -1 → 4 groups of 8; last-dim norm.
        let shape = [4usize, 8];
        let axis = resolve_axis("LayerNormalization", -1, shape.len()).unwrap();
        let norm_size: usize = shape[axis..].iter().product();
        let groups: usize = shape[..axis].iter().product();
        assert_eq!((groups, norm_size), (4, 8));
    }

    #[test]
    fn bf16_layernorm_and_rmsnorm_match_fp32_references() {
        let ep = match CudaExecutionProvider::new_default() {
            Ok(ep) => ep,
            Err(error) => {
                eprintln!("skip: no CUDA GPU/runtime available ({error})");
                return;
            }
        };
        for layer_norm in [false, true] {
            let output = run_bf16_norm_gpu(&ep, layer_norm);
            let reference = bf16_norm_reference(layer_norm);
            let max_error = output
                .iter()
                .zip(&reference)
                .map(|(actual, expected)| (actual.to_f32() - expected.to_f32()).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_error <= 0.015625,
                "{} max bf16 error {max_error}",
                if layer_norm {
                    "LayerNormalization"
                } else {
                    "RMSNormalization"
                }
            );
        }
    }

    /// f64 numerical oracle for the bf16 `RMSNormalization` fold path at
    /// Muse-Glimmer's decoder width (hidden = 6656, bf16 activations, f32 scale
    /// — the exact shape `CudaDropNormalizationCasts` produces). This gates the
    /// parallel f32 tree reduction in `rmsnorm_bf16`: the kernel output must
    /// match a per-element f64 ground-truth RMS to within one bf16 ulp, and the
    /// parallel tree mean-square must be at least as close to the f64 truth as
    /// the strict left-to-right serial f32 order used by `rmsnorm_f32`. This is
    /// the numerical justification (for Chew's precision gate) that the tree
    /// reduction is a legitimate full-f32-precision reduction, not a regression.
    #[test]
    fn bf16_rmsnorm_tree_reduction_matches_f64_oracle_at_muse_glimmer_width() {
        let ep = match CudaExecutionProvider::new_default() {
            Ok(ep) => ep,
            Err(error) => {
                eprintln!("skip: no CUDA GPU/runtime available ({error})");
                return;
            }
        };
        let hidden = 6656usize;
        let epsilon = 1e-6f32;
        // Deterministic, mixed-magnitude activations that stress FP summation
        // order (values span ~3 orders of magnitude, alternating sign).
        let x_f32: Vec<f32> = (0..hidden)
            .map(|i| {
                let t = (i as f32) * 0.017_f32;
                let sign = if i % 2 == 0 { 1.0 } else { -1.0 };
                sign * (0.001 + (t.sin() * t.cos()).abs() * 3.0)
            })
            .collect();
        let x_bf16: Vec<bf16> = x_f32.iter().map(|v| bf16::from_f32(*v)).collect();
        // Gemma-style "+1" f32 scale (the fold leaves scale in f32).
        let scale_f32: Vec<f32> = (0..hidden).map(|i| 1.0 + ((i % 7) as f32) * 0.03).collect();

        let shape = [1usize, hidden];
        let strides = compute_contiguous_strides(&shape)
            .expect("fixture shape has representable contiguous strides");
        let param_shape = [hidden];
        let param_strides = compute_contiguous_strides(&param_shape)
            .expect("fixture shape has representable contiguous strides");

        let x_buffer = ep
            .allocate(std::mem::size_of_val(x_bf16.as_slice()), 256)
            .unwrap();
        let scale_buffer = ep
            .allocate(std::mem::size_of_val(scale_f32.as_slice()), 256)
            .unwrap();
        let mut out_buffer = ep
            .allocate(std::mem::size_of_val(x_bf16.as_slice()), 256)
            .unwrap();
        let runtime = ep.runtime();
        unsafe {
            runtime
                .htod(bf16_bytes(&x_bf16), cuptr(x_buffer.as_ptr()))
                .unwrap();
            runtime
                .htod(f32_bytes(&scale_f32), cuptr(scale_buffer.as_ptr()))
                .unwrap();
        }
        let x = TensorView::new(
            DevicePtr(x_buffer.as_ptr()),
            DataType::BFloat16,
            &shape,
            &strides,
            ep.device_id(),
        );
        let scale_view = TensorView::new(
            DevicePtr(scale_buffer.as_ptr()),
            DataType::Float32,
            &param_shape,
            &param_strides,
            ep.device_id(),
        );
        let output = TensorMut::new(
            DevicePtrMut(out_buffer.as_mut_ptr()),
            DataType::BFloat16,
            &shape,
            &strides,
            ep.device_id(),
        );
        RmsNormKernel {
            axis: -1,
            epsilon,
            stash: RmsNormStash::Float32,
            strict_f32_parity: false,
            runtime: runtime.clone(),
            warmed_signature: Mutex::new(None),
            last_call_capture_safe: AtomicBool::new(false),
        }
        .run(&[x, scale_view], &mut [output])
        .unwrap();
        runtime.synchronize().unwrap();

        let mut out_bytes = vec![0u8; std::mem::size_of_val(x_bf16.as_slice())];
        unsafe {
            runtime
                .dtoh(&mut out_bytes, cuptr(out_buffer.as_ptr()))
                .unwrap();
        }
        let out_bf16: Vec<bf16> = out_bytes
            .chunks_exact(2)
            .map(|raw| bf16::from_bits(u16::from_ne_bytes(raw.try_into().unwrap())))
            .collect();

        // The kernel upcasts the *stored* bf16 activations, so the oracle must
        // use the same bf16-rounded values (not the original f32) as ground
        // truth for the elements; the reduction itself is done in f64.
        let x_ref: Vec<f64> = x_bf16.iter().map(|v| f64::from(v.to_f32())).collect();
        let ms_f64: f64 = x_ref.iter().map(|v| v * v).sum::<f64>() / hidden as f64;
        let inv_std_f64 = 1.0 / (ms_f64 + f64::from(epsilon)).sqrt();

        // Kernel output vs f64 ground truth, measured in bf16 ulp.
        let mut max_ulp = 0i32;
        for i in 0..hidden {
            let expect = x_ref[i] * inv_std_f64 * f64::from(scale_f32[i]);
            let expect_bf16 = bf16::from_f32(expect as f32);
            let ulp = (i32::from(out_bf16[i].to_bits()) - i32::from(expect_bf16.to_bits())).abs();
            max_ulp = max_ulp.max(ulp);
        }
        assert!(
            max_ulp <= 1,
            "bf16 rmsnorm output diverges from f64 oracle by {max_ulp} bf16 ulp (want <= 1)"
        );

        // The parallel tree mean-square must be at least as close to f64 truth
        // as the serial left-to-right f32 order. Reproduce both in f32.
        let serial_ms: f32 = {
            let mut ss = 0.0f32;
            for v in &x_bf16 {
                let f = v.to_f32();
                ss += f * f;
            }
            ss / hidden as f32
        };
        let tree_ms: f32 = {
            let mut level: Vec<f32> = x_bf16
                .iter()
                .map(|v| {
                    let f = v.to_f32();
                    f * f
                })
                .collect();
            while level.len() > 1 {
                let mut next = Vec::with_capacity(level.len().div_ceil(2));
                let mut i = 0;
                while i + 1 < level.len() {
                    next.push(level[i] + level[i + 1]);
                    i += 2;
                }
                if i < level.len() {
                    next.push(level[i]);
                }
                level = next;
            }
            level[0] / hidden as f32
        };
        let serial_err = (f64::from(serial_ms) - ms_f64).abs();
        let tree_err = (f64::from(tree_ms) - ms_f64).abs();
        assert!(
            tree_err <= serial_err * 1.000_001 + 1e-9,
            "tree mean-square error {tree_err:e} exceeds serial error {serial_err:e}"
        );
    }
}

#[cfg(test)]
mod claim_probes {
    use std::ffi::c_void;
    use std::sync::Arc;
    use std::sync::atomic::AtomicBool;

    use half::{bf16, f16};
    use nxrt_ep_api::{DevicePtr, DevicePtrMut, TensorMut, TensorView};
    use nxrt_ir::{DataType, DeviceId};

    use super::SkipLayerNormKernel;
    use crate::runtime::CudaRuntime;

    fn maybe_runtime() -> Option<crate::test_support::NativeRuntimeFixture> {
        crate::test_support::maybe_native_runtime()
    }

    fn reference(input: &[f32], skip: &[f32], gamma: &[f32], eps: f32) -> Vec<f32> {
        let n = input.len();
        let s: Vec<f32> = (0..n).map(|i| input[i] + skip[i]).collect();
        let mean = s.iter().sum::<f32>() / n as f32;
        let var = s.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / n as f32;
        let inv = 1.0 / (var + eps).sqrt();
        (0..n).map(|i| (s[i] - mean) * inv * gamma[i]).collect()
    }

    #[test]
    fn typed_skip_layernorm_f16_bf16_match_reference_on_gpu() {
        let Some((_provider, runtime)) = maybe_runtime() else {
            eprintln!("skipping typed SkipLayerNorm GPU probe: CUDA runtime unavailable");
            return;
        };
        if runtime
            .require_nvrtc_half_headers("SkipLayerNormalization")
            .is_err()
        {
            eprintln!("skipping typed SkipLayerNorm GPU probe: fp16 headers unavailable");
            return;
        }
        let input = [1.0f32, 2.0, 3.0, 4.0];
        let skip = [0.5f32, 0.5, 0.5, 0.5];
        let gamma = [1.0f32, 0.5, 2.0, 1.5];
        let eps = 1e-5f32;
        let expect = reference(&input, &skip, &gamma, eps);

        // f16 arm
        run_half::<f16>(
            &runtime,
            DataType::Float16,
            f16::from_f32,
            f16::to_f32,
            &input,
            &skip,
            &gamma,
            eps,
            &expect,
            3.0e-2,
        );
        // bf16 arm
        run_half::<bf16>(
            &runtime,
            DataType::BFloat16,
            bf16::from_f32,
            bf16::to_f32,
            &input,
            &skip,
            &gamma,
            eps,
            &expect,
            1.5e-1,
        );
    }

    #[allow(clippy::too_many_arguments)]
    fn run_half<T: Copy>(
        runtime: &Arc<CudaRuntime>,
        dtype: DataType,
        to_h: impl Fn(f32) -> T,
        from_h: impl Fn(T) -> f32,
        input: &[f32],
        skip: &[f32],
        gamma: &[f32],
        eps: f32,
        expect: &[f32],
        tol: f32,
    ) {
        let n = input.len();
        let hin: Vec<T> = input.iter().map(|&v| to_h(v)).collect();
        let hskip: Vec<T> = skip.iter().map(|&v| to_h(v)).collect();
        let hgamma: Vec<T> = gamma.iter().map(|&v| to_h(v)).collect();
        let elem = std::mem::size_of::<T>();
        let bytes = elem * n;
        let in_dev = runtime.alloc_raw(bytes).unwrap();
        let skip_dev = runtime.alloc_raw(bytes).unwrap();
        let gamma_dev = runtime.alloc_raw(bytes).unwrap();
        let out_dev = runtime.alloc_raw(bytes).unwrap();
        let as_bytes = |v: &[T]| unsafe {
            std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v))
        };
        unsafe {
            runtime.htod(as_bytes(&hin), in_dev).unwrap();
            runtime.htod(as_bytes(&hskip), skip_dev).unwrap();
            runtime.htod(as_bytes(&hgamma), gamma_dev).unwrap();
        }
        let device = DeviceId::cuda(0);
        let shape = [1usize, n];
        let strides = [n as i64, 1];
        let mk = |ptr: u64| {
            TensorView::new(
                DevicePtr(ptr as usize as *const c_void),
                dtype,
                &shape,
                &strides,
                device,
            )
        };
        let inputs = [mk(in_dev), mk(skip_dev), mk(gamma_dev)];
        let mut outputs = [TensorMut::new(
            DevicePtrMut(out_dev as usize as *mut c_void),
            dtype,
            &shape,
            &strides,
            device,
        )];
        let kernel = SkipLayerNormKernel {
            epsilon: eps,
            runtime: runtime.clone(),
            last_call_capture_safe: AtomicBool::new(false),
        };
        kernel.run(&inputs, &mut outputs).unwrap();
        runtime.synchronize().unwrap();
        let mut out = vec![to_h(0.0); n];
        let out_bytes =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<u8>(), bytes) };
        unsafe { runtime.dtoh(out_bytes, out_dev).unwrap() };
        unsafe {
            runtime.free_raw(in_dev).unwrap();
            runtime.free_raw(skip_dev).unwrap();
            runtime.free_raw(gamma_dev).unwrap();
            runtime.free_raw(out_dev).unwrap();
        }
        for (i, (&o, &e)) in out.iter().zip(expect).enumerate() {
            let got = from_h(o);
            assert!(
                (got - e).abs() <= tol,
                "{dtype:?} SkipLayerNorm index {i}: expected {e}, got {got}"
            );
        }
    }
}

#[cfg(test)]
#[path = "skip_norm_workspace_tests.rs"]
mod skip_norm_workspace_tests;
