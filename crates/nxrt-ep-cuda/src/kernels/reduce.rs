//! GPU **reductions** over arbitrary axes with `keepdims`
//! (`docs/execution/CUDA_COVERAGE.md`, "Normalization & softmax" / reduce rows).
//!
//! `ReduceSum` and `ReduceMean` prefer the typed NVRTC block reduction, which
//! does f32/fp16/bf16 IO with f32 register accumulation in a single
//! capture-safe kernel (one block per output element). f16 and bf16 always take
//! it: cuDNN rejects a half `reduceTensorCompType` and forces
//! `CUDNN_DATA_FLOAT` (an fp16↔fp32 `op_tensor` cast + fp32-ReduceSum
//! round-trip), and bf16 is rejected entirely (`CUDNN_STATUS_NOT_SUPPORTED`).
//! f32 also takes it whenever the reduction is well-parallelised (enough output
//! elements to fill the SMs, or a small per-output group) — the common decode
//! case — where cuDNN's generic reduce carries dominant per-launch overhead;
//! f32 falls back to `cudnnReduceTensor` only for the low-parallelism
//! "few outputs, huge group" regime (e.g. a global reduce-all), where cuDNN's
//! multi-block reduce beats a single serialising block. It also uses NVRTC for
//! f32 when cuDNN is absent. `ReduceMax`/`ReduceMin` always use NVRTC.
//!
//! `cub::DeviceReduce` / `DeviceSegmentedReduce` are the vendor primitives for
//! reductions, and a segmented block reduction is exactly the shape they use.
//! We keep a self-contained NVRTC block-reduction kernel here (rather than
//! linking cub) so the crate stays toolkit-free (no `nvcc`), while matching the
//! cub segmented-reduce structure: **one block per output element**, cooperative
//! shared-memory tree reduction over that element's reduction group. It is
//! memory-bandwidth-bound, the same class as PyTorch's reduce kernels.
//!
//! ## Arbitrary axes via an exact base/delta split
//!
//! A row-major input offset is separable across axes:
//! `offset = Σ_axes coord·stride`. Splitting axes into **kept** and **reduced**,
//! `offset(o, r) = base(o) + delta(r)` where `base` depends only on the kept
//! coordinates (one per output element) and `delta` only on the reduced
//! coordinates. The host precomputes `base[O]` and `delta[R]` (§ [`ReductionPlan`])
//! and uploads them; the kernel walks `delta` for its output element `o`. This is
//! exact for **any** axis set and rank, mirroring the CPU EP's reduce-walk
//! (`crates/nxrt-ep-cpu/src/kernels/reduce_ops.rs`).
//!
//! ## ONNX semantics
//!
//! Axes come from the `axes` **attribute** (opset < 13/18) or the optional second
//! **input** (opset ≥ 13 for `ReduceSum`, ≥ 18 for the rest); the input wins when
//! present. `keepdims` (default 1) retains reduced dims as size-1.
//! `noop_with_empty_axes` (default 0) makes an explicitly-empty axis set an
//! identity (per-element groups) instead of reduce-all. Negative axes wrap.
//! `Max`/`Min` propagate floating-point NaNs and support byte-backed BOOL
//! tensors from opset 20.
//!
//! ## Limits (actionable errors — RULES.md #1)
//!
//! * unsupported input/output dtype → deferred, naming the dtype.
//! * an axes-**input** dtype other than int32/int64 → rejected, naming it.
//! * an axis out of `[-rank, rank)` → rejected, naming the axis.

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use cudarc::driver::PushKernelArg;
use cudarc::driver::sys::CUdeviceptr;

use nxrt_ep_api::{
    DeviceGraphResource, DevicePtrMut, EpError, Kernel, KernelFactory, Result, TensorMetadata,
    TensorMut, TensorView, WorkspaceLayout, WorkspaceRequirement, WorkspaceView,
};
use nxrt_ir::{DataType, Node};

use crate::cudnn::{
    CudnnBufferPair, CudnnReduceCache, CudnnReduceOp, TensorDescriptorSpec,
    governed_workspace_requirement,
};
use crate::error::{driver_err, not_implemented};
use crate::runtime::{CudaRuntime, NativeDeviceAllocation, cuptr};

/// NVRTC source: one block per output element, reducing over its group of
/// `reduce_count` elements addressed by `base_off[o] + delta_off[r]`.
/// `op`: 0 = sum, 1 = max, 2 = min. `is_mean` divides a sum by the group size.
/// `Max`/`Min` propagate NaN (numpy / CPU-EP semantics).
const REDUCE_SRC: &str = r#"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

template <typename T>
__device__ __forceinline__ float reduce_load(const T* data, size_t index);
template <>
__device__ __forceinline__ float reduce_load<float>(const float* data, size_t index) {
    return data[index];
}
template <>
__device__ __forceinline__ float reduce_load<__half>(const __half* data, size_t index) {
    return __half2float(data[index]);
}
template <>
__device__ __forceinline__ float reduce_load<__nv_bfloat16>(
    const __nv_bfloat16* data, size_t index) {
    return __bfloat162float(data[index]);
}

template <typename T>
__device__ __forceinline__ void reduce_store(T* data, size_t index, float value);
template <>
__device__ __forceinline__ void reduce_store<float>(float* data, size_t index, float value) {
    data[index] = value;
}
template <>
__device__ __forceinline__ void reduce_store<__half>(
    __half* data, size_t index, float value) {
    data[index] = __float2half_rn(value);
}
template <>
__device__ __forceinline__ void reduce_store<__nv_bfloat16>(
    __nv_bfloat16* data, size_t index, float value) {
    data[index] = __float2bfloat16_rn(value);
}

// Group loops index with 64 bits: affine groups need no table, so
// `reduce_count` can approach INT_MAX without a matching allocation.
// Element offsets: explicit tables for arbitrary axis sets, or the affine map
// of a single contiguous reduced run `[outer, R, inner]` (null tables), where
// output o reads base (o / inner) * span + o % inner with span = R * inner,
// and group element r sits at r * inner.
__device__ __forceinline__ size_t reduce_base_offset(
    const long long* base_off, const long long inner, const long long span, const long long o) {
    return base_off ? (size_t)base_off[o] : (size_t)((o / inner) * span + o % inner);
}
__device__ __forceinline__ size_t reduce_delta_offset(
    const long long* delta_off, const long long inner, const long long r) {
    return delta_off ? (size_t)delta_off[r] : (size_t)(r * inner);
}

extern "C" __global__ void validate_reduce_axes_i64(
    const long long* actual,
    const long long* expected,
    const int count,
    unsigned int* capture_error)
{
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += blockDim.x * gridDim.x) {
        if (actual[i] != expected[i]) atomicOr(capture_error, 128u);
    }
}

// Base sum/mean/max/min block reduction. Accumulation is always in f32 (the
// ONNX ReduceSum/ReduceMean semantics for half inputs: accumulate in f32, cast
// the result back), so the half/bf16 instantiations load/store through the
// f32-widening `reduce_load`/`reduce_store` helpers above.
template <typename T>
__device__ void reduce_base(
    const T*         x,
    T*               y,
    const long long* base_off,     // [out_count], or null for affine
    const long long* delta_off,    // [reduce_count], or null for affine
    const long long  inner,
    const long long  span,
    const int        out_count,
    const int        reduce_count,
    const int        op,           // 0 sum, 1 max, 2 min
    const int        is_mean,
    const unsigned int* capture_error)
{
    if (capture_error && *capture_error) return;
    const int o = blockIdx.x;
    if (o >= out_count) return;

    const float NEG_INF = __int_as_float(0xff800000);
    const float POS_INF = __int_as_float(0x7f800000);
    const float QNAN    = __int_as_float(0x7fc00000);

    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;
    const size_t base = reduce_base_offset(base_off, inner, span, o);

    float acc = (op == 1) ? NEG_INF : (op == 2) ? POS_INF : 0.0f;
    for (long long r = tid; r < reduce_count; r += nt) {
        const float v = reduce_load(x, base + reduce_delta_offset(delta_off, inner, r));
        if (op == 1)      acc = (isnan(acc) || isnan(v)) ? QNAN : fmaxf(acc, v);
        else if (op == 2) acc = (isnan(acc) || isnan(v)) ? QNAN : fminf(acc, v);
        else              acc += v;
    }
    red[tid] = acc;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            const float a = red[tid], b = red[tid + off];
            if (op == 1)      red[tid] = (isnan(a) || isnan(b)) ? QNAN : fmaxf(a, b);
            else if (op == 2) red[tid] = (isnan(a) || isnan(b)) ? QNAN : fminf(a, b);
            else              red[tid] = a + b;
        }
        __syncthreads();
    }
    if (tid == 0) {
        float out = red[0];
        if (is_mean) out /= (float)reduce_count;
        reduce_store(y, (size_t)o, out);
    }
}

#define DEFINE_REDUCE_BASE(T, suffix) \
extern "C" __global__ void reduce_##suffix( \
    const T* x, T* y, const long long* base_off, const long long* delta_off, \
    const long long inner, const long long span, \
    const int out_count, const int reduce_count, const int op, \
    const int is_mean, const unsigned int* capture_error) { \
    reduce_base<T>(x, y, base_off, delta_off, inner, span, out_count, reduce_count, op, \
                   is_mean, capture_error); \
}

DEFINE_REDUCE_BASE(float, f32)
DEFINE_REDUCE_BASE(__half, f16)
DEFINE_REDUCE_BASE(__nv_bfloat16, bf16)

template <typename T>
__device__ void reduce_ext(
    const T*         x,
    T*               y,
    const long long* base_off,     // [out_count], or null for affine
    const long long* delta_off,    // [reduce_count], or null for affine
    const long long  inner,
    const long long  span,
    const int        out_count,
    const int        reduce_count,
    const int        pre,          // 0 id, 1 abs, 2 square, 3 exp
    const int        combine,      // 0 add, 1 mul
    const int        post,         // 0 none, 1 sqrt, 2 ln
    const unsigned int* capture_error)
{
    if (capture_error && *capture_error) return;
    const int o = blockIdx.x;
    if (o >= out_count) return;

    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;
    const size_t base = reduce_base_offset(base_off, inner, span, o);

    float acc = (combine == 1) ? 1.0f : 0.0f;
    for (long long r = tid; r < reduce_count; r += nt) {
        float v = reduce_load(x, base + reduce_delta_offset(delta_off, inner, r));
        if (pre == 1)      v = fabsf(v);
        else if (pre == 2) v = v * v;
        else if (pre == 3) v = expf(v);
        if (combine == 1) acc *= v;
        else              acc += v;
    }
    red[tid] = acc;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            if (combine == 1) red[tid] *= red[tid + off];
            else              red[tid] += red[tid + off];
        }
        __syncthreads();
    }
    if (tid == 0) {
        float out = red[0];
        if (post == 1)      out = sqrtf(out);
        else if (post == 2) out = logf(out);
        reduce_store(y, o, out);
    }
}

template <typename T>
__device__ void reduce_logsumexp(
    const T*         x,
    T*               y,
    const long long* base_off,     // [out_count], or null for affine
    const long long* delta_off,    // [reduce_count], or null for affine
    const long long  inner,
    const long long  span,
    const int        out_count,
    const int        reduce_count,
    const unsigned int* capture_error)
{
    if (capture_error && *capture_error) return;
    const int o = blockIdx.x;
    if (o >= out_count) return;

    const float NEG_INF = __int_as_float(0xff800000);
    const float QNAN    = __int_as_float(0x7fc00000);

    extern __shared__ float red[];
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;
    const size_t base = reduce_base_offset(base_off, inner, span, o);

    // Pass 1 — group max with NaN propagation (numpy / CPU-EP semantics).
    // Stabilizes `log(sum(exp(x)))` as `m + log(sum(exp(x - m)))`, matching the
    // CPU EP's max-subtraction (reduce_ops.rs:179-226).
    float m = NEG_INF;
    for (long long r = tid; r < reduce_count; r += nt) {
        const float v = reduce_load(x, base + reduce_delta_offset(delta_off, inner, r));
        m = (isnan(m) || isnan(v)) ? QNAN : fmaxf(m, v);
    }
    red[tid] = m;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            const float a = red[tid], b = red[tid + off];
            red[tid] = (isnan(a) || isnan(b)) ? QNAN : fmaxf(a, b);
        }
        __syncthreads();
    }
    const float gmax = red[0];
    __syncthreads();

    // Non-finite maxima short-circuit exactly like the CPU EP: an all `-inf`
    // group yields `-inf`, any `+inf` yields `+inf`, any NaN yields NaN. This
    // also avoids the `inf - inf = NaN` that a blind `exp(v - m)` would produce.
    if (!isfinite(gmax)) {
        if (tid == 0) reduce_store(y, o, gmax);
        return;
    }

    // Pass 2 — sum of exp(v - gmax) in the shifted frame.
    float acc = 0.0f;
    for (long long r = tid; r < reduce_count; r += nt) {
        const float v = reduce_load(x, base + reduce_delta_offset(delta_off, inner, r));
        acc += expf(v - gmax);
    }
    red[tid] = acc;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    if (tid == 0) reduce_store(y, o, gmax + logf(red[0]));
}

#define DEFINE_REDUCE_EXT(T, suffix) \
extern "C" __global__ void reduce_ext_##suffix( \
    const T* x, T* y, const long long* base_off, const long long* delta_off, \
    const long long inner, const long long span, \
    const int out_count, const int reduce_count, const int pre, \
    const int combine, const int post, const unsigned int* capture_error) { \
    reduce_ext<T>(x, y, base_off, delta_off, inner, span, out_count, reduce_count, pre, \
                  combine, post, capture_error); \
} \
extern "C" __global__ void reduce_logsumexp_##suffix( \
    const T* x, T* y, const long long* base_off, const long long* delta_off, \
    const long long inner, const long long span, \
    const int out_count, const int reduce_count, \
    const unsigned int* capture_error) { \
    reduce_logsumexp<T>(x, y, base_off, delta_off, inner, span, out_count, reduce_count, \
                        capture_error); \
}

DEFINE_REDUCE_EXT(float, f32)
DEFINE_REDUCE_EXT(__half, f16)
DEFINE_REDUCE_EXT(__nv_bfloat16, bf16)

// Small-group reduction: one thread per output for groups of at most 32
// elements. The block kernels above hold element r in lane r and every lane
// past the group in the operator identity, then pair lanes by halving
// offsets. Identity lanes leave every value unchanged (lane values are never
// -0 for add because each starts as 0 + v), so the block result equals this
// tree over the next power of two P >= reduce_count, bit for bit, whenever
// the block has at least P threads. `kind`: 0 add, 1 max, 2 min, 3 mul.
__device__ __forceinline__ float reduce_combine(const int kind, const float a, const float b) {
    const float QNAN = __int_as_float(0x7fc00000);
    if (kind == 1) return (isnan(a) || isnan(b)) ? QNAN : fmaxf(a, b);
    if (kind == 2) return (isnan(a) || isnan(b)) ? QNAN : fminf(a, b);
    if (kind == 3) return __fmul_rn(a, b);
    return __fadd_rn(a, b);
}

template <typename T, int P>
__device__ __forceinline__ float reduce_small_tree(
    const T* x, const size_t base, const long long* delta_off, const long long inner,
    const int reduce_count, const int kind, const int pre)
{
    const float init = kind == 1 ? __int_as_float(0xff800000)
                     : kind == 2 ? __int_as_float(0x7f800000)
                     : kind == 3 ? 1.0f : 0.0f;
    float red[P];
#pragma unroll
    for (int r = 0; r < P; ++r) {
        float acc = init;
        if (r < reduce_count) {
            float v = reduce_load(x, base + reduce_delta_offset(delta_off, inner, r));
            if (pre == 1)      v = fabsf(v);
            else if (pre == 2) v = __fmul_rn(v, v);
            else if (pre == 3) v = expf(v);
            acc = reduce_combine(kind, acc, v);
        }
        red[r] = acc;
    }
#pragma unroll
    for (int off = P >> 1; off > 0; off >>= 1) {
#pragma unroll
        for (int i = 0; i < off; ++i) red[i] = reduce_combine(kind, red[i], red[i + off]);
    }
    return red[0];
}

template <typename T>
__device__ void reduce_small(
    const T* x, T* y, const long long* base_off, const long long* delta_off,
    const long long inner, const long long span,
    const int out_count, const int reduce_count, const int width, const int kind,
    const int pre, const int post, const int is_mean, const unsigned int* capture_error)
{
    if (capture_error && *capture_error) return;
    const long long o = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= out_count) return;
    const size_t base = reduce_base_offset(base_off, inner, span, o);
    float out;
    switch (width) {
        case 1:  out = reduce_small_tree<T, 1>(x, base, delta_off, inner, reduce_count, kind, pre); break;
        case 2:  out = reduce_small_tree<T, 2>(x, base, delta_off, inner, reduce_count, kind, pre); break;
        case 4:  out = reduce_small_tree<T, 4>(x, base, delta_off, inner, reduce_count, kind, pre); break;
        case 8:  out = reduce_small_tree<T, 8>(x, base, delta_off, inner, reduce_count, kind, pre); break;
        case 16: out = reduce_small_tree<T, 16>(x, base, delta_off, inner, reduce_count, kind, pre); break;
        default: out = reduce_small_tree<T, 32>(x, base, delta_off, inner, reduce_count, kind, pre); break;
    }
    if (post == 1)      out = sqrtf(out);
    else if (post == 2) out = logf(out);
    if (is_mean) out /= (float)reduce_count;
    reduce_store(y, (size_t)o, out);
}

#define DEFINE_REDUCE_SMALL(T, suffix) \
extern "C" __global__ void reduce_small_##suffix( \
    const T* x, T* y, const long long* base_off, const long long* delta_off, \
    const long long inner, const long long span, \
    const int out_count, const int reduce_count, const int width, const int kind, \
    const int pre, const int post, const int is_mean, \
    const unsigned int* capture_error) { \
    reduce_small<T>(x, y, base_off, delta_off, inner, span, out_count, reduce_count, width, kind, \
                    pre, post, is_mean, capture_error); \
}

DEFINE_REDUCE_SMALL(float, f32)
DEFINE_REDUCE_SMALL(__half, f16)
DEFINE_REDUCE_SMALL(__nv_bfloat16, bf16)

extern "C" __global__ void reduce_bool(
    const unsigned char* x,
    unsigned char* y,
    const long long* base_off,
    const long long* delta_off,
    const int out_count,
    const int reduce_count,
    const int op,
    const unsigned int* capture_error)
{
    if (capture_error && *capture_error) return;
    const int o = blockIdx.x;
    if (o >= out_count) return;

    // False < True: max is OR and min is AND.
    const bool is_min = op == 2;
    bool acc = is_min;
    const size_t base = (size_t)base_off[o];
    for (size_t r = threadIdx.x; r < (size_t)reduce_count; r += blockDim.x) {
        const bool v = x[base + (size_t)delta_off[r]] != 0;
        acc = is_min ? acc && v : acc || v;
    }
    extern __shared__ unsigned char red_bool[];
    const int tid = threadIdx.x;
    red_bool[tid] = acc;
    __syncthreads();
    for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            const unsigned char a = red_bool[tid], b = red_bool[tid + off];
            red_bool[tid] = is_min ? a & b : a | b;
        }
        __syncthreads();
    }
    if (tid == 0) y[o] = red_bool[0];
}

extern "C" __global__ void reduce_i64(
    const long long* x,
    long long*       y,
    const long long* base_off,
    const long long* delta_off,
    const int        out_count,
    const int        reduce_count,
    const int        op,
    const unsigned int* capture_error)
{
    if (capture_error && *capture_error) return;
    const int o = blockIdx.x;
    if (o >= out_count) return;

    extern __shared__ long long red_i64[];
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;
    const size_t base = (size_t)base_off[o];

    long long acc = (op == 1) ? (-9223372036854775807LL - 1LL)
                              : (op == 2) ? 9223372036854775807LL : 0LL;
    for (int r = tid; r < reduce_count; r += nt) {
        const long long v = x[base + (size_t)delta_off[r]];
        if (op == 1) acc = max(acc, v);
        else if (op == 2) acc = min(acc, v);
        else acc += v;
    }
    red_i64[tid] = acc;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            const long long v = red_i64[tid + off];
            if (op == 1) red_i64[tid] = max(red_i64[tid], v);
            else if (op == 2) red_i64[tid] = min(red_i64[tid], v);
            else red_i64[tid] += v;
        }
        __syncthreads();
    }
    if (tid == 0) y[o] = red_i64[0];
}

extern "C" __global__ void reduce_i32(
    const int* x,
    int*       y,
    const long long* base_off,
    const long long* delta_off,
    const int        out_count,
    const int        reduce_count,
    const int        op,
    const unsigned int* capture_error)
{
    if (capture_error && *capture_error) return;
    const int o = blockIdx.x;
    if (o >= out_count) return;

    extern __shared__ int red_i32[];
    const int tid = threadIdx.x;
    const int nt  = blockDim.x;
    const size_t base = (size_t)base_off[o];

    int acc = (op == 1) ? (-2147483647 - 1) : (op == 2) ? 2147483647 : 0;
    for (int r = tid; r < reduce_count; r += nt) {
        const int v = x[base + (size_t)delta_off[r]];
        if (op == 1) acc = max(acc, v);
        else if (op == 2) acc = min(acc, v);
        else acc += v;
    }
    red_i32[tid] = acc;
    __syncthreads();
    for (int off = nt >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            const int v = red_i32[tid + off];
            if (op == 1) red_i32[tid] = max(red_i32[tid], v);
            else if (op == 2) red_i32[tid] = min(red_i32[tid], v);
            else red_i32[tid] += v;
        }
        __syncthreads();
    }
    if (tid == 0) y[o] = red_i32[0];
}
"#;

const REDUCE_MODULE: &str = "reduce_typed_v3";
const REDUCE_ENTRY: &str = "reduce_f32";
const REDUCE_F16_ENTRY: &str = "reduce_f16";
const REDUCE_BF16_ENTRY: &str = "reduce_bf16";
const REDUCE_EXT_F32_ENTRY: &str = "reduce_ext_f32";
const REDUCE_EXT_F16_ENTRY: &str = "reduce_ext_f16";
const REDUCE_EXT_BF16_ENTRY: &str = "reduce_ext_bf16";
const REDUCE_LOGSUMEXP_F32_ENTRY: &str = "reduce_logsumexp_f32";
const REDUCE_LOGSUMEXP_F16_ENTRY: &str = "reduce_logsumexp_f16";
const REDUCE_LOGSUMEXP_BF16_ENTRY: &str = "reduce_logsumexp_bf16";
const REDUCE_SMALL_F32_ENTRY: &str = "reduce_small_f32";
const REDUCE_SMALL_F16_ENTRY: &str = "reduce_small_f16";
const REDUCE_SMALL_BF16_ENTRY: &str = "reduce_small_bf16";
const REDUCE_I64_ENTRY: &str = "reduce_i64";
const REDUCE_I32_ENTRY: &str = "reduce_i32";
const REDUCE_BOOL_ENTRY: &str = "reduce_bool";
const REDUCE_VALIDATE_AXES_ENTRY: &str = "validate_reduce_axes_i64";
pub const REDUCE_CAPTURE_ERROR_AXES: u32 = 128;
pub(crate) const BOOL_EXTREMA_OPSET: u64 = 20;

pub(crate) fn require_bool_extrema_opset(opset: u64) -> std::result::Result<(), String> {
    if opset < BOOL_EXTREMA_OPSET {
        return Err(format!(
            "BOOL data requires ONNX opset {BOOL_EXTREMA_OPSET} or newer; \
             got opset {opset}. Export at opset {BOOL_EXTREMA_OPSET} or newer or use numeric data."
        ));
    }
    Ok(())
}

/// Threads per block for the reduction (power of two → exact tree reduce).
const REDUCE_BLOCK: u32 = 256;

/// The reduction to apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Mean,
    Max,
    Min,
    /// Product of the group (`ReduceProd`).
    Prod,
    /// Sum of squares (`ReduceSumSquare`).
    SumSquare,
    /// Sum of absolute values (`ReduceL1`).
    L1,
    /// Euclidean norm `sqrt(sum(x^2))` (`ReduceL2`).
    L2,
    /// `log(sum(x))` (`ReduceLogSum`).
    LogSum,
    /// `log(sum(exp(x)))`, evaluated with max-subtraction stabilization to
    /// match the CPU EP (`reduce_ops.rs:179-226`): `m + log(sum(exp(x - m)))`
    /// where `m` is the group max. Routed through a dedicated two-pass kernel
    /// (`reduce_logsumexp_{f32,f16,bf16}`) rather than the generic
    /// `(pre,combine,post)`
    /// pipeline, since the max must be known before the exp-sum (`ReduceLogSumExp`).
    LogSumExp,
}

impl ReduceOp {
    fn name(self) -> &'static str {
        match self {
            ReduceOp::Sum => "ReduceSum",
            ReduceOp::Mean => "ReduceMean",
            ReduceOp::Max => "ReduceMax",
            ReduceOp::Min => "ReduceMin",
            ReduceOp::Prod => "ReduceProd",
            ReduceOp::SumSquare => "ReduceSumSquare",
            ReduceOp::L1 => "ReduceL1",
            ReduceOp::L2 => "ReduceL2",
            ReduceOp::LogSum => "ReduceLogSum",
            ReduceOp::LogSumExp => "ReduceLogSumExp",
        }
    }

    /// (`op` tag for the base kernel, `is_mean`). Only defined for the four base
    /// reductions; the extended ops route through [`ReduceOp::ext_tags`].
    fn kernel_tags(self) -> (i32, i32) {
        match self {
            ReduceOp::Sum => (0, 0),
            ReduceOp::Mean => (0, 1),
            ReduceOp::Max => (1, 0),
            ReduceOp::Min => (2, 0),
            _ => (0, 0),
        }
    }

    /// `(pre, combine, post)` tags for the typed extended-reduce kernels:
    /// `pre` transforms each element (0 id, 1 abs, 2 square, 3 exp), `combine`
    /// folds the group (0 add, 1 mul), and `post` maps the accumulator (0 none,
    /// 1 sqrt, 2 ln). Returns `None` for the four base reductions.
    ///
    /// `LogSumExp` returns `Some(..)` only so it routes past the cudnn/identity
    /// paths; its numerics use the dedicated typed two-pass LogSumExp kernel, so
    /// the tag values themselves are inert for that op.
    fn ext_tags(self) -> Option<(i32, i32, i32)> {
        match self {
            ReduceOp::Prod => Some((0, 1, 0)),
            ReduceOp::SumSquare => Some((2, 0, 0)),
            ReduceOp::L1 => Some((1, 0, 0)),
            ReduceOp::L2 => Some((2, 0, 1)),
            ReduceOp::LogSum => Some((0, 0, 2)),
            ReduceOp::LogSumExp => Some((3, 0, 2)),
            ReduceOp::Sum | ReduceOp::Mean | ReduceOp::Max | ReduceOp::Min => None,
        }
    }

    fn cudnn_op(self) -> Option<CudnnReduceOp> {
        match self {
            ReduceOp::Sum => Some(CudnnReduceOp::Add),
            ReduceOp::Mean => Some(CudnnReduceOp::Average),
            ReduceOp::Max
            | ReduceOp::Min
            | ReduceOp::Prod
            | ReduceOp::SumSquare
            | ReduceOp::L1
            | ReduceOp::L2
            | ReduceOp::LogSum
            | ReduceOp::LogSumExp => None,
        }
    }
}

/// A resolved reduction: which axes are reduced, plus the derived
/// `base`/`delta` offset tables and the expected output shape. Computed on the
/// host (GPU-free), so it is directly unit-testable.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct ReductionPlan {
    /// Input base offset for each output element (`len == out_count`).
    pub base: Vec<i64>,
    /// Offset delta for each element of a reduction group (`len == reduce_count`).
    pub delta: Vec<i64>,
    /// Expected output shape (keepdims-aware).
    pub out_shape: Vec<usize>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ReductionGeometry {
    input_count: usize,
    out_count: usize,
    reduce_count: usize,
}

/// How float reduction kernels address their groups: explicit offset tables,
/// or (null tables) the affine map of one contiguous reduced run.
#[derive(Clone, Copy, Debug)]
struct ReduceAddressing {
    base: CUdeviceptr,
    delta: CUdeviceptr,
    /// `(inner, span)` for a contiguous `[outer, R, inner]` input with
    /// `span = R * inner`.
    affine: Option<(i64, i64)>,
}

/// `(inner, span)` when the reduced axes form one contiguous run once unit
/// dimensions are ignored, so a contiguous input reads output `o`'s group at
/// `(o / inner) * span + o % inner + r * inner`; `None` needs offset tables.
fn affine_reduction(shape: &[usize], reduce: &[bool]) -> Option<(i64, i64)> {
    let dims: Vec<(usize, bool)> = shape
        .iter()
        .zip(reduce)
        .filter(|&(&size, _)| size != 1)
        .map(|(&size, &reduced)| (size, reduced))
        .collect();
    let first = dims.iter().position(|&(_, reduced)| reduced);
    let last = dims.iter().rposition(|&(_, reduced)| reduced);
    let (group, inner) = match (first, last) {
        (Some(first), Some(last)) => {
            if dims[first..=last].iter().any(|&(_, reduced)| !reduced) {
                return None;
            }
            (&dims[first..=last], &dims[last + 1..])
        }
        _ => (&dims[..0], &dims[..0]),
    };
    let product = |dims: &[(usize, bool)]| {
        dims.iter().try_fold(1i64, |acc, &(size, _)| {
            acc.checked_mul(i64::try_from(size).ok()?)
        })
    };
    let inner = product(inner)?;
    let span = product(group)?.checked_mul(inner)?;
    Some((inner, span))
}

fn checked_shape_product(
    op: &str,
    shape: &[usize],
    axes: impl Iterator<Item = usize>,
    purpose: &str,
) -> Result<usize> {
    let axes = axes.collect::<Vec<_>>();
    if axes.iter().any(|&axis| shape[axis] == 0) {
        return Ok(0);
    }
    let mut product = 1usize;
    for axis in axes {
        let dimension = shape[axis];
        product = product.checked_mul(dimension).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "cuda_ep {op}: shape-product overflow while planning {purpose} for input shape \
                 {shape:?}: axis {axis} has dimension {dimension}, which cannot multiply the \
                 partial product {product} within usize. HOW: reduce the tensor dimensions before \
                 workspace planning/admission."
            ))
        })?;
    }
    Ok(product)
}

impl ReductionGeometry {
    fn checked(op: &str, shape: &[usize], reduce: &[bool]) -> Result<Self> {
        if shape.len() != reduce.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: reduction geometry has rank {} for input shape {shape:?}, but the \
                 reduce mask has length {}",
                shape.len(),
                reduce.len()
            )));
        }
        let out_count = checked_shape_product(
            op,
            shape,
            (0..shape.len()).filter(|&axis| !reduce[axis]),
            "output elements from kept axes",
        )?;
        let reduce_count = checked_shape_product(
            op,
            shape,
            (0..shape.len()).filter(|&axis| reduce[axis]),
            "elements per reduction group",
        )?;
        let input_count = checked_shape_product(op, shape, 0..shape.len(), "input elements")?;
        Ok(Self {
            input_count,
            out_count,
            reduce_count,
        })
    }
}

fn block_reduction_parallel(geometry: &ReductionGeometry, sm_count: usize) -> bool {
    geometry.out_count >= sm_count || geometry.reduce_count <= REDUCE_BLOCK as usize
}

/// Checked row-major contiguous strides for `shape`.
fn contiguous_strides_usize(op: &str, shape: &[usize]) -> Result<Vec<usize>> {
    let mut strides = vec![0usize; shape.len()];
    let mut acc = 1usize;
    for d in (0..shape.len()).rev() {
        strides[d] = acc;
        acc = acc.checked_mul(shape[d]).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "cuda_ep {op}: stride-product overflow for input shape {shape:?} at axis {d}: \
                 dimension {} cannot multiply the trailing stride {} within usize. HOW: reduce \
                 the tensor dimensions before workspace planning/admission.",
                shape[d], strides[d]
            ))
        })?;
    }
    Ok(strides)
}

fn reduced_output_shape(in_shape: &[usize], reduce: &[bool], keepdims: bool) -> Vec<usize> {
    let mut out_shape = Vec::with_capacity(in_shape.len());
    for (dim, &is_reduced) in in_shape.iter().zip(reduce) {
        if is_reduced {
            if keepdims {
                out_shape.push(1);
            }
        } else {
            out_shape.push(*dim);
        }
    }
    out_shape
}

/// Build same-rank input/output descriptors; squeezed ONNX output dimensions
/// remain size-one in cuDNN because this preserves the same contiguous storage.
pub(crate) fn cudnn_reduce_specs(
    op: &str,
    dtype: DataType,
    in_shape: &[usize],
    reduce: &[bool],
) -> Result<(TensorDescriptorSpec, TensorDescriptorSpec)> {
    let cudnn_out_shape: Vec<usize> = in_shape
        .iter()
        .zip(reduce)
        .map(|(&dim, &is_reduced)| if is_reduced { 1 } else { dim })
        .collect();
    let input_strides = contiguous_strides_usize(op, in_shape)?;
    let output_strides = contiguous_strides_usize(op, &cudnn_out_shape)?;
    let input = TensorDescriptorSpec::new(dtype, in_shape, &input_strides)?;
    let output = TensorDescriptorSpec::new(dtype, &cudnn_out_shape, &output_strides)?;
    Ok((input, output))
}

/// Build the [`ReductionPlan`] for `in_shape`, a `reduce[d]` mask, and
/// `keepdims`. The `base`/`delta` split is exact because row-major strides are
/// independent per axis (see the module docs).
fn build_plan(
    op: &str,
    in_shape: &[usize],
    reduce: &[bool],
    keepdims: bool,
    geometry: &ReductionGeometry,
) -> Result<ReductionPlan> {
    let rank = in_shape.len();
    let strides = contiguous_strides_usize(op, in_shape)?
        .into_iter()
        .enumerate()
        .map(|(axis, stride)| {
            i64::try_from(stride).map_err(|_| {
                EpError::KernelFailed(format!(
                    "cuda_ep {op}: offset-geometry overflow for input shape {in_shape:?} at axis \
                     {axis}: contiguous stride {stride} exceeds i64. HOW: reduce the tensor \
                     dimensions before workspace planning/admission."
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let kept_axes: Vec<usize> = (0..rank).filter(|&d| !reduce[d]).collect();
    let red_axes: Vec<usize> = (0..rank).filter(|&d| reduce[d]).collect();

    let kept_dims: Vec<usize> = kept_axes.iter().map(|&d| in_shape[d]).collect();
    let red_dims: Vec<usize> = red_axes.iter().map(|&d| in_shape[d]).collect();

    let base = enumerate_offsets(
        op,
        in_shape,
        &kept_dims,
        &kept_axes,
        &strides,
        geometry.out_count.max(1),
        "kept-axis offsets",
    )?;
    let delta = enumerate_offsets(
        op,
        in_shape,
        &red_dims,
        &red_axes,
        &strides,
        geometry.reduce_count.max(1),
        "reduced-axis offsets",
    )?;

    // Output shape: kept dims in order; reduced dims become size-1 (keepdims) or
    // are squeezed out.
    let out_shape = reduced_output_shape(in_shape, reduce, keepdims);

    Ok(ReductionPlan {
        base,
        delta,
        out_shape,
    })
}

/// Enumerate the input offsets for every multi-index over `dims` (row-major),
/// where `axes[k]` is the input axis of `dims[k]` and `strides` are the input
/// strides. Returns `[0]` for an empty dim set (a single all-zero coordinate).
fn enumerate_offsets(
    op: &str,
    in_shape: &[usize],
    dims: &[usize],
    axes: &[usize],
    strides: &[i64],
    total: usize,
    purpose: &str,
) -> Result<Vec<i64>> {
    let mut out = Vec::new();
    out.try_reserve_exact(total).map_err(|error| {
        EpError::KernelFailed(format!(
            "cuda_ep {op}: could not reserve {total} {purpose} entries for input shape \
             {in_shape:?}: {error}. HOW: reduce the tensor dimensions before execution."
        ))
    })?;
    let mut idx = vec![0usize; dims.len()];
    loop {
        let mut off = 0i64;
        for k in 0..dims.len() {
            let axis = axes[k];
            let coord = i64::try_from(idx[k]).map_err(|_| {
                EpError::KernelFailed(format!(
                    "cuda_ep {op}: offset-geometry overflow while planning {purpose} for input \
                     shape {in_shape:?}: coordinate {} on axis {axis} exceeds i64",
                    idx[k]
                ))
            })?;
            let term = coord.checked_mul(strides[axis]).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "cuda_ep {op}: offset-geometry overflow while planning {purpose} for input \
                     shape {in_shape:?}: coordinate {coord} times stride {} on axis {axis} \
                     exceeds i64",
                    strides[axis]
                ))
            })?;
            off = off.checked_add(term).ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "cuda_ep {op}: offset-geometry overflow while planning {purpose} for input \
                     shape {in_shape:?}: adding axis {axis} contribution {term} to partial offset \
                     {off} exceeds i64"
                ))
            })?;
        }
        out.push(off);
        if !next_index(dims, &mut idx) {
            break;
        }
    }
    Ok(out)
}

/// Increment a row-major multi-index `idx` within `dims`; returns `false` on
/// wrap (end of iteration). An empty `dims` yields a single iteration.
fn next_index(dims: &[usize], idx: &mut [usize]) -> bool {
    for d in (0..dims.len()).rev() {
        idx[d] += 1;
        if idx[d] < dims[d] {
            return true;
        }
        idx[d] = 0;
    }
    false
}

macro_rules! reduce_factory {
    ($factory:ident, $variant:expr) => {
        /// Factory reading `axes` (optional attribute), `keepdims` (default 1)
        /// and `noop_with_empty_axes` (default 0), plus the shared runtime.
        pub struct $factory {
            pub runtime: Arc<CudaRuntime>,
        }
        impl KernelFactory for $factory {
            fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
                let axes_attr = node
                    .attr("axes")
                    .and_then(|a| a.as_ints())
                    .map(<[i64]>::to_vec);
                let keepdims = node.attr("keepdims").and_then(|a| a.as_int()).unwrap_or(1) != 0;
                let noop_with_empty_axes = node
                    .attr("noop_with_empty_axes")
                    .and_then(|a| a.as_int())
                    .unwrap_or(0)
                    != 0;
                Ok(Box::new(ReduceKernel {
                    op: $variant,
                    opset: node
                        .version
                        .and_then(|v| u64::try_from(v).ok())
                        .unwrap_or(1),
                    axes_attr,
                    keepdims,
                    noop_with_empty_axes,
                    runtime: self.runtime.clone(),
                    reduce_metadata: Mutex::new(ReductionMetadataCache::new(self.runtime.clone())),
                    prepared_execution: Mutex::new(None),
                    capture_ready: Mutex::new(None),
                }))
            }
        }
    };
}

reduce_factory!(ReduceSumFactory, ReduceOp::Sum);
reduce_factory!(ReduceMeanFactory, ReduceOp::Mean);
reduce_factory!(ReduceMaxFactory, ReduceOp::Max);
reduce_factory!(ReduceMinFactory, ReduceOp::Min);
reduce_factory!(ReduceProdFactory, ReduceOp::Prod);
reduce_factory!(ReduceSumSquareFactory, ReduceOp::SumSquare);
reduce_factory!(ReduceL1Factory, ReduceOp::L1);
reduce_factory!(ReduceL2Factory, ReduceOp::L2);
reduce_factory!(ReduceLogSumFactory, ReduceOp::LogSum);
reduce_factory!(ReduceLogSumExpFactory, ReduceOp::LogSumExp);

/// f32 reduction kernel carrying the op, the attribute `axes` (opset < 13/18),
/// `keepdims`, `noop_with_empty_axes`, and the shared runtime.
#[derive(Debug)]
pub struct ReduceKernel {
    op: ReduceOp,
    opset: u64,
    axes_attr: Option<Vec<i64>>,
    keepdims: bool,
    noop_with_empty_axes: bool,
    runtime: Arc<CudaRuntime>,
    /// Cached i64 base/delta offset tables (and axes) for the NVRTC block-reduce
    /// path. Shared by the Int64 DATA reduce and every float/bf16 reduce that
    /// falls to the NVRTC kernel (all `ReduceSumSquare`/L1/L2/Prod/LogSum…
    /// extended ops, bf16, and f16/f32 when cuDNN is absent). Caching the tables
    /// means a shape-stable decode reduce allocates nothing per call and records
    /// into a captured CUDA graph segment instead of shredding it with a
    /// per-call `alloc`/`htod`/`sync`/`free`.
    reduce_metadata: Mutex<ReductionMetadataCache>,
    /// Prospective dispatch state produced by the execution-time workspace
    /// query. It is never capture-visible: allocation failure or an abandoned
    /// dispatch may leave a candidate here, but the last successful immutable
    /// snapshot remains authoritative until matching execution succeeds.
    prepared_execution: Mutex<Option<PreparedReductionExecution>>,
    /// Immutable signature and complete private-resource set from the most
    /// recent successful capture-safe call. Failed replacement calls leave it
    /// untouched; a successful replacement publishes the new state atomically.
    capture_ready: Mutex<Option<Arc<ReductionCaptureReady>>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ReductionMetadataKey {
    input_shape: Vec<usize>,
    reduce: Vec<bool>,
    keepdims: bool,
    axes: Vec<i64>,
}

#[derive(Debug)]
struct ReductionMetadataCache {
    runtime: Arc<CudaRuntime>,
    current: Option<PreparedReductionMetadata>,
}

/// One immutable physical owner for the three tables consumed together.
#[derive(Clone, Debug)]
struct PreparedReductionMetadata {
    key: ReductionMetadataKey,
    payload: Arc<NativeDeviceAllocation>,
    base: CUdeviceptr,
    delta: CUdeviceptr,
    axes: CUdeviceptr,
}

impl PreparedReductionMetadata {
    fn pointers(&self) -> (CUdeviceptr, CUdeviceptr, CUdeviceptr) {
        (self.base, self.delta, self.axes)
    }
    fn resources(&self) -> Vec<DeviceGraphResource> {
        vec![NativeDeviceAllocation::device_graph_resource(&self.payload)]
    }
}

/// Cold host payload only: checked layout and one contiguous upload. Empty
/// table slots get an initialized i64 sentinel, keeping every ABI pointer in
/// the same owner even when an axes list is empty.
struct ReductionMetadataPayload {
    layout: WorkspaceLayout<3>,
    bytes: Vec<u8>,
}
impl ReductionMetadataPayload {
    fn layout_for(counts: [usize; 3]) -> Result<WorkspaceLayout<3>> {
        let region = |label, count: usize| {
            std::alloc::Layout::array::<i64>(count.max(1)).map_err(|_| EpError::KernelFailed(format!(
                "cuda_ep reduction metadata {label} table count {count} exceeds addressable i64 storage; reduce the tensor or axes extent",
            )))
        };
        WorkspaceLayout::new([
            region("base", counts[0])?,
            region("delta", counts[1])?,
            region("axes", counts[2])?,
        ])
    }
    fn new(base: &[i64], delta: &[i64], axes: &[i64]) -> Result<Self> {
        let layout = Self::layout_for([base.len(), delta.len(), axes.len()])?;
        let mut bytes = Vec::with_capacity(layout.bytes());
        for table in [base, delta, axes] {
            if table.is_empty() {
                bytes.extend_from_slice(&0i64.to_ne_bytes());
            } else {
                for value in table {
                    bytes.extend_from_slice(&value.to_ne_bytes());
                }
            }
        }
        debug_assert_eq!(bytes.len(), layout.bytes());
        Ok(Self { layout, bytes })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ReductionCaptureRoute {
    Cudnn,
    Nvrtc,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ReductionCaptureSignature {
    dtype: DataType,
    input_shape: Vec<usize>,
    output_shape: Vec<usize>,
    reduce: Vec<bool>,
    axes: Vec<i64>,
    keepdims: bool,
    route: ReductionCaptureRoute,
}

#[derive(Clone)]
struct ReductionCaptureReady {
    signature: ReductionCaptureSignature,
    resources: Vec<DeviceGraphResource>,
    cudnn: Option<Arc<Mutex<CudnnReduceCache>>>,
}

impl std::fmt::Debug for ReductionCaptureReady {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReductionCaptureReady")
            .field("signature", &self.signature)
            .field(
                "resource_ids",
                &ReduceKernel::capture_resource_ids(&self.resources),
            )
            .field("has_cudnn_plan", &self.cudnn.is_some())
            .finish()
    }
}

#[derive(Clone)]
struct PreparedReductionExecution {
    input_dtype: DataType,
    input_shape: Vec<usize>,
    input_count: usize,
    axes_input_ptr: Option<usize>,
    capturing: bool,
    axes_raw: Option<Vec<i64>>,
    reduce: Vec<bool>,
    geometry: ReductionGeometry,
    route: ReductionCaptureRoute,
    cudnn: Option<Arc<Mutex<CudnnReduceCache>>>,
    workspace: WorkspaceRequirement,
    capture_snapshot: Option<Arc<ReductionCaptureReady>>,
}

impl std::fmt::Debug for PreparedReductionExecution {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedReductionExecution")
            .field("input_dtype", &self.input_dtype)
            .field("input_shape", &self.input_shape)
            .field("input_count", &self.input_count)
            .field("axes_input_ptr", &self.axes_input_ptr)
            .field("capturing", &self.capturing)
            .field("axes_raw", &self.axes_raw)
            .field("reduce", &self.reduce)
            .field("geometry", &self.geometry)
            .field("route", &self.route)
            .field("has_cudnn_plan", &self.cudnn.is_some())
            .field("workspace", &self.workspace)
            .field("has_capture_snapshot", &self.capture_snapshot.is_some())
            .finish()
    }
}

impl ReductionMetadataCache {
    fn new(runtime: Arc<CudaRuntime>) -> Self {
        Self {
            runtime,
            current: None,
        }
    }

    fn prepare(
        &mut self,
        op: &str,
        input_shape: &[usize],
        reduce: &[bool],
        keepdims: bool,
        axes: &[i64],
        geometry: &ReductionGeometry,
    ) -> Result<PreparedReductionMetadata> {
        let key = ReductionMetadataKey {
            input_shape: input_shape.to_vec(),
            reduce: reduce.to_vec(),
            keepdims,
            axes: axes.to_vec(),
        };
        if let Some(current) = &self.current
            && current.key == key
        {
            return Ok(current.clone());
        }
        if self.runtime.is_capturing()? {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: reduction metadata changed during CUDA graph capture; abort recording and eagerly warm the exact shape/axes before capture",
            )));
        }
        if self.current.is_some() {
            self.runtime.synchronize()?;
        }

        // The cache key determines the complete offset geometry. A hit above
        // reuses its already-validated tables without rebuilding large Host
        // base/delta vectors; cold plans retain all checked geometry guards.
        let plan = build_plan(op, input_shape, reduce, keepdims, geometry)?;
        let payload = ReductionMetadataPayload::new(&plan.base, &plan.delta, axes)?;
        let allocation = NativeDeviceAllocation::allocate_shared(
            &self.runtime,
            payload.bytes.len(),
            nxrt_memory_api::MemoryRole::Workspace { step_scoped: false },
        )?;
        let [base, delta, axes] = payload.layout.bind(Some(WorkspaceView::new(
            DevicePtrMut(allocation.ptr() as *mut c_void),
            allocation.bytes(),
        )))?;
        // SAFETY: the fresh immutable owner covers the complete contiguous
        // payload. The synchronous upload proves the Host bytes may retire.
        unsafe { self.runtime.htod(&payload.bytes, allocation.ptr()) }?;
        let prepared = PreparedReductionMetadata {
            key,
            base: cuptr(base.ptr().0.cast_const()),
            delta: cuptr(delta.ptr().0.cast_const()),
            axes: cuptr(axes.ptr().0.cast_const()),
            payload: allocation,
        };
        Ok(prepared)
    }

    fn commit(&mut self, prepared: PreparedReductionMetadata) {
        self.current = Some(prepared);
    }
}

/// Resolve the reduced-axis mask from the raw axes list (input or attribute),
/// honouring `noop_with_empty_axes`. Mirrors the CPU EP.
pub(crate) fn resolve_reduce_mask(
    op: &str,
    axes_raw: &Option<Vec<i64>>,
    rank: usize,
    noop_with_empty_axes: bool,
) -> Result<Vec<bool>> {
    let mut reduce = vec![false; rank];
    match axes_raw {
        Some(a) if a.is_empty() => {
            if !noop_with_empty_axes {
                reduce.iter_mut().for_each(|r| *r = true);
            }
        }
        Some(axes) => {
            for &a in axes {
                let ax = if a < 0 { a + rank as i64 } else { a };
                if ax < 0 || ax as usize >= rank {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep {op}: axis {a} is out of range for a rank-{rank} input; \
                         axis must lie in [-{rank}, {rank})"
                    )));
                }
                reduce[ax as usize] = true;
            }
        }
        None => {
            if !noop_with_empty_axes {
                reduce.iter_mut().for_each(|r| *r = true);
            }
        }
    }
    Ok(reduce)
}

impl ReduceKernel {
    fn capture_signature(
        &self,
        x: &TensorView,
        output: &TensorMut,
        reduce: &[bool],
        axes: &[i64],
        route: ReductionCaptureRoute,
    ) -> ReductionCaptureSignature {
        ReductionCaptureSignature {
            dtype: x.dtype,
            input_shape: x.shape.to_vec(),
            output_shape: output.shape.to_vec(),
            reduce: reduce.to_vec(),
            axes: axes.to_vec(),
            keepdims: self.keepdims,
            route,
        }
    }

    fn capture_resource_ids(resources: &[DeviceGraphResource]) -> Vec<usize> {
        resources
            .iter()
            .map(DeviceGraphResource::identity)
            .collect()
    }

    fn validate_captured_snapshot(
        ready: Arc<ReductionCaptureReady>,
        signature: &ReductionCaptureSignature,
    ) -> Result<Arc<ReductionCaptureReady>> {
        if ready.signature != *signature {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep ReduceSum: reduction signature changed during CUDA graph capture: \
                 warmed={:?}, current={signature:?}. HOW: end or abort capture, then warm the \
                 exact replacement signature before capturing it.",
                ready.signature
            )));
        }
        Ok(ready)
    }

    fn validate_captured_resources(
        &self,
        ready: &ReductionCaptureReady,
        resources: &[DeviceGraphResource],
    ) -> Result<()> {
        let warmed_ids = Self::capture_resource_ids(&ready.resources);
        let current_ids = Self::capture_resource_ids(resources);
        if warmed_ids != current_ids {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep ReduceSum: private reduction resources changed during CUDA graph \
                 capture: warmed={warmed_ids:?}, current={current_ids:?}. HOW: abort capture and \
                 successfully warm the exact signature/resources before retrying."
            )));
        }
        for resource in resources {
            self.runtime.require_captured_address_owner(
                resource.identity(),
                "Reduce metadata allocation",
            )?;
        }
        Ok(())
    }

    fn publish_capture_ready(
        &self,
        signature: ReductionCaptureSignature,
        resources: Vec<DeviceGraphResource>,
        cudnn: Option<Arc<Mutex<CudnnReduceCache>>>,
    ) -> Result<()> {
        *self.capture_ready.lock().map_err(|_| {
            EpError::KernelFailed(
                "cuda_ep ReduceSum: capture-ready signature lock was poisoned".into(),
            )
        })? = Some(Arc::new(ReductionCaptureReady {
            signature,
            resources,
            cudnn,
        }));
        Ok(())
    }

    fn publish_capture_unsupported(&self) -> Result<()> {
        *self.capture_ready.lock().map_err(|_| {
            EpError::KernelFailed(
                "cuda_ep ReduceSum: capture-ready signature lock was poisoned".into(),
            )
        })? = None;
        Ok(())
    }

    /// Read the optional axes **input** (opset 13/18+) off the device as `i64`.
    fn read_axes_input(&self, op: &str, axes: &TensorView) -> Result<Vec<i64>> {
        if !axes.is_contiguous() {
            return Err(not_implemented(format!(
                "{op} with a non-contiguous (strided) axes input; materialise it first"
            )));
        }
        let n = axes.numel();
        if n == 0 && matches!(axes.dtype, DataType::Int64 | DataType::Int32) {
            return Ok(Vec::new());
        }
        let src = cuptr(axes.data_ptr::<u8>() as *const c_void);
        match axes.dtype {
            DataType::Int64 => {
                let mut bytes = vec![0u8; n * std::mem::size_of::<i64>()];
                // SAFETY: `src` is a live device allocation of `n` i64 elements
                // (contiguous, validated); `bytes` is sized to match.
                unsafe { self.runtime.dtoh(&mut bytes, src) }?;
                Ok(bytes
                    .chunks_exact(8)
                    .map(|c| i64::from_ne_bytes(c.try_into().unwrap()))
                    .collect())
            }
            DataType::Int32 => {
                let mut bytes = vec![0u8; n * std::mem::size_of::<i32>()];
                // SAFETY: as above, for `n` i32 elements.
                unsafe { self.runtime.dtoh(&mut bytes, src) }?;
                Ok(bytes
                    .chunks_exact(4)
                    .map(|c| i32::from_ne_bytes(c.try_into().unwrap()) as i64)
                    .collect())
            }
            other => Err(not_implemented(format!(
                "{op} with axes input dtype {other:?} (expected int32 or int64)"
            ))),
        }
    }

    fn resolve_axes_for_dispatch(
        &self,
        op: &str,
        inputs: &[TensorView],
        capturing: bool,
    ) -> Result<Option<Vec<i64>>> {
        let Some(axes) = inputs.get(1).filter(|axes| !axes.is_absent()) else {
            return Ok(self.axes_attr.clone());
        };
        if capturing {
            if axes.dtype != DataType::Int64 {
                return Err(EpError::KernelFailed(
                    "cuda_ep ReduceSum: captured axes input must be Int64".into(),
                ));
            }
            let cached_axes = self
                .capture_ready
                .lock()
                .map_err(|_| {
                    EpError::KernelFailed(
                        "cuda_ep ReduceSum: capture-ready signature lock was poisoned".into(),
                    )
                })?
                .as_ref()
                .map(|ready| ready.signature.axes.clone());
            let axes = match cached_axes {
                Some(axes) => axes,
                None => {
                    return Err(EpError::KernelFailed(
                        "cuda_ep ReduceSum: axes were not part of a successful warmed capture \
                         signature before CUDA graph capture"
                            .into(),
                    ));
                }
            };
            Ok(Some(axes))
        } else {
            self.read_axes_input(op, axes).map(Some)
        }
    }

    fn route_for(
        &self,
        dtype: DataType,
        shape: &[usize],
        reduce: &[bool],
        geometry: &ReductionGeometry,
    ) -> ReductionCaptureRoute {
        if dtype != DataType::Float32
            || self.op.cudnn_op().is_none()
            || !self.runtime.cudnn().is_available()
            || shape.is_empty()
            || !reduce.iter().any(|&axis| axis)
        {
            return ReductionCaptureRoute::Nvrtc;
        }
        let sm_count = self.runtime.capabilities().multiprocessor_count() as usize;
        if block_reduction_parallel(geometry, sm_count) {
            ReductionCaptureRoute::Nvrtc
        } else {
            ReductionCaptureRoute::Cudnn
        }
    }

    fn ready_matches_dispatch(
        &self,
        ready: &ReductionCaptureReady,
        dtype: DataType,
        shape: &[usize],
        reduce: &[bool],
        axes_raw: &Option<Vec<i64>>,
        route: ReductionCaptureRoute,
    ) -> bool {
        ready.signature.dtype == dtype
            && ready.signature.input_shape == shape
            && ready.signature.reduce == reduce
            && ready.signature.axes == axes_raw.as_deref().unwrap_or(&[])
            && ready.signature.keepdims == self.keepdims
            && ready.signature.route == route
    }

    fn prepared_matches_inputs(
        prepared: &PreparedReductionExecution,
        inputs: &[TensorView],
        capturing: bool,
    ) -> bool {
        let Some(input) = inputs.first() else {
            return false;
        };
        let axes_input_ptr = inputs
            .get(1)
            .map(|axes| cuptr(axes.data_ptr::<u8>() as *const c_void) as usize);
        prepared.input_dtype == input.dtype
            && prepared.input_shape == input.shape
            && prepared.input_count == inputs.len()
            && prepared.axes_input_ptr == axes_input_ptr
            && prepared.capturing == capturing
    }

    fn prepare_execution(
        &self,
        inputs: &[TensorView],
        capturing: bool,
    ) -> Result<PreparedReductionExecution> {
        if !(1..=2).contains(&inputs.len()) {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {}: expected 1-2 inputs (data[, axes]), got {}",
                self.op.name(),
                inputs.len()
            )));
        }
        let x = &inputs[0];
        let axes_raw = self.resolve_axes_for_dispatch(self.op.name(), inputs, capturing)?;
        let reduce = resolve_reduce_mask(
            self.op.name(),
            &axes_raw,
            x.shape.len(),
            self.noop_with_empty_axes,
        )?;
        let geometry = ReductionGeometry::checked(self.op.name(), x.shape, &reduce)?;
        let route = self.route_for(x.dtype, x.shape, &reduce, &geometry);
        let ready = self
            .capture_ready
            .lock()
            .map_err(|_| {
                EpError::KernelFailed(
                    "cuda_ep ReduceSum: capture-ready signature lock was poisoned".into(),
                )
            })?
            .clone();
        let capture_snapshot = capturing
            .then(|| {
                ready.clone().ok_or_else(|| {
                    EpError::KernelFailed(
                        "cuda_ep ReduceSum: capture began without a successful warmed reduction \
                     snapshot. HOW: abort capture and execute the exact fixed-shape reduction \
                     successfully before retrying."
                            .into(),
                    )
                })
            })
            .transpose()?;
        if let Some(ready) = &capture_snapshot
            && !self.ready_matches_dispatch(ready, x.dtype, x.shape, &reduce, &axes_raw, route)
        {
            return Err(EpError::KernelFailed(
                "cuda_ep ReduceSum: reduction signature changed during CUDA graph capture. \
             HOW: abort capture and successfully warm the exact replacement signature \
             before retrying."
                    .into(),
            ));
        }

        let cudnn = if route == ReductionCaptureRoute::Cudnn {
            if let Some(ready) = ready.as_ref().filter(|ready| {
                self.ready_matches_dispatch(ready, x.dtype, x.shape, &reduce, &axes_raw, route)
            }) {
                Some(ready.cudnn.clone().ok_or_else(|| {
                    EpError::KernelFailed(
                        "cuda_ep ReduceSum: warmed cuDNN reduction snapshot is missing its \
                         descriptor/workspace plan"
                            .into(),
                    )
                })?)
            } else if capturing {
                return Err(EpError::KernelFailed(
                    "cuda_ep ReduceSum: reduction signature changed during CUDA graph capture. \
                     HOW: abort capture and successfully warm the exact f32 cuDNN reduction \
                     signature before retrying."
                        .into(),
                ));
            } else {
                let cudnn_op = self.op.cudnn_op().expect("cuDNN route has an operation");
                let (input_spec, output_spec) =
                    cudnn_reduce_specs(self.op.name(), x.dtype, x.shape, &reduce)?;
                let plan = self.runtime.cudnn().with_handle(|handle| {
                    handle.prepare_reduce(&input_spec, &output_spec, cudnn_op)
                })?;
                self.runtime
                    .staged_warm_cache_mutation("Reduce cuDNN workspace query")?;
                Some(Arc::new(Mutex::new(plan)))
            }
        } else {
            None
        };
        let workspace = match &cudnn {
            Some(plan) => {
                let plan = plan.lock().map_err(|_| {
                    EpError::KernelFailed(
                        "cuda_ep ReduceSum: staged cuDNN plan lock was poisoned".into(),
                    )
                })?;
                governed_workspace_requirement(plan.workspace_bytes())
            }
            None => WorkspaceRequirement::NONE,
        };
        Ok(PreparedReductionExecution {
            input_dtype: x.dtype,
            input_shape: x.shape.to_vec(),
            input_count: inputs.len(),
            axes_input_ptr: inputs
                .get(1)
                .map(|axes| cuptr(axes.data_ptr::<u8>() as *const c_void) as usize),
            capturing,
            axes_raw,
            reduce,
            geometry,
            route,
            cudnn,
            workspace,
            capture_snapshot,
        })
    }

    fn workspace_requirement_from_metadata(
        &self,
        inputs: &[TensorMetadata<'_>],
        capturing: bool,
    ) -> Result<WorkspaceRequirement> {
        let Some(x) = inputs.first() else {
            return Ok(WorkspaceRequirement::NONE);
        };
        if !x.present {
            return Ok(WorkspaceRequirement::NONE);
        }
        if self.op.cudnn_op().is_none()
            || x.dtype != DataType::Float32
            || !self.runtime.cudnn().is_available()
        {
            return Ok(WorkspaceRequirement::NONE);
        }
        let axes_raw = if inputs.get(1).is_some_and(|axes| axes.present) {
            self.capture_ready
                .lock()
                .map_err(|_| {
                    EpError::KernelFailed(
                        "cuda_ep ReduceSum: capture-ready signature lock was poisoned".into(),
                    )
                })?
                .as_ref()
                .map(|ready| ready.signature.axes.clone())
        } else {
            self.axes_attr.clone()
        };
        let reduce = resolve_reduce_mask(
            self.op.name(),
            &axes_raw,
            x.shape.len(),
            self.noop_with_empty_axes,
        )?;
        let geometry = ReductionGeometry::checked(self.op.name(), x.shape, &reduce)?;
        if x.shape.is_empty() || !reduce.iter().any(|&axis| axis) {
            return Ok(WorkspaceRequirement::NONE);
        }
        let route = self.route_for(x.dtype, x.shape, &reduce, &geometry);
        if route != ReductionCaptureRoute::Cudnn {
            return Ok(WorkspaceRequirement::NONE);
        }
        let current = self
            .capture_ready
            .lock()
            .map_err(|_| {
                EpError::KernelFailed(
                    "cuda_ep ReduceSum: capture-ready signature lock was poisoned".into(),
                )
            })?
            .clone();
        let plan = if let Some(ready) = current.as_ref().filter(|ready| {
            self.ready_matches_dispatch(ready, x.dtype, x.shape, &reduce, &axes_raw, route)
        }) {
            ready.cudnn.clone().ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep ReduceSum: warmed cuDNN reduction snapshot is missing its \
                     descriptor/workspace plan"
                        .into(),
                )
            })?
        } else if capturing {
            return Err(EpError::KernelFailed(
                "cuda_ep ReduceSum: metadata workspace query does not match the immutable \
                 reduction snapshot being captured. HOW: abort capture and warm the exact \
                 signature first."
                    .into(),
            ));
        } else {
            let cudnn_op = self.op.cudnn_op().expect("cuDNN route has an operation");
            let (input_spec, output_spec) =
                cudnn_reduce_specs(self.op.name(), x.dtype, x.shape, &reduce)?;
            Arc::new(Mutex::new(self.runtime.cudnn().with_handle(|handle| {
                handle.prepare_reduce(&input_spec, &output_spec, cudnn_op)
            })?))
        };
        let plan = plan.lock().map_err(|_| {
            EpError::KernelFailed("cuda_ep ReduceSum: cuDNN plan lock was poisoned".into())
        })?;
        Ok(governed_workspace_requirement(plan.workspace_bytes()))
    }

    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let op = self.op.name();
        if !(1..=2).contains(&inputs.len()) || outputs.len() != 1 {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: expected 1-2 inputs (data[, axes]) and 1 output, got {} and {}",
                inputs.len(),
                outputs.len()
            )));
        }
        let x = &inputs[0];
        let cudnn_op = self.op.cudnn_op();
        let bool_identity = match (x.dtype, self.op) {
            (DataType::Bool, ReduceOp::Max) => Some(0),
            (DataType::Bool, ReduceOp::Min) => Some(1),
            _ => None,
        };
        let supported_dtype = if bool_identity.is_some() {
            require_bool_extrema_opset(self.opset)
                .map_err(|reason| not_implemented(format!("{op}: {reason}")))?;
            true
        } else if matches!(self.op, ReduceOp::Sum | ReduceOp::Max | ReduceOp::Min)
            && matches!(x.dtype, DataType::Int32 | DataType::Int64)
        {
            true
        } else if cudnn_op.is_some() {
            matches!(
                x.dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            )
        } else if self.op.ext_tags().is_some() {
            matches!(
                x.dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            )
        } else {
            x.dtype == DataType::Float32
        };
        if !supported_dtype {
            return Err(not_implemented(format!(
                "{op} with input dtype {:?} (sum/max/min support i32/i64/f32; max/min also \
                 support BOOL from opset {BOOL_EXTREMA_OPSET}; sum/mean and extended \
                 reductions support f32/f16/bf16)",
                x.dtype
            )));
        }
        if outputs[0].dtype != x.dtype {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: output dtype {:?} must equal input dtype {:?}",
                outputs[0].dtype, x.dtype
            )));
        }
        if !x.is_contiguous() || !outputs[0].is_contiguous() {
            return Err(not_implemented(format!(
                "{op} with a non-contiguous (strided) input/output; materialise it first"
            )));
        }
        let rank = x.shape.len();

        let capturing = self.runtime.is_capturing()?;
        let candidate = self
            .prepared_execution
            .lock()
            .map_err(|_| {
                EpError::KernelFailed(
                    "cuda_ep ReduceSum: prepared-execution lock was poisoned".into(),
                )
            })?
            .take();
        let prepared = match candidate {
            Some(candidate) if Self::prepared_matches_inputs(&candidate, inputs, capturing) => {
                candidate
            }
            _ => self.prepare_execution(inputs, capturing)?,
        };
        let axes_raw = prepared.axes_raw.clone();
        let reduce = prepared.reduce.clone();
        let expected_shape = reduced_output_shape(x.shape, &reduce, self.keepdims);

        if outputs[0].shape != expected_shape.as_slice() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep {op}: output shape {:?} does not match the reduced shape {:?} \
                 (axes {:?}, keepdims {})",
                outputs[0].shape, expected_shape, axes_raw, self.keepdims
            )));
        }

        if prepared.geometry.input_count == 0 || prepared.geometry.out_count == 0 {
            if capturing {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep {op}: an empty reduction cannot replace the successful warmed \
                     signature during CUDA graph capture. HOW: abort capture and warm this exact \
                     empty signature outside capture."
                )));
            }
            self.publish_capture_unsupported()?;
            if let Some(identity) = bool_identity.filter(|_| prepared.geometry.out_count != 0) {
                self.runtime.bind()?;
                let dst = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
                // SAFETY: BOOL uses one byte per element and output shape,
                // dtype and contiguous layout were validated above.
                unsafe {
                    cudarc::driver::result::memset_d8_async(
                        dst,
                        identity,
                        prepared.geometry.out_count,
                        self.runtime.stream_ptr(),
                    )
                }
                .map_err(|error| driver_err(&format!("fill empty {op} BOOL groups"), error))?;
                self.runtime.synchronize()?;
            }
            return Ok(());
        }

        if (!reduce.iter().any(|&axis| axis) || rank == 0) && self.op.ext_tags().is_none() {
            if capturing {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep {op}: an identity reduction cannot replace the successful warmed \
                     signature during CUDA graph capture. HOW: abort capture and run this \
                     signature eagerly."
                )));
            }
            let src = cuptr(x.data_ptr::<u8>() as *const c_void);
            let dst = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
            if src != dst {
                // SAFETY: identity reduction has equal input/output storage size.
                unsafe { self.runtime.dtod(src, dst, x.byte_size()) }?;
            }
            self.publish_capture_unsupported()?;
            return Ok(());
        }

        // f32 sum/mean routing: cuDNN vs the typed NVRTC block reduction.
        //
        // The NVRTC block reduction assigns **one block per output element** and
        // does a cooperative f32 tree-reduce over that element's group. It beats
        // cuDNN's generic `cudnnReduceTensor` whenever the work is
        // well-parallelised — either there are enough output elements to fill
        // the SMs, or the per-output reduction group is small enough that one
        // block sweep finishes cheaply. cuDNN only wins the pathological
        // "few outputs, huge group" regime (e.g. a global reduce-all over a
        // large tensor), where a single block would serialise the whole
        // reduction; there we keep cuDNN's multi-block reduce.
        //
        // On the qwen3.5-0.8b-hybrid decode the gated-delta q/k L2-norm SumSq is
        // an f32 `ReduceSum` over `d_k` (16 outputs × 128 elements, 36×/step) and
        // is the single **largest** decode op (~11-13% of forward op time,
        // Deckard `.squad/decisions/inbox/deckard-fair-hybrid-gap.md`). cuDNN's
        // generic reduce carries per-launch overhead that dominates at that tiny
        // decode shape; the block reduction runs it as one capture-safe kernel.
        // Routing f32 here is the exact fp32 analogue of the f16/bf16 routing
        // that already falls through below (#1486), and the choice is a general
        // parallelism property (SM count + group size), never a per-model shape.
        //
        // f16/bf16 never enter this branch: `cudnnReduceTensor` rejects a half
        // `reduceTensorCompType` and forces `CUDNN_DATA_FLOAT`, which cuDNN
        // implements as an fp16→fp32 `op_tensor` cast, an fp32 ReduceSum, and an
        // fp32→fp16 cast — a three-kernel round-trip through a full-size fp32
        // temporary — while bf16 cannot be reduced by cuDNN at all
        // (`CUDNN_STATUS_NOT_SUPPORTED`, cuDNN 9.10/9.20). Both take the single
        // fused fp16/bf16-IO f32-accumulation block reduction below instead.
        //
        // The checked prepared geometry mirrors `build_plan`'s
        // `base.len()`/`delta.len()` (product of kept / reduced dims); the
        // identity (no-axis) case already returned above.
        if prepared.route == ReductionCaptureRoute::Cudnn {
            let cudnn_op = cudnn_op.expect("cuDNN route has a reduction operation");
            let signature = self.capture_signature(
                x,
                &outputs[0],
                &reduce,
                axes_raw.as_deref().unwrap_or(&[]),
                ReductionCaptureRoute::Cudnn,
            );
            let captured = prepared
                .capture_snapshot
                .clone()
                .map(|ready| Self::validate_captured_snapshot(ready, &signature))
                .transpose()?;
            if let Some(captured) = &captured {
                self.validate_captured_resources(captured, &[])?;
            }
            let (input_spec, output_spec) =
                cudnn_reduce_specs(self.op.name(), x.dtype, x.shape, &reduce)?;
            let x_ptr = cuptr(x.data_ptr::<u8>() as *const c_void);
            let y_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
            let plan = captured
                .as_ref()
                .and_then(|ready| ready.cudnn.clone())
                .or(prepared.cudnn.clone())
                .ok_or_else(|| {
                    EpError::KernelFailed(
                        "cuda_ep ReduceSum: cuDNN route has no staged descriptor/workspace plan"
                            .into(),
                    )
                })?;
            let cache = plan.lock().map_err(|_| {
                EpError::KernelFailed("cuda_ep ReduceSum: cuDNN plan lock was poisoned".into())
            })?;
            self.runtime.cudnn().with_handle(|handle| {
                handle.reduce_with_workspace(
                    &cache,
                    &input_spec,
                    &output_spec,
                    cudnn_op,
                    CudnnBufferPair {
                        input: x_ptr,
                        output: y_ptr,
                        input_numel: prepared.geometry.input_count,
                        output_numel: prepared.geometry.out_count,
                    },
                    workspace,
                )
            })?;
            drop(cache);
            // During capture a host sync is illegal and is exactly what shreds
            // the graph; in eager mode keep the EP-wide sync contract. With the
            // per-call device allocation now cached away, gating the sync makes
            // the float reduce fold into the captured segment.
            if !capturing {
                self.runtime.synchronize()?;
                self.runtime
                    .staged_warm_cache_mutation("Reduce cuDNN execution")?;
                self.publish_capture_ready(signature, Vec::new(), Some(plan))?;
            }
            return Ok(());
        }

        let out_count = prepared.geometry.out_count;
        let reduce_count = prepared.geometry.reduce_count;

        // NVRTC block-reduction path (Int64 DATA reduce; f16 and bf16 sum/mean,
        // which take the single-kernel fused fp16/bf16-IO f32-accumulation path
        // here rather than cuDNN's fp32 round-trip; every extended op —
        // `ReduceSumSquare`/L1/L2/Prod/LogSum(Exp) — routed by `ext_tags`; and
        // f32 when cuDNN is absent).
        // All of these use the i64 base/delta offset tables, so they share one
        // capture-eligible metadata cache: a shape-stable decode reduce reuses
        // the cached device tables with no per-call `alloc`/`htod`/`free`, gates
        // its trailing `synchronize()` on `!capturing` (in `launch`), and marks
        // the call capture-safe so the segmenter folds it into the replayed
        // graph. A signature change mid-capture is rejected by `prepare` rather
        // than reallocating device memory inside the capture.
        let axes = axes_raw.as_deref().unwrap_or(&[]);
        let signature =
            self.capture_signature(x, &outputs[0], &reduce, axes, ReductionCaptureRoute::Nvrtc);
        let captured = prepared
            .capture_snapshot
            .clone()
            .map(|ready| Self::validate_captured_snapshot(ready, &signature))
            .transpose()?;
        let float = matches!(
            x.dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        );
        let affine = float.then(|| affine_reduction(x.shape, &reduce)).flatten();
        let (base_buf, delta_buf, expected_axes, resources, tables) = match affine {
            // A single contiguous reduced run needs no offset tables, so a new
            // signature (e.g. another prompt length) costs no host build,
            // allocation or upload.
            Some(_) => (0, 0, 0, Vec::new(), None),
            None => {
                let mut metadata = self.reduce_metadata.lock().map_err(|_| {
                    EpError::KernelFailed(
                        "cuda_ep ReduceSum: metadata cache lock was poisoned".into(),
                    )
                })?;
                let prepared = metadata.prepare(
                    op,
                    x.shape,
                    &reduce,
                    self.keepdims,
                    axes,
                    &prepared.geometry,
                )?;
                drop(metadata);
                let (base_buf, delta_buf, expected_axes) = prepared.pointers();
                let resources = prepared.resources();
                (
                    base_buf,
                    delta_buf,
                    expected_axes,
                    resources,
                    Some(prepared),
                )
            }
        };
        if let Some(captured) = &captured {
            self.validate_captured_resources(captured, &resources)?;
        }
        // Integer and BOOL routes check that runtime axes still match the
        // warmed device offsets before replay consumes them.
        if capturing
            && matches!(x.dtype, DataType::Int32 | DataType::Int64 | DataType::Bool)
            && let Some(axes) = inputs.get(1).filter(|axes| !axes.is_absent())
        {
            self.validate_captured_axes(axes, expected_axes)?;
        }
        self.launch(
            x,
            outputs,
            ReduceAddressing {
                base: base_buf,
                delta: delta_buf,
                affine,
            },
            out_count,
            reduce_count,
            capturing,
        )?;
        if !capturing {
            // An affine warm releases the previous signature's tables; graphs
            // that recorded them keep their own resource references.
            let mut metadata = self.reduce_metadata.lock().map_err(|_| {
                EpError::KernelFailed("cuda_ep ReduceSum: metadata cache lock was poisoned".into())
            })?;
            match tables {
                Some(tables) => metadata.commit(tables),
                None => metadata.current = None,
            }
            drop(metadata);
            self.publish_capture_ready(signature, resources, None)?;
        }
        Ok(())
    }

    fn validate_captured_axes(&self, actual: &TensorView, expected: CUdeviceptr) -> Result<()> {
        let count = i32::try_from(actual.numel()).map_err(|_| {
            EpError::KernelFailed("cuda_ep ReduceSum: axes count exceeds i32".into())
        })?;
        let actual = cuptr(actual.data_ptr::<u8>() as *const c_void);
        let capture_error = self.runtime.capture_error_ptr();
        let func =
            self.runtime
                .nvrtc_function(REDUCE_MODULE, REDUCE_SRC, REDUCE_VALIDATE_AXES_ENTRY)?;
        let mut builder = self.runtime.stream().launch_builder(&func);
        builder
            .arg(&actual)
            .arg(&expected)
            .arg(&count)
            .arg(&capture_error);
        // SAFETY: both axis buffers contain `count` i64 values, and the error
        // pointer names the runtime-owned four-byte latch.
        unsafe {
            builder.launch(cudarc::driver::LaunchConfig {
                grid_dim: ((count as u32).div_ceil(REDUCE_BLOCK).max(1), 1, 1),
                block_dim: (REDUCE_BLOCK, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch validate_reduce_axes_i64", error))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch(
        &self,
        x: &TensorView,
        outputs: &mut [TensorMut],
        addressing: ReduceAddressing,
        out_count: usize,
        reduce_count: usize,
        capturing: bool,
    ) -> Result<()> {
        let op = self.op.name();
        let ReduceAddressing {
            base: base_buf,
            delta: delta_buf,
            affine,
        } = addressing;
        // Null tables select the kernels' affine addressing; `inner`/`span`
        // are unused when tables are bound.
        let (inner, span) = affine.unwrap_or((0, 0));

        let out_i = i32::try_from(out_count).map_err(|_| {
            EpError::KernelFailed(format!("cuda_ep {op}: {out_count} outputs exceed i32"))
        })?;
        let red_i = i32::try_from(reduce_count).map_err(|_| {
            EpError::KernelFailed(format!(
                "cuda_ep {op}: reduction group {reduce_count} exceeds i32"
            ))
        })?;
        let grid = u32::try_from(out_count).map_err(|_| {
            EpError::KernelFailed(format!("cuda_ep {op}: {out_count} blocks exceed u32"))
        })?;
        let (op_tag, is_mean) = self.op.kernel_tags();
        let ext_tags = self.op.ext_tags();
        let is_logsumexp = self.op == ReduceOp::LogSumExp;

        let x_ptr = cuptr(x.data_ptr::<u8>() as *const c_void);
        let y_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        let capture_error = if capturing {
            self.runtime.capture_error_ptr()
        } else {
            0
        };

        let entry = if x.dtype == DataType::Int64 {
            REDUCE_I64_ENTRY
        } else if x.dtype == DataType::Int32 {
            REDUCE_I32_ENTRY
        } else if x.dtype == DataType::Bool {
            REDUCE_BOOL_ENTRY
        } else if is_logsumexp {
            match x.dtype {
                DataType::Float32 => REDUCE_LOGSUMEXP_F32_ENTRY,
                DataType::Float16 => REDUCE_LOGSUMEXP_F16_ENTRY,
                DataType::BFloat16 => REDUCE_LOGSUMEXP_BF16_ENTRY,
                _ => unreachable!("validated extended-reduce dtype {:?}", x.dtype),
            }
        } else if ext_tags.is_some() {
            match x.dtype {
                DataType::Float32 => REDUCE_EXT_F32_ENTRY,
                DataType::Float16 => REDUCE_EXT_F16_ENTRY,
                DataType::BFloat16 => REDUCE_EXT_BF16_ENTRY,
                _ => unreachable!("validated extended-reduce dtype {:?}", x.dtype),
            }
        } else {
            match x.dtype {
                DataType::Float16 => REDUCE_F16_ENTRY,
                DataType::BFloat16 => REDUCE_BF16_ENTRY,
                _ => REDUCE_ENTRY,
            }
        };
        let func = self
            .runtime
            .nvrtc_function(REDUCE_MODULE, REDUCE_SRC, entry)?;
        let bytes_per_thread = match x.dtype {
            DataType::Int32 | DataType::Int64 | DataType::Bool => x.dtype.byte_size() as u32,
            _ => std::mem::size_of::<f32>() as u32,
        };
        let cfg =
            self.runtime
                .reduction_launch_config(&func, grid, REDUCE_BLOCK, bytes_per_thread)?;
        let (pre, combine, post) = ext_tags.unwrap_or((0, 0, 0));
        // Groups of at most 32 elements run one thread per output through the
        // block kernel's exact pairing tree (see `reduce_small`); one block per
        // output would leave all but `reduce_count` of its lanes idle.
        let small_width = reduce_count.next_power_of_two();
        if !is_logsumexp
            && matches!(
                x.dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            )
            && small_width <= 32
            && small_width <= cfg.block_dim.0 as usize
        {
            let entry = match x.dtype {
                DataType::Float16 => REDUCE_SMALL_F16_ENTRY,
                DataType::BFloat16 => REDUCE_SMALL_BF16_ENTRY,
                _ => REDUCE_SMALL_F32_ENTRY,
            };
            let func = self
                .runtime
                .nvrtc_function(REDUCE_MODULE, REDUCE_SRC, entry)?;
            let kind = if ext_tags.is_some() {
                if combine == 1 { 3 } else { 0 }
            } else {
                op_tag
            };
            let width = small_width as i32;
            let mean = if ext_tags.is_some() { 0 } else { is_mean };
            let stream = self.runtime.stream();
            let mut builder = stream.launch_builder(&func);
            builder
                .arg(&x_ptr)
                .arg(&y_ptr)
                .arg(&base_buf)
                .arg(&delta_buf)
                .arg(&inner)
                .arg(&span)
                .arg(&out_i)
                .arg(&red_i)
                .arg(&width)
                .arg(&kind)
                .arg(&pre)
                .arg(&post)
                .arg(&mean)
                .arg(&capture_error);
            // SAFETY: the small-group entry takes exactly these arguments; bound
            // tables cover `out_count` and `reduce_count` entries, and affine
            // addressing stays inside the validated contiguous input.
            unsafe {
                builder.launch(cudarc::driver::LaunchConfig {
                    grid_dim: (grid.div_ceil(REDUCE_BLOCK), 1, 1),
                    block_dim: (REDUCE_BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|e| driver_err(&format!("launch {entry}"), e))?;
            return if capturing {
                Ok(())
            } else {
                self.runtime.synchronize()
            };
        }
        let stream = self.runtime.stream();
        let mut builder = stream.launch_builder(&func);
        builder
            .arg(&x_ptr)
            .arg(&y_ptr)
            .arg(&base_buf)
            .arg(&delta_buf);
        let integral = matches!(x.dtype, DataType::Int32 | DataType::Int64 | DataType::Bool);
        if !integral {
            builder.arg(&inner).arg(&span);
        }
        builder.arg(&out_i).arg(&red_i);
        if integral {
            builder.arg(&op_tag).arg(&capture_error);
        } else if is_logsumexp {
            // Dedicated two-pass kernel (max, then exp-sum); no pre/combine/post.
            builder.arg(&capture_error);
        } else if ext_tags.is_some() {
            builder
                .arg(&pre)
                .arg(&combine)
                .arg(&post)
                .arg(&capture_error);
        } else {
            builder.arg(&op_tag).arg(&is_mean).arg(&capture_error);
        }
        // SAFETY: `func` is the compiled reduce entry; the argument list/ABI
        // match its signature; `x_ptr`/`y_ptr` and the base/delta buffers are
        // live device allocations sized as validated above.
        unsafe { builder.launch(cfg) }.map_err(|e| driver_err(&format!("launch {entry}"), e))?;
        if capturing {
            Ok(())
        } else {
            self.runtime.synchronize()
        }
    }
}

impl Kernel for ReduceKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
    ) -> Result<nxrt_ep_api::WorkspacePreparation> {
        self.workspace_requirement_from_metadata(inputs, self.runtime.is_capturing()?)
            .map(nxrt_ep_api::WorkspacePreparation::Ready)
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        _output_views: &[TensorMut],
        _metadata: &[TensorMetadata<'_>],
        _outputs: &[nxrt_ep_api::OutputMetadata<'_>],
        _cached: Option<nxrt_ep_api::WorkspacePreparation>,
    ) -> Result<nxrt_ep_api::WorkspaceExecutionPreparation> {
        let capturing = self.runtime.is_capturing()?;
        let prepared = self.prepare_execution(inputs, capturing)?;
        let requirement = prepared.workspace;
        *self.prepared_execution.lock().map_err(|_| {
            EpError::KernelFailed("cuda_ep ReduceSum: prepared-execution lock was poisoned".into())
        })? = Some(prepared);
        Ok(nxrt_ep_api::WorkspaceExecutionPreparation::Ready(
            requirement,
        ))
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

    fn supports_strided_input(&self, _idx: usize) -> bool {
        false
    }

    fn device_graph_resources(&self) -> Vec<DeviceGraphResource> {
        self.capture_ready
            .lock()
            .ok()
            .and_then(|ready| ready.as_ref().map(|ready| ready.resources.clone()))
            .unwrap_or_default()
    }

    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        match self.capture_ready.lock() {
            Ok(ready) if ready.is_some() => nxrt_ep_api::CaptureSupport::Supported,
            Ok(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "requires a warmed fixed-shape ReduceSum path with warmed axes metadata and prepared persistent cuDNN workspace",
            ),
            Err(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "reduction capture readiness is unavailable because its state lock was poisoned",
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The affine map reproduces the offset tables exactly for every axis
    /// subset it accepts, and declines only reduced runs split by a kept
    /// non-unit dimension.
    #[test]
    fn affine_reduction_matches_offset_tables_for_every_accepted_axis_set() {
        for shape in [
            vec![3usize, 4, 5],
            vec![2, 1, 3, 4],
            vec![1, 512, 4, 7],
            vec![5],
            vec![2, 3, 1, 2, 3],
        ] {
            let rank = shape.len();
            for mask in 0..1u32 << rank {
                let reduce: Vec<bool> = (0..rank).map(|axis| mask >> axis & 1 == 1).collect();
                let geometry = ReductionGeometry::checked("ReduceSum", &shape, &reduce).unwrap();
                let plan = build_plan("ReduceSum", &shape, &reduce, true, &geometry).unwrap();
                let kept: Vec<bool> = shape
                    .iter()
                    .zip(&reduce)
                    .filter(|&(&size, _)| size != 1)
                    .map(|(_, &reduced)| reduced)
                    .collect();
                let first = kept.iter().position(|&r| r);
                let last = kept.iter().rposition(|&r| r);
                let split =
                    matches!((first, last), (Some(f), Some(l)) if kept[f..=l].contains(&false));
                match affine_reduction(&shape, &reduce) {
                    None => assert!(split, "{shape:?} {reduce:?} declined"),
                    Some((inner, span)) => {
                        assert!(!split, "{shape:?} {reduce:?} accepted");
                        for (o, &base) in plan.base.iter().enumerate() {
                            let o = o as i64;
                            assert_eq!(
                                base,
                                (o / inner) * span + o % inner,
                                "{shape:?} {reduce:?}"
                            );
                        }
                        for (r, &delta) in plan.delta.iter().enumerate() {
                            assert_eq!(delta, r as i64 * inner, "{shape:?} {reduce:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn reduction_metadata_payload_preserves_table_order_values_and_alignment() {
        let base = [0i64, 3];
        let delta = [0i64, 1, 2];
        let axes = [-1i64];
        let payload = ReductionMetadataPayload::new(&base, &delta, &axes).unwrap();
        assert_eq!(payload.bytes.len(), 48);
        let mut backing = [0u64; 6];
        let address = backing.as_mut_ptr() as usize;
        let views = payload
            .layout
            .bind(Some(WorkspaceView::new(
                DevicePtrMut(address as *mut c_void),
                48,
            )))
            .unwrap();
        assert_eq!(
            views.map(|view| view.ptr().0 as usize - address),
            [0, 16, 40]
        );
        for (view, expected) in
            views
                .into_iter()
                .zip([base.as_slice(), delta.as_slice(), axes.as_slice()])
        {
            let offset = view.ptr().0 as usize - address;
            let values = payload.bytes[offset..offset + view.bytes()]
                .chunks_exact(8)
                .map(|bytes| i64::from_ne_bytes(bytes.try_into().unwrap()))
                .collect::<Vec<_>>();
            assert_eq!(values, expected);
        }
    }

    #[test]
    fn reduction_metadata_empty_slots_have_initialized_in_owner_sentinels() {
        let payload = ReductionMetadataPayload::new(&[], &[0], &[]).unwrap();
        assert_eq!(payload.bytes, vec![0; 24]);
        let mut backing = [0u64; 3];
        let pointer = DevicePtrMut(backing.as_mut_ptr().cast());
        let views = payload
            .layout
            .bind(Some(WorkspaceView::new(pointer, 24)))
            .unwrap();
        assert_eq!(views.map(|view| view.bytes()), [8, 8, 8]);
        assert_eq!(
            views.map(|view| view.ptr().0 as usize - pointer.0 as usize),
            [0, 8, 16]
        );
        for offered in [
            None,
            Some(WorkspaceView::new(pointer, 23)),
            Some(WorkspaceView::new(
                DevicePtrMut(pointer.0.cast::<u8>().wrapping_add(1).cast()),
                24,
            )),
        ] {
            assert!(
                payload
                    .layout
                    .bind(offered)
                    .unwrap_err()
                    .to_string()
                    .contains("prepare and pass")
            );
        }
    }

    #[test]
    fn reduction_metadata_layout_rejects_overflow_before_encoding() {
        for (index, label) in ["base", "delta", "axes"].into_iter().enumerate() {
            let mut counts = [0; 3];
            counts[index] = usize::MAX;
            let message = ReductionMetadataPayload::layout_for(counts)
                .unwrap_err()
                .to_string();
            assert!(
                message.contains(label)
                    && message.contains("exceeds addressable")
                    && message.contains("reduce the tensor"),
                "{message}"
            );
        }
        let message = ReductionMetadataPayload::layout_for([isize::MAX as usize / 8, 1, 0])
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("workspace region") && message.contains("addressable"),
            "{message}"
        );
    }

    #[test]
    fn entry_point_present_in_source() {
        // The base sum/mean/max/min entries are macro-generated per dtype
        // (used for bf16, which cuDNN cannot reduce, and for f16/f32 when cuDNN
        // is absent), so assert the instantiations rather than the expanded
        // symbol names.
        for definition in [
            "DEFINE_REDUCE_BASE(float, f32)",
            "DEFINE_REDUCE_BASE(__half, f16)",
            "DEFINE_REDUCE_BASE(__nv_bfloat16, bf16)",
        ] {
            assert!(
                REDUCE_SRC.contains(definition),
                "missing NVRTC definition {definition}"
            );
        }
    }

    #[test]
    fn strides_are_row_major() {
        assert_eq!(
            contiguous_strides_usize("ReduceSum", &[2, 3, 4]).unwrap(),
            vec![12, 4, 1]
        );
    }

    #[test]
    fn plan_reduce_last_axis_keepdims() {
        // [2,3] reduce axis 1, keepdims → out [2,1]; 2 groups of 3.
        let reduce = [false, true];
        let geometry = ReductionGeometry::checked("ReduceSum", &[2, 3], &reduce).unwrap();
        let plan = build_plan("ReduceSum", &[2, 3], &reduce, true, &geometry).unwrap();
        assert_eq!(plan.out_shape, vec![2, 1]);
        assert_eq!(plan.base, vec![0, 3]); // row starts
        assert_eq!(plan.delta, vec![0, 1, 2]); // within-row offsets
    }

    #[test]
    fn plan_reduce_axis0_no_keepdims() {
        // [2,3] reduce axis 0, keepdims=false → out [3]; 3 groups of 2.
        let reduce = [true, false];
        let geometry = ReductionGeometry::checked("ReduceSum", &[2, 3], &reduce).unwrap();
        let plan = build_plan("ReduceSum", &[2, 3], &reduce, false, &geometry).unwrap();
        assert_eq!(plan.out_shape, vec![3]);
        assert_eq!(plan.base, vec![0, 1, 2]); // column starts
        assert_eq!(plan.delta, vec![0, 3]); // stride down the column
    }

    #[test]
    fn plan_reduce_all_axes() {
        let reduce = [true, true];
        let geometry = ReductionGeometry::checked("ReduceSum", &[2, 3], &reduce).unwrap();
        let plan = build_plan("ReduceSum", &[2, 3], &reduce, true, &geometry).unwrap();
        assert_eq!(plan.out_shape, vec![1, 1]);
        assert_eq!(plan.base, vec![0]);
        assert_eq!(plan.delta, vec![0, 1, 2, 3, 4, 5]);
    }

    #[test]
    fn reduction_geometry_rejects_input_product_overflow_without_allocating() {
        let shape = [usize::MAX, 2];
        let reduce = [false, true];
        let error = ReductionGeometry::checked("ReduceMean", &shape, &reduce).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("cuda_ep ReduceMean"), "{message}");
        assert!(message.contains(&format!("{shape:?}")), "{message}");
        assert!(message.contains("axis 1"), "{message}");
        assert!(message.contains("shape-product overflow"), "{message}");
        assert!(message.contains("input elements"), "{message}");
        assert!(
            message.contains("workspace planning/admission"),
            "{message}"
        );
    }

    #[test]
    fn reduction_geometry_rejects_reduction_extent_overflow_without_allocating() {
        let shape = [usize::MAX, 2];
        let reduce = [true, true];
        let error = ReductionGeometry::checked("ReduceSum", &shape, &reduce).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("cuda_ep ReduceSum"), "{message}");
        assert!(message.contains(&format!("{shape:?}")), "{message}");
        assert!(message.contains("axis 1"), "{message}");
        assert!(
            message.contains("elements per reduction group"),
            "{message}"
        );
        assert!(
            message.contains("workspace planning/admission"),
            "{message}"
        );
    }

    #[test]
    fn reduction_geometry_rejects_output_extent_overflow_without_allocating() {
        let shape = [usize::MAX, 2];
        let reduce = [false, false];
        let error = ReductionGeometry::checked("ReduceMax", &shape, &reduce).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("cuda_ep ReduceMax"), "{message}");
        assert!(message.contains(&format!("{shape:?}")), "{message}");
        assert!(message.contains("axis 1"), "{message}");
        assert!(
            message.contains("output elements from kept axes"),
            "{message}"
        );
        assert!(
            message.contains("workspace planning/admission"),
            "{message}"
        );
    }

    #[test]
    fn reduction_geometry_boundary_and_zero_dimension_are_stable() {
        let boundary_shape = [usize::MAX, 1];
        let boundary_reduce = [false, true];
        let boundary =
            ReductionGeometry::checked("ReduceSum", &boundary_shape, &boundary_reduce).unwrap();
        assert_eq!(boundary.input_count, usize::MAX);
        assert_eq!(boundary.out_count, usize::MAX);
        assert_eq!(boundary.reduce_count, 1);

        let zero_shape = [usize::MAX, 2, 0];
        let zero_reduce = [true, true, true];
        let zero = ReductionGeometry::checked("ReduceSum", &zero_shape, &zero_reduce).unwrap();
        assert_eq!(zero.input_count, 0);
        assert_eq!(zero.out_count, 1);
        assert_eq!(zero.reduce_count, 0);
    }

    #[test]
    fn reduction_route_geometry_boundaries_match_the_documented_heuristic() {
        let below_sm_large_group =
            ReductionGeometry::checked("ReduceSum", &[127, 257], &[false, true]).unwrap();
        assert!(!block_reduction_parallel(&below_sm_large_group, 128));

        let fills_sms =
            ReductionGeometry::checked("ReduceSum", &[128, 257], &[false, true]).unwrap();
        assert!(block_reduction_parallel(&fills_sms, 128));

        let small_group =
            ReductionGeometry::checked("ReduceSum", &[127, 256], &[false, true]).unwrap();
        assert!(block_reduction_parallel(&small_group, 128));
    }

    #[test]
    fn resolve_mask_negative_axis_and_empty_noop() {
        let m = resolve_reduce_mask("ReduceSum", &Some(vec![-1]), 3, false).unwrap();
        assert_eq!(m, vec![false, false, true]);
        // Explicitly-empty axes with noop → reduce nothing (identity).
        let m = resolve_reduce_mask("ReduceSum", &Some(vec![]), 3, true).unwrap();
        assert_eq!(m, vec![false, false, false]);
        // Explicitly-empty axes without noop → reduce all.
        let m = resolve_reduce_mask("ReduceSum", &Some(vec![]), 3, false).unwrap();
        assert_eq!(m, vec![true, true, true]);
        // No axes given → reduce all.
        let m = resolve_reduce_mask("ReduceSum", &None, 2, false).unwrap();
        assert_eq!(m, vec![true, true]);
    }

    #[test]
    fn resolve_mask_rejects_out_of_range_axis() {
        let e = resolve_reduce_mask("ReduceMax", &Some(vec![5]), 2, false).unwrap_err();
        let msg = format!("{e}");
        assert!(msg.contains("out of range"), "{msg}");
        assert!(msg.contains("axis 5"), "{msg}");
    }

    #[test]
    fn kernel_tags_map_ops() {
        assert_eq!(ReduceOp::Sum.kernel_tags(), (0, 0));
        assert_eq!(ReduceOp::Mean.kernel_tags(), (0, 1));
        assert_eq!(ReduceOp::Max.kernel_tags(), (1, 0));
        assert_eq!(ReduceOp::Min.kernel_tags(), (2, 0));
    }

    #[test]
    fn ext_tags_map_extended_ops_and_entry_present() {
        for definition in [
            "DEFINE_REDUCE_EXT(float, f32)",
            "DEFINE_REDUCE_EXT(__half, f16)",
            "DEFINE_REDUCE_EXT(__nv_bfloat16, bf16)",
        ] {
            assert!(
                REDUCE_SRC.contains(definition),
                "missing NVRTC definition {definition}"
            );
        }
        // Base reductions do not route through the extended kernel.
        for op in [ReduceOp::Sum, ReduceOp::Mean, ReduceOp::Max, ReduceOp::Min] {
            assert_eq!(op.ext_tags(), None);
        }
        // (pre, combine, post): pre 0 id/1 abs/2 square/3 exp; combine 0 add/1 mul;
        // post 0 none/1 sqrt/2 ln.
        assert_eq!(ReduceOp::Prod.ext_tags(), Some((0, 1, 0)));
        assert_eq!(ReduceOp::SumSquare.ext_tags(), Some((2, 0, 0)));
        assert_eq!(ReduceOp::L1.ext_tags(), Some((1, 0, 0)));
        assert_eq!(ReduceOp::L2.ext_tags(), Some((2, 0, 1)));
        assert_eq!(ReduceOp::LogSum.ext_tags(), Some((0, 0, 2)));
        // LogSumExp keeps a Some(..) tag only to route past cudnn/identity; its
        // actual math lives in the dedicated typed two-pass LogSumExp kernel.
        assert_eq!(ReduceOp::LogSumExp.ext_tags(), Some((3, 0, 2)));
        for op in [
            ReduceOp::Prod,
            ReduceOp::SumSquare,
            ReduceOp::L1,
            ReduceOp::L2,
            ReduceOp::LogSum,
            ReduceOp::LogSumExp,
        ] {
            assert_eq!(op.cudnn_op(), None);
        }
    }

    #[test]
    fn cudnn_op_mapping_only_ports_sum_and_mean() {
        assert_eq!(ReduceOp::Sum.cudnn_op(), Some(CudnnReduceOp::Add));
        assert_eq!(ReduceOp::Mean.cudnn_op(), Some(CudnnReduceOp::Average));
        assert_eq!(ReduceOp::Max.cudnn_op(), None);
        assert_eq!(ReduceOp::Min.cudnn_op(), None);
    }

    #[test]
    fn cudnn_specs_keep_reduced_axes_as_size_one() {
        let (input, output) = cudnn_reduce_specs(
            "ReduceSum",
            DataType::BFloat16,
            &[2, 3, 4],
            &[true, false, true],
        )
        .unwrap();
        assert_eq!(input.dims(), &[1, 2, 3, 4]);
        assert_eq!(input.strides(), &[24, 12, 4, 1]);
        assert_eq!(output.dims(), &[1, 1, 3, 1]);
        assert_eq!(output.strides(), &[3, 3, 1, 1]);
    }

    #[test]
    fn cudnn_stride_overflow_is_an_error_not_a_debug_only_panic() {
        let shape = [usize::MAX, 2];
        let error =
            cudnn_reduce_specs("ReduceSum", DataType::Float32, &shape, &[false, true]).unwrap_err();
        let message = error.to_string();
        assert!(message.contains("cuda_ep ReduceSum"), "{message}");
        assert!(message.contains(&format!("{shape:?}")), "{message}");
        assert!(message.contains("axis 0"), "{message}");
        assert!(message.contains("stride-product overflow"), "{message}");
    }
}

#[cfg(test)]
mod small_group_parity {
    use cudarc::driver::PushKernelArg;

    use super::*;

    /// The thread-per-output small-group kernel reproduces the block
    /// kernels' pairing tree bit for bit for every group size it serves,
    /// every base and extended operator, every float dtype, and special
    /// values (NaN, infinities, signed zeros, subnormals).
    #[test]
    fn small_group_kernel_matches_block_reduction_bitwise() {
        let Some((_provider, runtime)) = crate::test_support::maybe_native_runtime() else {
            eprintln!("skipping small-group reduce parity test: CUDA runtime unavailable");
            return;
        };
        let mut state = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let specials = [
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
            -0.0,
            0.0,
            1.0e-40,
            -3.0e38,
        ];
        let out_count = 257usize;
        // (block entry suffix, op/pre, combine/is_mean, post, small kind)
        let base_ops = [(0, 0, 0), (0, 1, 0), (1, 0, 1), (2, 0, 2)];
        let ext_ops = [
            (0, 1, 0),
            (2, 0, 0),
            (1, 0, 0),
            (2, 0, 1),
            (0, 0, 2),
            (3, 0, 2),
        ];
        let alloc = |bytes: &[u8]| {
            let ptr = runtime.alloc_raw(bytes.len().max(8)).unwrap();
            // SAFETY: the fresh allocation covers `bytes`.
            unsafe { runtime.htod(bytes, ptr).unwrap() };
            ptr
        };
        for (suffix, elem) in [("f32", 4usize), ("f16", 2), ("bf16", 2)] {
            for reduce_count in 1..=32usize {
                let values: Vec<f32> = (0..out_count * reduce_count)
                    .map(|i| {
                        if i % 23 == 7 {
                            specials[(next() % specials.len() as u64) as usize]
                        } else {
                            (next() % 40_001) as f32 / 1024.0 - 19.5
                        }
                    })
                    .collect();
                let bytes: Vec<u8> = match suffix {
                    "f32" => values.iter().flat_map(|v| v.to_ne_bytes()).collect(),
                    "f16" => values
                        .iter()
                        .flat_map(|&v| half::f16::from_f32(v).to_bits().to_ne_bytes())
                        .collect(),
                    _ => values
                        .iter()
                        .flat_map(|&v| half::bf16::from_f32(v).to_bits().to_ne_bytes())
                        .collect(),
                };
                // Middle-axis layout [R, out]: group r of output o sits at
                // r * out + o, both as tables and as the affine map.
                let base: Vec<i64> = (0..out_count as i64).collect();
                let delta: Vec<i64> = (0..reduce_count as i64)
                    .map(|r| r * out_count as i64)
                    .collect();
                let as_bytes =
                    |v: &[i64]| v.iter().flat_map(|x| x.to_ne_bytes()).collect::<Vec<u8>>();
                let (x, base_buf, delta_buf) = (
                    alloc(&bytes),
                    alloc(&as_bytes(&base)),
                    alloc(&as_bytes(&delta)),
                );
                let y = runtime.alloc_raw(out_count * elem).unwrap();
                let (out_i, red_i, null) = (out_count as i32, reduce_count as i32, 0u64);
                let (inner, span) = (out_count as i64, (reduce_count * out_count) as i64);
                let width = reduce_count.next_power_of_two() as i32;
                let small = runtime
                    .nvrtc_function(REDUCE_MODULE, REDUCE_SRC, &format!("reduce_small_{suffix}"))
                    .unwrap();
                let read = || {
                    let mut out = vec![0u8; out_count * elem];
                    // SAFETY: the output covers `out_count` elements.
                    unsafe { runtime.dtoh(&mut out, y).unwrap() };
                    out
                };
                // Every candidate must overwrite every element: fill the output
                // with the complement of the reference before each launch.
                let poison = |reference: &Option<Vec<u8>>| {
                    if let Some(reference) = reference {
                        let inverted: Vec<u8> = reference.iter().map(|byte| !byte).collect();
                        // SAFETY: the output covers `out_count` elements.
                        unsafe { runtime.htod(&inverted, y).unwrap() };
                    }
                };
                let addressings = [(base_buf, delta_buf, 0i64, 0i64), (null, null, inner, span)];
                let cases = base_ops
                    .iter()
                    .map(|&(op, mean, kind)| (false, op, mean, 0, kind))
                    .chain(ext_ops.iter().map(|&(pre, combine, post)| {
                        (true, pre, combine, post, if combine == 1 { 3 } else { 0 })
                    }));
                for (ext, a, b, post, kind) in cases {
                    let entry = if ext {
                        format!("reduce_ext_{suffix}")
                    } else {
                        format!("reduce_{suffix}")
                    };
                    let block = runtime
                        .nvrtc_function(REDUCE_MODULE, REDUCE_SRC, &entry)
                        .unwrap();
                    let cfg = runtime
                        .reduction_launch_config(&block, out_count as u32, REDUCE_BLOCK, 4)
                        .unwrap();
                    let stream = runtime.stream();
                    let mut results = Vec::new();
                    let mut reference: Option<Vec<u8>> = None;
                    for (affine, &(base_ptr, delta_ptr, inner, span)) in
                        addressings.iter().enumerate()
                    {
                        poison(&reference);
                        let mut builder = stream.launch_builder(&block);
                        builder
                            .arg(&x)
                            .arg(&y)
                            .arg(&base_ptr)
                            .arg(&delta_ptr)
                            .arg(&inner)
                            .arg(&span)
                            .arg(&out_i)
                            .arg(&red_i)
                            .arg(&a)
                            .arg(&b);
                        if ext {
                            builder.arg(&post);
                        }
                        builder.arg(&null);
                        // SAFETY: arguments match the block entry's ABI.
                        unsafe { builder.launch(cfg) }.unwrap();
                        let output = read();
                        reference.get_or_insert_with(|| output.clone());
                        results.push((format!("block affine={affine}"), output));
                        poison(&reference);
                        let (pre, mean) = if ext { (a, 0) } else { (0, b) };
                        let mut builder = stream.launch_builder(&small);
                        builder
                            .arg(&x)
                            .arg(&y)
                            .arg(&base_ptr)
                            .arg(&delta_ptr)
                            .arg(&inner)
                            .arg(&span)
                            .arg(&out_i)
                            .arg(&red_i)
                            .arg(&width)
                            .arg(&kind)
                            .arg(&pre)
                            .arg(&post)
                            .arg(&mean)
                            .arg(&null);
                        // SAFETY: arguments match the small-group entry's ABI.
                        unsafe {
                            builder.launch(cudarc::driver::LaunchConfig {
                                grid_dim: ((out_count as u32).div_ceil(REDUCE_BLOCK), 1, 1),
                                block_dim: (REDUCE_BLOCK, 1, 1),
                                shared_mem_bytes: 0,
                            })
                        }
                        .unwrap();
                        results.push((format!("small affine={affine}"), read()));
                    }
                    let (_, expected) = &results[0];
                    for (label, actual) in &results[1..] {
                        assert_eq!(
                            actual, expected,
                            "{entry} {label} R={reduce_count} ext={ext} a={a} b={b} post={post}"
                        );
                    }
                }
                // SAFETY: every allocation above is live and unused.
                unsafe {
                    for ptr in [x, base_buf, delta_buf, y] {
                        runtime.free_raw(ptr).unwrap();
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod claim_probes {
    use std::ffi::c_void;
    use std::sync::{Arc, Mutex};

    use nxrt_ep_api::{DevicePtr, DevicePtrMut, Kernel, TensorMut, TensorView};
    use nxrt_ir::{DataType, DeviceId};

    use super::{BOOL_EXTREMA_OPSET, ReduceKernel, ReduceOp, ReductionMetadataCache};
    use crate::runtime::CudaRuntime;

    fn maybe_runtime() -> Option<crate::test_support::NativeRuntimeFixture> {
        crate::test_support::maybe_native_runtime()
    }

    fn kernel(runtime: &Arc<CudaRuntime>, op: ReduceOp) -> ReduceKernel {
        ReduceKernel {
            op,
            opset: BOOL_EXTREMA_OPSET,
            axes_attr: Some(vec![1]),
            keepdims: false,
            noop_with_empty_axes: false,
            runtime: runtime.clone(),
            reduce_metadata: Mutex::new(ReductionMetadataCache::new(runtime.clone())),
            prepared_execution: Mutex::new(None),
            capture_ready: Mutex::new(None),
        }
    }

    fn run_i32(runtime: &Arc<CudaRuntime>, op: ReduceOp, data: &[i32]) -> Vec<i32> {
        let bytes = std::mem::size_of_val(data);
        let in_dev = runtime.alloc_raw(bytes).unwrap();
        let out_dev = runtime.alloc_raw(std::mem::size_of::<i32>() * 2).unwrap();
        let as_bytes = |v: &[i32]| unsafe {
            std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v))
        };
        unsafe { runtime.htod(as_bytes(data), in_dev).unwrap() };
        let device = DeviceId::cuda(0);
        let in_shape = [2usize, 3];
        let in_strides = [3i64, 1];
        let inputs = [TensorView::new(
            DevicePtr(in_dev as usize as *const c_void),
            DataType::Int32,
            &in_shape,
            &in_strides,
            device,
        )];
        let out_shape = [2usize];
        let out_strides = [1i64];
        let mut outputs = [TensorMut::new(
            DevicePtrMut(out_dev as usize as *mut c_void),
            DataType::Int32,
            &out_shape,
            &out_strides,
            device,
        )];
        kernel(runtime, op).execute(&inputs, &mut outputs).unwrap();
        runtime.synchronize().unwrap();
        let mut out = vec![0i32; 2];
        let out_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                out.as_mut_ptr().cast::<u8>(),
                std::mem::size_of::<i32>() * 2,
            )
        };
        unsafe { runtime.dtoh(out_bytes, out_dev).unwrap() };
        unsafe {
            runtime.free_raw(in_dev).unwrap();
            runtime.free_raw(out_dev).unwrap();
        }
        out
    }

    fn run_i64(runtime: &Arc<CudaRuntime>, op: ReduceOp, data: &[i64]) -> Vec<i64> {
        let bytes = std::mem::size_of_val(data);
        let in_dev = runtime.alloc_raw(bytes).unwrap();
        let out_dev = runtime.alloc_raw(std::mem::size_of::<i64>() * 2).unwrap();
        let as_bytes = |v: &[i64]| unsafe {
            std::slice::from_raw_parts(v.as_ptr().cast::<u8>(), std::mem::size_of_val(v))
        };
        unsafe { runtime.htod(as_bytes(data), in_dev).unwrap() };
        let device = DeviceId::cuda(0);
        let in_shape = [2usize, 3];
        let in_strides = [3i64, 1];
        let inputs = [TensorView::new(
            DevicePtr(in_dev as usize as *const c_void),
            DataType::Int64,
            &in_shape,
            &in_strides,
            device,
        )];
        let out_shape = [2usize];
        let out_strides = [1i64];
        let mut outputs = [TensorMut::new(
            DevicePtrMut(out_dev as usize as *mut c_void),
            DataType::Int64,
            &out_shape,
            &out_strides,
            device,
        )];
        kernel(runtime, op).execute(&inputs, &mut outputs).unwrap();
        runtime.synchronize().unwrap();
        let mut out = vec![0i64; 2];
        let out_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                out.as_mut_ptr().cast::<u8>(),
                std::mem::size_of::<i64>() * 2,
            )
        };
        unsafe { runtime.dtoh(out_bytes, out_dev).unwrap() };
        unsafe {
            runtime.free_raw(in_dev).unwrap();
            runtime.free_raw(out_dev).unwrap();
        }
        out
    }

    #[test]
    fn i32_i64_reduce_sum_max_min_over_last_axis_on_gpu() {
        let Some((_provider, runtime)) = maybe_runtime() else {
            eprintln!("skipping i32/i64 reduce GPU probe: CUDA runtime unavailable");
            return;
        };
        let data32 = [1i32, 5, 3, 9, 2, 4];
        assert_eq!(
            run_i32(&runtime, ReduceOp::Sum, &data32),
            vec![9, 15],
            "i32 ReduceSum"
        );
        assert_eq!(
            run_i32(&runtime, ReduceOp::Max, &data32),
            vec![5, 9],
            "i32 ReduceMax"
        );
        assert_eq!(
            run_i32(&runtime, ReduceOp::Min, &data32),
            vec![1, 2],
            "i32 ReduceMin"
        );

        let data64 = [-1i64, 50, 3, 90, -2, 4];
        assert_eq!(
            run_i64(&runtime, ReduceOp::Sum, &data64),
            vec![52, 92],
            "i64 ReduceSum"
        );
        assert_eq!(
            run_i64(&runtime, ReduceOp::Max, &data64),
            vec![50, 90],
            "i64 ReduceMax"
        );
        assert_eq!(
            run_i64(&runtime, ReduceOp::Min, &data64),
            vec![-1, -2],
            "i64 ReduceMin"
        );
    }
}
