//! `com.microsoft::LinearAttention` — gated delta-rule linear attention
//! (Gated DeltaNet, as used by the Qwen3.5 / Qwen3-Next hybrid family) with a
//! per-head recurrent state matrix.
//!
//! Faithful CUDA port of the CPU EP kernel
//! (`nxrt-ep-cpu/src/kernels/linear_attention.rs`, itself a port of
//! ORT's `contrib_ops/cpu/bert/linear_attention.cc`). See the design note
//! `.squad/decisions/inbox/cohaagen-linear-attention-design.md` for the full
//! contract.
//!
//! ## Parallelization
//!
//! Column `j` of the per-head state matrix `S[d_k, d_v]` evolves independently
//! of every other column (retrieval `r[j] = Σ_i S[i,j]·k[i]`, the delta/linear
//! update and the readout `o[j] = scale·Σ_i q[i]·S[i,j]` all touch only column
//! `j`). So the op is embarrassingly parallel across `(b, h_kv, j)`; each is one
//! sequential scan over `t`. One thread owns one column, keeping the column in a
//! per-thread **f32** local array so the recurrent state stays in f32 for the
//! whole scan — reproducing ORT's `float` kernel exactly regardless of the I/O
//! dtype (`f16`/`bf16` are widened on read, narrowed on write).

use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::{
    EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    WorkspaceLayout, WorkspaceLifetime, WorkspacePreparation, WorkspaceRequirement, WorkspaceView,
};
use nxrt_ir::linear_attention::{Heads, has_trajectory};
use nxrt_ir::{DataType, Node};

use crate::error::{driver_err, not_implemented};
use crate::runtime::{CudaRuntime, cuptr};

const BLOCK: u32 = 256;

/// Threads per block of the warp-cooperative kernel.
const COOP_BLOCK: u32 = 128;

/// Warp width the warp-cooperative kernel reduces across (must match `LA_WARP`
/// in the CUDA source and divide [`BLOCK`]).
const LA_WARP: u32 = 32;

/// Largest per-thread local state column. Larger runtime head sizes use one
/// caller-owned FP32 state workspace, rather than a kernel-owned allocation.
const MAX_D_K: usize = 256;

fn ranges_overlap(a: usize, a_bytes: usize, b: usize, b_bytes: usize) -> bool {
    a_bytes != 0
        && b_bytes != 0
        && if a <= b {
            b - a < a_bytes
        } else {
            a - b < b_bytes
        }
}

/// Private markers set by `CudaLinearAttentionGatingFusion` (see `optimizer.rs`)
/// on a `LinearAttention` node whose standalone gate chains have been folded
/// into this kernel. Consumed only by the CUDA EP factory above, so a node the
/// pass never touched keeps the exact exported (unfused) arithmetic.
pub(crate) const FUSE_BETA_SIGMOID_ATTR: &str = "com.microsoft.cuda_fuse_beta_sigmoid";
pub(crate) const FUSE_DECAY_SOFTPLUS_ATTR: &str = "com.microsoft.cuda_fuse_decay_softplus";
/// Set alongside [`FUSE_DECAY_SOFTPLUS_ATTR`] when the folded decay operand is
/// the raw per-head `A_log` constant rather than a precomputed `neg_exp_A`, so
/// the kernel also folds the exported `neg_exp_A = Neg(Exp(A_log))` constant
/// chain inline (`-round_store<T>(exp(A_log))`, byte-identical to the two ops).
pub(crate) const FUSE_NEG_EXP_ATTR: &str = "com.microsoft.cuda_fuse_neg_exp";

/// Whether the warp-cooperative `linear_attention_*_coop` kernel is disabled in
/// favour of the original one-thread-per-column serial kernel. The warp-coop
/// kernel distributes each state column across a warp's registers (no
/// `sc[MAX_D_K]` local-memory spill) and reduces the d_k dot products with
/// `__shfl_xor` instead of a serial loop; it is DEFAULT-ON. Its warp reductions
/// sum the retrieval/readout dot products in tree order rather than the serial
/// kernel's left-to-right order, so fp32 results shift at the ULP level (still
/// f32 accumulation) — greedy argmax is unaffected. Set
/// `ONNX_GENAI_CUDA_DISABLE_LINATTN_WARP_COOP=1` (or `true`/`on`) to fall back to
/// the serial kernel for A/B measurement or to de-risk a future model.
fn linattn_warp_coop_disabled() -> bool {
    matches!(
        crate::bench_tuning::var("ONNX_GENAI_CUDA_DISABLE_LINATTN_WARP_COOP").as_deref(),
        Some("1") | Some("true") | Some("on")
    )
}

const SOURCE: &str = concat!(
    include_str!("exp_cr.cuh"),
    r#"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#define MAX_D_K 256
#define LA_WARP 32

__device__ __forceinline__ float to_f(float x) { return x; }
__device__ __forceinline__ float to_f(__half x) { return __half2float(x); }
__device__ __forceinline__ float to_f(__nv_bfloat16 x) { return __bfloat162float(x); }

__device__ __forceinline__ float from_f_val(float x, float*) { return x; }
__device__ __forceinline__ __half from_f_val(float x, __half*) { return __float2half_rn(x); }
__device__ __forceinline__ __nv_bfloat16 from_f_val(float x, __nv_bfloat16*) {
  return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float read_state(const void* ptr, unsigned long long i, int dtype) {
  if (!ptr) return 0.0f;
  if (dtype == 1) return ((const float*)ptr)[i];
  if (dtype == 10) return to_f(((const __half*)ptr)[i]);
  return to_f(((const __nv_bfloat16*)ptr)[i]);
}

__device__ __forceinline__ void write_state(void* ptr, unsigned long long i, float x, int dtype) {
  if (dtype == 1) ((float*)ptr)[i] = x;
  else if (dtype == 10) ((__half*)ptr)[i] = __float2half_rn(x);
  else ((__nv_bfloat16*)ptr)[i] = __float2bfloat16_rn(x);
}

// Round `x` through the storage dtype `T` and widen back to f32. Reproduces the
// per-op narrow rounding a standalone `Sigmoid`/`Softplus`/`Add`/`Mul` kernel
// applies at each fused gate's boundary, so a folded gate stays byte-identical
// for narrow (f16/bf16) I/O and is an exact no-op for f32.
template <typename T>
__device__ __forceinline__ float round_store(float x) {
  return to_f(from_f_val(x, (T*)0));
}

// Byte-exact port of the standalone `Sigmoid` op device function
// (`kernels/elementwise.rs::op_sigmoid`): the `exp` is evaluated in double, so a
// folded `beta = Sigmoid(x)` gate reproduces the unfused kernel bit-for-bit.
__device__ __forceinline__ float la_sigmoid(float x) {
  if (x >= 0.0f) return 1.0f / (1.0f + nxrt_exp_cr(-x));
  const float e = nxrt_exp_cr(x);
  return e / (1.0f + e);
}

// Byte-exact port of the standalone `Softplus` op device function
// (`kernels/pointwise.rs::op_softplus`).
__device__ __forceinline__ float la_softplus(float x) {
  return fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x)));
}

// Byte-exact port of the standalone `Exp` op device function
// (`kernels/pointwise.rs::op_exp`).
__device__ __forceinline__ float la_exp(float x) { return expf(x); }

// The per-head decay coefficient `neg_exp_A = -exp(A_log)`. When `fuse_neg_exp`
// is set the trailing decay operand holds the raw `A_log` constant instead of a
// precomputed `neg_exp_A`, so the kernel folds the exported `Neg(Exp(A_log))`
// chain inline. It is byte-identical to the two standalone ops: `Exp` rounds
// `expf(A_log)` to the storage dtype, then `Neg` negates that (an exact bf16/f16
// sign flip, so re-rounding is a no-op) — i.e. `-round_store<T>(exp(A_log))`.
// When `fuse_neg_exp` is clear, `raw` already is `neg_exp_A` and is used as-is.
template <typename T>
__device__ __forceinline__ float la_neg_exp(float raw, int fuse_neg_exp) {
  return fuse_neg_exp ? -round_store<T>(la_exp(raw)) : raw;
}

template <typename T>
__device__ void linear_attention_core(
    const T* q, const T* k, const T* v,
    const void* past_state, const T* decay, const T* beta,
    const T* dt_bias, const T* neg_exp_A,
    T* output, void* present_state,
    unsigned long long batch, unsigned long long seq,
    unsigned long long d_k, unsigned long long d_v,
    unsigned long long q_num_heads, unsigned long long kv_num_heads,
    unsigned long long n_k_heads, unsigned long long heads_per_group,
    unsigned long long kv_per_k_head, unsigned long long output_hidden,
    float scale, int needs_decay, int decay_per_key_dim,
    int needs_delta, int beta_per_head,
    int fuse_beta_sigmoid, int fuse_decay_softplus,
    int fuse_neg_exp, int state_dtype, float* scratch, void* states) {
  const unsigned long long total = batch * kv_num_heads * d_v;
  const unsigned long long stride =
      (unsigned long long)gridDim.x * blockDim.x;
  for (unsigned long long tid =
           (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
       tid < total; tid += stride) {
  const unsigned long long j = tid % d_v;
  const unsigned long long hk_flat = tid / d_v;  // b * kv_num_heads + h_kv
  const unsigned long long b = hk_flat / kv_num_heads;
  const unsigned long long h_kv = hk_flat % kv_num_heads;
  const unsigned long long h_k = h_kv / kv_per_k_head;
  const unsigned long long sbase = hk_flat * d_k * d_v;  // + i*d_v + j

  float local[MAX_D_K];
  float* sc = scratch ? scratch + tid * d_k : local;
  for (unsigned long long i = 0; i < d_k; ++i) {
    sc[i] = read_state(past_state, sbase + i * d_v + j, state_dtype);
  }

  for (unsigned long long t = 0; t < seq; ++t) {
    const unsigned long long row = b * seq + t;

    // Step 1: decay  S *= exp(g_t)
    if (needs_decay) {
      if (decay_per_key_dim) {
        const T* g = decay + row * (kv_num_heads * d_k) + h_kv * d_k;
        if (fuse_decay_softplus) {
          const T* dtb = dt_bias + h_kv * d_k;
          const T* na = neg_exp_A + h_kv * d_k;
          for (unsigned long long i = 0; i < d_k; ++i) {
            float a = round_store<T>(to_f(g[i]) + to_f(dtb[i]));
            a = round_store<T>(la_softplus(a));
            a = round_store<T>(la_neg_exp<T>(to_f(na[i]), fuse_neg_exp) * a);
            sc[i] *= expf(a);
          }
        } else {
          for (unsigned long long i = 0; i < d_k; ++i) sc[i] *= expf(to_f(g[i]));
        }
      } else {
        float g_val;
        if (fuse_decay_softplus) {
          float a = round_store<T>(
              to_f(decay[row * kv_num_heads + h_kv]) + to_f(dt_bias[h_kv]));
          a = round_store<T>(la_softplus(a));
          g_val = round_store<T>(la_neg_exp<T>(to_f(neg_exp_A[h_kv]), fuse_neg_exp) * a);
        } else {
          g_val = to_f(decay[row * kv_num_heads + h_kv]);
        }
        const float eg = expf(g_val);
        for (unsigned long long i = 0; i < d_k; ++i) sc[i] *= eg;
      }
    }

    const float vt = to_f(v[row * (kv_num_heads * d_v) + h_kv * d_v + j]);
    const T* kt = k + row * (n_k_heads * d_k) + h_k * d_k;

    if (needs_delta) {
      // Step 2: retrieval r = Sᵀ k_t  (over d_k)
      float r = 0.0f;
      for (unsigned long long i = 0; i < d_k; ++i) r += sc[i] * to_f(kt[i]);
      // Step 3: delta update  S += k_t ⊗ (beta·(v_t − r))
      float bt = beta_per_head ? to_f(beta[row * kv_num_heads + h_kv]) : to_f(beta[row]);
      if (fuse_beta_sigmoid) bt = round_store<T>(la_sigmoid(bt));
      const float d = bt * (vt - r);
      for (unsigned long long i = 0; i < d_k; ++i) sc[i] += to_f(kt[i]) * d;
    } else {
      // linear / gated: S += k_t ⊗ v_t
      for (unsigned long long i = 0; i < d_k; ++i) sc[i] += to_f(kt[i]) * vt;
    }

    // Step 4: readout o_t = scale · q_tᵀ S  (updated S)
    if (heads_per_group > 0) {
      for (unsigned long long g = 0; g < heads_per_group; ++g) {
        const unsigned long long h_q = h_kv * heads_per_group + g;
        const T* qt = q + row * (q_num_heads * d_k) + h_q * d_k;
        float o = 0.0f;
        for (unsigned long long i = 0; i < d_k; ++i) o += to_f(qt[i]) * sc[i];
        output[row * output_hidden + h_q * d_v + j] = from_f_val(o * scale, output);
      }
    } else {
      // Inverse GQA: output slot is h_kv, query head h_kv·H_q/H_kv.
      const unsigned long long h_q = h_kv / (kv_num_heads / q_num_heads);
      const T* qt = q + row * (q_num_heads * d_k) + h_q * d_k;
      float o = 0.0f;
      for (unsigned long long i = 0; i < d_k; ++i) o += to_f(qt[i]) * sc[i];
      output[row * output_hidden + h_kv * d_v + j] = from_f_val(o * scale, output);
    }
    if (states) {
      const unsigned long long base = (row * kv_num_heads + h_kv) * d_k * d_v;
      for (unsigned long long i = 0; i < d_k; ++i) {
        write_state(states, base + i * d_v + j, sc[i], state_dtype);
      }
    }
  }

  for (unsigned long long i = 0; i < d_k; ++i) {
    write_state(present_state, sbase + i * d_v + j, sc[i], state_dtype);
  }
  }
}

extern "C" __global__ void linear_attention_f32(
    const float* q, const float* k, const float* v,
    const float* past_state, const float* decay, const float* beta,
    const float* dt_bias, const float* neg_exp_A,
    float* output, float* present_state,
    unsigned long long batch, unsigned long long seq,
    unsigned long long d_k, unsigned long long d_v,
    unsigned long long q_num_heads, unsigned long long kv_num_heads,
    unsigned long long n_k_heads, unsigned long long heads_per_group,
    unsigned long long kv_per_k_head, unsigned long long output_hidden,
    float scale, int needs_decay, int decay_per_key_dim,
    int needs_delta, int beta_per_head,
    int fuse_beta_sigmoid, int fuse_decay_softplus,
    int fuse_neg_exp, int state_dtype, float* scratch, void* states) {
  linear_attention_core<float>(
      q, k, v, past_state, decay, beta, dt_bias, neg_exp_A, output,
      present_state, batch, seq, d_k, d_v, q_num_heads, kv_num_heads, n_k_heads,
      heads_per_group, kv_per_k_head, output_hidden, scale, needs_decay,
      decay_per_key_dim, needs_delta, beta_per_head, fuse_beta_sigmoid,
      fuse_decay_softplus, fuse_neg_exp, state_dtype, scratch, states);
}

extern "C" __global__ void linear_attention_f16(
    const __half* q, const __half* k, const __half* v,
    const __half* past_state, const __half* decay, const __half* beta,
    const __half* dt_bias, const __half* neg_exp_A,
    __half* output, __half* present_state,
    unsigned long long batch, unsigned long long seq,
    unsigned long long d_k, unsigned long long d_v,
    unsigned long long q_num_heads, unsigned long long kv_num_heads,
    unsigned long long n_k_heads, unsigned long long heads_per_group,
    unsigned long long kv_per_k_head, unsigned long long output_hidden,
    float scale, int needs_decay, int decay_per_key_dim,
    int needs_delta, int beta_per_head,
    int fuse_beta_sigmoid, int fuse_decay_softplus,
    int fuse_neg_exp, int state_dtype, float* scratch, void* states) {
  linear_attention_core<__half>(
      q, k, v, past_state, decay, beta, dt_bias, neg_exp_A, output,
      present_state, batch, seq, d_k, d_v, q_num_heads, kv_num_heads, n_k_heads,
      heads_per_group, kv_per_k_head, output_hidden, scale, needs_decay,
      decay_per_key_dim, needs_delta, beta_per_head, fuse_beta_sigmoid,
      fuse_decay_softplus, fuse_neg_exp, state_dtype, scratch, states);
}

extern "C" __global__ void linear_attention_bf16(
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v,
    const __nv_bfloat16* past_state, const __nv_bfloat16* decay,
    const __nv_bfloat16* beta,
    const __nv_bfloat16* dt_bias, const __nv_bfloat16* neg_exp_A,
    __nv_bfloat16* output,
    __nv_bfloat16* present_state,
    unsigned long long batch, unsigned long long seq,
    unsigned long long d_k, unsigned long long d_v,
    unsigned long long q_num_heads, unsigned long long kv_num_heads,
    unsigned long long n_k_heads, unsigned long long heads_per_group,
    unsigned long long kv_per_k_head, unsigned long long output_hidden,
    float scale, int needs_decay, int decay_per_key_dim,
    int needs_delta, int beta_per_head,
    int fuse_beta_sigmoid, int fuse_decay_softplus,
    int fuse_neg_exp, int state_dtype, float* scratch, void* states) {
  linear_attention_core<__nv_bfloat16>(
      q, k, v, past_state, decay, beta, dt_bias, neg_exp_A, output,
      present_state, batch, seq, d_k, d_v, q_num_heads, kv_num_heads, n_k_heads,
      heads_per_group, kv_per_k_head, output_hidden, scale, needs_decay,
      decay_per_key_dim, needs_delta, beta_per_head, fuse_beta_sigmoid,
      fuse_decay_softplus, fuse_neg_exp, state_dtype, scratch, states);
}

// ── Warp-cooperative variant ────────────────────────────────────────────────
//
// Same math as `linear_attention_core`, but one WARP (not one thread) owns JW
// adjacent state columns (b, h_kv, j0..j0+JW): lane `l` holds the d_k rows
// i = l, l+warp, ... of each column in registers (`sc[JW][SLOTS]`) instead of a
// per-thread `sc[MAX_D_K]` array that spills to local memory. The two d_k dot
// products (retrieval and readout) become `__shfl_xor` butterfly reductions,
// and the JW columns' reductions interleave. The tree order differs from the
// serial kernel's left-to-right sum, so fp32 results shift at the ULP level
// (accumulation stays in f32); greedy argmax is unaffected. Each step's key
// and query rows are loaded once for all JW columns (and prefetched a step
// ahead), and the
// per-step scalars (decay gate, beta gate, values) are computed for 32 steps
// at once, one step per lane, then broadcast. Every column sees exactly the
// operations of the one-column warp kernel in the same order, so results do
// not depend on JW. Generic over the per-op dtype, head geometry (GQA /
// inverse GQA / dual head sizes) and any `d_k <= 32 * SLOTS` (the `i < d_k`
// guards handle d_k not a multiple of the warp).
template <typename T, int SLOTS, int JW>
__device__ void linear_attention_core_coop(
    const T* q, const T* k, const T* v,
    const void* past_state, const T* decay, const T* beta,
    const T* dt_bias, const T* neg_exp_A,
    T* output, void* present_state,
    unsigned long long batch, unsigned long long seq,
    unsigned long long d_k, unsigned long long d_v,
    unsigned long long q_num_heads, unsigned long long kv_num_heads,
    unsigned long long n_k_heads, unsigned long long heads_per_group,
    unsigned long long kv_per_k_head, unsigned long long output_hidden,
    float scale, int needs_decay, int decay_per_key_dim,
    int needs_delta, int beta_per_head,
    int fuse_beta_sigmoid, int fuse_decay_softplus,
    int fuse_neg_exp, int state_dtype, void* states) {
  const unsigned lane = threadIdx.x & (LA_WARP - 1);
  const unsigned warps_per_block = blockDim.x / LA_WARP;
  const unsigned long long groups = d_v / JW;
  const unsigned long long total_warps = batch * kv_num_heads * groups;
  const unsigned long long warp_stride =
      (unsigned long long)gridDim.x * warps_per_block;
  // The loop bound `w` is warp-uniform (every lane shares it), so an out-of-range
  // warp exits collectively — no partial-warp `__shfl_xor` divergence.
  for (unsigned long long w =
           (unsigned long long)blockIdx.x * warps_per_block +
           (threadIdx.x / LA_WARP);
       w < total_warps; w += warp_stride) {
    const unsigned long long j0 = (w % groups) * JW;
    const unsigned long long hk_flat = w / groups;  // b * kv_num_heads + h_kv
    const unsigned long long b = hk_flat / kv_num_heads;
    const unsigned long long h_kv = hk_flat % kv_num_heads;
    const unsigned long long h_k = h_kv / kv_per_k_head;
    const unsigned long long sbase = hk_flat * d_k * d_v;  // + i*d_v + j
    // GQA reads out query heads h_kv*G .. h_kv*G+G-1 into those output slots;
    // inverse GQA reads query head h_kv·H_q/H_kv into output slot h_kv.
    const unsigned long long readouts = heads_per_group > 0 ? heads_per_group : 1ULL;
    const unsigned long long h_q0 = heads_per_group > 0
        ? h_kv * heads_per_group
        : h_kv / (kv_num_heads / q_num_heads);
    const unsigned long long out_head0 = heads_per_group > 0 ? h_q0 : h_kv;

    float sc[JW][SLOTS];
#pragma unroll
    for (int c = 0; c < JW; ++c) {
#pragma unroll
      for (int s = 0; s < SLOTS; ++s) {
        const unsigned long long i = lane + (unsigned long long)s * LA_WARP;
        sc[c][s] = i < d_k
            ? read_state(past_state, sbase + i * d_v + j0 + c, state_dtype)
            : 0.0f;
      }
    }

    const unsigned long long k_stride = n_k_heads * d_k;
    const unsigned long long q_stride = q_num_heads * d_k;
    // An empty sequence has no rows to address.
    const T* k_rows = seq > 0 ? k + b * seq * k_stride + h_k * d_k : k;
    const T* q_rows = seq > 0 ? q + b * seq * q_stride + h_q0 * d_k : q;
    float k_next[SLOTS];
    float q_next[SLOTS];
#pragma unroll
    for (int s = 0; s < SLOTS; ++s) {
      const unsigned long long i = lane + (unsigned long long)s * LA_WARP;
      k_next[s] = (seq > 0 && i < d_k) ? to_f(k_rows[i]) : 0.0f;
      q_next[s] = (seq > 0 && i < d_k) ? to_f(q_rows[i]) : 0.0f;
    }

    for (unsigned long long t0 = 0; t0 < seq; t0 += LA_WARP) {
      // Per-step scalars for steps t0 .. t0+31, one step per lane.
      float my_eg = 1.0f;
      float my_bt = 0.0f;
      float my_v[JW];
      const unsigned long long t_lane = t0 + lane;
      if (t_lane < seq) {
        const unsigned long long row = b * seq + t_lane;
        if (needs_decay && !decay_per_key_dim) {
          float g_val;
          if (fuse_decay_softplus) {
            float a = round_store<T>(
                to_f(decay[row * kv_num_heads + h_kv]) + to_f(dt_bias[h_kv]));
            a = round_store<T>(la_softplus(a));
            g_val = round_store<T>(la_neg_exp<T>(to_f(neg_exp_A[h_kv]), fuse_neg_exp) * a);
          } else {
            g_val = to_f(decay[row * kv_num_heads + h_kv]);
          }
          my_eg = expf(g_val);
        }
        if (needs_delta) {
          float bt = beta_per_head ? to_f(beta[row * kv_num_heads + h_kv]) : to_f(beta[row]);
          if (fuse_beta_sigmoid) bt = round_store<T>(la_sigmoid(bt));
          my_bt = bt;
        }
#pragma unroll
        for (int c = 0; c < JW; ++c) {
          my_v[c] = to_f(v[row * (kv_num_heads * d_v) + h_kv * d_v + j0 + c]);
        }
      } else {
#pragma unroll
        for (int c = 0; c < JW; ++c) my_v[c] = 0.0f;
      }
      const unsigned steps =
          (unsigned)min((unsigned long long)LA_WARP, seq - t0);
      for (unsigned tt = 0; tt < steps; ++tt) {
        const unsigned long long t = t0 + tt;
        const unsigned long long row = b * seq + t;
        float kt[SLOTS];
        float qt[SLOTS];
#pragma unroll
        for (int s = 0; s < SLOTS; ++s) {
          kt[s] = k_next[s];
          qt[s] = q_next[s];
        }
        if (t + 1 < seq) {
          const T* kn = k_rows + (t + 1) * k_stride;
          const T* qn = q_rows + (t + 1) * q_stride;
#pragma unroll
          for (int s = 0; s < SLOTS; ++s) {
            const unsigned long long i = lane + (unsigned long long)s * LA_WARP;
            if (i < d_k) {
              k_next[s] = to_f(kn[i]);
              q_next[s] = to_f(qn[i]);
            }
          }
        }

        // Step 1: decay  S *= exp(g_t)
        if (needs_decay) {
          if (decay_per_key_dim) {
            const T* g = decay + row * (kv_num_heads * d_k) + h_kv * d_k;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
              const unsigned long long i = lane + (unsigned long long)s * LA_WARP;
              if (i < d_k) {
                float factor;
                if (fuse_decay_softplus) {
                  const T* dtb = dt_bias + h_kv * d_k;
                  const T* na = neg_exp_A + h_kv * d_k;
                  float a = round_store<T>(to_f(g[i]) + to_f(dtb[i]));
                  a = round_store<T>(la_softplus(a));
                  a = round_store<T>(la_neg_exp<T>(to_f(na[i]), fuse_neg_exp) * a);
                  factor = expf(a);
                } else {
                  factor = expf(to_f(g[i]));
                }
#pragma unroll
                for (int c = 0; c < JW; ++c) sc[c][s] *= factor;
              }
            }
          } else {
            const float eg = __shfl_sync(0xffffffffu, my_eg, tt);
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
              const unsigned long long i = lane + (unsigned long long)s * LA_WARP;
              if (i < d_k) {
#pragma unroll
                for (int c = 0; c < JW; ++c) sc[c][s] *= eg;
              }
            }
          }
        }

        if (needs_delta) {
          // Step 2: retrieval r = Sᵀ k_t  (warp reduction over d_k)
          float r[JW];
#pragma unroll
          for (int c = 0; c < JW; ++c) {
            r[c] = 0.0f;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
              const unsigned long long i = lane + (unsigned long long)s * LA_WARP;
              if (i < d_k) r[c] += sc[c][s] * kt[s];
            }
          }
#pragma unroll
          for (int off = LA_WARP / 2; off > 0; off >>= 1) {
#pragma unroll
            for (int c = 0; c < JW; ++c) r[c] += __shfl_xor_sync(0xffffffffu, r[c], off);
          }
          // Step 3: delta update  S += k_t ⊗ (beta·(v_t − r))
          const float bt = __shfl_sync(0xffffffffu, my_bt, tt);
#pragma unroll
          for (int c = 0; c < JW; ++c) {
            const float vt = __shfl_sync(0xffffffffu, my_v[c], tt);
            const float dd = bt * (vt - r[c]);
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
              const unsigned long long i = lane + (unsigned long long)s * LA_WARP;
              if (i < d_k) sc[c][s] += kt[s] * dd;
            }
          }
        } else {
          // linear / gated: S += k_t ⊗ v_t
#pragma unroll
          for (int c = 0; c < JW; ++c) {
            const float vt = __shfl_sync(0xffffffffu, my_v[c], tt);
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
              const unsigned long long i = lane + (unsigned long long)s * LA_WARP;
              if (i < d_k) sc[c][s] += kt[s] * vt;
            }
          }
        }

        // Step 4: readout o_t = scale · q_tᵀ S  (warp reduction over d_k)
        for (unsigned long long g = 0; g < readouts; ++g) {
          float qv[SLOTS];
          if (g == 0) {
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) qv[s] = qt[s];
          } else {
            const T* qg = q + row * q_stride + (h_q0 + g) * d_k;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
              const unsigned long long i = lane + (unsigned long long)s * LA_WARP;
              qv[s] = i < d_k ? to_f(qg[i]) : 0.0f;
            }
          }
          float o[JW];
#pragma unroll
          for (int c = 0; c < JW; ++c) {
            o[c] = 0.0f;
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
              const unsigned long long i = lane + (unsigned long long)s * LA_WARP;
              if (i < d_k) o[c] += qv[s] * sc[c][s];
            }
          }
#pragma unroll
          for (int off = LA_WARP / 2; off > 0; off >>= 1) {
#pragma unroll
            for (int c = 0; c < JW; ++c) o[c] += __shfl_xor_sync(0xffffffffu, o[c], off);
          }
          if (lane < (unsigned)JW) {
            float mine = o[0];
#pragma unroll
            for (int c = 1; c < JW; ++c) {
              if (lane == (unsigned)c) mine = o[c];
            }
            output[row * output_hidden + (out_head0 + g) * d_v + j0 + lane] =
                from_f_val(mine * scale, output);
          }
        }
        if (states) {
          const unsigned long long base = (row * kv_num_heads + h_kv) * d_k * d_v;
#pragma unroll
          for (int c = 0; c < JW; ++c) {
#pragma unroll
            for (int s = 0; s < SLOTS; ++s) {
              const unsigned long long i = lane + (unsigned long long)s * LA_WARP;
              if (i < d_k) write_state(states, base + i * d_v + j0 + c, sc[c][s], state_dtype);
            }
          }
        }
      }
    }

#pragma unroll
    for (int c = 0; c < JW; ++c) {
#pragma unroll
      for (int s = 0; s < SLOTS; ++s) {
        const unsigned long long i = lane + (unsigned long long)s * LA_WARP;
        if (i < d_k) write_state(present_state, sbase + i * d_v + j0 + c, sc[c][s], state_dtype);
      }
    }
  }
}

#define LINEAR_ATTENTION_COOP_ENTRY(NAME, T, SLOTS, JW)                                  \
  extern "C" __global__ void NAME(                                                       \
      const T* q, const T* k, const T* v, const T* past_state, const T* decay,          \
      const T* beta, const T* dt_bias, const T* neg_exp_A, T* output,                   \
      T* present_state, unsigned long long batch, unsigned long long seq,               \
      unsigned long long d_k, unsigned long long d_v, unsigned long long q_num_heads,   \
      unsigned long long kv_num_heads, unsigned long long n_k_heads,                    \
      unsigned long long heads_per_group, unsigned long long kv_per_k_head,             \
      unsigned long long output_hidden, float scale, int needs_decay,                   \
      int decay_per_key_dim, int needs_delta, int beta_per_head, int fuse_beta_sigmoid, \
      int fuse_decay_softplus, int fuse_neg_exp, int state_dtype, float*,               \
      void* states) {                                                                    \
    linear_attention_core_coop<T, SLOTS, JW>(                                            \
        q, k, v, past_state, decay, beta, dt_bias, neg_exp_A, output, present_state,     \
        batch, seq, d_k, d_v, q_num_heads, kv_num_heads, n_k_heads, heads_per_group,     \
        kv_per_k_head, output_hidden, scale, needs_decay, decay_per_key_dim, needs_delta,\
        beta_per_head, fuse_beta_sigmoid, fuse_decay_softplus, fuse_neg_exp,             \
        state_dtype, states);                                                            \
  }

LINEAR_ATTENTION_COOP_ENTRY(linear_attention_f32_coop_s4_c4, float, 4, 4)
LINEAR_ATTENTION_COOP_ENTRY(linear_attention_f32_coop_s4_c1, float, 4, 1)
LINEAR_ATTENTION_COOP_ENTRY(linear_attention_f32_coop_s8_c4, float, 8, 4)
LINEAR_ATTENTION_COOP_ENTRY(linear_attention_f32_coop_s8_c1, float, 8, 1)
LINEAR_ATTENTION_COOP_ENTRY(linear_attention_f16_coop_s4_c4, __half, 4, 4)
LINEAR_ATTENTION_COOP_ENTRY(linear_attention_f16_coop_s4_c1, __half, 4, 1)
LINEAR_ATTENTION_COOP_ENTRY(linear_attention_f16_coop_s8_c4, __half, 8, 4)
LINEAR_ATTENTION_COOP_ENTRY(linear_attention_f16_coop_s8_c1, __half, 8, 1)
LINEAR_ATTENTION_COOP_ENTRY(linear_attention_bf16_coop_s4_c4, __nv_bfloat16, 4, 4)
LINEAR_ATTENTION_COOP_ENTRY(linear_attention_bf16_coop_s4_c1, __nv_bfloat16, 4, 1)
LINEAR_ATTENTION_COOP_ENTRY(linear_attention_bf16_coop_s8_c4, __nv_bfloat16, 8, 4)
LINEAR_ATTENTION_COOP_ENTRY(linear_attention_bf16_coop_s8_c1, __nv_bfloat16, 8, 1)
"#
);

#[derive(Clone, Copy, PartialEq, Eq)]
enum UpdateRule {
    Linear,
    Gated,
    Delta,
    GatedDelta,
}

impl UpdateRule {
    fn name(self) -> &'static str {
        match self {
            Self::Linear => "linear",
            Self::Gated => "gated",
            Self::Delta => "delta",
            Self::GatedDelta => "gated_delta",
        }
    }

    fn parse(node: &Node) -> Result<Self> {
        match node.attr("update_rule").and_then(|a| a.as_str()) {
            Some("linear") => Ok(UpdateRule::Linear),
            Some("gated") => Ok(UpdateRule::Gated),
            Some("delta") => Ok(UpdateRule::Delta),
            None | Some("gated_delta") => Ok(UpdateRule::GatedDelta),
            Some(other) => Err(EpError::KernelFailed(format!(
                "LinearAttention: update_rule must be one of linear, gated, delta, \
                 gated_delta; got {other:?}"
            ))),
        }
    }
    fn needs_decay(self) -> bool {
        matches!(self, UpdateRule::Gated | UpdateRule::GatedDelta)
    }
    fn needs_delta(self) -> bool {
        matches!(self, UpdateRule::Delta | UpdateRule::GatedDelta)
    }
}

/// Claim gate. Returns `Some(reason)` when the CUDA EP cannot run this node, so
/// placement declines cleanly instead of claiming then failing at execute time.
pub(crate) fn unsupported_reason(
    node: &Node,
    opset: u64,
    input_dtypes: &[DataType],
) -> Option<String> {
    let standard = matches!(node.domain(), "" | "ai.onnx");
    if let Err(detail) = Heads::from_node(node, standard.then_some(opset)) {
        return Some(format!("LinearAttention: {detail}"));
    }
    if UpdateRule::parse(node).is_err() {
        return Some("LinearAttention: unrecognized update_rule".into());
    }
    // query/key/value are required; the rest are optional trailing inputs.
    if input_dtypes.len() < 3 {
        return Some("LinearAttention: requires query, key, value inputs".into());
    }
    let dtype = input_dtypes[0];
    if !matches!(
        dtype,
        DataType::Float32 | DataType::Float16 | DataType::BFloat16
    ) {
        return Some(format!(
            "LinearAttention dtype {dtype:?} (supported: Float32, Float16, BFloat16)"
        ));
    }
    if input_dtypes[..3.min(input_dtypes.len())]
        .iter()
        .any(|&d| d != dtype)
    {
        return Some("LinearAttention: query/key/value must share one dtype".into());
    }
    None
}

pub struct LinearAttentionFactory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for LinearAttentionFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let opset =
            matches!(node.domain(), "" | "ai.onnx").then(|| node.local_opset().unwrap_or(27));
        let heads = Heads::from_node(node, opset)
            .map_err(|detail| EpError::KernelFailed(format!("LinearAttention: {detail}")))?;
        let update_rule = UpdateRule::parse(node)?;
        // ORT resolves a `0` (or missing) scale attribute to `1 / sqrt(d_k)`.
        let scale = match node.attr("scale").and_then(|a| a.as_float()) {
            Some(s) if s != 0.0 => Some(s),
            _ => None,
        };
        // Private markers set by `CudaLinearAttentionGatingFusion`: the CUDA EP
        // has folded the standalone `beta = Sigmoid(x)` and/or the decay
        // `exp(neg_exp_A · Softplus(a + dt_bias))` gate chain into this kernel.
        let fuse_beta_sigmoid = node
            .attr(FUSE_BETA_SIGMOID_ATTR)
            .and_then(|a| a.as_int())
            .is_some_and(|v| v != 0);
        let fuse_decay_softplus = node
            .attr(FUSE_DECAY_SOFTPLUS_ATTR)
            .and_then(|a| a.as_int())
            .is_some_and(|v| v != 0);
        let fuse_neg_exp = node
            .attr(FUSE_NEG_EXP_ATTR)
            .and_then(|a| a.as_int())
            .is_some_and(|v| v != 0);
        Ok(Box::new(LinearAttentionKernel {
            runtime: self.runtime.clone(),
            standard: opset.is_some(),
            trajectory: opset.is_some_and(has_trajectory),
            heads,
            update_rule,
            scale,
            fuse_beta_sigmoid,
            fuse_decay_softplus,
            fuse_neg_exp,
            warp_coop: !linattn_warp_coop_disabled(),
        }))
    }
}

#[derive(Debug)]
struct LinearAttentionKernel {
    runtime: Arc<CudaRuntime>,
    standard: bool,
    trajectory: bool,
    heads: Heads,
    update_rule: UpdateRule,
    scale: Option<f32>,
    fuse_beta_sigmoid: bool,
    fuse_decay_softplus: bool,
    fuse_neg_exp: bool,
    warp_coop: bool,
}

impl std::fmt::Debug for UpdateRule {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.name())
    }
}

#[derive(Debug)]
struct LinearAttentionGeometry {
    batch: usize,
    seq: usize,
    d_k: usize,
    d_v: usize,
    n_k_heads: usize,
    heads_per_group: usize,
    kv_per_k_head: usize,
    output_hidden: usize,
    columns: usize,
    kv_key_width: usize,
    scratch: WorkspaceLayout<1>,
}

fn linear_attention_geometry(
    q: &[usize],
    k: &[usize],
    v: &[usize],
    heads: Heads,
    standard: bool,
    trajectory: bool,
) -> Result<LinearAttentionGeometry> {
    if q.len() != 3 || k.len() != 3 || v.len() != 3 {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep LinearAttention: query/key/value must be rank 3 [B, T, H·D], got {q:?}, {k:?}, {v:?}"
        )));
    }
    let (batch, seq, q_hidden) = (q[0], q[1], q[2]);
    if k[0] != batch || v[0] != batch || k[1] != seq || v[1] != seq {
        return Err(EpError::KernelFailed(
            "cuda_ep LinearAttention: query/key/value batch and sequence dims must agree".into(),
        ));
    }

    let q_num_heads = heads.query;
    let kv_num_heads = heads.state;
    if !q_hidden.is_multiple_of(q_num_heads) {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep LinearAttention: query hidden {q_hidden} not divisible by q_num_heads \
                 {q_num_heads}"
        )));
    }
    let d_k = q_hidden / q_num_heads;
    let n_k_heads = heads
        .packed_key_heads(k[2], d_k, standard)
        .map_err(|detail| EpError::KernelFailed(format!("cuda_ep LinearAttention: {detail}")))?;
    if !v[2].is_multiple_of(kv_num_heads) || (trajectory && v[2] == 0) {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep LinearAttention: value hidden {} must be divisible by the state head count \
                 {kv_num_heads} (and positive in opset 29+)",
            v[2]
        )));
    }
    let d_v = v[2] / kv_num_heads;
    let kv_per_k_head = kv_num_heads / n_k_heads;
    let capacity_error = || {
        EpError::KernelFailed(
        "cuda_ep LinearAttention: state geometry exceeds addressable FP32 workspace capacity; reduce batch, heads or state dimensions".into()
    )
    };
    let kv_key_width = kv_num_heads.checked_mul(d_k).ok_or_else(capacity_error)?;
    let columns = batch
        .checked_mul(kv_num_heads)
        .and_then(|v| v.checked_mul(d_v))
        .ok_or_else(capacity_error)?;
    let elements = columns.checked_mul(d_k).ok_or_else(capacity_error)?;
    let output_hidden = heads.output.checked_mul(d_v).ok_or_else(capacity_error)?;
    let scratch_elements = if d_k > MAX_D_K { elements } else { 0 };
    let state = std::alloc::Layout::array::<f32>(scratch_elements).map_err(|_| capacity_error())?;
    let scratch = WorkspaceLayout::new([state])?;
    Ok(LinearAttentionGeometry {
        batch,
        seq,
        d_k,
        d_v,
        n_k_heads,
        heads_per_group: heads.queries_per_state,
        kv_per_k_head,
        output_hidden,
        columns,
        kv_key_width,
        scratch,
    })
}

impl LinearAttentionGeometry {
    fn requirement(&self) -> WorkspaceRequirement {
        if self.scratch.bytes() == 0 {
            return WorkspaceRequirement::NONE;
        }
        WorkspaceRequirement {
            capacity: nxrt_ep_api::CapacityRange::exact(self.scratch.bytes() as u64),
            alignment: self.scratch.alignment(),
            lifetime: WorkspaceLifetime::SessionPersistent,
        }
    }
}

impl LinearAttentionKernel {
    fn geometry(&self, q: &[usize], k: &[usize], v: &[usize]) -> Result<LinearAttentionGeometry> {
        linear_attention_geometry(q, k, v, self.heads, self.standard, self.trajectory)
    }

    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        // Two trailing operands carry the folded decay gate's constants.
        let max_inputs = if self.standard && !self.fuse_decay_softplus {
            6
        } else {
            8
        };
        if inputs.len() < 3 || inputs.len() > max_inputs {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep LinearAttention: expected 3..={max_inputs} inputs, got {}",
                inputs.len()
            )));
        }
        if !(2..=if self.trajectory { 3 } else { 2 }).contains(&outputs.len())
            || outputs[0].is_absent()
            || outputs[1].is_absent()
        {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep LinearAttention: expected output and present_state, plus optional states in opset 29+; got {} slots",
                outputs.len()
            )));
        }

        let dtype = inputs[0].dtype;
        if !matches!(
            dtype,
            DataType::Float32 | DataType::Float16 | DataType::BFloat16
        ) {
            return Err(not_implemented(format!(
                "LinearAttention dtype {dtype:?} (supported: Float32, Float16, BFloat16)"
            )));
        }

        let q = &inputs[0];
        let k = &inputs[1];
        let v = &inputs[2];
        let q_num_heads = self.heads.query;
        // The CUDA recurrence historically calls its state-head count kv_num_heads.
        let kv_num_heads = self.heads.state;
        let geometry = self.geometry(q.shape, k.shape, v.shape)?;
        let LinearAttentionGeometry {
            batch,
            seq,
            d_k,
            d_v,
            n_k_heads,
            heads_per_group,
            kv_per_k_head,
            output_hidden,
            columns,
            kv_key_width,
            ..
        } = geometry;
        let scale = self.scale.unwrap_or_else(|| 1.0 / (d_k as f32).sqrt());

        let needs_decay = self.update_rule.needs_decay();
        let needs_delta = self.update_rule.needs_delta();

        let optional = |index| inputs.get(index).filter(|v: &&TensorView| !v.is_absent());
        let past_state = optional(3);
        let decay = optional(4);
        let beta = optional(5);
        // Trailing gate-fusion operands, present only when the CUDA gating
        // fusion folded the decay `Softplus` chain into this kernel.
        let dt_bias = inputs.get(6);
        let neg_exp_a = inputs.get(7);

        if self.standard {
            if let Some(detail) = nxrt_ir::linear_attention::gate_error(
                self.update_rule.name(),
                decay.is_some(),
                beta.is_some(),
            ) {
                return Err(EpError::KernelFailed(format!("LinearAttention: {detail}")));
            }
        } else if needs_decay && decay.is_none() {
            return Err(EpError::KernelFailed(
                "cuda_ep LinearAttention: decay input required for update_rule=gated/gated_delta"
                    .into(),
            ));
        }
        if !self.standard && needs_delta && beta.is_none() {
            return Err(EpError::KernelFailed(
                "cuda_ep LinearAttention: beta input required for update_rule=delta/gated_delta"
                    .into(),
            ));
        }
        let fuse_beta_sigmoid = self.fuse_beta_sigmoid && needs_delta;
        let fuse_decay_softplus = self.fuse_decay_softplus && needs_decay;
        // Only fold `Neg(Exp(A_log))` inline when the decay softplus chain is
        // itself folded (the neg_exp_A slot is what carries the raw `A_log`).
        let fuse_neg_exp = self.fuse_neg_exp && fuse_decay_softplus;
        if fuse_decay_softplus && (dt_bias.is_none() || neg_exp_a.is_none()) {
            return Err(EpError::KernelFailed(
                "cuda_ep LinearAttention: folded decay softplus requires dt_bias and neg_exp_A \
                 inputs"
                    .into(),
            ));
        }

        // decay layout: per-head (H_kv) or per-key-dim (H_kv · d_k).
        let decay_per_key_dim = if needs_decay {
            let s = decay.unwrap().shape;
            if s.len() != 3 || s[0] != batch || s[1] != seq {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep LinearAttention: decay must be [B={batch}, T={seq}, ...], got {s:?}"
                )));
            }
            if s[2] == kv_key_width {
                true
            } else if s[2] == kv_num_heads {
                false
            } else {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep LinearAttention: decay last dim must be H_kv={kv_num_heads} or \
                     H_kv·d_k={}, got {}",
                    kv_key_width, s[2]
                )));
            }
        } else {
            false
        };

        // beta layout: per-head (H_kv) or shared (1).
        let beta_per_head = if needs_delta {
            let s = beta.unwrap().shape;
            if s.len() != 3 || s[0] != batch || s[1] != seq {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep LinearAttention: beta must be [B={batch}, T={seq}, ...], got {s:?}"
                )));
            }
            if s[2] == kv_num_heads {
                true
            } else if s[2] == 1 {
                false
            } else {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep LinearAttention: beta last dim must be H_kv={kv_num_heads} or 1, got {}",
                    s[2]
                )));
            }
        } else {
            false
        };

        // Folded decay operands index per-head (`dt_bias[h_kv]`) or per-key-dim
        // (`dt_bias[h_kv·d_k + i]`); require the matching element count so the
        // kernel never reads out of bounds regardless of head count / layout.
        if fuse_decay_softplus {
            let want = if decay_per_key_dim {
                kv_key_width
            } else {
                kv_num_heads
            };
            for (name, view) in [
                ("dt_bias", dt_bias.unwrap()),
                ("neg_exp_A", neg_exp_a.unwrap()),
            ] {
                let n: usize = view.shape.iter().product();
                if n != want {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep LinearAttention: folded {name} must have {want} elements, got \
                         {:?}",
                        view.shape
                    )));
                }
            }
        }

        if let Some(view) = past_state {
            let s = view.shape;
            if s.len() != 4 || s[0] != batch || s[1] != kv_num_heads || s[2] != d_k || s[3] != d_v {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep LinearAttention: past_state must be [B={batch}, H_kv={kv_num_heads}, \
                     d_k={d_k}, d_v={d_v}], got {s:?}"
                )));
            }
        }

        if outputs[0].shape != [batch, seq, output_hidden] {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep LinearAttention: output must be [B={batch}, T={seq}, {output_hidden}], \
                 got {:?}",
                outputs[0].shape
            )));
        }
        if outputs[1].shape != [batch, kv_num_heads, d_k, d_v] {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep LinearAttention: present_state must be [B={batch}, H_kv={kv_num_heads}, \
                 d_k={d_k}, d_v={d_v}], got {:?}",
                outputs[1].shape
            )));
        }

        let state_dtype = if self.standard {
            past_state.map_or(dtype, |state| state.dtype)
        } else {
            dtype
        };
        if let Some(states) = outputs.get(2).filter(|s| !s.is_absent()) {
            let expected = [batch, seq, kv_num_heads, d_k, d_v];
            if states.shape != expected || states.dtype != state_dtype || !states.is_contiguous() {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep LinearAttention: states requires contiguous {state_dtype:?} with shape {expected:?}; got {:?} {:?}",
                    states.dtype, states.shape
                )));
            }
        }
        let state_dtype_code: i32 = match state_dtype {
            DataType::Float32 => 1,
            DataType::Float16 => 10,
            DataType::BFloat16 => 16,
            _ => {
                return Err(not_implemented(format!(
                    "LinearAttention state dtype {state_dtype:?}"
                )));
            }
        };
        let all_inputs_ok = inputs.iter().enumerate().all(|(index, input)| {
            (index >= 3 && input.is_absent())
                || (input.dtype == if index == 3 { state_dtype } else { dtype }
                    && input.is_contiguous())
        });
        if !all_inputs_ok
            || outputs[0].dtype != dtype
            || outputs[1].dtype != state_dtype
            || !outputs[0].is_contiguous()
            || !outputs[1].is_contiguous()
        {
            return Err(not_implemented(
                "LinearAttention requires contiguous tensors, one activation dtype and matching past/present state dtypes",
            ));
        }

        let (required_outputs, optional_outputs) = outputs.split_at_mut(2);
        if let Some(states) = optional_outputs.first_mut().filter(|s| !s.is_absent()) {
            // Snapshots are written during the recurrence, while later tokens
            // (and other CUDA threads) may still read inputs or write outputs.
            let origin = states.data_ptr_mut::<u8>().addr();
            let bytes = states.byte_size();
            let overlaps = |ptr, len| ranges_overlap(origin, bytes, ptr, len);
            let overlap = inputs
                .iter()
                .zip(["query", "key", "value", "past_state", "decay", "beta"])
                .find_map(|(input, name)| {
                    (!input.is_absent()
                        && overlaps(input.data_ptr::<u8>().addr(), input.byte_size()))
                    .then_some(name)
                })
                .or_else(|| {
                    required_outputs
                        .iter_mut()
                        .zip(["output", "present_state"])
                        .find_map(|(out, name)| {
                            overlaps(out.data_ptr_mut::<u8>().addr(), out.byte_size())
                                .then_some(name)
                        })
                });
            if let Some(name) = overlap {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep LinearAttention: states overlaps {name}; bind states to a separate, non-overlapping device buffer"
                )));
            }
        }

        let total = columns as u64;
        if total == 0 {
            return Ok(());
        }

        let warp_coop = self.warp_coop && d_k <= MAX_D_K;
        let scratch_ptr = if geometry.scratch.bytes() == 0 {
            0
        } else {
            let [state] = geometry.scratch.bind(workspace).map_err(|source| EpError::Backend {
                operation: "bind LinearAttention caller FP32 state workspace; prepare the declared workspace before execution",
                source: Box::new(source),
            })?;
            if self.runtime.is_capturing()? {
                self.runtime.require_registered_workspace_capture(
                    state,
                    "LinearAttention FP32 state workspace",
                )?;
            }
            cuptr(state.ptr().0.cast_const())
        };
        // The warp kernel gives each warp `columns_per_warp` adjacent state
        // columns and each lane `slots` key rows per column.
        let columns_per_warp: u64 = if d_v.is_multiple_of(4) { 4 } else { 1 };
        let slots = if d_k <= 128 { 4 } else { 8 };
        let stem = match (dtype, warp_coop, slots, columns_per_warp) {
            (DataType::Float32, false, _, _) => "linear_attention_f32",
            (DataType::Float16, false, _, _) => "linear_attention_f16",
            (DataType::BFloat16, false, _, _) => "linear_attention_bf16",
            (DataType::Float32, true, 4, 4) => "linear_attention_f32_coop_s4_c4",
            (DataType::Float32, true, 4, _) => "linear_attention_f32_coop_s4_c1",
            (DataType::Float32, true, _, 4) => "linear_attention_f32_coop_s8_c4",
            (DataType::Float32, true, _, _) => "linear_attention_f32_coop_s8_c1",
            (DataType::Float16, true, 4, 4) => "linear_attention_f16_coop_s4_c4",
            (DataType::Float16, true, 4, _) => "linear_attention_f16_coop_s4_c1",
            (DataType::Float16, true, _, 4) => "linear_attention_f16_coop_s8_c4",
            (DataType::Float16, true, _, _) => "linear_attention_f16_coop_s8_c1",
            (DataType::BFloat16, true, 4, 4) => "linear_attention_bf16_coop_s4_c4",
            (DataType::BFloat16, true, 4, _) => "linear_attention_bf16_coop_s4_c1",
            (DataType::BFloat16, true, _, 4) => "linear_attention_bf16_coop_s8_c4",
            (DataType::BFloat16, true, _, _) => "linear_attention_bf16_coop_s8_c1",
            _ => unreachable!(),
        };
        if dtype != DataType::Float32 || state_dtype != DataType::Float32 {
            self.runtime.require_nvrtc_half_headers("LinearAttention")?;
        }
        let function = self
            .runtime
            .nvrtc_function("linear_attention_v6", SOURCE, stem)?;

        let q_ptr = cuptr(q.data_ptr::<u8>() as *const c_void);
        let k_ptr = cuptr(k.data_ptr::<u8>() as *const c_void);
        let v_ptr = cuptr(v.data_ptr::<u8>() as *const c_void);
        let past_ptr = past_state
            .map(|t| cuptr(t.data_ptr::<u8>() as *const c_void))
            .unwrap_or(0);
        let decay_ptr = if needs_decay {
            cuptr(decay.unwrap().data_ptr::<u8>() as *const c_void)
        } else {
            0
        };
        let beta_ptr = if needs_delta {
            cuptr(beta.unwrap().data_ptr::<u8>() as *const c_void)
        } else {
            0
        };
        let dt_bias_ptr = if fuse_decay_softplus {
            cuptr(dt_bias.unwrap().data_ptr::<u8>() as *const c_void)
        } else {
            0
        };
        let neg_exp_a_ptr = if fuse_decay_softplus {
            cuptr(neg_exp_a.unwrap().data_ptr::<u8>() as *const c_void)
        } else {
            0
        };
        let output_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        let present_ptr = cuptr(outputs[1].data_ptr_mut::<u8>() as *const c_void);
        let states_ptr = outputs
            .get_mut(2)
            .filter(|s| !s.is_absent())
            .map_or(0, |s| cuptr(s.data_ptr_mut::<u8>() as *const c_void));

        let batch = batch as u64;
        let seq = seq as u64;
        let d_k = d_k as u64;
        let d_v = d_v as u64;
        let q_num_heads = q_num_heads as u64;
        let kv_num_heads = kv_num_heads as u64;
        let n_k_heads = n_k_heads as u64;
        let heads_per_group = heads_per_group as u64;
        let kv_per_k_head = kv_per_k_head as u64;
        let output_hidden = output_hidden as u64;
        let needs_decay_i = i32::from(needs_decay);
        let decay_per_key_dim_i = i32::from(decay_per_key_dim);
        let needs_delta_i = i32::from(needs_delta);
        let beta_per_head_i = i32::from(beta_per_head);
        let fuse_beta_sigmoid_i = i32::from(fuse_beta_sigmoid);
        let fuse_decay_softplus_i = i32::from(fuse_decay_softplus);
        let fuse_neg_exp_i = i32::from(fuse_neg_exp);

        // The serial kernel launches one thread per state column; the
        // warp-cooperative kernel one WARP (32 threads) per `columns_per_warp`
        // columns, in 128-thread blocks.
        let (threads_needed, block) = if warp_coop {
            (
                (total / columns_per_warp).saturating_mul(u64::from(LA_WARP)),
                COOP_BLOCK,
            )
        } else {
            (total, BLOCK)
        };
        let grid = u32::try_from(threads_needed.div_ceil(block as u64))
            .unwrap_or(u32::MAX)
            .clamp(1, 65_535);
        let stream = self.runtime.stream();
        let mut builder = stream.launch_builder(&function);
        builder
            .arg(&q_ptr)
            .arg(&k_ptr)
            .arg(&v_ptr)
            .arg(&past_ptr)
            .arg(&decay_ptr)
            .arg(&beta_ptr)
            .arg(&dt_bias_ptr)
            .arg(&neg_exp_a_ptr)
            .arg(&output_ptr)
            .arg(&present_ptr)
            .arg(&batch)
            .arg(&seq)
            .arg(&d_k)
            .arg(&d_v)
            .arg(&q_num_heads)
            .arg(&kv_num_heads)
            .arg(&n_k_heads)
            .arg(&heads_per_group)
            .arg(&kv_per_k_head)
            .arg(&output_hidden)
            .arg(&scale)
            .arg(&needs_decay_i)
            .arg(&decay_per_key_dim_i)
            .arg(&needs_delta_i)
            .arg(&beta_per_head_i)
            .arg(&fuse_beta_sigmoid_i)
            .arg(&fuse_decay_softplus_i)
            .arg(&fuse_neg_exp_i)
            .arg(&state_dtype_code)
            .arg(&scratch_ptr)
            .arg(&states_ptr);
        // SAFETY: argument types/order match `linear_attention_*`; every pointer
        // is a live contiguous device allocation validated above (nulls for
        // absent optionals), and each thread owns one disjoint state column so
        // there are no data races.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (block, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch LinearAttention", error))?;
        if self.runtime.is_capturing()? {
            return Ok(());
        }
        self.runtime.synchronize()
    }
}

impl Kernel for LinearAttentionKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let (Some(q), Some(k), Some(v)) = (inputs.first(), inputs.get(1), inputs.get(2)) else {
            return Err(EpError::KernelFailed("cuda_ep LinearAttention: workspace planning requires query, key and value metadata; provide all three inputs".into()));
        };
        if !q.present || !k.present || !v.present {
            return Err(EpError::KernelFailed("cuda_ep LinearAttention: query, key and value cannot be absent during workspace planning".into()));
        }
        self.geometry(q.shape, k.shape, v.shape)
            .map(|geometry| WorkspacePreparation::Ready(geometry.requirement()))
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
}

#[cfg(test)]
mod workspace_tests {
    use super::*;
    use nxrt_ir::{Attribute, NodeId};

    fn test_heads(
        query: i64,
        key: i64,
        state: i64,
        opset: Option<u64>,
    ) -> std::result::Result<Heads, String> {
        let mut node = Node::new(NodeId(0), "LinearAttention", vec![], vec![]);
        for (name, value) in [
            ("q_num_heads", query),
            ("kv_num_heads", key),
            ("v_num_heads", state),
        ] {
            node.attributes.insert(name.into(), Attribute::Int(value));
        }
        Heads::from_node(&node, opset)
    }

    #[test]
    fn state_workspace_uses_runtime_geometry_and_retains_zero_sequence_state() {
        assert!(test_heads(3, 2, 0, None).unwrap_err().contains("multiple"));
        let heads = test_heads(4, 2, 0, None).unwrap();
        for d_k in [1, MAX_D_K, MAX_D_K + 1, MAX_D_K + 65] {
            for seq in [0, 3] {
                let plan = linear_attention_geometry(
                    &[2, seq, 4 * d_k],
                    &[2, seq, d_k],
                    &[2, seq, 2 * 7],
                    heads,
                    false,
                    false,
                )
                .unwrap();
                let expected = if d_k > MAX_D_K {
                    2 * 2 * d_k * 7 * 4
                } else {
                    0
                };
                assert_eq!(plan.requirement().capacity.minimum(), expected as u64);
                if expected != 0 {
                    assert_eq!(
                        plan.requirement().lifetime,
                        WorkspaceLifetime::SessionPersistent
                    );
                }
            }
        }
        for (batch, d_v) in [(0, 7), (2, 0)] {
            let plan = linear_attention_geometry(
                &[batch, 0, 4 * 257],
                &[batch, 0, 257],
                &[batch, 0, 2 * d_v],
                heads,
                false,
                false,
            )
            .unwrap();
            assert_eq!(plan.requirement(), WorkspaceRequirement::NONE);
        }
    }

    #[test]
    fn state_workspace_opset29_uses_expanded_state_heads() {
        let d_k = MAX_D_K + 1;
        let heads = test_heads(2, 2, 6, Some(29)).unwrap();
        let plan = linear_attention_geometry(
            &[2, 0, 2 * d_k],
            &[2, 0, 2 * d_k],
            &[2, 0, 6 * 3],
            heads,
            true,
            true,
        )
        .unwrap();
        assert_eq!(
            plan.requirement().capacity.minimum(),
            (2 * 6 * d_k * 3 * size_of::<f32>()) as u64
        );
        assert_eq!(
            (plan.n_k_heads, plan.kv_per_k_head, plan.output_hidden),
            (2, 3, 18)
        );
    }

    #[test]
    fn state_workspace_refuses_overflow_and_malformed_caller_spans() {
        let one = test_heads(1, 1, 0, None).unwrap();
        assert!(
            linear_attention_geometry(
                &[usize::MAX, 1, 257],
                &[usize::MAX, 1, 257],
                &[usize::MAX, 1, 7],
                one,
                false,
                false
            )
            .unwrap_err()
            .to_string()
            .contains("capacity")
        );
        for batch in [0, 1] {
            let error = linear_attention_geometry(
                &[batch, 0, 257],
                &[batch, 0, 257],
                &[batch, 0, 0],
                Heads {
                    state: usize::MAX,
                    output: usize::MAX,
                    queries_per_state: 0,
                    ..one
                },
                false,
                false,
            )
            .unwrap_err();
            assert!(error.to_string().contains("capacity"));
        }
        let plan =
            linear_attention_geometry(&[1, 0, 257], &[1, 0, 257], &[1, 0, 7], one, false, false)
                .unwrap();
        let bytes = plan.scratch.bytes();
        for workspace in [
            None,
            Some(WorkspaceView::new(
                nxrt_ep_api::DevicePtrMut(0x1001usize as *mut c_void),
                bytes,
            )),
            Some(WorkspaceView::new(
                nxrt_ep_api::DevicePtrMut(0x1000usize as *mut c_void),
                bytes - 1,
            )),
        ] {
            assert!(plan.scratch.bind(workspace).is_err());
        }
        let [state] = plan
            .scratch
            .bind(Some(WorkspaceView::new(
                nxrt_ep_api::DevicePtrMut(0x1000usize as *mut c_void),
                bytes,
            )))
            .unwrap();
        assert_eq!(state.bytes(), bytes);
    }
}
