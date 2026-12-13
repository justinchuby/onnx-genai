//! Device-side token sampling for captured decode.
//!
//! In the captured decode loop the model's `logits [1, 1, vocab]` output is the
//! only tensor we need to reduce to a single winning token id. When the logits
//! buffer is CPU-allocated, ORT copies the entire vocabulary (e.g. 151,936 f16 =
//! ~300 KiB) host-side every token inside `RunWithBinding`, and we then sample on
//! the host. onnxruntime-genai avoids this by keeping logits on the GPU and
//! reducing them with custom CUDA kernels; this module does the same.
//! [`DeviceSampler`] is the extension point for compute backends;
//! [`CudaSampler`] provides the CUDA implementation.
//!
//! The sampler applies the device-portable pipeline — temperature, top-k, top-p,
//! min-p, then greedy (argmax) or categorical selection — entirely on the device
//! pointer, copying back only the 4-byte token id(s). History-dependent
//! processors (repetition/frequency/presence penalties, grammar constraints,
//! stop sequences) and logprobs remain host-side; [`DeviceSampler::copy_row_to_host`]
//! serves those by copying the full row on demand.
//!
//! ## Context sharing
//!
//! [`cudarc::driver::CudaContext::new`] *retains the primary context* of the
//! device (`cuDevicePrimaryCtxRetain`), which is the very context ORT's built-in
//! CUDA EP drives. Device pointers are therefore valid across both, so the
//! kernels can read ORT's logits allocation directly with no cross-context copy
//! (unlike `OrtApi::CopyTensors`, which has no data-transfer path for the
//! built-in CUDA EP).
//!
//! ## Correctness
//!
//! The greedy (argmax) kernel matches the host reference argmax used elsewhere in
//! the crate: maximum value, **NaNs ignored**, **lowest index wins ties**, and
//! index `0` for an all-NaN (or empty) row. f16/bf16 are decoded to f32 with pure
//! integer bit math so the NVRTC source needs no `<cuda_fp16.h>` (keeping it
//! self-contained and header-free).

use std::sync::Mutex;

use cudarc::driver::sys::CUdeviceptr;
use cudarc::driver::{CudaContext, CudaFunction, CudaStream, LaunchConfig, PushKernelArg};

use crate::error::{OrtError, Result};
use onnx_genai_model_io::DataType;

use crate::decode::DeviceSampleParams;

/// Device-side token selection over logits that remain in device memory.
///
/// Compute backends implement this interface to reduce `[rows, vocab]` logits to
/// one token id per row — applying temperature/top-k/top-p/min-p and the final
/// greedy or categorical pick — without copying the full vocabulary to the host.
pub(crate) trait DeviceSampler: Send {
    /// Argmax each contiguous `vocab`-element row in the device logits buffer,
    /// returning one token id per row in a single launch.
    fn argmax_rows(
        &self,
        dtype: DataType,
        ptr_addr: usize,
        rows: usize,
        vocab: usize,
    ) -> Result<Vec<u32>>;

    /// Select one token id per row from the device logits buffer at `ptr_addr`,
    /// applying `params` on-device.
    fn sample(
        &self,
        dtype: DataType,
        ptr_addr: usize,
        rows: usize,
        vocab: usize,
        params: &DeviceSampleParams,
    ) -> Result<Vec<u32>>;

    /// Select a single token id from one `vocab`-element row at `ptr_addr`.
    ///
    /// This is the captured single-token decode hot path: implementations should
    /// avoid per-call heap allocation. The default forwards to [`Self::sample`]
    /// for backends that do not specialise the single-row case.
    fn sample_one(
        &self,
        dtype: DataType,
        ptr_addr: usize,
        vocab: usize,
        params: &DeviceSampleParams,
    ) -> Result<u32> {
        let ids = self.sample(dtype, ptr_addr, 1, vocab, params)?;
        ids.first()
            .copied()
            .ok_or_else(|| OrtError::Cuda("device sampler returned no token for single row".into()))
    }

    fn copy_row_to_host(
        &self,
        dtype: DataType,
        ptr_addr: usize,
        len: usize,
        dst: &mut [u8],
    ) -> Result<()>;

    fn name(&self) -> &str;
}

/// Threads per block. One block reduces the whole row via a grid-stride loop
/// then a shared-memory tree reduction, so this is also the shared-array width.
pub(crate) const BLOCK: u32 = 1024;

/// NVRTC source: three argmax entry points (f16 / bf16 / f32). Each launches
/// **one block per row** (`blockIdx.x` selects the row) and reduces that row's
/// `vocab` contiguous elements to the index of its maximum, ignoring NaN and
/// breaking ties toward the lowest index, writing index 0 when nothing is valid.
/// Handling `rows > 1` lets speculative decoding argmax every verified position
/// (`logits [1, N, vocab]`) in a single launch, not just the final token.
pub(crate) const ARGMAX_SRC: &str = r#"
#define BLOCK 1024

// binary16 -> f32 via pure integer bit math (no <cuda_fp16.h> dependency).
__device__ __forceinline__ float h2f(unsigned short h) {
    unsigned int s = ((unsigned int)(h & 0x8000u)) << 16;
    unsigned int e = (h >> 10) & 0x1Fu;
    unsigned int m = h & 0x3FFu;
    unsigned int out;
    if (e == 0u) {
        if (m == 0u) {
            out = s;
        } else {
            e = 1u;
            while ((m & 0x400u) == 0u) { m <<= 1; e--; }
            m &= 0x3FFu;
            out = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 0x1Fu) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    return __int_as_float((int)out);
}

// bfloat16 -> f32: high 16 bits of the f32.
__device__ __forceinline__ float bf2f(unsigned short h) {
    return __int_as_float((int)(((unsigned int)h) << 16));
}

__device__ __forceinline__ void block_reduce_argmax(float best, int bidx, int* out, int row) {
    __shared__ float sval[BLOCK];
    __shared__ int   sidx[BLOCK];
    int tid = threadIdx.x;
    sval[tid] = best;
    sidx[tid] = bidx;
    __syncthreads();
    for (int off = BLOCK >> 1; off > 0; off >>= 1) {
        if (tid < off) {
            float ov = sval[tid + off];
            int   oi = sidx[tid + off];
            float cv = sval[tid];
            int   ci = sidx[tid];
            if (ov > cv || (ov == cv && oi < ci)) {
                sval[tid] = ov;
                sidx[tid] = oi;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[row] = (sidx[0] == 0x7fffffff) ? 0 : sidx[0];
    }
}

// ---------------------------------------------------------------------------
// Split (two-stage) argmax.
//
// The single-launch kernels above give each row exactly one block, so one row's
// reduction reads the whole row through one SM. For decode-sized vocabularies
// (2e5 logits = 0.8 MB) that caps the scan at a single SM's read bandwidth. The
// kernels below split each row across `parts` blocks, reduce each part to one
// (value, index) pair, and join the pairs in a second launch. The combine rule
// is bit-identical to `block_reduce_argmax` (NaN never enters, ties resolve to
// the lowest index, an all-NaN/empty row yields index 0), so the split path is
// an exact drop-in for the single-launch path.
// ---------------------------------------------------------------------------

__device__ __forceinline__ void warp_reduce_argmax(float& v, int& i) {
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xffffffffu, v, off);
        int   oi = __shfl_down_sync(0xffffffffu, i, off);
        if (ov > v || (ov == v && oi < i)) { v = ov; i = oi; }
    }
}

// Reduce one block's (value, index) candidates and write the winner to
// `*oval` / `*oidx`. Warp shuffles first, then a single warp joins the
// per-warp winners: 6 reduction steps instead of the 10 shared-memory
// rounds of `block_reduce_argmax`.
__device__ __forceinline__ void block_reduce_pair(float v, int i, float* oval, int* oidx) {
    __shared__ float sv[BLOCK / 32];
    __shared__ int   si[BLOCK / 32];
    const float NEG_INF = __int_as_float(0xff800000);
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    warp_reduce_argmax(v, i);
    if (lane == 0) { sv[warp] = v; si[warp] = i; }
    __syncthreads();
    if (warp == 0) {
        int warps = (int)(blockDim.x >> 5);
        v = (lane < warps) ? sv[lane] : NEG_INF;
        i = (lane < warps) ? si[lane] : 0x7fffffff;
        warp_reduce_argmax(v, i);
        if (lane == 0) { *oval = v; *oidx = i; }
    }
}

// `blockIdx.x` selects the part, `blockIdx.y` the row. Each block strides its
// row with `parts * BLOCK`, starting at `part * BLOCK + threadIdx.x`, so the
// whole grid walks the row in fully coalesced order.
#define SPLIT_BODY(CONV, T)                                                        \
    int row  = blockIdx.y;                                                         \
    int part = blockIdx.x;                                                         \
    if (row >= rows) return;                                                       \
    const T* r = x + (size_t)row * (size_t)vocab;                                  \
    const float NEG_INF = __int_as_float(0xff800000);                              \
    float best = NEG_INF;                                                          \
    int   bidx = 0x7fffffff;                                                       \
    int stride = parts * BLOCK;                                                    \
    for (int i = part * BLOCK + threadIdx.x; i < vocab; i += stride) {             \
        float v = CONV(r[i]);                                                      \
        if (v == v && (v > best || (v == best && i < bidx))) { best = v; bidx = i; }\
    }                                                                              \
    block_reduce_pair(best, bidx, &pval[row * parts + part], &pidx[row * parts + part]);

#define IDENT(v) (v)

extern "C" __global__ void argmax_part_f16(const unsigned short* x, int rows, int vocab,
                                           int parts, float* pval, int* pidx) {
    SPLIT_BODY(h2f, unsigned short)
}

extern "C" __global__ void argmax_part_bf16(const unsigned short* x, int rows, int vocab,
                                            int parts, float* pval, int* pidx) {
    SPLIT_BODY(bf2f, unsigned short)
}

extern "C" __global__ void argmax_part_f32(const float* x, int rows, int vocab,
                                           int parts, float* pval, int* pidx) {
    SPLIT_BODY(IDENT, float)
}

// As `argmax_join`, but writing ONNX ArgMax's `int64` output type.
extern "C" __global__ void argmax_join_i64(const float* pval, const int* pidx,
                                           int rows, int parts, long long* out) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float NEG_INF = __int_as_float(0xff800000);
    float best = NEG_INF;
    int   bidx = 0x7fffffff;
    for (int p = threadIdx.x; p < parts; p += BLOCK) {
        float v = pval[row * parts + p];
        int   i = pidx[row * parts + p];
        if (i != 0x7fffffff && (v > best || (v == best && i < bidx))) { best = v; bidx = i; }
    }
    __shared__ float ov;
    __shared__ int   oi;
    block_reduce_pair(best, bidx, &ov, &oi);
    __syncthreads();
    if (threadIdx.x == 0) {
        out[row] = (oi == 0x7fffffff) ? 0LL : (long long)oi;
    }
}

// One block per row joins that row's `parts` partial winners.
extern "C" __global__ void argmax_join(const float* pval, const int* pidx,
                                       int rows, int parts, int* out) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float NEG_INF = __int_as_float(0xff800000);
    float best = NEG_INF;
    int   bidx = 0x7fffffff;
    for (int p = threadIdx.x; p < parts; p += BLOCK) {
        float v = pval[row * parts + p];
        int   i = pidx[row * parts + p];
        if (i != 0x7fffffff && (v > best || (v == best && i < bidx))) { best = v; bidx = i; }
    }
    __shared__ float ov;
    __shared__ int   oi;
    block_reduce_pair(best, bidx, &ov, &oi);
    __syncthreads();
    if (threadIdx.x == 0) {
        out[row] = (oi == 0x7fffffff) ? 0 : oi;
    }
}

extern "C" __global__ void argmax_f16(const unsigned short* x, int rows, int vocab, int* out) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const unsigned short* r = x + (size_t)row * (size_t)vocab;
    const float NEG_INF = __int_as_float(0xff800000);
    float best = NEG_INF;
    int   bidx = 0x7fffffff;
    for (int i = threadIdx.x; i < vocab; i += BLOCK) {
        float v = h2f(r[i]);
        if (v == v && (v > best || (v == best && i < bidx))) { best = v; bidx = i; }
    }
    block_reduce_argmax(best, bidx, out, row);
}

extern "C" __global__ void argmax_bf16(const unsigned short* x, int rows, int vocab, int* out) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const unsigned short* r = x + (size_t)row * (size_t)vocab;
    const float NEG_INF = __int_as_float(0xff800000);
    float best = NEG_INF;
    int   bidx = 0x7fffffff;
    for (int i = threadIdx.x; i < vocab; i += BLOCK) {
        float v = bf2f(r[i]);
        if (v == v && (v > best || (v == best && i < bidx))) { best = v; bidx = i; }
    }
    block_reduce_argmax(best, bidx, out, row);
}

extern "C" __global__ void argmax_f32(const float* x, int rows, int vocab, int* out) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* r = x + (size_t)row * (size_t)vocab;
    const float NEG_INF = __int_as_float(0xff800000);
    float best = NEG_INF;
    int   bidx = 0x7fffffff;
    for (int i = threadIdx.x; i < vocab; i += BLOCK) {
        float v = r[i];
        if (v == v && (v > best || (v == best && i < bidx))) { best = v; bidx = i; }
    }
    block_reduce_argmax(best, bidx, out, row);
}
"#;

/// NVRTC source: the non-greedy sampling pipeline (f16 / bf16 / f32), one block
/// per row (`blockIdx.x` selects the row). Each block runs the full device
/// pipeline over its `vocab` contiguous logits — temperature scaling, then the
/// host processor chain applied **sequentially** (top-k, then top-p renormalized
/// over the top-k survivors, then min-p), then a fresh-softmax inverse-CDF
/// categorical draw — writing the selected token id into `out[row]`. The stages
/// are composed from modular `__device__` helpers but issued as a single fixed
/// launch per dtype so the sequence stays stable for later CUDA-graph capture.
///
/// The filters are applied in the same order as the host `ProcessorChain`
/// (`TopKProcessor` -> `TopPProcessor` -> `MinPProcessor`), each masking pruned
/// logits to -inf so the next stage's softmax is renormalized over the current
/// survivors. This is required for parity: computing the three thresholds
/// independently over the full-vocab distribution and combining them selects a
/// different nucleus than the host (e.g. top_k=3, top_p=0.9 over
/// `[.505,.061,.040,10x.039]` keeps {0,1} on the host, not {0,1,2}). The argmax
/// token survives every filter, so the survivor set is always non-empty. f16/bf16
/// are decoded with pure integer bit math (no `<cuda_fp16.h>`), matching the
/// argmax kernels. The RNG value is applied per row (each row samples
/// independently with the same `rng`; see the Rust doc on multi-row handling).
const SAMPLE_SRC: &str = r#"
#define BLOCK 1024

__device__ __forceinline__ float h2f(unsigned short h) {
    unsigned int s = ((unsigned int)(h & 0x8000u)) << 16;
    unsigned int e = (h >> 10) & 0x1Fu;
    unsigned int m = h & 0x3FFu;
    unsigned int out;
    if (e == 0u) {
        if (m == 0u) {
            out = s;
        } else {
            e = 1u;
            while ((m & 0x400u) == 0u) { m <<= 1; e--; }
            m &= 0x3FFu;
            out = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 0x1Fu) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    return __int_as_float((int)out);
}

__device__ __forceinline__ float bf2f(unsigned short h) {
    return __int_as_float((int)(((unsigned int)h) << 16));
}

// Block-wide max reduction; returns the max to every thread (broadcast via s[0]).
__device__ __forceinline__ float blk_max(float v) {
    __shared__ float s[BLOCK];
    int t = threadIdx.x;
    s[t] = v;
    __syncthreads();
    for (int off = BLOCK >> 1; off > 0; off >>= 1) {
        if (t < off) { float o = s[t + off]; if (o > s[t]) s[t] = o; }
        __syncthreads();
    }
    float r = s[0];
    __syncthreads();
    return r;
}

// Block-wide sum reduction; returns the sum to every thread.
__device__ __forceinline__ float blk_sum(float v) {
    __shared__ float s[BLOCK];
    int t = threadIdx.x;
    s[t] = v;
    __syncthreads();
    for (int off = BLOCK >> 1; off > 0; off >>= 1) {
        if (t < off) { s[t] += s[t + off]; }
        __syncthreads();
    }
    float r = s[0];
    __syncthreads();
    return r;
}

// Candidate cardinalities must not round through f32 for large vocabularies.
__device__ __forceinline__ int blk_count(int v) {
    __shared__ int s[BLOCK];
    int t = threadIdx.x;
    s[t] = v;
    __syncthreads();
    for (int off = BLOCK >> 1; off > 0; off >>= 1) {
        if (t < off) { s[t] += s[t + off]; }
        __syncthreads();
    }
    int r = s[0];
    __syncthreads();
    return r;
}

// `w` holds temperature-scaled logits (NaN entries pre-set to -inf) and `m` is
// their max. It applies the host processor pipeline SEQUENTIALLY — top-k, then
// top-p (renormalized over the top-k survivors), then min-p — masking filtered
// entries to -inf in `w`, then performs a fresh-softmax inverse-CDF categorical
// draw over the survivors and writes the chosen token id into out[row].
//
// This mirrors the host exactly: `TopKProcessor` -> `TopPProcessor` ->
// `MinPProcessor` each recompute softmax over the CURRENT (already-masked)
// logits, so top-p and min-p operate on the renormalized post-top-k
// distribution rather than on independent thresholds over the full vocabulary.
__device__ void finish_row(float* w, int vocab, float m,
                           float divisor, int temp_last,
                           int top_k, float top_p, float min_p, float rng,
                           int* out, int row) {
    int tid = threadIdx.x;
    const float NEG_INF = __int_as_float(0xff800000);
    const float POS_INF = __int_as_float(0x7f800000);
    // All-NaN / empty / all-(-inf) row: match the argmax convention of index 0.
    if (m == NEG_INF) { if (tid == 0) out[row] = 0; return; }

    // +inf max: exp(z - m) = exp(+inf - +inf) = NaN would poison the softmax and
    // force token 0. The host categorical sampler instead sees a non-finite max
    // and falls back to greedy, selecting the LOWEST-INDEX +inf token. Reproduce
    // that here with a block-wide min-index reduction over the +inf entries.
    if (m == POS_INF) {
        __shared__ int smin[BLOCK];
        int lidx = 0x7fffffff;
        for (int i = tid; i < vocab; i += BLOCK) {
            if (w[i] == POS_INF && i < lidx) lidx = i;
        }
        smin[tid] = lidx;
        __syncthreads();
        for (int off = BLOCK >> 1; off > 0; off >>= 1) {
            if (tid < off) { int o = smin[tid + off]; if (o < smin[tid]) smin[tid] = o; }
            __syncthreads();
        }
        if (tid == 0) out[row] = (smin[0] == 0x7fffffff) ? 0 : smin[0];
        return;
    }

    // ---------- top-k: retain exactly k, resolving ties by lowest token id --
    // Walk distinct logits until the candidate count reaches k. The previous
    // count is the number strictly above the final threshold; only boundary
    // ties need a token-ordered pass, and only when they would exceed k.
    if (top_k > 0 && top_k < vocab) {
        float thr = POS_INF;
        int applied = 0;
        int above = 0;
        int count = 0;
        for (;;) {
            float lm = NEG_INF; // largest logit strictly below the current thr
            for (int i = tid; i < vocab; i += BLOCK) {
                float v = w[i];
                if (v < thr && v > lm) lm = v;
            }
            float cur = blk_max(lm);
            if (cur == NEG_INF) break; // no more distinct finite values
            thr = cur;
            applied = 1;
            int lc = 0;
            for (int i = tid; i < vocab; i += BLOCK) {
                if (w[i] >= thr) ++lc;
            }
            above = count;
            count = blk_count(lc);
            if (count >= top_k) break;
        }
        if (applied) {
            for (int i = tid; i < vocab; i += BLOCK) {
                if (w[i] < thr) w[i] = NEG_INF;
            }
            __syncthreads();
            if (count > top_k && tid == 0) {
                int remaining = top_k - above;
                for (int i = 0; i < vocab; ++i) {
                    if (w[i] == thr) {
                        if (remaining > 0) --remaining;
                        else w[i] = NEG_INF;
                    }
                }
            }
            __syncthreads();
        }
    }

    // ---------- top-p (nucleus) over the post-top-k renormalized distribution --
    // Host `TopPProcessor` recomputes softmax over the current logits, sorts the
    // probabilities descending, and keeps the smallest prefix whose cumulative
    // mass reaches top_p. Equivalent: keep prob >= p_thr, where p_thr is the
    // largest probability with cumulative(>= p_thr) >= top_p, found by bisecting
    // the cumulative mass. Applying this AFTER the top-k mask (so `S` is the
    // survivor sum) is what makes the device match the host.
    if (top_p < 1.0f) {
        float cutoff = (top_p > 0.0f) ? top_p : 0.0f;
        float le = 0.0f;
        for (int i = tid; i < vocab; i += BLOCK) {
            float z = w[i];
            le += (z == NEG_INF) ? 0.0f : expf(z - m);
        }
        float S = blk_sum(le);
        if (S > 0.0f) {
            float invS = 1.0f / S;
            float p_max = invS; // max prob = exp(0) * invS
            float lo = 0.0f, hi = p_max;
            for (int it = 0; it < 32; ++it) {
                float mid = 0.5f * (lo + hi);
                float loc = 0.0f;
                for (int i = tid; i < vocab; i += BLOCK) {
                    float z = w[i];
                    float p = (z == NEG_INF) ? 0.0f : expf(z - m) * invS;
                    if (p >= mid) loc += p;
                }
                float sm = blk_sum(loc);
                if (sm >= cutoff) lo = mid; else hi = mid;
            }
            for (int i = tid; i < vocab; i += BLOCK) {
                float z = w[i];
                if (z != NEG_INF) {
                    float p = expf(z - m) * invS;
                    if (p < lo) w[i] = NEG_INF;
                }
            }
            __syncthreads();
        }
    }

    // ---------- min-p over the post-top-p renormalized distribution -----------
    // Host `MinPProcessor` recomputes softmax over the current logits, takes
    // top_prob = 1/exp_sum (= max prob), and masks tokens with prob <
    // min(min_p, 1) * top_prob.
    if (min_p > 0.0f) {
        float le = 0.0f;
        for (int i = tid; i < vocab; i += BLOCK) {
            float z = w[i];
            le += (z == NEG_INF) ? 0.0f : expf(z - m);
        }
        float S = blk_sum(le);
        if (S > 0.0f) {
            float invS = 1.0f / S;
            float mp = (min_p < 1.0f) ? min_p : 1.0f;
            float thresh = mp * invS; // mp * top_prob
            for (int i = tid; i < vocab; i += BLOCK) {
                float z = w[i];
                if (z != NEG_INF) {
                    float p = expf(z - m) * invS;
                    if (p < thresh) w[i] = NEG_INF;
                }
            }
            __syncthreads();
        }
    }

    // ---------- temperature-last (llama.cpp default order) -------------------
    // When `temp_last != 0`, top-k / top-p / min-p ran on raw logits; now scale
    // surviving logits by `1 / divisor` before the final categorical softmax.
    if (temp_last != 0 && divisor != 1.0f) {
        float lmax = NEG_INF;
        for (int i = tid; i < vocab; i += BLOCK) {
            float z = w[i];
            if (z != NEG_INF) {
                z /= divisor;
                w[i] = z;
                if (z > lmax) lmax = z;
            }
        }
        m = blk_max(lmax);
        if (m == NEG_INF) { if (tid == 0) out[row] = 0; return; }
        if (m == POS_INF) {
            __shared__ int smin_t[BLOCK];
            int lidx = 0x7fffffff;
            for (int i = tid; i < vocab; i += BLOCK) {
                if (w[i] == POS_INF && i < lidx) lidx = i;
            }
            smin_t[tid] = lidx;
            __syncthreads();
            for (int off = BLOCK >> 1; off > 0; off >>= 1) {
                if (tid < off && smin_t[tid + off] < smin_t[tid]) smin_t[tid] = smin_t[tid + off];
                __syncthreads();
            }
            if (tid == 0) out[row] = (smin_t[0] == 0x7fffffff) ? 0 : smin_t[0];
            return;
        }
    }

    // ---------- final: fresh softmax over survivors + inverse-CDF draw --------
    // Mirrors host `sample_categorical` over the masked logits: recompute the
    // softmax weights, then walk in index order returning the first token whose
    // running cumulative mass exceeds `rng`. `target = rng * S` scales the draw
    // into the unnormalized survivor weight, so `acc > target` is exactly the
    // host's `rng < cumulative`.
    float le = 0.0f;
    for (int i = tid; i < vocab; i += BLOCK) {
        float z = w[i];
        le += (z == NEG_INF) ? 0.0f : expf(z - m);
    }
    float S = blk_sum(le);
    if (!(S > 0.0f)) { if (tid == 0) out[row] = 0; return; }
    if (tid == 0) {
        float target = rng * S;
        float acc = 0.0f;
        int chosen = -1;
        int last_survivor = -1;
        for (int i = 0; i < vocab; i++) {
            float z = w[i];
            if (z != NEG_INF) {
                float e = expf(z - m);
                last_survivor = i;
                acc += e;
                if (acc > target) { chosen = i; break; }
            }
        }
        // Float non-associativity: the sequential `acc` can fall just short of
        // the parallel `S`, so an extreme-tail `target` may leave `chosen` unset.
        // Fall back to the LAST survivor (mirrors the host oracle), never token 0
        // which may have been filtered out.
        out[row] = (chosen >= 0) ? chosen : (last_survivor >= 0 ? last_survivor : 0);
    }
}

extern "C" __global__ void sample_f16(const unsigned short* x, int rows, int vocab,
                                       float* work, float temperature, int top_k,
                                       float top_p, float min_p, float rng, int temp_last, int* out) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const unsigned short* r = x + (size_t)row * (size_t)vocab;
    float* w = work + (size_t)row * (size_t)vocab;
    const float NEG_INF = __int_as_float(0xff800000);
    float divisor = (temperature > 0.0f) ? temperature : 1.0f;
    float lmax = NEG_INF;
    for (int i = threadIdx.x; i < vocab; i += BLOCK) {
        float v = h2f(r[i]);
        if (v == v) {
            if (temp_last == 0) v /= divisor;
            w[i] = v;
            if (v > lmax) lmax = v;
        } else {
            w[i] = NEG_INF;
        }
    }
    float m = blk_max(lmax);
    finish_row(w, vocab, m, divisor, temp_last, top_k, top_p, min_p, rng, out, row);
}

extern "C" __global__ void sample_bf16(const unsigned short* x, int rows, int vocab,
                                        float* work, float temperature, int top_k,
                                        float top_p, float min_p, float rng, int temp_last, int* out) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const unsigned short* r = x + (size_t)row * (size_t)vocab;
    float* w = work + (size_t)row * (size_t)vocab;
    const float NEG_INF = __int_as_float(0xff800000);
    float divisor = (temperature > 0.0f) ? temperature : 1.0f;
    float lmax = NEG_INF;
    for (int i = threadIdx.x; i < vocab; i += BLOCK) {
        float v = bf2f(r[i]);
        if (v == v) {
            if (temp_last == 0) v /= divisor;
            w[i] = v;
            if (v > lmax) lmax = v;
        } else {
            w[i] = NEG_INF;
        }
    }
    float m = blk_max(lmax);
    finish_row(w, vocab, m, divisor, temp_last, top_k, top_p, min_p, rng, out, row);
}

extern "C" __global__ void sample_f32(const float* x, int rows, int vocab,
                                       float* work, float temperature, int top_k,
                                       float top_p, float min_p, float rng, int temp_last, int* out) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const float* r = x + (size_t)row * (size_t)vocab;
    float* w = work + (size_t)row * (size_t)vocab;
    const float NEG_INF = __int_as_float(0xff800000);
    float divisor = (temperature > 0.0f) ? temperature : 1.0f;
    float lmax = NEG_INF;
    for (int i = threadIdx.x; i < vocab; i += BLOCK) {
        float v = r[i];
        if (v == v) {
            if (temp_last == 0) v /= divisor;
            w[i] = v;
            if (v > lmax) lmax = v;
        } else {
            w[i] = NEG_INF;
        }
    }
    float m = blk_max(lmax);
    finish_row(w, vocab, m, divisor, temp_last, top_k, top_p, min_p, rng, out, row);
}
"#;

/// A compiled, ready-to-launch on-device sampler bound to device 0's primary
/// context. Cheap to hold; NVRTC compilation happens once at construction.
pub(crate) struct CudaSampler {
    ctx: std::sync::Arc<CudaContext>,
    stream: std::sync::Arc<CudaStream>,
    f_f16: CudaFunction,
    f_bf16: CudaFunction,
    f_f32: CudaFunction,
    /// Non-greedy sampling entry points (temperature/top-k/top-p/min-p +
    /// categorical draw), one per supported logits dtype.
    f_sample_f16: CudaFunction,
    f_sample_bf16: CudaFunction,
    f_sample_f32: CudaFunction,
    /// Split (two-stage) argmax entry points: per-part reduction plus the join.
    /// Used instead of `f_*` whenever a row is wide enough that a single block
    /// would bottleneck on one SM's read bandwidth (see [`argmax_parts`]).
    f_part_f16: CudaFunction,
    f_part_bf16: CudaFunction,
    f_part_f32: CudaFunction,
    f_join: CudaFunction,
    /// Reused device scratch holding one `i32` winning index per row. Guarded by
    /// `lock`; grown on demand for wider speculative-verification launches.
    out: Mutex<OutScratch>,
    /// Reused device `f32` scratch of `rows * vocab` slots used by the non-greedy
    /// pipeline to hold the intermediate scaled logits / probabilities. Grown on
    /// demand; guarded by its own `Mutex` (always locked after `out`).
    work: Mutex<WorkScratch>,
    /// Reused device scratch holding the split argmax's `rows * parts` partial
    /// `(value, index)` pairs. Guarded by its own `Mutex` (locked after `out`).
    parts: Mutex<PartScratch>,
}

/// Number of blocks the split argmax spreads one row over.
///
/// Zero means "row is too narrow to be worth splitting" and the caller uses the
/// single-launch kernel. Otherwise each block handles `>= ELEMS_PER_THREAD`
/// elements per thread, capped at [`MAX_PARTS`] so the join stays a single
/// block, and clamped so no block would run empty.
pub(crate) fn argmax_parts(vocab: usize) -> usize {
    const ELEMS_PER_THREAD: usize = 2;
    let per_block = BLOCK as usize * ELEMS_PER_THREAD;
    if vocab <= per_block {
        return 0;
    }
    vocab.div_ceil(per_block).min(MAX_PARTS)
}

/// Cap on split parts per row. The join kernel is a single block of [`BLOCK`]
/// threads, so any cap `<= BLOCK` keeps the join to one shared reduction.
const MAX_PARTS: usize = 256;

/// Growable device scratch for the split argmax's partial `(value, index)` pairs.
///
/// One allocation holds `cap` f32 values followed by `cap` i32 indices, so a
/// single `malloc`/`free` covers both halves and they stay mutually aligned.
struct PartScratch {
    ptr: CUdeviceptr,
    /// Capacity in pairs.
    cap: usize,
}

/// Growable device scratch for the per-row argmax indices.
struct OutScratch {
    ptr: CUdeviceptr,
    /// Capacity in `i32` slots.
    cap: usize,
}

/// Growable device `f32` scratch for the non-greedy sampling pipeline.
struct WorkScratch {
    ptr: CUdeviceptr,
    /// Capacity in `f32` slots.
    cap: usize,
}

// SAFETY: every device operation binds the primary context first and the shared
// `out` scratch is guarded by its `Mutex`, so the handle is safe to move/share
// across threads.
unsafe impl Send for CudaSampler {}
unsafe impl Sync for CudaSampler {}

impl CudaSampler {
    /// Initialise the primary context on device `ordinal`, compile the sampler
    /// module, and allocate the initial result scratch.
    pub(crate) fn new(ordinal: usize) -> Result<Self> {
        // cudarc's dynamic entry points panic when a library is absent. Probe
        // first so CPU-only hosts receive the ordinary capability error.
        // SAFETY: these probes only load/unload the driver/compiler libraries;
        // no device pointers or CUDA entry points are accessed.
        if !unsafe { cudarc::driver::sys::is_culib_present() } {
            return Err(OrtError::Cuda(format!(
                "device sampler on CUDA device {ordinal} requires the CUDA driver library, which could not be loaded; install a compatible NVIDIA driver or select host sampling"
            )));
        }
        // SAFETY: as above, this only probes the compiler shared library.
        if !unsafe { cudarc::nvrtc::sys::is_culib_present() } {
            return Err(OrtError::Cuda(format!(
                "device sampler on CUDA device {ordinal} requires the NVRTC library, which could not be loaded; install a compatible CUDA NVRTC library on the loader path or select host sampling"
            )));
        }
        let ctx = CudaContext::new(ordinal)
            .map_err(|e| OrtError::Cuda(format!("CudaContext::new({ordinal}): {e:?}")))?;
        let stream = ctx.default_stream();

        // Build and load device code the *driver* can actually accept. See
        // `load_kernels_for_device`: real-architecture SASS when this NVRTC can
        // emit it and the driver's CUDA major will load it, otherwise PTX when
        // this NVRTC's ISA is one the driver can JIT.
        let capability = compute_capability(&ctx)?;
        let module = load_kernels_for_device(&ctx, ARGMAX_SRC, "argmax", capability)?;
        let f_f16 = module
            .load_function("argmax_f16")
            .map_err(|e| OrtError::Cuda(format!("load argmax_f16: {e:?}")))?;
        let f_bf16 = module
            .load_function("argmax_bf16")
            .map_err(|e| OrtError::Cuda(format!("load argmax_bf16: {e:?}")))?;
        let f_f32 = module
            .load_function("argmax_f32")
            .map_err(|e| OrtError::Cuda(format!("load argmax_f32: {e:?}")))?;
        let f_part_f16 = module
            .load_function("argmax_part_f16")
            .map_err(|e| OrtError::Cuda(format!("load argmax_part_f16: {e:?}")))?;
        let f_part_bf16 = module
            .load_function("argmax_part_bf16")
            .map_err(|e| OrtError::Cuda(format!("load argmax_part_bf16: {e:?}")))?;
        let f_part_f32 = module
            .load_function("argmax_part_f32")
            .map_err(|e| OrtError::Cuda(format!("load argmax_part_f32: {e:?}")))?;
        let f_join = module
            .load_function("argmax_join")
            .map_err(|e| OrtError::Cuda(format!("load argmax_join: {e:?}")))?;

        // Second module: the non-greedy sampling pipeline.
        let sample_module = load_kernels_for_device(&ctx, SAMPLE_SRC, "sample", capability)?;
        let f_sample_f16 = sample_module
            .load_function("sample_f16")
            .map_err(|e| OrtError::Cuda(format!("load sample_f16: {e:?}")))?;
        let f_sample_bf16 = sample_module
            .load_function("sample_bf16")
            .map_err(|e| OrtError::Cuda(format!("load sample_bf16: {e:?}")))?;
        let f_sample_f32 = sample_module
            .load_function("sample_f32")
            .map_err(|e| OrtError::Cuda(format!("load sample_f32: {e:?}")))?;

        // SAFETY: primary context is current after `CudaContext::new`; we own
        // this allocation and free it in `Drop`.
        let ptr = unsafe { cudarc::driver::result::malloc_sync(4) }
            .map_err(|e| OrtError::Cuda(format!("alloc argmax scratch: {e:?}")))?;
        // SAFETY: same context; freed in `Drop`. Grown on first non-greedy call.
        let work_ptr = unsafe { cudarc::driver::result::malloc_sync(4) }
            .map_err(|e| OrtError::Cuda(format!("alloc sample scratch: {e:?}")))?;
        // SAFETY: same context; freed in `Drop`. Grown on the first split argmax.
        let part_ptr = unsafe { cudarc::driver::result::malloc_sync(8) }
            .map_err(|e| OrtError::Cuda(format!("alloc argmax part scratch: {e:?}")))?;

        Ok(Self {
            ctx,
            stream,
            f_f16,
            f_bf16,
            f_f32,
            f_sample_f16,
            f_sample_bf16,
            f_sample_f32,
            f_part_f16,
            f_part_bf16,
            f_part_f32,
            f_join,
            out: Mutex::new(OutScratch { ptr, cap: 1 }),
            work: Mutex::new(WorkScratch {
                ptr: work_ptr,
                cap: 1,
            }),
            parts: Mutex::new(PartScratch {
                ptr: part_ptr,
                cap: 1,
            }),
        })
    }
}

/// Argmax rows of a device-resident logits buffer, without staging them on the
/// host.
///
/// A caller holding a device tensor and wanting only the winning token id per
/// row is asking for four bytes back, not a vocabulary. Copying the buffer down
/// to argmax it on the host is the single largest per-token transfer in a
/// speculative proposal (≈300 KiB at vocab 151936 in f16), and it is entirely
/// avoidable: the same kernel the decode fast path already uses reads an ORT
/// device pointer directly.
///
/// `ptr_addr` must be a device pointer on `device` — [`Value::data_ptr_addr`]
/// of a value whose [`Value::is_host_resident`] is false. Ties resolve to the
/// lowest index and NaN is ignored, matching [`Value::argmax_last_row`], so a
/// caller can substitute one for the other without changing which token comes
/// out.
#[cfg(feature = "cuda")]
pub fn device_argmax_rows(
    device: usize,
    dtype: DataType,
    ptr_addr: usize,
    rows: usize,
    vocab: usize,
) -> Result<Vec<u32>> {
    CudaSampler::new(device)?.argmax_rows(dtype, ptr_addr, rows, vocab)
}

impl CudaSampler {
    /// Argmax each of `rows` contiguous `vocab`-element rows in the device buffer
    /// at `ptr_addr` (a device pointer, e.g. from
    /// [`crate::value::Value::data_ptr_addr`]), returning one token id per row.
    /// Synchronizes the context first so all of ORT's just-issued decode work
    /// (which wrote these logits) is visible to the kernel.
    pub(crate) fn argmax_rows(
        &self,
        dtype: DataType,
        ptr_addr: usize,
        rows: usize,
        vocab: usize,
    ) -> Result<Vec<u32>> {
        let mut idx = vec![0i32; rows];
        self.argmax_into(dtype, ptr_addr, rows, vocab, &mut idx, None)?;
        Ok(idx.into_iter().map(|v| v as u32).collect())
    }

    /// Argmax into a caller-owned `out_idx` slice (`len == rows`), avoiding the
    /// per-call heap allocation of [`Self::argmax_rows`]. The single-row captured
    /// decode path passes a stack `[i32; 1]`, so no token-selection allocation
    /// remains on the hot path.
    fn argmax_into(
        &self,
        dtype: DataType,
        ptr_addr: usize,
        rows: usize,
        vocab: usize,
        out_idx: &mut [i32],
        parts_override: Option<usize>,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        debug_assert_eq!(out_idx.len(), rows);
        let mut out = self.out.lock().expect("cuda argmax scratch poisoned");
        self.ctx
            .bind_to_thread()
            .map_err(|e| OrtError::Cuda(format!("bind context: {e:?}")))?;
        // ORT's CUDA EP synchronizes its compute stream at the end of each
        // `Run`, so this device-wide wait is a zero-cost correctness guard.
        cudarc::driver::result::ctx::synchronize()
            .map_err(|e| OrtError::Cuda(format!("ctx synchronize: {e:?}")))?;
        out.ensure(rows)?;

        let func = match dtype {
            DataType::Float16 => &self.f_f16,
            DataType::BFloat16 => &self.f_bf16,
            DataType::Float32 => &self.f_f32,
            other => {
                return Err(OrtError::Cuda(format!(
                    "device argmax unsupported logits dtype {other:?}"
                )));
            }
        };
        let x_ptr = ptr_addr as CUdeviceptr;
        let rows_i = i32::try_from(rows)
            .map_err(|_| OrtError::Cuda(format!("row count {rows} exceeds i32")))?;
        let vocab_i = i32::try_from(vocab)
            .map_err(|_| OrtError::Cuda(format!("vocab {vocab} exceeds i32")))?;
        let parts = parts_override.unwrap_or_else(|| argmax_parts(vocab));
        if parts > 1 {
            // Split path: `parts` blocks scan each row in parallel, then one
            // block per row joins the partial winners. Identical result to the
            // single-launch path; see the kernel comments.
            let split = match dtype {
                DataType::Float16 => &self.f_part_f16,
                DataType::BFloat16 => &self.f_part_bf16,
                _ => &self.f_part_f32,
            };
            let mut scratch = self.parts.lock().expect("cuda argmax parts poisoned");
            let pairs = rows
                .checked_mul(parts)
                .ok_or_else(|| OrtError::Cuda("argmax part count overflow".into()))?;
            scratch.ensure(pairs)?;
            let parts_i = parts as i32;
            let pval = scratch.ptr;
            let pidx = scratch.idx_ptr();
            let part_cfg = LaunchConfig {
                grid_dim: (parts_i as u32, rows_i as u32, 1),
                block_dim: (BLOCK, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = self.stream.launch_builder(split);
            builder
                .arg(&x_ptr)
                .arg(&rows_i)
                .arg(&vocab_i)
                .arg(&parts_i)
                .arg(&pval)
                .arg(&pidx);
            // SAFETY: `split` is the compiled per-part entry; the argument list
            // matches its (const T*, int, int, int, float*, int*) signature;
            // `x_ptr` covers `rows * vocab` elements and the scratch holds
            // `rows * parts` pairs.
            unsafe { builder.launch(part_cfg) }
                .map_err(|e| OrtError::Cuda(format!("launch argmax part: {e:?}")))?;
            let join_cfg = LaunchConfig {
                grid_dim: (rows_i as u32, 1, 1),
                block_dim: (BLOCK, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = self.stream.launch_builder(&self.f_join);
            builder
                .arg(&pval)
                .arg(&pidx)
                .arg(&rows_i)
                .arg(&parts_i)
                .arg(&out.ptr);
            // SAFETY: `f_join` matches (const float*, const int*, int, int, int*);
            // both scratch halves hold `rows * parts` live slots and `out.ptr`
            // holds `rows` i32 slots.
            unsafe { builder.launch(join_cfg) }
                .map_err(|e| OrtError::Cuda(format!("launch argmax join: {e:?}")))?;
        } else {
            let cfg = LaunchConfig {
                grid_dim: (rows_i as u32, 1, 1),
                block_dim: (BLOCK, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut builder = self.stream.launch_builder(func);
            builder.arg(&x_ptr).arg(&rows_i).arg(&vocab_i).arg(&out.ptr);
            // SAFETY: `func` is the compiled argmax entry; the argument list matches
            // its (const T*, int, int, int*) signature; `x_ptr` is a live device
            // buffer of `rows * vocab` elements and `out.ptr` holds `rows` i32 slots.
            unsafe { builder.launch(cfg) }
                .map_err(|e| OrtError::Cuda(format!("launch argmax: {e:?}")))?;
        }

        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out_idx.as_mut_ptr().cast::<u8>(), rows * 4) };
        // SAFETY: `out.ptr` holds `rows` live i32 slots; `bytes` covers them.
        unsafe { cudarc::driver::result::memcpy_dtoh_sync(bytes, out.ptr) }
            .map_err(|e| OrtError::Cuda(format!("copy argmax result: {e:?}")))?;
        self.stream
            .synchronize()
            .map_err(|e| OrtError::Cuda(format!("stream synchronize: {e:?}")))?;
        Ok(())
    }

    /// Non-greedy sampling: apply temperature, top-k, top-p, min-p and a final
    /// inverse-CDF categorical draw to each of `rows` contiguous `vocab`-element
    /// rows at `ptr_addr`, returning the sampled token id per row.
    ///
    /// Every row is sampled independently but with the **same** `rng_value`
    /// (there is one RNG scalar in [`DeviceSampleParams`]). For the usual decode
    /// case `rows == 1` this is exact; for speculative-decode verification
    /// (`rows > 1`) each verified position is still sampled from its own
    /// (correctly filtered/renormalized) distribution, just sharing the single
    /// draw value — a deliberate, documented simplification.
    pub(crate) fn sample_rows(
        &self,
        dtype: DataType,
        ptr_addr: usize,
        rows: usize,
        vocab: usize,
        params: &DeviceSampleParams,
    ) -> Result<Vec<u32>> {
        let mut idx = vec![0i32; rows];
        self.sample_into(dtype, ptr_addr, rows, vocab, params, &mut idx)?;
        Ok(idx.into_iter().map(|v| v as u32).collect())
    }

    /// Sample into a caller-owned `out_idx` slice (`len == rows`), avoiding the
    /// per-call heap allocation of [`Self::sample_rows`]; see [`Self::argmax_into`].
    fn sample_into(
        &self,
        dtype: DataType,
        ptr_addr: usize,
        rows: usize,
        vocab: usize,
        params: &DeviceSampleParams,
        out_idx: &mut [i32],
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if vocab == 0 {
            return Err(OrtError::Cuda("device sample requires vocab > 0".into()));
        }
        debug_assert_eq!(out_idx.len(), rows);
        let mut out = self.out.lock().expect("cuda sample out scratch poisoned");
        let mut work = self.work.lock().expect("cuda sample work scratch poisoned");
        self.ctx
            .bind_to_thread()
            .map_err(|e| OrtError::Cuda(format!("bind context: {e:?}")))?;
        cudarc::driver::result::ctx::synchronize()
            .map_err(|e| OrtError::Cuda(format!("ctx synchronize: {e:?}")))?;
        out.ensure(rows)?;
        let work_slots = rows
            .checked_mul(vocab)
            .ok_or_else(|| OrtError::Cuda("sample scratch size overflow".into()))?;
        work.ensure(work_slots)?;

        let func = match dtype {
            DataType::Float16 => &self.f_sample_f16,
            DataType::BFloat16 => &self.f_sample_bf16,
            DataType::Float32 => &self.f_sample_f32,
            other => {
                return Err(OrtError::Cuda(format!(
                    "device sample unsupported logits dtype {other:?}"
                )));
            }
        };
        let x_ptr = ptr_addr as CUdeviceptr;
        let rows_i = i32::try_from(rows)
            .map_err(|_| OrtError::Cuda(format!("row count {rows} exceeds i32")))?;
        let vocab_i = i32::try_from(vocab)
            .map_err(|_| OrtError::Cuda(format!("vocab {vocab} exceeds i32")))?;
        let temperature = params.temperature;
        // Clamp `top_k` into `[0, vocab]` (the kernel treats `>= vocab` as
        // disabled) and into i32 range.
        let top_k_i = i32::try_from(params.top_k.min(vocab)).unwrap_or(i32::MAX);
        let top_p = params.top_p;
        let min_p = params.min_p;
        // Keep the draw strictly < 1.0 so the inverse-CDF always selects a token.
        let rng = if params.rng_value.is_nan() || params.rng_value < 0.0 {
            0.0
        } else if params.rng_value >= 1.0 {
            f32::from_bits(0x3f7f_ffff) // largest f32 < 1.0
        } else {
            params.rng_value
        };
        let temp_last_i: i32 = i32::from(params.temperature_last);
        let cfg = LaunchConfig {
            grid_dim: (rows_i as u32, 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut builder = self.stream.launch_builder(func);
        builder
            .arg(&x_ptr)
            .arg(&rows_i)
            .arg(&vocab_i)
            .arg(&work.ptr)
            .arg(&temperature)
            .arg(&top_k_i)
            .arg(&top_p)
            .arg(&min_p)
            .arg(&rng)
            .arg(&temp_last_i)
            .arg(&out.ptr);
        // SAFETY: `func` is the compiled sample entry; the argument list matches
        // its (const T*, int, int, float*, float, int, float, float, float, int*)
        // signature; `x_ptr` is a live `rows * vocab` device buffer, `work.ptr`
        // holds `rows * vocab` f32 slots and `out.ptr` holds `rows` i32 slots.
        unsafe { builder.launch(cfg) }
            .map_err(|e| OrtError::Cuda(format!("launch sample: {e:?}")))?;

        let bytes =
            unsafe { std::slice::from_raw_parts_mut(out_idx.as_mut_ptr().cast::<u8>(), rows * 4) };
        // SAFETY: `out.ptr` holds `rows` live i32 slots; `bytes` covers them.
        unsafe { cudarc::driver::result::memcpy_dtoh_sync(bytes, out.ptr) }
            .map_err(|e| OrtError::Cuda(format!("copy sample result: {e:?}")))?;
        self.stream
            .synchronize()
            .map_err(|e| OrtError::Cuda(format!("stream synchronize: {e:?}")))?;
        Ok(())
    }

    /// Single-row token selection for the captured decode hot path. Reads the
    /// winning id into a stack `[i32; 1]` and returns it as a scalar, so a decode
    /// step performs **no** token-selection heap allocation (neither the `i32`
    /// index vec nor the returned `u32` vec of the multi-row path).
    pub(crate) fn sample_one(
        &self,
        dtype: DataType,
        ptr_addr: usize,
        vocab: usize,
        params: &DeviceSampleParams,
    ) -> Result<u32> {
        let mut idx = [0i32; 1];
        if params.greedy {
            self.argmax_into(dtype, ptr_addr, 1, vocab, &mut idx, None)?;
        } else {
            self.sample_into(dtype, ptr_addr, 1, vocab, params, &mut idx)?;
        }
        Ok(idx[0] as u32)
    }
}

impl DeviceSampler for CudaSampler {
    fn argmax_rows(
        &self,
        dtype: DataType,
        ptr_addr: usize,
        rows: usize,
        vocab: usize,
    ) -> Result<Vec<u32>> {
        CudaSampler::argmax_rows(self, dtype, ptr_addr, rows, vocab)
    }

    fn sample(
        &self,
        dtype: DataType,
        ptr_addr: usize,
        rows: usize,
        vocab: usize,
        params: &DeviceSampleParams,
    ) -> Result<Vec<u32>> {
        // Greedy is exact via argmax and ignores every monotonic filter
        // (temperature/top-k/top-p/min-p never move the maximum).
        if params.greedy {
            return DeviceSampler::argmax_rows(self, dtype, ptr_addr, rows, vocab);
        }
        // Non-greedy: temperature/top-k/top-p/min-p + categorical draw on-device.
        self.sample_rows(dtype, ptr_addr, rows, vocab, params)
    }

    fn sample_one(
        &self,
        dtype: DataType,
        ptr_addr: usize,
        vocab: usize,
        params: &DeviceSampleParams,
    ) -> Result<u32> {
        // Greedy and non-greedy both dispatch through the allocation-free scalar
        // path (stack `[i32; 1]`, no returned `Vec`).
        CudaSampler::sample_one(self, dtype, ptr_addr, vocab, params)
    }

    /// Copy a `len`-element device row of `dtype` at `ptr_addr` into `dst`
    /// (host), for the non-greedy path that still needs the full vocabulary.
    /// Synchronizes the context first so ORT's writes are visible.
    fn copy_row_to_host(
        &self,
        dtype: DataType,
        ptr_addr: usize,
        len: usize,
        dst: &mut [u8],
    ) -> Result<()> {
        let _guard = self.out.lock().expect("cuda argmax scratch poisoned");
        self.ctx
            .bind_to_thread()
            .map_err(|e| OrtError::Cuda(format!("bind context: {e:?}")))?;
        cudarc::driver::result::ctx::synchronize()
            .map_err(|e| OrtError::Cuda(format!("ctx synchronize: {e:?}")))?;
        let want = len
            .checked_mul(dtype_size(dtype)?)
            .ok_or_else(|| OrtError::Cuda("logits byte size overflow".into()))?;
        if dst.len() != want {
            return Err(OrtError::Cuda(format!(
                "device logits copy expected {want} bytes, got {}",
                dst.len()
            )));
        }
        // SAFETY: `ptr_addr` is a live device row of `want` bytes; `dst` matches.
        unsafe { cudarc::driver::result::memcpy_dtoh_sync(dst, ptr_addr as CUdeviceptr) }
            .map_err(|e| OrtError::Cuda(format!("copy logits to host: {e:?}")))?;
        self.stream
            .synchronize()
            .map_err(|e| OrtError::Cuda(format!("stream synchronize: {e:?}")))
    }

    fn name(&self) -> &str {
        "cuda_sampler"
    }
}

impl PartScratch {
    /// Device pointer to the `i32` index half, which follows the `f32` value
    /// half. Both halves are `cap` entries, so the index half starts at
    /// `cap * 4` bytes and inherits the allocation's alignment.
    fn idx_ptr(&self) -> CUdeviceptr {
        self.ptr + (self.cap * 4) as CUdeviceptr
    }

    /// Ensure the scratch can hold `pairs` `(f32, i32)` partial results.
    ///
    /// Allocate-new-first, then free-old-and-swap only after the new allocation
    /// succeeds, so a failed `malloc_sync` leaves the existing buffer live and
    /// neither a retry nor `Drop` can double-free.
    fn ensure(&mut self, pairs: usize) -> Result<()> {
        if pairs <= self.cap {
            return Ok(());
        }
        let bytes = pairs
            .checked_mul(8)
            .ok_or_else(|| OrtError::Cuda("argmax part scratch size overflow".into()))?;
        // SAFETY: primary context is current (caller bound it); we own the result.
        let new_ptr = unsafe { cudarc::driver::result::malloc_sync(bytes) }
            .map_err(|e| OrtError::Cuda(format!("grow argmax part scratch: {e:?}")))?;
        let old_ptr = self.ptr;
        self.ptr = new_ptr;
        self.cap = pairs;
        // SAFETY: `old_ptr` came from `malloc_sync` and is no longer referenced.
        let _ = unsafe { cudarc::driver::result::free_sync(old_ptr) };
        Ok(())
    }
}

impl OutScratch {
    /// Ensure the scratch can hold `rows` i32 indices, reallocating if needed.
    ///
    /// Allocate-new-first, then free-old-and-swap only after the new allocation
    /// succeeds. If `malloc_sync` fails, `self.ptr`/`self.cap` are left pointing
    /// at the still-live existing buffer and the error is propagated, so neither
    /// a retry nor `Drop` can double-free or dereference freed memory.
    fn ensure(&mut self, rows: usize) -> Result<()> {
        if rows <= self.cap {
            return Ok(());
        }
        let bytes = rows
            .checked_mul(4)
            .ok_or_else(|| OrtError::Cuda("argmax scratch size overflow".into()))?;
        // SAFETY: primary context is current (caller bound it); we own the result.
        let new_ptr = unsafe { cudarc::driver::result::malloc_sync(bytes) }
            .map_err(|e| OrtError::Cuda(format!("grow argmax scratch: {e:?}")))?;
        // New allocation succeeded: release the old buffer and adopt the new one.
        let old_ptr = self.ptr;
        self.ptr = new_ptr;
        self.cap = rows;
        // SAFETY: `old_ptr` came from `malloc_sync` and is no longer referenced.
        let _ = unsafe { cudarc::driver::result::free_sync(old_ptr) };
        Ok(())
    }
}

impl WorkScratch {
    /// Ensure the scratch can hold `slots` f32 values, reallocating if needed.
    ///
    /// Allocate-new-first, then free-old-and-swap only after the new allocation
    /// succeeds (see [`OutScratch::ensure`] for the memory-safety rationale). On
    /// failure the existing buffer is left intact and the error is propagated.
    fn ensure(&mut self, slots: usize) -> Result<()> {
        if slots <= self.cap {
            return Ok(());
        }
        let bytes = slots
            .checked_mul(4)
            .ok_or_else(|| OrtError::Cuda("sample scratch size overflow".into()))?;
        // SAFETY: primary context is current (caller bound it); we own the result.
        let new_ptr = unsafe { cudarc::driver::result::malloc_sync(bytes) }
            .map_err(|e| OrtError::Cuda(format!("grow sample scratch: {e:?}")))?;
        // New allocation succeeded: release the old buffer and adopt the new one.
        let old_ptr = self.ptr;
        self.ptr = new_ptr;
        self.cap = slots;
        // SAFETY: `old_ptr` came from `malloc_sync` and is no longer referenced.
        let _ = unsafe { cudarc::driver::result::free_sync(old_ptr) };
        Ok(())
    }
}

impl Drop for CudaSampler {
    fn drop(&mut self) {
        // Best-effort free of the scratch; ignore errors during teardown.
        if self.ctx.bind_to_thread().is_ok() {
            if let Ok(out) = self.out.lock() {
                // SAFETY: `out.ptr` came from `malloc_sync` and is freed once here.
                let _ = unsafe { cudarc::driver::result::free_sync(out.ptr) };
            }
            if let Ok(work) = self.work.lock() {
                // SAFETY: `work.ptr` came from `malloc_sync` and is freed once here.
                let _ = unsafe { cudarc::driver::result::free_sync(work.ptr) };
            }
            if let Ok(parts) = self.parts.lock() {
                // SAFETY: `parts.ptr` came from `malloc_sync` and is freed once here.
                let _ = unsafe { cudarc::driver::result::free_sync(parts.ptr) };
            }
        }
    }
}

/// `compute_XY` string for the device's CUDA compute capability.
/// A device's compute capability as `(major, minor)`.
pub(crate) fn compute_capability(ctx: &CudaContext) -> Result<(i32, i32)> {
    use cudarc::driver::sys::CUdevice_attribute;
    let major = ctx
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR)
        .map_err(|e| OrtError::Cuda(format!("query CC major: {e:?}")))?;
    let minor = ctx
        .attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR)
        .map_err(|e| OrtError::Cuda(format!("query CC minor: {e:?}")))?;
    Ok((major, minor))
}

/// NVRTC's `--gpu-architecture` flag for a compute capability.
///
/// A *real* architecture (`sm_90`) lets NVRTC emit SASS the driver loads
/// directly. A *virtual* one (`compute_90`) can only produce PTX, which the
/// driver has to JIT — and a driver only understands PTX from a toolkit at most
/// as new as itself.
fn arch_flag(kind: DeviceCode, major: i32, minor: i32) -> String {
    match kind {
        DeviceCode::Cubin => format!("--gpu-architecture=sm_{major}{minor}"),
        DeviceCode::Ptx => format!("--gpu-architecture=compute_{major}{minor}"),
    }
}

/// Whether a driver can JIT PTX emitted by an NVRTC of the given version.
///
/// CUDA guarantees a driver accepts PTX from its own toolkit and older ones, so
/// this is simply "NVRTC is not newer than the driver's toolkit".
fn ptx_jit_supported(nvrtc: (i32, i32), driver_toolkit: (i32, i32)) -> bool {
    nvrtc <= driver_toolkit
}

/// The newest CUDA toolkit this driver can consume, as `(major, minor)`.
fn driver_toolkit_version() -> Result<(i32, i32)> {
    let mut version = 0;
    // SAFETY: `version` is a valid out-parameter for the documented driver ABI.
    let status = unsafe { cudarc::driver::sys::cuDriverGetVersion(&mut version) };
    if status != cudarc::driver::sys::CUresult::CUDA_SUCCESS {
        return Err(OrtError::Cuda(format!(
            "cuDriverGetVersion failed: {status:?}"
        )));
    }
    Ok(decode_driver_version(version))
}

/// Decode `cuDriverGetVersion`'s integer into the `(major, minor)` CUDA
/// toolkit it supports. The driver reports `1000 * major + 10 * minor`.
fn decode_driver_version(version: i32) -> (i32, i32) {
    (version / 1000, (version % 1000) / 10)
}

/// The NVRTC actually loaded into this process, as `(major, minor)`.
fn nvrtc_version() -> Result<(i32, i32)> {
    let (mut major, mut minor) = (0, 0);
    // SAFETY: both are valid out-parameters for the documented NVRTC ABI.
    let status = unsafe { cudarc::nvrtc::sys::nvrtcVersion(&mut major, &mut minor) };
    if status != cudarc::nvrtc::sys::nvrtcResult::NVRTC_SUCCESS {
        return Err(OrtError::Cuda(format!("nvrtcVersion failed: {status:?}")));
    }
    Ok((major, minor))
}

/// Which form of device code a module was built as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DeviceCode {
    /// Real-architecture SASS. The driver loads it as-is: no JIT, so the
    /// toolkit that produced it does not have to be one the driver knows.
    Cubin,
    /// Virtual-architecture PTX. The driver must JIT it, which only works when
    /// the producing toolkit is no newer than the driver.
    Ptx,
}

/// Build the kernels in `source` for this device and load them.
///
/// Compilation and loading are one operation because only loading can tell us
/// that an image this machine happily produced is one its driver refuses. The
/// candidates are tried in order and every rejection is remembered, so a machine
/// that can run neither gets a single error naming the device, the NVRTC and the
/// driver rather than a bare `CUDA_ERROR_*` from whichever step failed:
///
/// 1. **SASS for the device's real architecture**, when this NVRTC can emit it
///    and its CUDA major is one the driver loads. Nothing is JIT compiled, so a
///    newer NVRTC *minor* than the driver is harmless.
/// 2. **PTX for the matching virtual architecture**, when this NVRTC is not
///    newer than the driver's toolkit. Emitting PTX the driver cannot parse
///    produces `CUDA_ERROR_UNSUPPORTED_PTX_VERSION` at load.
///
/// It never silently degrades to a host path: the caller asked for device
/// sampling, and quietly not doing it would turn a configuration problem into a
/// performance mystery.
fn load_kernels_for_device(
    ctx: &std::sync::Arc<CudaContext>,
    source: &str,
    name: &str,
    (major, minor): (i32, i32),
) -> Result<std::sync::Arc<cudarc::driver::CudaModule>> {
    let nvrtc = nvrtc_version()?;
    let driver = driver_toolkit_version()?;
    let mut rejected: Vec<String> = Vec::new();

    if cubin_supported(nvrtc, driver) {
        match compile_cubin(source, arch_flag(DeviceCode::Cubin, major, minor)) {
            Ok(cubin) => {
                let bytes = cubin.len();
                match ctx.load_module(cudarc::nvrtc::Ptx::from_binary(cubin)) {
                    Ok(module) => {
                        tracing::debug!(
                            kernel = name,
                            arch = format!("sm_{major}{minor}"),
                            bytes,
                            "compiled sampler kernels to real-architecture SASS"
                        );
                        return Ok(module);
                    }
                    // Reachable if a compatibility rule this code does not model
                    // makes the driver reject an image NVRTC accepted. PTX may
                    // still work, so this is a rejection to record, not an exit.
                    Err(error) => rejected.push(format!(
                        "the driver refused the sm_{major}{minor} SASS this NVRTC produced ({error:?})"
                    )),
                }
            }
            Err(error) => {
                rejected.push(format!(
                    "NVRTC could not emit sm_{major}{minor} SASS ({error})"
                ));
            }
        }
    } else if nvrtc < FIRST_NVRTC_WITH_CUBIN {
        rejected.push(format!(
            "NVRTC {}.{} predates nvrtcGetCUBIN (CUDA {}.{}) and cannot emit SASS",
            nvrtc.0, nvrtc.1, FIRST_NVRTC_WITH_CUBIN.0, FIRST_NVRTC_WITH_CUBIN.1
        ));
    } else {
        rejected.push(format!(
            "NVRTC {}.{} is a newer CUDA major than the CUDA {}.{} this driver supports, so its SASS would be rejected at load",
            nvrtc.0, nvrtc.1, driver.0, driver.1
        ));
    }

    if ptx_jit_supported(nvrtc, driver) {
        let opts = cudarc::nvrtc::CompileOptions {
            options: vec![arch_flag(DeviceCode::Ptx, major, minor)],
            ..Default::default()
        };
        match cudarc::nvrtc::compile_ptx_with_opts(source, opts) {
            Ok(ptx) => match ctx.load_module(ptx) {
                Ok(module) => {
                    tracing::debug!(
                        kernel = name,
                        arch = format!("compute_{major}{minor}"),
                        "compiled sampler kernels to PTX; the driver JIT compiled them"
                    );
                    return Ok(module);
                }
                Err(error) => {
                    rejected.push(format!(
                        "the driver refused to JIT compile the PTX ({error:?})"
                    ));
                }
            },
            Err(error) => rejected.push(format!("NVRTC could not emit PTX ({error:?})")),
        }
    } else {
        rejected.push(format!(
            "PTX cannot be used either, because NVRTC {}.{} is newer than the CUDA {}.{} this driver supports",
            nvrtc.0, nvrtc.1, driver.0, driver.1
        ));
    }

    Err(OrtError::Cuda(format!(
        "device sampler kernels cannot be built for this machine (kernel {name}, device sm_{major}{minor}, NVRTC {}.{}, driver supports CUDA {}.{}): {}. Point the process at an NVRTC no newer than CUDA {}.{} (for example the nvidia-cuda-nvrtc package matching the driver), install a driver that supports CUDA {}.{} or newer, or use a CUDA toolkit whose NVRTC emits SASS for sm_{major}{minor}.",
        nvrtc.0,
        nvrtc.1,
        driver.0,
        driver.1,
        rejected.join("; "),
        driver.0,
        driver.1,
        nvrtc.0,
        nvrtc.1,
    )))
}

/// The first NVRTC that exposes `nvrtcGetCUBIN` / `nvrtcGetCUBINSize`.
///
/// Older NVRTCs cannot emit SASS at all. This matters more than a missing
/// feature usually would: the CUDA bindings resolve NVRTC entry points lazily
/// by name, and a *missing* symbol aborts the process rather than returning an
/// error, so calling the cubin entry points against an older NVRTC would turn a
/// machine that PTX serves perfectly well into a crash.
const FIRST_NVRTC_WITH_CUBIN: (i32, i32) = (11, 3);

/// Whether asking this NVRTC for SASS can produce something this driver loads.
///
/// Two independent constraints, and both must hold before the cubin path is
/// worth attempting:
///
/// 1. `nvrtcGetCUBIN` only exists from CUDA 11.3.
/// 2. A driver loads cubins from its own CUDA major family or older. CUDA
///    guarantees *minor* version compatibility, so a 12.8 cubin loads on a 12.0
///    driver, but a 13.x cubin is rejected by every 12.x driver. Compiling one
///    anyway would push the failure into `cuModuleLoadData`, far from its cause.
fn cubin_supported(nvrtc: (i32, i32), driver: (i32, i32)) -> bool {
    nvrtc >= FIRST_NVRTC_WITH_CUBIN && nvrtc.0 <= driver.0
}

/// Compile to real-architecture SASS, returning the cubin image.
///
/// Returns a description of why SASS was unavailable rather than an
/// `OrtError`, because the caller treats that as "try PTX", not as a failure.
fn compile_cubin(source: &str, arch: String) -> std::result::Result<Vec<u8>, String> {
    use cudarc::nvrtc::{result, sys};

    let src =
        std::ffi::CString::new(source).map_err(|_| "kernel source contains NUL".to_string())?;
    let program = result::create_program(&src, None)
        .map_err(|e| format!("nvrtcCreateProgram failed: {e:?}"))?;
    // SAFETY: `program` was just created and is destroyed on every path below.
    let compiled = unsafe { result::compile_program(program, std::slice::from_ref(&arch)) };
    if let Err(error) = compiled {
        // SAFETY: `program` is live; the log is copied out before it is freed.
        let log = unsafe { result::get_program_log(program) }
            .map(|log| {
                String::from_utf8_lossy(&log.iter().map(|c| *c as u8).collect::<Vec<_>>())
                    .trim_end_matches('\0')
                    .trim()
                    .to_string()
            })
            .unwrap_or_default();
        // SAFETY: `program` is live and freed exactly once here.
        unsafe { result::destroy_program(program) }.ok();
        return Err(format!("NVRTC rejected {arch}: {error:?} {log}"));
    }
    let mut size = 0usize;
    // SAFETY: `program` compiled successfully; `size` is a valid out-parameter.
    let status = unsafe { sys::nvrtcGetCUBINSize(program, &mut size) };
    if status != sys::nvrtcResult::NVRTC_SUCCESS || size == 0 {
        // SAFETY: `program` is live and freed exactly once here.
        unsafe { result::destroy_program(program) }.ok();
        return Err(format!(
            "this NVRTC produced no SASS for {arch} (nvrtcGetCUBINSize: {status:?}, {size} bytes)"
        ));
    }
    let mut cubin = vec![0u8; size];
    // SAFETY: `cubin` has exactly `size` bytes, which is what NVRTC reported.
    let status = unsafe { sys::nvrtcGetCUBIN(program, cubin.as_mut_ptr().cast()) };
    // SAFETY: `program` is live and freed exactly once here.
    unsafe { result::destroy_program(program) }.ok();
    if status != sys::nvrtcResult::NVRTC_SUCCESS {
        return Err(format!("nvrtcGetCUBIN failed for {arch}: {status:?}"));
    }
    Ok(cubin)
}

fn dtype_size(dtype: DataType) -> Result<usize> {
    Ok(match dtype {
        DataType::Float16 | DataType::BFloat16 => 2,
        DataType::Float32 => 4,
        other => {
            return Err(OrtError::Cuda(format!(
                "device logits unsupported dtype {other:?}"
            )));
        }
    })
}

/// Real-device proof that the sampler builds and runs in the *default*
/// environment, with no loader-path reordering to hide a toolkit/driver skew.
///
/// This is the regression guard for the defect where `compute_90` PTX from a
/// CUDA 13.3 NVRTC was rejected by a CUDA 13.0 driver with
/// `CUDA_ERROR_UNSUPPORTED_PTX_VERSION`.
#[cfg(all(test, feature = "cuda"))]
mod device_smoke {
    use super::*;

    /// The canonical microcase: a deterministic 202048-wide row whose maximum
    /// sits at 180559, matching the logits width of the benchmarked decoder.
    fn canonical_logits() -> Vec<f32> {
        let mut values = Vec::with_capacity(202_048);
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        for _ in 0..202_048 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            values.push((state >> 40) as f32 / 16_777_216.0 - 0.5);
        }
        values[180_559] = 12.5;
        values
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn device_argmax_runs_in_the_default_environment() {
        let capability_probe = CudaContext::new(0).expect("CUDA device 0");
        let capability = compute_capability(&capability_probe).expect("compute capability");
        let nvrtc = nvrtc_version().expect("nvrtc version");
        let driver = driver_toolkit_version().expect("driver version");
        println!(
            "device sm_{}{} | NVRTC {}.{} | driver supports CUDA {}.{}",
            capability.0, capability.1, nvrtc.0, nvrtc.1, driver.0, driver.1
        );
        drop(capability_probe);
        if !ptx_jit_supported(nvrtc, driver) {
            // On this machine PTX could not possibly load, so a sampler that
            // constructs at all proves the real-architecture SASS path is the
            // one being taken.
            println!("NVRTC is newer than the driver: only the SASS path can succeed here");
        }

        // The construction itself is the regression: it compiled and loaded.
        let sampler = CudaSampler::new(0).expect(
            "device sampler must build in the default environment; a toolkit/driver skew must              not require reordering the loader path",
        );

        let host = canonical_logits();
        let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
        // SAFETY: the primary context is current after `CudaSampler::new`, and
        // this allocation is owned by the test for its duration.
        let ptr = unsafe { cudarc::driver::result::malloc_sync(bytes.len()) }.expect("malloc");
        // SAFETY: `ptr` holds exactly `bytes.len()` bytes.
        unsafe { cudarc::driver::result::memcpy_htod_sync(ptr, &bytes) }.expect("upload");

        let tokens = sampler
            .argmax_rows(DataType::Float32, ptr as usize, 1, 202_048)
            .expect("device argmax");
        // SAFETY: `ptr` came from `malloc_sync` above and is freed once.
        unsafe { cudarc::driver::result::free_sync(ptr) }.ok();

        assert_eq!(
            tokens,
            vec![180_559],
            "device argmax must select the canonical token"
        );
    }
}

#[cfg(test)]
mod device_code_selection {
    use super::*;

    #[test]
    fn real_architecture_is_requested_for_sass_and_virtual_for_ptx() {
        assert_eq!(
            arch_flag(DeviceCode::Cubin, 9, 0),
            "--gpu-architecture=sm_90"
        );
        assert_eq!(
            arch_flag(DeviceCode::Ptx, 9, 0),
            "--gpu-architecture=compute_90"
        );
        // Nothing here is device-specific: the capability is whatever the driver
        // reported, so a two-digit minor or a future major works the same way.
        assert_eq!(
            arch_flag(DeviceCode::Cubin, 12, 1),
            "--gpu-architecture=sm_121"
        );
        assert_eq!(
            arch_flag(DeviceCode::Ptx, 7, 5),
            "--gpu-architecture=compute_75"
        );
    }

    #[test]
    fn ptx_is_rejected_only_when_nvrtc_is_newer_than_the_driver() {
        // The defect this guards: a CUDA 13.3 NVRTC against a driver that tops
        // out at CUDA 13.0 emits PTX the driver refuses with
        // CUDA_ERROR_UNSUPPORTED_PTX_VERSION.
        assert!(!ptx_jit_supported((13, 3), (13, 0)));
        assert!(!ptx_jit_supported((13, 0), (12, 9)));
        // Equal, or an older NVRTC, is exactly the supported direction.
        assert!(ptx_jit_supported((13, 0), (13, 0)));
        assert!(ptx_jit_supported((12, 8), (13, 0)));
        assert!(ptx_jit_supported((11, 8), (13, 3)));
    }

    #[test]
    fn only_an_nvrtc_that_has_the_cubin_entry_points_is_asked_for_sass() {
        // Asking an older NVRTC for SASS is not a graceful failure: the CUDA
        // bindings resolve entry points by name and abort on a missing symbol,
        // so the version gate is what keeps a PTX-capable machine working.
        let same_major = |nvrtc: (i32, i32)| (nvrtc.0, 9);
        assert!(!cubin_supported((10, 2), same_major((10, 2))));
        assert!(!cubin_supported((11, 0), same_major((11, 0))));
        assert!(!cubin_supported((11, 2), same_major((11, 2))));
        assert!(cubin_supported(
            FIRST_NVRTC_WITH_CUBIN,
            same_major(FIRST_NVRTC_WITH_CUBIN)
        ));
        assert!(cubin_supported((11, 8), same_major((11, 8))));
        assert!(cubin_supported((12, 0), same_major((12, 0))));
        assert!(cubin_supported((13, 3), same_major((13, 3))));
    }

    #[test]
    fn sass_is_not_produced_for_a_driver_of_an_older_cuda_major() {
        // The reported case: a CUDA 13 NVRTC emits a cubin that no CUDA 12
        // driver will load. Compiling it anyway moves the failure into
        // cuModuleLoadData, far from its cause.
        assert!(!cubin_supported((13, 3), (12, 8)));
        assert!(!cubin_supported((13, 0), (12, 0)));
        assert!(!cubin_supported((12, 0), (11, 8)));

        // Minor version compatibility is the whole point of preferring SASS: a
        // newer NVRTC minor within the driver's major is fine, in both
        // directions.
        assert!(cubin_supported((12, 8), (12, 0)));
        assert!(cubin_supported((12, 0), (12, 8)));
        assert!(cubin_supported((13, 3), (13, 0)));

        // A driver from a newer major loads an older major's SASS.
        assert!(cubin_supported((12, 8), (13, 0)));
        assert!(cubin_supported((11, 3), (13, 3)));
    }

    #[test]
    fn the_two_gates_together_always_leave_a_usable_path_or_a_diagnosis() {
        // Across every neighbouring pair, at least one of SASS or PTX is
        // offered unless the machine genuinely cannot run either, which is the
        // case the error message exists for.
        for nvrtc in [
            (11, 0),
            (11, 3),
            (11, 8),
            (12, 0),
            (12, 8),
            (13, 0),
            (13, 3),
        ] {
            for driver in [
                (11, 0),
                (11, 3),
                (11, 8),
                (12, 0),
                (12, 8),
                (13, 0),
                (13, 3),
            ] {
                let sass = cubin_supported(nvrtc, driver);
                let ptx = ptx_jit_supported(nvrtc, driver);
                if nvrtc <= driver {
                    assert!(
                        ptx,
                        "PTX must be offered when NVRTC {nvrtc:?} <= driver {driver:?}"
                    );
                }
                if nvrtc > driver && nvrtc.0 > driver.0 {
                    assert!(
                        !sass && !ptx,
                        "a newer NVRTC major than the driver has no usable path: \
                         NVRTC {nvrtc:?} driver {driver:?}"
                    );
                }
                // A newer NVRTC minor within the driver's major is exactly the
                // case SASS exists to serve, and PTX cannot.
                if nvrtc.0 == driver.0 && nvrtc.1 > driver.1 {
                    assert!(sass, "SASS must serve NVRTC {nvrtc:?} on driver {driver:?}");
                    assert!(
                        !ptx,
                        "PTX must not be attempted for NVRTC {nvrtc:?} on {driver:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn a_driver_version_decodes_to_its_toolkit_pair() {
        // Exercise the decoder the driver path actually uses, so a change to
        // the formula cannot pass this test.
        assert_eq!(decode_driver_version(13_000), (13, 0));
        assert_eq!(decode_driver_version(13_030), (13, 3));
        assert_eq!(decode_driver_version(12_080), (12, 8));
        assert_eq!(decode_driver_version(11_020), (11, 2));
        // The gate and the decoder have to agree about what a driver supports.
        assert!(ptx_jit_supported(decode_driver_version(13_030), (13, 3)));
        assert!(!ptx_jit_supported((13, 3), decode_driver_version(13_000)));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Round `x` to an IEEE binary16 bit pattern (round-to-nearest-even on the
    /// retained mantissa; subnormals flushed to zero). Test logits are chosen to
    /// be exactly representable so this simple path preserves ordering.
    fn f32_to_f16_bits(x: f32) -> u16 {
        let bits = x.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = ((bits >> 23) & 0xff) as i32 - 127 + 15;
        let mant = bits & 0x007f_ffff;
        if exp <= 0 {
            return sign; // flush subnormal/zero
        } else if exp >= 0x1f {
            return sign | 0x7c00; // inf/overflow
        }
        let m = (mant >> 13) as u16;
        let round_bit = (mant >> 12) & 1;
        let mut h = sign | ((exp as u16) << 10) | m;
        if round_bit == 1 {
            h = h.wrapping_add(1);
        }
        h
    }

    /// Truncate `x` to bfloat16 (the high 16 bits of the f32).
    fn f32_to_bf16_bits(x: f32) -> u16 {
        (x.to_bits() >> 16) as u16
    }

    /// Encode an f32 logits row into the device byte layout for `dtype`.
    fn encode(logits: &[f32], dtype: DataType) -> Vec<u8> {
        match dtype {
            DataType::Float32 => logits.iter().flat_map(|v| v.to_le_bytes()).collect(),
            DataType::Float16 => logits
                .iter()
                .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
                .collect(),
            DataType::BFloat16 => logits
                .iter()
                .flat_map(|&v| f32_to_bf16_bits(v).to_le_bytes())
                .collect(),
            other => panic!("unsupported test dtype {other:?}"),
        }
    }

    /// Upload `rows` concatenated logits rows to a fresh device buffer and return
    /// its device pointer address. The buffer is intentionally leaked (freed when
    /// the process exits) to keep the tests simple; they allocate only a handful.
    fn upload(rows: &[Vec<f32>], dtype: DataType) -> usize {
        let mut bytes = Vec::new();
        for row in rows {
            bytes.extend_from_slice(&encode(row, dtype));
        }
        // SAFETY: primary context is current (a `CudaSampler` was constructed on
        // this thread by the caller); we own the allocation.
        let ptr = unsafe { cudarc::driver::result::malloc_sync(bytes.len().max(1)) }
            .expect("malloc device logits");
        // SAFETY: `ptr` holds `bytes.len()` bytes; `bytes` is the matching source.
        unsafe { cudarc::driver::result::memcpy_htod_sync(ptr, &bytes) }
            .expect("htod device logits");
        ptr as usize
    }

    const NEG_INF: f32 = f32::NEG_INFINITY;

    /// Clamp the RNG draw exactly as the device kernel wrapper does: NaN/negative
    /// -> 0, `>= 1.0` -> the largest f32 below 1.0, otherwise unchanged.
    fn clamp_rng(rng: f32) -> f32 {
        if rng.is_nan() || rng < 0.0 {
            0.0
        } else if rng >= 1.0 {
            f32::from_bits(0x3f7f_ffff)
        } else {
            rng
        }
    }

    // ---- Faithful ports of the engine host processors (onnx-genai-engine) ----
    // These mirror `TopKProcessor`/`TopPProcessor`/`MinPProcessor::process` and
    // `sampling::sample_categorical` byte-for-byte so the differential tests
    // compare the device algorithm against the *actual* host sampling semantics.

    fn host_temperature(logits: &mut [f32], temperature: f32) {
        if temperature.is_finite() && temperature > 0.0 && temperature != 1.0 {
            for l in logits.iter_mut() {
                *l /= temperature;
            }
        }
    }

    fn host_top_k(logits: &mut [f32], top_k: usize) {
        if top_k == 0 || top_k >= logits.len() {
            return;
        }
        let mut ranked: Vec<_> = logits
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, value)| !value.is_nan())
            .collect();
        ranked.sort_unstable_by(|left, right| {
            right
                .1
                .partial_cmp(&left.1)
                .unwrap()
                .then_with(|| left.0.cmp(&right.0))
        });
        let mut kept = vec![false; logits.len()];
        for &(index, _) in ranked.iter().take(top_k) {
            kept[index] = true;
        }
        for (index, value) in logits.iter_mut().enumerate() {
            if !kept[index] {
                *value = NEG_INF;
            }
        }
    }

    fn host_top_p(logits: &mut [f32], top_p: f32) {
        if !top_p.is_finite() || top_p >= 1.0 || logits.is_empty() {
            return;
        }
        let max_logit = logits
            .iter()
            .copied()
            .filter(|v| !v.is_nan())
            .fold(NEG_INF, f32::max);
        if !max_logit.is_finite() {
            return;
        }
        let exp_sum: f32 = logits
            .iter()
            .map(|&l| {
                if l.is_nan() {
                    0.0
                } else {
                    (l - max_logit).exp()
                }
            })
            .sum();
        if !exp_sum.is_finite() || exp_sum <= 0.0 {
            return;
        }
        let mut probs: Vec<(usize, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &l)| {
                let prob = if l.is_nan() {
                    0.0
                } else {
                    (l - max_logit).exp() / exp_sum
                };
                (i, prob)
            })
            .collect();
        probs.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut cumulative = 0.0;
        let mut keep_count = 0;
        let cutoff = top_p.max(0.0);
        for &(_, prob) in &probs {
            keep_count += 1;
            cumulative += prob;
            if cumulative >= cutoff {
                break;
            }
        }
        for &(idx, _) in probs.iter().skip(keep_count) {
            logits[idx] = NEG_INF;
        }
    }

    fn host_min_p(logits: &mut [f32], min_p: f32) {
        if !min_p.is_finite() || min_p <= 0.0 || logits.is_empty() {
            return;
        }
        let max_logit = logits
            .iter()
            .copied()
            .filter(|v| !v.is_nan())
            .fold(NEG_INF, f32::max);
        if !max_logit.is_finite() {
            return;
        }
        let weights: Vec<f32> = logits
            .iter()
            .map(|&l| {
                if l.is_nan() {
                    0.0
                } else {
                    (l - max_logit).exp()
                }
            })
            .collect();
        let exp_sum: f32 = weights.iter().sum();
        if !exp_sum.is_finite() || exp_sum <= 0.0 {
            return;
        }
        let top_prob = 1.0 / exp_sum;
        let threshold = min_p.min(1.0) * top_prob;
        for (l, weight) in logits.iter_mut().zip(weights) {
            let prob = weight / exp_sum;
            if !prob.is_finite() || prob < threshold {
                *l = NEG_INF;
            }
        }
    }

    /// Faithful port of `onnx-genai-engine::sampling::sample_categorical`.
    fn host_categorical(logits: &[f32], rng_value: f32) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        let max_logit = logits
            .iter()
            .copied()
            .filter(|v| !v.is_nan())
            .fold(NEG_INF, f32::max);
        if !max_logit.is_finite() {
            return host_argmax(logits);
        }
        let weights: Vec<f32> = logits
            .iter()
            .map(|&l| {
                if l.is_nan() {
                    0.0
                } else {
                    (l - max_logit).exp()
                }
            })
            .collect();
        let exp_sum: f32 = weights.iter().sum();
        if !exp_sum.is_finite() || exp_sum <= 0.0 {
            return host_argmax(logits);
        }
        let target = rng_value.clamp(0.0, 1.0);
        let mut cumulative = 0.0;
        for (i, weight) in weights.iter().enumerate() {
            cumulative += *weight / exp_sum;
            if target < cumulative {
                return i as u32;
            }
        }
        (logits.len() - 1) as u32
    }

    /// The ground-truth host sampling path: the engine's processor chain
    /// (temperature -> top-k -> top-p -> min-p, each applied SEQUENTIALLY with
    /// its own re-normalized softmax) followed by the categorical draw. This is
    /// what a seeded host decode actually selects; the device path must match it.
    fn host_oracle(logits: &[f32], params: &DeviceSampleParams) -> u32 {
        let mut w = logits.to_vec();
        host_temperature(&mut w, params.temperature);
        if params.top_k > 0 {
            host_top_k(&mut w, params.top_k);
        }
        if params.top_p < 1.0 {
            host_top_p(&mut w, params.top_p);
        }
        if params.min_p > 0.0 {
            host_min_p(&mut w, params.min_p);
        }
        if params.greedy {
            host_argmax(&w)
        } else {
            host_categorical(&w, clamp_rng(params.rng_value))
        }
    }

    /// Faithful CPU port of the device `finish_row` kernel (Issues 1 & 2): the
    /// same sequential top-k -> top-p(renorm) -> min-p masking, +inf handling,
    /// and inverse-CDF draw. Running this on CPU lets the differential tests
    /// guard the device semantics deterministically even with no GPU present,
    /// and it is what the GPU kernel is expected to reproduce bit-for-token.
    fn device_algo_cpu(logits: &[f32], params: &DeviceSampleParams) -> u32 {
        let vocab = logits.len();
        if params.greedy {
            return host_argmax(logits);
        }
        let divisor = if params.temperature > 0.0 {
            params.temperature
        } else {
            1.0
        };
        let mut w: Vec<f32> = logits
            .iter()
            .map(|&l| if l.is_nan() { NEG_INF } else { l / divisor })
            .collect();
        let m = w.iter().cloned().fold(NEG_INF, f32::max);
        if m == NEG_INF {
            return 0;
        }
        if m == f32::INFINITY {
            // Lowest-index +inf token, matching the host greedy fallback.
            return w.iter().position(|&v| v == f32::INFINITY).unwrap_or(0) as u32;
        }

        // top-k: exactly k candidates, lowest token id wins boundary ties.
        let top_k = params.top_k.min(vocab);
        if top_k > 0 && top_k < vocab {
            let mut thr = f32::INFINITY;
            let mut applied = false;
            let mut above = 0;
            let mut count = 0;
            loop {
                let mut lm = NEG_INF;
                for &v in &w {
                    if v < thr && v > lm {
                        lm = v;
                    }
                }
                if lm == NEG_INF {
                    break;
                }
                thr = lm;
                applied = true;
                above = count;
                count = w.iter().filter(|&&v| v >= thr).count();
                if count >= top_k {
                    break;
                }
            }
            if applied {
                for v in w.iter_mut() {
                    if *v < thr {
                        *v = NEG_INF;
                    }
                }
                if count > top_k {
                    let mut remaining = top_k - above;
                    for v in &mut w {
                        if *v == thr {
                            if remaining > 0 {
                                remaining -= 1;
                            } else {
                                *v = NEG_INF;
                            }
                        }
                    }
                }
            }
        }

        // top-p over the post-top-k renormalized distribution.
        if params.top_p < 1.0 {
            let cutoff = if params.top_p > 0.0 {
                params.top_p
            } else {
                0.0
            };
            let s: f32 = w
                .iter()
                .map(|&z| if z == NEG_INF { 0.0 } else { (z - m).exp() })
                .sum();
            if s > 0.0 {
                let inv_s = 1.0 / s;
                let (mut lo, mut hi) = (0.0f32, inv_s);
                for _ in 0..32 {
                    let mid = 0.5 * (lo + hi);
                    let sm: f32 = w
                        .iter()
                        .map(|&z| {
                            if z == NEG_INF {
                                0.0
                            } else {
                                (z - m).exp() * inv_s
                            }
                        })
                        .filter(|&p| p >= mid)
                        .sum();
                    if sm >= cutoff {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                }
                for z in w.iter_mut() {
                    if *z != NEG_INF && (*z - m).exp() * inv_s < lo {
                        *z = NEG_INF;
                    }
                }
            }
        }

        // min-p over the post-top-p renormalized distribution.
        if params.min_p > 0.0 {
            let s: f32 = w
                .iter()
                .map(|&z| if z == NEG_INF { 0.0 } else { (z - m).exp() })
                .sum();
            if s > 0.0 {
                let inv_s = 1.0 / s;
                let thresh = params.min_p.min(1.0) * inv_s;
                for z in w.iter_mut() {
                    if *z != NEG_INF && (*z - m).exp() * inv_s < thresh {
                        *z = NEG_INF;
                    }
                }
            }
        }

        // final fresh-softmax inverse-CDF draw over survivors.
        let s: f32 = w
            .iter()
            .map(|&z| if z == NEG_INF { 0.0 } else { (z - m).exp() })
            .sum();
        if s.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) {
            return 0;
        }
        let target = clamp_rng(params.rng_value) * s;
        let mut acc = 0.0f32;
        let mut last = None;
        for (i, &z) in w.iter().enumerate() {
            if z != NEG_INF {
                last = Some(i);
                acc += (z - m).exp();
                if acc > target {
                    return i as u32;
                }
            }
        }
        last.map(|i| i as u32).unwrap_or(0)
    }

    fn host_argmax(logits: &[f32]) -> u32 {
        let mut best = f32::NEG_INFINITY;
        let mut bidx = 0u32;
        for (i, &v) in logits.iter().enumerate() {
            if v.is_nan() {
                continue;
            }
            if v > best {
                best = v;
                bidx = i as u32;
            }
        }
        bidx
    }

    fn params(
        temperature: f32,
        top_k: usize,
        top_p: f32,
        min_p: f32,
        rng: f32,
    ) -> DeviceSampleParams {
        DeviceSampleParams {
            temperature,
            top_k,
            top_p,
            min_p,
            greedy: false,
            rng_value: rng,
            temperature_last: false,
        }
    }

    /// A varied but well-separated logits row (distinct probabilities with clear
    /// gaps) so ULP-level reduction differences never flip the selected token.
    fn sample_logits() -> Vec<f32> {
        vec![
            0.5, 3.0, 1.0, 5.5, 2.0, 4.25, 0.75, 6.0, 1.5, 3.75, 2.5, 0.25, 4.75, 1.25, 5.0, 2.75,
        ]
    }

    fn new_sampler() -> Option<CudaSampler> {
        match CudaSampler::new(0) {
            Ok(s) => Some(s),
            Err(e) => {
                eprintln!("skipping CUDA sampler test (no device / NVRTC): {e:?}");
                None
            }
        }
    }

    #[test]
    fn greedy_matches_host_argmax_all_dtypes() {
        let Some(sampler) = new_sampler() else { return };
        let logits = sample_logits();
        let vocab = logits.len();
        let expected = host_argmax(&logits);
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let ptr = upload(std::slice::from_ref(&logits), dtype);
            let ids = sampler
                .sample(dtype, ptr, 1, vocab, &DeviceSampleParams::greedy())
                .expect("greedy sample");
            assert_eq!(ids, vec![expected], "greedy dtype {dtype:?}");
        }
    }

    #[test]
    fn multi_row_argmax_matches_per_row_reference_all_dtypes() {
        let Some(sampler) = new_sampler() else { return };
        let vocab = BLOCK as usize + 7;
        let mut rows = vec![vec![-8.0f32; vocab]; 4];
        rows[0][0] = 4.0;
        rows[0][vocab - 1] = 9.0;
        rows[1][17] = 12.0;
        rows[1][991] = 11.0;
        rows[2][503] = 7.0;
        rows[2][504] = 7.0;
        rows[3][777] = 6.0;
        let expected: Vec<u32> = rows.iter().map(|row| host_argmax(row)).collect();

        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let ptr = upload(&rows, dtype);
            let ids = DeviceSampler::argmax_rows(&sampler, dtype, ptr, rows.len(), vocab)
                .expect("multi-row argmax");
            assert_eq!(ids, expected, "multi-row argmax dtype {dtype:?}");
        }
    }

    #[test]
    fn categorical_matches_host_oracle_f32() {
        let Some(sampler) = new_sampler() else { return };
        let logits = sample_logits();
        let vocab = logits.len();
        let ptr = upload(std::slice::from_ref(&logits), DataType::Float32);
        for p in parity_combos() {
            let expected = host_oracle(&logits, &p);
            let ids = sampler
                .sample(DataType::Float32, ptr, 1, vocab, &p)
                .expect("categorical sample");
            assert_eq!(ids, vec![expected], "params {p:?}");
        }
    }

    #[test]
    fn filters_never_exclude_the_argmax() {
        let Some(sampler) = new_sampler() else { return };
        let logits = sample_logits();
        let vocab = logits.len();
        let argmax = host_argmax(&logits);
        let ptr = upload(std::slice::from_ref(&logits), DataType::Float32);
        // With rng == 0 the inverse-CDF returns the first surviving index; the
        // argmax must always survive every filter, but it may not be index 0.
        // Instead assert every aggressive filter, when sampled at rng->1, can only
        // ever return a surviving token, and that a top_k=1 / tiny top_p / large
        // min_p collapse the survivor set to exactly the argmax.
        for p in [
            params(1.0, 1, 1.0, 0.0, 0.9),
            params(1.0, 0, 0.01, 0.0, 0.9),
            params(1.0, 0, 1.0, 0.999, 0.9),
        ] {
            let ids = sampler
                .sample(DataType::Float32, ptr, 1, vocab, &p)
                .expect("filtered sample");
            assert_eq!(
                ids,
                vec![argmax],
                "collapsing filter {p:?} must yield argmax"
            );
        }
    }

    #[test]
    fn peaked_distribution_always_returns_argmax() {
        let Some(sampler) = new_sampler() else { return };
        // One logit dominates so far that every other probability underflows to
        // exactly 0.0 in f32 (exp(-120) == 0), leaving a single surviving token;
        // any rng must therefore pick it.
        let mut logits = vec![0.0f32; 32];
        logits[19] = 120.0;
        let vocab = logits.len();
        let ptr = upload(&[logits.clone()], DataType::Float32);
        for &rng in &[0.0f32, 0.01, 0.25, 0.5, 0.75, 0.999999] {
            let p = params(1.0, 0, 1.0, 0.0, rng);
            let ids = sampler
                .sample(DataType::Float32, ptr, 1, vocab, &p)
                .expect("peaked sample");
            assert_eq!(ids, vec![19], "peaked rng {rng}");
        }
    }

    #[test]
    fn multi_row_samples_each_row_with_shared_rng() {
        let Some(sampler) = new_sampler() else { return };
        let row0 = sample_logits();
        let mut row1 = sample_logits();
        row1.reverse();
        let vocab = row0.len();
        let ptr = upload(&[row0.clone(), row1.clone()], DataType::Float32);
        let p = params(0.9, 8, 0.95, 0.02, 0.6);
        let ids = sampler
            .sample(DataType::Float32, ptr, 2, vocab, &p)
            .expect("multi-row sample");
        assert_eq!(ids[0], host_oracle(&row0, &p), "row 0");
        assert_eq!(ids[1], host_oracle(&row1, &p), "row 1 (shared rng)");
    }

    /// A broad sweep of (temperature, top_k, top_p, min_p, rng) combinations used
    /// by both the GPU parity test and the CPU-only differential test.
    fn parity_combos() -> Vec<DeviceSampleParams> {
        let mut combos = vec![
            params(1e-40, 0, 1.0, 0.0, 0.05),
            params(1e-40, 1, 1.0, 0.0, 0.5),
            params(1.0, 0, 1.0, 0.0, 0.05),
            params(1.0, 0, 1.0, 0.0, 0.5),
            params(1.0, 0, 1.0, 0.0, 0.95),
            params(0.7, 0, 1.0, 0.0, 0.5),
            params(1.5, 0, 1.0, 0.0, 0.5),
            params(1.0, 4, 1.0, 0.0, 0.5),
            params(1.0, 4, 1.0, 0.0, 0.9),
            params(1.0, 0, 0.9, 0.0, 0.5),
            params(1.0, 0, 0.5, 0.0, 0.8),
            params(1.0, 0, 1.0, 0.1, 0.5),
            params(1.0, 0, 1.0, 0.3, 0.99),
            params(0.8, 8, 0.95, 0.05, 0.42),
            params(0.8, 8, 0.95, 0.05, 0.02),
            params(0.8, 8, 0.95, 0.05, 0.77),
        ];
        // A wider grid over the filters at several rng draws (seeds) so top-k and
        // top-p interact across many boundaries.
        for &tk in &[0usize, 1, 2, 3, 5, 8] {
            for &tp in &[1.0f32, 0.95, 0.9, 0.6, 0.3] {
                for &mp in &[0.0f32, 0.02, 0.1] {
                    for &rng in &[0.0f32, 0.13, 0.37, 0.5, 0.63, 0.88, 0.999] {
                        combos.push(params(1.0, tk, tp, mp, rng));
                    }
                }
            }
        }
        combos
    }

    /// Gaff's rejection counterexample: probs `[.50505, .06061, .04040, 10x.03939]`.
    /// Host semantics with `top_k=3, top_p=0.9` keep the nucleus {0, 1} (top-p is
    /// applied AFTER top-k renormalizes over the three survivors); the old device
    /// logic combined independent thresholds and kept {0, 1, 2}.
    fn counterexample_logits() -> Vec<f32> {
        let mut probs = vec![0.50505f32, 0.06061, 0.04040];
        probs.extend(std::iter::repeat_n(0.03939, 10));
        // Logits whose softmax reproduces these probabilities (up to a constant).
        probs.iter().map(|p| p.ln()).collect()
    }

    #[test]
    fn device_algo_matches_host_oracle_cpu_sweep() {
        // No GPU required: the faithful CPU port of the device kernel must select
        // the same token as the true host sampling pipeline across a wide grid of
        // filters and seeds, on several distributions. The rows are well-separated
        // (distinct probabilities): with EXACT ties at a top-p boundary the host's
        // `sort_unstable` + keep-count breaks ties non-reproducibly, so token-for-
        // token parity is only defined for distinct distributions (see
        // `counterexample_keeps_nucleus_zero_one` for the reviewer's case, whose
        // nucleus boundary is distinct).
        let rows = [
            sample_logits(),
            {
                let mut r = sample_logits();
                r.reverse();
                r
            },
            vec![5.0, 4.9, 4.8, 4.7, 4.6, 4.5, 4.4, 4.3],
            vec![8.0, 6.5, 5.0, 3.2, 2.1, 1.0, 0.3, -0.5, -1.4, -2.0],
            vec![
                0.5, 3.0, 1.0, 5.5, 2.0, 4.25, 0.75, 6.0, 1.5, 3.75, 2.5, 0.25, 4.75, 1.25, 5.0,
                2.75, -1.0, -2.0, 7.1, 6.7,
            ],
        ];
        for logits in &rows {
            for p in parity_combos() {
                let host = host_oracle(logits, &p);
                let dev = device_algo_cpu(logits, &p);
                assert_eq!(
                    host, dev,
                    "host/device divergence: logits={logits:?} params={p:?}"
                );
            }
        }
    }

    #[test]
    fn device_temperature_division_does_not_overflow_a_reciprocal() {
        let row = [0.0, 1e-40, -1e-40];
        for rng in [0.0, 0.13, 0.5, 0.9, 0.999] {
            for k in [0, 1, 2] {
                let p = params(1e-40, k, 1.0, 0.0, rng);
                assert_eq!(
                    device_algo_cpu(&row, &p),
                    host_oracle(&row, &p),
                    "k={k} rng={rng}"
                );
            }
        }
    }

    #[test]
    fn missing_sampler_libraries_return_actionable_capability_errors() {
        // SAFETY: library presence probes access no device memory or entry points.
        let driver = unsafe { cudarc::driver::sys::is_culib_present() };
        // SAFETY: same library-only probe for NVRTC.
        let compiler = unsafe { cudarc::nvrtc::sys::is_culib_present() };
        if !driver || !compiler {
            let error = CudaSampler::new(0)
                .err()
                .expect("missing library must refuse the device sampler")
                .to_string();
            assert!(
                error.contains(if !driver {
                    "CUDA driver library"
                } else {
                    "NVRTC library"
                }),
                "{error}"
            );
            assert!(error.contains("device 0"), "{error}");
            assert!(
                error.contains("install") && error.contains("host sampling"),
                "{error}"
            );
        }
    }

    #[test]
    fn top_k_ties_match_exact_candidate_count_cpu_and_available_gpu() {
        let sampler = new_sampler();
        for row in [vec![2.0; 8], vec![1.0, 2.0, 2.0, 2.0, 3.0, 2.0, 2.0, 0.0]] {
            for k in [1, 2, 3, 7] {
                let mut masked = row.clone();
                host_top_k(&mut masked, k);
                assert_eq!(masked.iter().filter(|value| value.is_finite()).count(), k);
                for rng in [0.0, 0.13, 0.5, 0.9, 0.999] {
                    let p = params(1.0, k, 1.0, 0.0, rng);
                    let expected = host_oracle(&row, &p);
                    assert_eq!(
                        device_algo_cpu(&row, &p),
                        expected,
                        "row={row:?} k={k} rng={rng}"
                    );
                    if let Some(sampler) = &sampler {
                        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
                            let ptr = upload(std::slice::from_ref(&row), dtype);
                            let actual = sampler
                                .sample(dtype, ptr, 1, row.len(), &p)
                                .expect("tied top-k device sample");
                            assert_eq!(actual, [expected], "dtype={dtype:?} k={k} rng={rng}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn counterexample_keeps_nucleus_zero_one() {
        // The specific case from the review: top_k=3, top_p=0.9. Token 2 must NEVER
        // be selectable, and the device must agree with the host for every seed.
        let logits = counterexample_logits();
        for &rng in &[0.0f32, 0.1, 0.3, 0.5, 0.7, 0.83, 0.9, 0.999] {
            let p = params(1.0, 3, 0.9, 0.0, rng);
            let host = host_oracle(&logits, &p);
            let dev = device_algo_cpu(&logits, &p);
            assert_eq!(host, dev, "rng={rng}");
            assert!(
                dev == 0 || dev == 1,
                "rng={rng} selected token {dev}, expected nucleus {{0,1}}"
            );
        }
    }

    #[test]
    fn counterexample_matches_host_on_gpu() {
        let Some(sampler) = new_sampler() else { return };
        let logits = counterexample_logits();
        let vocab = logits.len();
        let ptr = upload(std::slice::from_ref(&logits), DataType::Float32);
        for &rng in &[0.0f32, 0.3, 0.5, 0.7, 0.9, 0.999] {
            let p = params(1.0, 3, 0.9, 0.0, rng);
            let expected = host_oracle(&logits, &p);
            let ids = sampler
                .sample(DataType::Float32, ptr, 1, vocab, &p)
                .expect("counterexample sample");
            assert_eq!(ids, vec![expected], "gpu rng={rng}");
            assert!(ids[0] == 0 || ids[0] == 1, "gpu rng={rng} token {}", ids[0]);
        }
    }

    #[test]
    fn plus_inf_selects_lowest_index_cpu() {
        // Issue 2: a +inf max must select the LOWEST-INDEX +inf token (host greedy
        // fallback), not token 0 (which the NaN-poisoned softmax used to force).
        let mut logits = vec![0.0f32; 8];
        logits[5] = f32::INFINITY;
        assert_eq!(device_algo_cpu(&logits, &params(1.0, 0, 1.0, 0.0, 0.5)), 5);
        assert_eq!(host_oracle(&logits, &params(1.0, 0, 1.0, 0.0, 0.5)), 5);

        let mut multi = vec![1.0f32; 8];
        multi[3] = f32::INFINITY;
        multi[6] = f32::INFINITY;
        for &rng in &[0.0f32, 0.5, 0.99] {
            let p = params(1.0, 0, 1.0, 0.0, rng);
            assert_eq!(device_algo_cpu(&multi, &p), 3, "multi +inf rng={rng}");
            assert_eq!(host_oracle(&multi, &p), 3, "host multi +inf rng={rng}");
        }
    }

    #[test]
    fn plus_inf_selects_lowest_index_gpu() {
        let Some(sampler) = new_sampler() else { return };
        // Single +inf at index 5.
        let mut logits = vec![0.0f32; 8];
        logits[5] = f32::INFINITY;
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            let ptr = upload(&[logits.clone()], dtype);
            let ids = sampler
                .sample(dtype, ptr, 1, logits.len(), &params(1.0, 0, 1.0, 0.0, 0.5))
                .expect("inf sample");
            assert_eq!(ids, vec![5], "single +inf dtype {dtype:?}");
        }
        // Multiple +inf: lowest index wins.
        let mut multi = vec![1.0f32; 8];
        multi[3] = f32::INFINITY;
        multi[6] = f32::INFINITY;
        let ptr = upload(&[multi.clone()], DataType::Float32);
        for &rng in &[0.0f32, 0.5, 0.99] {
            let ids = sampler
                .sample(
                    DataType::Float32,
                    ptr,
                    1,
                    multi.len(),
                    &params(1.0, 0, 1.0, 0.0, rng),
                )
                .expect("multi inf sample");
            assert_eq!(ids, vec![3], "multi +inf rng={rng}");
        }
    }
}

/// Split-argmax equivalence and cost tests.
///
/// The split (two-stage) path must be an exact drop-in for the single-launch
/// path: same winner for ties, NaN, +/-inf, widths that do not divide evenly by
/// the part count, and heterogeneous batches. These tests force both paths over
/// identical device data and require identical output.
#[cfg(test)]
mod split_argmax {
    use super::*;

    /// Part counts the split kernels must handle: the auto choice, a single
    /// part, prime counts that leave ragged tails, and the cap.
    const FORCED: &[usize] = &[0, 1, 3, 7, 64, MAX_PARTS];

    #[test]
    fn narrow_rows_do_not_split() {
        // A row a single block can scan with two elements per thread is not
        // worth a second launch.
        assert_eq!(argmax_parts(0), 0);
        assert_eq!(argmax_parts(1), 0);
        assert_eq!(argmax_parts(BLOCK as usize * 2), 0);
    }

    #[test]
    fn wide_rows_split_up_to_the_cap() {
        assert_eq!(argmax_parts(BLOCK as usize * 2 + 1), 2);
        assert_eq!(argmax_parts(202_048), 99);
        // Beyond the cap the parts saturate so the join stays one block.
        assert_eq!(argmax_parts(usize::from(u16::MAX) * 4096), MAX_PARTS);
    }

    /// Host model of the kernels' shared combine rule, used as the oracle.
    fn reference(row: &[f32]) -> i32 {
        let mut best = f32::NEG_INFINITY;
        let mut bidx = i32::MAX;
        for (i, &v) in row.iter().enumerate() {
            let i = i as i32;
            if !v.is_nan() && (v > best || (v == best && i < bidx)) {
                best = v;
                bidx = i;
            }
        }
        if bidx == i32::MAX { 0 } else { bidx }
    }

    fn cases() -> Vec<(&'static str, Vec<Vec<f32>>)> {
        let wide = 202_048usize;
        let mut xorshift = 0x2545_F491_4F6C_DD1Du64;
        let mut next = move || {
            xorshift ^= xorshift << 13;
            xorshift ^= xorshift >> 7;
            xorshift ^= xorshift << 17;
            (xorshift >> 40) as f32 / 16_777_216.0 - 0.5
        };
        let mut random: Vec<f32> = (0..wide).map(|_| next()).collect();
        random[180_559] = 12.5;
        vec![
            ("canonical", vec![random]),
            // Every element equal: the lowest index must win regardless of how
            // the row is partitioned.
            ("all ties", vec![vec![1.5f32; 5_000]]),
            // A tie between two parts, resolved toward the lower index.
            ("split tie", {
                let mut r = vec![0.0f32; 9_001];
                r[10] = 7.0;
                r[8_000] = 7.0;
                vec![r]
            }),
            // NaN must never be selected, including when it precedes the max.
            ("leading nan", {
                let mut r = vec![f32::NAN; 4_096];
                r[3_000] = 2.0;
                vec![r]
            }),
            ("all nan", vec![vec![f32::NAN; 4_096]]),
            // An all -inf row still has a well-defined lowest-index winner.
            ("all neg inf", vec![vec![f32::NEG_INFINITY; 4_096]]),
            ("pos inf", {
                let mut r = vec![1.0f32; 4_096];
                r[4_095] = f32::INFINITY;
                vec![r]
            }),
            // Width that divides no part count evenly.
            ("ragged width", {
                let mut r = vec![0.5f32; 3_331];
                r[3_330] = 9.0;
                vec![r]
            }),
            // Heterogeneous batch: each row's winner is independent.
            ("batch", {
                (0..5)
                    .map(|row| {
                        let mut r = vec![0.0f32; 4_100];
                        r[row * 800] = 3.0 + row as f32;
                        r
                    })
                    .collect()
            }),
        ]
    }

    /// Encode an f32 row into the device byte layout for `dtype`, so the same
    /// case exercises every entry point the sampler dispatches to.
    fn encode(logits: &[f32], dtype: DataType) -> Vec<u8> {
        match dtype {
            DataType::Float32 => logits.iter().flat_map(|v| v.to_le_bytes()).collect(),
            DataType::Float16 => logits
                .iter()
                .flat_map(|&v| half_bits(v).to_le_bytes())
                .collect(),
            DataType::BFloat16 => logits
                .iter()
                .flat_map(|&v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
            other => panic!("unsupported test dtype {other:?}"),
        }
    }

    /// Round an f32 to binary16, matching the kernel's decode.
    fn half_bits(value: f32) -> u16 {
        let bits = value.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        if value.is_nan() {
            return sign | 0x7E00;
        }
        let exponent = ((bits >> 23) & 0xFF) as i32 - 127 + 15;
        if exponent >= 0x1F {
            return sign | 0x7C00;
        }
        if exponent <= 0 {
            return sign;
        }
        sign | ((exponent as u16) << 10) | (((bits >> 13) & 0x3FF) as u16)
    }

    /// The reference answer for `row` once it has been rounded to `dtype`.
    ///
    /// Narrowing can create ties that do not exist in f32, so the oracle must
    /// see exactly the values the kernel sees.
    fn reference_in(row: &[f32], dtype: DataType) -> i32 {
        let seen: Vec<f32> = match dtype {
            DataType::Float32 => row.to_vec(),
            DataType::Float16 => row.iter().map(|&v| half_to_f32(half_bits(v))).collect(),
            DataType::BFloat16 => row
                .iter()
                .map(|&v| f32::from_bits(v.to_bits() & 0xFFFF_0000))
                .collect(),
            other => panic!("unsupported test dtype {other:?}"),
        };
        reference(&seen)
    }

    fn half_to_f32(bits: u16) -> f32 {
        let sign = ((bits & 0x8000) as u32) << 16;
        let exponent = ((bits >> 10) & 0x1F) as u32;
        let mantissa = (bits & 0x3FF) as u32;
        if exponent == 0 {
            if mantissa == 0 {
                return f32::from_bits(sign);
            }
            let mut e = 1u32;
            let mut m = mantissa;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            return f32::from_bits(sign | ((e + 112) << 23) | ((m & 0x3FF) << 13));
        }
        if exponent == 0x1F {
            return f32::from_bits(sign | 0x7F80_0000 | (mantissa << 13));
        }
        f32::from_bits(sign | ((exponent + 112) << 23) | (mantissa << 13))
    }

    /// The split path must agree with the single-launch path for every dtype the
    /// sampler supports, not just the f32 one the decode loop happens to use.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn split_matches_the_single_launch_path_for_every_dtype() {
        let sampler = CudaSampler::new(0).expect("cuda sampler");
        for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
            for (name, rows) in cases() {
                let vocab = rows[0].len();
                let flat: Vec<u8> = rows.iter().flat_map(|r| encode(r, dtype)).collect();
                // SAFETY: the primary context is current after `CudaSampler::new`;
                // this allocation is owned by the test and freed below.
                let ptr =
                    unsafe { cudarc::driver::result::malloc_sync(flat.len()) }.expect("malloc");
                // SAFETY: `ptr` holds exactly `flat.len()` bytes.
                unsafe { cudarc::driver::result::memcpy_htod_sync(ptr, &flat) }.expect("upload");
                let expected: Vec<i32> = rows.iter().map(|r| reference_in(r, dtype)).collect();
                for &parts in FORCED {
                    let mut got = vec![-1i32; rows.len()];
                    sampler
                        .argmax_into(
                            dtype,
                            ptr as usize,
                            rows.len(),
                            vocab,
                            &mut got,
                            Some(parts),
                        )
                        .expect("argmax");
                    assert_eq!(got, expected, "case {name:?} dtype {dtype:?} parts={parts}");
                }
                // SAFETY: `ptr` came from `malloc_sync` above and is freed once.
                unsafe { cudarc::driver::result::free_sync(ptr) }.ok();
            }
        }
    }

    /// Batch sizes a serving loop actually uses, with a different winner per row
    /// so a row-indexing mistake cannot pass by coincidence.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn batched_rows_are_reduced_independently() {
        let sampler = CudaSampler::new(0).expect("cuda sampler");
        let vocab = 51_200usize;
        for batch in [1usize, 2, 4, 8] {
            let rows: Vec<Vec<f32>> = (0..batch)
                .map(|row| {
                    let mut values = vec![-1.0f32; vocab];
                    // Winners spread across the row so different part counts put
                    // them in different blocks.
                    values[(row * 6_113 + 17) % vocab] = 3.0 + row as f32;
                    values
                })
                .collect();
            let flat: Vec<u8> = rows
                .iter()
                .flat_map(|r| r.iter().flat_map(|v| v.to_le_bytes()))
                .collect();
            // SAFETY: primary context is current; owned by the test.
            let ptr = unsafe { cudarc::driver::result::malloc_sync(flat.len()) }.expect("malloc");
            // SAFETY: `ptr` holds exactly `flat.len()` bytes.
            unsafe { cudarc::driver::result::memcpy_htod_sync(ptr, &flat) }.expect("upload");
            let expected: Vec<i32> = rows.iter().map(|r| reference(r)).collect();
            for &parts in FORCED {
                let mut got = vec![-1i32; batch];
                sampler
                    .argmax_into(
                        DataType::Float32,
                        ptr as usize,
                        batch,
                        vocab,
                        &mut got,
                        Some(parts),
                    )
                    .expect("argmax");
                assert_eq!(got, expected, "batch={batch} parts={parts}");
            }
            // SAFETY: `ptr` came from `malloc_sync` above and is freed once.
            unsafe { cudarc::driver::result::free_sync(ptr) }.ok();
        }
    }

    /// Widths that divide no part count evenly, around the split threshold.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn odd_widths_reduce_correctly() {
        let sampler = CudaSampler::new(0).expect("cuda sampler");
        let block = BLOCK as usize;
        for vocab in [
            block * 2 - 1,
            block * 2,
            block * 2 + 1,
            block * 2 + 3,
            4_099,
            65_537,
            131_071,
            202_048 - 1,
        ] {
            let mut row = vec![0.25f32; vocab];
            // The last element wins, which an off-by-one in the tail cannot hide.
            row[vocab - 1] = 7.0;
            let flat: Vec<u8> = row.iter().flat_map(|v| v.to_le_bytes()).collect();
            // SAFETY: primary context is current; owned by the test.
            let ptr = unsafe { cudarc::driver::result::malloc_sync(flat.len()) }.expect("malloc");
            // SAFETY: `ptr` holds exactly `flat.len()` bytes.
            unsafe { cudarc::driver::result::memcpy_htod_sync(ptr, &flat) }.expect("upload");
            let mut got = [0i32; 1];
            sampler
                .argmax_into(DataType::Float32, ptr as usize, 1, vocab, &mut got, None)
                .expect("argmax");
            assert_eq!(got[0], (vocab - 1) as i32, "vocab={vocab}");
            // SAFETY: `ptr` came from `malloc_sync` above and is freed once.
            unsafe { cudarc::driver::result::free_sync(ptr) }.ok();
        }
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn split_matches_the_single_launch_path() {
        let sampler = CudaSampler::new(0).expect("cuda sampler");
        for (name, rows) in cases() {
            let vocab = rows[0].len();
            assert!(rows.iter().all(|r| r.len() == vocab));
            let flat: Vec<u8> = rows
                .iter()
                .flat_map(|r| r.iter().flat_map(|v| v.to_le_bytes()))
                .collect();
            // SAFETY: the primary context is current after `CudaSampler::new`;
            // this allocation is owned by the test and freed below.
            let ptr = unsafe { cudarc::driver::result::malloc_sync(flat.len()) }.expect("malloc");
            // SAFETY: `ptr` holds exactly `flat.len()` bytes.
            unsafe { cudarc::driver::result::memcpy_htod_sync(ptr, &flat) }.expect("upload");

            let expected: Vec<i32> = rows.iter().map(|r| reference(r)).collect();
            for &parts in FORCED {
                let mut got = vec![-1i32; rows.len()];
                sampler
                    .argmax_into(
                        DataType::Float32,
                        ptr as usize,
                        rows.len(),
                        vocab,
                        &mut got,
                        Some(parts),
                    )
                    .expect("argmax");
                assert_eq!(got, expected, "case {name:?} with parts={parts}");
            }
            // SAFETY: `ptr` came from `malloc_sync` above and is freed once.
            unsafe { cudarc::driver::result::free_sync(ptr) }.ok();
        }
    }

    /// Report the launch, scratch and occupancy shape of the split reduction.
    ///
    /// These are the properties that decide whether the kernel is usable inside
    /// a captured graph and how much device memory a serving loop must reserve,
    /// so they are measured rather than assumed.
    #[test]
    #[ignore = "requires a CUDA device"]
    fn split_launch_and_occupancy_shape() {
        let sampler = CudaSampler::new(0).expect("cuda sampler");
        let device = &sampler.ctx;
        let sm_count = device
            .attribute(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
            )
            .expect("sm count");
        let max_threads_per_sm = device
            .attribute(
                cudarc::driver::sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR,
            )
            .expect("threads per sm");
        for (name, function) in [
            ("argmax_part_f32", &sampler.f_part_f32),
            ("argmax_join", &sampler.f_join),
            ("argmax_f32 (one block per row)", &sampler.f_f32),
        ] {
            let blocks = function
                .occupancy_max_active_blocks_per_multiprocessor(BLOCK, 0, None)
                .expect("occupancy");
            let registers = function.num_regs().unwrap_or(-1);
            let shared = function.shared_size_bytes().unwrap_or(-1);
            let occupancy =
                f64::from(blocks) * f64::from(BLOCK) / f64::from(max_threads_per_sm) * 100.0;
            println!(
                "{name:34} regs/thread={registers:3} static shared={shared:4} B                  blocks/SM={blocks} occupancy={occupancy:.0}%"
            );
            assert!(blocks >= 1, "{name} must fit on an SM at {BLOCK} threads");
        }

        // Launch and scratch shape for the decode-sized case.
        let vocab = 202_048usize;
        let parts = argmax_parts(vocab);
        println!(
            "vocab={vocab} rows=1: parts={parts} launches=2 grid={parts}x1 block={BLOCK}              scratch={} B",
            parts * 8
        );
        assert!(
            parts > 1,
            "a decode-width row must be split across blocks, got parts={parts}"
        );
        // Scratch is one (f32, i32) pair per part per row. State the ceiling as
        // a concrete number of bytes rather than as `parts <= MAX_PARTS`, which
        // `argmax_parts` guarantees by construction and so cannot fail.
        for rows in [1usize, 8, 64] {
            let bytes = rows * parts * 8;
            assert!(
                bytes <= 128 * 1024,
                "a decode-width reduction must not need more than 128 KiB of scratch for \
                 {rows} rows, needs {bytes} B"
            );
        }
        println!("sm_count={sm_count} max_threads_per_sm={max_threads_per_sm}");

        // Part-count sensitivity for the decode-sized row. The chosen value
        // must not be beaten by a neighbour, or the tuning constant is stale.
        let host: Vec<f32> = (0..vocab).map(|i| (i % 977) as f32 * 0.001).collect();
        let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
        // SAFETY: primary context is current; owned by the test.
        let ptr = unsafe { cudarc::driver::result::malloc_sync(bytes.len()) }.expect("malloc");
        // SAFETY: `ptr` holds exactly `bytes.len()` bytes.
        unsafe { cudarc::driver::result::memcpy_htod_sync(ptr, &bytes) }.expect("upload");
        let mut timings = Vec::new();
        for candidate in [33usize, 66, parts, 132, 165, 198, MAX_PARTS] {
            let mut idx = [0i32; 1];
            for _ in 0..40 {
                sampler
                    .argmax_into(
                        DataType::Float32,
                        ptr as usize,
                        1,
                        vocab,
                        &mut idx,
                        Some(candidate),
                    )
                    .expect("argmax");
            }
            let start = std::time::Instant::now();
            const ITERS: u32 = 400;
            for _ in 0..ITERS {
                sampler
                    .argmax_into(
                        DataType::Float32,
                        ptr as usize,
                        1,
                        vocab,
                        &mut idx,
                        Some(candidate),
                    )
                    .expect("argmax");
            }
            let each = start.elapsed().as_secs_f64() * 1e6 / f64::from(ITERS);
            println!("  parts={candidate:4} {each:7.2} us end to end");
            timings.push((candidate, each));
        }
        // SAFETY: `ptr` came from `malloc_sync` above and is freed once.
        unsafe { cudarc::driver::result::free_sync(ptr) }.ok();
        let best = timings
            .iter()
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .expect("timings");
        let chosen = timings
            .iter()
            .find(|(candidate, _)| *candidate == parts)
            .expect("the chosen part count is measured");
        println!(
            "fastest part count: {} ({:.2} us); chosen {} ({:.2} us)",
            best.0, best.1, chosen.0, chosen.1
        );
        // End to end is dominated by the result copy and the synchronisation
        // around it, so neighbouring part counts land within noise of each
        // other; this only catches a constant that has gone badly stale.
        assert!(
            chosen.1 <= best.1 * 1.10,
            "the chosen part count {} ({:.2} us) is more than 10% off the best {} ({:.2} us)",
            chosen.0,
            chosen.1,
            best.0,
            best.1
        );
    }

    #[test]
    #[ignore = "requires a CUDA device"]
    fn split_is_faster_than_one_block_per_row() {
        let vocab = 202_048usize;
        let sampler = CudaSampler::new(0).expect("cuda sampler");
        let mut xorshift = 0x2545_F491_4F6C_DD1Du64;
        let host: Vec<f32> = (0..vocab)
            .map(|_| {
                xorshift ^= xorshift << 13;
                xorshift ^= xorshift >> 7;
                xorshift ^= xorshift << 17;
                (xorshift >> 40) as f32 / 16_777_216.0 - 0.5
            })
            .collect();
        let bytes: Vec<u8> = host.iter().flat_map(|v| v.to_le_bytes()).collect();
        // SAFETY: the primary context is current; owned by the test.
        let ptr = unsafe { cudarc::driver::result::malloc_sync(bytes.len()) }.expect("malloc");
        // SAFETY: `ptr` holds exactly `bytes.len()` bytes.
        unsafe { cudarc::driver::result::memcpy_htod_sync(ptr, &bytes) }.expect("upload");

        let measure = |parts: Option<usize>| -> f64 {
            let mut idx = [0i32; 1];
            for _ in 0..50 {
                sampler
                    .argmax_into(DataType::Float32, ptr as usize, 1, vocab, &mut idx, parts)
                    .expect("argmax");
            }
            let start = std::time::Instant::now();
            const ITERS: u32 = 500;
            for _ in 0..ITERS {
                sampler
                    .argmax_into(DataType::Float32, ptr as usize, 1, vocab, &mut idx, parts)
                    .expect("argmax");
            }
            start.elapsed().as_secs_f64() * 1e6 / f64::from(ITERS)
        };
        let single = measure(Some(1));
        let split = measure(None);
        // SAFETY: `ptr` came from `malloc_sync` above and is freed once.
        unsafe { cudarc::driver::result::free_sync(ptr) }.ok();
        println!("one-block-per-row {single:.2} us | split {split:.2} us");
        assert!(
            split < single,
            "split argmax must beat one block per row: {split:.2} us vs {single:.2} us"
        );
    }
}
