//! `pkg.nxrt._private::CompressedSparseAttention` v1 CUDA execution for the
//! DeepSeek-V4-Flash / GLM-5.2 compressed sparse-attention (CSA) operator.
//!
//! The fully-implemented CPU kernel in
//! `crates/onnx-runtime-ep-cpu/src/kernels/compressed_sparse_attention.rs` is the
//! authoritative numerical oracle. The production ratio-4 and ratio-128 hybrid
//! FP8 paths execute entirely on the EP stream; unsupported non-resident
//! configurations retain the diagnostic CPU-oracle staging path.
//!
//! ## Statefulness
//!
//! CSA is stateful, but the state is threaded through the graph as ordinary
//! `past_* → present_*` input/output tensors (the standard ONNX KV-cache
//! pattern), not held inside the kernel. A `prefill → decode → decode` sequence
//! feeds each step's `present_*` outputs back in as the next step's `past_*`
//! inputs. Device paths write graph-threaded `present_*` outputs directly and
//! consume those device buffers as the next step's `past_*` inputs.
//!
//! ## Capture support
//!
//! Both fully device-resident FP8 paths borrow caller-owned computational scratch,
//! read logical cursors on device, and are CUDA-graph capture compatible after
//! eager NVRTC warmup with a real caller workspace pin.
//!
//! ## Claim-time gating
//!
//! [`unsupported_reason`] rejects, at claim time, any ratio / cache-layout /
//! sink-mode / dtype / arity combination the CPU oracle does not accept (by
//! dry-running the CPU factory, which validates the full frozen-v1 attribute set,
//! plus explicit checks on the dtype-fixed inputs). This upholds the doc §4.8
//! contract: "`supports_op` must reject unsupported ratio/layout/dtype/shape
//! combinations instead of claiming the node and falling back inside the kernel."
//!
use std::borrow::Cow;
use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use cudarc::driver::{LaunchConfig, PushKernelArg};
use onnx_runtime_ep_api::{
    EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    WorkspaceExecutionPreparation, WorkspaceLayout, WorkspaceLifetime, WorkspacePreparation,
    WorkspaceRequirement, WorkspaceView,
};
use onnx_runtime_ep_cpu::kernels::compressed_sparse_attention::CompressedSparseAttentionFactory as CpuCsaFactory;
use onnx_runtime_ir::{
    DataType, DeviceId, Dim, Node, Shape, as_static_shape, compute_contiguous_strides,
};

use crate::error::{driver_err, not_implemented};
use crate::kernels::block_quant;
use crate::kernels::csa_checkpoint::{CsaAttentionMode, CsaCursors, CsaLayerMetrics, CsaMetrics};
use crate::kernels::csa_layout::CsaBufferLayout;
use crate::kernels::csa_state_group::CsaStateGroupDescriptor;
use crate::runtime::{CudaRuntime, cuptr};

const OP: &str = "CompressedSparseAttention";

/// Pooled workspace indices for the ratio-4 device-only capture path (D3).
const WS_TRANSFORMED: usize = 0;
const WS_SCORES: usize = 1;
const WS_SELECTED: usize = 2;
const WS_ATTN: usize = 3;
const WS_RATIO128_ATTN: usize = 0;
/// The fused ratio-4 dense window is capped at 128 candidates (the sliding
/// window), so `dense_candidates + topk_width <= 128 + topk_width` bounds the
/// per-row attention score scratch stride.
const RATIO4_DENSE_WINDOW: usize = 128;

/// One checked, non-owning composite. All four ratio-4 stages keep their
/// original simultaneous capacity; this does not compress live ranges.
#[derive(Clone, Copy)]
struct CsaScratchGeometry {
    rows: usize,
    heads: usize,
    index_heads: usize,
    index_dim: usize,
    records: usize,
    topk: usize,
    ratio: u64,
}

fn csa_scratch_layout(geometry: CsaScratchGeometry) -> Result<WorkspaceLayout<4>> {
    let CsaScratchGeometry {
        rows,
        heads,
        index_heads,
        index_dim,
        records,
        topk,
        ratio,
    } = geometry;
    let product = |dims: &[usize], label: &str| -> Result<usize> {
        if dims.contains(&0) {
            return Ok(0);
        }
        dims.iter().try_fold(1usize, |n, &d| n.checked_mul(d)).ok_or_else(|| not_implemented(format!("{OP}: {label} scratch geometry {dims:?} exceeds addressable capacity; reduce batch, query rows, heads or record capacity")))
    };
    let stride = RATIO4_DENSE_WINDOW
        .checked_add(if ratio == 128 { records } else { topk })
        .ok_or_else(|| {
            not_implemented(format!(
                "{OP}: attention scratch stride overflow; reduce record or selection capacity"
            ))
        })?;
    let sizes = if ratio == 128 {
        [
            product(&[rows, heads, stride, 4], "ratio-128 attention")?,
            0,
            0,
            0,
        ]
    } else {
        [
            product(&[rows, index_heads, index_dim, 4], "index transform")?,
            product(&[rows, records, 4], "index scores")?,
            product(&[rows, topk, 4], "index selection")?,
            product(&[rows, heads, stride, 4], "ratio-4 attention")?,
        ]
    };
    let mut regions = [std::alloc::Layout::new::<()>(); 4];
    for (index, size) in sizes.into_iter().enumerate() {
        if size != 0 {
            regions[index] = std::alloc::Layout::from_size_align(size, 256).map_err(|source| EpError::Backend {
                operation: "plan CSA caller scratch region; reduce batch, query or record capacity",
                source: Box::new(source),
            })?;
        }
    }
    WorkspaceLayout::new(regions)
}

fn csa_scratch_requirement(layout: &WorkspaceLayout<4>) -> Result<WorkspaceRequirement> {
    Ok(WorkspaceRequirement {
        capacity: onnx_runtime_ep_api::CapacityRange::exact(
            u64::try_from(layout.bytes()).map_err(|_| {
                not_implemented("CSA caller workspace exceeds u64; reduce scratch geometry")
            })?,
        ),
        alignment: 256,
        lifetime: WorkspaceLifetime::SessionPersistent,
    })
}

/// Device stage-7 (sparse sink-softmax attention) + stage-6 (candidate read)
/// for **ratio-128** (B1). One CUDA block computes one `(batch, query, head)`
/// output row, reproducing the CPU oracle's `ratio128_attention` numerics
/// **bit-for-bit**:
///
/// * score/value reductions accumulate in pure f32 in **ascending candidate
///   index order** (dense window first, then compressed records), matching the
///   oracle's `dot` / `accumulate_value`. `__fadd_rn` / `__fmul_rn` keep every
///   multiply-add un-fused so the device sum equals the CPU's non-FMA order.
/// * the softmax is a faithful **two-pass** max → denominator → value reduction
///   (NOT an online rescale), because a running rescale would reorder the f32
///   sum and diverge from the oracle.
/// * the learned `head_sink` is added to the denominator **after** the running
///   max, as a logit-only mass (no value contribution).
/// * `exp` is evaluated as `(float)exp((double)x)` — the same double-precision
///   evaluation the GQA reference kernel uses to match glibc's correctly-rounded
///   `expf` bit-for-bit.
///
/// An invalid/skipped candidate (the fused `-1` index: dense position past the
/// causal limit, before the `current_kv` window, or a not-yet-completed
/// compressed record) is represented by a `-inf` score and excluded from both
/// the denominator and the value reduction, exactly like the oracle.
const ATTENTION_MODULE: &str = "csa_ratio128_attention";
const ATTENTION_ENTRY: &str = "csa_ratio128_sink_attention";
const RATIO4_ATTENTION_MODULE: &str = "csa_ratio4_attention";
const RATIO4_ATTENTION_ENTRY: &str = "csa_ratio4_sink_attention";
const ATTENTION_BLOCK: u32 = 256;

/// Stage-1 ratio-128 compressor.  Deliberately one thread owns a batch row: the
/// oracle specifies an order-dependent f32 reduction for each dimension, so
/// parallel reductions are not interchangeable here.  Decode uses S=1 and the
/// short prefill is amortised by the later sparse-attention work.
const COMPRESSION_MODULE: &str = "csa_ratio128_compression";
const COMPRESSION_ENTRY: &str = "csa_ratio128_compress";
const INDEX_COMPRESSION_MODULE: &str = "csa_ratio4_index_compression";
const INDEX_COMPRESSION_ENTRY: &str = "csa_ratio4_index_compress";
/// B6 ratio-4 main KV compression (stage-1 for ratio-4). Combines the ratio-4
/// 8-slot overlapped-pool + carry-rotation structure (identical to
/// `csa_ratio4_index_compress`) with the ratio-128 hybrid FP8/BF16 583-byte
/// finalize (`csa_ratio128_compress`), so the main compressed KV cache/carry
/// (outputs 1/2) is produced fully on device. This is the last host-staged stage
/// on the ratio-4 path; with it the whole ratio-4 decode is capture-clean.
const MAIN4_COMPRESSION_MODULE: &str = "csa_ratio4_main_compression";
const MAIN4_COMPRESSION_ENTRY: &str = "csa_ratio4_main_compress";
/// B4 stage-3/4/5 ratio-4 index scoring + deterministic top-k selection.
const INDEX_SELECT_MODULE: &str = "csa_ratio4_index_select";
const INDEX_SELECT_ENTRY: &str = "csa_ratio4_index_select";
const COMPRESSION_SOURCE: &str = r#"
__device__ __forceinline__ unsigned short csa_bf16_bits(float x) {
    unsigned int bits = __float_as_uint(x);
    return (unsigned short)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float csa_bf16(float x) {
    return __uint_as_float((unsigned int)csa_bf16_bits(x) << 16);
}
extern "C" __global__ void csa_ratio128_compress(
    const float* kv, const float* gate, const float* ape, const float* norm,
    const float* past_carry, const unsigned char* past_cache,
    float* carry, unsigned char* cache,
    int batch, int sequence, int dim, int past_row_records, int cache_row_records, int cache_fp8,
    const long long* total_ptr)
{
    const int b = blockIdx.x;
    if (b >= batch || threadIdx.x != 0) return;
    const long long start = *total_ptr - (long long)sequence;
    const int past_records = (int)(start / 128);
    const int cache_records = (int)(*total_ptr / 128);
    const int carry_stride = 2 * 128 * dim;
    const int cache_width = cache_fp8 ? 583 : dim * 4;
    // The graph outputs are the next state.  Copy only the old records/carry;
    // newly completed records are written below.
    for (int i = 0; i < carry_stride; ++i) carry[b * carry_stride + i] = past_carry[b * carry_stride + i];
    for (int i = 0; i < past_records * cache_width; ++i)
        cache[b * cache_row_records * cache_width + i] = past_cache[b * past_row_records * cache_width + i];
    if (start == 0) {
        // A completed ratio-128 block consumes every slot.  Clear the complete
        // block after finalizing it (the next token writes only its own slot).
        for (int reset_slot = 0; reset_slot < 128; ++reset_slot)
            for (int d = 0; d < dim; ++d) {
                carry[b * carry_stride + (2 * reset_slot) * dim + d] = 0.0f;
                carry[b * carry_stride + (2 * reset_slot + 1) * dim + d] = __int_as_float(0xff800000);
            }
    }
    int emitted = 0;
    for (int s = 0; s < sequence; ++s) {
        const long long pos = start + s;
        const int slot = (int)(pos & 127);
        for (int d = 0; d < dim; ++d) {
            carry[b * carry_stride + (2 * slot) * dim + d] = kv[((b * sequence + s) * dim) + d];
            carry[b * carry_stride + (2 * slot + 1) * dim + d] =
                __fadd_rn(gate[((b * sequence + s) * dim) + d], ape[slot * dim + d]);
        }
        if (((pos + 1) & 127) != 0) continue;
        float record[512];
        for (int d = 0; d < dim; ++d) {
            float maximum = __int_as_float(0xff800000);
            for (int j = 0; j < 128; ++j)
                maximum = fmaxf(maximum, carry[b * carry_stride + (2 * j + 1) * dim + d]);
            float denominator = 0.0f, numerator = 0.0f;
            for (int j = 0; j < 128; ++j) {
                float score = carry[b * carry_stride + (2 * j + 1) * dim + d];
                if (score == __int_as_float(0xff800000)) continue;
                float weight = (float)exp((double)__fsub_rn(score, maximum));
                denominator = __fadd_rn(denominator, weight);
                numerator = __fadd_rn(numerator, __fmul_rn(weight, carry[b * carry_stride + (2 * j) * dim + d]));
            }
            record[d] = csa_bf16(__fdiv_rn(numerator, denominator));
        }
        float square_sum = 0.0f;
        for (int d = 0; d < dim; ++d)
            square_sum = __fadd_rn(square_sum, __fmul_rn(record[d], record[d]));
        float inverse_rms = __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(square_sum, (float)dim), 1.0e-6f)));
        for (int d = 0; d < dim; ++d)
            record[d] = csa_bf16(__fmul_rn(__fmul_rn(record[d], inverse_rms), norm[d]));
        // The compressed RoPE tail is BF16-rounded after each component, just
        // as the frozen CPU finalize path does.
        for (int pair = 0; pair < 32; ++pair) {
            float ramp = fminf(1.0f, fmaxf(0.0f, ((float)pair - 15.0f) / 10.0f));
            float base = powf(160000.0f, -((float)(2 * pair)) / 64.0f);
            float frequency = __fadd_rn(__fmul_rn(base, 1.0f - ramp), __fmul_rn(base / 16.0f, ramp));
            float sn, cs; sincosf((float)(pos - 127) * frequency, &sn, &cs);
            int d = 448 + 2 * pair; float re = record[d], im = record[d + 1];
            record[d] = csa_bf16(__fsub_rn(__fmul_rn(re, cs), __fmul_rn(im, sn)));
            record[d + 1] = csa_bf16(__fadd_rn(__fmul_rn(re, sn), __fmul_rn(im, cs)));
        }
        const int out = past_records + emitted++;
        if (cache_fp8) {
            unsigned char* dst = cache + (b * cache_row_records + out) * 583;
            for (int block = 0; block < 7; ++block)
                quantize_fp8_e4m3_block(record + block * 64, dst + block * 65, dst + block * 65 + 1);
            for (int d = 0; d < 64; ++d) {
                unsigned short bits = csa_bf16_bits(record[448 + d]);
                dst[455 + 2 * d] = (unsigned char)bits;
                dst[455 + 2 * d + 1] = (unsigned char)(bits >> 8);
            }
        } else {
            float* dst = (float*)cache + (b * cache_row_records + out) * dim;
            // The f32 cache is the logical dequantized view of the frozen
            // FP8/BF16 record format, not the pre-quantization RMSNorm row.
            // Preserve the same block quantize/dequantize step as the CPU
            // oracle before exposing the non-RoPE values.
            for (int block = 0; block < 7; ++block) {
                unsigned char scale, packed[64];
                quantize_fp8_e4m3_block(record + block * 64, &scale, packed);
                const float scale_value = e8m0_scale(scale);
                for (int d = 0; d < 64; ++d)
                    record[block * 64 + d] = decode_e4m3fn(packed[d]) * scale_value;
            }
            for (int d = 0; d < dim; ++d) dst[d] = record[d];
        }
        for (int reset_slot = 0; reset_slot < 128; ++reset_slot)
            for (int d = 0; d < dim; ++d) {
                carry[b * carry_stride + (2 * reset_slot) * dim + d] = 0.0f;
                carry[b * carry_stride + (2 * reset_slot + 1) * dim + d] = __int_as_float(0xff800000);
            }
    }
}
"#;
const INDEX_COMPRESSION_SOURCE: &str = r#"
__device__ __forceinline__ unsigned short csa_index_bf16_bits(float x) {
    unsigned int bits = __float_as_uint(x);
    return (unsigned short)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float csa_index_bf16(float x) {
    return __uint_as_float((unsigned int)csa_index_bf16_bits(x) << 16);
}
extern "C" __global__ void csa_ratio4_index_compress(
    const float* kv, const float* gate, const float* ape, const float* norm,
    const unsigned char* past_key, const float* past_carry,
    unsigned char* key, float* carry,
    int batch, int sequence, int dim, int rope_dim, int past_row_records, int key_row_records,
    const long long* total_ptr)
{
    const int b = blockIdx.x;
    if (b >= batch || threadIdx.x != 0) return;
    const long long start = *total_ptr - (long long)sequence;
    const int past_records = (int)(start / 4);
    const int source_width = 2 * dim;
    const int carry_stride = 8 * 2 * source_width;
    for (int i = 0; i < carry_stride; ++i) carry[b * carry_stride + i] = past_carry[b * carry_stride + i];
    for (int i = 0; i < past_records * 68; ++i)
        key[(b * key_row_records) * 68 + i] = past_key[(b * past_row_records) * 68 + i];
    const float NEG = __int_as_float(0xff800000);
    if (start == 0) {
        for (int slot = 0; slot < 8; ++slot)
            for (int state = 0; state < 2; ++state)
                for (int d = 0; d < source_width; ++d)
                    carry[b * carry_stride + ((slot * 2 + state) * source_width + d)] =
                        state == 0 ? 0.0f : NEG;
    }
    int emitted = 0;
    for (int s = 0; s < sequence; ++s) {
        const long long pos = start + s;
        const int phase = (int)(pos & 3);
        const int slot = 4 + phase;
        for (int d = 0; d < source_width; ++d) {
            carry[b * carry_stride + ((slot * 2) * source_width + d)] =
                kv[((b * sequence + s) * source_width) + d];
            carry[b * carry_stride + ((slot * 2 + 1) * source_width + d)] =
                __fadd_rn(gate[((b * sequence + s) * source_width) + d], ape[phase * source_width + d]);
        }
        if (((pos + 1) & 3) != 0) continue;

        float record[128];
        for (int d = 0; d < dim; ++d) {
            float maximum = NEG;
            for (int candidate = 0; candidate < 8; ++candidate) {
                const int source_dim = candidate < 4 ? d : dim + d;
                maximum = fmaxf(maximum,
                    carry[b * carry_stride + ((candidate * 2 + 1) * source_width + source_dim)]);
            }
            float numerator = 0.0f, denominator = 0.0f;
            for (int candidate = 0; candidate < 8; ++candidate) {
                const int source_dim = candidate < 4 ? d : dim + d;
                const float score =
                    carry[b * carry_stride + ((candidate * 2 + 1) * source_width + source_dim)];
                if (score == NEG) continue;
                const float weight = (float)exp((double)__fsub_rn(score, maximum));
                numerator = __fadd_rn(numerator, __fmul_rn(weight,
                    carry[b * carry_stride + ((candidate * 2) * source_width + source_dim)]));
                denominator = __fadd_rn(denominator, weight);
            }
            record[d] = csa_index_bf16(__fdiv_rn(numerator, denominator));
        }
        float square_sum = 0.0f;
        for (int d = 0; d < dim; ++d)
            square_sum = __fadd_rn(square_sum, __fmul_rn(record[d], record[d]));
        const float inverse_rms =
            __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(square_sum, (float)dim), 1.0e-6f)));
        for (int d = 0; d < dim; ++d)
            record[d] = csa_index_bf16(__fmul_rn(__fmul_rn(record[d], inverse_rms), norm[d]));
        for (int pair = 0; pair < rope_dim / 2; ++pair) {
            const float ramp = fminf(1.0f, fmaxf(0.0f, ((float)pair - 15.0f) / 10.0f));
            const float base = powf(160000.0f, -((float)(2 * pair)) / (float)rope_dim);
            const float frequency =
                __fadd_rn(__fmul_rn(base, 1.0f - ramp), __fmul_rn(base / 16.0f, ramp));
            float sn, cs; sincosf((float)(pos - 3) * frequency, &sn, &cs);
            const int d = dim - rope_dim + 2 * pair;
            const float re = record[d], im = record[d + 1];
            record[d] = csa_index_bf16(__fsub_rn(__fmul_rn(re, cs), __fmul_rn(im, sn)));
            record[d + 1] = csa_index_bf16(__fadd_rn(__fmul_rn(re, sn), __fmul_rn(im, cs)));
        }
        for (int span = 1; span < dim; span *= 2)
            for (int base = 0; base < dim; base += 2 * span)
                for (int offset = 0; offset < span; ++offset) {
                    const float left = record[base + offset];
                    const float right = record[base + offset + span];
                    record[base + offset] = __fadd_rn(left, right);
                    record[base + offset + span] = __fsub_rn(left, right);
                }
        const float hadamard_scale = __frcp_rn(__fsqrt_rn((float)dim));
        for (int d = 0; d < dim; ++d) record[d] = csa_index_bf16(__fmul_rn(record[d], hadamard_scale));
        unsigned char* dst = key + (b * key_row_records + past_records + emitted++) * 68;
        for (int block = 0; block < 4; ++block)
            quantize_fp4_e2m1_block(record + 32 * block, dst + 17 * block, dst + 17 * block + 1);

        for (int previous = 0; previous < 4; ++previous)
            for (int state = 0; state < 2; ++state)
                for (int d = 0; d < source_width; ++d) {
                    const int from = ((4 + previous) * 2 + state) * source_width + d;
                    const int to = (previous * 2 + state) * source_width + d;
                    carry[b * carry_stride + to] = carry[b * carry_stride + from];
                    carry[b * carry_stride + from] = state == 0 ? 0.0f : NEG;
                }
    }
}
"#;
const MAIN4_COMPRESSION_SOURCE: &str = r#"
__device__ __forceinline__ unsigned short csa_main4_bf16_bits(float x) {
    unsigned int bits = __float_as_uint(x);
    return (unsigned short)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float csa_main4_bf16(float x) {
    return __uint_as_float((unsigned int)csa_main4_bf16_bits(x) << 16);
}
extern "C" __global__ void csa_ratio4_main_compress(
    const float* kv, const float* gate, const float* ape, const float* norm,
    const unsigned char* past_cache, const float* past_carry,
    unsigned char* cache, float* carry,
    int batch, int sequence, int dim, int rope_dim, int past_row_records, int cache_row_records,
    const long long* total_ptr)
{
    const int b = blockIdx.x;
    if (b >= batch || threadIdx.x != 0) return;
    const long long start = *total_ptr - (long long)sequence;
    const int past_records = (int)(start / 4);
    const int source_width = 2 * dim;
    const int carry_stride = 8 * 2 * source_width;
    const int cache_width = 583;
    // The graph outputs are the next state.  Copy the old carry/records; newly
    // completed records are written below (stable-address, in-place update).
    for (int i = 0; i < carry_stride; ++i) carry[b * carry_stride + i] = past_carry[b * carry_stride + i];
    for (int i = 0; i < past_records * cache_width; ++i)
        cache[(b * cache_row_records) * cache_width + i] = past_cache[(b * past_row_records) * cache_width + i];
    const float NEG = __int_as_float(0xff800000);
    if (start == 0) {
        for (int slot = 0; slot < 8; ++slot)
            for (int state = 0; state < 2; ++state)
                for (int d = 0; d < source_width; ++d)
                    carry[b * carry_stride + ((slot * 2 + state) * source_width + d)] =
                        state == 0 ? 0.0f : NEG;
    }
    int emitted = 0;
    for (int s = 0; s < sequence; ++s) {
        const long long pos = start + s;
        const int phase = (int)(pos & 3);
        const int slot = 4 + phase;
        for (int d = 0; d < source_width; ++d) {
            carry[b * carry_stride + ((slot * 2) * source_width + d)] =
                kv[((b * sequence + s) * source_width) + d];
            carry[b * carry_stride + ((slot * 2 + 1) * source_width + d)] =
                __fadd_rn(gate[((b * sequence + s) * source_width) + d], ape[phase * source_width + d]);
        }
        if (((pos + 1) & 3) != 0) continue;
        const long long block_start = pos + 1 - 4;

        float record[512];
        // Overlapped 8-candidate FP32 softmax pool (identical to the index stream).
        for (int d = 0; d < dim; ++d) {
            float maximum = NEG;
            for (int candidate = 0; candidate < 8; ++candidate) {
                const int source_dim = candidate < 4 ? d : dim + d;
                maximum = fmaxf(maximum,
                    carry[b * carry_stride + ((candidate * 2 + 1) * source_width + source_dim)]);
            }
            float numerator = 0.0f, denominator = 0.0f;
            for (int candidate = 0; candidate < 8; ++candidate) {
                const int source_dim = candidate < 4 ? d : dim + d;
                const float score =
                    carry[b * carry_stride + ((candidate * 2 + 1) * source_width + source_dim)];
                if (score == NEG) continue;
                const float weight = (float)exp((double)__fsub_rn(score, maximum));
                numerator = __fadd_rn(numerator, __fmul_rn(weight,
                    carry[b * carry_stride + ((candidate * 2) * source_width + source_dim)]));
                denominator = __fadd_rn(denominator, weight);
            }
            record[d] = csa_main4_bf16(__fdiv_rn(numerator, denominator));
        }
        // RMSNorm → learned scale (hybrid FP8/BF16 finalize, ratio-128 identical).
        float square_sum = 0.0f;
        for (int d = 0; d < dim; ++d)
            square_sum = __fadd_rn(square_sum, __fmul_rn(record[d], record[d]));
        const float inverse_rms =
            __frcp_rn(__fsqrt_rn(__fadd_rn(__fdiv_rn(square_sum, (float)dim), 1.0e-6f)));
        for (int d = 0; d < dim; ++d)
            record[d] = csa_main4_bf16(__fmul_rn(__fmul_rn(record[d], inverse_rms), norm[d]));
        // Compressed RoPE tail (BF16-rounded per component), block-start phase.
        for (int pair = 0; pair < rope_dim / 2; ++pair) {
            const float ramp = fminf(1.0f, fmaxf(0.0f, ((float)pair - 15.0f) / 10.0f));
            const float base = powf(160000.0f, -((float)(2 * pair)) / (float)rope_dim);
            const float frequency =
                __fadd_rn(__fmul_rn(base, 1.0f - ramp), __fmul_rn(base / 16.0f, ramp));
            float sn, cs; sincosf((float)block_start * frequency, &sn, &cs);
            const int d = dim - rope_dim + 2 * pair;
            const float re = record[d], im = record[d + 1];
            record[d] = csa_main4_bf16(__fsub_rn(__fmul_rn(re, cs), __fmul_rn(im, sn)));
            record[d + 1] = csa_main4_bf16(__fadd_rn(__fmul_rn(re, sn), __fmul_rn(im, cs)));
        }
        unsigned char* dst = cache + (b * cache_row_records + past_records + emitted++) * cache_width;
        for (int block = 0; block < 7; ++block)
            quantize_fp8_e4m3_block(record + block * 64, dst + block * 65, dst + block * 65 + 1);
        for (int d = 0; d < rope_dim; ++d) {
            unsigned short bits = csa_main4_bf16_bits(record[dim - rope_dim + d]);
            dst[455 + 2 * d] = (unsigned char)bits;
            dst[455 + 2 * d + 1] = (unsigned char)(bits >> 8);
        }
        // Rotate current slots (4..8) into the previous window (0..4), clearing
        // the current slots for the next block (identical to the index stream).
        for (int previous = 0; previous < 4; ++previous)
            for (int state = 0; state < 2; ++state)
                for (int d = 0; d < source_width; ++d) {
                    const int from = ((4 + previous) * 2 + state) * source_width + d;
                    const int to = (previous * 2 + state) * source_width + d;
                    carry[b * carry_stride + to] = carry[b * carry_stride + from];
                    carry[b * carry_stride + from] = state == 0 ? 0.0f : NEG;
                }
    }
}
"#;
/// B4 stages 3–5 for ratio-4: index-query finalize (RoPE → Hadamard `1/√ID` →
/// FP4 E2M1 round-trip), `dot → relu → weighted-head-sum` scoring with causal +
/// valid-length masking, and a deterministic top-k selection reproducing the CPU
/// oracle's `select_ratio4_topk` **bit-for-bit**:
///
/// * one CUDA block owns one `(batch, query)` row; a single thread runs the
///   order-dependent reductions so the f32 accumulation order equals the CPU
///   oracle (`dot` sums ascending in the dimension index; the head sum accrues
///   ascending in the head index). `__fadd_rn`/`__fmul_rn` keep every
///   multiply-add un-fused.
/// * the index-query finalize reuses the frozen index-record math (the same
///   `csa_index_bf16`, compressed-RoPE, Hadamard `1/√ID`, and FP4 E2M1
///   round-trip primitives proven bit-identical in B3), just keyed on the query
///   position and without the RMSNorm/pooling stages.
/// * the candidate keys are dequantized on the fly from the freshly written
///   `present_index_key` FP4 buffer — identical values, in the identical
///   ascending-dimension order, to the oracle's `all_index_logical`.
/// * selection reproduces PyTorch `topk(..., largest=True, sorted=True)` exactly
///   as the oracle freezes it: a strict total order of `(-score, +record)` using
///   Rust's `f32::total_cmp` on the bit-identical scores, with `-1` padding for
///   the unfilled tail when fewer than `topk_width` causal records exist. The
///   oracle rejects exact `==` score ties, so the ascending-record tiebreak is a
///   determinism guard that never triggers for an accepted input.
const INDEX_SELECT_SOURCE: &str = r#"
__device__ __forceinline__ unsigned short csa_sel_bf16_bits(float x) {
    unsigned int bits = __float_as_uint(x);
    return (unsigned short)((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ float csa_sel_bf16(float x) {
    return __uint_as_float((unsigned int)csa_sel_bf16_bits(x) << 16);
}
// Rust `f32::total_cmp`: a strict total order over the raw bit patterns.
__device__ __forceinline__ int csa_total_cmp(float a, float b) {
    int ia = __float_as_int(a);
    int ib = __float_as_int(b);
    ia ^= (int)(((unsigned int)(ia >> 31)) >> 1);
    ib ^= (int)(((unsigned int)(ib >> 31)) >> 1);
    return ia < ib ? -1 : (ia > ib ? 1 : 0);
}
// Record `a` ranks strictly before record `b` under `sorted=True, largest=True`:
// higher score first (descending `total_cmp`), then lower original record index.
__device__ __forceinline__ bool csa_rank_before(float sa, int ia, float sb, int ib) {
    const int c = csa_total_cmp(sa, sb);
    if (c > 0) return true;
    if (c < 0) return false;
    return ia < ib;
}
extern "C" __global__ void csa_ratio4_index_select(
    const float* index_query,        // [batch, sequence, index_heads, index_dim]
    const float* index_weight,       // [batch, sequence, index_heads]
    const unsigned char* index_key,  // [batch, records, 68] packed FP4 E2M1
    float* transformed,              // [batch * sequence * index_heads * index_dim] scratch
    float* scores,                   // [batch, sequence, records] scratch
    int* selected,                   // [batch, sequence, topk_width] scratch
    int batch, int sequence, int index_heads, int index_dim, int rope_dim,
    int record_capacity, const long long* total_ptr, int topk_width)
{
    const int bs = blockIdx.x;
    if (bs >= batch * sequence || threadIdx.x != 0) return;
    const int s = bs % sequence;
    const int b = bs / sequence;
    // B6: the logical cursor is read on device from `total_sequence_length`.
    const long long start = *total_ptr - (long long)sequence;
    const long long position = start + (long long)s;
    long long valid_ll = (position + 1) / 4;
    int limit = record_capacity;
    if (valid_ll < (long long)limit) limit = (int)valid_ll;
    if (limit < 0) limit = 0;

    // weight_scale = (1 / sqrt(index_dim)) / sqrt(index_heads), matching the
    // oracle's two-step division exactly.
    float weight_scale = __fdiv_rn(1.0f, __fsqrt_rn((float)index_dim));
    weight_scale = __fdiv_rn(weight_scale, __fsqrt_rn((float)index_heads));

    // Stage 3: finalize every index-query head for this (batch, query) row.
    const int query_stride = index_heads * index_dim;
    for (int head = 0; head < index_heads; ++head) {
        float* q = transformed + ((long long)bs * query_stride) + (long long)head * index_dim;
        const float* src =
            index_query + ((((long long)(b * sequence + s) * index_heads + head) * index_dim));
        for (int d = 0; d < index_dim; ++d) q[d] = csa_sel_bf16(src[d]);
        // Compressed RoPE on the last `rope_dim` components, keyed on `position`.
        for (int pair = 0; pair < rope_dim / 2; ++pair) {
            const float ramp = fminf(1.0f, fmaxf(0.0f, ((float)pair - 15.0f) / 10.0f));
            const float base = powf(160000.0f, -((float)(2 * pair)) / (float)rope_dim);
            const float frequency =
                __fadd_rn(__fmul_rn(base, 1.0f - ramp), __fmul_rn(base / 16.0f, ramp));
            float sn, cs; sincosf((float)position * frequency, &sn, &cs);
            const int d = index_dim - rope_dim + 2 * pair;
            const float re = q[d], im = q[d + 1];
            q[d]     = csa_sel_bf16(__fsub_rn(__fmul_rn(re, cs), __fmul_rn(im, sn)));
            q[d + 1] = csa_sel_bf16(__fadd_rn(__fmul_rn(re, sn), __fmul_rn(im, cs)));
        }
        // Hadamard transform (plain f32 add/sub), then bf16 `1/√ID` scaling.
        for (int span = 1; span < index_dim; span *= 2)
            for (int base2 = 0; base2 < index_dim; base2 += 2 * span)
                for (int offset = 0; offset < span; ++offset) {
                    const float left = q[base2 + offset];
                    const float right = q[base2 + offset + span];
                    q[base2 + offset] = __fadd_rn(left, right);
                    q[base2 + offset + span] = __fsub_rn(left, right);
                }
        const float hadamard_scale = __frcp_rn(__fsqrt_rn((float)index_dim));
        for (int d = 0; d < index_dim; ++d) q[d] = csa_sel_bf16(__fmul_rn(q[d], hadamard_scale));
        // FP4 E2M1 round-trip: quantize each block, then dequantize back in place.
        for (int block = 0; block < index_dim / 32; ++block) {
            unsigned char scale_byte; unsigned char packed[16];
            quantize_fp4_e2m1_block(q + 32 * block, &scale_byte, packed);
            const float block_scale = e8m0_scale(scale_byte);
            for (int pair = 0; pair < 16; ++pair) {
                const unsigned char byte = packed[pair];
                q[32 * block + 2 * pair]     = decode_e2m1(byte) * block_scale;
                q[32 * block + 2 * pair + 1] = decode_e2m1(byte >> 4) * block_scale;
            }
        }
    }

    // Stage 4: score each causal candidate record.
    const int weight_row = (b * sequence + s) * index_heads;
    float* row_scores = scores + ((long long)(b * sequence + s) * record_capacity);
    for (int record = 0; record < limit; ++record) {
        const unsigned char* key = index_key + ((long long)b * record_capacity + record) * 68;
        float score = 0.0f;
        for (int head = 0; head < index_heads; ++head) {
            const float* q = transformed + ((long long)bs * query_stride) + (long long)head * index_dim;
            float acc = 0.0f;
            for (int block = 0; block < index_dim / 32; ++block) {
                const float block_scale = e8m0_scale(key[17 * block]);
                for (int pair = 0; pair < 16; ++pair) {
                    const unsigned char byte = key[17 * block + 1 + pair];
                    const int d = 32 * block + 2 * pair;
                    acc = __fadd_rn(acc, __fmul_rn(q[d], decode_e2m1(byte) * block_scale));
                    acc = __fadd_rn(acc, __fmul_rn(q[d + 1], decode_e2m1(byte >> 4) * block_scale));
                }
            }
            const float relu = fmaxf(acc, 0.0f);
            const float weight = index_weight[weight_row + head];
            score = __fadd_rn(score, __fmul_rn(__fmul_rn(relu, weight), weight_scale));
        }
        row_scores[record] = score;
    }

    // Stage 5: deterministic top-k selection over the frozen total order.
    int* row_selected = selected + ((long long)(b * sequence + s) * topk_width);
    for (int slot = 0; slot < topk_width; ++slot) row_selected[slot] = -1;
    int prev = -1; float prev_score = 0.0f;
    for (int slot = 0; slot < topk_width; ++slot) {
        int best = -1; float best_score = 0.0f;
        for (int record = 0; record < limit; ++record) {
            const float sr = row_scores[record];
            // Skip any record that ranks at or before the previously chosen one.
            if (prev != -1 && !csa_rank_before(prev_score, prev, sr, record)) continue;
            if (best == -1 || csa_rank_before(sr, record, best_score, best)) {
                best = record; best_score = sr;
            }
        }
        if (best == -1) break;  // fewer causal records than topk_width: leave -1.
        row_selected[slot] = best;
        prev = best; prev_score = best_score;
    }
}
"#;
/// B6 device replicate: broadcast the shared per-`(batch, query)` selected index
/// set across every index head into `selected_indices` (output 5), replacing the
/// B4 host readback + host replicate + H2D. One thread owns one output slot, so
/// the launch is capture-clean.
const INDEX_REPLICATE_MODULE: &str = "csa_ratio4_index_replicate";
const INDEX_REPLICATE_ENTRY: &str = "csa_ratio4_index_replicate";
const INDEX_REPLICATE_SOURCE: &str = r#"
extern "C" __global__ void csa_ratio4_index_replicate(
    const int* shared,   // [batch, sequence, topk_width]
    int* selected,       // [batch, index_heads, sequence, topk_width]
    int batch, int index_heads, int sequence, int topk_width)
{
    const long long total = (long long)batch * index_heads * sequence * topk_width;
    const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int slot = (int)(i % topk_width);
    long long tmp = i / topk_width;
    const int s = (int)(tmp % sequence);
    tmp /= sequence;
    // tmp = b * index_heads + head; the shared set is head-independent.
    const int b = (int)(tmp / index_heads);
    selected[i] = shared[((long long)b * sequence + s) * topk_width + slot];
}
"#;
const ATTENTION_SOURCE: &str = r#"
extern "C" __global__ void csa_ratio128_sink_attention(
    const float* query,        // [batch, sequence, heads, dim]
    const float* current_kv,   // [batch, current_kv_len, dim]
    const unsigned char* compressed,
    const float* sink,         // [heads]
    const float* bias,
    float* output,             // [batch, sequence, heads, dim]
    float* scores,             // [rows * scratch_stride] scratch
    int batch, int sequence, int heads, int dim,
    int current_kv_len,
    const long long* total_ptr,
    int compressed_capacity,
    int scratch_stride,
    int cache_fp8,
    int bias_present, int bias_b, int bias_h, int bias_s, int bias_k,
    float scale)
{
    const int row = blockIdx.x;
    const int rows = batch * sequence * heads;
    if (row >= rows) return;
    const int h = row % heads;
    int tmp = row / heads;
    const int s = tmp % sequence;
    const int b = tmp / sequence;

    const float NEG = __int_as_float(0xff800000);
    const long long total = *total_ptr;
    const long long query_start = total - (long long)sequence;
    const long long current_kv_base = total - (long long)current_kv_len;
    int dense_candidates = 128;
    if (query_start == 0) dense_candidates = current_kv_len < 128 ? current_kv_len : 128;
    const long long position = query_start + (long long)s;
    long long window = position + 1 - 128;
    if (window < 0) window = 0;
    const long long dense_start = current_kv_base > window ? current_kv_base : window;
    const long long valid_compressed = (position + 1) / 128;
    int comp_limit = compressed_capacity < (int)valid_compressed
        ? compressed_capacity : (int)valid_compressed;
    const int candidate_count = dense_candidates + comp_limit;

    float* row_scores = scores + (long long)row * scratch_stride;
    const long long q_base = ((long long)(b * sequence + s) * heads + h) * dim;

    __shared__ float s_max;
    __shared__ float s_denom;
    __shared__ int s_valid;

    if (threadIdx.x == 0) {
        for (int c = 0; c < candidate_count; ++c) row_scores[c] = NEG;
        float maximum = NEG;
        // Dense window candidates, ascending absolute position.
        for (int c = 0; c < dense_candidates; ++c) {
            const long long absolute = dense_start + (long long)c;
            if (absolute > position) continue;
            const long long relative = absolute - current_kv_base;
            if (relative >= (long long)current_kv_len) continue;
            const float* kv = current_kv + ((long long)b * current_kv_len + relative) * dim;
            float acc = 0.0f;
            for (int d = 0; d < dim; ++d)
                acc = __fadd_rn(acc, __fmul_rn(query[q_base + d], kv[d]));
            float score = __fmul_rn(acc, scale);
            if (bias_present) {
                const int bb = bias_b == 1 ? 0 : b;
                const int bh = bias_h == 1 ? 0 : h;
                const int bq = bias_s == 1 ? 0 : s;
                const int bk = bias_k == 1 ? 0 : c;
                score = __fadd_rn(score, bias[(((bb * bias_h + bh) * bias_s + bq) * bias_k + bk)]);
            }
            row_scores[c] = score;
            maximum = fmaxf(maximum, score);
        }
        // Completed compressed records, ascending.
        for (int rec = 0; rec < comp_limit; ++rec) {
            float acc = 0.0f;
            if (cache_fp8) {
                const unsigned char* packed = compressed
                    + ((long long)b * compressed_capacity + rec) * 583;
                for (int block = 0; block < 7; ++block) {
                    const float block_scale = e8m0_scale(packed[65 * block]);
                    for (int d = 0; d < 64; ++d)
                        acc = __fadd_rn(acc, __fmul_rn(query[q_base + 64 * block + d],
                            decode_e4m3fn(packed[65 * block + 1 + d]) * block_scale));
                }
                for (int d = 448; d < dim; ++d) {
                    const int tail = d - 448;
                    const unsigned short bits = (unsigned short)packed[455 + 2 * tail]
                        | ((unsigned short)packed[455 + 2 * tail + 1] << 8);
                    acc = __fadd_rn(acc, __fmul_rn(query[q_base + d],
                        __uint_as_float((unsigned int)bits << 16)));
                }
            } else {
                const float* kv = (const float*)compressed
                    + ((long long)b * compressed_capacity + rec) * dim;
                for (int d = 0; d < dim; ++d)
                    acc = __fadd_rn(acc, __fmul_rn(query[q_base + d], kv[d]));
            }
            const int candidate = dense_candidates + rec;
            float score = __fmul_rn(acc, scale);
            if (bias_present) {
                const int bb = bias_b == 1 ? 0 : b;
                const int bh = bias_h == 1 ? 0 : h;
                const int bq = bias_s == 1 ? 0 : s;
                const int bk = bias_k == 1 ? 0 : candidate;
                score = __fadd_rn(score, bias[(((bb * bias_h + bh) * bias_s + bq) * bias_k + bk)]);
            }
            row_scores[candidate] = score;
            maximum = fmaxf(maximum, score);
        }
        if (maximum == NEG) {
            s_valid = 0;
        } else {
            float denom = 0.0f;
            for (int c = 0; c < candidate_count; ++c) {
                if (row_scores[c] != NEG)
                    denom = __fadd_rn(denom, (float)exp((double)(row_scores[c] - maximum)));
            }
            // Sink is a logit-only denominator mass, added after the max.
            denom = __fadd_rn(denom, (float)exp((double)(sink[h] - maximum)));
            s_denom = denom;
            s_valid = 1;
        }
        s_max = maximum;
    }
    __syncthreads();

    if (s_valid == 0) {
        for (int d = threadIdx.x; d < dim; d += blockDim.x)
            output[q_base + d] = 0.0f;
        return;
    }

    const float maximum = s_max;
    const float denom = s_denom;
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float result = 0.0f;
        for (int c = 0; c < candidate_count; ++c) {
            const float score = row_scores[c];
            if (score == NEG) continue;
            const float prob = (float)exp((double)(score - maximum)) / denom;
            float val;
            if (c < dense_candidates) {
                const long long absolute = dense_start + (long long)c;
                const long long relative = absolute - current_kv_base;
                val = current_kv[(((long long)b * current_kv_len + relative) * dim) + d];
            } else {
                const int rec = c - dense_candidates;
                if (cache_fp8) {
                    const unsigned char* packed = compressed
                        + ((long long)b * compressed_capacity + rec) * 583;
                    if (d < 448) {
                        const int block = d / 64, in_block = d % 64;
                        val = decode_e4m3fn(packed[65 * block + 1 + in_block])
                            * e8m0_scale(packed[65 * block]);
                    } else {
                        const int tail = d - 448;
                        const unsigned short bits = (unsigned short)packed[455 + 2 * tail]
                            | ((unsigned short)packed[455 + 2 * tail + 1] << 8);
                        val = __uint_as_float((unsigned int)bits << 16);
                    }
                } else {
                    val = ((const float*)compressed)
                        [(((long long)b * compressed_capacity + rec) * dim) + d];
                }
            }
            result = __fadd_rn(result, __fmul_rn(prob, val));
        }
        output[q_base + d] = result;
    }
}
"#;
const RATIO4_ATTENTION_SOURCE: &str = r#"
extern "C" __global__ void csa_ratio4_sink_attention(
    const float* query, const float* current_kv, const unsigned char* compressed,
    const int* selected, const float* sink, const float* bias, float* output, float* scores,
    int batch, int sequence, int heads, int dim, int current_kv_len,
    const long long* total_ptr, int compressed_capacity,
    int index_heads, int topk_width, int scratch_stride,
    int bias_present, int bias_b, int bias_h, int bias_s, int bias_k, float scale)
{
    const int row = blockIdx.x;
    const int rows = batch * sequence * heads;
    if (row >= rows) return;
    const int h = row % heads;
    const int bs = row / heads;
    const int s = bs % sequence;
    const int b = bs / sequence;
    const float NEG = __int_as_float(0xff800000);
    // B6: derive the logical cursors on device from `total_sequence_length`.
    const long long total = *total_ptr;
    const int valid_records = (int)(total / 4);
    const long long query_start = total - (long long)sequence;
    const long long current_kv_base = total - (long long)current_kv_len;
    int dense_candidates = 128;
    if (query_start == 0) dense_candidates = current_kv_len < 128 ? current_kv_len : 128;
    const int candidate_count = dense_candidates + topk_width;
    const long long position = query_start + (long long)s;
    long long window = position + 1 - 128;
    if (window < 0) window = 0;
    const long long dense_start = current_kv_base > window ? current_kv_base : window;
    float* row_scores = scores + (long long)row * scratch_stride;
    const long long q_base = ((long long)(b * sequence + s) * heads + h) * dim;
    const int selected_base = ((b * index_heads) * sequence + s) * topk_width;
    __shared__ float s_max;
    __shared__ float s_denom;
    __shared__ int s_valid;
    if (threadIdx.x == 0) {
        for (int c = 0; c < candidate_count; ++c) row_scores[c] = NEG;
        float maximum = NEG;
        for (int c = 0; c < dense_candidates; ++c) {
            const long long absolute = dense_start + (long long)c;
            if (absolute > position) continue;
            const long long relative = absolute - current_kv_base;
            if (relative < 0 || relative >= (long long)current_kv_len) continue;
            const float* kv = current_kv + ((long long)b * current_kv_len + relative) * dim;
            float acc = 0.0f;
            for (int d = 0; d < dim; ++d)
                acc = __fadd_rn(acc, __fmul_rn(query[q_base + d], kv[d]));
            float score = __fmul_rn(acc, scale);
            if (bias_present) {
                const int bb = bias_b == 1 ? 0 : b;
                const int bh = bias_h == 1 ? 0 : h;
                const int bq = bias_s == 1 ? 0 : s;
                const int bk = bias_k == 1 ? 0 : c;
                score = __fadd_rn(score, bias[(((bb * bias_h + bh) * bias_s + bq) * bias_k + bk)]);
            }
            row_scores[c] = score; maximum = fmaxf(maximum, score);
        }
        for (int slot = 0; slot < topk_width; ++slot) {
            const int record = selected[selected_base + slot];
            if (record < 0 || record >= valid_records) continue;
            const unsigned char* packed = compressed + ((long long)b * compressed_capacity + record) * 583;
            float acc = 0.0f;
            for (int block = 0; block < 7; ++block) {
                const float block_scale = e8m0_scale(packed[65 * block]);
                for (int d = 0; d < 64; ++d)
                    acc = __fadd_rn(acc, __fmul_rn(query[q_base + 64 * block + d],
                        decode_e4m3fn(packed[65 * block + 1 + d]) * block_scale));
            }
            for (int d = 448; d < dim; ++d) {
                const int tail = d - 448;
                const unsigned short bits = (unsigned short)packed[455 + 2 * tail]
                    | ((unsigned short)packed[455 + 2 * tail + 1] << 8);
                acc = __fadd_rn(acc, __fmul_rn(query[q_base + d],
                    __uint_as_float((unsigned int)bits << 16)));
            }
            const int c = dense_candidates + slot;
            float score = __fmul_rn(acc, scale);
            if (bias_present) {
                const int bb = bias_b == 1 ? 0 : b;
                const int bh = bias_h == 1 ? 0 : h;
                const int bq = bias_s == 1 ? 0 : s;
                const int bk = bias_k == 1 ? 0 : c;
                score = __fadd_rn(score, bias[(((bb * bias_h + bh) * bias_s + bq) * bias_k + bk)]);
            }
            row_scores[c] = score; maximum = fmaxf(maximum, score);
        }
        if (maximum == NEG) s_valid = 0;
        else {
            float denom = 0.0f;
            for (int c = 0; c < candidate_count; ++c)
                if (row_scores[c] != NEG)
                    denom = __fadd_rn(denom, (float)exp((double)(row_scores[c] - maximum)));
            denom = __fadd_rn(denom, (float)exp((double)(sink[h] - maximum)));
            s_max = maximum; s_denom = denom; s_valid = 1;
        }
    }
    __syncthreads();
    if (!s_valid) {
        for (int d = threadIdx.x; d < dim; d += blockDim.x) output[q_base + d] = 0.0f;
        return;
    }
    for (int d = threadIdx.x; d < dim; d += blockDim.x) {
        float result = 0.0f;
        for (int c = 0; c < candidate_count; ++c) {
            const float score = row_scores[c];
            if (score == NEG) continue;
            const float probability = (float)exp((double)(score - s_max)) / s_denom;
            float value;
            if (c < dense_candidates) {
                const long long relative = dense_start + (long long)c - current_kv_base;
                value = current_kv[((long long)b * current_kv_len + relative) * dim + d];
            } else {
                const int record = selected[selected_base + c - dense_candidates];
                const unsigned char* packed = compressed + ((long long)b * compressed_capacity + record) * 583;
                if (d < 448) {
                    const int block = d / 64, in_block = d % 64;
                    value = decode_e4m3fn(packed[65 * block + 1 + in_block])
                        * e8m0_scale(packed[65 * block]);
                } else {
                    const int tail = d - 448;
                    const unsigned short bits = (unsigned short)packed[455 + 2 * tail]
                        | ((unsigned short)packed[455 + 2 * tail + 1] << 8);
                    value = __uint_as_float((unsigned int)bits << 16);
                }
            }
            result = __fadd_rn(result, __fmul_rn(probability, value));
        }
        output[q_base + d] = result;
    }
}
"#;

/// Factory for CUDA CSA device paths plus the diagnostic host-staged oracle.
/// The CPU factory remains the single source of schema and attribute validation.
pub struct CompressedSparseAttentionFactory {
    pub runtime: Arc<CudaRuntime>,
    /// Shared §8 telemetry surface owned by the EP; cloned into every CSA kernel.
    pub metrics: Arc<CsaMetrics>,
}

/// Environment flag (D7) that forces the diagnostic host-staged oracle path even
/// for a config that is otherwise device-default/capturable. Read once at runner
/// construction so a captured kernel's mode never changes mid-flight.
const FORCE_HOST_ENV: &str = "ONNX_GENAI_CSA_FORCE_HOST";

fn force_host_from_env() -> bool {
    std::env::var_os(FORCE_HOST_ENV).is_some_and(|value| value != "0" && !value.is_empty())
}

impl KernelFactory for CompressedSparseAttentionFactory {
    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        // Delegate construction to the CPU factory: it validates the full frozen
        // v1 attribute set (ratio, cache_format, sink_mode, index dims, arity,
        // required input names) and produces the stateful oracle kernel whose
        // compute we reuse verbatim.
        let inner = CpuCsaFactory.create(node, input_shapes)?;
        let ratio = usize::try_from(
            node.attr("compression_ratio")
                .and_then(|attribute| attribute.as_int())
                .expect("CPU factory accepted compression_ratio"),
        )
        .expect("CPU factory accepted positive compression_ratio");
        // Compile semantic capacity facts only. Scratch admission belongs to
        // the caller's common owner, never to a runner-private lease ledger.
        let capacity_layout = CsaBufferLayout::from_runner(node, input_shapes, ratio)?;
        CsaStateGroupDescriptor::from_node(node, 1)?.validate()?;

        // Ratio-128 compression and attention both consume graph-threaded device
        // state. Hybrid FP8 is fully resident/capturable; f32 retains the
        // host-oracle writeback path while recomputing attention on device.
        let cache_format = node
            .attr("cache_format")
            .and_then(|attribute| attribute.as_str())
            .unwrap_or("f32")
            .to_string();
        let device_compression = ratio == 128;
        let device_index_compression = ratio == 4;
        let device_index_scoring = ratio == 4;
        let device_attention =
            ratio == 128 && matches!(cache_format.as_str(), "f32" | "fp8_e4m3_block64");
        let device_resident_ratio128 = ratio == 128
            && matches!(cache_format.as_str(), "f32" | "fp8_e4m3_block64")
            && node.outputs().len() == 3;
        // B6: ratio-4 main KV compression (outputs 1/2) on device — the last
        // host-staged ratio-4 stage. With it the whole ratio-4 decode is
        // device-resident.
        let device_main_compression = ratio == 4 && cache_format == "fp8_e4m3_block64";
        // B5 fused ratio-4 selection→attention runs on device, but ONLY when the
        // node emits `selected_indices` (output 5). For a 5-output ratio-4 node
        // that omits the optional `selected_indices`, there is no device-selected
        // record stream to dereference, so `Y` must stay on the host oracle. This
        // flag keys strictly on ratio; the output-count gate lives at dispatch.
        let device_ratio4_attention = ratio == 4;
        // Capture eligibility requires every output to be produced by kernels
        // reading device-resident cursors with pinned caller scratch.
        let capturable = device_resident_ratio128
            || (device_main_compression
                && device_index_compression
                && device_index_scoring
                && device_ratio4_attention
                && node.outputs().len() == 6);
        let configured_scale = node
            .attr("scale")
            .and_then(|attribute| attribute.as_float())
            .unwrap_or(0.0);
        let mut dispatch = CsaStageDispatch::default();
        if device_compression {
            dispatch.set(CsaPipelineStage::CompressionUpdate, CsaStageMode::Device);
        }
        if device_main_compression {
            dispatch.set(CsaPipelineStage::CompressionUpdate, CsaStageMode::Device);
        }
        if device_index_compression {
            dispatch.set(CsaPipelineStage::IndexKeyUpdate, CsaStageMode::Device);
        }
        if device_index_scoring {
            dispatch.set(CsaPipelineStage::IndexQueryFinalize, CsaStageMode::Device);
            dispatch.set(CsaPipelineStage::IndexScoring, CsaStageMode::Device);
            dispatch.set(CsaPipelineStage::Selection, CsaStageMode::Device);
        }
        if device_attention || device_ratio4_attention {
            dispatch.set(CsaPipelineStage::CandidateAssembly, CsaStageMode::Device);
            dispatch.set(
                CsaPipelineStage::SparseSinkSoftmaxAttention,
                CsaStageMode::Device,
            );
        }

        Ok(Box::new(CompressedSparseAttentionKernel {
            runtime: self.runtime.clone(),
            inner,
            capacity_layout,
            dispatch,
            device_compression,
            device_resident_ratio128,
            device_index_compression,
            device_main_compression,
            device_index_scoring,
            device_attention,
            device_ratio4_attention,
            capturable,
            // D7 switchover: the device path is the default for the capturable
            // config; `ONNX_GENAI_CSA_FORCE_HOST` forces the host-staged oracle
            // for differential debugging (never an automatic production fallback).
            force_host: force_host_from_env(),
            metrics: self.metrics.clone(),
            layer_id: node.id().0 as u64,
            ratio: ratio as u64,
            qk_rope_head_dim: usize::try_from(
                node.attr("qk_rope_head_dim")
                    .and_then(|attribute| attribute.as_int())
                    .expect("CPU factory accepted qk_rope_head_dim"),
            )
            .expect("CPU factory accepted positive qk_rope_head_dim"),
            index_num_heads: usize::try_from(
                node.attr("index_num_heads")
                    .and_then(|attribute| attribute.as_int())
                    .unwrap_or(0),
            )
            .unwrap_or(0),
            index_head_dim: usize::try_from(
                node.attr("index_head_dim")
                    .and_then(|attribute| attribute.as_int())
                    .unwrap_or(0),
            )
            .unwrap_or(0),
            configured_scale,
            golden_capture: CsaGoldenCapture::from_environment(),
        }))
    }
}

/// CUDA CSA kernel with device-resident FP8 paths and a host-staged oracle
/// fallback for unsupported/diagnostic configurations.
struct CompressedSparseAttentionKernel {
    runtime: Arc<CudaRuntime>,
    inner: Box<dyn Kernel>,
    // Pure graph-declared bounds; graph-threaded state has native session owners.
    capacity_layout: CsaBufferLayout,
    dispatch: CsaStageDispatch,
    /// Ratio-128 stage-1 device kernel.
    device_compression: bool,
    /// Ratio-128 hybrid FP8 cache/carry + attention run without host staging.
    device_resident_ratio128: bool,
    /// B3: ratio-4 stage-2 index-key compression is independently finalized on
    /// the device; scoring and attention deliberately remain host-staged.
    device_index_compression: bool,
    /// B6: ratio-4 main KV compression (outputs 1/2) on device — the final
    /// host-staged ratio-4 stage removed, making ratio-4 fully device-resident.
    device_main_compression: bool,
    /// B4/B5: ratio-4 selection writes device `selected_indices`; fused
    /// candidate assembly and sparse attention consume it directly.
    device_index_scoring: bool,
    /// Ratio-128 f32 or hybrid-FP8 stage-7 attention kernel.
    device_attention: bool,
    /// B5: ratio-4 fused selection→attention runs stage-6/7 on device, but only
    /// when the node emits `selected_indices` (6 outputs). A 5-output ratio-4
    /// node keeps `Y` from the host oracle — the device ratio-128 attention
    /// kernel must never run for a ratio-4 node.
    device_ratio4_attention: bool,
    /// The selected FP8 configuration is fully device-resident and capture-clean.
    capturable: bool,
    /// D7 diagnostic override: when set, `execute` takes the host-staged oracle
    /// path even for the capturable config, and `capture_support()` reports
    /// `false`. Read once from `ONNX_GENAI_CSA_FORCE_HOST` at construction.
    force_host: bool,
    /// Shared §8 telemetry surface (per-layer mode, bytes avoided, cursor
    /// lengths, sink mass, host/device bytes). Recorded off the captured hot path.
    metrics: Arc<CsaMetrics>,
    /// Stable per-layer identity for the metrics surface (the node id).
    layer_id: u64,
    /// Compression ratio (4 or 128); drives the logical cursor derivation.
    ratio: u64,
    qk_rope_head_dim: usize,
    /// Ratio-4 index-stream geometry (`index_num_heads`, `index_head_dim`);
    /// zero for ratio-128 where the index stream is absent.
    index_num_heads: usize,
    index_head_dim: usize,
    /// Raw `scale` attribute (0.0 → `1/sqrt(dim)`), resolved at launch.
    configured_scale: f32,
    golden_capture: CsaGoldenCapture,
}

fn record_row_capacity(shape: &[usize], strides: &[i64], name: &str) -> Result<usize> {
    if shape.len() != 3 || strides.len() != 3 || shape[2] == 0 {
        return Err(not_implemented(format!(
            "{OP}: {name} must be rank-3 [batch, records, width], got shape {shape:?} strides {strides:?}"
        )));
    }
    let row_stride = usize::try_from(strides[0])
        .map_err(|_| not_implemented(format!("{OP}: {name} has negative row stride")))?;
    let record_stride = usize::try_from(strides[1])
        .map_err(|_| not_implemented(format!("{OP}: {name} has negative record stride")))?;
    if record_stride != shape[2] || strides[2] != 1 || !row_stride.is_multiple_of(record_stride) {
        return Err(not_implemented(format!(
            "{OP}: {name} requires fixed contiguous record rows, got shape {shape:?} strides {strides:?}"
        )));
    }
    Ok(row_stride / record_stride)
}

fn dense_copy_chunks(
    shape: &[usize],
    strides: &[i64],
    element_bytes: usize,
    name: &str,
) -> Result<Vec<(usize, std::ops::Range<usize>)>> {
    if shape.len() != strides.len() {
        return Err(not_implemented(format!(
            "{OP}: {name} rank {} does not match stride rank {}",
            shape.len(),
            strides.len()
        )));
    }
    if element_bytes == 0 {
        return Err(not_implemented(format!(
            "{OP}: {name} uses sub-byte storage, which the CUDA host-staged path cannot copy"
        )));
    }
    if shape.contains(&0) {
        return Ok(Vec::new());
    }

    let strides = strides
        .iter()
        .map(|&stride| {
            usize::try_from(stride).map_err(|_| {
                not_implemented(format!(
                    "{OP}: {name} has negative stride {stride}; the CUDA host-staged path \
                     requires non-negative storage geometry"
                ))
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let mut suffix_start = shape.len();
    let mut chunk_elements = 1usize;
    for axis in (0..shape.len()).rev() {
        if strides[axis] != chunk_elements {
            break;
        }
        suffix_start = axis;
        chunk_elements = chunk_elements.checked_mul(shape[axis]).ok_or_else(|| {
            not_implemented(format!(
                "{OP}: {name} contiguous suffix overflows for shape {shape:?}"
            ))
        })?;
    }
    let chunk_bytes = chunk_elements.checked_mul(element_bytes).ok_or_else(|| {
        not_implemented(format!(
            "{OP}: {name} contiguous chunk byte size overflows for shape {shape:?}"
        ))
    })?;
    let prefix_count = shape[..suffix_start]
        .iter()
        .try_fold(1usize, |count, &extent| count.checked_mul(extent))
        .ok_or_else(|| {
            not_implemented(format!(
                "{OP}: {name} prefix count overflows for shape {shape:?}"
            ))
        })?;

    let mut chunks = Vec::with_capacity(prefix_count);
    for linear in 0..prefix_count {
        let mut remainder = linear;
        let mut source_elements = 0usize;
        for axis in (0..suffix_start).rev() {
            let coordinate = remainder % shape[axis];
            remainder /= shape[axis];
            source_elements = source_elements
                .checked_add(coordinate.checked_mul(strides[axis]).ok_or_else(|| {
                    not_implemented(format!(
                        "{OP}: {name} source offset overflows for shape {shape:?} strides \
                         {strides:?}"
                    ))
                })?)
                .ok_or_else(|| {
                    not_implemented(format!(
                        "{OP}: {name} source offset overflows for shape {shape:?} strides \
                         {strides:?}"
                    ))
                })?;
        }
        let source_bytes = source_elements.checked_mul(element_bytes).ok_or_else(|| {
            not_implemented(format!(
                "{OP}: {name} source byte offset overflows for shape {shape:?}"
            ))
        })?;
        let dense_start = linear.checked_mul(chunk_bytes).ok_or_else(|| {
            not_implemented(format!(
                "{OP}: {name} dense byte offset overflows for shape {shape:?}"
            ))
        })?;
        let dense_end = dense_start.checked_add(chunk_bytes).ok_or_else(|| {
            not_implemented(format!(
                "{OP}: {name} dense byte range overflows for shape {shape:?}"
            ))
        })?;
        chunks.push((source_bytes, dense_start..dense_end));
    }
    Ok(chunks)
}

fn device_view_shape_to_dense_host(
    runtime: &CudaRuntime,
    input: &TensorView<'_>,
    shape: &[usize],
    name: &str,
) -> Result<Vec<u8>> {
    let element_bytes = input.dtype.byte_size();
    let chunks = dense_copy_chunks(shape, input.strides, element_bytes, name)?;
    let elements = shape
        .iter()
        .try_fold(1usize, |count, &extent| count.checked_mul(extent))
        .ok_or_else(|| {
            not_implemented(format!(
                "{OP}: {name} logical element count overflows for shape {shape:?}"
            ))
        })?;
    let dense_bytes = input.dtype.storage_bytes(elements);
    let mut host = vec![0u8; dense_bytes];
    let base = cuptr(input.data_ptr::<u8>() as *const c_void);
    for (source_offset, destination) in chunks {
        let source = base
            .checked_add(
                u64::try_from(source_offset).map_err(|_| {
                    not_implemented(format!("{OP}: {name} device offset exceeds u64"))
                })?,
            )
            .ok_or_else(|| not_implemented(format!("{OP}: {name} device address overflows")))?;
        // SAFETY: `dense_copy_chunks` describes the logical view as disjoint
        // dense chunks and the session bounds-gates the source geometry.
        unsafe { runtime.dtoh(&mut host[destination], source)? };
    }
    Ok(host)
}

fn device_view_to_dense_host(
    runtime: &CudaRuntime,
    input: &TensorView<'_>,
    name: &str,
) -> Result<Vec<u8>> {
    device_view_shape_to_dense_host(runtime, input, input.shape, name)
}

fn dense_host_to_device_view(
    runtime: &CudaRuntime,
    bytes: &[u8],
    output: &mut TensorMut<'_>,
    name: &str,
) -> Result<()> {
    let element_bytes = output.dtype.byte_size();
    let chunks = dense_copy_chunks(output.shape, output.strides, element_bytes, name)?;
    if bytes.len() != output.dtype.storage_bytes(output.numel()) {
        return Err(not_implemented(format!(
            "{OP}: {name} dense host payload has {} bytes, expected {} for {:?} {:?}",
            bytes.len(),
            output.dtype.storage_bytes(output.numel()),
            output.dtype,
            output.shape
        )));
    }
    let base = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
    for (destination_offset, source) in chunks {
        let destination = base
            .checked_add(
                u64::try_from(destination_offset).map_err(|_| {
                    not_implemented(format!("{OP}: {name} device offset exceeds u64"))
                })?,
            )
            .ok_or_else(|| not_implemented(format!("{OP}: {name} device address overflows")))?;
        // SAFETY: `dense_copy_chunks` describes disjoint logical output chunks
        // and the session bounds-gates the destination geometry.
        unsafe { runtime.htod(&bytes[source], destination)? };
    }
    Ok(())
}

#[cfg(test)]
mod host_staging_layout_tests {
    use super::{CsaScratchGeometry, csa_scratch_layout, dense_copy_chunks};
    use onnx_runtime_ep_api::WorkspaceView;

    #[test]
    fn caller_scratch_keeps_the_full_peak_and_checked_regions() {
        let geometry = CsaScratchGeometry {
            rows: 4,
            heads: 2,
            index_heads: 2,
            index_dim: 3,
            records: 8,
            topk: 5,
            ratio: 4,
        };
        let layout = csa_scratch_layout(geometry).unwrap();
        assert_eq!(layout.bytes(), 768 + 4 * 2 * (128 + 5) * 4);
        let ptr = onnx_runtime_ep_api::DevicePtrMut(0x1000usize as *mut _);
        let regions = layout
            .bind(Some(WorkspaceView::new(ptr, layout.bytes())))
            .unwrap();
        assert_eq!(
            regions.map(|r| r.ptr().0 as usize),
            [0x1000, 0x1100, 0x1200, 0x1300]
        );
        assert!(layout.bind(None).is_err());
        assert!(
            layout
                .bind(Some(WorkspaceView::new(ptr, layout.bytes() - 1)))
                .is_err()
        );
        let ratio128 = csa_scratch_layout(CsaScratchGeometry {
            index_heads: 0,
            index_dim: 0,
            topk: 0,
            ratio: 128,
            ..geometry
        })
        .unwrap();
        assert_eq!(ratio128.bytes(), 4 * 2 * (128 + 8) * 4);
        assert_eq!(
            csa_scratch_layout(CsaScratchGeometry {
                rows: 0,
                ..geometry
            })
            .unwrap()
            .bytes(),
            0
        );
        assert!(
            csa_scratch_layout(CsaScratchGeometry {
                rows: usize::MAX,
                ..geometry
            })
            .is_err()
        );
        assert!(
            csa_scratch_layout(CsaScratchGeometry {
                rows: 1,
                heads: 1,
                index_heads: 0,
                index_dim: 0,
                records: usize::MAX,
                topk: 0,
                ratio: 128
            })
            .is_err()
        );
        assert!(
            csa_scratch_layout(CsaScratchGeometry {
                index_heads: 0,
                index_dim: 0,
                records: 64,
                topk: 0,
                ratio: 128,
                ..geometry
            })
            .unwrap()
            .bytes()
                > ratio128.bytes(),
            "live physical record capacity must enlarge the bound"
        );
    }

    #[test]
    fn fixed_batch_row_stride_copies_one_dense_chunk_per_row() {
        let chunks = dense_copy_chunks(&[2, 2, 3], &[12, 3, 1], 1, "records").unwrap();
        assert_eq!(chunks, vec![(0, 0..6), (12, 6..12)]);
    }

    #[test]
    fn contiguous_tensor_copies_as_one_chunk_and_negative_stride_fails_closed() {
        assert_eq!(
            dense_copy_chunks(&[2, 2, 3], &[6, 3, 1], 4, "dense").unwrap(),
            vec![(0, 0..48)]
        );
        let error = dense_copy_chunks(&[2, 2], &[-2, 1], 4, "reversed").unwrap_err();
        assert!(error.to_string().contains("negative stride -2"));
    }
}

impl std::fmt::Debug for CompressedSparseAttentionKernel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompressedSparseAttentionKernel").finish()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CsaStageMode {
    Host,
    Device,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CsaPipelineStage {
    CompressionUpdate,
    IndexKeyUpdate,
    IndexQueryFinalize,
    IndexScoring,
    Selection,
    CandidateAssembly,
    SparseSinkSoftmaxAttention,
    Writeback,
}

impl CsaPipelineStage {
    const ALL: [Self; 8] = [
        Self::CompressionUpdate,
        Self::IndexKeyUpdate,
        Self::IndexQueryFinalize,
        Self::IndexScoring,
        Self::Selection,
        Self::CandidateAssembly,
        Self::SparseSinkSoftmaxAttention,
        Self::Writeback,
    ];
}

#[derive(Clone, Debug)]
pub struct CsaStageDispatch {
    modes: [CsaStageMode; 8],
}
impl Default for CsaStageDispatch {
    fn default() -> Self {
        Self {
            modes: [CsaStageMode::Host; 8],
        }
    }
}
impl CsaStageDispatch {
    pub fn mode(&self, stage: CsaPipelineStage) -> CsaStageMode {
        self.modes[stage as usize]
    }

    /// B0 still delegates Device modes to the oracle; later phases replace only
    /// the selected stage's branch.
    pub fn set(&mut self, stage: CsaPipelineStage, mode: CsaStageMode) {
        self.modes[stage as usize] = mode;
    }
}

#[derive(Clone, Debug)]
struct CsaGoldenBoundary {
    // Kept for the planned CSA golden-boundary diff consumer.
    #[allow(dead_code)]
    stage: CsaPipelineStage,
    // Kept for the planned CSA golden-boundary diff consumer.
    #[allow(dead_code)]
    mode: CsaStageMode,
    // Kept for the planned CSA golden-boundary diff consumer.
    #[allow(dead_code)]
    payload: Vec<u8>,
}
#[derive(Debug)]
struct CsaGoldenCapture {
    enabled: bool,
    boundaries: Mutex<Vec<CsaGoldenBoundary>>,
}
impl CsaGoldenCapture {
    fn from_environment() -> Self {
        Self {
            enabled: std::env::var_os("NXRT_CSA_GOLDEN_CAPTURE").is_some(),
            boundaries: Mutex::new(Vec::new()),
        }
    }
    fn record(&self, stage: CsaPipelineStage, mode: CsaStageMode, inputs: &[TensorView]) {
        if self.enabled {
            let mut payload = Vec::new();
            for input in inputs.iter().filter(|input| !input.is_absent()) {
                // SAFETY: B0 calls this only for the live host-staged views, and
                // copies exactly their contiguous byte extent for a future diff.
                unsafe {
                    payload.extend_from_slice(std::slice::from_raw_parts(
                        input.data_ptr::<u8>(),
                        input.byte_size(),
                    ));
                }
            }
            self.boundaries
                .lock()
                .expect("CSA golden capture mutex poisoned")
                .push(CsaGoldenBoundary {
                    stage,
                    mode,
                    payload,
                });
        }
    }
}

impl CompressedSparseAttentionKernel {
    fn scratch_layout(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
    ) -> Result<WorkspaceLayout<4>> {
        let empty = || WorkspaceLayout::new([std::alloc::Layout::new::<()>(); 4]);
        let ratio128 = self.device_attention && self.ratio == 128;
        let ratio4 = self.ratio == 4 && outputs.len() == 6;
        if self.force_host || (!ratio128 && !ratio4) {
            return empty();
        }
        let query = inputs
            .first()
            .ok_or_else(|| not_implemented("CSA missing query input for workspace planning"))?;
        let [batch, sequence, heads, _] = <[usize; 4]>::try_from(query.shape).map_err(|_| {
            not_implemented(format!(
                "{OP}: caller scratch requires rank-4 query, got {:?}",
                query.shape
            ))
        })?;
        let rows = batch.checked_mul(sequence).ok_or_else(|| {
            not_implemented("CSA query row count overflow; reduce batch or query sequence")
        })?;
        let output = outputs.get(if ratio128 { 1 } else { 3 }).ok_or_else(|| {
            not_implemented("CSA missing present record output for workspace planning")
        })?;
        let physical_records = record_row_capacity(
            output.shape,
            output.strides,
            "present records for caller scratch",
        )?;
        let records = self
            .capacity_layout
            .max_seq_len
            .div_ceil(self.ratio as usize)
            .max(physical_records);
        let topk = self.capacity_layout.max_seq_len.div_ceil(4).min(512);
        if ratio4 {
            let actual_topk = outputs[5].shape.get(3).copied().ok_or_else(|| {
                not_implemented(
                    "CSA selected_indices output must have rank 4 for workspace planning",
                )
            })?;
            if actual_topk > topk {
                return Err(not_implemented(format!(
                    "{OP}: topk_width {actual_topk} exceeds declared selection capacity {topk}; increase max_seq_len or reduce top-k"
                )));
            }
        }
        csa_scratch_layout(CsaScratchGeometry {
            rows,
            heads,
            index_heads: self.index_num_heads,
            index_dim: self.index_head_dim,
            records,
            topk,
            ratio: self.ratio,
        })
    }

    fn run_host_staged_pipeline(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
    ) -> Result<()> {
        let _stable_capacity = self.capacity_layout.max_seq_len;
        for stage in CsaPipelineStage::ALL {
            self.golden_capture
                .record(stage, self.dispatch.mode(stage), inputs);
        }
        self.inner.execute(inputs, outputs)
    }

    /// Device stage-6/7 for ratio-128. Reads f32 or packed hybrid-FP8 records
    /// directly, writes `Y`, and derives every logical cursor on device.
    fn run_device_attention(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        sync: bool,
        scratch: &[WorkspaceView; 4],
    ) -> Result<()> {
        let [batch, sequence, heads, dim] = inputs[0].shape.try_into().map_err(|_| {
            not_implemented(format!(
                "{OP}: ratio-128 device attention requires rank-4 query"
            ))
        })?;
        let current_kv_len = inputs[1].shape[1];
        let compressed_records = record_row_capacity(
            outputs[1].shape,
            outputs[1].strides,
            "present_compressed_kv",
        )?;
        let scratch_stride = RATIO4_DENSE_WINDOW
            .checked_add(compressed_records)
            .ok_or_else(|| not_implemented(format!("{OP}: ratio-128 scratch stride overflow")))?;
        let rows = batch
            .checked_mul(sequence)
            .and_then(|count| count.checked_mul(heads))
            .ok_or_else(|| not_implemented(format!("{OP}: ratio-128 row count overflow")))?;
        if rows == 0 || scratch_stride == 0 {
            return Ok(());
        }
        let scale = if self.configured_scale == 0.0 {
            1.0f32 / (dim as f32).sqrt()
        } else {
            self.configured_scale
        };
        let mut bias_shape = [1i32; 4];
        let bias_present = inputs.get(19).is_some_and(|input| !input.is_absent());
        if bias_present {
            let shape = inputs[19].shape;
            bias_shape[4 - shape.len()..].copy_from_slice(
                &shape
                    .iter()
                    .copied()
                    .map(|extent| {
                        i32::try_from(extent)
                            .map_err(|_| not_implemented("CSA bias dimension exceeds i32"))
                    })
                    .collect::<Result<Vec<_>>>()?,
            );
        }
        let query_ptr = cuptr(inputs[0].data_ptr::<u8>() as *const c_void);
        let current_kv_ptr = cuptr(inputs[1].data_ptr::<u8>() as *const c_void);
        let compressed_ptr = cuptr(outputs[1].data_ptr_mut::<u8>() as *const c_void);
        let sink_ptr = cuptr(inputs[10].data_ptr::<u8>() as *const c_void);
        let bias_ptr = if bias_present {
            cuptr(inputs[19].data_ptr::<u8>() as *const c_void)
        } else {
            cuptr(std::ptr::null::<c_void>())
        };
        let output_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        let total_ptr = cuptr(inputs[9].data_ptr::<u8>() as *const c_void);
        let scratch = cuptr(scratch[WS_RATIO128_ATTN].ptr().0.cast_const());
        let source = format!("{}\n{}", block_quant::source(), ATTENTION_SOURCE);
        let func = self
            .runtime
            .nvrtc_function(ATTENTION_MODULE, &source, ATTENTION_ENTRY)?;
        let ints = [
            batch,
            sequence,
            heads,
            dim,
            current_kv_len,
            compressed_records,
            scratch_stride,
        ]
        .map(|extent| {
            i32::try_from(extent).map_err(|_| not_implemented("CSA ratio-128 geometry exceeds i32"))
        })
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
        let cache_fp8 = i32::from(outputs[1].dtype == DataType::Uint8);
        let bias_present_i = i32::from(bias_present);
        let grid = u32::try_from(rows)
            .map_err(|_| not_implemented(format!("{OP}: attention row count exceeds u32")))?;
        let mut builder = self.runtime.stream().launch_builder(&func);
        builder
            .arg(&query_ptr)
            .arg(&current_kv_ptr)
            .arg(&compressed_ptr)
            .arg(&sink_ptr)
            .arg(&bias_ptr)
            .arg(&output_ptr)
            .arg(&scratch)
            .arg(&ints[0])
            .arg(&ints[1])
            .arg(&ints[2])
            .arg(&ints[3])
            .arg(&ints[4])
            .arg(&total_ptr)
            .arg(&ints[5])
            .arg(&ints[6])
            .arg(&cache_fp8)
            .arg(&bias_present_i)
            .arg(&bias_shape[0])
            .arg(&bias_shape[1])
            .arg(&bias_shape[2])
            .arg(&bias_shape[3])
            .arg(&scale);
        // SAFETY: argument types and order match `csa_ratio128_sink_attention`;
        // all pointers refer to live contiguous device allocations sized by the
        // validated tensor shapes and fixed-capacity caller scratch.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (ATTENTION_BLOCK, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch csa_ratio128_sink_attention", error))?;
        if sync {
            self.runtime.synchronize()
        } else {
            Ok(())
        }
    }

    /// B5 stages 6–7 for ratio-4. The selected record IDs remain in the
    /// device `selected_indices` output populated by B4; this kernel dereferences
    /// those IDs into the packed FP8/BF16 cache directly rather than assembling a
    /// dense selected-KV tensor.
    fn run_device_ratio4_attention(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        sync: bool,
        scratch: &[WorkspaceView; 4],
    ) -> Result<()> {
        let [batch, sequence, heads, dim] = inputs[0].shape.try_into().map_err(|_| {
            not_implemented(format!(
                "{OP}: ratio-4 device attention requires rank-4 query"
            ))
        })?;
        let current_kv_len = inputs[1].shape[1];
        let compressed_records = record_row_capacity(
            outputs[1].shape,
            outputs[1].strides,
            "present_compressed_kv",
        )?;
        let topk_width = outputs[5].shape[3];
        // B6: the per-row attention scratch is the borrowed caller region with a fixed
        // stride bound (`RATIO4_DENSE_WINDOW + topk_width`). The kernel derives
        // the actual `dense_candidates`/`candidate_count` on device from the
        // `total_sequence_length` cursor, always <= this stride.
        let scratch_stride = RATIO4_DENSE_WINDOW
            .checked_add(topk_width)
            .ok_or_else(|| not_implemented(format!("{OP}: ratio-4 scratch stride overflow")))?;
        let rows = batch
            .checked_mul(sequence)
            .and_then(|n| n.checked_mul(heads))
            .ok_or_else(|| not_implemented(format!("{OP}: ratio-4 attention rows overflow")))?;
        if rows == 0 || scratch_stride == 0 {
            return Ok(());
        }
        let mut bias_shape = [1i32; 4];
        let bias_present = inputs.get(19).is_some_and(|input| !input.is_absent());
        if bias_present {
            let shape = inputs[19].shape;
            bias_shape[4 - shape.len()..].copy_from_slice(
                &shape
                    .iter()
                    .copied()
                    .map(|n| {
                        i32::try_from(n)
                            .map_err(|_| not_implemented("CSA bias dimension exceeds i32"))
                    })
                    .collect::<Result<Vec<_>>>()?,
            );
        }
        let scale = if self.configured_scale == 0.0 {
            1.0f32 / (dim as f32).sqrt()
        } else {
            self.configured_scale
        };
        let scratch = cuptr(scratch[WS_ATTN].ptr().0.cast_const());
        let source = format!("{}\n{}", block_quant::source(), RATIO4_ATTENTION_SOURCE);
        let func = self.runtime.nvrtc_function(
            RATIO4_ATTENTION_MODULE,
            &source,
            RATIO4_ATTENTION_ENTRY,
        )?;
        let query = cuptr(inputs[0].data_ptr::<u8>() as *const c_void);
        let current_kv = cuptr(inputs[1].data_ptr::<u8>() as *const c_void);
        let compressed = cuptr(outputs[1].data_ptr_mut::<u8>() as *const c_void);
        let selected = cuptr(outputs[5].data_ptr_mut::<u8>() as *const c_void);
        let sink = cuptr(inputs[10].data_ptr::<u8>() as *const c_void);
        let bias = if bias_present {
            cuptr(inputs[19].data_ptr::<u8>() as *const c_void)
        } else {
            cuptr(std::ptr::null::<c_void>())
        };
        let output = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        // B6: the logical cursor is read on device from `total_sequence_length`.
        let total = cuptr(inputs[9].data_ptr::<u8>() as *const c_void);
        let ints = [
            batch,
            sequence,
            heads,
            dim,
            current_kv_len,
            compressed_records,
            self.index_num_heads,
            topk_width,
            scratch_stride,
        ]
        .map(|n| i32::try_from(n).map_err(|_| not_implemented("CSA ratio-4 geometry exceeds i32")))
        .into_iter()
        .collect::<Result<Vec<_>>>()?;
        let bias_present_i = i32::from(bias_present);
        let grid = u32::try_from(rows)
            .map_err(|_| not_implemented(format!("{OP}: ratio-4 attention rows exceed u32")))?;
        let mut builder = self.runtime.stream().launch_builder(&func);
        builder
            .arg(&query)
            .arg(&current_kv)
            .arg(&compressed)
            .arg(&selected)
            .arg(&sink)
            .arg(&bias)
            .arg(&output)
            .arg(&scratch)
            .arg(&ints[0])
            .arg(&ints[1])
            .arg(&ints[2])
            .arg(&ints[3])
            .arg(&ints[4])
            .arg(&total)
            .arg(&ints[5])
            .arg(&ints[6])
            .arg(&ints[7])
            .arg(&ints[8])
            .arg(&bias_present_i)
            .arg(&bias_shape[0])
            .arg(&bias_shape[1])
            .arg(&bias_shape[2])
            .arg(&bias_shape[3])
            .arg(&scale);
        // SAFETY: every tensor is contiguous and the argument order matches
        // `csa_ratio4_sink_attention`; B4 has already written selected IDs.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (ATTENTION_BLOCK, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch csa_ratio4_sink_attention", error))?;
        if sync {
            self.runtime.synchronize()?;
        }
        Ok(())
    }
    /// B2 stage-1.  The cache/carry graph outputs are the authoritative
    /// externally-visible state, so this kernel first copies exactly the past
    /// prefix, then mutates only the new carry slots and records.  This avoids a
    /// whole-cache rewrite and preserves the cache address chosen by the runner.
    fn run_device_compression(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        sync: bool,
    ) -> Result<()> {
        let shape = inputs[0].shape;
        let (batch, sequence, dim) = (shape[0], shape[1], shape[3]);
        let past_row_records =
            record_row_capacity(inputs[6].shape, inputs[6].strides, "past_compressed_kv")?;
        let cache_row_records = record_row_capacity(
            outputs[1].shape,
            outputs[1].strides,
            "present_compressed_kv",
        )?;
        if batch == 0 || sequence == 0 {
            return Ok(());
        }
        let cache_fp8 = i32::from(outputs[1].dtype == DataType::Uint8);
        let source = format!("{}\n{}", block_quant::source(), COMPRESSION_SOURCE);
        let func = self
            .runtime
            .nvrtc_function(COMPRESSION_MODULE, &source, COMPRESSION_ENTRY)?;
        let kv = cuptr(inputs[2].data_ptr::<u8>() as *const c_void);
        let gate = cuptr(inputs[3].data_ptr::<u8>() as *const c_void);
        let ape = cuptr(inputs[4].data_ptr::<u8>() as *const c_void);
        let norm = cuptr(inputs[5].data_ptr::<u8>() as *const c_void);
        let past_carry = cuptr(inputs[7].data_ptr::<u8>() as *const c_void);
        let past_cache = cuptr(inputs[6].data_ptr::<u8>() as *const c_void);
        let carry = cuptr(outputs[2].data_ptr_mut::<u8>() as *const c_void);
        let cache = cuptr(outputs[1].data_ptr_mut::<u8>() as *const c_void);
        let total = cuptr(inputs[9].data_ptr::<u8>() as *const c_void);
        let mut builder = self.runtime.stream().launch_builder(&func);
        let batch_i = i32::try_from(batch).map_err(|_| not_implemented("CSA batch exceeds i32"))?;
        let sequence_i =
            i32::try_from(sequence).map_err(|_| not_implemented("CSA sequence exceeds i32"))?;
        let dim_i = i32::try_from(dim).map_err(|_| not_implemented("CSA dimension exceeds i32"))?;
        let past_i = i32::try_from(past_row_records)
            .map_err(|_| not_implemented("CSA row capacity exceeds i32"))?;
        let records_i = i32::try_from(cache_row_records)
            .map_err(|_| not_implemented("CSA row capacity exceeds i32"))?;
        builder
            .arg(&kv)
            .arg(&gate)
            .arg(&ape)
            .arg(&norm)
            .arg(&past_carry)
            .arg(&past_cache)
            .arg(&carry)
            .arg(&cache)
            .arg(&batch_i)
            .arg(&sequence_i)
            .arg(&dim_i)
            .arg(&past_i)
            .arg(&records_i)
            .arg(&cache_fp8)
            .arg(&total);
        // SAFETY: all arguments are contiguous device buffers whose shape was
        // validated by the CPU factory; one serial thread owns each batch row.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (batch as u32, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch csa_ratio128_compress", error))?;
        if sync {
            self.runtime.synchronize()?;
        }
        Ok(())
    }

    /// Record §8 observability for one device-path decode into the shared
    /// telemetry surface. Called off the captured hot path only (skipped while a
    /// CUDA graph is capturing): every field is derived from host-side shapes and
    /// the bounded cursor scalars, so recording never issues a device op on the
    /// captured stream. `bytes_avoided` is the host↔device staging traffic the
    /// device path elides — the sum of input D2H + output H2D copies the
    /// host-staged path would perform.
    fn record_device_metrics(&self, inputs: &[TensorView], outputs: &[TensorMut]) {
        let seq_cursor = self.sequence_cursor(inputs);
        let device_bytes: u64 = outputs.iter().map(|o| o.byte_size() as u64).sum();
        let input_bytes: u64 = inputs
            .iter()
            .filter(|input| !input.is_absent())
            .map(|input| input.byte_size() as u64)
            .sum();
        let sample = CsaLayerMetrics {
            mode: CsaAttentionMode::Device,
            cursors: CsaCursors::from_sequence(seq_cursor, self.ratio),
            // Staging avoided = every input D2H blit + every output H2D blit the
            // host-staged oracle would have issued for this decode.
            bytes_avoided: input_bytes + device_bytes,
            host_bytes: 0,
            device_bytes,
            sink_mass: 0.0,
            stage_timings_us: [0; 8],
            decode_count: 0,
        };
        self.metrics.record_layer(self.layer_id, sample);
    }

    /// Read the device-resident sequence cursor (`total_sequence_length`, input
    /// 9) without a device round trip. The scalar is graph-threaded, so on the
    /// captured/device path its value is unknown host-side; derive the cursor
    /// from the query sequence length and past-position input (input 8) instead,
    /// which the engine supplies host-side. Falls back to the query length.
    fn sequence_cursor(&self, inputs: &[TensorView]) -> u64 {
        let sequence = inputs.first().map(|q| q.shape[1]).unwrap_or(0) as u64;
        // Input 8 is the 0-based past position scalar; total = past_position + 1
        // for a single-token decode, or `sequence` for a from-empty prefill.
        if let Some(view) = inputs.get(8)
            && !view.is_absent()
            && view.byte_size() >= 4
        {
            let mut raw = [0u8; 4];
            // SAFETY: input 8 is a live i32 device scalar of at least 4 bytes.
            if unsafe {
                self.runtime
                    .dtoh(&mut raw, cuptr(view.data_ptr::<u8>() as *const c_void))
            }
            .is_ok()
            {
                let past = i32::from_ne_bytes(raw).max(0) as u64;
                return past + sequence;
            }
        }
        sequence
    }

    /// Device-only ratio-128 hybrid-FP8 pipeline. Compression writes packed
    /// cache/carry outputs, then attention consumes the packed cache on the same
    /// non-default stream. The logical cursor stays device-resident throughout.
    fn run_device_ratio128(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        scratch: &[WorkspaceView; 4],
        capturing: bool,
    ) -> Result<()> {
        self.run_device_compression(inputs, outputs, false)?;
        self.run_device_attention(inputs, outputs, false, scratch)?;
        if !capturing {
            self.runtime.synchronize()?;
        }
        Ok(())
    }

    /// B6 device-only, capture-clean pipeline for the ratio-4 fp8 6-output
    /// config. Every stage runs on device reading the `total_sequence_length`
    /// cursor, writing directly into the graph-threaded outputs using the
    /// prepared, pinned caller scratch. No host staging, no per-call
    /// alloc/free. The four kernels are serialized on the single compute stream:
    /// main compression (outputs 1/2) → index compression (outputs 3/4) → index
    /// scoring + replicate (output 5) → fused sparse attention (output 0). The
    /// trailing stream sync is skipped while a CUDA graph is capturing (a sync is
    /// illegal during capture); the graph replay/eager caller synchronizes.
    ///
    /// N2 (B6): this path requires a prior **eager warmup** `execute` so every
    /// NVRTC module is compiled and cached before capture — a module load during
    /// `cuStreamBeginCapture` would invalidate the graph. Callers capturing this
    /// kernel must run one eager `execute` (see the capture/replay test) first.
    fn run_capturable_ratio4(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        scratch: &[WorkspaceView; 4],
        capturing: bool,
    ) -> Result<()> {
        self.run_device_main_compression(inputs, outputs, false)?;
        self.run_device_index_compression(inputs, outputs, false)?;
        self.run_device_index_scoring(inputs, outputs, false, scratch)?;
        self.run_device_ratio4_attention(inputs, outputs, false, scratch)?;
        // §8 metrics: record off the captured hot path only. `is_capturing` is a
        // cheap host query (no sync), so it is capture-safe; during capture we
        // skip recording entirely and the eager warmup pass supplies the sample.
        if !capturing {
            self.record_device_metrics(inputs, outputs);
            self.runtime.synchronize()?;
        }
        Ok(())
    }

    fn run_device_index_compression(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        sync: bool,
    ) -> Result<()> {
        let (batch, sequence) = (inputs[0].shape[0], inputs[0].shape[1]);
        if batch == 0 || sequence == 0 {
            return Ok(());
        }
        let dim = inputs[16].shape[0];
        let past_records =
            record_row_capacity(inputs[17].shape, inputs[17].strides, "past_index_key")?;
        let key_records =
            record_row_capacity(outputs[3].shape, outputs[3].strides, "present_index_key")?;
        let source = format!("{}\n{}", block_quant::source(), INDEX_COMPRESSION_SOURCE);
        let func = self.runtime.nvrtc_function(
            INDEX_COMPRESSION_MODULE,
            &source,
            INDEX_COMPRESSION_ENTRY,
        )?;
        let kv = cuptr(inputs[13].data_ptr::<u8>() as *const c_void);
        let gate = cuptr(inputs[14].data_ptr::<u8>() as *const c_void);
        let ape = cuptr(inputs[15].data_ptr::<u8>() as *const c_void);
        let norm = cuptr(inputs[16].data_ptr::<u8>() as *const c_void);
        let past_key = cuptr(inputs[17].data_ptr::<u8>() as *const c_void);
        let past_carry = cuptr(inputs[18].data_ptr::<u8>() as *const c_void);
        // B6: the logical cursor is read on device from `total_sequence_length`.
        let total = cuptr(inputs[9].data_ptr::<u8>() as *const c_void);
        let key = cuptr(outputs[3].data_ptr_mut::<u8>() as *const c_void);
        let carry = cuptr(outputs[4].data_ptr_mut::<u8>() as *const c_void);
        let batch_i = i32::try_from(batch).map_err(|_| not_implemented("CSA batch exceeds i32"))?;
        let sequence_i =
            i32::try_from(sequence).map_err(|_| not_implemented("CSA sequence exceeds i32"))?;
        let dim_i =
            i32::try_from(dim).map_err(|_| not_implemented("CSA index dimension exceeds i32"))?;
        let rope_i = i32::try_from(self.qk_rope_head_dim)
            .map_err(|_| not_implemented("CSA RoPE dimension exceeds i32"))?;
        let past_i =
            i32::try_from(past_records).map_err(|_| not_implemented("CSA records exceed i32"))?;
        let records_i =
            i32::try_from(key_records).map_err(|_| not_implemented("CSA records exceed i32"))?;
        let mut builder = self.runtime.stream().launch_builder(&func);
        builder
            .arg(&kv)
            .arg(&gate)
            .arg(&ape)
            .arg(&norm)
            .arg(&past_key)
            .arg(&past_carry)
            .arg(&key)
            .arg(&carry)
            .arg(&batch_i)
            .arg(&sequence_i)
            .arg(&dim_i)
            .arg(&rope_i)
            .arg(&past_i)
            .arg(&records_i)
            .arg(&total);
        // SAFETY: one serial thread owns each batch row, preserving every
        // order-dependent oracle reduction and carry transition.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (batch as u32, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch csa_ratio4_index_compress", error))?;
        if sync {
            self.runtime.synchronize()?;
        }
        Ok(())
    }

    /// B6 ratio-4 stage-1: main compressed KV cache/carry (outputs 1/2) on
    /// device via `csa_ratio4_main_compress`. Reads the logical cursor from the
    /// device `total_sequence_length` scalar (input 9) — no host readback — so
    /// the launch is capture-clean. `sync` is `false` inside a captured region.
    fn run_device_main_compression(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        sync: bool,
    ) -> Result<()> {
        let (batch, sequence) = (inputs[0].shape[0], inputs[0].shape[1]);
        if batch == 0 || sequence == 0 {
            return Ok(());
        }
        let dim = inputs[5].shape[0];
        let past_records =
            record_row_capacity(inputs[6].shape, inputs[6].strides, "past_compressed_kv")?;
        let cache_records = record_row_capacity(
            outputs[1].shape,
            outputs[1].strides,
            "present_compressed_kv",
        )?;
        let source = format!("{}\n{}", block_quant::source(), MAIN4_COMPRESSION_SOURCE);
        let func = self.runtime.nvrtc_function(
            MAIN4_COMPRESSION_MODULE,
            &source,
            MAIN4_COMPRESSION_ENTRY,
        )?;
        let kv = cuptr(inputs[2].data_ptr::<u8>() as *const c_void);
        let gate = cuptr(inputs[3].data_ptr::<u8>() as *const c_void);
        let ape = cuptr(inputs[4].data_ptr::<u8>() as *const c_void);
        let norm = cuptr(inputs[5].data_ptr::<u8>() as *const c_void);
        let past_cache = cuptr(inputs[6].data_ptr::<u8>() as *const c_void);
        let past_carry = cuptr(inputs[7].data_ptr::<u8>() as *const c_void);
        let total = cuptr(inputs[9].data_ptr::<u8>() as *const c_void);
        let cache = cuptr(outputs[1].data_ptr_mut::<u8>() as *const c_void);
        let carry = cuptr(outputs[2].data_ptr_mut::<u8>() as *const c_void);
        let batch_i = i32::try_from(batch).map_err(|_| not_implemented("CSA batch exceeds i32"))?;
        let sequence_i =
            i32::try_from(sequence).map_err(|_| not_implemented("CSA sequence exceeds i32"))?;
        let dim_i = i32::try_from(dim).map_err(|_| not_implemented("CSA dimension exceeds i32"))?;
        let rope_i = i32::try_from(self.qk_rope_head_dim)
            .map_err(|_| not_implemented("CSA RoPE dimension exceeds i32"))?;
        let past_i =
            i32::try_from(past_records).map_err(|_| not_implemented("CSA records exceed i32"))?;
        let records_i =
            i32::try_from(cache_records).map_err(|_| not_implemented("CSA records exceed i32"))?;
        let mut builder = self.runtime.stream().launch_builder(&func);
        builder
            .arg(&kv)
            .arg(&gate)
            .arg(&ape)
            .arg(&norm)
            .arg(&past_cache)
            .arg(&past_carry)
            .arg(&cache)
            .arg(&carry)
            .arg(&batch_i)
            .arg(&sequence_i)
            .arg(&dim_i)
            .arg(&rope_i)
            .arg(&past_i)
            .arg(&records_i)
            .arg(&total);
        // SAFETY: one serial thread owns each batch row, preserving every
        // order-dependent oracle reduction and the FP8 finalize byte layout.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (batch as u32, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch csa_ratio4_main_compress", error))?;
        if sync {
            self.runtime.synchronize()?;
        }
        Ok(())
    }

    /// B6 stages 3–5 for ratio-4: index-query finalize + `dot→relu→
    /// weighted-head-sum` scoring + deterministic top-k selection, then a device
    /// head-broadcast into `selected_indices` (output 5). Runs entirely on device
    /// — the logical cursor is read from `total_sequence_length` (input 9), the
    /// scratch borrows the prepared caller parts (pinned during capture), and
    /// the selection is replicated by `csa_ratio4_index_replicate`. No host
    /// readback of indices (removes the B4/D5 host round trip), no per-call
    /// alloc/free. `sync` is `false` inside a captured region.
    fn run_device_index_scoring(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        sync: bool,
        scratch: &[WorkspaceView; 4],
    ) -> Result<()> {
        let (batch, sequence) = (inputs[0].shape[0], inputs[0].shape[1]);
        let index_heads = self.index_num_heads;
        let index_dim = self.index_head_dim;
        let records =
            record_row_capacity(outputs[3].shape, outputs[3].strides, "present_index_key")?;
        // selected_indices is [batch, index_heads, sequence, topk_width].
        let topk_width = outputs[5].shape[3];
        if batch == 0 || sequence == 0 || index_heads == 0 || topk_width == 0 {
            return Ok(());
        }

        // The entry bound the complete caller peak for these fixed-capacity
        // parts, including the live physical record-row strides.
        let transformed = cuptr(scratch[WS_TRANSFORMED].ptr().0.cast_const());
        let scores = cuptr(scratch[WS_SCORES].ptr().0.cast_const());
        let selected = cuptr(scratch[WS_SELECTED].ptr().0.cast_const());

        let total = cuptr(inputs[9].data_ptr::<u8>() as *const c_void);
        let index_query = cuptr(inputs[11].data_ptr::<u8>() as *const c_void);
        let index_weight = cuptr(inputs[12].data_ptr::<u8>() as *const c_void);
        let index_key = cuptr(outputs[3].data_ptr_mut::<u8>() as *const c_void);

        let source = format!("{}\n{}", block_quant::source(), INDEX_SELECT_SOURCE);
        let func = self
            .runtime
            .nvrtc_function(INDEX_SELECT_MODULE, &source, INDEX_SELECT_ENTRY)?;
        let batch_i = i32::try_from(batch).map_err(|_| not_implemented("CSA batch exceeds i32"))?;
        let sequence_i =
            i32::try_from(sequence).map_err(|_| not_implemented("CSA sequence exceeds i32"))?;
        let heads_i = i32::try_from(index_heads)
            .map_err(|_| not_implemented("CSA index heads exceed i32"))?;
        let dim_i = i32::try_from(index_dim)
            .map_err(|_| not_implemented("CSA index dimension exceeds i32"))?;
        let rope_i = i32::try_from(self.qk_rope_head_dim)
            .map_err(|_| not_implemented("CSA RoPE dimension exceeds i32"))?;
        let records_i =
            i32::try_from(records).map_err(|_| not_implemented("CSA records exceed i32"))?;
        let topk_i =
            i32::try_from(topk_width).map_err(|_| not_implemented("CSA topk exceeds i32"))?;
        let rows = batch * sequence;
        let grid = u32::try_from(rows)
            .map_err(|_| not_implemented(format!("{OP}: index scoring rows exceed u32")))?;

        let mut builder = self.runtime.stream().launch_builder(&func);
        builder
            .arg(&index_query)
            .arg(&index_weight)
            .arg(&index_key)
            .arg(&transformed)
            .arg(&scores)
            .arg(&selected)
            .arg(&batch_i)
            .arg(&sequence_i)
            .arg(&heads_i)
            .arg(&dim_i)
            .arg(&rope_i)
            .arg(&records_i)
            .arg(&total)
            .arg(&topk_i);
        // SAFETY: argument order/types match `csa_ratio4_index_select`; every
        // pointer is a live contiguous allocation sized by the shapes above (the
        // caller scratch retains the fixed-capacity peak), and one block per `(batch, query)`
        // row owns its scratch slices.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch csa_ratio4_index_select", error))?;

        // B6 device replicate: broadcast the shared `[batch, sequence, topk]`
        // selection across every index head into output 5 on device, replacing
        // the B4 host readback + host replicate + H2D.
        let replicate_source = INDEX_REPLICATE_SOURCE.to_string();
        let replicate = self.runtime.nvrtc_function(
            INDEX_REPLICATE_MODULE,
            &replicate_source,
            INDEX_REPLICATE_ENTRY,
        )?;
        let selected_out = cuptr(outputs[5].data_ptr_mut::<u8>() as *const c_void);
        let total_slots = rows
            .checked_mul(index_heads)
            .and_then(|value| value.checked_mul(topk_width))
            .ok_or_else(|| not_implemented(format!("{OP}: selected_indices size overflow")))?;
        let replicate_grid = u32::try_from(total_slots.div_ceil(256).max(1))
            .map_err(|_| not_implemented(format!("{OP}: replicate grid exceeds u32")))?;
        let mut replicate_builder = self.runtime.stream().launch_builder(&replicate);
        replicate_builder
            .arg(&selected)
            .arg(&selected_out)
            .arg(&batch_i)
            .arg(&heads_i)
            .arg(&sequence_i)
            .arg(&topk_i);
        // SAFETY: `selected` holds `rows * topk_width` i32 values; output 5 is a
        // live device allocation of `batch * index_heads * sequence * topk_width`
        // i32 values; one thread writes one output slot.
        unsafe {
            replicate_builder.launch(LaunchConfig {
                grid_dim: (replicate_grid, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch csa_ratio4_index_replicate", error))?;

        if sync {
            self.runtime.synchronize()?;
        }
        Ok(())
    }
}

impl CompressedSparseAttentionKernel {
    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let layout = self.scratch_layout(inputs, outputs)?;
        let scratch = layout.bind(workspace).map_err(|source| EpError::Backend {
            operation: "bind CompressedSparseAttention complete caller workspace",
            source: Box::new(source),
        })?;
        let capturing = self.runtime.is_capturing()?;
        if capturing && layout.bytes() != 0 {
            let used = WorkspaceView::new(
                workspace
                    .expect("nonempty layout bound a caller span")
                    .ptr(),
                layout.bytes(),
            );
            self.runtime.require_registered_workspace_capture(
                used,
                "CompressedSparseAttention computational scratch",
            )?;
        }
        if self.device_resident_ratio128 && !self.force_host {
            return self.run_device_ratio128(inputs, outputs, &scratch, capturing);
        }
        // B6/B7: the fully device-resident ratio-4 fp8 6-output config runs a
        // device-only pipeline — every stage reads the `total_sequence_length`
        // cursor on device, uses prepared, pinned caller scratch, and skips
        // the final stream sync while a CUDA graph is capturing. No host staging,
        // no per-call alloc/free, so the decode is capture-clean. This is the
        // **default** path after the B7 switchover (D7); the host-staged oracle
        // below stays reachable only when `ONNX_GENAI_CSA_FORCE_HOST` is set.
        if self.capturable && !self.force_host {
            return self.run_capturable_ratio4(inputs, outputs, &scratch, capturing);
        }
        if capturing {
            return Err(onnx_runtime_ep_api::EpError::KernelFailed(
                "CompressedSparseAttention reached its host-staged path during CUDA graph capture"
                    .into(),
            ));
        }
        // Stage every present input into dense host storage. Fixed-capacity
        // state bindings expose a smaller logical record cursor while retaining
        // their physical batch-row stride, so the copy follows the real view
        // geometry rather than treating the allocation as a compact tensor.
        let mut staged: Vec<Vec<u8>> = Vec::with_capacity(inputs.len());
        for (index, input) in inputs.iter().enumerate() {
            if input.is_absent() {
                staged.push(Vec::new());
                continue;
            }
            staged.push(device_view_to_dense_host(
                &self.runtime,
                input,
                &format!("input {index}"),
            )?);
        }

        let total_bytes: [u8; 8] = staged
            .get(9)
            .and_then(|bytes| bytes.as_slice().try_into().ok())
            .ok_or_else(|| {
                not_implemented(format!(
                    "{OP}: total_sequence_length input 9 must be one int64 scalar"
                ))
            })?;
        let total = usize::try_from(i64::from_ne_bytes(total_bytes)).map_err(|_| {
            not_implemented(format!(
                "{OP}: total_sequence_length input 9 must be non-negative"
            ))
        })?;
        let mut host_input_shapes = inputs
            .iter()
            .map(|input| input.shape.to_vec())
            .collect::<Vec<_>>();
        let current_kv_shape = host_input_shapes
            .get_mut(1)
            .ok_or_else(|| not_implemented(format!("{OP}: missing current_kv input 1")))?;
        if current_kv_shape.len() != 3 {
            return Err(not_implemented(format!(
                "{OP}: current_kv input 1 must be rank 3, got {current_kv_shape:?}"
            )));
        }
        if total < current_kv_shape[1] {
            current_kv_shape[1] = total;
            staged[1] = device_view_shape_to_dense_host(
                &self.runtime,
                &inputs[1],
                current_kv_shape,
                "input 1 current_kv logical prefix",
            )?;
        }
        let host_input_strides = host_input_shapes
            .iter()
            .map(|shape| compute_contiguous_strides(shape))
            .collect::<std::result::Result<Vec<_>, _>>()?;
        // Build dense host-resident input views. `DevicePtr` is a raw pointer,
        // so these views borrow nothing from `staged` at the type level;
        // `staged` remains alive until the oracle returns.
        let host_inputs: Vec<TensorView> = inputs
            .iter()
            .zip(&staged)
            .zip(&host_input_shapes)
            .zip(&host_input_strides)
            .map(|(((input, buf), shape), strides)| {
                if input.is_absent() {
                    TensorView::absent(input.dtype)
                } else {
                    TensorView::new(
                        onnx_runtime_ep_api::DevicePtr(buf.as_ptr() as *const c_void),
                        input.dtype,
                        shape,
                        strides,
                        DeviceId::cpu(),
                    )
                }
            })
            .collect();

        // The CPU oracle writes dense host outputs; the upload below scatters
        // those bytes through each device output's actual strides.
        let out_dtypes: Vec<DataType> = outputs.iter().map(|o| o.dtype).collect();
        let out_shapes: Vec<Vec<usize>> = outputs.iter().map(|o| o.shape.to_vec()).collect();
        let out_strides: Vec<Vec<i64>> = out_shapes
            .iter()
            .map(|shape| compute_contiguous_strides(shape))
            .collect::<std::result::Result<_, _>>()?;
        let mut out_bufs: Vec<Vec<u8>> = outputs.iter().map(|o| vec![0u8; o.byte_size()]).collect();

        let mut host_outputs: Vec<TensorMut> = out_bufs
            .iter_mut()
            .enumerate()
            .map(|(index, buf)| {
                TensorMut::new(
                    onnx_runtime_ep_api::DevicePtrMut(buf.as_mut_ptr() as *mut c_void),
                    out_dtypes[index],
                    &out_shapes[index],
                    &out_strides[index],
                    DeviceId::cpu(),
                )
            })
            .collect();

        // The B0 dispatch seam deliberately routes every stage through this one
        // host oracle invocation. Later phases replace individual `Host` arms;
        // changing a mode today cannot alter numerical behavior.
        self.run_host_staged_pipeline(&host_inputs, &mut host_outputs)?;

        // Release the borrow of `out_bufs` before uploading the results.
        drop(host_outputs);
        drop(host_inputs);

        for (index, output) in outputs.iter_mut().enumerate() {
            dense_host_to_device_view(
                &self.runtime,
                &out_bufs[index],
                output,
                &format!("output {index}"),
            )?;
        }

        // B2 device stage-1: overwrite the host-oracle cache/carry with the
        // independently computed device result.  The host invocation remains
        // the compatibility path for all other stages and output shapes.
        if !self.force_host
            && self.device_compression
            && self.dispatch.mode(CsaPipelineStage::CompressionUpdate) == CsaStageMode::Device
            // The f32 cache remains B1's strict-Y reference path.  Its device
            // attention consumes the exact f32 oracle record, while B2 owns the
            // hybrid FP8 record format (including its BF16 RoPE tail).
            && outputs[1].dtype == DataType::Uint8
        {
            self.run_device_compression(inputs, outputs, true)?;
        }

        if !self.force_host
            && self.device_index_compression
            && self.dispatch.mode(CsaPipelineStage::IndexKeyUpdate) == CsaStageMode::Device
        {
            self.run_device_index_compression(inputs, outputs, true)?;
        }

        // B6 device stage-1 for ratio-4: overwrite the host-oracle main
        // compressed KV cache/carry with the device result (byte-exact FP8).
        if !self.force_host
            && self.device_main_compression
            && self.dispatch.mode(CsaPipelineStage::CompressionUpdate) == CsaStageMode::Device
        {
            self.run_device_main_compression(inputs, outputs, true)?;
        }

        // B4 device stages 3–5: recompute `selected_indices` (output 5) on device
        // from the freshly written device `present_index_key` (output 3).
        if !self.force_host
            && self.device_index_scoring
            && outputs.len() == 6
            && self.dispatch.mode(CsaPipelineStage::Selection) == CsaStageMode::Device
        {
            self.run_device_index_scoring(inputs, outputs, true, &scratch)?;
        }

        // B1 device stage-7: ratio-128 f32-cache consumes the f32 candidate
        // records and recomputes `Y` on device. This path is never taken for
        // ratio-4 (its cache is the packed FP8/BF16 583-byte record, not f32).
        if !self.force_host
            && self.device_attention
            && self
                .dispatch
                .mode(CsaPipelineStage::SparseSinkSoftmaxAttention)
                == CsaStageMode::Device
        {
            self.run_device_attention(inputs, outputs, true, &scratch)?;
        }

        // B5 device stage-6/7: ratio-4 fused selection→attention. Gated on the
        // ratio-4 flag AND `selected_indices` presence (6 outputs) — the device
        // kernel dereferences the B4 device-selected record IDs held in output 5.
        // A 5-output ratio-4 node omits `selected_indices`, so there is nothing to
        // dereference: `Y` stays the host-staged oracle result already uploaded
        // above, and we must NOT fall through to `run_device_attention` (the
        // ratio-128 kernel), which would read the 583-byte packed record as
        // `f32×512` out of bounds and clobber the correct `Y`.
        if !self.force_host
            && self.device_ratio4_attention
            && outputs.len() == 6
            && self
                .dispatch
                .mode(CsaPipelineStage::SparseSinkSoftmaxAttention)
                == CsaStageMode::Device
        {
            self.run_device_ratio4_attention(inputs, outputs, true, &scratch)?;
        }

        // §8 metrics for the host-staged (diagnostic / non-capturable) path.
        // `host_bytes` is the real staging traffic: every input D2H blit plus
        // every output H2D blit. This runs off any captured path (the host-staged
        // path is never capturable), so the record is capture-safe.
        let host_bytes: u64 = staged.iter().map(|buf| buf.len() as u64).sum::<u64>()
            + out_bufs.iter().map(|buf| buf.len() as u64).sum::<u64>();
        let mode = if self.force_host && self.capturable {
            CsaAttentionMode::Host
        } else if (self.device_ratio4_attention && outputs.len() == 6) || self.device_attention {
            CsaAttentionMode::Device
        } else {
            CsaAttentionMode::Host
        };
        self.metrics.record_layer(
            self.layer_id,
            CsaLayerMetrics {
                mode,
                cursors: CsaCursors::from_sequence(self.sequence_cursor(inputs), self.ratio),
                bytes_avoided: 0,
                host_bytes,
                device_bytes: 0,
                sink_mass: 0.0,
                stage_timings_us: [0; 8],
                decode_count: 0,
            },
        );

        self.runtime.synchronize()
    }
}

impl Kernel for CompressedSparseAttentionKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }
    fn workspace_requirement(
        &self,
        _inputs: &[TensorMetadata<'_>],
        _outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        // Record rows may have physical capacity in their live strides.
        Ok(WorkspacePreparation::Deferred)
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        _metadata: &[TensorMetadata<'_>],
        _output_metadata: &[OutputMetadata<'_>],
        _cached: Option<WorkspacePreparation>,
    ) -> Result<WorkspaceExecutionPreparation> {
        csa_scratch_requirement(&self.scratch_layout(inputs, outputs)?)
            .map(WorkspaceExecutionPreparation::Ready)
    }
    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: onnx_runtime_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        let workspace = kernel_execution_context.workspace();

        self.run(inputs, outputs, workspace)
    }

    fn supports_strided_input(&self, input_idx: usize) -> bool {
        let device_path = !self.force_host && (self.device_resident_ratio128 || self.capturable);
        !device_path || matches!(input_idx, 6 | 17)
    }

    fn capture_support(&self) -> onnx_runtime_ep_api::CaptureSupport {
        // Ratio-4 fp8 six-output and ratio-128 fp8 three-output configurations
        // run cursor-driven pipelines with prepared, pinned caller scratch
        // and no per-call alloc/free/sync while capture is active.
        // `ONNX_GENAI_CSA_FORCE_HOST` (D7) forces the host-staged oracle, which
        // host-stages (D2H inputs, H2D outputs, per-copy syncs) — illegal during
        // capture — so it must report non-capturable. Every other config also
        // stays non-capturable.
        if !self.capturable {
            return onnx_runtime_ep_api::CaptureSupport::unsupported(
                "requires a fully device-resident ratio-4 or ratio-128 fp8 compressed-attention path",
            );
        }
        if self.force_host {
            return onnx_runtime_ep_api::CaptureSupport::unsupported(
                "ONNX_GENAI_CSA_FORCE_HOST selects a host-staged path with D2H/H2D copies and synchronization",
            );
        }
        onnx_runtime_ep_api::CaptureSupport::Supported
    }
}

/// Claim-time denial for `pkg.nxrt._private::CompressedSparseAttention`. Rejects any
/// ratio / cache-layout / sink-mode / arity combination the CPU oracle does not
/// accept (via a dry-run of the CPU factory), plus explicit dtype gating on the
/// dtype-fixed inputs, so unsupported combinations never reach `execute`
/// (docs/models/DEEPSEEK_CSA_MTP_RUNTIME.md §4.8).
pub(crate) fn unsupported_reason(
    node: &Node,
    shapes: &[Shape],
    input_dtypes: &[DataType],
) -> Option<Cow<'static, str>> {
    // Attribute/arity gating: the CPU factory validates the full frozen-v1
    // attribute set and required-input names; any rejection there is a config we
    // cannot correctly execute host-staged either.
    let concrete_shapes = shapes
        .iter()
        .map(|shape| as_static_shape(shape))
        .collect::<Option<Vec<_>>>()
        .unwrap_or_default();
    if let Err(error) = CpuCsaFactory.create(node, &concrete_shapes) {
        return Some(Cow::Owned(format!("{OP}: {error}")));
    }

    if shapes.len() != node.inputs().len() || input_dtypes.len() != node.inputs().len() {
        return Some(Cow::Owned(format!(
            "{OP}: claim metadata must cover all {} positional inputs (got {} shapes and {} dtypes)",
            node.inputs().len(),
            shapes.len(),
            input_dtypes.len()
        )));
    }

    let ratio = usize::try_from(
        node.attr("compression_ratio")
            .and_then(|attribute| attribute.as_int())
            .expect("CPU factory accepted compression_ratio"),
    )
    .expect("CPU factory accepted positive compression_ratio");
    let cache_format = node
        .attr("cache_format")
        .and_then(|attribute| attribute.as_str())
        .unwrap_or("f32");

    // Claim-time sizing is metadata-only: it validates fixed static bounds but
    // does not query free memory or reserve device storage.
    if let Err(error) = CsaBufferLayout::from_claim(node, shapes, ratio) {
        return Some(Cow::Owned(format!("{OP}: {error}")));
    }

    let result = match ratio {
        4 => validate_ratio4_claim(node, shapes, input_dtypes, cache_format),
        128 => validate_ratio128_claim(node, shapes, input_dtypes, cache_format),
        _ => unreachable!("CPU factory rejected unsupported compression ratio"),
    }
    .and_then(|()| validate_attention_bias_claim(node, shapes, input_dtypes));

    result
        .err()
        .map(|reason| Cow::Owned(format!("{OP}: {reason}")))
}

fn validate_ratio4_claim(
    node: &Node,
    shapes: &[Shape],
    input_dtypes: &[DataType],
    cache_format: &str,
) -> std::result::Result<(), String> {
    if node.inputs().len() < 19 || node.inputs()[11..19].iter().any(Option::is_none) {
        return Err("ratio-4 requires all eight index inputs (11..=18)".into());
    }
    if !(5..=6).contains(&node.outputs().len()) {
        return Err(format!(
            "ratio-4 requires 5 or 6 outputs, got {}",
            node.outputs().len()
        ));
    }
    if node
        .attr("index_head_dim")
        .and_then(|attribute| attribute.as_int())
        != Some(128)
    {
        return Err("ratio-4 requires index_head_dim=128".into());
    }
    if cache_format != "fp8_e4m3_block64" {
        return Err(format!(
            "ratio-4 requires cache_format='fp8_e4m3_block64', got '{cache_format}'"
        ));
    }
    require_fixed_contract(node, 4)?;

    for &(index, expected, name) in &[
        (0, DataType::Float32, "query"),
        (1, DataType::Float32, "current_kv"),
        (2, DataType::Float32, "compressor_kv"),
        (3, DataType::Float32, "compressor_gate"),
        (4, DataType::Float32, "compressor_ape"),
        (5, DataType::Float32, "compressor_norm"),
        (6, DataType::Uint8, "past_compressed_kv"),
        (7, DataType::Float32, "past_compression_carry"),
        (8, DataType::Int32, "seqlens_k"),
        (9, DataType::Int64, "total_sequence_length"),
        (10, DataType::Float32, "head_sink"),
        (11, DataType::Float32, "index_query"),
        (12, DataType::Float32, "index_weight"),
        (13, DataType::Float32, "index_compressor_kv"),
        (14, DataType::Float32, "index_compressor_gate"),
        (15, DataType::Float32, "index_compressor_ape"),
        (16, DataType::Float32, "index_compressor_norm"),
        (17, DataType::Uint8, "past_index_key"),
        (18, DataType::Float32, "past_index_carry"),
    ] {
        require_dtype(input_dtypes, index, expected, name)?;
    }
    let heads = required_attr(node, "num_heads")?;
    let index_heads = required_attr(node, "index_num_heads")?;
    for (index, name, contract) in [
        (0, "query", vec![Any, NonZero, Fixed(heads), Fixed(512)]),
        (1, "current_kv", vec![Same(0, 0), Any, Fixed(512)]),
        (
            2,
            "compressor_kv",
            vec![Same(0, 0), Same(0, 1), Fixed(1024)],
        ),
        (
            3,
            "compressor_gate",
            vec![Same(0, 0), Same(0, 1), Fixed(1024)],
        ),
        (4, "compressor_ape", vec![Fixed(4), Fixed(1024)]),
        (5, "compressor_norm", vec![Fixed(512)]),
        (6, "past_compressed_kv", vec![Same(0, 0), Any, Fixed(583)]),
        (
            7,
            "past_compression_carry",
            vec![Same(0, 0), Fixed(8), Fixed(2), Fixed(1024)],
        ),
        (8, "seqlens_k", vec![Same(0, 0)]),
        (9, "total_sequence_length", vec![]),
        (10, "head_sink", vec![Fixed(heads)]),
        (
            11,
            "index_query",
            vec![Same(0, 0), Same(0, 1), Fixed(index_heads), Fixed(128)],
        ),
        (
            12,
            "index_weight",
            vec![Same(0, 0), Same(0, 1), Fixed(index_heads)],
        ),
        (
            13,
            "index_compressor_kv",
            vec![Same(0, 0), Same(0, 1), Fixed(256)],
        ),
        (
            14,
            "index_compressor_gate",
            vec![Same(0, 0), Same(0, 1), Fixed(256)],
        ),
        (15, "index_compressor_ape", vec![Fixed(4), Fixed(256)]),
        (16, "index_compressor_norm", vec![Fixed(128)]),
        (17, "past_index_key", vec![Same(0, 0), Any, Fixed(68)]),
        (
            18,
            "past_index_carry",
            vec![Same(0, 0), Fixed(8), Fixed(2), Fixed(256)],
        ),
    ] {
        require_shape(shapes, index, name, &contract)?;
    }
    Ok(())
}

fn validate_ratio128_claim(
    node: &Node,
    shapes: &[Shape],
    input_dtypes: &[DataType],
    cache_format: &str,
) -> std::result::Result<(), String> {
    for (index, input) in node.inputs().iter().enumerate().take(19).skip(11) {
        if input.is_some() {
            return Err(format!(
                "ratio-4-only input {index} is unsupported for ratio-128"
            ));
        }
    }
    if node.outputs().len() != 3 {
        return Err(format!(
            "ratio-128 requires exactly 3 outputs, got {}",
            node.outputs().len()
        ));
    }
    if cache_format == "fp4_e2m1_block32" {
        return Err(
            "ratio-128 attention-compressor state uses f32 or hybrid FP8/BF16 records, not FP4"
                .into(),
        );
    }
    require_fixed_contract(node, 128)?;

    let cache_dtype = if cache_format == "f32" {
        DataType::Float32
    } else {
        DataType::Uint8
    };
    for &(index, expected, name) in &[
        (0, DataType::Float32, "query"),
        (1, DataType::Float32, "current_kv"),
        (2, DataType::Float32, "compressor_kv"),
        (3, DataType::Float32, "compressor_gate"),
        (4, DataType::Float32, "compressor_ape"),
        (5, DataType::Float32, "compressor_norm"),
        (6, cache_dtype, "past_compressed_kv"),
        (7, DataType::Float32, "past_compression_carry"),
        (8, DataType::Int32, "seqlens_k"),
        (9, DataType::Int64, "total_sequence_length"),
        (10, DataType::Float32, "head_sink"),
    ] {
        require_dtype(input_dtypes, index, expected, name)?;
    }

    let heads = required_attr(node, "num_heads")?;
    let stored_width = if cache_format == "f32" { 512 } else { 583 };
    for (index, name, contract) in [
        (0, "query", vec![Any, NonZero, Fixed(heads), Fixed(512)]),
        (1, "current_kv", vec![Same(0, 0), Any, Fixed(512)]),
        (2, "compressor_kv", vec![Same(0, 0), Same(0, 1), Fixed(512)]),
        (
            3,
            "compressor_gate",
            vec![Same(0, 0), Same(0, 1), Fixed(512)],
        ),
        (4, "compressor_ape", vec![Fixed(128), Fixed(512)]),
        (5, "compressor_norm", vec![Fixed(512)]),
        (
            6,
            "past_compressed_kv",
            vec![Same(0, 0), Any, Fixed(stored_width)],
        ),
        (
            7,
            "past_compression_carry",
            vec![Same(0, 0), Fixed(128), Fixed(2), Fixed(512)],
        ),
        (8, "seqlens_k", vec![Same(0, 0)]),
        (9, "total_sequence_length", vec![]),
        (10, "head_sink", vec![Fixed(heads)]),
    ] {
        require_shape(shapes, index, name, &contract)?;
    }
    Ok(())
}

fn validate_attention_bias_claim(
    node: &Node,
    shapes: &[Shape],
    input_dtypes: &[DataType],
) -> std::result::Result<(), String> {
    if !node.inputs().get(19).is_some_and(Option::is_some)
        || input_dtypes.get(19) == Some(&DataType::Undefined)
    {
        return Ok(());
    }

    require_dtype(input_dtypes, 19, DataType::Float32, "attention_bias")?;
    let bias_shape = &shapes[19];
    if bias_shape.len() > 4 {
        return Err(format!(
            "input 19 ('attention_bias') rank {} unsupported; expected rank <= 4",
            bias_shape.len()
        ));
    }

    if let Some(static_shape) = as_static_shape(bias_shape) {
        let elements = static_shape
            .iter()
            .try_fold(1usize, |count, &dimension| count.checked_mul(dimension));
        if elements
            .and_then(|count| count.checked_mul(std::mem::size_of::<f32>()))
            .is_none_or(|bytes| bytes > isize::MAX as usize)
        {
            return Err(format!(
                "input 19 ('attention_bias') byte count overflow or exceeds isize::MAX for shape {static_shape:?}"
            ));
        }
    }

    let heads = required_attr(node, "num_heads")?;
    let target = [
        shapes[0][0].as_static(),
        Some(heads),
        shapes[0][1].as_static(),
        None,
    ];
    let offset = 4 - bias_shape.len();
    for (axis, dimension) in bias_shape.iter().enumerate() {
        let Some(got) = dimension.as_static() else {
            continue;
        };
        let target_axis = offset + axis;
        if got != 1 && target[target_axis].is_some_and(|expected| got != expected) {
            return Err(format!(
                "input 19 ('attention_bias') shape {bias_shape:?} is not broadcastable to attention scores [{:?}, {heads}, {:?}, ?]",
                shapes[0][0], shapes[0][1]
            ));
        }
    }
    Ok(())
}

fn require_fixed_contract(node: &Node, ratio: usize) -> std::result::Result<(), String> {
    if required_attr(node, "head_dim")? != 512 {
        return Err(format!("ratio-{ratio} requires head_dim=512"));
    }
    let rope_dim = match node.attr("qk_rope_head_dim") {
        Some(attribute) => attribute
            .as_int()
            .ok_or_else(|| "qk_rope_head_dim must be an integer".to_string())?,
        None => 0,
    };
    if rope_dim != 64 {
        return Err(format!("ratio-{ratio} requires qk_rope_head_dim=64"));
    }
    Ok(())
}

fn required_attr(node: &Node, name: &str) -> std::result::Result<usize, String> {
    node.attr(name)
        .and_then(|attribute| attribute.as_int())
        .and_then(|value| usize::try_from(value).ok())
        .ok_or_else(|| format!("missing or invalid integer attribute '{name}'"))
}

fn require_dtype(
    input_dtypes: &[DataType],
    index: usize,
    expected: DataType,
    name: &str,
) -> std::result::Result<(), String> {
    let got = input_dtypes[index];
    if got != expected {
        return Err(format!(
            "input {index} ('{name}') dtype {got:?} unsupported; expected {expected:?}"
        ));
    }
    Ok(())
}

#[derive(Clone, Copy)]
enum ShapeAxis {
    Any,
    NonZero,
    Fixed(usize),
    Same(usize, usize),
}
use ShapeAxis::{Any, Fixed, NonZero, Same};

fn require_shape(
    shapes: &[Shape],
    index: usize,
    name: &str,
    contract: &[ShapeAxis],
) -> std::result::Result<(), String> {
    let shape = &shapes[index];
    if shape.len() != contract.len() {
        return Err(format!(
            "input {index} ('{name}') rank {} unsupported; expected {}",
            shape.len(),
            contract.len()
        ));
    }
    for (axis, requirement) in contract.iter().enumerate() {
        let mismatch = match requirement {
            Any => None,
            NonZero if shape[axis] == Dim::Static(0) => Some("must be nonzero".into()),
            NonZero => None,
            Fixed(expected) => shape[axis]
                .as_static()
                .filter(|got| got != expected)
                .map(|got| format!("is {got}; expected {expected}")),
            Same(other_input, other_axis) => {
                match (
                    shape[axis].as_static(),
                    shapes[*other_input][*other_axis].as_static(),
                ) {
                    (Some(got), Some(expected)) if got != expected => {
                        Some(format!("is {got}; expected {expected}"))
                    }
                    _ => None,
                }
            }
        };
        if let Some(mismatch) = mismatch {
            return Err(format!("input {index} ('{name}') axis {axis} {mismatch}"));
        }
    }
    Ok(())
}
