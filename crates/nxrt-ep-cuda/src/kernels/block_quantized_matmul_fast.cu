// Fast SM-portable coalesced warp kernels for BlockQuantizedMatMul.
//
// Compile-time configuration macros prepended by block_quantized_matmul.rs:
//   FAST_FMT           - 0..13 selecting one quantized format (zero runtime switch)
//   FAST_TILE_M        - 1, 2, 4, or 8 rows of activation processed per weight load
//   FAST_WARPS_PER_COL - 1, 2, or 4 warps cooperating on each output column
//   FAST_COLS_PER_CTA  - columns per CTA when FAST_WARPS_PER_COL == 1 (typically 4)
//
// Numeric contract:
//   - Activations stay IEEE-754 FP32 (zero Q8_1 quantization loss).
//   - Every weight decode matches the CPU reference and dequantize_packed.cu
//     (strict __fmul_rn / __fsub_rn / __fadd_rn for affine blocks), so one-hot
//     dequantization is bit-exact and random GEMV/GEMM matches within FP32 ulps.
//   - Handles arbitrary non-block-aligned K (guarded on the single tail block).

#define FMT_Q4_K       0
#define FMT_Q6_K       1
#define FMT_Q5_K       2
#define FMT_Q3_K       3
#define FMT_Q2_K       4
#define FMT_IQ4_XS     5
#define FMT_Q8_0       6
#define FMT_Q4_0       7
#define FMT_Q4_1       8
#define FMT_Q5_0       9
#define FMT_Q5_1       10
#define FMT_IQ4_NL     11
#define FMT_MXFP4      12
#define FMT_ONNX_MXFP4 13

// Register-resident 16-entry signed int8 LUTs (zero __constant__ memory warp
// serialization when 32 lanes decode 16 distinct 4-bit nibbles in parallel).
__device__ __forceinline__ int fast_e2m1_doubled_lookup(unsigned int idx) {
    // [0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12]
    const unsigned int lo = (idx & 4u) ? 0x0c080604u : 0x03020100u;
    const unsigned int hi = (idx & 4u) ? 0xf4f8fafcu : 0xfdfeff00u;
    const unsigned int word = (idx & 8u) ? hi : lo;
    return (int)(signed char)((word >> ((idx & 3u) << 3)) & 0xffu);
}

__device__ __forceinline__ int fast_iq4_nl_lookup(unsigned int idx) {
    // [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113]
    const unsigned int lo = (idx & 4u) ? 0xf6eaddcfu : 0xbfad9881u;
    const unsigned int hi = (idx & 4u) ? 0x71594535u : 0x26190d01u;
    const unsigned int word = (idx & 8u) ? hi : lo;
    return (int)(signed char)((word >> ((idx & 3u) << 3)) & 0xffu);
}

__device__ __forceinline__ unsigned short fast_load_u16_le(const unsigned char* p) {
    return (unsigned short)p[0] | ((unsigned short)p[1] << 8);
}

__device__ __forceinline__ unsigned short fast_load_u16_safe(const unsigned char* p) {
    if ((((unsigned long long)p) & 1ull) == 0ull) {
        return *reinterpret_cast<const unsigned short*>(p);
    }
    return fast_load_u16_le(p);
}

__device__ __forceinline__ unsigned int fast_load_u32_le(const unsigned char* p) {
    return (unsigned int)p[0]
        | ((unsigned int)p[1] << 8)
        | ((unsigned int)p[2] << 16)
        | ((unsigned int)p[3] << 24);
}

__device__ __forceinline__ unsigned int fast_load_u32_safe(const unsigned char* p) {
    if ((((unsigned long long)p) & 3ull) == 0ull) {
        return *reinterpret_cast<const unsigned int*>(p);
    }
    if ((((unsigned long long)p) & 1ull) == 0ull) {
        const unsigned short lo = *reinterpret_cast<const unsigned short*>(p);
        const unsigned short hi = *reinterpret_cast<const unsigned short*>(p + 2);
        return (unsigned int)lo | ((unsigned int)hi << 16);
    }
    return fast_load_u32_le(p);
}

// Uniform-branch 32-bit load for formats with 2-byte-aligned blocks
// (Q4_0=18B, Q5_0=22B, IQ4_NL=18B): adjacent blocks in the same warp alternate
// between 4-byte and 2-byte alignment, so checking only bit 0 avoids warp divergence.
__device__ __forceinline__ unsigned int fast_load_u32_even_safe(const unsigned char* p) {
    if ((((unsigned long long)p) & 1ull) == 0ull) {
        const unsigned int lo = (unsigned int)(*reinterpret_cast<const unsigned short*>(p));
        const unsigned int hi = (unsigned int)(*reinterpret_cast<const unsigned short*>(p + 2));
        return lo | (hi << 16);
    }
    return fast_load_u32_le(p);
}

__device__ __forceinline__ uint2 fast_load_u2_safe(const unsigned char* p) {
    if ((((unsigned long long)p) & 7ull) == 0ull) {
        return *reinterpret_cast<const uint2*>(p);
    }
    return make_uint2(fast_load_u32_safe(p), fast_load_u32_safe(p + 4));
}

__device__ __forceinline__ uint4 fast_load_u4_safe(const unsigned char* p) {
    if ((((unsigned long long)p) & 15ull) == 0ull) {
        return *reinterpret_cast<const uint4*>(p);
    }
    return make_uint4(
        fast_load_u32_safe(p),
        fast_load_u32_safe(p + 4),
        fast_load_u32_safe(p + 8),
        fast_load_u32_safe(p + 12));
}

__device__ __forceinline__ void fast_q4_k_scales_from_u4(
    uint4 hdr, int quarter, int* sc_lo, int* m_lo, int* sc_hi, int* m_hi)
{
    const int shift = (quarter & 1) << 4;
    if (quarter < 2) {
        *sc_lo = (int)((hdr.y >> shift) & 63u);
        *m_lo  = (int)((hdr.z >> shift) & 63u);
        *sc_hi = (int)((hdr.y >> (shift + 8)) & 63u);
        *m_hi  = (int)((hdr.z >> (shift + 8)) & 63u);
    } else {
        *sc_lo = (int)(((hdr.w >> shift) & 15u) | (((hdr.y >> (shift + 6)) & 3u) << 4));
        *m_lo  = (int)(((hdr.w >> (shift + 4)) & 15u) | (((hdr.z >> (shift + 6)) & 3u) << 4));
        *sc_hi = (int)(((hdr.w >> (shift + 8)) & 15u) | (((hdr.y >> (shift + 14)) & 3u) << 4));
        *m_hi  = (int)(((hdr.w >> (shift + 12)) & 15u) | (((hdr.z >> (shift + 14)) & 3u) << 4));
    }
}

__device__ __forceinline__ float fast_fp16_to_fp32(unsigned short bits) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"(bits));
    return value;
}

__device__ __forceinline__ float fast_e8m0_half_scale(unsigned char exponent) {
    if (exponent == 0xffu) {
        return __uint_as_float(0x7fc00000u);
    }
    if (exponent < 2u) {
        return __uint_as_float(0x00200000u << exponent);
    }
    return __uint_as_float(((unsigned int)(exponent - 1u)) << 23);
}

__device__ __forceinline__ float fast_onnx_e8m0_half_scale(unsigned char exponent) {
    const unsigned int e = (unsigned int)exponent;
    const unsigned int bits = e < 2u ? (0x00200000u << e) : ((e - 1u) << 23);
    return __uint_as_float(bits);
}

__device__ __forceinline__ void fast_q4_k_scale_min(
    const unsigned char* scales, int index, int* scale, int* minimum)
{
    if (index < 4) {
        *scale = scales[index] & 63u;
        *minimum = scales[index + 4] & 63u;
    } else {
        *scale = (scales[index + 4] & 15u) | ((scales[index - 4] >> 6) << 4);
        *minimum = (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4);
    }
}

__device__ __forceinline__ int fast_q3_k_scale(const unsigned char* scales, int index) {
    unsigned char unpacked;
    if (index < 4) {
        unpacked = (scales[index] & 15u) | (((scales[index + 8] >> 0) & 3u) << 4);
    } else if (index < 8) {
        unpacked = (scales[index] & 15u) | (((scales[index + 4] >> 2) & 3u) << 4);
    } else if (index < 12) {
        unpacked = (scales[index - 8] >> 4) | (((scales[index] >> 4) & 3u) << 4);
    } else {
        unpacked = (scales[index - 8] >> 4) | (((scales[index - 4] >> 6) & 3u) << 4);
    }
    return (int)unpacked - 32;
}

__device__ __forceinline__ float4 fast_load_f4(const float* p) {
    if ((((unsigned long long)p) & 15ull) == 0ull) {
        return *reinterpret_cast<const float4*>(p);
    }
    return make_float4(p[0], p[1], p[2], p[3]);
}

template<bool GUARD>
__device__ __forceinline__ float4 fast_load_f4_guarded(
    const float* __restrict__ act, int k, int elem_base)
{
    if (!GUARD) {
        return fast_load_f4(act + elem_base);
    }
    if (elem_base >= k) {
        return make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    if (k - elem_base >= 4) {
        return fast_load_f4(act + elem_base);
    }
    return make_float4(
        act[elem_base],
        elem_base + 1 < k ? act[elem_base + 1] : 0.0f,
        elem_base + 2 < k ? act[elem_base + 2] : 0.0f,
        0.0f);
}

template<bool GUARD>
__device__ __forceinline__ float fast_load_f1_guarded(
    const float* __restrict__ act, int k, int elem)
{
    return (!GUARD || elem < k) ? act[elem] : 0.0f;
}

__device__ __forceinline__ void fast_store_f4(float* p, float4 v) {
    if ((((unsigned long long)p) & 15ull) == 0ull) {
        *reinterpret_cast<float4*>(p) = v;
        return;
    }
    p[0] = v.x;
    p[1] = v.y;
    p[2] = v.z;
    p[3] = v.w;
}

__device__ __forceinline__ float fast_warp_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Accumulate 4 consecutive dequantized FP32 weights against a preloaded float4
// M=1 activation. Forming each weight before multiplying by `a` matches the
// reference dequantization semantics and prevents intermediate overflow on
// extreme inputs; `GUARD` skips out-of-range tail lanes completely.
template<bool GUARD>
__device__ __forceinline__ float accum4_m1(
    float acc,
    int k,
    int elem_base,
    float4 a,
    float w0, float w1, float w2, float w3)
{
    float s;
    if (!GUARD || elem_base + 3 < k) {
        s = (a.x * w0 + a.y * w1) + (a.z * w2 + a.w * w3);
    } else {
        s = 0.0f;
        if (elem_base + 0 < k) s += a.x * w0;
        if (elem_base + 1 < k) s += a.y * w1;
        if (elem_base + 2 < k) s += a.z * w2;
    }
    return acc + s;
}

// Accumulate 4 consecutive decoded weights into acc[0..TILE_M-1].
template<int TILE_M, bool GUARD>
__device__ __forceinline__ void accum4(
    float acc[TILE_M],
    const float* __restrict__ act_base,
    unsigned long long k_u64,
    int k,
    int row_count,
    int elem_base,
    float w0, float w1, float w2, float w3)
{
    if (!GUARD) {
#pragma unroll
        for (int r = 0; r < TILE_M; ++r) {
            if (r < row_count) {
                const float4 a = fast_load_f4(act_base + (unsigned long long)r * k_u64 + elem_base);
                acc[r] += a.x * w0 + a.y * w1 + a.z * w2 + a.w * w3;
            }
        }
    } else {
        if (elem_base >= k) {
            return;
        }
#pragma unroll
        for (int r = 0; r < TILE_M; ++r) {
            if (r < row_count) {
                const float* row_ptr = act_base + (unsigned long long)r * k_u64;
                if (k - elem_base >= 4) {
                    const float4 a = fast_load_f4(row_ptr + elem_base);
                    acc[r] += a.x * w0 + a.y * w1 + a.z * w2 + a.w * w3;
                } else {
                    acc[r] += row_ptr[elem_base] * w0;
                    if (elem_base + 1 < k) acc[r] += row_ptr[elem_base + 1] * w1;
                    if (elem_base + 2 < k) acc[r] += row_ptr[elem_base + 2] * w2;
                }
            }
        }
    }
}

// Accumulate 1 decoded weight at `elem` into acc[0..TILE_M-1].
template<int TILE_M, bool GUARD>
__device__ __forceinline__ void accum1(
    float acc[TILE_M],
    const float* __restrict__ act_base,
    unsigned long long k_u64,
    int k,
    int row_count,
    int elem,
    float w)
{
    if (GUARD && elem >= k) {
        return;
    }
#pragma unroll
    for (int r = 0; r < TILE_M; ++r) {
        if (r < row_count) {
            acc[r] += act_base[(unsigned long long)r * k_u64 + elem] * w;
        }
    }
}

// Store 4 consecutive decoded weights into a dequantized FP32 output row.
template<bool GUARD>
__device__ __forceinline__ void store4(
    float* __restrict__ out_row,
    int k,
    int elem_base,
    float w0, float w1, float w2, float w3)
{
    if (!GUARD) {
        fast_store_f4(out_row + elem_base, make_float4(w0, w1, w2, w3));
    } else {
        if (elem_base + 0 < k) out_row[elem_base + 0] = w0;
        if (elem_base + 1 < k) out_row[elem_base + 1] = w1;
        if (elem_base + 2 < k) out_row[elem_base + 2] = w2;
        if (elem_base + 3 < k) out_row[elem_base + 3] = w3;
    }
}

template<bool GUARD>
__device__ __forceinline__ void store1(
    float* __restrict__ out_row, int k, int elem, float w)
{
    if (!GUARD || elem < k) {
        out_row[elem] = w;
    }
}

// ============================================================================
// Per-format warp block step (one block of qk elements per 32-lane warp; for
// 4/5-bit qk=32 formats, half-warp per block -> 2 blocks per warp step).
// ============================================================================

#if FAST_FMT == FMT_Q4_K
#define FAST_QK 256
#define FAST_BLOCK_BYTES 144

template<int COLS, bool GUARD>
__device__ __forceinline__ void step_block_dot_m1(
    const unsigned char* const __restrict__ row_ptrs[COLS],
    unsigned long long byte_off,
    const float* __restrict__ act,
    int k,
    int block_base_elem,
    int lane,
    float acc[COLS])
{
    const int quarter = lane >> 3;
    const int word = lane & 7;
    const int elem_lo = block_base_elem + quarter * 64 + word * 4;
    const int elem_hi = elem_lo + 32;
    if (GUARD && elem_lo >= k) {
        return;
    }

    const float4 a_lo = fast_load_f4_guarded<GUARD>(act, k, elem_lo);
    const float4 a_hi = fast_load_f4_guarded<GUARD>(act, k, elem_hi);

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const unsigned char* __restrict__ data = row_ptrs[c] + byte_off;
        const uint4 hdr = fast_load_u4_safe(data);
        const unsigned int q4 = fast_load_u32_safe(data + 16 + lane * 4);
        const float d = fast_fp16_to_fp32((unsigned short)(hdr.x & 0xffffu));
        const float dmin = fast_fp16_to_fp32((unsigned short)(hdr.x >> 16));

        int sc_lo, m_lo, sc_hi, m_hi;
        fast_q4_k_scales_from_u4(hdr, quarter, &sc_lo, &m_lo, &sc_hi, &m_hi);

        const float d_sc_lo = d * (float)sc_lo;
        const float dmin_m_lo = __fmul_rn(dmin, (float)m_lo);
        const float d_sc_hi = d * (float)sc_hi;
        const float dmin_m_hi = __fmul_rn(dmin, (float)m_hi);

        const unsigned int b0 = (q4 >> 0) & 0xffu;
        const unsigned int b1 = (q4 >> 8) & 0xffu;
        const unsigned int b2 = (q4 >> 16) & 0xffu;
        const unsigned int b3 = (q4 >> 24) & 0xffu;

        acc[c] = accum4_m1<GUARD>(
            acc[c], k, elem_lo, a_lo,
            __fsub_rn(__fmul_rn(d_sc_lo, (float)(b0 & 15u)), dmin_m_lo),
            __fsub_rn(__fmul_rn(d_sc_lo, (float)(b1 & 15u)), dmin_m_lo),
            __fsub_rn(__fmul_rn(d_sc_lo, (float)(b2 & 15u)), dmin_m_lo),
            __fsub_rn(__fmul_rn(d_sc_lo, (float)(b3 & 15u)), dmin_m_lo));
        if (!GUARD || elem_hi < k) {
            acc[c] = accum4_m1<GUARD>(
                acc[c], k, elem_hi, a_hi,
                __fsub_rn(__fmul_rn(d_sc_hi, (float)(b0 >> 4)), dmin_m_hi),
                __fsub_rn(__fmul_rn(d_sc_hi, (float)(b1 >> 4)), dmin_m_hi),
                __fsub_rn(__fmul_rn(d_sc_hi, (float)(b2 >> 4)), dmin_m_hi),
                __fsub_rn(__fmul_rn(d_sc_hi, (float)(b3 >> 4)), dmin_m_hi));
        }
    }
}

template<int TILE_M, bool GUARD>
__device__ __forceinline__ void step_block_dot(
    const unsigned char* __restrict__ data,
    const float* __restrict__ act_base,
    unsigned long long k_u64,
    int k,
    int row_count,
    int block_base_elem,
    int lane,
    float acc[TILE_M])
{
    const int quarter = lane >> 3;
    const int word = lane & 7;
    const uint4 hdr = fast_load_u4_safe(data);
    const float d = fast_fp16_to_fp32((unsigned short)(hdr.x & 0xffffu));
    const float dmin = fast_fp16_to_fp32((unsigned short)(hdr.x >> 16));

    int sc_lo, m_lo, sc_hi, m_hi;
    fast_q4_k_scales_from_u4(hdr, quarter, &sc_lo, &m_lo, &sc_hi, &m_hi);

    const float d_sc_lo = d * (float)sc_lo;
    const float dmin_m_lo = __fmul_rn(dmin, (float)m_lo);
    const float d_sc_hi = d * (float)sc_hi;
    const float dmin_m_hi = __fmul_rn(dmin, (float)m_hi);

    const unsigned int q4 = fast_load_u32_safe(data + 16 + lane * 4);
    const unsigned int b0 = (q4 >> 0) & 0xffu;
    const unsigned int b1 = (q4 >> 8) & 0xffu;
    const unsigned int b2 = (q4 >> 16) & 0xffu;
    const unsigned int b3 = (q4 >> 24) & 0xffu;

    const int elem_lo = block_base_elem + quarter * 64 + word * 4;
    accum4<TILE_M, GUARD>(
        acc, act_base, k_u64, k, row_count, elem_lo,
        __fsub_rn(__fmul_rn(d_sc_lo, (float)(b0 & 15u)), dmin_m_lo),
        __fsub_rn(__fmul_rn(d_sc_lo, (float)(b1 & 15u)), dmin_m_lo),
        __fsub_rn(__fmul_rn(d_sc_lo, (float)(b2 & 15u)), dmin_m_lo),
        __fsub_rn(__fmul_rn(d_sc_lo, (float)(b3 & 15u)), dmin_m_lo));

    const int elem_hi = elem_lo + 32;
    accum4<TILE_M, GUARD>(
        acc, act_base, k_u64, k, row_count, elem_hi,
        __fsub_rn(__fmul_rn(d_sc_hi, (float)(b0 >> 4)), dmin_m_hi),
        __fsub_rn(__fmul_rn(d_sc_hi, (float)(b1 >> 4)), dmin_m_hi),
        __fsub_rn(__fmul_rn(d_sc_hi, (float)(b2 >> 4)), dmin_m_hi),
        __fsub_rn(__fmul_rn(d_sc_hi, (float)(b3 >> 4)), dmin_m_hi));
}

template<bool GUARD>
__device__ __forceinline__ void step_block_dequant(
    const unsigned char* __restrict__ data,
    float* __restrict__ out_row,
    int k,
    int block_base_elem,
    int lane)
{
    const int quarter = lane >> 3;
    const int word = lane & 7;
    const uint4 hdr = fast_load_u4_safe(data);
    const float d = fast_fp16_to_fp32((unsigned short)(hdr.x & 0xffffu));
    const float dmin = fast_fp16_to_fp32((unsigned short)(hdr.x >> 16));

    int sc_lo, m_lo, sc_hi, m_hi;
    fast_q4_k_scales_from_u4(hdr, quarter, &sc_lo, &m_lo, &sc_hi, &m_hi);

    const float d_sc_lo = d * (float)sc_lo;
    const float dmin_m_lo = __fmul_rn(dmin, (float)m_lo);
    const float d_sc_hi = d * (float)sc_hi;
    const float dmin_m_hi = __fmul_rn(dmin, (float)m_hi);

    const unsigned int q4 = fast_load_u32_safe(data + 16 + lane * 4);
    const unsigned int b0 = (q4 >> 0) & 0xffu;
    const unsigned int b1 = (q4 >> 8) & 0xffu;
    const unsigned int b2 = (q4 >> 16) & 0xffu;
    const unsigned int b3 = (q4 >> 24) & 0xffu;

    const int elem_lo = block_base_elem + quarter * 64 + word * 4;
    store4<GUARD>(
        out_row, k, elem_lo,
        __fsub_rn(__fmul_rn(d_sc_lo, (float)(b0 & 15u)), dmin_m_lo),
        __fsub_rn(__fmul_rn(d_sc_lo, (float)(b1 & 15u)), dmin_m_lo),
        __fsub_rn(__fmul_rn(d_sc_lo, (float)(b2 & 15u)), dmin_m_lo),
        __fsub_rn(__fmul_rn(d_sc_lo, (float)(b3 & 15u)), dmin_m_lo));
    store4<GUARD>(
        out_row, k, elem_lo + 32,
        __fsub_rn(__fmul_rn(d_sc_hi, (float)(b0 >> 4)), dmin_m_hi),
        __fsub_rn(__fmul_rn(d_sc_hi, (float)(b1 >> 4)), dmin_m_hi),
        __fsub_rn(__fmul_rn(d_sc_hi, (float)(b2 >> 4)), dmin_m_hi),
        __fsub_rn(__fmul_rn(d_sc_hi, (float)(b3 >> 4)), dmin_m_hi));
}

#elif FAST_FMT == FMT_Q6_K
#define FAST_QK 256
#define FAST_BLOCK_BYTES 210

template<int COLS, bool GUARD>
__device__ __forceinline__ void step_block_dot_m1(
    const unsigned char* const __restrict__ row_ptrs[COLS],
    unsigned long long byte_off,
    const float* __restrict__ act,
    int k,
    int block_base_elem,
    int lane,
    float acc[COLS])
{
    const int s_lane = lane >> 4;
    const int base0 = block_base_elem + lane;
    const int base1 = base0 + 128;
    const float a0 = fast_load_f1_guarded<GUARD>(act, k, base0 + 0);
    const float a1 = fast_load_f1_guarded<GUARD>(act, k, base0 + 32);
    const float a2 = fast_load_f1_guarded<GUARD>(act, k, base0 + 64);
    const float a3 = fast_load_f1_guarded<GUARD>(act, k, base0 + 96);
    const float a4 = fast_load_f1_guarded<GUARD>(act, k, base1 + 0);
    const float a5 = fast_load_f1_guarded<GUARD>(act, k, base1 + 32);
    const float a6 = fast_load_f1_guarded<GUARD>(act, k, base1 + 64);
    const float a7 = fast_load_f1_guarded<GUARD>(act, k, base1 + 96);

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const unsigned char* __restrict__ data = row_ptrs[c] + byte_off;
        const float d = fast_fp16_to_fp32(fast_load_u16_safe(data + 208));

        const unsigned char ql0_0 = data[lane];
        const unsigned char ql1_0 = data[32 + lane];
        const unsigned char qh_0 = data[128 + lane];
        const int s0 = 192 + s_lane;

        const int q0 = (int)((ql0_0 & 15u) | ((qh_0 & 3u) << 4)) - 32;
        const int q1 = (int)((ql1_0 & 15u) | (((qh_0 >> 2) & 3u) << 4)) - 32;
        const int q2 = (int)((ql0_0 >> 4) | (((qh_0 >> 4) & 3u) << 4)) - 32;
        const int q3 = (int)((ql1_0 >> 4) | (((qh_0 >> 6) & 3u) << 4)) - 32;

        float block_sum = 0.0f;
        if (!GUARD || base0 + 0 < k)  block_sum += a0 * (d * (float)((signed char)data[s0 + 0]) * (float)q0);
        if (!GUARD || base0 + 32 < k) block_sum += a1 * (d * (float)((signed char)data[s0 + 2]) * (float)q1);
        if (!GUARD || base0 + 64 < k) block_sum += a2 * (d * (float)((signed char)data[s0 + 4]) * (float)q2);
        if (!GUARD || base0 + 96 < k) block_sum += a3 * (d * (float)((signed char)data[s0 + 6]) * (float)q3);

        const unsigned char ql0_1 = data[64 + lane];
        const unsigned char ql1_1 = data[96 + lane];
        const unsigned char qh_1 = data[160 + lane];
        const int s1 = 200 + s_lane;

        const int q4 = (int)((ql0_1 & 15u) | ((qh_1 & 3u) << 4)) - 32;
        const int q5 = (int)((ql1_1 & 15u) | (((qh_1 >> 2) & 3u) << 4)) - 32;
        const int q6 = (int)((ql0_1 >> 4) | (((qh_1 >> 4) & 3u) << 4)) - 32;
        const int q7 = (int)((ql1_1 >> 4) | (((qh_1 >> 6) & 3u) << 4)) - 32;

        if (!GUARD || base1 + 0 < k)  block_sum += a4 * (d * (float)((signed char)data[s1 + 0]) * (float)q4);
        if (!GUARD || base1 + 32 < k) block_sum += a5 * (d * (float)((signed char)data[s1 + 2]) * (float)q5);
        if (!GUARD || base1 + 64 < k) block_sum += a6 * (d * (float)((signed char)data[s1 + 4]) * (float)q6);
        if (!GUARD || base1 + 96 < k) block_sum += a7 * (d * (float)((signed char)data[s1 + 6]) * (float)q7);
        acc[c] += block_sum;
    }
}

template<int TILE_M, bool GUARD>
__device__ __forceinline__ void step_block_dot(
    const unsigned char* __restrict__ data,
    const float* __restrict__ act_base,
    unsigned long long k_u64,
    int k,
    int row_count,
    int block_base_elem,
    int lane,
    float acc[TILE_M])
{
    const float d = fast_fp16_to_fp32(fast_load_u16_safe(data + 208));
    const int s_lane = lane >> 4;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const unsigned char ql0 = data[64 * half + lane];
        const unsigned char ql1 = data[64 * half + 32 + lane];
        const unsigned char qh = data[128 + 32 * half + lane];
        const int s_off = 192 + 8 * half + s_lane;
        const int base = block_base_elem + 128 * half + lane;

        const int q0 = (int)((ql0 & 15u) | ((qh & 3u) << 4)) - 32;
        const int q1 = (int)((ql1 & 15u) | (((qh >> 2) & 3u) << 4)) - 32;
        const int q2 = (int)((ql0 >> 4) | (((qh >> 4) & 3u) << 4)) - 32;
        const int q3 = (int)((ql1 >> 4) | (((qh >> 6) & 3u) << 4)) - 32;

        accum1<TILE_M, GUARD>(acc, act_base, k_u64, k, row_count, base + 0,  d * (float)((signed char)data[s_off + 0]) * (float)q0);
        accum1<TILE_M, GUARD>(acc, act_base, k_u64, k, row_count, base + 32, d * (float)((signed char)data[s_off + 2]) * (float)q1);
        accum1<TILE_M, GUARD>(acc, act_base, k_u64, k, row_count, base + 64, d * (float)((signed char)data[s_off + 4]) * (float)q2);
        accum1<TILE_M, GUARD>(acc, act_base, k_u64, k, row_count, base + 96, d * (float)((signed char)data[s_off + 6]) * (float)q3);
    }
}

template<bool GUARD>
__device__ __forceinline__ void step_block_dequant(
    const unsigned char* __restrict__ data,
    float* __restrict__ out_row,
    int k,
    int block_base_elem,
    int lane)
{
    const float d = fast_fp16_to_fp32(fast_load_u16_safe(data + 208));
    const int s_lane = lane >> 4;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const unsigned char ql0 = data[64 * half + lane];
        const unsigned char ql1 = data[64 * half + 32 + lane];
        const unsigned char qh = data[128 + 32 * half + lane];
        const int s_off = 192 + 8 * half + s_lane;
        const int base = block_base_elem + 128 * half + lane;

        const int q0 = (int)((ql0 & 15u) | ((qh & 3u) << 4)) - 32;
        const int q1 = (int)((ql1 & 15u) | (((qh >> 2) & 3u) << 4)) - 32;
        const int q2 = (int)((ql0 >> 4) | (((qh >> 4) & 3u) << 4)) - 32;
        const int q3 = (int)((ql1 >> 4) | (((qh >> 6) & 3u) << 4)) - 32;

        store1<GUARD>(out_row, k, base + 0,  d * (float)((signed char)data[s_off + 0]) * (float)q0);
        store1<GUARD>(out_row, k, base + 32, d * (float)((signed char)data[s_off + 2]) * (float)q1);
        store1<GUARD>(out_row, k, base + 64, d * (float)((signed char)data[s_off + 4]) * (float)q2);
        store1<GUARD>(out_row, k, base + 96, d * (float)((signed char)data[s_off + 6]) * (float)q3);
    }
}

#elif FAST_FMT == FMT_Q5_K
#define FAST_QK 256
#define FAST_BLOCK_BYTES 176

template<int COLS, bool GUARD>
__device__ __forceinline__ void step_block_dot_m1(
    const unsigned char* const __restrict__ row_ptrs[COLS],
    unsigned long long byte_off,
    const float* __restrict__ act,
    int k,
    int block_base_elem,
    int lane,
    float acc[COLS])
{
    const int quarter = lane >> 3;
    const int word = lane & 7;
    const int elem_lo = block_base_elem + quarter * 64 + word * 4;
    const int elem_hi = elem_lo + 32;
    if (GUARD && elem_lo >= k) {
        return;
    }

    const float4 a_lo = fast_load_f4_guarded<GUARD>(act, k, elem_lo);
    const float4 a_hi = fast_load_f4_guarded<GUARD>(act, k, elem_hi);
    const int bit_lo = 2 * quarter;
    const int bit_hi = bit_lo + 1;

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const unsigned char* __restrict__ data = row_ptrs[c] + byte_off;
        const uint4 hdr = fast_load_u4_safe(data);
        const unsigned int qh4 = fast_load_u32_safe(data + 16 + word * 4);
        const unsigned int qs4 = fast_load_u32_safe(data + 48 + lane * 4);
        const float d = fast_fp16_to_fp32((unsigned short)(hdr.x & 0xffffu));
        const float dmin = fast_fp16_to_fp32((unsigned short)(hdr.x >> 16));

        int sc_lo, m_lo, sc_hi, m_hi;
        fast_q4_k_scales_from_u4(hdr, quarter, &sc_lo, &m_lo, &sc_hi, &m_hi);

        const float d_sc_lo = d * (float)sc_lo;
        const float dmin_m_lo = __fmul_rn(dmin, (float)m_lo);
        const float d_sc_hi = d * (float)sc_hi;
        const float dmin_m_hi = __fmul_rn(dmin, (float)m_hi);

        const unsigned int b0 = (qs4 >> 0) & 0xffu;
        const unsigned int b1 = (qs4 >> 8) & 0xffu;
        const unsigned int b2 = (qs4 >> 16) & 0xffu;
        const unsigned int b3 = (qs4 >> 24) & 0xffu;

        const int q0_lo = (int)(b0 & 15u) + (int)(((qh4 >> (0  + bit_lo)) & 1u) << 4);
        const int q1_lo = (int)(b1 & 15u) + (int)(((qh4 >> (8  + bit_lo)) & 1u) << 4);
        const int q2_lo = (int)(b2 & 15u) + (int)(((qh4 >> (16 + bit_lo)) & 1u) << 4);
        const int q3_lo = (int)(b3 & 15u) + (int)(((qh4 >> (24 + bit_lo)) & 1u) << 4);

        const int q0_hi = (int)(b0 >> 4) + (int)(((qh4 >> (0  + bit_hi)) & 1u) << 4);
        const int q1_hi = (int)(b1 >> 4) + (int)(((qh4 >> (8  + bit_hi)) & 1u) << 4);
        const int q2_hi = (int)(b2 >> 4) + (int)(((qh4 >> (16 + bit_hi)) & 1u) << 4);
        const int q3_hi = (int)(b3 >> 4) + (int)(((qh4 >> (24 + bit_hi)) & 1u) << 4);

        acc[c] = accum4_m1<GUARD>(
            acc[c], k, elem_lo, a_lo,
            __fsub_rn(__fmul_rn(d_sc_lo, (float)q0_lo), dmin_m_lo),
            __fsub_rn(__fmul_rn(d_sc_lo, (float)q1_lo), dmin_m_lo),
            __fsub_rn(__fmul_rn(d_sc_lo, (float)q2_lo), dmin_m_lo),
            __fsub_rn(__fmul_rn(d_sc_lo, (float)q3_lo), dmin_m_lo));
        if (!GUARD || elem_hi < k) {
            acc[c] = accum4_m1<GUARD>(
                acc[c], k, elem_hi, a_hi,
                __fsub_rn(__fmul_rn(d_sc_hi, (float)q0_hi), dmin_m_hi),
                __fsub_rn(__fmul_rn(d_sc_hi, (float)q1_hi), dmin_m_hi),
                __fsub_rn(__fmul_rn(d_sc_hi, (float)q2_hi), dmin_m_hi),
                __fsub_rn(__fmul_rn(d_sc_hi, (float)q3_hi), dmin_m_hi));
        }
    }
}

template<int TILE_M, bool GUARD>
__device__ __forceinline__ void step_block_dot(
    const unsigned char* __restrict__ data,
    const float* __restrict__ act_base,
    unsigned long long k_u64,
    int k,
    int row_count,
    int block_base_elem,
    int lane,
    float acc[TILE_M])
{
    const int quarter = lane >> 3;
    const int word = lane & 7;
    const uint4 hdr = fast_load_u4_safe(data);
    const unsigned int qh4 = fast_load_u32_safe(data + 16 + word * 4);
    const unsigned int qs4 = fast_load_u32_safe(data + 48 + lane * 4);
    const float d = fast_fp16_to_fp32((unsigned short)(hdr.x & 0xffffu));
    const float dmin = fast_fp16_to_fp32((unsigned short)(hdr.x >> 16));

    int sc_lo, m_lo, sc_hi, m_hi;
    fast_q4_k_scales_from_u4(hdr, quarter, &sc_lo, &m_lo, &sc_hi, &m_hi);

    const float d_sc_lo = d * (float)sc_lo;
    const float dmin_m_lo = __fmul_rn(dmin, (float)m_lo);
    const float d_sc_hi = d * (float)sc_hi;
    const float dmin_m_hi = __fmul_rn(dmin, (float)m_hi);

    const int bit_lo = 2 * quarter;
    const int bit_hi = bit_lo + 1;
    const unsigned int b0 = (qs4 >> 0) & 0xffu;
    const unsigned int b1 = (qs4 >> 8) & 0xffu;
    const unsigned int b2 = (qs4 >> 16) & 0xffu;
    const unsigned int b3 = (qs4 >> 24) & 0xffu;

    const int elem_lo = block_base_elem + quarter * 64 + word * 4;
    accum4<TILE_M, GUARD>(
        acc, act_base, k_u64, k, row_count, elem_lo,
        __fsub_rn(__fmul_rn(d_sc_lo, (float)((int)(b0 & 15u) + (int)(((qh4 >> (0  + bit_lo)) & 1u) << 4))), dmin_m_lo),
        __fsub_rn(__fmul_rn(d_sc_lo, (float)((int)(b1 & 15u) + (int)(((qh4 >> (8  + bit_lo)) & 1u) << 4))), dmin_m_lo),
        __fsub_rn(__fmul_rn(d_sc_lo, (float)((int)(b2 & 15u) + (int)(((qh4 >> (16 + bit_lo)) & 1u) << 4))), dmin_m_lo),
        __fsub_rn(__fmul_rn(d_sc_lo, (float)((int)(b3 & 15u) + (int)(((qh4 >> (24 + bit_lo)) & 1u) << 4))), dmin_m_lo));
    accum4<TILE_M, GUARD>(
        acc, act_base, k_u64, k, row_count, elem_lo + 32,
        __fsub_rn(__fmul_rn(d_sc_hi, (float)((int)(b0 >> 4) + (int)(((qh4 >> (0  + bit_hi)) & 1u) << 4))), dmin_m_hi),
        __fsub_rn(__fmul_rn(d_sc_hi, (float)((int)(b1 >> 4) + (int)(((qh4 >> (8  + bit_hi)) & 1u) << 4))), dmin_m_hi),
        __fsub_rn(__fmul_rn(d_sc_hi, (float)((int)(b2 >> 4) + (int)(((qh4 >> (16 + bit_hi)) & 1u) << 4))), dmin_m_hi),
        __fsub_rn(__fmul_rn(d_sc_hi, (float)((int)(b3 >> 4) + (int)(((qh4 >> (24 + bit_hi)) & 1u) << 4))), dmin_m_hi));
}

template<bool GUARD>
__device__ __forceinline__ void step_block_dequant(
    const unsigned char* __restrict__ data,
    float* __restrict__ out_row,
    int k,
    int block_base_elem,
    int lane)
{
    const int quarter = lane >> 3;
    const int word = lane & 7;
    const uint4 hdr = fast_load_u4_safe(data);
    const unsigned int qh4 = fast_load_u32_safe(data + 16 + word * 4);
    const unsigned int qs4 = fast_load_u32_safe(data + 48 + lane * 4);
    const float d = fast_fp16_to_fp32((unsigned short)(hdr.x & 0xffffu));
    const float dmin = fast_fp16_to_fp32((unsigned short)(hdr.x >> 16));

    int sc_lo, m_lo, sc_hi, m_hi;
    fast_q4_k_scales_from_u4(hdr, quarter, &sc_lo, &m_lo, &sc_hi, &m_hi);

    const float d_sc_lo = d * (float)sc_lo;
    const float dmin_m_lo = __fmul_rn(dmin, (float)m_lo);
    const float d_sc_hi = d * (float)sc_hi;
    const float dmin_m_hi = __fmul_rn(dmin, (float)m_hi);

    const int bit_lo = 2 * quarter;
    const int bit_hi = bit_lo + 1;
    const unsigned int b0 = (qs4 >> 0) & 0xffu;
    const unsigned int b1 = (qs4 >> 8) & 0xffu;
    const unsigned int b2 = (qs4 >> 16) & 0xffu;
    const unsigned int b3 = (qs4 >> 24) & 0xffu;

    const int elem_lo = block_base_elem + quarter * 64 + word * 4;
    store4<GUARD>(
        out_row, k, elem_lo,
        __fsub_rn(__fmul_rn(d_sc_lo, (float)((int)(b0 & 15u) + (int)(((qh4 >> (0  + bit_lo)) & 1u) << 4))), dmin_m_lo),
        __fsub_rn(__fmul_rn(d_sc_lo, (float)((int)(b1 & 15u) + (int)(((qh4 >> (8  + bit_lo)) & 1u) << 4))), dmin_m_lo),
        __fsub_rn(__fmul_rn(d_sc_lo, (float)((int)(b2 & 15u) + (int)(((qh4 >> (16 + bit_lo)) & 1u) << 4))), dmin_m_lo),
        __fsub_rn(__fmul_rn(d_sc_lo, (float)((int)(b3 & 15u) + (int)(((qh4 >> (24 + bit_lo)) & 1u) << 4))), dmin_m_lo));
    store4<GUARD>(
        out_row, k, elem_lo + 32,
        __fsub_rn(__fmul_rn(d_sc_hi, (float)((int)(b0 >> 4) + (int)(((qh4 >> (0  + bit_hi)) & 1u) << 4))), dmin_m_hi),
        __fsub_rn(__fmul_rn(d_sc_hi, (float)((int)(b1 >> 4) + (int)(((qh4 >> (8  + bit_hi)) & 1u) << 4))), dmin_m_hi),
        __fsub_rn(__fmul_rn(d_sc_hi, (float)((int)(b2 >> 4) + (int)(((qh4 >> (16 + bit_hi)) & 1u) << 4))), dmin_m_hi),
        __fsub_rn(__fmul_rn(d_sc_hi, (float)((int)(b3 >> 4) + (int)(((qh4 >> (24 + bit_hi)) & 1u) << 4))), dmin_m_hi));
}

#elif FAST_FMT == FMT_Q3_K
#define FAST_QK 256
#define FAST_BLOCK_BYTES 110

template<int COLS, bool GUARD>
__device__ __forceinline__ void step_block_dot_m1(
    const unsigned char* const __restrict__ row_ptrs[COLS],
    unsigned long long byte_off,
    const float* __restrict__ act,
    int k,
    int block_base_elem,
    int lane,
    float acc[COLS])
{
    const int s_lane = lane >> 4;
    float a[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] = fast_load_f1_guarded<GUARD>(act, k, block_base_elem + i * 32 + lane);
    }

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const unsigned char* __restrict__ data = row_ptrs[c] + byte_off;
        const float d = fast_fp16_to_fp32(fast_load_u16_safe(data + 108));
        const unsigned char hm = data[lane];
        float block_sum = 0.0f;
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const unsigned char qbyte = data[32 + 32 * half + lane];
#pragma unroll
            for (int quarter = 0; quarter < 4; ++quarter) {
                const int elem = block_base_elem + 128 * half + 32 * quarter + lane;
                if (!GUARD || elem < k) {
                    const unsigned char low = (qbyte >> (2 * quarter)) & 3u;
                    const int high = hm & (1u << (4 * half + quarter));
                    const int quant = high ? (int)low : (int)low - 4;
                    const int sc = fast_q3_k_scale(data + 96, 8 * half + 2 * quarter + s_lane);
                    const float w = d * (float)sc * (float)quant;
                    block_sum += a[4 * half + quarter] * w;
                }
            }
        }
        acc[c] += block_sum;
    }
}

template<int TILE_M, bool GUARD>
__device__ __forceinline__ void step_block_dot(
    const unsigned char* __restrict__ data,
    const float* __restrict__ act_base,
    unsigned long long k_u64,
    int k,
    int row_count,
    int block_base_elem,
    int lane,
    float acc[TILE_M])
{
    const float d = fast_fp16_to_fp32(fast_load_u16_safe(data + 108));
    const unsigned char hm = data[lane];
    const int s_lane = lane >> 4;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const unsigned char qbyte = data[32 + 32 * half + lane];
#pragma unroll
        for (int quarter = 0; quarter < 4; ++quarter) {
            const unsigned char low = (qbyte >> (2 * quarter)) & 3u;
            const int high = hm & (1u << (4 * half + quarter));
            const int quant = high ? (int)low : (int)low - 4;
            const int sc = fast_q3_k_scale(data + 96, 8 * half + 2 * quarter + s_lane);
            const float w = d * (float)sc * (float)quant;
            accum1<TILE_M, GUARD>(
                acc, act_base, k_u64, k, row_count,
                block_base_elem + 128 * half + 32 * quarter + lane, w);
        }
    }
}

template<bool GUARD>
__device__ __forceinline__ void step_block_dequant(
    const unsigned char* __restrict__ data,
    float* __restrict__ out_row,
    int k,
    int block_base_elem,
    int lane)
{
    const float d = fast_fp16_to_fp32(fast_load_u16_safe(data + 108));
    const unsigned char hm = data[lane];
    const int s_lane = lane >> 4;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const unsigned char qbyte = data[32 + 32 * half + lane];
#pragma unroll
        for (int quarter = 0; quarter < 4; ++quarter) {
            const unsigned char low = (qbyte >> (2 * quarter)) & 3u;
            const int high = hm & (1u << (4 * half + quarter));
            const int quant = high ? (int)low : (int)low - 4;
            const int sc = fast_q3_k_scale(data + 96, 8 * half + 2 * quarter + s_lane);
            store1<GUARD>(
                out_row, k,
                block_base_elem + 128 * half + 32 * quarter + lane,
                d * (float)sc * (float)quant);
        }
    }
}

#elif FAST_FMT == FMT_Q2_K
#define FAST_QK 256
#define FAST_BLOCK_BYTES 84

template<int COLS, bool GUARD>
__device__ __forceinline__ void step_block_dot_m1(
    const unsigned char* const __restrict__ row_ptrs[COLS],
    unsigned long long byte_off,
    const float* __restrict__ act,
    int k,
    int block_base_elem,
    int lane,
    float acc[COLS])
{
    const int s_lane = lane >> 4;
    float a[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        a[i] = fast_load_f1_guarded<GUARD>(act, k, block_base_elem + i * 32 + lane);
    }

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const unsigned char* __restrict__ data = row_ptrs[c] + byte_off;
        const unsigned int dm = fast_load_u32_safe(data + 80);
        const float d = fast_fp16_to_fp32((unsigned short)(dm & 0xffffu));
        const float dmin = fast_fp16_to_fp32((unsigned short)(dm >> 16));
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const unsigned char qbyte = data[16 + 32 * half + lane];
#pragma unroll
            for (int quarter = 0; quarter < 4; ++quarter) {
                const int elem = block_base_elem + 128 * half + 32 * quarter + lane;
                if (!GUARD || elem < k) {
                    const unsigned char ps = data[8 * half + s_lane + 2 * quarter];
                    const unsigned char q = (qbyte >> (2 * quarter)) & 3u;
                    const float w = __fsub_rn(
                        __fmul_rn(d * (float)(ps & 15u), (float)q),
                        __fmul_rn(dmin, (float)(ps >> 4)));
                    acc[c] += a[4 * half + quarter] * w;
                }
            }
        }
    }
}

template<int TILE_M, bool GUARD>
__device__ __forceinline__ void step_block_dot(
    const unsigned char* __restrict__ data,
    const float* __restrict__ act_base,
    unsigned long long k_u64,
    int k,
    int row_count,
    int block_base_elem,
    int lane,
    float acc[TILE_M])
{
    const unsigned int dm = fast_load_u32_safe(data + 80);
    const float d = fast_fp16_to_fp32((unsigned short)(dm & 0xffffu));
    const float dmin = fast_fp16_to_fp32((unsigned short)(dm >> 16));
    const int s_lane = lane >> 4;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const unsigned char qbyte = data[16 + 32 * half + lane];
#pragma unroll
        for (int quarter = 0; quarter < 4; ++quarter) {
            const unsigned char ps = data[8 * half + s_lane + 2 * quarter];
            const unsigned char q = (qbyte >> (2 * quarter)) & 3u;
            const float w = __fsub_rn(
                __fmul_rn(d * (float)(ps & 15u), (float)q),
                __fmul_rn(dmin, (float)(ps >> 4)));
            accum1<TILE_M, GUARD>(
                acc, act_base, k_u64, k, row_count,
                block_base_elem + 128 * half + 32 * quarter + lane, w);
        }
    }
}

template<bool GUARD>
__device__ __forceinline__ void step_block_dequant(
    const unsigned char* __restrict__ data,
    float* __restrict__ out_row,
    int k,
    int block_base_elem,
    int lane)
{
    const unsigned int dm = fast_load_u32_safe(data + 80);
    const float d = fast_fp16_to_fp32((unsigned short)(dm & 0xffffu));
    const float dmin = fast_fp16_to_fp32((unsigned short)(dm >> 16));
    const int s_lane = lane >> 4;

#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const unsigned char qbyte = data[16 + 32 * half + lane];
#pragma unroll
        for (int quarter = 0; quarter < 4; ++quarter) {
            const unsigned char ps = data[8 * half + s_lane + 2 * quarter];
            const unsigned char q = (qbyte >> (2 * quarter)) & 3u;
            const float w = __fsub_rn(
                __fmul_rn(d * (float)(ps & 15u), (float)q),
                __fmul_rn(dmin, (float)(ps >> 4)));
            store1<GUARD>(
                out_row, k,
                block_base_elem + 128 * half + 32 * quarter + lane, w);
        }
    }
}

#elif FAST_FMT == FMT_IQ4_XS
#define FAST_QK 256
#define FAST_BLOCK_BYTES 136

template<int COLS, bool GUARD>
__device__ __forceinline__ void step_block_dot_m1(
    const unsigned char* const __restrict__ row_ptrs[COLS],
    unsigned long long byte_off,
    const float* __restrict__ act,
    int k,
    int block_base_elem,
    int lane,
    float acc[COLS])
{
    const int subblock = lane >> 2;
    const int word = lane & 3;
    const int elem_lo = block_base_elem + subblock * 32 + word * 4;
    if (GUARD && elem_lo >= k) {
        return;
    }

    const float4 a_lo = fast_load_f4_guarded<GUARD>(act, k, elem_lo);
    const float4 a_hi = fast_load_f4_guarded<GUARD>(act, k, elem_lo + 16);

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const unsigned char* __restrict__ data = row_ptrs[c] + byte_off;
        const uint2 hdr = fast_load_u2_safe(data);
        const unsigned int q4 = fast_load_u32_safe(data + 8 + lane * 4);
        const float scale = fast_fp16_to_fp32((unsigned short)(hdr.x & 0xffffu));
        const unsigned int scales_h = hdr.x >> 16;
        const unsigned int low = (hdr.y >> (subblock * 4)) & 0x0fu;
        const unsigned int high = (scales_h >> (subblock * 2)) & 0x03u;
        const float subscale = scale * (float)((int)(low | (high << 4)) - 32);

        const unsigned int b0 = (q4 >> 0) & 0xffu;
        const unsigned int b1 = (q4 >> 8) & 0xffu;
        const unsigned int b2 = (q4 >> 16) & 0xffu;
        const unsigned int b3 = (q4 >> 24) & 0xffu;

        acc[c] = accum4_m1<GUARD>(
            acc[c], k, elem_lo, a_lo,
            subscale * (float)fast_iq4_nl_lookup(b0 & 15u),
            subscale * (float)fast_iq4_nl_lookup(b1 & 15u),
            subscale * (float)fast_iq4_nl_lookup(b2 & 15u),
            subscale * (float)fast_iq4_nl_lookup(b3 & 15u));
        if (!GUARD || elem_lo + 16 < k) {
            acc[c] = accum4_m1<GUARD>(
                acc[c], k, elem_lo + 16, a_hi,
                subscale * (float)fast_iq4_nl_lookup(b0 >> 4),
                subscale * (float)fast_iq4_nl_lookup(b1 >> 4),
                subscale * (float)fast_iq4_nl_lookup(b2 >> 4),
                subscale * (float)fast_iq4_nl_lookup(b3 >> 4));
        }
    }
}

template<int TILE_M, bool GUARD>
__device__ __forceinline__ void step_block_dot(
    const unsigned char* __restrict__ data,
    const float* __restrict__ act_base,
    unsigned long long k_u64,
    int k,
    int row_count,
    int block_base_elem,
    int lane,
    float acc[TILE_M])
{
    const int subblock = lane >> 2;
    const int word = lane & 3;
    const uint2 hdr = fast_load_u2_safe(data);
    const float scale = fast_fp16_to_fp32((unsigned short)(hdr.x & 0xffffu));
    const unsigned int scales_h = hdr.x >> 16;
    const unsigned int low = (hdr.y >> (subblock * 4)) & 0x0fu;
    const unsigned int high = (scales_h >> (subblock * 2)) & 0x03u;
    const float subscale = scale * (float)((int)(low | (high << 4)) - 32);

    const unsigned int q4 = fast_load_u32_safe(data + 8 + lane * 4);
    const unsigned int b0 = (q4 >> 0) & 0xffu;
    const unsigned int b1 = (q4 >> 8) & 0xffu;
    const unsigned int b2 = (q4 >> 16) & 0xffu;
    const unsigned int b3 = (q4 >> 24) & 0xffu;

    const int elem_lo = block_base_elem + subblock * 32 + word * 4;
    accum4<TILE_M, GUARD>(
        acc, act_base, k_u64, k, row_count, elem_lo,
        subscale * (float)fast_iq4_nl_lookup(b0 & 15u),
        subscale * (float)fast_iq4_nl_lookup(b1 & 15u),
        subscale * (float)fast_iq4_nl_lookup(b2 & 15u),
        subscale * (float)fast_iq4_nl_lookup(b3 & 15u));
    accum4<TILE_M, GUARD>(
        acc, act_base, k_u64, k, row_count, elem_lo + 16,
        subscale * (float)fast_iq4_nl_lookup(b0 >> 4),
        subscale * (float)fast_iq4_nl_lookup(b1 >> 4),
        subscale * (float)fast_iq4_nl_lookup(b2 >> 4),
        subscale * (float)fast_iq4_nl_lookup(b3 >> 4));
}

template<bool GUARD>
__device__ __forceinline__ void step_block_dequant(
    const unsigned char* __restrict__ data,
    float* __restrict__ out_row,
    int k,
    int block_base_elem,
    int lane)
{
    const int subblock = lane >> 2;
    const int word = lane & 3;
    const uint2 hdr = fast_load_u2_safe(data);
    const float scale = fast_fp16_to_fp32((unsigned short)(hdr.x & 0xffffu));
    const unsigned int scales_h = hdr.x >> 16;
    const unsigned int low = (hdr.y >> (subblock * 4)) & 0x0fu;
    const unsigned int high = (scales_h >> (subblock * 2)) & 0x03u;
    const float subscale = scale * (float)((int)(low | (high << 4)) - 32);

    const unsigned int q4 = fast_load_u32_safe(data + 8 + lane * 4);
    const unsigned int b0 = (q4 >> 0) & 0xffu;
    const unsigned int b1 = (q4 >> 8) & 0xffu;
    const unsigned int b2 = (q4 >> 16) & 0xffu;
    const unsigned int b3 = (q4 >> 24) & 0xffu;

    const int elem_lo = block_base_elem + subblock * 32 + word * 4;
    store4<GUARD>(
        out_row, k, elem_lo,
        subscale * (float)fast_iq4_nl_lookup(b0 & 15u),
        subscale * (float)fast_iq4_nl_lookup(b1 & 15u),
        subscale * (float)fast_iq4_nl_lookup(b2 & 15u),
        subscale * (float)fast_iq4_nl_lookup(b3 & 15u));
    store4<GUARD>(
        out_row, k, elem_lo + 16,
        subscale * (float)fast_iq4_nl_lookup(b0 >> 4),
        subscale * (float)fast_iq4_nl_lookup(b1 >> 4),
        subscale * (float)fast_iq4_nl_lookup(b2 >> 4),
        subscale * (float)fast_iq4_nl_lookup(b3 >> 4));
}

#elif FAST_FMT == FMT_Q8_0
#define FAST_QK 32
#define FAST_BLOCK_BYTES 34
#define FAST_M1_BLOCKS_PER_WARP 2

// 16 lanes/block -> 2 blocks/warp, 2 int8 weights (single aligned u16 load) + 2 FP32 activations per lane.
template<int COLS, bool GUARD>
__device__ __forceinline__ void step_block_dot_m1_vec(
    const unsigned char* const __restrict__ row_ptrs[COLS],
    unsigned long long byte_off,
    const float* __restrict__ act,
    int k,
    int block_base_elem,
    int sub,
    float acc[COLS])
{
    const int elem_base = block_base_elem + sub * 2;
    if (GUARD && elem_base >= k) {
        return;
    }
    float a0, a1;
    const bool has_second = !GUARD || elem_base + 1 < k;
    if (has_second) {
        const float* ap = act + elem_base;
        if ((((unsigned long long)ap) & 7ull) == 0ull) {
            const float2 a2 = *reinterpret_cast<const float2*>(ap);
            a0 = a2.x;
            a1 = a2.y;
        } else {
            a0 = ap[0];
            a1 = ap[1];
        }
    } else {
        a0 = act[elem_base];
        a1 = 0.0f;
    }

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const unsigned char* __restrict__ data = row_ptrs[c] + byte_off;
        const float d = fast_fp16_to_fp32(fast_load_u16_safe(data));
        const unsigned short q2 = fast_load_u16_safe(data + 2 + sub * 2);
        float block_sum = a0 * (d * (float)(signed char)(q2 & 0xffu));
        if (has_second) {
            block_sum += a1 * (d * (float)(signed char)(q2 >> 8));
        }
        acc[c] += block_sum;
    }
}

template<int TILE_M, bool GUARD>
__device__ __forceinline__ void step_block_dot(
    const unsigned char* __restrict__ data,
    const float* __restrict__ act_base,
    unsigned long long k_u64,
    int k,
    int row_count,
    int block_base_elem,
    int lane,
    float acc[TILE_M])
{
    const float d = fast_fp16_to_fp32(fast_load_u16_safe(data));
    const float w = d * (float)((signed char)data[2 + lane]);
    accum1<TILE_M, GUARD>(acc, act_base, k_u64, k, row_count, block_base_elem + lane, w);
}

template<bool GUARD>
__device__ __forceinline__ void step_block_dequant(
    const unsigned char* __restrict__ data,
    float* __restrict__ out_row,
    int k,
    int block_base_elem,
    int lane)
{
    const float d = fast_fp16_to_fp32(fast_load_u16_safe(data));
    store1<GUARD>(out_row, k, block_base_elem + lane, d * (float)((signed char)data[2 + lane]));
}

#else
// 32-element 4/5-bit formats: 2 blocks/warp for generic M>1 & dequant,
// and 8 blocks/warp (4 lanes/block, float4 activations) for M==1 decode.
#define FAST_QK 32
#define FAST_TWO_BLOCKS_PER_WARP 1
#define FAST_M1_BLOCKS_PER_WARP 8
#if FAST_FMT == FMT_Q4_0
#define FAST_BLOCK_BYTES 18
#elif FAST_FMT == FMT_Q4_1
#define FAST_BLOCK_BYTES 20
#elif FAST_FMT == FMT_Q5_0
#define FAST_BLOCK_BYTES 22
#elif FAST_FMT == FMT_Q5_1
#define FAST_BLOCK_BYTES 24
#elif FAST_FMT == FMT_IQ4_NL
#define FAST_BLOCK_BYTES 18
#elif FAST_FMT == FMT_MXFP4 || FAST_FMT == FMT_ONNX_MXFP4
#define FAST_BLOCK_BYTES 17
#endif

// 4 lanes/block -> 8 blocks/warp, 4 quant bytes (8 weights) + 2 float4 activations per lane.
template<int COLS, bool GUARD>
__device__ __forceinline__ void step_block_dot_m1_vec(
    const unsigned char* const __restrict__ row_ptrs[COLS],
    unsigned long long byte_off,
    const float* __restrict__ act,
    int k,
    int block_base_elem,
    int sub,
    float acc[COLS])
{
    const int s0 = sub * 4;
    const int elem_lo = block_base_elem + s0;
    const int elem_hi = elem_lo + 16;
    if (GUARD && elem_lo >= k) {
        return;
    }
    const float4 a_lo = fast_load_f4_guarded<GUARD>(act, k, elem_lo);
    const float4 a_hi = fast_load_f4_guarded<GUARD>(act, k, elem_hi);

#pragma unroll
    for (int c = 0; c < COLS; ++c) {
        const unsigned char* __restrict__ data = row_ptrs[c] + byte_off;
#if FAST_FMT == FMT_Q4_0
        const float d = fast_fp16_to_fp32(fast_load_u16_safe(data));
        const unsigned int q4 = fast_load_u32_even_safe(data + 2 + s0);
        const unsigned int b0 = (q4 >> 0) & 0xffu;
        const unsigned int b1 = (q4 >> 8) & 0xffu;
        const unsigned int b2 = (q4 >> 16) & 0xffu;
        const unsigned int b3 = (q4 >> 24) & 0xffu;
        acc[c] = accum4_m1<GUARD>(
            acc[c], k, elem_lo, a_lo,
            d * (float)((int)(b0 & 15u) - 8),
            d * (float)((int)(b1 & 15u) - 8),
            d * (float)((int)(b2 & 15u) - 8),
            d * (float)((int)(b3 & 15u) - 8));
        if (!GUARD || elem_hi < k) {
            acc[c] = accum4_m1<GUARD>(
                acc[c], k, elem_hi, a_hi,
                d * (float)((int)(b0 >> 4) - 8),
                d * (float)((int)(b1 >> 4) - 8),
                d * (float)((int)(b2 >> 4) - 8),
                d * (float)((int)(b3 >> 4) - 8));
        }
#elif FAST_FMT == FMT_Q4_1
        const unsigned int dm = fast_load_u32_safe(data);
        const float d = fast_fp16_to_fp32((unsigned short)(dm & 0xffffu));
        const float m = fast_fp16_to_fp32((unsigned short)(dm >> 16));
        const unsigned int q4 = fast_load_u32_safe(data + 4 + s0);
        const unsigned int b0 = (q4 >> 0) & 0xffu;
        const unsigned int b1 = (q4 >> 8) & 0xffu;
        const unsigned int b2 = (q4 >> 16) & 0xffu;
        const unsigned int b3 = (q4 >> 24) & 0xffu;
        acc[c] = accum4_m1<GUARD>(
            acc[c], k, elem_lo, a_lo,
            __fadd_rn(__fmul_rn(d, (float)(b0 & 15u)), m),
            __fadd_rn(__fmul_rn(d, (float)(b1 & 15u)), m),
            __fadd_rn(__fmul_rn(d, (float)(b2 & 15u)), m),
            __fadd_rn(__fmul_rn(d, (float)(b3 & 15u)), m));
        if (!GUARD || elem_hi < k) {
            acc[c] = accum4_m1<GUARD>(
                acc[c], k, elem_hi, a_hi,
                __fadd_rn(__fmul_rn(d, (float)(b0 >> 4)), m),
                __fadd_rn(__fmul_rn(d, (float)(b1 >> 4)), m),
                __fadd_rn(__fmul_rn(d, (float)(b2 >> 4)), m),
                __fadd_rn(__fmul_rn(d, (float)(b3 >> 4)), m));
        }
#elif FAST_FMT == FMT_Q5_0
        const float d = fast_fp16_to_fp32(fast_load_u16_safe(data));
        const unsigned int qh = fast_load_u32_even_safe(data + 2);
        const unsigned int q4 = fast_load_u32_even_safe(data + 6 + s0);
        const unsigned int qh_lo = qh >> s0;
        const unsigned int qh_hi = qh >> (s0 + 16);
        const unsigned int b0 = (q4 >> 0) & 0xffu;
        const unsigned int b1 = (q4 >> 8) & 0xffu;
        const unsigned int b2 = (q4 >> 16) & 0xffu;
        const unsigned int b3 = (q4 >> 24) & 0xffu;
        acc[c] = accum4_m1<GUARD>(
            acc[c], k, elem_lo, a_lo,
            d * (float)((int)((b0 & 15u) | (((qh_lo >> 0) & 1u) << 4)) - 16),
            d * (float)((int)((b1 & 15u) | (((qh_lo >> 1) & 1u) << 4)) - 16),
            d * (float)((int)((b2 & 15u) | (((qh_lo >> 2) & 1u) << 4)) - 16),
            d * (float)((int)((b3 & 15u) | (((qh_lo >> 3) & 1u) << 4)) - 16));
        if (!GUARD || elem_hi < k) {
            acc[c] = accum4_m1<GUARD>(
                acc[c], k, elem_hi, a_hi,
                d * (float)((int)((b0 >> 4) | (((qh_hi >> 0) & 1u) << 4)) - 16),
                d * (float)((int)((b1 >> 4) | (((qh_hi >> 1) & 1u) << 4)) - 16),
                d * (float)((int)((b2 >> 4) | (((qh_hi >> 2) & 1u) << 4)) - 16),
                d * (float)((int)((b3 >> 4) | (((qh_hi >> 3) & 1u) << 4)) - 16));
        }
#elif FAST_FMT == FMT_Q5_1
        const uint2 hdr = fast_load_u2_safe(data);
        const float d = fast_fp16_to_fp32((unsigned short)(hdr.x & 0xffffu));
        const float m = fast_fp16_to_fp32((unsigned short)(hdr.x >> 16));
        const unsigned int qh = hdr.y;
        const unsigned int q4 = fast_load_u32_safe(data + 8 + s0);
        const unsigned int qh_lo = qh >> s0;
        const unsigned int qh_hi = qh >> (s0 + 16);
        const unsigned int b0 = (q4 >> 0) & 0xffu;
        const unsigned int b1 = (q4 >> 8) & 0xffu;
        const unsigned int b2 = (q4 >> 16) & 0xffu;
        const unsigned int b3 = (q4 >> 24) & 0xffu;
        acc[c] = accum4_m1<GUARD>(
            acc[c], k, elem_lo, a_lo,
            __fadd_rn(__fmul_rn(d, (float)((b0 & 15u) | (((qh_lo >> 0) & 1u) << 4))), m),
            __fadd_rn(__fmul_rn(d, (float)((b1 & 15u) | (((qh_lo >> 1) & 1u) << 4))), m),
            __fadd_rn(__fmul_rn(d, (float)((b2 & 15u) | (((qh_lo >> 2) & 1u) << 4))), m),
            __fadd_rn(__fmul_rn(d, (float)((b3 & 15u) | (((qh_lo >> 3) & 1u) << 4))), m));
        if (!GUARD || elem_hi < k) {
            acc[c] = accum4_m1<GUARD>(
                acc[c], k, elem_hi, a_hi,
                __fadd_rn(__fmul_rn(d, (float)((b0 >> 4) | (((qh_hi >> 0) & 1u) << 4))), m),
                __fadd_rn(__fmul_rn(d, (float)((b1 >> 4) | (((qh_hi >> 1) & 1u) << 4))), m),
                __fadd_rn(__fmul_rn(d, (float)((b2 >> 4) | (((qh_hi >> 2) & 1u) << 4))), m),
                __fadd_rn(__fmul_rn(d, (float)((b3 >> 4) | (((qh_hi >> 3) & 1u) << 4))), m));
        }
#elif FAST_FMT == FMT_IQ4_NL
        const float d = fast_fp16_to_fp32(fast_load_u16_safe(data));
        const unsigned int q4 = fast_load_u32_even_safe(data + 2 + s0);
        const unsigned int b0 = (q4 >> 0) & 0xffu;
        const unsigned int b1 = (q4 >> 8) & 0xffu;
        const unsigned int b2 = (q4 >> 16) & 0xffu;
        const unsigned int b3 = (q4 >> 24) & 0xffu;
        acc[c] = accum4_m1<GUARD>(
            acc[c], k, elem_lo, a_lo,
            d * (float)fast_iq4_nl_lookup(b0 & 15u),
            d * (float)fast_iq4_nl_lookup(b1 & 15u),
            d * (float)fast_iq4_nl_lookup(b2 & 15u),
            d * (float)fast_iq4_nl_lookup(b3 & 15u));
        if (!GUARD || elem_hi < k) {
            acc[c] = accum4_m1<GUARD>(
                acc[c], k, elem_hi, a_hi,
                d * (float)fast_iq4_nl_lookup(b0 >> 4),
                d * (float)fast_iq4_nl_lookup(b1 >> 4),
                d * (float)fast_iq4_nl_lookup(b2 >> 4),
                d * (float)fast_iq4_nl_lookup(b3 >> 4));
        }
#elif FAST_FMT == FMT_MXFP4 || FAST_FMT == FMT_ONNX_MXFP4
#if FAST_FMT == FMT_MXFP4
        const float d = fast_e8m0_half_scale(data[0]);
#else
        const float d = fast_onnx_e8m0_half_scale(data[0]);
#endif
        const unsigned int q4 = fast_load_u32_le(data + 1 + s0);
        const unsigned int b0 = (q4 >> 0) & 0xffu;
        const unsigned int b1 = (q4 >> 8) & 0xffu;
        const unsigned int b2 = (q4 >> 16) & 0xffu;
        const unsigned int b3 = (q4 >> 24) & 0xffu;
        acc[c] = accum4_m1<GUARD>(
            acc[c], k, elem_lo, a_lo,
            d * (float)fast_e2m1_doubled_lookup(b0 & 15u),
            d * (float)fast_e2m1_doubled_lookup(b1 & 15u),
            d * (float)fast_e2m1_doubled_lookup(b2 & 15u),
            d * (float)fast_e2m1_doubled_lookup(b3 & 15u));
        if (!GUARD || elem_hi < k) {
            acc[c] = accum4_m1<GUARD>(
                acc[c], k, elem_hi, a_hi,
                d * (float)fast_e2m1_doubled_lookup(b0 >> 4),
                d * (float)fast_e2m1_doubled_lookup(b1 >> 4),
                d * (float)fast_e2m1_doubled_lookup(b2 >> 4),
                d * (float)fast_e2m1_doubled_lookup(b3 >> 4));
        }
#endif
    }
}

__device__ __forceinline__ void decode_halfwarp_pair(
    const unsigned char* __restrict__ data, int sub, float* w_lo, float* w_hi)
{
#if FAST_FMT == FMT_Q4_0
    const float d = fast_fp16_to_fp32(fast_load_u16_le(data));
    const unsigned char q = data[2 + sub];
    *w_lo = d * (float)((int)(q & 15u) - 8);
    *w_hi = d * (float)((int)(q >> 4) - 8);
#elif FAST_FMT == FMT_Q4_1
    const float d = fast_fp16_to_fp32(fast_load_u16_le(data));
    const float m = fast_fp16_to_fp32(fast_load_u16_le(data + 2));
    const unsigned char q = data[4 + sub];
    *w_lo = __fadd_rn(__fmul_rn(d, (float)(q & 15u)), m);
    *w_hi = __fadd_rn(__fmul_rn(d, (float)(q >> 4)), m);
#elif FAST_FMT == FMT_Q5_0
    const float d = fast_fp16_to_fp32(fast_load_u16_le(data));
    const unsigned int qh = fast_load_u32_le(data + 2);
    const unsigned char q = data[6 + sub];
    const int lo = (int)(q & 15u) + (int)(((qh >> sub) & 1u) << 4) - 16;
    const int hi = (int)(q >> 4) + (int)(((qh >> (sub + 16)) & 1u) << 4) - 16;
    *w_lo = d * (float)lo;
    *w_hi = d * (float)hi;
#elif FAST_FMT == FMT_Q5_1
    const float d = fast_fp16_to_fp32(fast_load_u16_le(data));
    const float m = fast_fp16_to_fp32(fast_load_u16_le(data + 2));
    const unsigned int qh = fast_load_u32_le(data + 4);
    const unsigned char q = data[8 + sub];
    const int lo = (int)(q & 15u) + (int)(((qh >> sub) & 1u) << 4);
    const int hi = (int)(q >> 4) + (int)(((qh >> (sub + 16)) & 1u) << 4);
    *w_lo = __fadd_rn(__fmul_rn(d, (float)lo), m);
    *w_hi = __fadd_rn(__fmul_rn(d, (float)hi), m);
#elif FAST_FMT == FMT_IQ4_NL
    const float d = fast_fp16_to_fp32(fast_load_u16_le(data));
    const unsigned char q = data[2 + sub];
    *w_lo = d * (float)fast_iq4_nl_lookup(q & 15u);
    *w_hi = d * (float)fast_iq4_nl_lookup(q >> 4);
#elif FAST_FMT == FMT_MXFP4
    const float d = fast_e8m0_half_scale(data[0]);
    const unsigned char q = data[1 + sub];
    *w_lo = (float)fast_e2m1_doubled_lookup(q & 15u) * d;
    *w_hi = (float)fast_e2m1_doubled_lookup(q >> 4) * d;
#elif FAST_FMT == FMT_ONNX_MXFP4
    const float d = fast_onnx_e8m0_half_scale(data[0]);
    const unsigned char q = data[1 + sub];
    *w_lo = d * (float)fast_e2m1_doubled_lookup(q & 15u);
    *w_hi = d * (float)fast_e2m1_doubled_lookup(q >> 4);
#endif
}

template<int TILE_M, bool GUARD>
__device__ __forceinline__ void step_halfwarp_dot(
    const unsigned char* __restrict__ data,
    const float* __restrict__ act_base,
    unsigned long long k_u64,
    int k,
    int row_count,
    int block_base_elem,
    int sub,
    float acc[TILE_M])
{
    float w_lo, w_hi;
    decode_halfwarp_pair(data, sub, &w_lo, &w_hi);
    accum1<TILE_M, GUARD>(acc, act_base, k_u64, k, row_count, block_base_elem + sub, w_lo);
    accum1<TILE_M, GUARD>(acc, act_base, k_u64, k, row_count, block_base_elem + 16 + sub, w_hi);
}

template<bool GUARD>
__device__ __forceinline__ void step_halfwarp_dequant(
    const unsigned char* __restrict__ data,
    float* __restrict__ out_row,
    int k,
    int block_base_elem,
    int sub)
{
    float w_lo, w_hi;
    decode_halfwarp_pair(data, sub, &w_lo, &w_hi);
    store1<GUARD>(out_row, k, block_base_elem + sub, w_lo);
    store1<GUARD>(out_row, k, block_base_elem + 16 + sub, w_hi);
}
#endif

// ============================================================================
// Entry point 1: Coalesced warp-per-column (or multi-warp-per-column) decode
// & small-batch matmul. Supports M >= 1 via gridDim.y tiling over TILE_M.
// ============================================================================

template<bool SEALED>
__device__ __forceinline__ float packed_bias_result(float dot, float bias, int order) {
    if (!SEALED) return dot + bias;
    // The unbiased CUDA projection stores dot + +0 before standard Add.
    const float projected = __fadd_rn(dot, 0.0f);
    return order == 2 ? bias + projected : projected + bias;
}

template<int TILE_M, int WARPS_PER_COL, int COLS_PER_CTA, bool SEALED = false>
__device__ __forceinline__ void block_quantized_matmul_fast_impl(
    const float* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const float* __restrict__ bias,
    float* __restrict__ output,
    const unsigned long long m,
    const int k,
    const int n,
    const int blocks,
    const int bias_order = 0)
{
    const int lane = (int)(threadIdx.x & 31u);
    const int warp_in_cta = (int)(threadIdx.x >> 5);

    const int col = (WARPS_PER_COL == 1)
        ? ((int)blockIdx.x * COLS_PER_CTA + warp_in_cta)
        : (int)blockIdx.x;
    const int warp_rank = (WARPS_PER_COL == 1) ? 0 : warp_in_cta;
    if (col >= n) {
        return;
    }

    const unsigned long long k_u64 = (unsigned long long)k;
    const unsigned char* __restrict__ row_packed =
        packed + ((unsigned long long)col * (unsigned long long)blocks) * (unsigned long long)FAST_BLOCK_BYTES;
    const int full_blocks = k / FAST_QK;
    const bool has_tail = (full_blocks * FAST_QK) < k;
    const unsigned long long row_stride = (unsigned long long)gridDim.y * (unsigned long long)TILE_M;

    __shared__ float smem[(WARPS_PER_COL > 1 ? WARPS_PER_COL : 1)][TILE_M];

    for (unsigned long long row_base = (unsigned long long)blockIdx.y * (unsigned long long)TILE_M;
         row_base < m;
         row_base += row_stride) {
        const unsigned long long rem_rows = m - row_base;
        const int row_count = rem_rows < (unsigned long long)TILE_M ? (int)rem_rows : TILE_M;
        const float* __restrict__ act_base = activation + row_base * k_u64;

        float acc[TILE_M];
#pragma unroll
        for (int r = 0; r < TILE_M; ++r) {
            acc[r] = 0.0f;
        }

#ifdef FAST_TWO_BLOCKS_PER_WARP
        const int blk_in_warp = lane >> 4;
        const int sub = lane & 15;
        for (int b_base = warp_rank * 2; b_base < full_blocks; b_base += WARPS_PER_COL * 2) {
            const int b = b_base + blk_in_warp;
            if (b < full_blocks) {
                step_halfwarp_dot<TILE_M, false>(
                    row_packed + (unsigned long long)b * (unsigned long long)FAST_BLOCK_BYTES,
                    act_base, k_u64, k, row_count, b * FAST_QK, sub, acc);
            }
        }
        if (has_tail && warp_rank == 0 && lane < 16) {
            step_halfwarp_dot<TILE_M, true>(
                row_packed + (unsigned long long)full_blocks * (unsigned long long)FAST_BLOCK_BYTES,
                act_base, k_u64, k, row_count, full_blocks * FAST_QK, sub, acc);
        }
#else
        for (int b = warp_rank; b < full_blocks; b += WARPS_PER_COL) {
            step_block_dot<TILE_M, false>(
                row_packed + (unsigned long long)b * (unsigned long long)FAST_BLOCK_BYTES,
                act_base, k_u64, k, row_count, b * FAST_QK, lane, acc);
        }
        if (has_tail && warp_rank == 0) {
            step_block_dot<TILE_M, true>(
                row_packed + (unsigned long long)full_blocks * (unsigned long long)FAST_BLOCK_BYTES,
                act_base, k_u64, k, row_count, full_blocks * FAST_QK, lane, acc);
        }
#endif

        if (WARPS_PER_COL == 1) {
            const float bval = bias ? bias[col] : 0.0f;
#pragma unroll
            for (int r = 0; r < TILE_M; ++r) {
                const float sum = fast_warp_sum(acc[r]);
                if (lane == 0 && r < row_count) {
                    output[(row_base + (unsigned long long)r) * (unsigned long long)n + (unsigned long long)col] =
                        packed_bias_result<SEALED>(sum, bval, bias_order);
                }
            }
        } else {
#pragma unroll
            for (int r = 0; r < TILE_M; ++r) {
                const float sum = fast_warp_sum(acc[r]);
                if (lane == 0) {
                    smem[warp_rank][r] = sum;
                }
            }
            __syncthreads();
            if (warp_rank == 0 && lane == 0) {
                const float bval = bias ? bias[col] : 0.0f;
#pragma unroll
                for (int r = 0; r < TILE_M; ++r) {
                    if (r < row_count) {
                        float total = 0.0f;
#pragma unroll
                        for (int w = 0; w < WARPS_PER_COL; ++w) {
                            total += smem[w][r];
                        }
                        output[(row_base + (unsigned long long)r) * (unsigned long long)n + (unsigned long long)col] =
                            packed_bias_result<SEALED>(total, bval, bias_order);
                    }
                }
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// Entry point 1a: Multi-column-per-warp M == 1 decode kernel.
// Reuses register-loaded FP32 activations (and affine sums) across COLS_PER_WARP
// adjacent output columns with zero __syncthreads() and overlapped LDG requests.
// ============================================================================

template<int COLS_PER_WARP, int WARPS_PER_CTA, bool SEALED = false>
__device__ __forceinline__ void block_quantized_matmul_fast_m1_multicol(
    const float* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const float* __restrict__ bias,
    float* __restrict__ output,
    const int k,
    const int n,
    const int blocks,
    const int bias_order = 0)
{
    const int lane = (int)(threadIdx.x & 31u);
    const int warp_in_cta = (int)(threadIdx.x >> 5);
    const int col0 = ((int)blockIdx.x * WARPS_PER_CTA + warp_in_cta) * COLS_PER_WARP;
    if (col0 >= n) {
        return;
    }

    const int valid_cols = (n - col0) < COLS_PER_WARP ? (n - col0) : COLS_PER_WARP;
    const unsigned long long row_bytes =
        (unsigned long long)blocks * (unsigned long long)FAST_BLOCK_BYTES;
    const unsigned char* row_ptrs[COLS_PER_WARP];
#pragma unroll
    for (int c = 0; c < COLS_PER_WARP; ++c) {
        const int col = col0 + (c < valid_cols ? c : 0);
        row_ptrs[c] = packed + (unsigned long long)col * row_bytes;
    }

    float acc[COLS_PER_WARP];
#pragma unroll
    for (int c = 0; c < COLS_PER_WARP; ++c) {
        acc[c] = 0.0f;
    }

    const int full_blocks = k / FAST_QK;
    const bool has_tail = (full_blocks * FAST_QK) < k;

#ifdef FAST_M1_BLOCKS_PER_WARP
    constexpr int LANES_PER_BLK = 32 / FAST_M1_BLOCKS_PER_WARP;
    const int blk_in_warp = lane / LANES_PER_BLK;
    const int sub = lane & (LANES_PER_BLK - 1);
    for (int b_base = 0; b_base < full_blocks; b_base += FAST_M1_BLOCKS_PER_WARP) {
        const int b = b_base + blk_in_warp;
        if (b < full_blocks) {
            step_block_dot_m1_vec<COLS_PER_WARP, false>(
                row_ptrs,
                (unsigned long long)b * (unsigned long long)FAST_BLOCK_BYTES,
                activation,
                k,
                b * FAST_QK,
                sub,
                acc);
        }
    }
    if (has_tail && blk_in_warp == 0) {
        step_block_dot_m1_vec<COLS_PER_WARP, true>(
            row_ptrs,
            (unsigned long long)full_blocks * (unsigned long long)FAST_BLOCK_BYTES,
            activation,
            k,
            full_blocks * FAST_QK,
            sub,
            acc);
    }
#else
    for (int b = 0; b < full_blocks; ++b) {
        step_block_dot_m1<COLS_PER_WARP, false>(
            row_ptrs,
            (unsigned long long)b * (unsigned long long)FAST_BLOCK_BYTES,
            activation,
            k,
            b * FAST_QK,
            lane,
            acc);
    }
    if (has_tail) {
        step_block_dot_m1<COLS_PER_WARP, true>(
            row_ptrs,
            (unsigned long long)full_blocks * (unsigned long long)FAST_BLOCK_BYTES,
            activation,
            k,
            full_blocks * FAST_QK,
            lane,
            acc);
    }
#endif

#pragma unroll
    for (int c = 0; c < COLS_PER_WARP; ++c) {
        const float sum = fast_warp_sum(acc[c]);
        if (lane == 0 && c < valid_cols) {
            const int col = col0 + c;
            const float bval = bias ? bias[col] : 0.0f;
            output[col] = packed_bias_result<SEALED>(sum, bval, bias_order);
        }
    }
}

#define DEFINE_FAST_BQMM_M1_MULTICOL_ENTRY(NAME, COLS_PER_WARP, WARPS_PER_CTA) \
extern "C" __global__ void NAME( \
    const float* __restrict__ activation, \
    const unsigned char* __restrict__ packed, \
    const float* __restrict__ bias, \
    float* __restrict__ output, \
    const unsigned long long /*m*/, \
    const int k, \
    const int n, \
    const int blocks) \
{ \
    block_quantized_matmul_fast_m1_multicol<COLS_PER_WARP, WARPS_PER_CTA>( \
        activation, packed, bias, output, k, n, blocks); \
}

#define DEFINE_FAST_BQMM_ENTRY(NAME, TILE_M, WPC, COLS) \
extern "C" __global__ void NAME( \
    const float* __restrict__ activation, \
    const unsigned char* __restrict__ packed, \
    const float* __restrict__ bias, \
    float* __restrict__ output, \
    const unsigned long long m, \
    const int k, \
    const int n, \
    const int blocks) \
{ \
    block_quantized_matmul_fast_impl<TILE_M, WPC, COLS>( \
        activation, packed, bias, output, m, k, n, blocks); \
}

#define DEFINE_SEALED_BQMM_ENTRY(NAME, ...) \
extern "C" __global__ void NAME##_sealed( \
    const float* __restrict__ activation, const unsigned char* __restrict__ packed, \
    const float* __restrict__ bias, float* __restrict__ output, const unsigned long long m, \
    const int k, const int n, const int blocks, const int bias_order) \
{ __VA_ARGS__; }

#define DEFINE_SEALED_BQMM_MULTICOL(NAME, COLS) \
    DEFINE_SEALED_BQMM_ENTRY(NAME, \
        (void)m; block_quantized_matmul_fast_m1_multicol<COLS, 4, true>( \
            activation, packed, bias, output, k, n, blocks, bias_order))

#define DEFINE_SEALED_BQMM(NAME, TILE_M, WPC, COLS) \
    DEFINE_SEALED_BQMM_ENTRY(NAME, \
        block_quantized_matmul_fast_impl<TILE_M, WPC, COLS, true>( \
            activation, packed, bias, output, m, k, n, blocks, bias_order))

// ============================================================================
// Entry point 1b: Routed (expert-indexed) M == 1 projection.
// Each route r reads activation row (r / selections), projects it through the
// expert bank selected by indices[r], and writes output row r. The per-route
// body is exactly the dense multi-column decode kernel above, so routed and
// dense projections share one decode path and one accumulation order.
// An out-of-range expert id zero-fills the route and latches `status_bit`.
// ============================================================================

template<int COLS_PER_WARP, int WARPS_PER_CTA, typename I>
__device__ __forceinline__ void block_quantized_matmul_fast_routed_m1(
    const float* __restrict__ activation,
    const unsigned char* __restrict__ packed,
    const I* __restrict__ indices,
    float* __restrict__ output,
    unsigned int* __restrict__ status,
    const unsigned int status_bit,
    const unsigned long long routes,
    const unsigned long long groups,
    const unsigned long long selections,
    const int k,
    const int n,
    const int blocks)
{
    const unsigned long long expert_bytes =
        (unsigned long long)n * (unsigned long long)blocks
        * (unsigned long long)FAST_BLOCK_BYTES;
    for (unsigned long long route = blockIdx.y; route < routes; route += gridDim.y) {
        const I group = indices[route];
        float* __restrict__ out = output + route * (unsigned long long)n;
        if (group < 0 || (unsigned long long)group >= groups) {
            const int lane = (int)(threadIdx.x & 31u);
            const int warp_in_cta = (int)(threadIdx.x >> 5);
            const int col0 =
                ((int)blockIdx.x * WARPS_PER_CTA + warp_in_cta) * COLS_PER_WARP;
            if (lane < COLS_PER_WARP && col0 + lane < n) {
                out[col0 + lane] = 0.0f;
            }
            if (status && blockIdx.x == 0 && threadIdx.x == 0) {
                atomicOr(status, status_bit);
            }
            continue;
        }
        block_quantized_matmul_fast_m1_multicol<COLS_PER_WARP, WARPS_PER_CTA>(
            activation + (route / selections) * (unsigned long long)k,
            packed + (unsigned long long)group * expert_bytes,
            nullptr,
            out,
            k,
            n,
            blocks);
    }
}

#define DEFINE_FAST_BQMM_ROUTED_M1_ENTRY(NAME, COLS_PER_WARP, WARPS_PER_CTA, I) \
extern "C" __global__ void NAME( \
    const float* __restrict__ activation, \
    const unsigned char* __restrict__ packed, \
    const I* __restrict__ indices, \
    float* __restrict__ output, \
    unsigned int* __restrict__ status, \
    const unsigned int status_bit, \
    const unsigned long long routes, \
    const unsigned long long groups, \
    const unsigned long long selections, \
    const int k, \
    const int n, \
    const int blocks) \
{ \
    block_quantized_matmul_fast_routed_m1<COLS_PER_WARP, WARPS_PER_CTA, I>( \
        activation, packed, indices, output, status, status_bit, routes, \
        groups, selections, k, n, blocks); \
}

DEFINE_FAST_BQMM_ROUTED_M1_ENTRY(bqmm_fast_routed_c1_i32, 1, 4, int)
DEFINE_FAST_BQMM_ROUTED_M1_ENTRY(bqmm_fast_routed_c2_i32, 2, 4, int)
DEFINE_FAST_BQMM_ROUTED_M1_ENTRY(bqmm_fast_routed_c4_i32, 4, 4, int)
DEFINE_FAST_BQMM_ROUTED_M1_ENTRY(bqmm_fast_routed_c1_i64, 1, 4, long long)
DEFINE_FAST_BQMM_ROUTED_M1_ENTRY(bqmm_fast_routed_c2_i64, 2, 4, long long)
DEFINE_FAST_BQMM_ROUTED_M1_ENTRY(bqmm_fast_routed_c4_i64, 4, 4, long long)

DEFINE_FAST_BQMM_M1_MULTICOL_ENTRY(bqmm_fast_m1_w1, 1, 4)
DEFINE_FAST_BQMM_M1_MULTICOL_ENTRY(bqmm_fast_m1_c2, 2, 4)
DEFINE_FAST_BQMM_M1_MULTICOL_ENTRY(bqmm_fast_m1_c4, 4, 4)
DEFINE_FAST_BQMM_ENTRY(bqmm_fast_m1_w2, 1, 2, 1)
DEFINE_FAST_BQMM_ENTRY(bqmm_fast_m1_w4, 1, 4, 1)
DEFINE_FAST_BQMM_ENTRY(bqmm_fast_m4_w1, 4, 1, 4)
DEFINE_FAST_BQMM_ENTRY(bqmm_fast_m8_w1, 8, 1, 4)
DEFINE_SEALED_BQMM_MULTICOL(bqmm_fast_m1_w1, 1)
DEFINE_SEALED_BQMM_MULTICOL(bqmm_fast_m1_c2, 2)
DEFINE_SEALED_BQMM_MULTICOL(bqmm_fast_m1_c4, 4)
DEFINE_SEALED_BQMM(bqmm_fast_m1_w2, 1, 2, 1)
DEFINE_SEALED_BQMM(bqmm_fast_m1_w4, 1, 4, 1)
DEFINE_SEALED_BQMM(bqmm_fast_m4_w1, 4, 1, 4)
DEFINE_SEALED_BQMM(bqmm_fast_m8_w1, 8, 1, 4)

// ============================================================================
// Entry point 2: Coalesced warp-per-block dequantization of rows [row0..row0+n_chunk)
// into contiguous row-major FP32 [n_chunk, K] for L2-resident cuBLASLt prefill.
// ============================================================================

extern "C" __global__ void bqmm_fast_dequant_f32(
    const unsigned char* __restrict__ packed,
    float* __restrict__ out_f32,
    const int row0,
    const int n_chunk,
    const int k,
    const int blocks)
{
    const int lane = (int)(threadIdx.x & 31u);
    const int warp_in_cta = (int)(threadIdx.x >> 5);

#ifdef FAST_TWO_BLOCKS_PER_WARP
    const int blk_pair = (int)blockIdx.x * 4 + warp_in_cta;
    const int b = blk_pair * 2 + (lane >> 4);
    if (b >= blocks) {
        return;
    }
    const int sub = lane & 15;
    const int base = b * FAST_QK;
    for (int local_row = (int)blockIdx.y; local_row < n_chunk; local_row += (int)gridDim.y) {
        const int col = row0 + local_row;
        const unsigned char* __restrict__ row_packed =
            packed + ((unsigned long long)col * (unsigned long long)blocks) * (unsigned long long)FAST_BLOCK_BYTES;
        float* __restrict__ out_row = out_f32 + (unsigned long long)local_row * (unsigned long long)k;
        const unsigned char* __restrict__ data =
            row_packed + (unsigned long long)b * (unsigned long long)FAST_BLOCK_BYTES;
        if (k - base >= FAST_QK) {
            step_halfwarp_dequant<false>(data, out_row, k, base, sub);
        } else {
            step_halfwarp_dequant<true>(data, out_row, k, base, sub);
        }
    }
#else
    const int b = (int)blockIdx.x * 4 + warp_in_cta;
    if (b >= blocks) {
        return;
    }
    const int base = b * FAST_QK;
    for (int local_row = (int)blockIdx.y; local_row < n_chunk; local_row += (int)gridDim.y) {
        const int col = row0 + local_row;
        const unsigned char* __restrict__ row_packed =
            packed + ((unsigned long long)col * (unsigned long long)blocks) * (unsigned long long)FAST_BLOCK_BYTES;
        float* __restrict__ out_row = out_f32 + (unsigned long long)local_row * (unsigned long long)k;
        const unsigned char* __restrict__ data =
            row_packed + (unsigned long long)b * (unsigned long long)FAST_BLOCK_BYTES;
        if (k - base >= FAST_QK) {
            step_block_dequant<false>(data, out_row, k, base, lane);
        } else {
            step_block_dequant<true>(data, out_row, k, base, lane);
        }
    }
#endif
}
