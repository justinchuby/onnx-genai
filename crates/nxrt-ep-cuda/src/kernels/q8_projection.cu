// Packed activation arithmetic for GGUF projections (`activation_arithmetic`
// = "q8_k" or "q8_0", see docs/quantization/PACKED_ACTIVATION_ARITHMETIC.md).
//
// q8_k: activations are quantized once per row into 256-value super-blocks
// stored as three planes: int8 codes [rows][blocks * 256] (zero padded), f32
// scales [rows][blocks] and int16 per-16-code sums [rows][blocks][16].
// q8_0: 32-value blocks stored as int8 codes [rows][blocks * 32] and the
// f16-rounded scales as f32 [rows][blocks].
// Each weight block's integer dot is exact regardless of lane partitioning;
// its f32 combination and the K-ordered fold over blocks reproduce the CPU
// EP's reference arithmetic bit for bit (no FMA contraction, sums from +0).
//
// Violations are reported by OR-ing `status_override` into `status` when it
// is nonzero (captured / sync-deferred runs latch one runtime bit), otherwise
// a precise code: 1 non-finite activation, 2 activation scale not
// representable as finite nonzero f16, 4 non-finite weight scale.

#define Q8K_QK 256
#define Q8_0_QK 32
#define Q8K_FULL 0xffffffffu
#define Q8_NONFINITE_ACTIVATION 1u
#define Q8_UNREPRESENTABLE_SCALE 2u
#define Q8_NONFINITE_WEIGHT_SCALE 4u

__device__ __forceinline__ void q8_report(
    unsigned int* status, unsigned int status_override, unsigned int code)
{
    if (status) {
        atomicOr(status, status_override ? status_override : code);
    }
}

__device__ __forceinline__ int q8k_dot4(int a, int b, int c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a(a, b, c);
#else
    const char4 x = *reinterpret_cast<const char4*>(&a);
    const char4 y = *reinterpret_cast<const char4*>(&b);
    return c + x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
#endif
}

__device__ __forceinline__ float q8k_half(unsigned int bits) {
    float value;
    asm("cvt.f32.f16 %0, %1;" : "=f"(value) : "h"((unsigned short)(bits & 0xffffu)));
    return value;
}

// ggml nearest_int: rounds ties to even for |v| <= 2^22.
__device__ __forceinline__ int q8k_nearest_int(float v) {
    const float shifted = __fadd_rn(v, 12582912.0f);
    return (__float_as_int(shifted) & 0x007fffff) - 0x00400000;
}

// One warp per (row, super-block); each lane owns 8 consecutive values.
extern "C" __global__ void q8k_quantize_f32(
    const float* __restrict__ x,
    signed char* __restrict__ codes,
    float* __restrict__ scales,
    short* __restrict__ bsums,
    unsigned int* __restrict__ status,
    const unsigned int status_override,
    const unsigned long long rows,
    const int k,
    const int blocks)
{
    const unsigned long long warp_id =
        ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = (int)(threadIdx.x & 31u);
    if (warp_id >= rows * (unsigned long long)blocks) {
        return;
    }
    const unsigned long long row = warp_id / (unsigned long long)blocks;
    const int block = (int)(warp_id % (unsigned long long)blocks);
    const float* __restrict__ xr = x + row * (unsigned long long)k;
    const int base = block * Q8K_QK + lane * 8;

    float v[8];
    float amax = 0.0f;
    int amax_index = 0x7fffffff;
    bool nonfinite = false;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int e = base + i;
        v[i] = e < k ? xr[e] : 0.0f;
        nonfinite |= !isfinite(v[i]);
        const float magnitude = fabsf(v[i]);
        if (magnitude > amax) {
            amax = magnitude;
            amax_index = e;
        }
    }
    // The first value with the largest magnitude supplies the signed maximum.
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other = __shfl_xor_sync(Q8K_FULL, amax, offset);
        const int other_index = __shfl_xor_sync(Q8K_FULL, amax_index, offset);
        if (other > amax || (other == amax && other_index < amax_index)) {
            amax = other;
            amax_index = other_index;
        }
    }
    if (__any_sync(Q8K_FULL, nonfinite) && lane == 0) {
        q8_report(status, status_override, Q8_NONFINITE_ACTIVATION);
    }

    float iscale = 0.0f;
    if (amax != 0.0f) {
        iscale = __fdiv_rn(-127.0f, xr[amax_index]);
        // A nonzero maximum below 127 / FLT_MAX overflows iscale; that block is
        // defined as the all-zero block.
        if (!isfinite(iscale)) {
            iscale = 0.0f;
        }
    }

    int packed[2] = {0, 0};
    int sum = 0;
    if (iscale != 0.0f) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int code = min(127, q8k_nearest_int(__fmul_rn(iscale, v[i])));
            sum += code;
            packed[i >> 2] |= (code & 0xff) << (8 * (i & 3));
        }
    }
    const unsigned long long block_index = row * (unsigned long long)blocks + block;
    *reinterpret_cast<int2*>(codes + block_index * Q8K_QK + lane * 8) =
        make_int2(packed[0], packed[1]);
    const int pair = sum + __shfl_xor_sync(Q8K_FULL, sum, 1);
    if ((lane & 1) == 0) {
        bsums[block_index * 16 + (lane >> 1)] = (short)pair;
    }
    if (lane == 0) {
        scales[block_index] = iscale != 0.0f ? __fdiv_rn(1.0f, iscale) : 0.0f;
    }
}

__device__ __forceinline__ unsigned char q8k_byte(uint4 words, int index) {
    const unsigned int word = index < 4 ? words.x
        : index < 8 ? words.y
        : index < 12 ? words.z
        : words.w;
    return (unsigned char)(word >> (8 * (index & 3)));
}

// ggml get_scale_min_k4 over the 12 packed scale bytes at header bytes 4..15.
__device__ __forceinline__ void q8k_scale_min(uint4 header, int j, int* scale, int* minimum) {
    if (j < 4) {
        *scale = q8k_byte(header, 4 + j) & 63;
        *minimum = q8k_byte(header, 8 + j) & 63;
    } else {
        *scale = (q8k_byte(header, 12 + j - 4) & 15) | ((q8k_byte(header, 4 + j - 4) >> 6) << 4);
        *minimum = (q8k_byte(header, 12 + j - 4) >> 4) | ((q8k_byte(header, 4 + j) >> 6) << 4);
    }
}

__device__ __forceinline__ int q8k_dot16(uint4 quants, int4 codes) {
    int dot = q8k_dot4((int)quants.x, codes.x, 0);
    dot = q8k_dot4((int)quants.y, codes.y, dot);
    dot = q8k_dot4((int)quants.z, codes.z, dot);
    return q8k_dot4((int)quants.w, codes.w, dot);
}

__device__ __forceinline__ uint4 q8k_mask(uint4 v, unsigned int shift, unsigned int mask) {
    return make_uint4((v.x >> shift) & mask, (v.y >> shift) & mask,
                      (v.z >> shift) & mask, (v.w >> shift) & mask);
}

__device__ __forceinline__ uint4 q8k_or(uint4 a, uint4 b) {
    return make_uint4(a.x | b.x, a.y | b.y, a.z | b.z, a.w | b.w);
}

__device__ __forceinline__ uint4 q8k_shl4(uint4 v) {
    return make_uint4(v.x << 4, v.y << 4, v.z << 4, v.w << 4);
}

// 2-byte aligned 32-bit load (Q6_K super-blocks are 210 bytes).
__device__ __forceinline__ unsigned int q8k_load_u32_2(const unsigned char* p) {
    const unsigned short* h = reinterpret_cast<const unsigned short*>(p);
    return (unsigned int)h[0] | ((unsigned int)h[1] << 16);
}

__device__ __forceinline__ uint4 q8k_load_u4_2(const unsigned char* p) {
    return make_uint4(q8k_load_u32_2(p), q8k_load_u32_2(p + 4),
                      q8k_load_u32_2(p + 8), q8k_load_u32_2(p + 12));
}

#define Q8K_FMT_Q4_K 0
#define Q8K_FMT_Q5_K 1
#define Q8K_FMT_Q6_K 2

// Eight lanes cooperate on one weight super-block; lane l owns 32 values.
// Returns this lane's share of the exact integer sums (scaled, minimum).
template<int FMT>
__device__ __forceinline__ void q8k_block_partial(
    const unsigned char* __restrict__ w,
    const signed char* __restrict__ a,
    const short* __restrict__ bsum,
    int l,
    int* scaled,
    int* minimum)
{
    if (FMT == Q8K_FMT_Q6_K) {
        // Sub-block l: values 32l..32l+31, two 16-value scale groups.
        const int half = l >> 2;
        const int quarter = l & 3;
        const unsigned char* ql = w + 64 * half + 32 * (quarter & 1);
        const unsigned char* qh = w + 128 + 32 * half;
        const signed char sc0 = (signed char)w[192 + 2 * l];
        const signed char sc1 = (signed char)w[192 + 2 * l + 1];
        const unsigned int low_shift = quarter < 2 ? 0u : 4u;
        const unsigned int high_shift = 2u * (unsigned int)quarter;
        int dots[2];
#pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint4 low = q8k_mask(q8k_load_u4_2(ql + 16 * g), low_shift, 0x0f0f0f0fu);
            const uint4 high = q8k_mask(q8k_load_u4_2(qh + 16 * g), high_shift, 0x03030303u);
            const uint4 q = q8k_or(low, make_uint4(high.x << 4, high.y << 4, high.z << 4, high.w << 4));
            dots[g] = q8k_dot16(q, *reinterpret_cast<const int4*>(a + 32 * l + 16 * g));
        }
        *scaled = sc0 * dots[0] + sc1 * dots[1]
            - 32 * (sc0 * (int)bsum[2 * l] + sc1 * (int)bsum[2 * l + 1]);
        *minimum = 0;
        return;
    }
    // Q4_K / Q5_K: lane l reads 16 packed bytes holding values 16h..16h+15 of
    // sub-blocks s0 = 2c (low nibbles) and s1 = 2c + 1 (high nibbles).
    const int c = l >> 1;
    const int h = l & 1;
    const int s0 = 2 * c;
    const int s1 = s0 + 1;
    const uint4 header = *reinterpret_cast<const uint4*>(w);
    const unsigned char* qs = w + (FMT == Q8K_FMT_Q5_K ? 48 : 16);
    const uint4 packed = *reinterpret_cast<const uint4*>(qs + 16 * l);
    uint4 q0 = q8k_mask(packed, 0u, 0x0f0f0f0fu);
    uint4 q1 = q8k_mask(packed, 4u, 0x0f0f0f0fu);
    if (FMT == Q8K_FMT_Q5_K) {
        const uint4 qh = *reinterpret_cast<const uint4*>(w + 16 + 16 * h);
        const uint4 h0 = q8k_mask(qh, (unsigned int)s0, 0x01010101u);
        const uint4 h1 = q8k_mask(qh, (unsigned int)s1, 0x01010101u);
        q0 = q8k_or(q0, make_uint4(h0.x << 4, h0.y << 4, h0.z << 4, h0.w << 4));
        q1 = q8k_or(q1, make_uint4(h1.x << 4, h1.y << 4, h1.z << 4, h1.w << 4));
    }
    const int dot0 = q8k_dot16(q0, *reinterpret_cast<const int4*>(a + 32 * s0 + 16 * h));
    const int dot1 = q8k_dot16(q1, *reinterpret_cast<const int4*>(a + 32 * s1 + 16 * h));
    int sc0, m0, sc1, m1;
    q8k_scale_min(header, s0, &sc0, &m0);
    q8k_scale_min(header, s1, &sc1, &m1);
    *scaled = sc0 * dot0 + sc1 * dot1;
    *minimum = h == 0
        ? m0 * ((int)bsum[2 * s0] + (int)bsum[2 * s0 + 1])
            + m1 * ((int)bsum[2 * s1] + (int)bsum[2 * s1 + 1])
        : 0;
}

template<int FMT>
__device__ __forceinline__ float q8k_block_combine(
    const unsigned char* __restrict__ w, float activation_scale, int scaled, int minimum)
{
    if (FMT == Q8K_FMT_Q6_K) {
        // d is the block's last two bytes; never read past the 210-byte block.
        const float d = q8k_half(*reinterpret_cast<const unsigned short*>(w + 208));
        return __fmul_rn(__fmul_rn(activation_scale, d), (float)scaled);
    }
    const unsigned int dm = *reinterpret_cast<const unsigned int*>(w);
    const float d = q8k_half(dm);
    const float dmin = q8k_half(dm >> 16);
    return __fsub_rn(
        __fmul_rn(__fmul_rn(activation_scale, d), (float)scaled),
        __fmul_rn(__fmul_rn(activation_scale, dmin), (float)minimum));
}

// One warp folds one output row's super-blocks: four super-blocks per step,
// lane 0 folds their results in K order. Returns the sum in lane 0.
template<int FMT, int BLOCK_BYTES>
__device__ __forceinline__ float q8k_row_sum(
    const unsigned char* __restrict__ weights,
    const signed char* __restrict__ codes,
    const float* __restrict__ scales,
    const short* __restrict__ bsums,
    const unsigned long long first,
    const int blocks,
    const int lane)
{
    const int group = lane >> 3;
    const int l = lane & 7;
    float sum = 0.0f;
    for (int base = 0; base < blocks; base += 4) {
        const int block = base + group;
        int scaled = 0;
        int minimum = 0;
        if (block < blocks) {
            q8k_block_partial<FMT>(
                weights + (unsigned long long)block * BLOCK_BYTES,
                codes + (first + block) * Q8K_QK,
                bsums + (first + block) * 16,
                l,
                &scaled,
                &minimum);
        }
#pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            scaled += __shfl_xor_sync(Q8K_FULL, scaled, offset);
            minimum += __shfl_xor_sync(Q8K_FULL, minimum, offset);
        }
        float result = 0.0f;
        if (l == 0 && block < blocks) {
            result = q8k_block_combine<FMT>(
                weights + (unsigned long long)block * BLOCK_BYTES,
                scales[first + block],
                scaled,
                minimum);
        }
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float value = __shfl_sync(Q8K_FULL, result, 8 * g);
            if (lane == 0 && base + g < blocks) {
                sum = __fadd_rn(sum, value);
            }
        }
    }
    return sum;
}

// One warp per (row, output feature), Q8K_WARPS warps per CTA over features.
template<int FMT, int BLOCK_BYTES>
__device__ __forceinline__ void q8k_project(
    const unsigned char* __restrict__ packed,
    const signed char* __restrict__ codes,
    const float* __restrict__ scales,
    const short* __restrict__ bsums,
    const float* __restrict__ bias,
    float* __restrict__ output,
    const unsigned long long rows,
    const int n,
    const int blocks)
{
    const int lane = (int)(threadIdx.x & 31u);
    const int feature = (int)blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
    if (feature >= n) {
        return;
    }
    const unsigned char* __restrict__ weights =
        packed + (unsigned long long)feature * (unsigned long long)blocks * BLOCK_BYTES;
    for (unsigned long long row = blockIdx.y; row < rows; row += gridDim.y) {
        const float sum = q8k_row_sum<FMT, BLOCK_BYTES>(
            weights, codes, scales, bsums, row * (unsigned long long)blocks, blocks, lane);
        if (lane == 0) {
            output[row * (unsigned long long)n + feature] =
                __fadd_rn(sum, bias ? bias[feature] : 0.0f);
        }
    }
}

#define Q8K_PROJECT_ENTRY(NAME, FMT, BYTES) \
extern "C" __global__ void NAME( \
    const unsigned char* __restrict__ packed, \
    const signed char* __restrict__ codes, \
    const float* __restrict__ scales, \
    const short* __restrict__ bsums, \
    const float* __restrict__ bias, \
    float* __restrict__ output, \
    const unsigned long long rows, \
    const int n, \
    const int blocks) \
{ \
    q8k_project<FMT, BYTES>(packed, codes, scales, bsums, bias, output, rows, n, blocks); \
}

Q8K_PROJECT_ENTRY(q8k_project_q4_k, Q8K_FMT_Q4_K, 144)
Q8K_PROJECT_ENTRY(q8k_project_q5_k, Q8K_FMT_Q5_K, 176)
Q8K_PROJECT_ENTRY(q8k_project_q6_k, Q8K_FMT_Q6_K, 210)

// ---------------------------------------------------------------------------
// q8_0
// ---------------------------------------------------------------------------

__device__ __forceinline__ float q8_round_f16(float value) {
    unsigned short bits;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(bits) : "f"(value));
    return q8k_half(bits);
}

// One warp per (row, 32-value block); lane i owns value i.
extern "C" __global__ void q8_0_quantize_f32(
    const float* __restrict__ x,
    signed char* __restrict__ codes,
    float* __restrict__ scales,
    unsigned int* __restrict__ status,
    const unsigned int status_override,
    const unsigned long long rows,
    const int k,
    const int blocks)
{
    const unsigned long long warp_id =
        ((unsigned long long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = (int)(threadIdx.x & 31u);
    if (warp_id >= rows * (unsigned long long)blocks) {
        return;
    }
    const unsigned long long row = warp_id / (unsigned long long)blocks;
    const int block = (int)(warp_id % (unsigned long long)blocks);
    const int e = block * Q8_0_QK + lane;
    const float v = e < k ? x[row * (unsigned long long)k + e] : 0.0f;
    float maximum = fabsf(v);
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(Q8K_FULL, maximum, offset));
    }
    if (__any_sync(Q8K_FULL, !isfinite(v)) && lane == 0) {
        q8_report(status, status_override, Q8_NONFINITE_ACTIVATION);
    }
    const float scale = __fdiv_rn(maximum, 127.0f);
    const float stored = q8_round_f16(scale);
    if (lane == 0 && (!isfinite(stored) || (maximum != 0.0f && stored == 0.0f))) {
        q8_report(status, status_override, Q8_UNREPRESENTABLE_SCALE);
    }
    int code = 0;
    if (maximum != 0.0f) {
        // Codes use the original f32 scale's reciprocal, rounded half away
        // from zero, as ggml's reference quantizer does.
        const float inverse = __fdiv_rn(1.0f, scale);
        code = (int)fminf(fmaxf(roundf(__fmul_rn(v, inverse)), -127.0f), 127.0f);
    }
    const unsigned long long block_index = row * (unsigned long long)blocks + block;
    codes[block_index * Q8_0_QK + lane] = (signed char)code;
    if (lane == 0) {
        scales[block_index] = stored;
    }
}

#define Q8_0_FMT_Q8_0 0
#define Q8_0_FMT_Q4_0 1
#define Q8_0_FMT_Q5_0 2

// Place 4 consecutive bits of `bits` at bit 4 of each byte.
__device__ __forceinline__ unsigned int q8_0_spread4(unsigned int bits) {
    return ((bits & 1u) << 4) | ((bits & 2u) << 11) | ((bits & 4u) << 18) | ((bits & 8u) << 25);
}

// Four lanes cooperate on one weight block; returns this lane's exact share of
// the integer dot.
template<int FMT>
__device__ __forceinline__ int q8_0_block_partial(
    const unsigned char* __restrict__ w, const signed char* __restrict__ a, int j)
{
    if (FMT == Q8_0_FMT_Q8_0) {
        // Lane j: values 8j..8j+7.
        const int lo = (int)q8k_load_u32_2(w + 2 + 8 * j);
        const int hi = (int)q8k_load_u32_2(w + 6 + 8 * j);
        const int2 codes = *reinterpret_cast<const int2*>(a + 8 * j);
        return q8k_dot4(hi, codes.y, q8k_dot4(lo, codes.x, 0));
    }
    // Q4_0 / Q5_0: lane j reads packed bytes 4j..4j+3, holding values
    // 4j..4j+3 (low nibbles) and 16+4j..16+4j+3 (high nibbles).
    const unsigned char* qs = w + (FMT == Q8_0_FMT_Q5_0 ? 6 : 2);
    const unsigned int packed = q8k_load_u32_2(qs + 4 * j);
    unsigned int lo = packed & 0x0f0f0f0fu;
    unsigned int hi = (packed >> 4) & 0x0f0f0f0fu;
    int offset = 8;
    if (FMT == Q8_0_FMT_Q5_0) {
        const unsigned int qh = q8k_load_u32_2(w + 2);
        lo |= q8_0_spread4((qh >> (4 * j)) & 15u);
        hi |= q8_0_spread4((qh >> (16 + 4 * j)) & 15u);
        offset = 16;
    }
    const int a_lo = *reinterpret_cast<const int*>(a + 4 * j);
    const int a_hi = *reinterpret_cast<const int*>(a + 16 + 4 * j);
    const int codes = q8k_dot4(0x01010101, a_lo, q8k_dot4(0x01010101, a_hi, 0));
    return q8k_dot4((int)hi, a_hi, q8k_dot4((int)lo, a_lo, 0)) - offset * codes;
}

// One warp folds one output row's blocks: eight blocks per step (four lanes
// each), lane 0 folds their results in K order. Returns the sum in lane 0.
template<int FMT, int BLOCK_BYTES>
__device__ __forceinline__ float q8_0_row_sum(
    const unsigned char* __restrict__ weights,
    const signed char* __restrict__ codes,
    const float* __restrict__ scales,
    const unsigned long long first,
    const int blocks,
    const int lane,
    unsigned int* __restrict__ status,
    const unsigned int status_override)
{
    const int group = lane >> 2;
    const int j = lane & 3;
    float sum = 0.0f;
    for (int base = 0; base < blocks; base += 8) {
        const int block = base + group;
        int dot = 0;
        if (block < blocks) {
            dot = q8_0_block_partial<FMT>(
                weights + (unsigned long long)block * BLOCK_BYTES,
                codes + (first + block) * Q8_0_QK,
                j);
        }
        dot += __shfl_xor_sync(Q8K_FULL, dot, 2);
        dot += __shfl_xor_sync(Q8K_FULL, dot, 1);
        float result = 0.0f;
        if (j == 0 && block < blocks) {
            const unsigned char* w = weights + (unsigned long long)block * BLOCK_BYTES;
            const float weight_scale = q8k_half(*reinterpret_cast<const unsigned short*>(w));
            if (!isfinite(weight_scale)) {
                q8_report(status, status_override, Q8_NONFINITE_WEIGHT_SCALE);
            }
            result = __fmul_rn((float)dot, __fmul_rn(weight_scale, scales[first + block]));
        }
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const float value = __shfl_sync(Q8K_FULL, result, 4 * g);
            if (lane == 0 && base + g < blocks) {
                sum = __fadd_rn(sum, value);
            }
        }
    }
    return sum;
}

// One warp per (row, output feature).
template<int FMT, int BLOCK_BYTES>
__device__ __forceinline__ void q8_0_project(
    const unsigned char* __restrict__ packed,
    const signed char* __restrict__ codes,
    const float* __restrict__ scales,
    const float* __restrict__ bias,
    float* __restrict__ output,
    unsigned int* __restrict__ status,
    const unsigned int status_override,
    const unsigned long long rows,
    const int n,
    const int blocks)
{
    const int lane = (int)(threadIdx.x & 31u);
    const int feature = (int)blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
    if (feature >= n) {
        return;
    }
    const unsigned char* __restrict__ weights =
        packed + (unsigned long long)feature * (unsigned long long)blocks * BLOCK_BYTES;
    for (unsigned long long row = blockIdx.y; row < rows; row += gridDim.y) {
        const float sum = q8_0_row_sum<FMT, BLOCK_BYTES>(
            weights, codes, scales, row * (unsigned long long)blocks, blocks, lane, status,
            status_override);
        if (lane == 0) {
            output[row * (unsigned long long)n + feature] =
                __fadd_rn(sum, bias ? bias[feature] : 0.0f);
        }
    }
}

#define Q8_0_PROJECT_ENTRY(NAME, FMT, BYTES) \
extern "C" __global__ void NAME( \
    const unsigned char* __restrict__ packed, \
    const signed char* __restrict__ codes, \
    const float* __restrict__ scales, \
    const float* __restrict__ bias, \
    float* __restrict__ output, \
    unsigned int* __restrict__ status, \
    const unsigned int status_override, \
    const unsigned long long rows, \
    const int n, \
    const int blocks) \
{ \
    q8_0_project<FMT, BYTES>(packed, codes, scales, bias, output, status, \
                             status_override, rows, n, blocks); \
}

Q8_0_PROJECT_ENTRY(q8_0_project_q8_0, Q8_0_FMT_Q8_0, 34)
Q8_0_PROJECT_ENTRY(q8_0_project_q4_0, Q8_0_FMT_Q4_0, 18)
Q8_0_PROJECT_ENTRY(q8_0_project_q5_0, Q8_0_FMT_Q5_0, 22)

// Block-task q8_0-family projections. A CTA owns Q8T_ROWS consecutive output
// features, whose weights are one contiguous byte range, and spreads their
// rows * blocks block dots over its threads so consecutive threads read
// consecutive blocks with aligned 32-bit loads. Each block's
// dot * (weight scale * activation scale) goes to shared memory, and one
// thread per feature folds them in K order from +0 exactly as
// `q8_0_row_sum` does. Requires a 4-byte aligned bank.
#define Q8T_ROWS 16

template<int FMT, int BYTES>
__device__ __forceinline__ int q8t_block_dot(
    const unsigned char* __restrict__ block,
    const signed char* __restrict__ a,
    unsigned int* scale_bits)
{
    // Every q8_0-family block is 2 (mod 4) bytes, so in a 4-byte aligned bank
    // a block starts at byte 0 or 2 of a word. Read the words covering it
    // without touching bytes past its end.
    constexpr int WORDS = (BYTES + 2) / 4;
    const unsigned long long address = (unsigned long long)block;
    const unsigned int* base = reinterpret_cast<const unsigned int*>(address & ~3ull);
    const int shift = (int)(address & 3ull) * 8;
    unsigned int raw[WORDS + 1];
#pragma unroll
    for (int i = 0; i < WORDS - 1; ++i) raw[i] = __ldg(base + i);
    raw[WORDS - 1] = shift
        ? __ldg(base + WORDS - 1)
        : (unsigned int)__ldg(reinterpret_cast<const unsigned short*>(base + WORDS - 1));
    raw[WORDS] = 0u;
    unsigned int w[WORDS];
#pragma unroll
    for (int i = 0; i < WORDS; ++i) w[i] = __funnelshift_r(raw[i], raw[i + 1], shift);
    *scale_bits = w[0] & 0xffffu;
    const int4 a0 = __ldg(reinterpret_cast<const int4*>(a));
    const int4 a1 = __ldg(reinterpret_cast<const int4*>(a + 16));
    const int av[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
    // Q4_0 packs 16 bytes at byte 2; Q5_0 has qh at byte 2 and them at byte 6.
    const int qs = FMT == Q8_0_FMT_Q5_0 ? 1 : 0;
    const unsigned int qh = FMT == Q8_0_FMT_Q5_0 ? __funnelshift_r(w[0], w[1], 16) : 0u;
    int lo_dot = 0;
    int hi_dot = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned int packed = __funnelshift_r(w[qs + i], w[qs + i + 1], 16);
        unsigned int lo = packed & 0x0f0f0f0fu;
        unsigned int hi = (packed >> 4) & 0x0f0f0f0fu;
        if (FMT == Q8_0_FMT_Q5_0) {
            lo |= q8_0_spread4((qh >> (4 * i)) & 15u);
            hi |= q8_0_spread4((qh >> (16 + 4 * i)) & 15u);
        }
        lo_dot = q8k_dot4((int)lo, av[i], lo_dot);
        hi_dot = q8k_dot4((int)hi, av[4 + i], hi_dot);
    }
    int codes = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) codes = q8k_dot4(0x01010101, av[i], codes);
    return lo_dot + hi_dot - (FMT == Q8_0_FMT_Q5_0 ? 16 : 8) * codes;
}

template<int FMT, int BYTES>
__device__ __forceinline__ void q8t_project(
    const unsigned char* __restrict__ packed,
    const signed char* __restrict__ codes,
    const float* __restrict__ scales,
    const float* __restrict__ bias,
    float* __restrict__ output,
    unsigned int* status,
    const unsigned int status_override,
    const unsigned long long rows,
    const int n,
    const int blocks)
{
    extern __shared__ float q8t_results[];
    const int f0 = (int)blockIdx.x * Q8T_ROWS;
    const int features = min(Q8T_ROWS, n - f0);
    const int tasks = features * blocks;
    const unsigned char* bank = packed + (unsigned long long)f0 * blocks * BYTES;
    const int b_step = (int)blockDim.x % blocks;
    for (unsigned long long row = blockIdx.y; row < rows; row += gridDim.y) {
        const signed char* a = codes + row * (unsigned long long)blocks * Q8_0_QK;
        const float* activation_scales = scales + row * (unsigned long long)blocks;
        int b = (int)threadIdx.x % blocks;
        for (int t = (int)threadIdx.x; t < tasks; t += (int)blockDim.x) {
            unsigned int scale_bits;
            const int dot = q8t_block_dot<FMT, BYTES>(
                bank + (unsigned long long)t * BYTES, a + b * Q8_0_QK, &scale_bits);
            const float weight_scale = q8k_half(scale_bits);
            if (!isfinite(weight_scale)) {
                q8_report(status, status_override, Q8_NONFINITE_WEIGHT_SCALE);
            }
            q8t_results[t] =
                __fmul_rn((float)dot, __fmul_rn(weight_scale, activation_scales[b]));
            b += b_step;
            if (b >= blocks) b -= blocks;
        }
        __syncthreads();
        if ((int)threadIdx.x < features) {
            const float* r = q8t_results + threadIdx.x * blocks;
            float sum = 0.0f;
            for (int j = 0; j < blocks; ++j) sum = __fadd_rn(sum, r[j]);
            const int feature = f0 + (int)threadIdx.x;
            output[row * (unsigned long long)n + feature] =
                __fadd_rn(sum, bias ? bias[feature] : 0.0f);
        }
        __syncthreads();
    }
}

#define Q8T_PROJECT_ENTRY(NAME, FMT, BYTES) \
extern "C" __global__ void __launch_bounds__(256) NAME( \
    const unsigned char* __restrict__ packed, \
    const signed char* __restrict__ codes, \
    const float* __restrict__ scales, \
    const float* __restrict__ bias, \
    float* __restrict__ output, \
    unsigned int* __restrict__ status, \
    const unsigned int status_override, \
    const unsigned long long rows, \
    const int n, \
    const int blocks) \
{ \
    q8t_project<FMT, BYTES>(packed, codes, scales, bias, output, status, \
                            status_override, rows, n, blocks); \
}

Q8T_PROJECT_ENTRY(q8t_project_q4_0, Q8_0_FMT_Q4_0, 18)
Q8T_PROJECT_ENTRY(q8t_project_q5_0, Q8_0_FMT_Q5_0, 22)

// ---------------------------------------------------------------------------
// Routed (expert-indexed, `PackedGroupedMatMul`) projections
// ---------------------------------------------------------------------------
// Route r projects activation row r / selections through expert indices[r]'s
// weight rows (bank [groups, n, blocks * BYTES]) with exactly the row
// kernels' arithmetic. An out-of-range expert writes a zero row and ORs
// `route_bit` into `route_status`; arithmetic violations use `status`. Both
// words are the shared capture-error latch when captured or sync-deferred, so
// neither pointer is `__restrict__`.
template<typename I>
__device__ __forceinline__ bool q8_route_expert(
    const I* __restrict__ indices,
    unsigned long long route,
    unsigned long long groups,
    unsigned long long* expert)
{
    const I value = indices[route];
    if (value < 0 || (unsigned long long)value >= groups) {
        return false;
    }
    *expert = (unsigned long long)value;
    return true;
}

template<int FMT, int BLOCK_BYTES, typename I>
__device__ __forceinline__ void q8k_project_routed(
    const unsigned char* __restrict__ packed,
    const signed char* __restrict__ codes,
    const float* __restrict__ scales,
    const short* __restrict__ bsums,
    const I* __restrict__ indices,
    float* __restrict__ output,
    unsigned int* route_status,
    const unsigned int route_bit,
    const unsigned long long routes,
    const unsigned long long groups,
    const unsigned long long selections,
    const int n,
    const int blocks)
{
    const int lane = (int)(threadIdx.x & 31u);
    const int feature = (int)blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
    if (feature >= n) {
        return;
    }
    const unsigned long long row_bytes = (unsigned long long)blocks * BLOCK_BYTES;
    for (unsigned long long route = blockIdx.y; route < routes; route += gridDim.y) {
        float* out = output + route * (unsigned long long)n;
        unsigned long long expert;
        if (!q8_route_expert(indices, route, groups, &expert)) {
            if (lane == 0) {
                out[feature] = 0.0f;
            }
            if (route_status && blockIdx.x == 0 && threadIdx.x == 0) {
                atomicOr(route_status, route_bit);
            }
            continue;
        }
        const float sum = q8k_row_sum<FMT, BLOCK_BYTES>(
            packed + (expert * (unsigned long long)n + feature) * row_bytes,
            codes, scales, bsums, route / selections * (unsigned long long)blocks, blocks, lane);
        if (lane == 0) {
            out[feature] = __fadd_rn(sum, 0.0f);
        }
    }
}

template<int FMT, int BLOCK_BYTES, typename I>
__device__ __forceinline__ void q8_0_project_routed(
    const unsigned char* __restrict__ packed,
    const signed char* __restrict__ codes,
    const float* __restrict__ scales,
    const I* __restrict__ indices,
    float* __restrict__ output,
    unsigned int* status,
    const unsigned int status_override,
    unsigned int* route_status,
    const unsigned int route_bit,
    const unsigned long long routes,
    const unsigned long long groups,
    const unsigned long long selections,
    const int n,
    const int blocks)
{
    const int lane = (int)(threadIdx.x & 31u);
    const int feature = (int)blockIdx.x * (int)(blockDim.x >> 5) + (int)(threadIdx.x >> 5);
    if (feature >= n) {
        return;
    }
    const unsigned long long row_bytes = (unsigned long long)blocks * BLOCK_BYTES;
    for (unsigned long long route = blockIdx.y; route < routes; route += gridDim.y) {
        float* out = output + route * (unsigned long long)n;
        unsigned long long expert;
        if (!q8_route_expert(indices, route, groups, &expert)) {
            if (lane == 0) {
                out[feature] = 0.0f;
            }
            if (route_status && blockIdx.x == 0 && threadIdx.x == 0) {
                atomicOr(route_status, route_bit);
            }
            continue;
        }
        const float sum = q8_0_row_sum<FMT, BLOCK_BYTES>(
            packed + (expert * (unsigned long long)n + feature) * row_bytes,
            codes, scales, route / selections * (unsigned long long)blocks, blocks, lane,
            status, status_override);
        if (lane == 0) {
            out[feature] = __fadd_rn(sum, 0.0f);
        }
    }
}

#define Q8K_ROUTED_ENTRY(NAME, FMT, BYTES, I) \
extern "C" __global__ void NAME( \
    const unsigned char* __restrict__ packed, \
    const signed char* __restrict__ codes, \
    const float* __restrict__ scales, \
    const short* __restrict__ bsums, \
    const I* __restrict__ indices, \
    float* __restrict__ output, \
    unsigned int* status, \
    const unsigned int status_override, \
    unsigned int* route_status, \
    const unsigned int route_bit, \
    const unsigned long long routes, \
    const unsigned long long groups, \
    const unsigned long long selections, \
    const int n, \
    const int blocks) \
{ \
    (void)status; \
    (void)status_override; \
    q8k_project_routed<FMT, BYTES, I>(packed, codes, scales, bsums, indices, output, \
                                      route_status, route_bit, routes, groups, \
                                      selections, n, blocks); \
}

#define Q8_0_ROUTED_ENTRY(NAME, FMT, BYTES, I) \
extern "C" __global__ void NAME( \
    const unsigned char* __restrict__ packed, \
    const signed char* __restrict__ codes, \
    const float* __restrict__ scales, \
    const short* __restrict__ bsums, \
    const I* __restrict__ indices, \
    float* __restrict__ output, \
    unsigned int* status, \
    const unsigned int status_override, \
    unsigned int* route_status, \
    const unsigned int route_bit, \
    const unsigned long long routes, \
    const unsigned long long groups, \
    const unsigned long long selections, \
    const int n, \
    const int blocks) \
{ \
    (void)bsums; \
    q8_0_project_routed<FMT, BYTES, I>(packed, codes, scales, indices, output, status, \
                                       status_override, route_status, route_bit, routes, \
                                       groups, selections, n, blocks); \
}

Q8K_ROUTED_ENTRY(q8k_routed_q4_k_i32, Q8K_FMT_Q4_K, 144, int)
Q8K_ROUTED_ENTRY(q8k_routed_q5_k_i32, Q8K_FMT_Q5_K, 176, int)
Q8K_ROUTED_ENTRY(q8k_routed_q6_k_i32, Q8K_FMT_Q6_K, 210, int)
Q8K_ROUTED_ENTRY(q8k_routed_q4_k_i64, Q8K_FMT_Q4_K, 144, long long)
Q8K_ROUTED_ENTRY(q8k_routed_q5_k_i64, Q8K_FMT_Q5_K, 176, long long)
Q8K_ROUTED_ENTRY(q8k_routed_q6_k_i64, Q8K_FMT_Q6_K, 210, long long)
Q8_0_ROUTED_ENTRY(q8_0_routed_q8_0_i32, Q8_0_FMT_Q8_0, 34, int)
Q8_0_ROUTED_ENTRY(q8_0_routed_q4_0_i32, Q8_0_FMT_Q4_0, 18, int)
Q8_0_ROUTED_ENTRY(q8_0_routed_q5_0_i32, Q8_0_FMT_Q5_0, 22, int)
Q8_0_ROUTED_ENTRY(q8_0_routed_q8_0_i64, Q8_0_FMT_Q8_0, 34, long long)
Q8_0_ROUTED_ENTRY(q8_0_routed_q4_0_i64, Q8_0_FMT_Q4_0, 18, long long)
Q8_0_ROUTED_ENTRY(q8_0_routed_q5_0_i64, Q8_0_FMT_Q5_0, 22, long long)

// ---------------------------------------------------------------------------
// Tiled multi-row projection (prefill)
// ---------------------------------------------------------------------------
// A CTA of Q8_GEMM_THREADS threads computes a Q8_TM-row x Q8_TN-column output
// tile. Each K step stages Q8_TN weight columns and Q8_TM rows of quantized
// activations (256 values) in shared memory; thread (warp w, lane c) owns
// column c and rows 16w..16w+15, so every weight byte fetched from DRAM is
// reused Q8_TM times. Each output still folds its block results in K order
// from +0 with the same combination as the row kernels, so results are
// bit-identical to them and to the CPU EP.

#define Q8_TM 64
#define Q8_TN 32
#define Q8_RPT 16
#define Q8_GEMM_THREADS 128
#define Q8_STEP_VALUES 256

// Odd word stride per staged weight column keeps the 32 column-owning lanes
// on distinct shared-memory banks.
template<int BYTES>
struct Q8Stride {
    static constexpr int words = ((BYTES + 3) / 4) | 1;
    static constexpr int bytes = words * 4;
};

// Stage `bytes_per_col` bytes per column (2-byte granules; every supported
// block size is even and every block starts 2-byte aligned) for the CTA's
// columns starting at global byte offset `offset` of each weight row.
template<int STRIDE>
__device__ __forceinline__ void q8_stage_weights(
    unsigned char* __restrict__ dst,
    const unsigned char* __restrict__ packed,
    unsigned long long row_bytes,
    unsigned long long offset,
    int bytes_per_col,
    int n)
{
    const int halves = bytes_per_col / 2;
    for (int i = (int)threadIdx.x; i < Q8_TN * halves; i += Q8_GEMM_THREADS) {
        const int c = i / halves;
        const int o = (i % halves) * 2;
        const int feature = (int)blockIdx.x * Q8_TN + c;
        unsigned short value = 0;
        if (feature < n) {
            value = *reinterpret_cast<const unsigned short*>(
                packed + (unsigned long long)feature * row_bytes + offset + o);
        }
        *reinterpret_cast<unsigned short*>(dst + c * STRIDE + o) = value;
    }
}

// Stage Q8_TM rows x 256 activation codes for K step `step`.
__device__ __forceinline__ void q8_stage_codes(
    signed char (*dst)[Q8_STEP_VALUES],
    const signed char* __restrict__ codes,
    unsigned long long row_codes,
    int step,
    unsigned long long rows)
{
    for (int i = (int)threadIdx.x; i < Q8_TM * 16; i += Q8_GEMM_THREADS) {
        const int r = i >> 4;
        const int q = i & 15;
        const unsigned long long row = (unsigned long long)blockIdx.y * Q8_TM + r;
        int4 value = make_int4(0, 0, 0, 0);
        if (row < rows) {
            value = *reinterpret_cast<const int4*>(
                codes + row * row_codes + (unsigned long long)step * Q8_STEP_VALUES + q * 16);
        }
        *reinterpret_cast<int4*>(&dst[r][q * 16]) = value;
    }
}

__device__ __forceinline__ int q8_dot32_shared(const unsigned int q[8], const signed char* a) {
    const int4* a4 = reinterpret_cast<const int4*>(a);
    const int4 a0 = a4[0];
    const int4 a1 = a4[1];
    int dot = q8k_dot4((int)q[0], a0.x, 0);
    dot = q8k_dot4((int)q[1], a0.y, dot);
    dot = q8k_dot4((int)q[2], a0.z, dot);
    dot = q8k_dot4((int)q[3], a0.w, dot);
    dot = q8k_dot4((int)q[4], a1.x, dot);
    dot = q8k_dot4((int)q[5], a1.y, dot);
    dot = q8k_dot4((int)q[6], a1.z, dot);
    return q8k_dot4((int)q[7], a1.w, dot);
}

__device__ __forceinline__ unsigned int q8_shared_u32(const unsigned char* p) {
    return *reinterpret_cast<const unsigned int*>(p);
}

template<int FMT, int BLOCK_BYTES>
__device__ __forceinline__ void q8k_gemm(
    const unsigned char* __restrict__ packed,
    const signed char* __restrict__ codes,
    const float* __restrict__ scales,
    const short* __restrict__ bsums,
    const float* __restrict__ bias,
    float* __restrict__ output,
    const unsigned long long rows,
    const int n,
    const int blocks)
{
    constexpr int STRIDE = Q8Stride<BLOCK_BYTES>::bytes;
    __shared__ __align__(16) unsigned char w_s[Q8_TN * STRIDE];
    __shared__ __align__(16) signed char a_s[Q8_TM][Q8_STEP_VALUES];
    __shared__ float as_s[Q8_TM];
    __shared__ short bs_s[Q8_TM][16];

    const int col = (int)(threadIdx.x & 31u);
    const int r0 = (int)(threadIdx.x >> 5) * Q8_RPT;
    const int feature = (int)blockIdx.x * Q8_TN + col;
    const unsigned long long row_bytes = (unsigned long long)blocks * BLOCK_BYTES;
    float sum[Q8_RPT];
#pragma unroll
    for (int r = 0; r < Q8_RPT; ++r) {
        sum[r] = 0.0f;
    }

    for (int b = 0; b < blocks; ++b) {
        __syncthreads();
        q8_stage_weights<STRIDE>(
            w_s, packed, row_bytes, (unsigned long long)b * BLOCK_BYTES, BLOCK_BYTES, n);
        q8_stage_codes(a_s, codes, (unsigned long long)blocks * Q8K_QK, b, rows);
        for (int i = (int)threadIdx.x; i < Q8_TM * 16; i += Q8_GEMM_THREADS) {
            const int r = i >> 4;
            const unsigned long long row = (unsigned long long)blockIdx.y * Q8_TM + r;
            bs_s[r][i & 15] = row < rows ? bsums[(row * blocks + b) * 16 + (i & 15)] : (short)0;
            if ((i & 15) == 0) {
                as_s[r] = row < rows ? scales[row * blocks + b] : 0.0f;
            }
        }
        __syncthreads();

        const unsigned char* w = w_s + col * STRIDE;
        int scaled[Q8_RPT];
        int minimum[Q8_RPT];
#pragma unroll
        for (int r = 0; r < Q8_RPT; ++r) {
            scaled[r] = 0;
            minimum[r] = 0;
        }
        if (FMT == Q8K_FMT_Q6_K) {
            for (int l = 0; l < 8; ++l) {
                const int half = l >> 2;
                const int quarter = l & 3;
                const unsigned int low_shift = quarter < 2 ? 0u : 4u;
                const unsigned int high_shift = 2u * (unsigned int)quarter;
                const int sc0 = (signed char)w[192 + 2 * l];
                const int sc1 = (signed char)w[192 + 2 * l + 1];
                unsigned int q[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const unsigned int low =
                        (q8k_load_u32_2(w + 64 * half + 32 * (quarter & 1) + 4 * i) >> low_shift)
                        & 0x0f0f0f0fu;
                    const unsigned int high =
                        (q8k_load_u32_2(w + 128 + 32 * half + 4 * i) >> high_shift) & 0x03030303u;
                    q[i] = low | (high << 4);
                }
#pragma unroll
                for (int r = 0; r < Q8_RPT; ++r) {
                    const signed char* a = a_s[r0 + r] + 32 * l;
                    const int4* a4 = reinterpret_cast<const int4*>(a);
                    const int4 a0 = a4[0];
                    const int4 a1 = a4[1];
                    int d0 = q8k_dot4((int)q[0], a0.x, 0);
                    d0 = q8k_dot4((int)q[1], a0.y, d0);
                    d0 = q8k_dot4((int)q[2], a0.z, d0);
                    d0 = q8k_dot4((int)q[3], a0.w, d0);
                    int d1 = q8k_dot4((int)q[4], a1.x, 0);
                    d1 = q8k_dot4((int)q[5], a1.y, d1);
                    d1 = q8k_dot4((int)q[6], a1.z, d1);
                    d1 = q8k_dot4((int)q[7], a1.w, d1);
                    scaled[r] += sc0 * d0 + sc1 * d1
                        - 32 * (sc0 * (int)bs_s[r0 + r][2 * l] + sc1 * (int)bs_s[r0 + r][2 * l + 1]);
                }
            }
        } else {
            const uint4 header = make_uint4(
                q8_shared_u32(w), q8_shared_u32(w + 4), q8_shared_u32(w + 8), q8_shared_u32(w + 12));
            const int qs_offset = FMT == Q8K_FMT_Q5_K ? 48 : 16;
            for (int s = 0; s < 8; ++s) {
                int sc, mn;
                q8k_scale_min(header, s, &sc, &mn);
                const unsigned int shift = 4u * (unsigned int)(s & 1);
                unsigned int q[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    q[i] = (q8_shared_u32(w + qs_offset + 32 * (s >> 1) + 4 * i) >> shift)
                        & 0x0f0f0f0fu;
                    if (FMT == Q8K_FMT_Q5_K) {
                        q[i] |= ((q8_shared_u32(w + 16 + 4 * i) >> s) & 0x01010101u) << 4;
                    }
                }
#pragma unroll
                for (int r = 0; r < Q8_RPT; ++r) {
                    scaled[r] += sc * q8_dot32_shared(q, a_s[r0 + r] + 32 * s);
                    minimum[r] += mn * ((int)bs_s[r0 + r][2 * s] + (int)bs_s[r0 + r][2 * s + 1]);
                }
            }
        }
        if (feature < n) {
#pragma unroll
            for (int r = 0; r < Q8_RPT; ++r) {
                const float activation_scale = as_s[r0 + r];
                float result;
                if (FMT == Q8K_FMT_Q6_K) {
                    const float d = q8k_half(*reinterpret_cast<const unsigned short*>(w + 208));
                    result = __fmul_rn(__fmul_rn(activation_scale, d), (float)scaled[r]);
                } else {
                    const unsigned int dm = q8_shared_u32(w);
                    result = __fsub_rn(
                        __fmul_rn(__fmul_rn(activation_scale, q8k_half(dm)), (float)scaled[r]),
                        __fmul_rn(__fmul_rn(activation_scale, q8k_half(dm >> 16)),
                                  (float)minimum[r]));
                }
                sum[r] = __fadd_rn(sum[r], result);
            }
        }
    }
    if (feature < n) {
        const float b = bias ? bias[feature] : 0.0f;
#pragma unroll
        for (int r = 0; r < Q8_RPT; ++r) {
            const unsigned long long row = (unsigned long long)blockIdx.y * Q8_TM + r0 + r;
            if (row < rows) {
                output[row * (unsigned long long)n + feature] = __fadd_rn(sum[r], b);
            }
        }
    }
}

#define Q8K_GEMM_ENTRY(NAME, FMT, BYTES) \
extern "C" __global__ void __launch_bounds__(Q8_GEMM_THREADS) NAME( \
    const unsigned char* __restrict__ packed, \
    const signed char* __restrict__ codes, \
    const float* __restrict__ scales, \
    const short* __restrict__ bsums, \
    const float* __restrict__ bias, \
    float* __restrict__ output, \
    const unsigned long long rows, \
    const int n, \
    const int blocks) \
{ \
    q8k_gemm<FMT, BYTES>(packed, codes, scales, bsums, bias, output, rows, n, blocks); \
}

Q8K_GEMM_ENTRY(q8k_gemm_q4_k, Q8K_FMT_Q4_K, 144)
Q8K_GEMM_ENTRY(q8k_gemm_q5_k, Q8K_FMT_Q5_K, 176)
Q8K_GEMM_ENTRY(q8k_gemm_q6_k, Q8K_FMT_Q6_K, 210)

// q8_0: each K step stages eight 32-value blocks (256 values).
template<int FMT, int BLOCK_BYTES>
__device__ __forceinline__ void q8_0_gemm(
    const unsigned char* __restrict__ packed,
    const signed char* __restrict__ codes,
    const float* __restrict__ scales,
    const float* __restrict__ bias,
    float* __restrict__ output,
    unsigned int* __restrict__ status,
    const unsigned int status_override,
    const unsigned long long rows,
    const int n,
    const int blocks)
{
    constexpr int STEP_BLOCKS = Q8_STEP_VALUES / Q8_0_QK;
    constexpr int STRIDE = Q8Stride<STEP_BLOCKS * BLOCK_BYTES>::bytes;
    __shared__ __align__(16) unsigned char w_s[Q8_TN * STRIDE];
    __shared__ __align__(16) signed char a_s[Q8_TM][Q8_STEP_VALUES];
    __shared__ float as_s[Q8_TM][STEP_BLOCKS];

    const int col = (int)(threadIdx.x & 31u);
    const int r0 = (int)(threadIdx.x >> 5) * Q8_RPT;
    const int feature = (int)blockIdx.x * Q8_TN + col;
    const unsigned long long row_bytes = (unsigned long long)blocks * BLOCK_BYTES;
    // The activation code plane is padded to whole 32-value blocks, so a
    // step's staged codes beyond `blocks` are never read below.
    const unsigned long long row_codes = (unsigned long long)blocks * Q8_0_QK;
    const int steps = (blocks + STEP_BLOCKS - 1) / STEP_BLOCKS;
    float sum[Q8_RPT];
#pragma unroll
    for (int r = 0; r < Q8_RPT; ++r) {
        sum[r] = 0.0f;
    }

    for (int step = 0; step < steps; ++step) {
        const int first = step * STEP_BLOCKS;
        const int count = min(STEP_BLOCKS, blocks - first);
        __syncthreads();
        q8_stage_weights<STRIDE>(
            w_s, packed, row_bytes, (unsigned long long)first * BLOCK_BYTES,
            count * BLOCK_BYTES, n);
        for (int i = (int)threadIdx.x; i < Q8_TM * 16; i += Q8_GEMM_THREADS) {
            const int r = i >> 4;
            const int q = i & 15;
            const unsigned long long row = (unsigned long long)blockIdx.y * Q8_TM + r;
            int4 value = make_int4(0, 0, 0, 0);
            if (row < rows && q * 16 < count * Q8_0_QK) {
                value = *reinterpret_cast<const int4*>(
                    codes + row * row_codes + (unsigned long long)first * Q8_0_QK + q * 16);
            }
            *reinterpret_cast<int4*>(&a_s[r][q * 16]) = value;
        }
        for (int i = (int)threadIdx.x; i < Q8_TM * STEP_BLOCKS; i += Q8_GEMM_THREADS) {
            const int r = i / STEP_BLOCKS;
            const int j = i % STEP_BLOCKS;
            const unsigned long long row = (unsigned long long)blockIdx.y * Q8_TM + r;
            as_s[r][j] = row < rows && j < count ? scales[row * blocks + first + j] : 0.0f;
        }
        __syncthreads();

        if (feature < n) {
            for (int j = 0; j < count; ++j) {
                const unsigned char* w = w_s + col * STRIDE + j * BLOCK_BYTES;
                const float weight_scale = q8k_half(*reinterpret_cast<const unsigned short*>(w));
                if (!isfinite(weight_scale) && blockIdx.y == 0 && r0 == 0) {
                    q8_report(status, status_override, Q8_NONFINITE_WEIGHT_SCALE);
                }
                unsigned int q[8];
                int offset = 0;
                if (FMT == Q8_0_FMT_Q8_0) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        q[i] = q8k_load_u32_2(w + 2 + 4 * i);
                    }
                } else {
                    const unsigned char* qs = w + (FMT == Q8_0_FMT_Q5_0 ? 6 : 2);
                    const unsigned int qh = FMT == Q8_0_FMT_Q5_0 ? q8k_load_u32_2(w + 2) : 0u;
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const unsigned int packed4 = q8k_load_u32_2(qs + 4 * i);
                        q[i] = packed4 & 0x0f0f0f0fu;
                        q[4 + i] = (packed4 >> 4) & 0x0f0f0f0fu;
                        if (FMT == Q8_0_FMT_Q5_0) {
                            q[i] |= q8_0_spread4((qh >> (4 * i)) & 15u);
                            q[4 + i] |= q8_0_spread4((qh >> (16 + 4 * i)) & 15u);
                        }
                    }
                    offset = FMT == Q8_0_FMT_Q5_0 ? 16 : 8;
                }
#pragma unroll
                for (int r = 0; r < Q8_RPT; ++r) {
                    const signed char* a = a_s[r0 + r] + Q8_0_QK * j;
                    int dot = q8_dot32_shared(q, a);
                    if (offset != 0) {
                        const int4* a4 = reinterpret_cast<const int4*>(a);
                        const int4 a0 = a4[0];
                        const int4 a1 = a4[1];
                        int codes_sum = q8k_dot4(0x01010101, a0.x, 0);
                        codes_sum = q8k_dot4(0x01010101, a0.y, codes_sum);
                        codes_sum = q8k_dot4(0x01010101, a0.z, codes_sum);
                        codes_sum = q8k_dot4(0x01010101, a0.w, codes_sum);
                        codes_sum = q8k_dot4(0x01010101, a1.x, codes_sum);
                        codes_sum = q8k_dot4(0x01010101, a1.y, codes_sum);
                        codes_sum = q8k_dot4(0x01010101, a1.z, codes_sum);
                        codes_sum = q8k_dot4(0x01010101, a1.w, codes_sum);
                        dot -= offset * codes_sum;
                    }
                    const float result =
                        __fmul_rn((float)dot, __fmul_rn(weight_scale, as_s[r0 + r][j]));
                    sum[r] = __fadd_rn(sum[r], result);
                }
            }
        }
    }
    if (feature < n) {
        const float b = bias ? bias[feature] : 0.0f;
#pragma unroll
        for (int r = 0; r < Q8_RPT; ++r) {
            const unsigned long long row = (unsigned long long)blockIdx.y * Q8_TM + r0 + r;
            if (row < rows) {
                output[row * (unsigned long long)n + feature] = __fadd_rn(sum[r], b);
            }
        }
    }
}

#define Q8_0_GEMM_ENTRY(NAME, FMT, BYTES) \
extern "C" __global__ void __launch_bounds__(Q8_GEMM_THREADS) NAME( \
    const unsigned char* __restrict__ packed, \
    const signed char* __restrict__ codes, \
    const float* __restrict__ scales, \
    const float* __restrict__ bias, \
    float* __restrict__ output, \
    unsigned int* __restrict__ status, \
    const unsigned int status_override, \
    const unsigned long long rows, \
    const int n, \
    const int blocks) \
{ \
    q8_0_gemm<FMT, BYTES>(packed, codes, scales, bias, output, status, \
                          status_override, rows, n, blocks); \
}

Q8_0_GEMM_ENTRY(q8_0_gemm_q8_0, Q8_0_FMT_Q8_0, 34)
Q8_0_GEMM_ENTRY(q8_0_gemm_q4_0, Q8_0_FMT_Q4_0, 18)
Q8_0_GEMM_ENTRY(q8_0_gemm_q5_0, Q8_0_FMT_Q5_0, 22)

// ---------------------------------------------------------------------------
// Tensor-core tiles (sm_80+). Each K step decodes the CTA's weight blocks once
// into signed int8 tiles in shared memory (the Q4_0, Q5_0 and Q6_K offsets
// applied to the weights), and int8 mma.sync produces every sub-block's exact
// integer dot. Integer sums are order independent, and every f32 combine and
// the K-ordered fold use the same expressions as the dp4a tiles above, so
// results stay bit-identical to them and to the CPU EP. A 128-thread CTA owns
// a 64x64 output tile; warp w owns rows 32*(w>>1).. and columns 32*(w&1)..

#define Q8M_TM 64
#define Q8M_TN 64
#define Q8M_THREADS 128
// 256 codes per row plus 16 bytes: the 8 rows x 4 words of one fragment load
// fall on 32 distinct banks.
#define Q8M_PITCH 272

__device__ __forceinline__ void q8m_mma_k32(int (&d)[4], const int (&a)[4], int b0, int b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ void q8m_mma_k16(int (&d)[4], int a0, int a1, int b0) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
#endif
}

// Four signed weights at values k..k+3 (k % 4 == 0) of a q8_k super-block.
template<int FMT>
__device__ __forceinline__ unsigned int q8m_k_word(const unsigned char* __restrict__ w, int k) {
    const int s = k >> 5;
    const int i = k & 31;
    if (FMT == Q8K_FMT_Q6_K) {
        const int half = s >> 2;
        const int quarter = s & 3;
        const unsigned int low =
            (q8k_load_u32_2(w + 64 * half + 32 * (quarter & 1) + i) >> (quarter < 2 ? 0u : 4u))
            & 0x0f0f0f0fu;
        const unsigned int high =
            (q8k_load_u32_2(w + 128 + 32 * half + i) >> (2u * (unsigned int)quarter)) & 0x03030303u;
        return __vsub4(low | (high << 4), 0x20202020u);
    }
    const int qs = FMT == Q8K_FMT_Q5_K ? 48 : 16;
    unsigned int value =
        (q8k_load_u32_2(w + qs + 32 * (s >> 1) + i) >> (4u * (unsigned int)(s & 1))) & 0x0f0f0f0fu;
    if (FMT == Q8K_FMT_Q5_K) {
        value |= ((q8k_load_u32_2(w + 16 + i) >> (unsigned int)s) & 0x01010101u) << 4;
    }
    return value;
}

// Four signed weights at values k..k+3 (k % 4 == 0) of a q8_0-family block.
template<int FMT>
__device__ __forceinline__ unsigned int q8m_0_word(const unsigned char* __restrict__ w, int k) {
    if (FMT == Q8_0_FMT_Q8_0) {
        return q8k_load_u32_2(w + 2 + k);
    }
    const unsigned char* qs = w + (FMT == Q8_0_FMT_Q5_0 ? 6 : 2);
    unsigned int value = (q8k_load_u32_2(qs + (k & 15)) >> (k < 16 ? 0u : 4u)) & 0x0f0f0f0fu;
    if (FMT == Q8_0_FMT_Q5_0) {
        value |= q8_0_spread4((q8k_load_u32_2(w + 2) >> k) & 15u);
        return __vsub4(value, 0x10101010u);
    }
    return __vsub4(value, 0x08080808u);
}

// Decode one Q4_K/Q5_K super-block of Q8M_TN columns into w_s with 16-byte
// loads: each 16 quant bytes of sub-block pair j yield the low-nibble words
// of sub-block 2j and the high-nibble words of sub-block 2j + 1 (plus their
// fifth bits from qh for Q5_K), exactly the words `q8m_k_word` produces.
// Requires a 16-byte aligned bank (every block size is a multiple of 16).
template<int FMT, int BLOCK_BYTES>
__device__ __forceinline__ void q8m_k_stage_weights_vec(
    signed char* __restrict__ w_s,
    const unsigned char* __restrict__ bank,
    const unsigned long long row_bytes,
    const int b,
    const int col0,
    const int n)
{
    for (int i = (int)threadIdx.x; i < Q8M_TN * 8; i += Q8M_THREADS) {
        const int c = i >> 3;
        const int j = (i >> 1) & 3;
        const int h = i & 1;
        const int feature = col0 + c;
        uint4 low = make_uint4(0u, 0u, 0u, 0u);
        uint4 high = make_uint4(0u, 0u, 0u, 0u);
        if (feature < n) {
            const unsigned char* w = bank + (unsigned long long)feature * row_bytes
                + (unsigned long long)b * BLOCK_BYTES;
            const int qs = FMT == Q8K_FMT_Q5_K ? 48 : 16;
            const uint4 quants = *reinterpret_cast<const uint4*>(w + qs + 32 * j + 16 * h);
            low = q8k_mask(quants, 0u, 0x0f0f0f0fu);
            high = q8k_mask(quants, 4u, 0x0f0f0f0fu);
            if (FMT == Q8K_FMT_Q5_K) {
                const uint4 qh = *reinterpret_cast<const uint4*>(w + 16 + 16 * h);
                low = q8k_or(low, q8k_shl4(q8k_mask(qh, 2u * (unsigned int)j, 0x01010101u)));
                high = q8k_or(
                    high, q8k_shl4(q8k_mask(qh, 2u * (unsigned int)j + 1u, 0x01010101u)));
            }
        }
        *reinterpret_cast<uint4*>(w_s + c * Q8M_PITCH + 64 * j + 16 * h) = low;
        *reinterpret_cast<uint4*>(w_s + c * Q8M_PITCH + 64 * j + 32 + 16 * h) = high;
    }
}

// Stage Q8M_TM rows x `count` codes (a multiple of 16) from `offset`; tile row
// r reads activation row act_s[r] (negative rows stage zeros).
__device__ __forceinline__ void q8m_stage_codes(
    signed char* __restrict__ a_s,
    const signed char* __restrict__ codes,
    unsigned long long row_codes,
    unsigned long long offset,
    int count,
    const long long* act_s)
{
    for (int i = (int)threadIdx.x; i < Q8M_TM * 16; i += Q8M_THREADS) {
        const int r = i >> 4;
        const int q = i & 15;
        const long long row = act_s[r];
        int4 value = make_int4(0, 0, 0, 0);
        if (row >= 0 && q * 16 < count) {
            value = *reinterpret_cast<const int4*>(
                codes + (unsigned long long)row * row_codes + offset + q * 16);
        }
        *reinterpret_cast<int4*>(a_s + r * Q8M_PITCH + q * 16) = value;
    }
}

// Expert-sorted routes for grouped tiles; `sorted == nullptr` selects dense
// tiles. Expert e owns routes sorted[route_offsets[e] .. route_offsets[e + 1])
// and grid rows tile_offsets[e] .. tile_offsets[e + 1).
struct Q8mRoutes {
    const int* sorted;
    const int* route_offsets;
    const int* tile_offsets;
    int groups;
    int selections;
};

// Resolve the rows and weight bank of this CTA's tile: tile row r reads
// activation row act_s[r] and writes output row out_s[r] (-1 pads). Returns
// false for a grouped grid row past the last expert tile. `first_tile` marks
// the CTA that reports bank-wide weight violations.
__device__ __forceinline__ bool q8m_tile_rows(
    long long* act_s,
    long long* out_s,
    const Q8mRoutes& routes,
    const unsigned long long rows,
    const unsigned long long bank_bytes,
    const unsigned char** packed,
    bool* first_tile)
{
    const int tile = (int)blockIdx.y;
    if (routes.sorted == nullptr) {
        if (threadIdx.x < Q8M_TM) {
            const unsigned long long row = (unsigned long long)tile * Q8M_TM + threadIdx.x;
            const long long value = row < rows ? (long long)row : -1;
            act_s[threadIdx.x] = value;
            out_s[threadIdx.x] = value;
        }
        *first_tile = tile == 0;
        return true;
    }
    if (tile >= routes.tile_offsets[routes.groups]) {
        return false;
    }
    // tile_offsets[lo] <= tile < tile_offsets[hi]; empty experts repeat offsets.
    int lo = 0;
    int hi = routes.groups;
    while (hi - lo > 1) {
        const int mid = (lo + hi) >> 1;
        if (routes.tile_offsets[mid] <= tile) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    const int local = tile - routes.tile_offsets[lo];
    const int start = routes.route_offsets[lo] + local * Q8M_TM;
    const int count = min(Q8M_TM, routes.route_offsets[lo + 1] - start);
    if (threadIdx.x < Q8M_TM) {
        const int r = (int)threadIdx.x;
        const long long route = r < count ? (long long)routes.sorted[start + r] : -1;
        act_s[r] = route >= 0 ? route / routes.selections : -1;
        out_s[r] = route;
    }
    *packed += (unsigned long long)lo * bank_bytes;
    *first_tile = local == 0;
    return true;
}

// m16n8k32 A fragment: rows rb..rb+15, codes kb..kb+31.
__device__ __forceinline__ void q8m_load_a32(
    int (&a)[4], const signed char* __restrict__ a_s, int rb, int kb, int g, int t)
{
    const signed char* p = a_s + (rb + g) * Q8M_PITCH + kb + 4 * t;
    a[0] = *reinterpret_cast<const int*>(p);
    a[1] = *reinterpret_cast<const int*>(p + 8 * Q8M_PITCH);
    a[2] = *reinterpret_cast<const int*>(p + 16);
    a[3] = *reinterpret_cast<const int*>(p + 8 * Q8M_PITCH + 16);
}

template<int FMT, int BLOCK_BYTES>
__device__ __forceinline__ void q8k_mma(
    const unsigned char* __restrict__ packed,
    const signed char* __restrict__ codes,
    const float* __restrict__ scales,
    const short* __restrict__ bsums,
    const float* __restrict__ bias,
    float* __restrict__ output,
    const unsigned long long rows,
    const int n,
    const int blocks,
    const Q8mRoutes routes)
{
#if __CUDA_ARCH__ >= 800
    __shared__ long long act_s[Q8M_TM];
    __shared__ long long out_s[Q8M_TM];
    __shared__ __align__(16) signed char a_s[Q8M_TM * Q8M_PITCH];
    __shared__ __align__(16) signed char w_s[Q8M_TN * Q8M_PITCH];
    // Q4_K/Q5_K: eight 6-bit scales and minimums; Q6_K: sixteen signed scales.
    __shared__ int sc_s[Q8M_TN][16];
    // Q4_K/Q5_K minimum term sum_s mn[c][s] * bp[r][s] as exact int8 MMAs:
    // minimums are 6-bit, and each 32-code sum bp in [-4096, 4064] splits as
    // 64 * hi + lo with lo in [0, 63] and hi in [-64, 63]; a row holds
    // lo[0..8) then hi[0..8).
    __shared__ __align__(16) signed char mn8_s[Q8M_TN][8];
    __shared__ __align__(16) signed char bp8_s[Q8M_TM][16];
    __shared__ float d_s[Q8M_TN];
    __shared__ float dmin_s[Q8M_TN];
    __shared__ float as_s[Q8M_TM];

    const int lane = (int)(threadIdx.x & 31u);
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = 32 * (int)(threadIdx.x >> 6);
    const int wn = 32 * (int)((threadIdx.x >> 5) & 1u);
    const int col0 = (int)blockIdx.x * Q8M_TN;
    const unsigned long long row_bytes = (unsigned long long)blocks * BLOCK_BYTES;
    const unsigned char* bank = packed;
    bool first_tile;
    if (!q8m_tile_rows(act_s, out_s, routes, rows, (unsigned long long)n * row_bytes, &bank,
                       &first_tile)) {
        return;
    }
    __syncthreads();
    // Uniform per CTA: Q6_K blocks (210 bytes) are never 16-byte aligned.
    const bool vector_weights =
        FMT != Q8K_FMT_Q6_K && ((unsigned long long)bank & 15ull) == 0ull;
    float sum[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) sum[mi][ni][r] = 0.0f;

    for (int b = 0; b < blocks; ++b) {
        __syncthreads();
        q8m_stage_codes(
            a_s, codes, (unsigned long long)blocks * Q8K_QK, (unsigned long long)b * Q8K_QK,
            Q8K_QK, act_s);
        if (vector_weights) {
            q8m_k_stage_weights_vec<FMT, BLOCK_BYTES>(w_s, bank, row_bytes, b, col0, n);
        } else {
            for (int i = (int)threadIdx.x; i < Q8M_TN * 64; i += Q8M_THREADS) {
                const int c = i >> 6;
                const int word = i & 63;
                const int feature = col0 + c;
                unsigned int value = 0u;
                if (feature < n) {
                    value = q8m_k_word<FMT>(
                        bank + (unsigned long long)feature * row_bytes
                            + (unsigned long long)b * BLOCK_BYTES,
                        4 * word);
                }
                *reinterpret_cast<unsigned int*>(w_s + c * Q8M_PITCH + 4 * word) = value;
            }
        }
        if (threadIdx.x < Q8M_TN) {
            const int c = (int)threadIdx.x;
            const int feature = col0 + c;
            float d = 0.0f;
            float dmin = 0.0f;
            if (feature < n) {
                const unsigned char* w = bank + (unsigned long long)feature * row_bytes
                    + (unsigned long long)b * BLOCK_BYTES;
                if (FMT == Q8K_FMT_Q6_K) {
                    for (int j = 0; j < 16; ++j) {
                        sc_s[c][j] = (int)(signed char)w[192 + j];
                    }
                    d = q8k_half(*reinterpret_cast<const unsigned short*>(w + 208));
                } else {
                    const uint4 header = q8k_load_u4_2(w);
                    for (int j = 0; j < 8; ++j) {
                        int minimum;
                        q8k_scale_min(header, j, &sc_s[c][j], &minimum);
                        mn8_s[c][j] = (signed char)minimum;
                    }
                    d = q8k_half(header.x);
                    dmin = q8k_half(header.x >> 16);
                }
            } else {
                for (int j = 0; j < 16; ++j) {
                    sc_s[c][j] = 0;
                }
                for (int j = 0; j < 8; ++j) {
                    mn8_s[c][j] = 0;
                }
            }
            d_s[c] = d;
            dmin_s[c] = dmin;
        } else {
            const int r = (int)threadIdx.x - Q8M_TN;
            const long long act = act_s[r];
            const unsigned long long row = act >= 0 ? (unsigned long long)act : 0ull;
            as_s[r] = act >= 0 ? scales[row * blocks + b] : 0.0f;
            if (FMT != Q8K_FMT_Q6_K) {
                for (int s = 0; s < 8; ++s) {
                    const int bp = act >= 0
                        ? (int)bsums[(row * blocks + b) * 16 + 2 * s]
                            + (int)bsums[(row * blocks + b) * 16 + 2 * s + 1]
                        : 0;
                    bp8_s[r][s] = (signed char)(bp & 63);
                    bp8_s[r][8 + s] = (signed char)(bp >> 6);
                }
            }
        }
        __syncthreads();

        int scaled[2][4][4];
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                for (int r = 0; r < 4; ++r) scaled[mi][ni][r] = 0;
        if (FMT == Q8K_FMT_Q6_K) {
            // Sixteen 16-value scale groups: one k16 product per group.
            for (int q = 0; q < 16; ++q) {
                const int kb = 16 * q;
                int a[2][2];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    const signed char* p = a_s + (wm + 16 * mi + g) * Q8M_PITCH + kb + 4 * t;
                    a[mi][0] = *reinterpret_cast<const int*>(p);
                    a[mi][1] = *reinterpret_cast<const int*>(p + 8 * Q8M_PITCH);
                }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int cb = wn + 8 * ni;
                    const int b0 =
                        *reinterpret_cast<const int*>(w_s + (cb + g) * Q8M_PITCH + kb + 4 * t);
                    const int sc0 = sc_s[cb + 2 * t][q];
                    const int sc1 = sc_s[cb + 2 * t + 1][q];
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        int d[4] = {0, 0, 0, 0};
                        q8m_mma_k16(d, a[mi][0], a[mi][1], b0);
                        scaled[mi][ni][0] += sc0 * d[0];
                        scaled[mi][ni][1] += sc1 * d[1];
                        scaled[mi][ni][2] += sc0 * d[2];
                        scaled[mi][ni][3] += sc1 * d[3];
                    }
                }
            }
        } else {
            for (int s = 0; s < 8; ++s) {
                const int kb = 32 * s;
                int a[2][4];
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    q8m_load_a32(a[mi], a_s, wm + 16 * mi, kb, g, t);
                }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int cb = wn + 8 * ni;
                    const signed char* p = w_s + (cb + g) * Q8M_PITCH + kb + 4 * t;
                    const int b0 = *reinterpret_cast<const int*>(p);
                    const int b1 = *reinterpret_cast<const int*>(p + 16);
                    const int sc0 = sc_s[cb + 2 * t][s];
                    const int sc1 = sc_s[cb + 2 * t + 1][s];
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        int d[4] = {0, 0, 0, 0};
                        q8m_mma_k32(d, a[mi], b0, b1);
                        scaled[mi][ni][0] += sc0 * d[0];
                        scaled[mi][ni][1] += sc1 * d[1];
                        scaled[mi][ni][2] += sc0 * d[2];
                        scaled[mi][ni][3] += sc1 * d[3];
                    }
                }
            }
        }
        int minimum[2][4][4];
        if (FMT != Q8K_FMT_Q6_K) {
            int am[2][2];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                am[mi][0] = *reinterpret_cast<const int*>(&bp8_s[wm + 16 * mi + g][4 * t]);
                am[mi][1] = *reinterpret_cast<const int*>(&bp8_s[wm + 16 * mi + g + 8][4 * t]);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                // k < 8 pairs lo with the minimums, k >= 8 pairs hi.
                const int w = *reinterpret_cast<const int*>(&mn8_s[wn + 8 * ni + g][4 * (t & 1)]);
                const int b_lo = t < 2 ? w : 0;
                const int b_hi = t < 2 ? 0 : w;
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int lo[4] = {0, 0, 0, 0};
                    int hi[4] = {0, 0, 0, 0};
                    q8m_mma_k16(lo, am[mi][0], am[mi][1], b_lo);
                    q8m_mma_k16(hi, am[mi][0], am[mi][1], b_hi);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        minimum[mi][ni][r] = lo[r] + 64 * hi[r];
                    }
                }
            }
        }
#pragma unroll
        for (int mi = 0; mi < 2; ++mi)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int rr = wm + 16 * mi + g + 8 * (r >> 1);
                    const int cc = wn + 8 * ni + 2 * t + (r & 1);
                    const float activation_scale = as_s[rr];
                    float result;
                    if (FMT == Q8K_FMT_Q6_K) {
                        result = __fmul_rn(
                            __fmul_rn(activation_scale, d_s[cc]), (float)scaled[mi][ni][r]);
                    } else {
                        result = __fsub_rn(
                            __fmul_rn(__fmul_rn(activation_scale, d_s[cc]),
                                      (float)scaled[mi][ni][r]),
                            __fmul_rn(__fmul_rn(activation_scale, dmin_s[cc]),
                                      (float)minimum[mi][ni][r]));
                    }
                    sum[mi][ni][r] = __fadd_rn(sum[mi][ni][r], result);
                }
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const long long row = out_s[wm + 16 * mi + g + 8 * (r >> 1)];
                const int feature = col0 + wn + 8 * ni + 2 * t + (r & 1);
                if (row >= 0 && feature < n) {
                    output[(unsigned long long)row * (unsigned long long)n + feature] =
                        __fadd_rn(sum[mi][ni][r], bias ? bias[feature] : 0.0f);
                }
            }
#endif
}

#define Q8K_MMA_ENTRY(NAME, FMT, BYTES) \
extern "C" __global__ void __launch_bounds__(Q8M_THREADS) NAME( \
    const unsigned char* __restrict__ packed, \
    const signed char* __restrict__ codes, \
    const float* __restrict__ scales, \
    const short* __restrict__ bsums, \
    const float* __restrict__ bias, \
    float* __restrict__ output, \
    const unsigned long long rows, \
    const int n, \
    const int blocks) \
{ \
    q8k_mma<FMT, BYTES>(packed, codes, scales, bsums, bias, output, rows, n, blocks, \
                        Q8mRoutes{nullptr, nullptr, nullptr, 0, 1}); \
}

Q8K_MMA_ENTRY(q8k_mma_q4_k, Q8K_FMT_Q4_K, 144)
Q8K_MMA_ENTRY(q8k_mma_q5_k, Q8K_FMT_Q5_K, 176)
Q8K_MMA_ENTRY(q8k_mma_q6_k, Q8K_FMT_Q6_K, 210)

// q8_0 family: each K step decodes eight 32-value blocks (256 values).
template<int FMT, int BLOCK_BYTES>
__device__ __forceinline__ void q8_0_mma(
    const unsigned char* __restrict__ packed,
    const signed char* __restrict__ codes,
    const float* __restrict__ scales,
    const float* __restrict__ bias,
    float* __restrict__ output,
    unsigned int* status,
    const unsigned int status_override,
    const unsigned long long rows,
    const int n,
    const int blocks,
    const Q8mRoutes routes)
{
#if __CUDA_ARCH__ >= 800
    constexpr int STEP_BLOCKS = Q8_STEP_VALUES / Q8_0_QK;
    __shared__ long long act_s[Q8M_TM];
    __shared__ long long out_s[Q8M_TM];
    __shared__ __align__(16) signed char a_s[Q8M_TM * Q8M_PITCH];
    __shared__ __align__(16) signed char w_s[Q8M_TN * Q8M_PITCH];
    __shared__ float ws_s[Q8M_TN][STEP_BLOCKS];
    __shared__ float as_s[Q8M_TM][STEP_BLOCKS];

    const int lane = (int)(threadIdx.x & 31u);
    const int g = lane >> 2;
    const int t = lane & 3;
    const int wm = 32 * (int)(threadIdx.x >> 6);
    const int wn = 32 * (int)((threadIdx.x >> 5) & 1u);
    const int col0 = (int)blockIdx.x * Q8M_TN;
    const unsigned long long row_bytes = (unsigned long long)blocks * BLOCK_BYTES;
    const unsigned long long row_codes = (unsigned long long)blocks * Q8_0_QK;
    const unsigned char* bank = packed;
    bool first_tile;
    if (!q8m_tile_rows(act_s, out_s, routes, rows, (unsigned long long)n * row_bytes, &bank,
                       &first_tile)) {
        return;
    }
    __syncthreads();
    const int steps = (blocks + STEP_BLOCKS - 1) / STEP_BLOCKS;
    float sum[2][4][4];
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) sum[mi][ni][r] = 0.0f;

    for (int step = 0; step < steps; ++step) {
        const int first = step * STEP_BLOCKS;
        const int count = min(STEP_BLOCKS, blocks - first);
        __syncthreads();
        q8m_stage_codes(
            a_s, codes, row_codes, (unsigned long long)first * Q8_0_QK, count * Q8_0_QK, act_s);
        for (int i = (int)threadIdx.x; i < Q8M_TN * 64; i += Q8M_THREADS) {
            const int c = i >> 6;
            const int word = i & 63;
            const int j = word >> 3;
            const int feature = col0 + c;
            unsigned int value = 0u;
            if (feature < n && j < count) {
                value = q8m_0_word<FMT>(
                    bank + (unsigned long long)feature * row_bytes
                        + (unsigned long long)(first + j) * BLOCK_BYTES,
                    4 * (word & 7));
            }
            *reinterpret_cast<unsigned int*>(w_s + c * Q8M_PITCH + 4 * word) = value;
        }
        for (int i = (int)threadIdx.x; i < Q8M_TN * STEP_BLOCKS; i += Q8M_THREADS) {
            const int c = i / STEP_BLOCKS;
            const int j = i % STEP_BLOCKS;
            const int feature = col0 + c;
            float weight_scale = 0.0f;
            if (feature < n && j < count) {
                weight_scale = q8k_half(*reinterpret_cast<const unsigned short*>(
                    bank + (unsigned long long)feature * row_bytes
                        + (unsigned long long)(first + j) * BLOCK_BYTES));
                if (!isfinite(weight_scale) && first_tile) {
                    q8_report(status, status_override, Q8_NONFINITE_WEIGHT_SCALE);
                }
            }
            ws_s[c][j] = weight_scale;
        }
        for (int i = (int)threadIdx.x; i < Q8M_TM * STEP_BLOCKS; i += Q8M_THREADS) {
            const int r = i / STEP_BLOCKS;
            const int j = i % STEP_BLOCKS;
            const long long row = act_s[r];
            as_s[r][j] = row >= 0 && j < count
                ? scales[(unsigned long long)row * blocks + first + j]
                : 0.0f;
        }
        __syncthreads();

        for (int j = 0; j < count; ++j) {
            const int kb = Q8_0_QK * j;
            int a[2][4];
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                q8m_load_a32(a[mi], a_s, wm + 16 * mi, kb, g, t);
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int cb = wn + 8 * ni;
                const signed char* p = w_s + (cb + g) * Q8M_PITCH + kb + 4 * t;
                const int b0 = *reinterpret_cast<const int*>(p);
                const int b1 = *reinterpret_cast<const int*>(p + 16);
#pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int d[4] = {0, 0, 0, 0};
                    q8m_mma_k32(d, a[mi], b0, b1);
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int rr = wm + 16 * mi + g + 8 * (r >> 1);
                        const int cc = cb + 2 * t + (r & 1);
                        const float result =
                            __fmul_rn((float)d[r], __fmul_rn(ws_s[cc][j], as_s[rr][j]));
                        sum[mi][ni][r] = __fadd_rn(sum[mi][ni][r], result);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int mi = 0; mi < 2; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const long long row = out_s[wm + 16 * mi + g + 8 * (r >> 1)];
                const int feature = col0 + wn + 8 * ni + 2 * t + (r & 1);
                if (row >= 0 && feature < n) {
                    output[(unsigned long long)row * (unsigned long long)n + feature] =
                        __fadd_rn(sum[mi][ni][r], bias ? bias[feature] : 0.0f);
                }
            }
#endif
}

#define Q8_0_MMA_ENTRY(NAME, FMT, BYTES) \
extern "C" __global__ void __launch_bounds__(Q8M_THREADS) NAME( \
    const unsigned char* __restrict__ packed, \
    const signed char* __restrict__ codes, \
    const float* __restrict__ scales, \
    const float* __restrict__ bias, \
    float* __restrict__ output, \
    unsigned int* __restrict__ status, \
    const unsigned int status_override, \
    const unsigned long long rows, \
    const int n, \
    const int blocks) \
{ \
    q8_0_mma<FMT, BYTES>(packed, codes, scales, bias, output, status, \
                         status_override, rows, n, blocks, \
                         Q8mRoutes{nullptr, nullptr, nullptr, 0, 1}); \
}

Q8_0_MMA_ENTRY(q8_0_mma_q8_0, Q8_0_FMT_Q8_0, 34)
Q8_0_MMA_ENTRY(q8_0_mma_q4_0, Q8_0_FMT_Q4_0, 18)
Q8_0_MMA_ENTRY(q8_0_mma_q5_0, Q8_0_FMT_Q5_0, 22)

// ---------------------------------------------------------------------------
// Pipelined tensor-core tiles for q8_k formats (sm_80+). 256 threads; warp w
// owns a (16 * MI) x 32 output tile at rows (w >> 2) * 16 * MI and columns
// (w & 3) * 32, so a CTA covers 32 * MI rows by Q8G_TN columns. A K step is
// half a super-block (Q8G_STEP values). While a step's MMAs run, the next
// step's activation codes stream into the other shared buffer with cp.async
// and its weight bytes are already in registers; they are decoded after the
// MMAs. Integer dots, scale products and the per-super-block f32 fold are
// exactly those of `q8k_mma`, so results stay bit-identical to it and to the
// CPU EP.

#define Q8G_TN 128
#define Q8G_THREADS 256
#define Q8G_STEP 128
// 128 codes per row plus 16 bytes: fragment rows g = 0..7 start 36 words
// apart (banks 4g), so one fragment load touches 32 distinct banks.
#define Q8G_PITCH 144

__device__ __forceinline__ void q8g_cp_async16(void* smem, const void* gmem, int src_bytes) {
#if __CUDA_ARCH__ >= 800
    const unsigned int dst = (unsigned int)__cvta_generic_to_shared(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(dst), "l"(gmem), "r"(src_bytes) : "memory");
#endif
}

__device__ __forceinline__ void q8g_cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void q8g_cp_async_wait_all() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
}

__device__ __forceinline__ uint4 q8g_vsub4(uint4 v, unsigned int bias) {
    return make_uint4(__vsub4(v.x, bias), __vsub4(v.y, bias), __vsub4(v.z, bias),
                      __vsub4(v.w, bias));
}

// Stream TM rows x `bytes` codes (a multiple of 16, at most Q8G_STEP) from
// `offset` of each activation row into a_s; padded rows and the tail stage
// zeros.
template<int TM>
__device__ __forceinline__ void q8g_stage_codes(
    signed char* __restrict__ a_s,
    const signed char* __restrict__ codes,
    const unsigned long long row_codes,
    const unsigned long long offset,
    const int bytes,
    const long long* __restrict__ act_s)
{
    for (int i = (int)threadIdx.x; i < TM * (Q8G_STEP / 16); i += Q8G_THREADS) {
        const int r = i >> 3;
        const int q = i & 7;
        const long long row = act_s[r];
        const bool valid = row >= 0 && q * 16 < bytes;
        const signed char* src = valid
            ? codes + (unsigned long long)row * row_codes + offset + q * 16
            : codes;
        q8g_cp_async16(a_s + r * Q8G_PITCH + q * 16, src, valid ? 16 : 0);
    }
    q8g_cp_async_commit();
}

// m16n8k32 A fragment from a Q8G_PITCH tile: rows rb..rb+15, codes kb..kb+31.
__device__ __forceinline__ void q8g_load_a32(
    int (&a)[4], const signed char* __restrict__ a_s, int rb, int kb, int g, int t)
{
    const signed char* p = a_s + (rb + g) * Q8G_PITCH + kb + 4 * t;
    a[0] = *reinterpret_cast<const int*>(p);
    a[1] = *reinterpret_cast<const int*>(p + 8 * Q8G_PITCH);
    a[2] = *reinterpret_cast<const int*>(p + 16);
    a[3] = *reinterpret_cast<const int*>(p + 8 * Q8G_PITCH + 16);
}

// One K step's raw weight bytes for this thread's two decode tasks and, on a
// super-block's first half, its column header (threads < Q8G_TN) or row
// scales (threads Q8G_TN .. Q8G_TN + TM).
struct Q8gKRaw {
    uint4 q[2];
    uint4 h[2];
    uint4 header;
    unsigned int d6;
    float row_scale;
    int4 row_bsums[2];
};

template<int FMT, int BLOCK_BYTES, int TM>
__device__ __forceinline__ void q8g_k_fetch(
    Q8gKRaw& raw,
    const unsigned char* __restrict__ bank,
    const unsigned long long row_bytes,
    const float* __restrict__ scales,
    const short* __restrict__ bsums,
    const long long* __restrict__ act_s,
    const int step,
    const int blocks,
    const int col0,
    const int n)
{
    const int b = step >> 1;
    const int hlf = step & 1;
    const int tid = (int)threadIdx.x;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int task = tid + u * Q8G_THREADS;
        const int feature = col0 + (task >> 2);
        const int p = (task >> 1) & 1;
        const int lo = task & 1;
        raw.q[u] = make_uint4(0u, 0u, 0u, 0u);
        raw.h[u] = make_uint4(0u, 0u, 0u, 0u);
        if (feature < n) {
            const unsigned char* w =
                bank + (unsigned long long)feature * row_bytes + (unsigned long long)b * BLOCK_BYTES;
            if (FMT == Q8K_FMT_Q6_K) {
                raw.q[u] = q8k_load_u4_2(w + 64 * hlf + 32 * p + 16 * lo);
                raw.h[u] = q8k_load_u4_2(w + 128 + 32 * hlf + 16 * lo);
            } else {
                const int qs = FMT == Q8K_FMT_Q5_K ? 48 : 16;
                raw.q[u] = *reinterpret_cast<const uint4*>(w + qs + 32 * (2 * hlf + p) + 16 * lo);
                if (FMT == Q8K_FMT_Q5_K) {
                    raw.h[u] = *reinterpret_cast<const uint4*>(w + 16 + 16 * lo);
                }
            }
        }
    }
    if (hlf != 0) {
        return;
    }
    if (tid < Q8G_TN) {
        const int feature = col0 + tid;
        raw.header = make_uint4(0u, 0u, 0u, 0u);
        raw.d6 = 0u;
        if (feature < n) {
            const unsigned char* w =
                bank + (unsigned long long)feature * row_bytes + (unsigned long long)b * BLOCK_BYTES;
            if (FMT == Q8K_FMT_Q6_K) {
                raw.header = q8k_load_u4_2(w + 192);
                raw.d6 = *reinterpret_cast<const unsigned short*>(w + 208);
            } else {
                raw.header = *reinterpret_cast<const uint4*>(w);
            }
        }
    } else if (tid - Q8G_TN < TM) {
        const long long act = act_s[tid - Q8G_TN];
        raw.row_scale = 0.0f;
        raw.row_bsums[0] = make_int4(0, 0, 0, 0);
        raw.row_bsums[1] = make_int4(0, 0, 0, 0);
        if (act >= 0) {
            const unsigned long long index = (unsigned long long)act * blocks + b;
            raw.row_scale = scales[index];
            if (FMT != Q8K_FMT_Q6_K) {
                const int4* pair = reinterpret_cast<const int4*>(bsums + index * 16);
                raw.row_bsums[0] = pair[0];
                raw.row_bsums[1] = pair[1];
            }
        }
    }
}

// Signed 32-code sum s of a row's q8_K bsums (16 shorts in two int4).
__device__ __forceinline__ int q8g_pair_sum(const int4 (&bsums)[2], int s) {
    const int4 v = bsums[s >> 2];
    const int word = (s & 3) == 0 ? v.x : (s & 3) == 1 ? v.y : (s & 3) == 2 ? v.z : v.w;
    return (int)(short)(word & 0xffff) + (int)(short)(word >> 16);
}

template<int FMT, int TM>
__device__ __forceinline__ void q8g_k_store(
    const Q8gKRaw& raw,
    signed char* __restrict__ w_s,
    signed char (*__restrict__ sc_s)[16],
    signed char (*__restrict__ mn8_s)[8],
    signed char (*__restrict__ bp8_s)[16],
    float* __restrict__ d_s,
    float* __restrict__ dmin_s,
    float* __restrict__ as_s,
    const int step)
{
    const int hlf = step & 1;
    const int tid = (int)threadIdx.x;
#pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int task = tid + u * Q8G_THREADS;
        const int c = task >> 2;
        const int p = (task >> 1) & 1;
        const int lo = task & 1;
        signed char* row = w_s + c * Q8G_PITCH;
        if (FMT == Q8K_FMT_Q6_K) {
            // Local quarters p and p + 2 share these ql bytes (low and high
            // nibbles) and these qh bytes (bit pairs 2p and 2p + 4).
            const uint4 first = q8g_vsub4(
                q8k_or(q8k_mask(raw.q[u], 0u, 0x0f0f0f0fu),
                       q8k_shl4(q8k_mask(raw.h[u], 2u * (unsigned int)p, 0x03030303u))),
                0x20202020u);
            const uint4 second = q8g_vsub4(
                q8k_or(q8k_mask(raw.q[u], 4u, 0x0f0f0f0fu),
                       q8k_shl4(q8k_mask(raw.h[u], 2u * (unsigned int)p + 4u, 0x03030303u))),
                0x20202020u);
            *reinterpret_cast<uint4*>(row + 32 * p + 16 * lo) = first;
            *reinterpret_cast<uint4*>(row + 32 * (p + 2) + 16 * lo) = second;
        } else {
            uint4 low = q8k_mask(raw.q[u], 0u, 0x0f0f0f0fu);
            uint4 high = q8k_mask(raw.q[u], 4u, 0x0f0f0f0fu);
            if (FMT == Q8K_FMT_Q5_K) {
                const unsigned int j = 2u * (unsigned int)hlf + (unsigned int)p;
                low = q8k_or(low, q8k_shl4(q8k_mask(raw.h[u], 2u * j, 0x01010101u)));
                high = q8k_or(high, q8k_shl4(q8k_mask(raw.h[u], 2u * j + 1u, 0x01010101u)));
            }
            *reinterpret_cast<uint4*>(row + 64 * p + 16 * lo) = low;
            *reinterpret_cast<uint4*>(row + 64 * p + 32 + 16 * lo) = high;
        }
    }
    if (hlf != 0) {
        return;
    }
    if (tid < Q8G_TN) {
        const int c = tid;
        if (FMT == Q8K_FMT_Q6_K) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                sc_s[c][j] = (signed char)q8k_byte(raw.header, j);
            }
            d_s[c] = q8k_half(raw.d6);
            dmin_s[c] = 0.0f;
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int scale;
                int minimum;
                q8k_scale_min(raw.header, j, &scale, &minimum);
                sc_s[c][j] = (signed char)scale;
                mn8_s[c][j] = (signed char)minimum;
            }
            d_s[c] = q8k_half(raw.header.x);
            dmin_s[c] = q8k_half(raw.header.x >> 16);
        }
    } else if (tid - Q8G_TN < TM) {
        const int r = tid - Q8G_TN;
        as_s[r] = raw.row_scale;
        if (FMT != Q8K_FMT_Q6_K) {
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int bp = q8g_pair_sum(raw.row_bsums, s);
                bp8_s[r][s] = (signed char)(bp & 63);
                bp8_s[r][8 + s] = (signed char)(bp >> 6);
            }
        }
    }
}

template<int FMT, int BLOCK_BYTES, int MI, bool GROUPED>
__device__ __forceinline__ void q8g_k(
    const unsigned char* __restrict__ packed,
    const signed char* __restrict__ codes,
    const float* __restrict__ scales,
    const short* __restrict__ bsums,
    const float* __restrict__ bias,
    float* __restrict__ output,
    const unsigned long long rows,
    const int n,
    const int blocks,
    const Q8mRoutes routes)
{
#if __CUDA_ARCH__ >= 800
    constexpr int TM = 32 * MI;
    // Grouped grid rows follow `q8_route_scan`'s Q8M_TM-route tiles.
    static_assert(!GROUPED || TM == Q8M_TM, "grouped pipelined tiles are Q8M_TM rows");
    extern __shared__ __align__(16) signed char q8g_dynamic[];
    signed char* w_s = q8g_dynamic + 2 * TM * Q8G_PITCH;
    __shared__ long long act_s[TM];
    __shared__ long long out_s[GROUPED ? TM : 1];
    __shared__ signed char sc_s[Q8G_TN][16];
    // The Q4_K/Q5_K minimum term as exact int8 MMAs; see `q8k_mma`.
    __shared__ __align__(16) signed char mn8_s[Q8G_TN][8];
    __shared__ __align__(16) signed char bp8_s[TM][16];
    __shared__ float d_s[Q8G_TN];
    __shared__ float dmin_s[Q8G_TN];
    __shared__ float as_s[TM];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp = tid >> 5;
    const int wm = (warp >> 2) * 16 * MI;
    const int wn = (warp & 3) * 32;
    const int col0 = (int)blockIdx.x * Q8G_TN;
    const unsigned long long row0 = (unsigned long long)blockIdx.y * TM;
    const unsigned long long row_bytes = (unsigned long long)blocks * BLOCK_BYTES;
    const unsigned long long row_codes = (unsigned long long)blocks * Q8K_QK;
    const unsigned char* bank = packed;
    if (GROUPED) {
        bool first_tile;
        if (!q8m_tile_rows(act_s, out_s, routes, 0ull, (unsigned long long)n * row_bytes, &bank,
                           &first_tile)) {
            return;
        }
    } else if (tid < TM) {
        const unsigned long long row = row0 + tid;
        act_s[tid] = row < rows ? (long long)row : -1;
    }
    __syncthreads();

    float sum[MI][4][4];
    int scaled[MI][4][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                sum[mi][ni][r] = 0.0f;
                scaled[mi][ni][r] = 0;
            }

    const int steps = 2 * blocks;
    Q8gKRaw raw;
    q8g_stage_codes<TM>(q8g_dynamic, codes, row_codes, 0ull, Q8G_STEP, act_s);
    q8g_k_fetch<FMT, BLOCK_BYTES, TM>(raw, bank, row_bytes, scales, bsums, act_s, 0, blocks,
                                      col0, n);
    q8g_k_store<FMT, TM>(raw, w_s, sc_s, mn8_s, bp8_s, d_s, dmin_s, as_s, 0);
    q8g_cp_async_wait_all();
    __syncthreads();

    for (int step = 0; step < steps; ++step) {
        const int hlf = step & 1;
        const signed char* a_s = q8g_dynamic + (step & 1) * TM * Q8G_PITCH;
        if (step + 1 < steps) {
            q8g_stage_codes<TM>(q8g_dynamic + ((step + 1) & 1) * TM * Q8G_PITCH, codes,
                                row_codes, (unsigned long long)(step + 1) * Q8G_STEP, Q8G_STEP,
                                act_s);
            q8g_k_fetch<FMT, BLOCK_BYTES, TM>(raw, bank, row_bytes, scales, bsums, act_s,
                                              step + 1, blocks, col0, n);
        }
        if (hlf == 0) {
#pragma unroll
            for (int mi = 0; mi < MI; ++mi)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                    for (int r = 0; r < 4; ++r) scaled[mi][ni][r] = 0;
        }
        if (FMT == Q8K_FMT_Q6_K) {
            // Eight 16-value scale groups per step: one k16 product per group.
#pragma unroll
            for (int ql = 0; ql < 8; ++ql) {
                const int kb = 16 * ql;
                const int q = 8 * hlf + ql;
                int a[MI][2];
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    const signed char* p = a_s + (wm + 16 * mi + g) * Q8G_PITCH + kb + 4 * t;
                    a[mi][0] = *reinterpret_cast<const int*>(p);
                    a[mi][1] = *reinterpret_cast<const int*>(p + 8 * Q8G_PITCH);
                }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int cb = wn + 8 * ni;
                    const int b0 =
                        *reinterpret_cast<const int*>(w_s + (cb + g) * Q8G_PITCH + kb + 4 * t);
                    const int sc0 = sc_s[cb + 2 * t][q];
                    const int sc1 = sc_s[cb + 2 * t + 1][q];
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        int d[4] = {0, 0, 0, 0};
                        q8m_mma_k16(d, a[mi][0], a[mi][1], b0);
                        scaled[mi][ni][0] += sc0 * d[0];
                        scaled[mi][ni][1] += sc1 * d[1];
                        scaled[mi][ni][2] += sc0 * d[2];
                        scaled[mi][ni][3] += sc1 * d[3];
                    }
                }
            }
        } else {
#pragma unroll
            for (int sl = 0; sl < 4; ++sl) {
                const int kb = 32 * sl;
                const int s = 4 * hlf + sl;
                int a[MI][4];
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    q8g_load_a32(a[mi], a_s, wm + 16 * mi, kb, g, t);
                }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int cb = wn + 8 * ni;
                    const signed char* p = w_s + (cb + g) * Q8G_PITCH + kb + 4 * t;
                    const int b0 = *reinterpret_cast<const int*>(p);
                    const int b1 = *reinterpret_cast<const int*>(p + 16);
                    const int sc0 = sc_s[cb + 2 * t][s];
                    const int sc1 = sc_s[cb + 2 * t + 1][s];
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        int d[4] = {0, 0, 0, 0};
                        q8m_mma_k32(d, a[mi], b0, b1);
                        scaled[mi][ni][0] += sc0 * d[0];
                        scaled[mi][ni][1] += sc1 * d[1];
                        scaled[mi][ni][2] += sc0 * d[2];
                        scaled[mi][ni][3] += sc1 * d[3];
                    }
                }
            }
        }
        if (hlf == 1) {
            int am[MI][2];
            if (FMT != Q8K_FMT_Q6_K) {
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    am[mi][0] = *reinterpret_cast<const int*>(&bp8_s[wm + 16 * mi + g][4 * t]);
                    am[mi][1] =
                        *reinterpret_cast<const int*>(&bp8_s[wm + 16 * mi + g + 8][4 * t]);
                }
            }
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int b_lo = 0;
                int b_hi = 0;
                if (FMT != Q8K_FMT_Q6_K) {
                    // k < 8 pairs lo with the minimums, k >= 8 pairs hi.
                    const int w =
                        *reinterpret_cast<const int*>(&mn8_s[wn + 8 * ni + g][4 * (t & 1)]);
                    b_lo = t < 2 ? w : 0;
                    b_hi = t < 2 ? 0 : w;
                }
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    int lo[4] = {0, 0, 0, 0};
                    int hi[4] = {0, 0, 0, 0};
                    if (FMT != Q8K_FMT_Q6_K) {
                        q8m_mma_k16(lo, am[mi][0], am[mi][1], b_lo);
                        q8m_mma_k16(hi, am[mi][0], am[mi][1], b_hi);
                    }
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int rr = wm + 16 * mi + g + 8 * (r >> 1);
                        const int cc = wn + 8 * ni + 2 * t + (r & 1);
                        const float activation_scale = as_s[rr];
                        float result;
                        if (FMT == Q8K_FMT_Q6_K) {
                            result = __fmul_rn(__fmul_rn(activation_scale, d_s[cc]),
                                               (float)scaled[mi][ni][r]);
                        } else {
                            result = __fsub_rn(
                                __fmul_rn(__fmul_rn(activation_scale, d_s[cc]),
                                          (float)scaled[mi][ni][r]),
                                __fmul_rn(__fmul_rn(activation_scale, dmin_s[cc]),
                                          (float)(lo[r] + 64 * hi[r])));
                        }
                        sum[mi][ni][r] = __fadd_rn(sum[mi][ni][r], result);
                    }
                }
            }
        }
        __syncthreads();
        if (step + 1 < steps) {
            q8g_k_store<FMT, TM>(raw, w_s, sc_s, mn8_s, bp8_s, d_s, dmin_s, as_s, step + 1);
        }
        q8g_cp_async_wait_all();
        __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int local = wm + 16 * mi + g + 8 * (r >> 1);
                const int feature = col0 + wn + 8 * ni + 2 * t + (r & 1);
                const unsigned long long row = row0 + local;
                const long long out = GROUPED ? out_s[local] : (row < rows ? (long long)row : -1);
                if (out >= 0 && feature < n) {
                    output[(unsigned long long)out * n + feature] =
                        __fadd_rn(sum[mi][ni][r], bias ? bias[feature] : 0.0f);
                }
            }
#endif
}

#define Q8G_K_ENTRY(NAME, FMT, BYTES, MI, MIN_BLOCKS) \
extern "C" __global__ void __launch_bounds__(Q8G_THREADS, MIN_BLOCKS) NAME( \
    const unsigned char* __restrict__ packed, \
    const signed char* __restrict__ codes, \
    const float* __restrict__ scales, \
    const short* __restrict__ bsums, \
    const float* __restrict__ bias, \
    float* __restrict__ output, \
    const unsigned long long rows, \
    const int n, \
    const int blocks) \
{ \
    q8g_k<FMT, BYTES, MI, false>(packed, codes, scales, bsums, bias, output, rows, n, blocks, \
                                 Q8mRoutes{nullptr, nullptr, nullptr, 0, 1}); \
}

Q8G_K_ENTRY(q8g_q4_k_m4, Q8K_FMT_Q4_K, 144, 4, 1)
Q8G_K_ENTRY(q8g_q5_k_m4, Q8K_FMT_Q5_K, 176, 4, 1)
Q8G_K_ENTRY(q8g_q6_k_m4, Q8K_FMT_Q6_K, 210, 4, 1)
Q8G_K_ENTRY(q8g_q4_k_m2, Q8K_FMT_Q4_K, 144, 2, 2)
Q8G_K_ENTRY(q8g_q5_k_m2, Q8K_FMT_Q5_K, 176, 2, 2)
Q8G_K_ENTRY(q8g_q6_k_m2, Q8K_FMT_Q6_K, 210, 2, 2)

// Pipelined tensor-core tiles for the q8_0 family, with the CTA and warp
// layout of `q8g_k`. A K step is four 32-value blocks; each thread fetches two
// consecutive blocks of one column with 4-byte loads (the bank must be 4-byte
// aligned and hold an even number of blocks per row). Each block is folded as
// in `q8_0_mma`: d * (weight scale * activation scale), added in K order.
#define Q8G0_STEP_BLOCKS 4

// Exact float of |v| < 2^22 without the reduced-rate integer conversion.
__device__ __forceinline__ float q8g_exact_float(int v) {
    return __fsub_rn(__int_as_float(0x4b400000 + v), 12582912.0f);
}

template<int BYTES>
struct Q8g0Raw {
    unsigned int w[BYTES / 2];
    float act_scale[2];
};

// The 4 bytes at even byte offset `off` of a word-aligned chunk.
template<int N>
__device__ __forceinline__ unsigned int q8g_word_at(const unsigned int (&w)[N], int off) {
    return (off & 3) == 0 ? w[off >> 2] : __funnelshift_r(w[off >> 2], w[(off >> 2) + 1], 16);
}

template<int BYTES, int TM>
__device__ __forceinline__ void q8g_0_fetch(
    Q8g0Raw<BYTES>& raw,
    const unsigned char* __restrict__ bank,
    const unsigned long long row_bytes,
    const float* __restrict__ scales,
    const long long* __restrict__ act_s,
    const int step,
    const int blocks,
    const int col0,
    const int n)
{
    const int tid = (int)threadIdx.x;
    const int first = step * Q8G0_STEP_BLOCKS;
    const int c = tid >> 1;
    const int block = first + 2 * (tid & 1);
    const int feature = col0 + c;
    if (feature < n && block < blocks) {
        const unsigned int* src = reinterpret_cast<const unsigned int*>(
            bank + (unsigned long long)feature * row_bytes + (unsigned long long)block * BYTES);
#pragma unroll
        for (int i = 0; i < BYTES / 2; ++i) raw.w[i] = src[i];
    } else {
#pragma unroll
        for (int i = 0; i < BYTES / 2; ++i) raw.w[i] = 0u;
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int i = tid + e * Q8G_THREADS;
        float value = 0.0f;
        if (i < TM * Q8G0_STEP_BLOCKS) {
            const long long row = act_s[i >> 2];
            const int b = first + (i & 3);
            if (row >= 0 && b < blocks) {
                value = scales[(unsigned long long)row * blocks + b];
            }
        }
        raw.act_scale[e] = value;
    }
}

template<int FMT, int BYTES, int TM>
__device__ __forceinline__ void q8g_0_store(
    const Q8g0Raw<BYTES>& raw,
    signed char* __restrict__ w_s,
    float (*ws_s)[Q8G0_STEP_BLOCKS],
    float (*as_s)[Q8G0_STEP_BLOCKS],
    const int step,
    const int blocks,
    const int col0,
    const int n,
    unsigned int* status,
    const unsigned int status_override)
{
    const int tid = (int)threadIdx.x;
    const int c = tid >> 1;
    const int pair = 2 * (tid & 1);
    const bool valid = col0 + c < n && step * Q8G0_STEP_BLOCKS + pair < blocks;
#pragma unroll
    for (int b = 0; b < 2; ++b) {
        const int ob = b * BYTES;
        const unsigned int half_word = q8g_word_at(raw.w, ob);
        const float weight_scale = valid ? q8k_half(half_word & 0xffffu) : 0.0f;
        if (valid && !isfinite(weight_scale) && blockIdx.y == 0) {
            q8_report(status, status_override, Q8_NONFINITE_WEIGHT_SCALE);
        }
        ws_s[c][pair + b] = weight_scale;
        unsigned int v[8];
        if (FMT == Q8_0_FMT_Q8_0) {
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = q8g_word_at(raw.w, ob + 2 + 4 * i);
        } else {
            const int qs = ob + (FMT == Q8_0_FMT_Q5_0 ? 6 : 2);
            const unsigned int qh = FMT == Q8_0_FMT_Q5_0 ? q8g_word_at(raw.w, ob + 2) : 0u;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const unsigned int q = q8g_word_at(raw.w, qs + 4 * i);
                unsigned int lo = q & 0x0f0f0f0fu;
                unsigned int hi = (q >> 4) & 0x0f0f0f0fu;
                if (FMT == Q8_0_FMT_Q5_0) {
                    lo |= q8_0_spread4((qh >> (4 * i)) & 15u);
                    hi |= q8_0_spread4((qh >> (16 + 4 * i)) & 15u);
                }
                const unsigned int bias = FMT == Q8_0_FMT_Q5_0 ? 0x10101010u : 0x08080808u;
                v[i] = __vsub4(lo, bias);
                v[4 + i] = __vsub4(hi, bias);
            }
        }
        if (!valid) {
#pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = 0u;
        }
        uint4* dst = reinterpret_cast<uint4*>(w_s + c * Q8G_PITCH + 32 * (pair + b));
        dst[0] = make_uint4(v[0], v[1], v[2], v[3]);
        dst[1] = make_uint4(v[4], v[5], v[6], v[7]);
    }
#pragma unroll
    for (int e = 0; e < 2; ++e) {
        const int i = tid + e * Q8G_THREADS;
        if (i < TM * Q8G0_STEP_BLOCKS) {
            as_s[i >> 2][i & 3] = raw.act_scale[e];
        }
    }
}

template<int FMT, int BYTES, int MI>
__device__ __forceinline__ void q8g_0(
    const unsigned char* __restrict__ packed,
    const signed char* __restrict__ codes,
    const float* __restrict__ scales,
    const float* __restrict__ bias,
    float* __restrict__ output,
    unsigned int* status,
    const unsigned int status_override,
    const unsigned long long rows,
    const int n,
    const int blocks)
{
#if __CUDA_ARCH__ >= 800
    constexpr int TM = 32 * MI;
    extern __shared__ __align__(16) signed char q8g_dynamic[];
    signed char* w_s = q8g_dynamic + 2 * TM * Q8G_PITCH;
    __shared__ long long act_s[TM];
    __shared__ float ws_s[Q8G_TN][Q8G0_STEP_BLOCKS];
    __shared__ float as_s[TM][Q8G0_STEP_BLOCKS];

    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int warp = tid >> 5;
    const int wm = (warp >> 2) * 16 * MI;
    const int wn = (warp & 3) * 32;
    const int col0 = (int)blockIdx.x * Q8G_TN;
    const unsigned long long row0 = (unsigned long long)blockIdx.y * TM;
    const unsigned long long row_bytes = (unsigned long long)blocks * BYTES;
    const unsigned long long row_codes = (unsigned long long)blocks * Q8_0_QK;
    if (tid < TM) {
        const unsigned long long row = row0 + tid;
        act_s[tid] = row < rows ? (long long)row : -1;
    }
    __syncthreads();

    float sum[MI][4][4];
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) sum[mi][ni][r] = 0.0f;

    const int steps = (blocks + Q8G0_STEP_BLOCKS - 1) / Q8G0_STEP_BLOCKS;
    Q8g0Raw<BYTES> raw;
    q8g_stage_codes<TM>(q8g_dynamic, codes, row_codes, 0ull,
                        min(Q8G0_STEP_BLOCKS, blocks) * Q8_0_QK, act_s);
    q8g_0_fetch<BYTES, TM>(raw, packed, row_bytes, scales, act_s, 0, blocks, col0, n);
    q8g_0_store<FMT, BYTES, TM>(raw, w_s, ws_s, as_s, 0, blocks, col0, n, status,
                                status_override);
    q8g_cp_async_wait_all();
    __syncthreads();

    for (int step = 0; step < steps; ++step) {
        const signed char* a_s = q8g_dynamic + (step & 1) * TM * Q8G_PITCH;
        const int count = min(Q8G0_STEP_BLOCKS, blocks - step * Q8G0_STEP_BLOCKS);
        if (step + 1 < steps) {
            const int next = (step + 1) * Q8G0_STEP_BLOCKS;
            q8g_stage_codes<TM>(q8g_dynamic + ((step + 1) & 1) * TM * Q8G_PITCH, codes,
                                row_codes, (unsigned long long)next * Q8_0_QK,
                                min(Q8G0_STEP_BLOCKS, blocks - next) * Q8_0_QK, act_s);
            q8g_0_fetch<BYTES, TM>(raw, packed, row_bytes, scales, act_s, step + 1, blocks,
                                   col0, n);
        }
#pragma unroll
        for (int j = 0; j < Q8G0_STEP_BLOCKS; ++j) {
            if (j < count) {
                const int kb = Q8_0_QK * j;
                int a[MI][4];
                float as[MI][2];
#pragma unroll
                for (int mi = 0; mi < MI; ++mi) {
                    q8g_load_a32(a[mi], a_s, wm + 16 * mi, kb, g, t);
                    as[mi][0] = as_s[wm + 16 * mi + g][j];
                    as[mi][1] = as_s[wm + 16 * mi + g + 8][j];
                }
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    const int cb = wn + 8 * ni;
                    const signed char* p = w_s + (cb + g) * Q8G_PITCH + kb + 4 * t;
                    const int b0 = *reinterpret_cast<const int*>(p);
                    const int b1 = *reinterpret_cast<const int*>(p + 16);
                    const float ws0 = ws_s[cb + 2 * t][j];
                    const float ws1 = ws_s[cb + 2 * t + 1][j];
#pragma unroll
                    for (int mi = 0; mi < MI; ++mi) {
                        int d[4] = {0, 0, 0, 0};
                        q8m_mma_k32(d, a[mi], b0, b1);
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const float scale =
                                __fmul_rn(r & 1 ? ws1 : ws0, as[mi][r >> 1]);
                            sum[mi][ni][r] = __fadd_rn(
                                sum[mi][ni][r], __fmul_rn(q8g_exact_float(d[r]), scale));
                        }
                    }
                }
            }
        }
        __syncthreads();
        if (step + 1 < steps) {
            q8g_0_store<FMT, BYTES, TM>(raw, w_s, ws_s, as_s, step + 1, blocks, col0, n,
                                        status, status_override);
        }
        q8g_cp_async_wait_all();
        __syncthreads();
    }
#pragma unroll
    for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const unsigned long long row = row0 + wm + 16 * mi + g + 8 * (r >> 1);
                const int feature = col0 + wn + 8 * ni + 2 * t + (r & 1);
                if (row < rows && feature < n) {
                    output[row * (unsigned long long)n + feature] =
                        __fadd_rn(sum[mi][ni][r], bias ? bias[feature] : 0.0f);
                }
            }
#endif
}

#define Q8G_0_ENTRY(NAME, FMT, BYTES, MI, MIN_BLOCKS) \
extern "C" __global__ void __launch_bounds__(Q8G_THREADS, MIN_BLOCKS) NAME( \
    const unsigned char* __restrict__ packed, \
    const signed char* __restrict__ codes, \
    const float* __restrict__ scales, \
    const float* __restrict__ bias, \
    float* __restrict__ output, \
    unsigned int* __restrict__ status, \
    const unsigned int status_override, \
    const unsigned long long rows, \
    const int n, \
    const int blocks) \
{ \
    q8g_0<FMT, BYTES, MI>(packed, codes, scales, bias, output, status, status_override, rows, \
                          n, blocks); \
}

Q8G_0_ENTRY(q8g_q8_0_m4, Q8_0_FMT_Q8_0, 34, 4, 1)
Q8G_0_ENTRY(q8g_q4_0_m4, Q8_0_FMT_Q4_0, 18, 4, 1)
Q8G_0_ENTRY(q8g_q5_0_m4, Q8_0_FMT_Q5_0, 22, 4, 1)
Q8G_0_ENTRY(q8g_q8_0_m2, Q8_0_FMT_Q8_0, 34, 2, 2)
Q8G_0_ENTRY(q8g_q4_0_m2, Q8_0_FMT_Q4_0, 18, 2, 2)
Q8G_0_ENTRY(q8g_q5_0_m2, Q8_0_FMT_Q5_0, 22, 2, 2)

// ---------------------------------------------------------------------------
// Expert-grouped routed projections (tensor cores). Routes are bucketed by
// expert on the device: a histogram, a single-CTA scan into route and tile
// offsets, and a scatter into an expert-sorted route list. Each grid row then
// projects up to Q8M_TM routes of one expert with the dense tile arithmetic,
// so every output equals the per-route row kernel bit for bit whatever order
// the scatter produced. Out-of-range expert ids write zero rows and report
// `route_bit` into `route_status`.

template<typename I>
__device__ __forceinline__ void q8_route_histogram(
    const I* __restrict__ indices,
    const unsigned long long routes,
    const int groups,
    int* __restrict__ counts,
    float* __restrict__ output,
    const int n,
    unsigned int* route_status,
    const unsigned int route_bit)
{
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         r < routes; r += stride) {
        const I value = indices[r];
        if (value < 0 || (unsigned long long)value >= (unsigned long long)groups) {
            if (route_status) {
                atomicOr(route_status, route_bit);
            }
            for (int f = 0; f < n; ++f) {
                output[r * (unsigned long long)n + f] = 0.0f;
            }
            continue;
        }
        atomicAdd(&counts[(int)value], 1);
    }
}

template<typename I>
__device__ __forceinline__ void q8_route_scatter(
    const I* __restrict__ indices,
    const unsigned long long routes,
    const int groups,
    const int* __restrict__ route_offsets,
    int* __restrict__ cursor,
    int* __restrict__ sorted)
{
    const unsigned long long stride = (unsigned long long)gridDim.x * blockDim.x;
    for (unsigned long long r = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
         r < routes; r += stride) {
        const I value = indices[r];
        if (value < 0 || (unsigned long long)value >= (unsigned long long)groups) {
            continue;
        }
        const int e = (int)value;
        sorted[route_offsets[e] + atomicAdd(&cursor[e], 1)] = (int)r;
    }
}

#define Q8_ROUTE_BUCKET_ENTRIES(SUFFIX, I) \
extern "C" __global__ void q8_route_histogram_##SUFFIX( \
    const I* __restrict__ indices, const unsigned long long routes, const int groups, \
    int* __restrict__ counts, float* __restrict__ output, const int n, \
    unsigned int* route_status, const unsigned int route_bit) \
{ \
    q8_route_histogram<I>(indices, routes, groups, counts, output, n, route_status, route_bit); \
} \
extern "C" __global__ void q8_route_scatter_##SUFFIX( \
    const I* __restrict__ indices, const unsigned long long routes, const int groups, \
    const int* __restrict__ route_offsets, int* __restrict__ cursor, int* __restrict__ sorted) \
{ \
    q8_route_scatter<I>(indices, routes, groups, route_offsets, cursor, sorted); \
}

Q8_ROUTE_BUCKET_ENTRIES(i32, int)
Q8_ROUTE_BUCKET_ENTRIES(i64, long long)

// Exclusive route and tile offsets per expert; resets `counts` to zero so the
// scatter can reuse it as its cursor. Expert counts are few, so one thread
// scans them in order.
extern "C" __global__ void q8_route_scan(
    int* __restrict__ counts,
    int* __restrict__ route_offsets,
    int* __restrict__ tile_offsets,
    const int groups)
{
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    int routes = 0;
    int tiles = 0;
    for (int e = 0; e < groups; ++e) {
        route_offsets[e] = routes;
        tile_offsets[e] = tiles;
        const int count = counts[e];
        routes += count;
        tiles += (count + Q8M_TM - 1) / Q8M_TM;
        counts[e] = 0;
    }
    route_offsets[groups] = routes;
    tile_offsets[groups] = tiles;
}

#define Q8K_GROUPED_ENTRY(NAME, FMT, BYTES) \
extern "C" __global__ void __launch_bounds__(Q8M_THREADS) NAME( \
    const unsigned char* __restrict__ packed, \
    const signed char* __restrict__ codes, \
    const float* __restrict__ scales, \
    const short* __restrict__ bsums, \
    float* __restrict__ output, \
    unsigned int* status, \
    const unsigned int status_override, \
    const int* __restrict__ sorted, \
    const int* __restrict__ route_offsets, \
    const int* __restrict__ tile_offsets, \
    const int groups, \
    const int selections, \
    const int n, \
    const int blocks) \
{ \
    (void)status; \
    (void)status_override; \
    q8k_mma<FMT, BYTES>(packed, codes, scales, bsums, nullptr, output, 0ull, n, blocks, \
                        Q8mRoutes{sorted, route_offsets, tile_offsets, groups, selections}); \
}

#define Q8_0_GROUPED_ENTRY(NAME, FMT, BYTES) \
extern "C" __global__ void __launch_bounds__(Q8M_THREADS) NAME( \
    const unsigned char* __restrict__ packed, \
    const signed char* __restrict__ codes, \
    const float* __restrict__ scales, \
    const short* __restrict__ bsums, \
    float* __restrict__ output, \
    unsigned int* status, \
    const unsigned int status_override, \
    const int* __restrict__ sorted, \
    const int* __restrict__ route_offsets, \
    const int* __restrict__ tile_offsets, \
    const int groups, \
    const int selections, \
    const int n, \
    const int blocks) \
{ \
    (void)bsums; \
    q8_0_mma<FMT, BYTES>(packed, codes, scales, nullptr, output, status, status_override, \
                         0ull, n, blocks, \
                         Q8mRoutes{sorted, route_offsets, tile_offsets, groups, selections}); \
}

Q8K_GROUPED_ENTRY(q8k_grouped_q4_k, Q8K_FMT_Q4_K, 144)
Q8K_GROUPED_ENTRY(q8k_grouped_q5_k, Q8K_FMT_Q5_K, 176)
Q8K_GROUPED_ENTRY(q8k_grouped_q6_k, Q8K_FMT_Q6_K, 210)

// Pipelined expert-grouped tiles: `q8g_k` with 64-row tiles over the
// expert-sorted routes, the argument list of `Q8K_GROUPED_ENTRY`.
#define Q8G_K_GROUPED_ENTRY(NAME, FMT, BYTES) \
extern "C" __global__ void __launch_bounds__(Q8G_THREADS, 2) NAME( \
    const unsigned char* __restrict__ packed, \
    const signed char* __restrict__ codes, \
    const float* __restrict__ scales, \
    const short* __restrict__ bsums, \
    float* __restrict__ output, \
    unsigned int* status, \
    const unsigned int status_override, \
    const int* __restrict__ sorted, \
    const int* __restrict__ route_offsets, \
    const int* __restrict__ tile_offsets, \
    const int groups, \
    const int selections, \
    const int n, \
    const int blocks) \
{ \
    (void)status; \
    (void)status_override; \
    q8g_k<FMT, BYTES, 2, true>(packed, codes, scales, bsums, nullptr, output, 0ull, n, blocks, \
                               Q8mRoutes{sorted, route_offsets, tile_offsets, groups, selections}); \
}

Q8G_K_GROUPED_ENTRY(q8g_grouped_q4_k, Q8K_FMT_Q4_K, 144)
Q8G_K_GROUPED_ENTRY(q8g_grouped_q5_k, Q8K_FMT_Q5_K, 176)
Q8G_K_GROUPED_ENTRY(q8g_grouped_q6_k, Q8K_FMT_Q6_K, 210)
Q8_0_GROUPED_ENTRY(q8_0_grouped_q8_0, Q8_0_FMT_Q8_0, 34)
Q8_0_GROUPED_ENTRY(q8_0_grouped_q4_0, Q8_0_FMT_Q4_0, 18)
Q8_0_GROUPED_ENTRY(q8_0_grouped_q5_0, Q8_0_FMT_Q5_0, 22)
