//! CUDA GEMV/GEMM kernels for native GGUF block formats.

use std::borrow::Cow;
use std::ffi::c_void;
use std::fmt::Write;
use std::sync::{Arc, Mutex, OnceLock};

use cudarc::driver::{LaunchConfig, PushKernelArg};
use nxrt_ep_api::resources::KernelExecutionContext;
use nxrt_ep_api::{
    CapacityRange, DevicePtr, EpError, Kernel, KernelFactory, OutputMetadata, Result,
    TensorMetadata, TensorMut, TensorView, WorkspaceLifetime, WorkspacePreparation,
    WorkspaceRequirement, WorkspaceView,
};
use nxrt_ir::{DataType, Node};
use nxrt_quantization::{
    IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XS_SIGNS, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
};

use crate::arch::BlockMatmulArchConfig;
use crate::blas;
use crate::error::driver_err;
use crate::runtime::{CudaRuntime, cuptr};

const OP: &str = "BlockQuantizedMatMul";
const DOMAIN: &str = nxrt_ir::RUNTIME_DOMAIN;
const SMALL_QK: usize = 32;
const IQ_SUPER_QK: usize = 256;
const MXFP4_BLOCK_BYTES: usize = 17;
const IQ4_NL_BLOCK_BYTES: usize = 18;
const IQ4_XS_BLOCK_BYTES: usize = 136;
const IQ2_XXS_BLOCK_BYTES: usize = 66;
const IQ3_XXS_BLOCK_BYTES: usize = 98;
const IQ2_XS_BLOCK_BYTES: usize = 74;
const IQ2_S_BLOCK_BYTES: usize = 82;
const IQ3_S_BLOCK_BYTES: usize = 110;
const IQ1_S_BLOCK_BYTES: usize = 50;
const IQ1_M_BLOCK_BYTES: usize = 56;
const Q2_K_BLOCK_BYTES: usize = 84;
const Q3_K_BLOCK_BYTES: usize = 110;
const Q5_K_BLOCK_BYTES: usize = 176;
const Q6_K_BLOCK_BYTES: usize = 210;
const Q8_0_BLOCK_BYTES: usize = 34;
const BLOCK_THREADS: u32 = 256;
pub(crate) fn packed_matmul_layout(name: &str) -> Option<(usize, usize)> {
    let format = BlockFormat::parse_projection(name).ok()?;
    Some((format.qk(), format.block_bytes()))
}
const GEMM_TILE_M: u32 = 8;
/// Largest batch whose integer activation workspace is session-persistent.
const Q8_PERSISTENT_MAX_ROWS: usize = 64;
const CUDA_MAX_GRID_DIM_Y: u32 = 65_535;
// 4K row tiles saturate the device while keeping the grid-stride path testable.
const GEMM_GRID_DIM_Y_CAP: u32 = 4_096;
const _: () = assert!(GEMM_GRID_DIM_Y_CAP <= CUDA_MAX_GRID_DIM_Y);
const GEMV_MODULE: &str = "block_quantized_matmul_gemv_v2";
const GEMV_ENTRY: &str = "block_quantized_matmul_gemv_f32";
const GEMM_MODULE: &str = "block_quantized_matmul_gemm_v2";
const GEMM_ENTRY: &str = "block_quantized_matmul_gemm_f32";
const DEQUANT_GENERIC_MODULE: &str = "block_quantized_matmul_dequant_generic_v1";
const DEQUANT_GENERIC_ONNX_MODULE: &str = "block_quantized_matmul_onnx_dequant_generic_v1";
const DEQUANT_GENERIC_ENTRY: &str = "block_quantized_dequant_generic_f32";
const FAST_KERNEL_SOURCE: &str = include_str!("block_quantized_matmul_fast.cu");
const PREFILL_WORKSPACE_ALIGN: usize = 256;

const PREFIX: &str = r#"
__device__ __constant__ signed char e2m1_doubled[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

__device__ __constant__ signed char iq4_nl_codebook[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
    1, 13, 25, 38, 53, 69, 89, 113
};
"#;

const SUFFIX: &str = r#"
__device__ __forceinline__ float fp16_to_fp32(unsigned short value)
{
    const unsigned int sign = ((unsigned int)value & 0x8000u) << 16;
    unsigned int exponent = ((unsigned int)value >> 10) & 0x1fu;
    unsigned int mantissa = (unsigned int)value & 0x03ffu;
    unsigned int bits;
    if (exponent == 0) {
        if (mantissa == 0) {
            bits = sign;
        } else {
            int unbiased = -14;
            while ((mantissa & 0x0400u) == 0) {
                mantissa <<= 1;
                --unbiased;
            }
            mantissa &= 0x03ffu;
            bits = sign | ((unsigned int)(unbiased + 127) << 23) | (mantissa << 13);
        }
    } else if (exponent == 31) {
        bits = sign | 0x7f800000u | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    return __uint_as_float(bits);
}

__device__ __forceinline__ unsigned short load_u16_le(const unsigned char* data)
{
    return (unsigned short)data[0] | ((unsigned short)data[1] << 8);
}

__device__ __forceinline__ unsigned int load_u32_le(const unsigned char* data)
{
    return (unsigned int)data[0]
        | ((unsigned int)data[1] << 8)
        | ((unsigned int)data[2] << 16)
        | ((unsigned int)data[3] << 24);
}

__device__ __forceinline__ float e8m0_half_scale(unsigned char exponent)
{
    if (exponent == 0xffu) {
        return __uint_as_float(0x7fc00000u);
    }
    if (exponent == 0u) {
        return __uint_as_float(0x00200000u);
    }
    if (exponent == 1u) {
        return __uint_as_float(0x00400000u);
    }
    return __uint_as_float(((unsigned int)exponent - 1u) << 23);
}

__device__ __forceinline__ float signed_grid_value_u64(
    unsigned long long grid,
    int element,
    unsigned char sign_mask,
    float scale)
{
    const float magnitude = (float)((grid >> (8 * element)) & 0xffull);
    return sign_mask & (1u << element) ? -scale * magnitude : scale * magnitude;
}

__device__ __forceinline__ float signed_grid_value_u32(
    unsigned int grid,
    int element,
    int sign_element,
    unsigned char sign_mask,
    float scale)
{
    const float magnitude = (float)((grid >> (8 * element)) & 0xffu);
    return sign_mask & (1u << sign_element) ? -scale * magnitude : scale * magnitude;
}

__device__ __forceinline__ float iq1_grid_value(unsigned long long grid, int element)
{
    const int byte = (int)((grid >> (8 * element)) & 0xffull);
    return (float)(byte < 128 ? byte : byte - 256);
}

__device__ __forceinline__ int q3_k_scale(const unsigned char* scales, int index)
{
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

__device__ __forceinline__ void q4_k_scale_min(
    const unsigned char* scales,
    int index,
    int* scale,
    int* minimum)
{
    if (index < 4) {
        *scale = scales[index] & 63u;
        *minimum = scales[index + 4] & 63u;
    } else {
        *scale = (scales[index + 4] & 15u) | ((scales[index - 4] >> 6) << 4);
        *minimum = (scales[index + 4] >> 4) | ((scales[index] >> 6) << 4);
    }
}

template<bool strict>
__device__ __forceinline__ float decode_block_weight(
    const unsigned char* data,
    int format,
    int within)
{
    if (format == 0) {
        const int quant_index = within & 15;
        const unsigned char quant = data[1 + quant_index];
        const int code = within < 16 ? (quant & 15) : (quant >> 4);
        return (float)e2m1_doubled[code] * e8m0_half_scale(data[0]);
    }
    const float scale = fp16_to_fp32(load_u16_le(data));
    if (format == 1) {
        const int quant_index = within & 15;
        const unsigned char quant = data[2 + quant_index];
        const int code = within < 16 ? (quant & 15) : (quant >> 4);
        return scale * (float)iq4_nl_codebook[code];
    }
    if (format == 2) {
        const int subblock = within >> 5;
        const int subwithin = within & 31;
        const unsigned short scales_h = load_u16_le(data + 2);
        const unsigned char low =
            (data[4 + subblock / 2] >> (4 * (subblock & 1))) & 0x0fu;
        const unsigned char high = (scales_h >> (2 * subblock)) & 0x03u;
        const int factor = (int)(low | (high << 4)) - 32;
        const float subscale = scale * (float)factor;
        const unsigned char quant = data[8 + subblock * 16 + (subwithin & 15)];
        const int code = subwithin < 16 ? (quant & 15) : (quant >> 4);
        return subscale * (float)iq4_nl_codebook[code];
    }

    const int group32 = within >> 5;
    const int subwithin = within & 31;
    const int vector = subwithin >> 3;
    const int element = subwithin & 7;
    if (format == 3) {
        const int base = 2 + group32 * 8;
        const unsigned int metadata = load_u32_le(data + base + 4);
        const float subscale = scale * (0.5f + (float)(metadata >> 28)) * 0.25f;
        const unsigned long long grid = iq2xxs_grid[data[base + vector]];
        const unsigned char signs =
            iq2xs_signs[(metadata >> (7 * vector)) & 127u];
        return signed_grid_value_u64(grid, element, signs, subscale);
    }
    if (format == 4) {
        const unsigned int metadata = load_u32_le(data + 66 + group32 * 4);
        const float subscale = scale * (0.5f + (float)(metadata >> 28)) * 0.5f;
        const int quant_base = 2 + group32 * 8 + vector * 2;
        const unsigned int grid = iq3xxs_grid[data[quant_base + element / 4]];
        const unsigned char signs =
            iq2xs_signs[(metadata >> (7 * vector)) & 127u];
        return signed_grid_value_u32(
            grid, element & 3, element, signs, subscale);
    }
    if (format == 5) {
        const int quant_base = 2 + group32 * 8 + vector * 2;
        const unsigned short quant = load_u16_le(data + quant_base);
        const unsigned char packed_scale = data[66 + group32];
        const float subscale =
            scale * (0.5f + (float)((packed_scale >> (4 * (vector / 2))) & 15u))
            * 0.25f;
        const unsigned long long grid = iq2xs_grid[quant & 511u];
        const unsigned char signs = iq2xs_signs[quant >> 9];
        return signed_grid_value_u64(grid, element, signs, subscale);
    }
    if (format == 6) {
        const unsigned char packed_scale = data[74 + group32];
        const float subscale =
            scale * (0.5f + (float)((packed_scale >> (4 * (vector / 2))) & 15u))
            * 0.25f;
        const unsigned char qh = data[66 + group32];
        const unsigned int index =
            (unsigned int)data[2 + group32 * 4 + vector]
            | ((unsigned int)((qh >> (2 * vector)) & 3u) << 8);
        const unsigned long long grid = iq2s_grid[index];
        const unsigned char signs = data[34 + group32 * 4 + vector];
        return signed_grid_value_u64(grid, element, signs, subscale);
    }

    if (format == 7) {
        const int group64 = within >> 6;
        const int half = (within >> 5) & 1;
        const int vector4 = (within >> 3) & 3;
        const int element4 = within & 7;
        const unsigned char packed_scale = data[106 + group64];
        const float subscale =
            scale * (float)(1 + 2 * ((packed_scale >> (4 * half)) & 15u));
        const unsigned char qh = data[66 + group64 * 2 + half];
        const int quant_base = 2 + group64 * 16 + half * 8 + vector4 * 2;
        const unsigned int index =
            (unsigned int)data[quant_base + element4 / 4]
            | ((unsigned int)((qh >> (2 * vector4 + element4 / 4)) & 1u) << 8);
        const unsigned int grid = iq3s_grid[index];
        const unsigned char signs = data[74 + group64 * 8 + half * 4 + vector4];
        return signed_grid_value_u32(
            grid, element4 & 3, element4, signs, subscale);
    }
    if (format == 8) {
        const unsigned short qh = load_u16_le(data + 34 + group32 * 2);
        const float subscale = scale * (float)(2 * ((qh >> 12) & 7u) + 1);
        const float delta = qh & 0x8000u ? -0.125f : 0.125f;
        const unsigned int index =
            (unsigned int)data[2 + group32 * 4 + vector]
            | ((unsigned int)((qh >> (3 * vector)) & 7u) << 8);
        return subscale * (iq1_grid_value(iq1s_grid[index], element) + delta);
    }

    if (format == 10) {
        const int half = within >> 7;
        const int quarter = (within >> 5) & 3;
        const int lane = within & 31;
        const unsigned char packed_scale = data[8 * half + lane / 16 + 2 * quarter];
        const unsigned char quant = data[16 + 32 * half + lane];
        const float d = fp16_to_fp32(load_u16_le(data + 80));
        const float dmin = fp16_to_fp32(load_u16_le(data + 82));
        if (strict) {
            return __fsub_rn(__fmul_rn(d * (float)(packed_scale & 15u),
                                      (float)((quant >> (2 * quarter)) & 3u)),
                             __fmul_rn(dmin, (float)(packed_scale >> 4)));
        }
        return d * (float)(packed_scale & 15u)
                * (float)((quant >> (2 * quarter)) & 3u)
            - dmin * (float)(packed_scale >> 4);
    }
    if (format == 11) {
        const int half = within >> 7;
        const int quarter = (within >> 5) & 3;
        const int lane = within & 31;
        const unsigned char low =
            (data[32 + 32 * half + lane] >> (2 * quarter)) & 3u;
        const int high = data[lane] & (1u << (4 * half + quarter));
        const int quant = high ? (int)low : (int)low - 4;
        const int scale_index = 8 * half + 2 * quarter + lane / 16;
        const float d = fp16_to_fp32(load_u16_le(data + 108));
        return d * (float)q3_k_scale(data + 96, scale_index) * (float)quant;
    }
    if (format == 12) {
        const int quarter = within >> 6;
        const int lane = within & 31;
        const int upper = (within >> 5) & 1;
        const unsigned char packed_quant = data[48 + 32 * quarter + lane];
        const unsigned char high = data[16 + lane];
        const int quant = (upper ? packed_quant >> 4 : packed_quant & 15u)
            + ((high & (1u << (2 * quarter + upper))) ? 16 : 0);
        int scale_factor;
        int minimum;
        q4_k_scale_min(data + 4, 2 * quarter + upper, &scale_factor, &minimum);
        const float d = fp16_to_fp32(load_u16_le(data));
        const float dmin = fp16_to_fp32(load_u16_le(data + 2));
        if (strict) {
            return __fsub_rn(__fmul_rn(d * (float)scale_factor, (float)quant),
                             __fmul_rn(dmin, (float)minimum));
        }
        return d * (float)scale_factor * (float)quant - dmin * (float)minimum;
    }
    if (format == 13) {
        const int half = within >> 7;
        const int quarter = (within >> 5) & 3;
        const int lane = within & 31;
        const unsigned char packed_quant =
            data[64 * half + 32 * (quarter & 1) + lane];
        const unsigned char low =
            quarter < 2 ? packed_quant & 15u : packed_quant >> 4;
        const unsigned char high = data[128 + 32 * half + lane];
        const int quant = (int)(low | (((high >> (2 * quarter)) & 3u) << 4)) - 32;
        const int scale_factor =
            (int)((signed char)data[192 + 8 * half + lane / 16 + 2 * quarter]);
        const float d = fp16_to_fp32(load_u16_le(data + 208));
        return d * (float)scale_factor * (float)quant;
    }
    if (format == 14) {
        return fp16_to_fp32(load_u16_le(data)) * (float)((signed char)data[2 + within]);
    }

    const unsigned short packed_scale0 = load_u16_le(data + 48);
    const unsigned short packed_scale1 = load_u16_le(data + 50);
    const unsigned short packed_scale2 = load_u16_le(data + 52);
    const unsigned short packed_scale3 = load_u16_le(data + 54);
    const unsigned short scale_bits =
        (packed_scale0 >> 12)
        | ((packed_scale1 >> 8) & 0x00f0u)
        | ((packed_scale2 >> 4) & 0x0f00u)
        | (packed_scale3 & 0xf000u);
    const float iq1m_scale = fp16_to_fp32(scale_bits);
    const unsigned short packed_scale =
        load_u16_le(data + 48 + 2 * (group32 / 2));
    const int scale_shift = 6 * (group32 & 1);
    const float subscale = iq1m_scale
        * (float)(2 * ((packed_scale >> (scale_shift + (vector >= 2 ? 3 : 0))) & 7u) + 1);
    const unsigned char qh = data[32 + group32 * 2 + vector / 2];
    const int high_shift = 4 * (vector & 1);
    const unsigned int index =
        (unsigned int)data[group32 * 4 + vector]
        | ((unsigned int)((qh >> high_shift) & 7u) << 8);
    const float delta = qh & (0x08u << high_shift) ? -0.125f : 0.125f;
    return subscale * (iq1_grid_value(iq1s_grid[index], element) + delta);
}

#ifdef NXRT_ONNX_GGUF_PROJECTION
__device__ __forceinline__ float decode_onnx_gguf(const unsigned char*, int, int);
#endif

__device__ __forceinline__ float decode_weight(
    const unsigned char* packed, int format, int qk, int blocks,
    int block_bytes, int column, int depth)
{
    const int block = depth / qk;
    const unsigned char* data =
        packed + ((long long)column * blocks + block) * block_bytes;
    const int lane = depth - block * qk;
#ifdef NXRT_ONNX_GGUF_PROJECTION
    if (format < 0 || format >= 32) return decode_onnx_gguf(data, format, lane);
#endif
    return decode_block_weight<false>(data, format, lane);
}

__device__ __forceinline__ float warp_sum(float value)
{
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

__device__ __forceinline__ float block_sum(float value)
{
    __shared__ float warp_sums[32];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    value = warp_sum(value);
    if (lane == 0) {
        warp_sums[warp] = value;
    }
    __syncthreads();
    value = threadIdx.x < ((blockDim.x + 31) >> 5) ? warp_sums[lane] : 0.0f;
    return warp == 0 ? warp_sum(value) : 0.0f;
}
"#;

const GEMV_KERNEL: &str = r#"
extern "C" __global__ void block_quantized_matmul_gemv_f32(
    const float* activation,
    const unsigned char* packed,
    const float* bias,
    float* output,
    const int k,
    const int n,
    const int blocks,
    const int block_bytes,
    const int qk,
    const int format)
{
    const int column = (int)blockIdx.x;
    if (column >= n) {
        return;
    }

    float value = 0.0f;
    for (int depth = (int)threadIdx.x; depth < k; depth += (int)blockDim.x) {
        value += activation[depth]
            * decode_weight(packed, format, qk, blocks, block_bytes, column, depth);
    }
    value = block_sum(value);
    if (threadIdx.x == 0) {
        output[column] = value + (bias ? bias[column] : 0.0f);
    }
}
"#;

const GEMM_KERNEL: &str = r#"
extern "C" __global__ void block_quantized_matmul_gemm_f32(
    const float* activation,
    const unsigned char* packed,
    const float* bias,
    float* output,
    const unsigned long long m,
    const int k,
    const int n,
    const int blocks,
    const int block_bytes,
    const int qk,
    const int format)
{
    const int column = (int)blockIdx.x;
    if (column >= n) {
        return;
    }

    const unsigned long long row_stride =
        (unsigned long long)gridDim.y * GEMM_TILE_M;
    for (unsigned long long row_base =
             (unsigned long long)blockIdx.y * GEMM_TILE_M;
         row_base < m;
         row_base += row_stride) {
        float values[GEMM_TILE_M] = {0.0f};
        for (int depth = (int)threadIdx.x; depth < k; depth += (int)blockDim.x) {
            const float weight =
                decode_weight(packed, format, qk, blocks, block_bytes, column, depth);
#pragma unroll
            for (int row = 0; row < GEMM_TILE_M; ++row) {
                const unsigned long long row_index = row_base + (unsigned long long)row;
                if (row_index < m) {
                    values[row] +=
                        activation[row_index * (unsigned long long)k + (unsigned long long)depth]
                        * weight;
                }
            }
        }

#pragma unroll
        for (int row = 0; row < GEMM_TILE_M; ++row) {
            const float value = block_sum(values[row]);
            __syncthreads();
            const unsigned long long row_index = row_base + (unsigned long long)row;
            if (threadIdx.x == 0 && row_index < m) {
                output[row_index * (unsigned long long)n + (unsigned long long)column] =
                    value + (bias ? bias[column] : 0.0f);
            }
        }
    }
}
"#;

const DEQUANT_GENERIC_KERNEL: &str = r#"
extern "C" __global__ void block_quantized_dequant_generic_f32(
    const unsigned char* __restrict__ packed,
    float* __restrict__ out_f32,
    const int row0,
    const int n_chunk,
    const int k,
    const int blocks,
    const int block_bytes,
    const int qk,
    const int format)
{
    const unsigned long long k_u64 = (unsigned long long)k;
    const unsigned long long depth_start =
        (unsigned long long)blockIdx.x * (unsigned long long)blockDim.x + (unsigned long long)threadIdx.x;
    const unsigned long long depth_stride =
        (unsigned long long)gridDim.x * (unsigned long long)blockDim.x;
    for (int local_row = (int)blockIdx.y; local_row < n_chunk; local_row += (int)gridDim.y) {
        const int col = row0 + local_row;
        float* __restrict__ out_row = out_f32 + (unsigned long long)local_row * k_u64;
        for (unsigned long long depth = depth_start; depth < k_u64; depth += depth_stride) {
            out_row[depth] = decode_weight(packed, format, qk, blocks, block_bytes, col, (int)depth);
        }
    }
}
"#;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FastBlockFormat {
    Q4K,
    Q6K,
    Q5K,
    Q3K,
    Q2K,
    Iq4Xs,
    Q8_0,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Iq4Nl,
    Mxfp4,
    OnnxMxfp4,
}

impl FastBlockFormat {
    fn from_block_format(format: BlockFormat) -> Option<Self> {
        use nxrt_ir::dequantize_packed::Format;
        match format {
            BlockFormat::Onnx(Format::Q4K) => Some(Self::Q4K),
            BlockFormat::Onnx(Format::Q6K) | BlockFormat::Q6K => Some(Self::Q6K),
            BlockFormat::Onnx(Format::Q5K) | BlockFormat::Q5K => Some(Self::Q5K),
            BlockFormat::Onnx(Format::Q3K) | BlockFormat::Q3K => Some(Self::Q3K),
            BlockFormat::Onnx(Format::Q2K) | BlockFormat::Q2K => Some(Self::Q2K),
            BlockFormat::Onnx(Format::Iq4Xs) | BlockFormat::Iq4Xs => Some(Self::Iq4Xs),
            BlockFormat::Onnx(Format::Q8_0) | BlockFormat::Q8_0 => Some(Self::Q8_0),
            BlockFormat::Onnx(Format::Q4_0) => Some(Self::Q4_0),
            BlockFormat::Onnx(Format::Q4_1) => Some(Self::Q4_1),
            BlockFormat::Onnx(Format::Q5_0) => Some(Self::Q5_0),
            BlockFormat::Onnx(Format::Q5_1) => Some(Self::Q5_1),
            BlockFormat::Onnx(Format::Iq4Nl) | BlockFormat::Iq4Nl => Some(Self::Iq4Nl),
            BlockFormat::Mxfp4 => Some(Self::Mxfp4),
            BlockFormat::Onnx(Format::Mxfp4) => Some(Self::OnnxMxfp4),
            _ => None,
        }
    }

    const fn id(self) -> u32 {
        match self {
            Self::Q4K => 0,
            Self::Q6K => 1,
            Self::Q5K => 2,
            Self::Q3K => 3,
            Self::Q2K => 4,
            Self::Iq4Xs => 5,
            Self::Q8_0 => 6,
            Self::Q4_0 => 7,
            Self::Q4_1 => 8,
            Self::Q5_0 => 9,
            Self::Q5_1 => 10,
            Self::Iq4Nl => 11,
            Self::Mxfp4 => 12,
            Self::OnnxMxfp4 => 13,
        }
    }

    const fn module_key(self) -> &'static str {
        match self {
            Self::Q4K => "bqmm_fast_q4_k_v2",
            Self::Q6K => "bqmm_fast_q6_k_v2",
            Self::Q5K => "bqmm_fast_q5_k_v2",
            Self::Q3K => "bqmm_fast_q3_k_v2",
            Self::Q2K => "bqmm_fast_q2_k_v2",
            Self::Iq4Xs => "bqmm_fast_iq4_xs_v2",
            Self::Q8_0 => "bqmm_fast_q8_0_v2",
            Self::Q4_0 => "bqmm_fast_q4_0_v2",
            Self::Q4_1 => "bqmm_fast_q4_1_v2",
            Self::Q5_0 => "bqmm_fast_q5_0_v2",
            Self::Q5_1 => "bqmm_fast_q5_1_v2",
            Self::Iq4Nl => "bqmm_fast_iq4_nl_v2",
            Self::Mxfp4 => "bqmm_fast_mxfp4_v2",
            Self::OnnxMxfp4 => "bqmm_fast_onnx_mxfp4_v2",
        }
    }

    const fn two_blocks_per_warp(self) -> bool {
        matches!(
            self,
            Self::Q4_0
                | Self::Q4_1
                | Self::Q5_0
                | Self::Q5_1
                | Self::Iq4Nl
                | Self::Mxfp4
                | Self::OnnxMxfp4
        )
    }

    /// Decode family for the arch tiling table. MXFP4 shares the half-warp
    /// traversal but measured like the wide-block formats, so it is grouped
    /// by measured behavior rather than block width.
    const fn decode_family(self) -> crate::arch::DecodeBlockFamily {
        use crate::arch::DecodeBlockFamily;
        match self {
            Self::Q8_0 => DecodeBlockFamily::ByteCode,
            Self::Q4_0 | Self::Q4_1 | Self::Q5_0 | Self::Q5_1 | Self::Iq4Nl => {
                DecodeBlockFamily::HalfWarpNibble
            }
            Self::Q4K
            | Self::Q6K
            | Self::Q5K
            | Self::Q3K
            | Self::Q2K
            | Self::Iq4Xs
            | Self::Mxfp4
            | Self::OnnxMxfp4 => DecodeBlockFamily::WideBlock,
        }
    }

    fn source(self) -> String {
        format!("#define FAST_FMT {}\n{FAST_KERNEL_SOURCE}", self.id())
    }
}

/// Warps per CTA baked into the `bqmm_fast_routed_*` entries in
/// `block_quantized_matmul_fast.cu`; the launch must use the same value.
const ROUTED_WARPS_PER_CTA: u32 = 4;

#[cfg(test)]
type M1Entry = (&'static str, u32, u32, u32);

#[cfg(test)]
thread_local! {
    /// Probe-only override of the `M == 1` fast entry:
    /// `(entry, tile_m, warps_per_col, cols_per_warp)`.
    static M1_VARIANT_OVERRIDE: std::cell::Cell<Option<M1Entry>> =
        const { std::cell::Cell::new(None) };
}

/// Device pointers and geometry for one expert-indexed (`MulMatId`-style)
/// projection `y[r, :] = W[indices[r]] @ x[r / selections, :]`.
pub(super) struct RoutedProjection {
    pub activation: cudarc::driver::sys::CUdeviceptr,
    pub packed: cudarc::driver::sys::CUdeviceptr,
    pub indices: cudarc::driver::sys::CUdeviceptr,
    pub indices_i64: bool,
    pub output: cudarc::driver::sys::CUdeviceptr,
    /// Device word that receives `status_bit` for an out-of-range expert id.
    pub status: cudarc::driver::sys::CUdeviceptr,
    pub status_bit: u32,
    pub routes: usize,
    pub groups: usize,
    pub selections: usize,
    pub k: usize,
    pub n: usize,
}

/// Whether [`launch_routed_projection`] has a fast decode kernel for this
/// packed weight format and geometry (block-aligned depth and dimensions the
/// kernel's 32-bit column/depth arithmetic can address).
pub(crate) fn routed_projection_supported(format_name: &str, k: usize, n: usize) -> bool {
    BlockFormat::parse_projection(format_name)
        .ok()
        .filter(|format| FastBlockFormat::from_block_format(*format).is_some())
        .is_some_and(|format| {
            k > 0
                && k.is_multiple_of(format.qk())
                && i32::try_from(k).is_ok()
                && i32::try_from(n).is_ok()
                && n.checked_mul(k / format.qk())
                    .and_then(|units| units.checked_mul(format.block_bytes()))
                    .is_some()
        })
}

/// Byte alignment the routed fast kernel requires of the activation base
/// (vectorized `float4` loads) and of the packed bank base (row-aligned
/// block loads, matching the dense path's allocator-aligned weights).
pub(super) const ROUTED_ACTIVATION_ALIGN: usize = 16;
pub(super) const ROUTED_PACKED_ALIGN: usize = 16;

/// Launch the routed projection through the same per-format fast decode body
/// as dense `BlockQuantizedMatMul`, so routed experts read packed weights at
/// the dense GEMV's bandwidth. Column tiling follows the device's wave and L2
/// policy for the combined `routes * n` output width.
pub(super) fn launch_routed_projection(
    runtime: &CudaRuntime,
    format_name: &str,
    p: &RoutedProjection,
) -> Result<()> {
    let format = BlockFormat::parse_projection(format_name)?;
    let fast = FastBlockFormat::from_block_format(format).ok_or_else(|| {
        error(format!(
            "routed projection has no fast decode kernel for format {format_name}"
        ))
    })?;
    if p.k == 0 || !p.k.is_multiple_of(format.qk()) {
        return Err(error(format!(
            "routed projection depth K={} must be a positive multiple of the {format_name} block width {}",
            p.k,
            format.qk()
        )));
    }
    if p.routes == 0 || p.n == 0 {
        return Ok(());
    }
    let blocks = p.k / format.qk();
    let row_bytes = blocks.saturating_mul(format.block_bytes());
    let arch = BlockMatmulArchConfig::for_capabilities(runtime.capabilities());
    // Routed entries are column-tiled only; a split-K preference maps to one
    // column per warp, which keeps every route's warps independent.
    let cols_per_warp = match arch.decode_m1_tiling(
        fast.decode_family(),
        p.routes.saturating_mul(p.n),
        blocks,
        row_bytes,
    ) {
        crate::arch::DecodeM1Tiling::ColumnsPerWarp(cols) => cols,
        crate::arch::DecodeM1Tiling::WarpsPerColumn(_) => 1,
    };
    let entry = match (cols_per_warp, p.indices_i64) {
        (4, false) => "bqmm_fast_routed_c4_i32",
        (2, false) => "bqmm_fast_routed_c2_i32",
        (_, false) => "bqmm_fast_routed_c1_i32",
        (4, true) => "bqmm_fast_routed_c4_i64",
        (2, true) => "bqmm_fast_routed_c2_i64",
        (_, true) => "bqmm_fast_routed_c1_i64",
    };
    let cols_per_warp = match cols_per_warp {
        4 | 2 => cols_per_warp as usize,
        _ => 1,
    };
    let cols_per_cta = ROUTED_WARPS_PER_CTA as usize * cols_per_warp;
    let grid_x = u32::try_from(p.n.div_ceil(cols_per_cta))
        .map_err(|_| error(format!("N={} exceeds CUDA gridDim.x limits", p.n)))?;
    let grid_y =
        u32::try_from(p.routes.min(CUDA_MAX_GRID_DIM_Y as usize)).expect("clamped grid_y fits u32");
    let source = fast.source();
    let function = runtime.nvrtc_function(fast.module_key(), &source, entry)?;
    let (routes, groups, selections) = (
        as_u64("routes", p.routes)?,
        as_u64("groups", p.groups)?,
        as_u64("selections", p.selections.max(1))?,
    );
    let (k, n, blocks) = (
        as_i32("K", p.k)?,
        as_i32("N", p.n)?,
        as_i32("blocks", blocks)?,
    );
    let mut builder = runtime.stream().launch_builder(&function);
    builder
        .arg(&p.activation)
        .arg(&p.packed)
        .arg(&p.indices)
        .arg(&p.output)
        .arg(&p.status)
        .arg(&p.status_bit)
        .arg(&routes)
        .arg(&groups)
        .arg(&selections)
        .arg(&k)
        .arg(&n)
        .arg(&blocks);
    // SAFETY: callers pass dense, shape-checked tensors covering every route,
    // expert bank, and output row, and the scalar ABI matches
    // `bqmm_fast_routed_*`.
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (grid_x, grid_y, 1),
            block_dim: (ROUTED_WARPS_PER_CTA * 32, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map_err(|err| driver_err(&format!("launch {entry}"), err))?;
    Ok(())
}

fn dequant_generic_module(onnx: bool) -> (&'static str, &'static str) {
    static LEGACY: OnceLock<String> = OnceLock::new();
    static ONNX: OnceLock<String> = OnceLock::new();
    if onnx {
        (
            DEQUANT_GENERIC_ONNX_MODULE,
            ONNX.get_or_init(|| module_src(DEQUANT_GENERIC_KERNEL, None, true)),
        )
    } else {
        (
            DEQUANT_GENERIC_MODULE,
            LEGACY.get_or_init(|| module_src(DEQUANT_GENERIC_KERNEL, None, false)),
        )
    }
}

fn gemv_module(onnx: bool) -> (&'static str, &'static str) {
    static LEGACY: OnceLock<String> = OnceLock::new();
    static ONNX: OnceLock<String> = OnceLock::new();
    if onnx {
        (
            "block_quantized_matmul_onnx_gemv",
            ONNX.get_or_init(|| module_src(GEMV_KERNEL, None, true)),
        )
    } else {
        (
            GEMV_MODULE,
            LEGACY.get_or_init(|| module_src(GEMV_KERNEL, None, false)),
        )
    }
}

fn gemm_module(onnx: bool) -> (&'static str, &'static str) {
    static LEGACY: OnceLock<String> = OnceLock::new();
    static ONNX: OnceLock<String> = OnceLock::new();
    if onnx {
        (
            "block_quantized_matmul_onnx_gemm",
            ONNX.get_or_init(|| module_src(GEMM_KERNEL, Some(GEMM_TILE_M), true)),
        )
    } else {
        (
            GEMM_MODULE,
            LEGACY.get_or_init(|| module_src(GEMM_KERNEL, Some(GEMM_TILE_M), false)),
        )
    }
}

/// Build the shared NVRTC device prelude: the E2M1/IQ4 codebooks, every IQ grid
/// table, the fp16/E8M0 helpers, the `decode_weight` GGUF block decoder, and the
/// `warp_sum`/`block_sum` reductions. Other kernels (e.g. `BlockQuantizedMoE`)
/// concatenate their own `__global__` entry points after this to reuse the exact
/// same per-weight decode numerics as the parity oracle.
pub(crate) fn decoder_prelude() -> String {
    let mut source = String::from(PREFIX);
    append_u8_table(&mut source, "iq2xs_signs", &IQ2XS_SIGNS);
    append_u64_table(&mut source, "iq2xxs_grid", &IQ2XXS_GRID);
    append_u32_table(&mut source, "iq3xxs_grid", &IQ3XXS_GRID);
    append_u64_table(&mut source, "iq2xs_grid", &IQ2XS_GRID);
    append_u64_table(&mut source, "iq2s_grid", &IQ2S_GRID);
    append_u32_table(&mut source, "iq3s_grid", &IQ3S_GRID);
    append_u64_table(&mut source, "iq1s_grid", &IQ1S_GRID);
    source.push_str(SUFFIX);
    source
}

fn module_src(kernel: &str, gemm_tile_m: Option<u32>, onnx: bool) -> String {
    let mut source = if onnx {
        let mut source = String::from("#define NXRT_ONNX_GGUF_PROJECTION\n");
        source.push_str(super::dequantize_packed::decoder_source());
        source
    } else {
        decoder_prelude()
    };
    if let Some(tile_m) = gemm_tile_m {
        writeln!(source, "#define GEMM_TILE_M {tile_m}")
            .expect("writing CUDA source to String cannot fail");
    }
    source.push_str(kernel);
    source
}

fn append_u8_table(source: &mut String, name: &str, values: &[u8]) {
    writeln!(
        source,
        "__device__ __constant__ unsigned char {name}[{}] = {{",
        values.len()
    )
    .expect("writing CUDA source to String cannot fail");
    for values in values.chunks(16) {
        for value in values {
            write!(source, "{value},").expect("writing CUDA source to String cannot fail");
        }
        source.push('\n');
    }
    source.push_str("};\n");
}

fn append_u32_table(source: &mut String, name: &str, values: &[u32]) {
    writeln!(
        source,
        "__device__ __constant__ unsigned int {name}[{}] = {{",
        values.len()
    )
    .expect("writing CUDA source to String cannot fail");
    for values in values.chunks(8) {
        for value in values {
            write!(source, "0x{value:08x}u,").expect("writing CUDA source to String cannot fail");
        }
        source.push('\n');
    }
    source.push_str("};\n");
}

fn append_u64_table(source: &mut String, name: &str, values: &[u64]) {
    writeln!(
        source,
        "__device__ __constant__ unsigned long long {name}[{}] = {{",
        values.len()
    )
    .expect("writing CUDA source to String cannot fail");
    for values in values.chunks(4) {
        for value in values {
            write!(source, "0x{value:016x}ull,")
                .expect("writing CUDA source to String cannot fail");
        }
        source.push('\n');
    }
    source.push_str("};\n");
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BlockFormat {
    Onnx(nxrt_ir::dequantize_packed::Format),
    Mxfp4,
    Iq4Nl,
    Iq4Xs,
    Iq2Xxs,
    Iq3Xxs,
    Iq2Xs,
    Iq2S,
    Iq3S,
    Iq1S,
    Iq1M,
    Q2K,
    Q3K,
    Q5K,
    Q6K,
    Q8_0,
}

impl BlockFormat {
    pub(crate) fn parse_projection(value: &str) -> Result<Self> {
        if let Some(format) = nxrt_ir::dequantize_packed::Format::parse(value) {
            return Ok(Self::Onnx(format));
        }
        Self::parse(value)
    }

    pub(crate) fn parse(value: &str) -> Result<Self> {
        match value {
            "mxfp4" => Ok(Self::Mxfp4),
            "iq4_nl" => Ok(Self::Iq4Nl),
            "iq4_xs" => Ok(Self::Iq4Xs),
            "iq2_xxs" => Ok(Self::Iq2Xxs),
            "iq3_xxs" => Ok(Self::Iq3Xxs),
            "iq2_xs" => Ok(Self::Iq2Xs),
            "iq2_s" => Ok(Self::Iq2S),
            "iq3_s" => Ok(Self::Iq3S),
            "iq1_s" => Ok(Self::Iq1S),
            "iq1_m" => Ok(Self::Iq1M),
            "q2_k" => Ok(Self::Q2K),
            "q3_k" => Ok(Self::Q3K),
            "q5_k" => Ok(Self::Q5K),
            "q6_k" => Ok(Self::Q6K),
            "q8_0" => Ok(Self::Q8_0),
            other => Err(error(format!(
                "format '{other}' is unsupported by CUDA; supported formats are mxfp4, iq4_nl, iq4_xs, iq2_xxs, iq3_xxs, iq2_xs, iq2_s, iq3_s, iq1_s, iq1_m, q2_k, q3_k, q5_k, q6_k, and q8_0"
            ))),
        }
    }

    pub(crate) fn qk(self) -> usize {
        match self {
            Self::Onnx(format) => format.block().0,
            Self::Mxfp4 | Self::Iq4Nl => SMALL_QK,
            Self::Iq4Xs
            | Self::Iq2Xxs
            | Self::Iq3Xxs
            | Self::Iq2Xs
            | Self::Iq2S
            | Self::Iq3S
            | Self::Iq1S
            | Self::Iq1M
            | Self::Q2K
            | Self::Q3K
            | Self::Q5K
            | Self::Q6K => IQ_SUPER_QK,
            Self::Q8_0 => SMALL_QK,
        }
    }

    pub(crate) fn block_bytes(self) -> usize {
        match self {
            Self::Onnx(format) => format.block().1,
            Self::Mxfp4 => MXFP4_BLOCK_BYTES,
            Self::Iq4Nl => IQ4_NL_BLOCK_BYTES,
            Self::Iq4Xs => IQ4_XS_BLOCK_BYTES,
            Self::Iq2Xxs => IQ2_XXS_BLOCK_BYTES,
            Self::Iq3Xxs => IQ3_XXS_BLOCK_BYTES,
            Self::Iq2Xs => IQ2_XS_BLOCK_BYTES,
            Self::Iq2S => IQ2_S_BLOCK_BYTES,
            Self::Iq3S => IQ3_S_BLOCK_BYTES,
            Self::Iq1S => IQ1_S_BLOCK_BYTES,
            Self::Iq1M => IQ1_M_BLOCK_BYTES,
            Self::Q2K => Q2_K_BLOCK_BYTES,
            Self::Q3K => Q3_K_BLOCK_BYTES,
            Self::Q5K => Q5_K_BLOCK_BYTES,
            Self::Q6K => Q6_K_BLOCK_BYTES,
            Self::Q8_0 => Q8_0_BLOCK_BYTES,
        }
    }

    pub(crate) fn kernel_id(self) -> i32 {
        match self {
            Self::Onnx(format) => super::dequantize_packed::decoder_kind(format),
            Self::Mxfp4 => 0,
            Self::Iq4Nl => 1,
            Self::Iq4Xs => 2,
            Self::Iq2Xxs => 3,
            Self::Iq3Xxs => 4,
            Self::Iq2Xs => 5,
            Self::Iq2S => 6,
            Self::Iq3S => 7,
            Self::Iq1S => 8,
            Self::Iq1M => 9,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q5K => 12,
            Self::Q6K => 13,
            Self::Q8_0 => 14,
        }
    }
}

pub struct BlockQuantizedMatMulFactory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for BlockQuantizedMatMulFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        if crate::optimizer::PackedProjectionBiasRewrite::matches_identity(node) {
            return Err(error(
                "PackedProjectionBias requires its sealed preparation graph; rebuild from the original projection and Add",
            ));
        }
        self.create_impl(node, None)
    }
}

impl BlockQuantizedMatMulFactory {
    pub(crate) fn create_sealed_bias(
        &self,
        node: &Node,
        bias_first: bool,
    ) -> Result<Box<dyn Kernel>> {
        self.create_impl(node, Some(bias_first))
    }

    fn create_impl(&self, node: &Node, bias_first: Option<bool>) -> Result<Box<dyn Kernel>> {
        super::packed_arithmetic::validate(node)?;
        let k = required_positive_attr(node, "K")?;
        let n = required_positive_attr(node, "N")?;

        let format = match node.attr("format") {
            Some(attribute) => attribute
                .as_str()
                .ok_or_else(|| error("attribute 'format' must be a UTF-8 string"))
                .and_then(BlockFormat::parse_projection)?,
            None => return Err(error("missing required string attribute 'format'")),
        };
        let arch = BlockMatmulArchConfig::for_capabilities(self.runtime.capabilities());
        let arithmetic = nxrt_ir::packed_arithmetic::ActivationArithmetic::from_node(node)
            .map_err(EpError::KernelFailed)?;
        if bias_first.is_some()
            && (arithmetic != nxrt_ir::packed_arithmetic::ActivationArithmetic::Float32
                || FastBlockFormat::from_block_format(format).is_none())
        {
            return Err(error(
                "sealed PackedProjectionBias requires a fast packed Float32 projection; retain the original projection and Add for other arithmetic",
            ));
        }
        let q8 = if arithmetic == nxrt_ir::packed_arithmetic::ActivationArithmetic::Float32 {
            None
        } else {
            Some(
                super::q8_projection::Q8Format::new(arithmetic, format).ok_or_else(|| {
                    error(format!(
                        "activation_arithmetic='{}' is not implemented for format {format:?}; CUDA implements q8_k for gguf:q4_k/q5_k/q6_k and q8_0 for gguf:q8_0/q4_0/q5_0 weights, or select activation_arithmetic='float32'",
                        arithmetic.name()
                    ))
                })?,
            )
        };
        Ok(Box::new(BlockQuantizedMatMulKernel {
            runtime: self.runtime.clone(),
            k,
            n,
            format,
            arch,
            q8,
            sealed_bias: bias_first.map(|first| SealedBias {
                first,
                add: super::elementwise::BinaryKernel::new(
                    super::elementwise::BinaryOp::Add,
                    self.runtime.clone(),
                ),
            }),
            prefill_plan: Mutex::new(None),
        }))
    }
}

#[derive(Clone, Copy, Debug)]
struct PrefillWorkspaceLayout {
    n_chunk: usize,
    dequant_bytes: usize,
    blas_ws_bytes: usize,
    total_bytes: usize,
}

#[derive(Debug)]
struct CachedPrefillPlan {
    m: usize,
    has_bias: bool,
    n_chunk: usize,
    main_plan: blas::GemmExPlan,
    tail_plan: Option<blas::GemmExPlan>,
}

fn align_up(value: usize, align: usize) -> Result<usize> {
    let rem = value % align;
    if rem == 0 {
        Ok(value)
    } else {
        value
            .checked_add(align - rem)
            .ok_or_else(|| error("workspace size exceeds usize limits"))
    }
}

#[derive(Debug)]
struct BlockQuantizedMatMulKernel {
    runtime: Arc<CudaRuntime>,
    k: usize,
    n: usize,
    format: BlockFormat,
    arch: BlockMatmulArchConfig,
    /// Set when the node declares an integer `activation_arithmetic`
    /// (`q8_k` / `q8_0`); every batch size then uses integer activation dots
    /// instead of float32.
    q8: Option<super::q8_projection::Q8Format>,
    sealed_bias: Option<SealedBias>,
    prefill_plan: Mutex<Option<CachedPrefillPlan>>,
}

#[derive(Debug)]
struct SealedBias {
    first: bool,
    add: super::elementwise::BinaryKernel,
}

impl BlockQuantizedMatMulKernel {
    /// Integer activation arithmetic for every batch size. Eager runs check
    /// violations synchronously through the workspace status word; captured
    /// and sync-deferred runs latch them on device.
    #[allow(clippy::too_many_arguments)]
    fn run_q8(
        &self,
        format: super::q8_projection::Q8Format,
        activation: cudarc::driver::sys::CUdeviceptr,
        packed: cudarc::driver::sys::CUdeviceptr,
        bias: cudarc::driver::sys::CUdeviceptr,
        output: cudarc::driver::sys::CUdeviceptr,
        m: usize,
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let layout = super::q8_projection::Q8Layout::new(format, m, self.k)?;
        let ws = workspace
            .filter(|ws| ws.bytes() >= layout.total)
            .ok_or_else(|| {
                error(format!(
                    "integer activation_arithmetic needs a {}-byte caller workspace for M={m}, K={}; prepare and pass the kernel's declared workspace",
                    layout.total, self.k
                ))
            })?;
        let base = cuptr(ws.ptr().as_ptr() as *const c_void);
        let capturing = self.runtime.is_capturing()?;
        let latch = self.runtime.capture_error_ptr();
        let deferred = latch != 0 && (capturing || self.runtime.eager_sync_deferred());
        if capturing && latch == 0 {
            return Err(error(
                "integer activation_arithmetic capture needs the runtime capture-error latch to report arithmetic violations; run this projection eagerly",
            ));
        }
        let lane_status = base + layout.status as u64;
        let (status, status_override) = if deferred {
            (latch, super::q8_projection::Q8_CAPTURE_ERROR_ARITHMETIC)
        } else {
            // SAFETY: the checked workspace covers the four-byte status word.
            unsafe { self.runtime.htod(&[0; 4], lane_status)? };
            (lane_status, 0)
        };
        super::q8_projection::launch(
            &self.runtime,
            &super::q8_projection::Q8Projection {
                format,
                activation,
                packed,
                bias,
                output,
                workspace: base,
                layout,
                status,
                status_override,
                rows: m,
                k: self.k,
                n: self.n,
                tensor_cores: self.arch.tier.has_tensor_cores(),
            },
        )?;
        if !deferred {
            let mut bytes = [0; 4];
            // SAFETY: the live status word covers exactly four bytes.
            unsafe { self.runtime.dtoh(&mut bytes, status)? };
            if let Some(message) =
                super::q8_projection::status_error(format, m, self.k, u32::from_ne_bytes(bytes))
            {
                return Err(error(message));
            }
        }
        Ok(())
    }

    fn prefill_gemm_descriptor(
        &self,
        m: usize,
        n_chunk: usize,
        dequant_ptr: cudarc::driver::sys::CUdeviceptr,
        activation_ptr: cudarc::driver::sys::CUdeviceptr,
        output_slice_ptr: cudarc::driver::sys::CUdeviceptr,
        bias_slice_ptr: Option<cudarc::driver::sys::CUdeviceptr>,
    ) -> blas::GemmEx {
        // Row-major Y[:, n0..n0+n_chunk] = A[M, K] * W_chunk[n_chunk, K]^T (+ bias)
        // maps to column-major D[n_chunk, M] (ldc = N) = op(W_chunk^T) * A^T + bias.
        blas::GemmEx {
            dtype: blas::GemmDtype::F32,
            transa: true,
            transb: false,
            m: n_chunk,
            n: m,
            k: self.k,
            alpha: 1.0,
            beta: 0.0,
            a: dequant_ptr,
            lda: self.k,
            b: activation_ptr,
            ldb: self.k,
            c: output_slice_ptr,
            ldc: self.n,
            epilogue: bias_slice_ptr.map(|bias| blas::GemmEpilogue {
                kind: blas::GemmEpilogueKind::Bias,
                bias,
            }),
        }
    }

    fn prefill_workspace_layout(
        &self,
        m: usize,
        has_bias: bool,
    ) -> Result<Option<PrefillWorkspaceLayout>> {
        if m < self.arch.prefill_cublas_min_m || self.n == 0 || self.k == 0 {
            return Ok(None);
        }
        let n_chunk = self
            .arch
            .prefill_n_chunk(self.k, self.n, std::mem::size_of::<f32>());
        let raw_dequant_bytes = n_chunk
            .checked_mul(self.k)
            .and_then(|elems| elems.checked_mul(std::mem::size_of::<f32>()))
            .ok_or_else(|| error("prefill dequant scratch size exceeds usize limits"))?;
        let dequant_bytes = align_up(raw_dequant_bytes, PREFILL_WORKSPACE_ALIGN)?;

        let sent = PREFILL_WORKSPACE_ALIGN as cudarc::driver::sys::CUdeviceptr;
        let bias_sent = (has_bias && self.sealed_bias.is_none()).then_some(0);
        let main_desc = self.prefill_gemm_descriptor(m, n_chunk, sent, sent, sent, bias_sent);
        let main_ws = blas::gemm_ex_workspace_bytes(self.runtime.blas(), &main_desc)?;
        let tail = self.n % n_chunk;
        let tail_ws = if tail != 0 {
            let tail_desc = self.prefill_gemm_descriptor(m, tail, sent, sent, sent, bias_sent);
            blas::gemm_ex_workspace_bytes(self.runtime.blas(), &tail_desc)?
        } else {
            0
        };
        let blas_ws_bytes = main_ws.max(tail_ws);
        let total_bytes = dequant_bytes
            .checked_add(blas_ws_bytes)
            .ok_or_else(|| error("prefill total workspace size exceeds usize limits"))?;
        Ok(Some(PrefillWorkspaceLayout {
            n_chunk,
            dequant_bytes,
            blas_ws_bytes,
            total_bytes,
        }))
    }

    fn legacy_decoder_params(&self) -> (i32, bool) {
        let kind = self.format.kernel_id();
        use nxrt_ir::dequantize_packed::Format;
        // The shared decoder's strict mode prevents contraction for affine K
        // blocks. Other shared formats can use the original tuned module.
        match self.format {
            BlockFormat::Onnx(Format::Q2K | Format::Q5K) => (kind, true),
            BlockFormat::Onnx(_) if kind >= 32 => (kind - 32, false),
            BlockFormat::Onnx(_) => (kind, true),
            _ => (kind, false),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_fast_matmul(
        &self,
        fast_fmt: FastBlockFormat,
        activation_ptr: cudarc::driver::sys::CUdeviceptr,
        packed_ptr: cudarc::driver::sys::CUdeviceptr,
        bias_ptr: cudarc::driver::sys::CUdeviceptr,
        output_ptr: cudarc::driver::sys::CUdeviceptr,
        m: usize,
        k: i32,
        n: i32,
        blocks: i32,
    ) -> Result<()> {
        let blocks_usize = blocks as usize;
        let row_bytes = blocks_usize.saturating_mul(self.format.block_bytes());
        #[cfg(test)]
        let forced = M1_VARIANT_OVERRIDE
            .with(std::cell::Cell::get)
            .filter(|_| m == 1);
        #[cfg(not(test))]
        let forced: Option<(&'static str, u32, u32, u32)> = None;
        let (entry, tile_m, warps_per_col, cols_per_warp) = if let Some(forced) = forced {
            forced
        } else if m == 1 {
            use crate::arch::DecodeM1Tiling;
            match self.arch.decode_m1_tiling(
                fast_fmt.decode_family(),
                self.n,
                blocks_usize,
                row_bytes,
            ) {
                DecodeM1Tiling::WarpsPerColumn(4) => ("bqmm_fast_m1_w4", 1u32, 4u32, 1u32),
                DecodeM1Tiling::WarpsPerColumn(_) => ("bqmm_fast_m1_w2", 1u32, 2u32, 1u32),
                DecodeM1Tiling::ColumnsPerWarp(4) => ("bqmm_fast_m1_c4", 1u32, 1u32, 4u32),
                DecodeM1Tiling::ColumnsPerWarp(2) => ("bqmm_fast_m1_c2", 1u32, 1u32, 2u32),
                DecodeM1Tiling::ColumnsPerWarp(_) => ("bqmm_fast_m1_w1", 1u32, 1u32, 1u32),
            }
        } else if m <= 4 {
            ("bqmm_fast_m4_w1", 4u32, 1u32, 1u32)
        } else {
            ("bqmm_fast_m8_w1", 8u32, 1u32, 1u32)
        };

        let entry = if self.sealed_bias.is_some() {
            match entry {
                "bqmm_fast_m1_w1" => "bqmm_fast_m1_w1_sealed",
                "bqmm_fast_m1_c2" => "bqmm_fast_m1_c2_sealed",
                "bqmm_fast_m1_c4" => "bqmm_fast_m1_c4_sealed",
                "bqmm_fast_m1_w2" => "bqmm_fast_m1_w2_sealed",
                "bqmm_fast_m1_w4" => "bqmm_fast_m1_w4_sealed",
                "bqmm_fast_m4_w1" => "bqmm_fast_m4_w1_sealed",
                "bqmm_fast_m8_w1" => "bqmm_fast_m8_w1_sealed",
                _ => return Err(error(format!("no sealed dispatch for fast kernel {entry}"))),
            }
        } else {
            entry
        };
        let source = fast_fmt.source();
        let function = self
            .runtime
            .nvrtc_function(fast_fmt.module_key(), &source, entry)?;
        let m_u64 = as_u64("M", m)?;
        let (grid_x, block_x) = if warps_per_col == 1 {
            let warps_per_cta = self.arch.decode_cols_per_cta;
            let cols_per_cta = (warps_per_cta * cols_per_warp) as usize;
            let gx = u32::try_from(self.n.div_ceil(cols_per_cta))
                .map_err(|_| error(format!("N={} exceeds CUDA gridDim.x limits", self.n)))?;
            (gx, warps_per_cta * 32)
        } else {
            (as_grid_x("N", n)?, warps_per_col * 32)
        };
        let row_tiles = m_u64.div_ceil(u64::from(tile_m));
        let grid_y = u32::try_from(row_tiles.min(u64::from(GEMM_GRID_DIM_Y_CAP)))
            .expect("clamped grid_y fits u32");

        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&activation_ptr)
            .arg(&packed_ptr)
            .arg(&bias_ptr)
            .arg(&output_ptr)
            .arg(&m_u64)
            .arg(&k)
            .arg(&n)
            .arg(&blocks);
        let bias_order = self
            .sealed_bias
            .as_ref()
            .map(|bias| if bias.first { 2i32 } else { 1 });
        if let Some(order) = &bias_order {
            builder.arg(order);
        }
        // SAFETY: all tensors are dense and shape-checked, and the scalar ABI
        // matches `bqmm_fast_*`.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (grid_x, grid_y, 1),
                block_dim: (block_x, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|err| driver_err("launch BlockQuantizedMatMul fast", err))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_dequant_rows(
        &self,
        packed_ptr: cudarc::driver::sys::CUdeviceptr,
        dequant_ptr: cudarc::driver::sys::CUdeviceptr,
        row0: usize,
        n_chunk: usize,
        k: i32,
        blocks: i32,
    ) -> Result<()> {
        let row0_i32 = as_i32("row0", row0)?;
        let n_chunk_i32 = as_i32("n_chunk", n_chunk)?;
        let grid_y = u32::try_from(n_chunk.min(CUDA_MAX_GRID_DIM_Y as usize))
            .expect("clamped grid_y fits u32");

        if let Some(fast_fmt) = FastBlockFormat::from_block_format(self.format) {
            let source = fast_fmt.source();
            let function = self.runtime.nvrtc_function(
                fast_fmt.module_key(),
                &source,
                "bqmm_fast_dequant_f32",
            )?;
            let blocks_per_cta = if fast_fmt.two_blocks_per_warp() {
                8usize
            } else {
                4usize
            };
            let grid_x = u32::try_from((blocks as usize).div_ceil(blocks_per_cta))
                .map_err(|_| error("block count exceeds CUDA gridDim.x limits"))?;
            let mut builder = self.runtime.stream().launch_builder(&function);
            builder
                .arg(&packed_ptr)
                .arg(&dequant_ptr)
                .arg(&row0_i32)
                .arg(&n_chunk_i32)
                .arg(&k)
                .arg(&blocks);
            // SAFETY: packed_ptr covers [row0..row0+n_chunk, blocks] and
            // dequant_ptr holds at least n_chunk * k * 4 bytes.
            unsafe {
                builder.launch(LaunchConfig {
                    grid_dim: (grid_x, grid_y, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|err| driver_err("launch BlockQuantizedMatMul fast dequant", err))?;
            return Ok(());
        }

        let (format, onnx) = self.legacy_decoder_params();
        let (module, source) = dequant_generic_module(onnx);
        let function = self
            .runtime
            .nvrtc_function(module, source, DEQUANT_GENERIC_ENTRY)?;
        let block_bytes = as_i32("block byte count", self.format.block_bytes())?;
        let qk = as_i32("block element count", self.format.qk())?;
        let grid_x = u32::try_from(self.k.div_ceil(BLOCK_THREADS as usize))
            .map_err(|_| error(format!("K={} exceeds CUDA gridDim.x limits", self.k)))?;
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&packed_ptr)
            .arg(&dequant_ptr)
            .arg(&row0_i32)
            .arg(&n_chunk_i32)
            .arg(&k)
            .arg(&blocks)
            .arg(&block_bytes)
            .arg(&qk)
            .arg(&format);
        // SAFETY: packed_ptr and dequant_ptr cover the chunk geometry.
        unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (grid_x, grid_y, 1),
                block_dim: (BLOCK_THREADS, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|err| driver_err("launch BlockQuantizedMatMul generic dequant", err))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_prefill_cublas(
        &self,
        layout: PrefillWorkspaceLayout,
        ws_ptr: cudarc::driver::sys::CUdeviceptr,
        activation_ptr: cudarc::driver::sys::CUdeviceptr,
        packed_ptr: cudarc::driver::sys::CUdeviceptr,
        bias_ptr: Option<cudarc::driver::sys::CUdeviceptr>,
        output_ptr: cudarc::driver::sys::CUdeviceptr,
        m: usize,
        k: i32,
        blocks: i32,
    ) -> Result<()> {
        let dequant_ptr = ws_ptr;
        let blas_ws_ptr = if layout.blas_ws_bytes > 0 {
            ws_ptr + layout.dequant_bytes as u64
        } else {
            0
        };
        // Eager prefill on generic formats runs DEQUANT_GENERIC_MODULE + cuBLASLt,
        // whereas graph capture skips cuBLASLt and dispatches the separate
        // GEMM_MODULE. Pre-warm GEMM_MODULE outside capture so recording the
        // same M >= 9 shape on a fresh runtime never hits cold NVRTC compilation.
        if FastBlockFormat::from_block_format(self.format).is_none()
            && !self.runtime.is_capturing()?
        {
            let (_, onnx) = self.legacy_decoder_params();
            let (module, source) = gemm_module(onnx);
            let _ = self.runtime.nvrtc_function(module, source, GEMM_ENTRY)?;
        }
        let cublas = self.runtime.blas();
        let stream = self.runtime.stream().cu_stream();
        let has_bias = bias_ptr.is_some();
        let mut plan_guard = self
            .prefill_plan
            .lock()
            .map_err(|_| error("BlockQuantizedMatMul prefill plan cache mutex poisoned"))?;
        let needs_plan = !matches!(
            plan_guard.as_ref(),
            Some(cached)
                if cached.m == m
                    && cached.has_bias == has_bias
                    && cached.n_chunk == layout.n_chunk
        );
        if needs_plan {
            let main_desc = self.prefill_gemm_descriptor(
                m,
                layout.n_chunk,
                dequant_ptr,
                activation_ptr,
                output_ptr,
                bias_ptr,
            );
            let main_plan = blas::GemmExPlan::plan_aligned_with_workspace(
                cublas,
                &main_desc,
                layout.blas_ws_bytes,
            )?;
            let tail = self.n % layout.n_chunk;
            let tail_plan = if tail != 0 {
                let tail_offset = ((self.n - tail) * std::mem::size_of::<f32>()) as u64;
                let tail_desc = self.prefill_gemm_descriptor(
                    m,
                    tail,
                    dequant_ptr,
                    activation_ptr,
                    output_ptr + tail_offset,
                    bias_ptr.map(|ptr| ptr + tail_offset),
                );
                Some(blas::GemmExPlan::plan_aligned_with_workspace(
                    cublas,
                    &tail_desc,
                    layout.blas_ws_bytes,
                )?)
            } else {
                None
            };
            *plan_guard = Some(CachedPrefillPlan {
                m,
                has_bias,
                n_chunk: layout.n_chunk,
                main_plan,
                tail_plan,
            });
        }
        let cached = plan_guard
            .as_mut()
            .expect("prefill plan populated immediately above");
        let mut n0 = 0usize;
        while n0 < self.n {
            let chunk = layout.n_chunk.min(self.n - n0);
            self.launch_dequant_rows(packed_ptr, dequant_ptr, n0, chunk, k, blocks)?;
            let byte_offset = (n0 * std::mem::size_of::<f32>()) as u64;
            let gemm = self.prefill_gemm_descriptor(
                m,
                chunk,
                dequant_ptr,
                activation_ptr,
                output_ptr + byte_offset,
                bias_ptr.map(|ptr| ptr + byte_offset),
            );
            let plan = if chunk == layout.n_chunk {
                Some(&mut cached.main_plan)
            } else {
                cached.tail_plan.as_mut()
            };
            // SAFETY: dequant_ptr holds [chunk, K] f32, activation_ptr holds
            // [M, K] f32, output_ptr + byte_offset addresses the [M, chunk]
            // slice with row stride N, blas_ws_ptr has layout.blas_ws_bytes,
            // and the output buffer aliases neither operand.
            unsafe {
                if let Some(plan) = plan
                    && plan.supports(&gemm)
                    && plan.workspace_bytes() <= layout.blas_ws_bytes
                {
                    plan.launch(cublas, stream, &gemm, blas_ws_ptr, layout.blas_ws_bytes)?;
                } else {
                    blas::gemm_ex(cublas, stream, &gemm, blas_ws_ptr, layout.blas_ws_bytes)?;
                }
            }
            n0 += chunk;
        }
        Ok(())
    }

    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let (intermediate, output) = match (self.sealed_bias.is_some(), outputs) {
            (true, [intermediate, output]) => (Some(intermediate), output),
            (false, [output]) => (None, output),
            _ => {
                return Err(error(
                    "expected the projection output and, for sealed PackedProjectionBias, its private projection backing",
                ));
            }
        };
        if !(2..=3).contains(&inputs.len()) {
            return Err(error(format!(
                "expected 2 to 3 inputs, got {}",
                inputs.len(),
            )));
        }
        require_dtype("A", inputs[0].dtype, DataType::Float32)?;
        require_dtype("packed_B", inputs[1].dtype, DataType::Uint8)?;
        require_dtype("Y", output.dtype, DataType::Float32)?;

        let (m, blocks) = validate_tensor_layouts(
            inputs[0].shape,
            inputs[1].shape,
            output.shape,
            self.k,
            self.n,
            self.format,
        )?;
        let bias = inputs.get(2).filter(|input| !input.is_absent());
        if self.sealed_bias.is_some() && bias.is_none() {
            return Err(error(
                "sealed PackedProjectionBias requires its original Float32 [N] bias binding",
            ));
        }
        if let Some(bias) = bias {
            require_dtype("bias", bias.dtype, DataType::Float32)?;
            require_shape("bias", bias.shape, &[self.n])?;
            checked_tensor_layout("bias", bias.shape, DataType::Float32)?;
        }
        for (name, contiguous) in [
            ("A", inputs[0].is_contiguous()),
            ("packed_B", inputs[1].is_contiguous()),
            ("bias", bias.is_none_or(TensorView::is_contiguous)),
            ("Y", output.is_contiguous()),
        ] {
            if !contiguous {
                return Err(error(format!(
                    "{name} must be contiguous on the CUDA execution provider"
                )));
            }
        }

        let k = as_i32("K", self.k)?;
        let n = as_i32("N", self.n)?;
        let blocks = as_i32("block count", blocks)?;
        crate::trace::record_kernel_metrics(inputs, std::slice::from_ref(output), || {
            let mut flops = (m as u64)
                .saturating_mul(self.n as u64)
                .saturating_mul(self.k as u64)
                .saturating_mul(2);
            if bias.is_some() {
                flops = flops.saturating_add((m as u64).saturating_mul(self.n as u64));
            }
            flops
        });
        if m == 0 {
            return Ok(());
        }

        let activation_ptr = cuptr(inputs[0].data_ptr::<u8>() as *const c_void);
        let packed_ptr = cuptr(inputs[1].data_ptr::<u8>() as *const c_void);
        let bias_opt_ptr = bias.map(|tensor| cuptr(tensor.data_ptr::<u8>() as *const c_void));
        let bias_ptr = bias_opt_ptr.unwrap_or(0);
        let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);

        if let Some(format) = self.q8 {
            return self.run_q8(
                format,
                activation_ptr,
                packed_ptr,
                bias_ptr,
                output_ptr,
                m,
                workspace,
            );
        }

        // Prefill path: L2-chunked dequantization + cuBLASLt GemmEx when M is
        // large enough to benefit, we are outside CUDA graph capture, and the
        // executor supplied a StepScoped workspace.
        if m >= self.arch.prefill_cublas_min_m
            && !self.runtime.is_capturing()?
            && let Some(ws) = workspace
            && let Some(layout) = self.prefill_workspace_layout(m, bias.is_some())?
            && ws.bytes() >= layout.total_bytes
        {
            let ws_ptr = cuptr(ws.ptr().as_ptr() as *const c_void);
            let projection_ptr = match intermediate {
                Some(intermediate) => {
                    require_dtype(
                        "unbiased projection backing",
                        intermediate.dtype,
                        DataType::Float32,
                    )?;
                    require_shape(
                        "unbiased projection backing",
                        intermediate.shape,
                        &[m * self.n],
                    )?;
                    if !intermediate.is_contiguous() {
                        return Err(error(
                            "provide a contiguous backing for the unbiased projection",
                        ));
                    }
                    cuptr(intermediate.data_ptr_mut::<u8>() as *const c_void)
                }
                None => output_ptr,
            };
            self.launch_prefill_cublas(
                layout,
                ws_ptr,
                activation_ptr,
                packed_ptr,
                if self.sealed_bias.is_some() {
                    None
                } else {
                    bias_opt_ptr
                },
                projection_ptr,
                m,
                k,
                blocks,
            )?;
            if let Some(sealed) = &self.sealed_bias {
                let projection = TensorView::new(
                    DevicePtr(projection_ptr as usize as *const c_void),
                    DataType::Float32,
                    output.shape,
                    output.strides,
                    output.device,
                );
                let bias = *bias.expect("sealed bias validated before dispatch");
                let add_inputs = if sealed.first {
                    [bias, projection]
                } else {
                    [projection, bias]
                };
                nxrt_ep_api::record_kernel_variant!(
                    "packed_projection_bias_materialized",
                    "unbiased packed projection + standard FP32 Add"
                );
                sealed
                    .add
                    .execute(&add_inputs, std::slice::from_mut(output))?;
            }
            return Ok(());
        }

        if let Some(fast_fmt) = FastBlockFormat::from_block_format(self.format) {
            if self.sealed_bias.is_some() {
                nxrt_ep_api::record_kernel_variant!(
                    "packed_projection_bias_direct",
                    "direct packed projection with ordered FP32 Add"
                );
            }
            return self.launch_fast_matmul(
                fast_fmt,
                activation_ptr,
                packed_ptr,
                bias_ptr,
                output_ptr,
                m,
                k,
                n,
                blocks,
            );
        }

        let grid_x = as_grid_x("N", n)?;
        let block_bytes = as_i32("block byte count", self.format.block_bytes())?;
        let qk = as_i32("block element count", self.format.qk())?;
        let (format, onnx) = self.legacy_decoder_params();

        if m == 1 {
            let (module, source) = gemv_module(onnx);
            let function = self.runtime.nvrtc_function(module, source, GEMV_ENTRY)?;
            let mut builder = self.runtime.stream().launch_builder(&function);
            builder
                .arg(&activation_ptr)
                .arg(&packed_ptr)
                .arg(&bias_ptr)
                .arg(&output_ptr)
                .arg(&k)
                .arg(&n)
                .arg(&blocks)
                .arg(&block_bytes)
                .arg(&qk)
                .arg(&format);
            // SAFETY: all tensors are dense and shape-checked, and the scalar ABI
            // matches `block_quantized_matmul_gemv_f32`.
            unsafe {
                builder.launch(LaunchConfig {
                    grid_dim: (grid_x, 1, 1),
                    block_dim: (BLOCK_THREADS, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|err| driver_err("launch BlockQuantizedMatMul GEMV", err))?;
        } else {
            let (module, source) = gemm_module(onnx);
            let function = self.runtime.nvrtc_function(module, source, GEMM_ENTRY)?;
            let m = as_u64("M", m)?;
            let launch_config = gemm_launch_config(m, grid_x)?;
            let mut builder = self.runtime.stream().launch_builder(&function);
            builder
                .arg(&activation_ptr)
                .arg(&packed_ptr)
                .arg(&bias_ptr)
                .arg(&output_ptr)
                .arg(&m)
                .arg(&k)
                .arg(&n)
                .arg(&blocks)
                .arg(&block_bytes)
                .arg(&qk)
                .arg(&format);
            // SAFETY: all tensors are dense and shape-checked, and the scalar ABI
            // matches `block_quantized_matmul_gemm_f32`.
            unsafe { builder.launch(launch_config) }
                .map_err(|err| driver_err("launch BlockQuantizedMatMul GEMM", err))?;
        }
        Ok(())
    }
}

impl Kernel for BlockQuantizedMatMulKernel {
    fn supports_metadata_output_shapes(&self) -> bool {
        self.sealed_bias.is_some()
    }

    fn resolve_output_shapes(
        &self,
        inputs: &[TensorMetadata<'_>],
    ) -> Result<Option<Vec<Vec<usize>>>> {
        if self.sealed_bias.is_none() {
            return Ok(None);
        }
        let [a, packed, bias] = inputs else {
            return Err(error(
                "sealed PackedProjectionBias requires activation, packed weight and bias",
            ));
        };
        if !a.present
            || !packed.present
            || !bias.present
            || a.dtype != DataType::Float32
            || packed.dtype != DataType::Uint8
            || bias.dtype != DataType::Float32
            || bias.shape != [self.n]
        {
            return Err(error(format!(
                "sealed PackedProjectionBias requires present Float32 activation, Uint8 weights and Float32 bias [{}]; got {inputs:?}",
                self.n
            )));
        }
        let mut shape = a.shape.to_vec();
        let Some(last) = shape.last_mut() else {
            return Err(error(
                "sealed PackedProjectionBias activation has no K dimension",
            ));
        };
        *last = self.n;
        let (m, _) =
            validate_tensor_layouts(a.shape, packed.shape, &shape, self.k, self.n, self.format)?;
        let elements = if m >= self.arch.prefill_cublas_min_m {
            m * self.n
        } else {
            0
        };
        Ok(Some(vec![vec![elements], shape]))
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        _outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let Some(a) = inputs.first() else {
            return Ok(WorkspacePreparation::Ready(WorkspaceRequirement::NONE));
        };
        if !a.present || a.dtype != DataType::Float32 || a.shape.is_empty() {
            return Ok(WorkspacePreparation::Ready(WorkspaceRequirement::NONE));
        }
        if a.shape[a.shape.len() - 1] != self.k {
            return Ok(WorkspacePreparation::Ready(WorkspaceRequirement::NONE));
        }
        let m = checked_product(&a.shape[..a.shape.len() - 1], "A leading dimension product")?;
        if let Some(format) = self.q8 {
            if m == 0 {
                return Ok(WorkspacePreparation::Ready(WorkspaceRequirement::NONE));
            }
            let layout = super::q8_projection::Q8Layout::new(format, m, self.k)?;
            let bytes = u64::try_from(layout.total)
                .map_err(|_| error("integer activation workspace size exceeds u64 limits"))?;
            // Decode-sized activations stay resident across requests like other
            // captured decode scratch; prefill-sized ones retire per step.
            let lifetime = if m <= Q8_PERSISTENT_MAX_ROWS {
                WorkspaceLifetime::SessionPersistent
            } else {
                WorkspaceLifetime::StepScoped
            };
            return Ok(WorkspacePreparation::Ready(WorkspaceRequirement {
                capacity: CapacityRange::exact(bytes),
                alignment: PREFILL_WORKSPACE_ALIGN,
                lifetime,
            }));
        }
        let has_bias = inputs.get(2).is_some_and(|meta| meta.present);
        let Some(layout) = self.prefill_workspace_layout(m, has_bias)? else {
            return Ok(WorkspacePreparation::Ready(WorkspaceRequirement::NONE));
        };
        let bytes = u64::try_from(layout.total_bytes)
            .map_err(|_| error("prefill workspace size exceeds u64 limits"))?;
        Ok(WorkspacePreparation::Ready(WorkspaceRequirement {
            capacity: CapacityRange::exact(bytes),
            alignment: PREFILL_WORKSPACE_ALIGN,
            lifetime: WorkspaceLifetime::StepScoped,
        }))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        kernel_execution_context: KernelExecutionContext<'_>,
    ) -> Result<()> {
        self.run(inputs, outputs, kernel_execution_context.workspace())
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        false
    }

    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        nxrt_ep_api::CaptureSupport::Supported
    }
}

pub(crate) fn unsupported_reason(node: &Node) -> Option<Cow<'static, str>> {
    if let Err(error) = super::packed_arithmetic::validate(node) {
        return Some(Cow::Owned(error.to_string()));
    }
    let format = match node.attr("format") {
        Some(attribute) => match attribute.as_str() {
            Some(format) => format,
            None => {
                return Some(Cow::Borrowed(
                    "BlockQuantizedMatMul: attribute 'format' must be a string naming a CUDA-supported block format",
                ));
            }
        },
        None => {
            return Some(Cow::Borrowed(
                "BlockQuantizedMatMul: missing required string attribute 'format' — export one of mxfp4, iq4_nl, iq4_xs, iq2_xxs, iq3_xxs, iq2_xs, iq2_s, iq3_s, iq1_s, iq1_m, q2_k, q3_k, q5_k, q6_k, or q8_0",
            ));
        }
    };
    if BlockFormat::parse_projection(format).is_err() {
        return Some(Cow::Owned(format!(
            "BlockQuantizedMatMul: CUDA does not support format '{format}' — re-export weights as mxfp4, iq4_nl, iq4_xs, iq2_xxs, iq3_xxs, iq2_xs, iq2_s, iq3_s, iq1_s, iq1_m, q2_k, q3_k, q5_k, q6_k, or q8_0"
        )));
    }

    for name in ["K", "N"] {
        match node.attr(name) {
            Some(attribute) => match attribute.as_int() {
                Some(value) if value > 0 => {}
                Some(value) => {
                    return Some(Cow::Owned(format!(
                        "BlockQuantizedMatMul: attribute '{name}' must be positive, got {value} — export the static matrix dimension"
                    )));
                }
                None => {
                    return Some(Cow::Owned(format!(
                        "BlockQuantizedMatMul: attribute '{name}' must be an integer — export the static matrix dimension"
                    )));
                }
            },
            None => {
                return Some(Cow::Owned(format!(
                    "BlockQuantizedMatMul: missing required positive integer attribute '{name}' — export the static matrix dimension"
                )));
            }
        }
    }
    None
}

fn required_positive_attr(node: &Node, name: &str) -> Result<usize> {
    let value = optional_int_attr(node, name)?
        .ok_or_else(|| error(format!("missing required integer attribute '{name}'")))?;
    if value <= 0 {
        return Err(error(format!(
            "attribute '{name}' must be positive, got {value}"
        )));
    }
    usize::try_from(value)
        .map_err(|_| error(format!("attribute '{name}'={value} exceeds usize limits")))
}

fn optional_int_attr(node: &Node, name: &str) -> Result<Option<i64>> {
    match node.attr(name) {
        Some(attribute) => attribute
            .as_int()
            .map(Some)
            .ok_or_else(|| error(format!("attribute '{name}' must be an integer"))),
        None => Ok(None),
    }
}

fn require_dtype(name: &str, got: DataType, expected: DataType) -> Result<()> {
    if got != expected {
        return Err(error(format!(
            "{name} must have dtype {expected:?}, got {got:?}"
        )));
    }
    Ok(())
}

fn require_shape(name: &str, got: &[usize], expected: &[usize]) -> Result<()> {
    if got != expected {
        return Err(error(format!(
            "{name} must have shape {expected:?}, got {got:?}"
        )));
    }
    Ok(())
}

fn validate_tensor_layouts(
    a_shape: &[usize],
    packed_shape: &[usize],
    output_shape: &[usize],
    k: usize,
    n: usize,
    format: BlockFormat,
) -> Result<(usize, usize)> {
    if a_shape.is_empty() || a_shape[a_shape.len() - 1] != k {
        return Err(error(format!(
            "A must have rank >= 1 and last dimension K={k}, got {a_shape:?}"
        )));
    }
    let m = checked_product(&a_shape[..a_shape.len() - 1], "A leading dimension product")?;
    let expected_output_shape = [&a_shape[..a_shape.len() - 1], &[n]].concat();
    require_shape("Y", output_shape, &expected_output_shape)?;

    let blocks = checked_div_ceil(k, format.qk(), "block count")?;
    let expected_3d = [n, blocks, format.block_bytes()];
    let flat_bytes = n
        .checked_mul(blocks)
        .and_then(|v| v.checked_mul(format.block_bytes()))
        .ok_or_else(|| error("packed_B byte count exceeds usize limits"))?;
    if packed_shape != expected_3d && packed_shape != [flat_bytes] {
        return Err(error(format!(
            "packed_B must have shape {expected_3d:?} or [{flat_bytes}], got {packed_shape:?}"
        )));
    }

    checked_tensor_layout("A", a_shape, DataType::Float32)?;
    checked_tensor_layout("packed_B", packed_shape, DataType::Uint8)?;
    checked_tensor_layout("Y", output_shape, DataType::Float32)?;
    Ok((m, blocks))
}

fn checked_product(factors: &[usize], context: &str) -> Result<usize> {
    let mut product = 1usize;
    let mut has_zero = false;
    for &factor in factors {
        if factor == 0 {
            has_zero = true;
        } else {
            product = product
                .checked_mul(factor)
                .ok_or_else(|| error(format!("{context} exceeds usize limits")))?;
        }
    }
    Ok(if has_zero { 0 } else { product })
}

fn checked_tensor_layout(name: &str, shape: &[usize], dtype: DataType) -> Result<usize> {
    let elements = checked_product(shape, &format!("{name} element count"))?;
    let bytes = elements
        .checked_mul(dtype.byte_size())
        .ok_or_else(|| error(format!("{name} byte count exceeds usize limits")))?;
    if bytes > isize::MAX as usize {
        return Err(error(format!(
            "{name} byte count {bytes} exceeds isize::MAX"
        )));
    }
    Ok(elements)
}

fn checked_div_ceil(value: usize, divisor: usize, context: &str) -> Result<usize> {
    value
        .checked_add(divisor - 1)
        .map(|adjusted| adjusted / divisor)
        .ok_or_else(|| error(format!("{context} exceeds usize limits")))
}

fn gemm_launch_config(m: u64, grid_x: u32) -> Result<LaunchConfig> {
    let row_tiles = m.div_ceil(u64::from(GEMM_TILE_M));
    let grid_y = u32::try_from(row_tiles.min(u64::from(GEMM_GRID_DIM_Y_CAP))).map_err(|_| {
        error(format!(
            "GEMM row-tile count {row_tiles} exceeds u32 limits"
        ))
    })?;
    Ok(LaunchConfig {
        grid_dim: (grid_x, grid_y, 1),
        block_dim: (BLOCK_THREADS, 1, 1),
        shared_mem_bytes: 0,
    })
}

fn as_i32(name: &str, value: usize) -> Result<i32> {
    i32::try_from(value).map_err(|_| error(format!("{name}={value} exceeds CUDA i32 limits")))
}

fn as_grid_x(name: &str, value: i32) -> Result<u32> {
    u32::try_from(value).map_err(|_| error(format!("{name}={value} exceeds CUDA grid-X limits")))
}

fn as_u64(name: &str, value: usize) -> Result<u64> {
    u64::try_from(value).map_err(|_| error(format!("{name}={value} exceeds CUDA u64 limits")))
}

fn error(message: impl Into<String>) -> EpError {
    EpError::KernelFailed(format!("cuda_ep {DOMAIN}::{OP}: {}", message.into()))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg_attr(
        not(feature = "gpu-tests"),
        ignore = "requires a CUDA device; enable gpu-tests"
    )]
    fn sealed_bias_matches_separate_cuda_add_on_each_route() {
        use cudarc::driver::result::memset_d8_async;
        use nxrt_ep_api::{DeviceId, DevicePtrMut};
        use nxrt_ir::{Attribute, NodeId};

        let provider = crate::CudaExecutionProvider::new_default().unwrap();
        let runtime = provider.runtime();
        let device = DeviceId::cuda(0);
        let k = 896;
        let n = 4793;
        let mut node = Node::new(NodeId(0), OP, vec![], vec![]);
        node.attributes.extend([
            ("K".into(), Attribute::Int(k as i64)),
            ("N".into(), Attribute::Int(n as i64)),
            ("format".into(), Attribute::String(b"gguf:q5_0".to_vec())),
        ]);
        let factory = BlockQuantizedMatMulFactory {
            runtime: runtime.clone(),
        };
        let reference = factory.create_impl(&node, None).unwrap();
        let fused = [
            factory.create_sealed_bias(&node, false).unwrap(),
            factory.create_sealed_bias(&node, true).unwrap(),
        ];
        let mut add = super::super::elementwise::BinaryKernel::new(
            super::super::elementwise::BinaryOp::Add,
            runtime.clone(),
        );
        add.configure_shape_facts(nxrt_ep_api::KernelShapeFacts {
            capture_eligible: true,
            ..Default::default()
        });
        let weight_shape = [n * (k / 32) * 22];
        let mut weights = vec![0; weight_shape[0]];
        for (i, block) in weights.chunks_exact_mut(22).enumerate() {
            block[..2].copy_from_slice(&0x2400u16.to_ne_bytes());
            for (j, x) in block[2..].iter_mut().enumerate() {
                *x = (i.wrapping_mul(13).wrapping_add(j * 23) % 253) as u8;
            }
        }
        let bias: Vec<_> = (0..n)
            .flat_map(|i| {
                let v = if i == 0 {
                    -0.0
                } else {
                    (i as f32 - 60.0) / 17.0
                };
                v.to_ne_bytes()
            })
            .collect();
        let bias_shape = [n];
        let w = runtime.alloc_raw(weights.len()).unwrap();
        let b = runtime.alloc_raw(bias.len()).unwrap();
        unsafe {
            runtime.htod(&weights, w).unwrap();
            runtime.htod(&bias, b).unwrap();
        }
        for (m, capture, offset) in [
            (1, false, 0),
            (1, true, 0),
            (9, false, 0),
            (9, false, 64),
            (9, true, 64),
            (17, false, 64),
            (9, false, 128),
        ] {
            let a_shape = [1, m, k];
            let y_shape = [1, m, n];
            let a_strides = [m as i64 * k as i64, k as i64, 1];
            let y_strides = [m as i64 * n as i64, n as i64, 1];
            let act: Vec<_> = (0..m * k)
                .flat_map(|i| (((i * 13 + 19) % 211) as f32 / 105.0 - 1.0).to_ne_bytes())
                .collect();
            let len = m * n * 4;
            let a_ptr = runtime.alloc_raw(act.len()).unwrap();
            let raw_alloc = runtime.alloc_raw(len + 128).unwrap();
            let raw = raw_alloc + offset;
            if offset == 64 {
                assert_eq!(raw % 128, 64, "exercise actual 64-byte alignment");
            }
            let y = runtime.alloc_raw(len + 4).unwrap();
            // Deliberately offset the final output: the unbiased projection
            // must still use the same aligned origin as the separate graph.
            unsafe { runtime.htod(&act, a_ptr).unwrap() };
            let view = |ptr, dtype, shape, strides| {
                TensorView::new(
                    DevicePtr(ptr as usize as *const c_void),
                    dtype,
                    shape,
                    strides,
                    device,
                )
            };
            let a = view(a_ptr, DataType::Float32, &a_shape, &a_strides);
            let w = view(w, DataType::Uint8, &weight_shape, &[1]);
            let b = view(b, DataType::Float32, &bias_shape, &[1]);
            let raw_view = view(raw, DataType::Float32, &y_shape, &y_strides);
            let out = |ptr| {
                TensorMut::new(
                    DevicePtrMut(ptr as usize as *mut c_void),
                    DataType::Float32,
                    &y_shape,
                    &y_strides,
                    device,
                )
            };
            let inputs = [a, w, b];
            let metadata = inputs
                .each_ref()
                .map(|t| TensorMetadata::new(t.dtype, t.shape, true));
            let output_meta = [OutputMetadata::tensor(DataType::Float32, &y_shape)];
            let make_workspace = |op: &dyn Kernel, metadata: &[TensorMetadata<'_>]| {
                let WorkspacePreparation::Ready(req) =
                    op.workspace_requirement(metadata, &output_meta).unwrap()
                else {
                    panic!("projection requires a concrete workspace plan")
                };
                let bytes = req.capacity.minimum() as usize;
                assert_eq!(bytes > 0, m >= 9);
                (bytes != 0).then(|| (runtime.alloc_raw(bytes).unwrap(), bytes))
            };
            let reference_ws = make_workspace(reference.as_ref(), &metadata[..2]);
            let workspace = |ws: Option<(u64, usize)>| {
                ws.map(|(ptr, bytes)| {
                    WorkspaceView::new(DevicePtrMut(ptr as usize as *mut c_void), bytes)
                })
            };
            let reference_kernel = reference
                .as_ref()
                .as_any()
                .downcast_ref::<BlockQuantizedMatMulKernel>()
                .unwrap();
            for (bias_first, fused_kernel) in fused.iter().enumerate() {
                let fused = fused_kernel
                    .as_ref()
                    .as_any()
                    .downcast_ref::<BlockQuantizedMatMulKernel>()
                    .unwrap();
                let fused_ws = make_workspace(fused, &metadata);
                assert_eq!(
                    reference_ws.map(|(_, bytes)| bytes),
                    fused_ws.map(|(_, bytes)| bytes),
                );
                let resolved = fused.resolve_output_shapes(&metadata).unwrap().unwrap();
                assert_eq!(resolved[0], [if m >= 9 { m * n } else { 0 }]);
                let projection_backing = || {
                    TensorMut::new(
                        DevicePtrMut(raw as usize as *mut c_void),
                        DataType::Float32,
                        &resolved[0],
                        &[1],
                        device,
                    )
                };
                let add_inputs = if bias_first == 0 {
                    [raw_view, b]
                } else {
                    [b, raw_view]
                };
                let project_then_add = || {
                    reference_kernel
                        .run(&inputs[..2], &mut [out(raw)], workspace(reference_ws))
                        .unwrap();
                    add.execute(&add_inputs, &mut [out(y + 4)]).unwrap();
                };
                let fused_project = || {
                    fused
                        .run(
                            &inputs,
                            &mut [projection_backing(), out(y + 4)],
                            workspace(fused_ws),
                        )
                        .unwrap()
                };
                project_then_add();
                fused_project();
                let execute = |kernels: &[&dyn Kernel], run: &dyn Fn()| {
                    if capture {
                        runtime.synchronize().unwrap();
                        runtime.begin_graph_capture(kernels).unwrap();
                        run();
                        runtime.end_graph_capture().unwrap();
                        runtime.replay_graph().unwrap();
                        runtime.synchronize().unwrap();
                        runtime.reset_graph().unwrap();
                    } else {
                        run();
                    }
                    let mut output = vec![0; len];
                    unsafe { runtime.dtoh(&mut output, y + 4).unwrap() };
                    output
                };
                unsafe { memset_d8_async(y + 4, 0xff, len, runtime.stream_ptr()).unwrap() };
                let expected = execute(&[reference_kernel, &add], &project_then_add);
                unsafe {
                    memset_d8_async(y + 4, 0xff, len, runtime.stream_ptr()).unwrap();
                    if let Some((ptr, bytes)) = fused_ws {
                        memset_d8_async(ptr, 0xff, bytes, runtime.stream_ptr()).unwrap();
                    }
                }
                let actual = execute(&[fused], &fused_project);
                assert!(
                    expected
                        .chunks_exact(4)
                        .all(|x| f32::from_ne_bytes(x.try_into().unwrap()).is_finite())
                );
                assert_eq!(
                    actual, expected,
                    "M={m} capture={capture} bias_first={bias_first}"
                );
                if let Some((ptr, _)) = fused_ws {
                    let mut first_weight = [0; 4];
                    unsafe { runtime.dtoh(&mut first_weight, ptr).unwrap() };
                    assert_eq!(
                        first_weight == [0xff; 4],
                        capture,
                        "materialization route did not match capture state"
                    );
                    if !capture {
                        let plan = fused.prefill_plan.lock().unwrap();
                        let plan = plan.as_ref().unwrap();
                        assert_eq!(plan.m, m);
                        assert!(
                            plan.n_chunk < n && plan.tail_plan.is_some(),
                            "expected a cuBLASLt tail plan"
                        );
                    }
                    unsafe { runtime.free_raw(ptr).unwrap() };
                }
            }
            unsafe {
                if let Some((ptr, _)) = reference_ws {
                    runtime.free_raw(ptr).unwrap()
                };
                runtime.free_raw(a_ptr).unwrap();
                runtime.free_raw(raw_alloc).unwrap();
                runtime.free_raw(y).unwrap();
            }
        }
        unsafe {
            runtime.free_raw(w).unwrap();
            runtime.free_raw(b).unwrap();
        }
    }
    use nxrt_ir::{Attribute, NodeId};

    #[test]
    fn placement_decline_names_unsupported_format_and_fix() {
        let mut node = Node::new(NodeId(0), "BlockQuantizedMatMul", vec![], vec![]);
        node.set_domain("pkg.nxrt._private");
        node.attributes
            .insert("format".into(), Attribute::String(b"q4_0".to_vec()));
        node.attributes.insert("K".into(), Attribute::Int(32));
        node.attributes.insert("N".into(), Attribute::Int(1));

        let reason = unsupported_reason(&node).expect("q4_0 must be declined");
        assert!(reason.contains("q4_0"), "{reason}");
        assert!(reason.contains("re-export weights"), "{reason}");
    }

    #[test]
    fn gemm_launch_config_caps_grid_y_and_keeps_all_row_tiles_reachable() {
        let row_tiles = u64::from(GEMM_GRID_DIM_Y_CAP) + 1;
        let m = (row_tiles - 1) * u64::from(GEMM_TILE_M) + 1;
        let config = gemm_launch_config(m, 7).unwrap();

        assert_eq!(config.grid_dim, (7, GEMM_GRID_DIM_Y_CAP, 1));
        assert!(config.grid_dim.1 <= CUDA_MAX_GRID_DIM_Y);
        assert!(row_tiles > u64::from(config.grid_dim.1));
        let final_tile = row_tiles - 1;
        let starting_block = final_tile % u64::from(config.grid_dim.1);
        let stride_iteration = final_tile / u64::from(config.grid_dim.1);
        assert_eq!(starting_block, 0);
        assert_eq!(stride_iteration, 1);
    }

    #[test]
    fn zero_leading_dimension_does_not_hide_nonzero_product_overflow() {
        let result = validate_tensor_layouts(
            &[0, usize::MAX, 2, 32],
            &[1, 1, MXFP4_BLOCK_BYTES],
            &[0, usize::MAX, 2, 1],
            32,
            1,
            BlockFormat::Mxfp4,
        );

        let error = result.unwrap_err().to_string();
        assert!(error.contains("A leading dimension product exceeds usize limits"));
    }

    #[test]
    fn legitimate_empty_tensor_layout_is_valid() {
        let result = validate_tensor_layouts(
            &[0, 32],
            &[3, 1, MXFP4_BLOCK_BYTES],
            &[0, 3],
            32,
            3,
            BlockFormat::Mxfp4,
        );

        assert_eq!(result.unwrap(), (0, 1));
    }

    #[test]
    fn tensor_layouts_reject_byte_counts_above_isize_max() {
        let oversized_m = isize::MAX as usize / std::mem::size_of::<f32>() + 1;
        let a_error = validate_tensor_layouts(
            &[oversized_m, 1],
            &[1, 1, MXFP4_BLOCK_BYTES],
            &[oversized_m, 1],
            1,
            1,
            BlockFormat::Mxfp4,
        )
        .unwrap_err()
        .to_string();
        assert!(a_error.contains("A byte count"));
        assert!(a_error.contains("exceeds isize::MAX"));

        let oversized_n = isize::MAX as usize / MXFP4_BLOCK_BYTES + 1;
        let packed_error = validate_tensor_layouts(
            &[0, 32],
            &[oversized_n, 1, MXFP4_BLOCK_BYTES],
            &[0, oversized_n],
            32,
            oversized_n,
            BlockFormat::Mxfp4,
        )
        .unwrap_err()
        .to_string();
        assert!(packed_error.contains("packed_B byte count"));
        assert!(packed_error.contains("exceeds isize::MAX"));

        let output_n = isize::MAX as usize / 20 + 1;
        let output_error = validate_tensor_layouts(
            &[5, 1],
            &[output_n, 1, MXFP4_BLOCK_BYTES],
            &[5, output_n],
            1,
            output_n,
            BlockFormat::Mxfp4,
        )
        .unwrap_err()
        .to_string();
        assert!(output_error.contains("Y byte count"));
        assert!(output_error.contains("exceeds isize::MAX"));
    }

    #[test]
    #[ignore = "GPU bandwidth microbenchmark; run with --ignored --nocapture on an idle CUDA GPU"]
    fn bqmm_decode_bandwidth_probe() {
        use cudarc::driver::result::event;
        use cudarc::driver::sys;
        use cudarc::driver::sys::CUdeviceptr;
        use nxrt_ep_api::{DevicePtr, DevicePtrMut};

        let Ok(provider) = crate::CudaExecutionProvider::new_default() else {
            eprintln!("skipping bqmm_decode_bandwidth_probe: CUDA unavailable");
            return;
        };
        let runtime = provider.runtime();
        runtime.bind().unwrap();

        let device = nxrt_ep_api::DeviceId::cuda(0);
        use nxrt_ir::dequantize_packed::Format;
        let (q4k, q5k, q6k, q8_0, q5_0) = (
            BlockFormat::Onnx(Format::Q4K),
            BlockFormat::Onnx(Format::Q5K),
            BlockFormat::Onnx(Format::Q6K),
            BlockFormat::Onnx(Format::Q8_0),
            BlockFormat::Onnx(Format::Q5_0),
        );
        // Real per-token projection mixes of Q4_K_M GGUF checkpoints:
        // (format, K, N, calls_per_token). Decode reads every weight cold from
        // DRAM, so each item rotates over enough distinct copies of its bank
        // to exceed twice the L2 capacity.
        type ProjectionMix = Vec<(BlockFormat, usize, usize, usize)>;
        let shape_sets: Vec<(&str, ProjectionMix)> = vec![
            (
                "Qwen3-1.7B",
                vec![
                    (q4k, 2048, 6144, 56),
                    (q4k, 2048, 2048, 56),
                    (q4k, 2048, 1024, 42),
                    (q6k, 2048, 1024, 14),
                    (q4k, 6144, 2048, 14),
                    (q6k, 6144, 2048, 14),
                    (q6k, 2048, 151_936, 1),
                ],
            ),
            (
                "Llama-3.2-3B",
                vec![
                    (q4k, 3072, 8192, 56),
                    (q4k, 3072, 3072, 56),
                    (q4k, 3072, 1024, 42),
                    (q6k, 3072, 1024, 14),
                    (q4k, 8192, 3072, 14),
                    (q6k, 8192, 3072, 14),
                    (q6k, 3072, 128_256, 1),
                ],
            ),
            (
                "gemma-3-1b",
                vec![
                    (q5_0, 1152, 6912, 52),
                    (q5_0, 1152, 256, 39),
                    (q5_0, 1152, 1024, 26),
                    (q4k, 1024, 1152, 26),
                    (q8_0, 1152, 256, 13),
                    (q4k, 6912, 1152, 13),
                    (q6k, 6912, 1152, 13),
                    (q8_0, 1152, 262_144, 1),
                ],
            ),
            (
                "Qwen3.5-2B",
                vec![
                    (q4k, 2048, 6144, 48),
                    (q4k, 2048, 2048, 24),
                    (q5k, 2048, 6144, 18),
                    (q5k, 2048, 2048, 18),
                    (q4k, 6144, 2048, 12),
                    (q6k, 6144, 2048, 12),
                    (q4k, 2048, 512, 8),
                    (q4k, 2048, 4096, 6),
                    (q6k, 2048, 512, 4),
                    (q6k, 2048, 248_320, 1),
                ],
            ),
        ];

        struct BenchItem {
            kernel: BlockQuantizedMatMulKernel,
            k: usize,
            n: usize,
            blocks: usize,
            block_bytes: usize,
            act_dev: CUdeviceptr,
            packed_devs: Vec<CUdeviceptr>,
            out_dev: CUdeviceptr,
            weight_bytes: f64,
        }

        impl BenchItem {
            fn launch(&self, device: nxrt_ep_api::DeviceId, copy: usize) {
                let a_shape = [1usize, self.k];
                let a_strides = [self.k as i64, 1];
                let b_shape = [self.n, self.blocks, self.block_bytes];
                let b_strides = [
                    (self.blocks * self.block_bytes) as i64,
                    self.block_bytes as i64,
                    1,
                ];
                let y_shape = [1usize, self.n];
                let y_strides = [self.n as i64, 1];
                let inputs = [
                    TensorView::new(
                        DevicePtr(self.act_dev as usize as *const c_void),
                        DataType::Float32,
                        &a_shape,
                        &a_strides,
                        device,
                    ),
                    TensorView::new(
                        DevicePtr(
                            self.packed_devs[copy % self.packed_devs.len()] as usize
                                as *const c_void,
                        ),
                        DataType::Uint8,
                        &b_shape,
                        &b_strides,
                        device,
                    ),
                ];
                let mut outputs = [TensorMut::new(
                    DevicePtrMut(self.out_dev as usize as *mut c_void),
                    DataType::Float32,
                    &y_shape,
                    &y_strides,
                    device,
                )];
                self.kernel.run(&inputs, &mut outputs, None).unwrap();
            }

            fn measure_captured_us(&self, device: nxrt_ep_api::DeviceId, reps: usize) -> f64 {
                // An integral number of rotations of at least 32 launches, so a
                // replay never re-reads a copy the previous replay just touched.
                let copies = self.packed_devs.len();
                let batch = copies * 32usize.div_ceil(copies);
                let runtime = &self.kernel.runtime;
                // Warm NVRTC compilation before graph capture.
                self.launch(device, 0);
                runtime.synchronize().unwrap();

                runtime.reset_graph().unwrap();
                runtime.begin_graph_capture(&[&self.kernel]).unwrap();
                for copy in 0..batch {
                    self.launch(device, copy);
                }
                runtime.end_graph_capture().unwrap();

                let mut samples = Vec::with_capacity(reps);
                for _ in 0..reps {
                    let start = event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).unwrap();
                    let end = event::create(sys::CUevent_flags::CU_EVENT_DEFAULT).unwrap();
                    // SAFETY: events belong to the bound CUDA context and stream.
                    unsafe {
                        event::record(start, runtime.stream_ptr()).unwrap();
                        runtime.replay_graph().unwrap();
                        event::record(end, runtime.stream_ptr()).unwrap();
                        event::synchronize(end).unwrap();
                        samples
                            .push(event::elapsed(start, end).unwrap() as f64 * 1e3 / batch as f64);
                        event::destroy(start).ok();
                        event::destroy(end).ok();
                    }
                }
                runtime.reset_graph().ok();
                samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
                samples[samples.len() / 2]
            }
        }

        let l2_bytes = runtime.capabilities().l2_cache_size() as usize;
        let make_item = |fmt: BlockFormat, k: usize, n: usize| -> BenchItem {
            let blocks = k.div_ceil(fmt.qk());
            let block_bytes = fmt.block_bytes();
            let packed_bytes = n * blocks * block_bytes;
            // Enough distinct copies that one rotation exceeds twice the L2.
            let copies = (2 * l2_bytes).div_ceil(packed_bytes).max(1);
            let act_bytes = k * 4;
            let out_bytes = n * 4;
            let act_dev = runtime.alloc_raw(act_bytes).unwrap();
            let packed_devs: Vec<_> = (0..copies)
                .map(|_| runtime.alloc_raw(packed_bytes).unwrap())
                .collect();
            let out_dev = runtime.alloc_raw(out_bytes).unwrap();
            // SAFETY: pointers are valid allocations from `alloc_raw` above.
            unsafe {
                cudarc::driver::result::memset_d8_async(
                    act_dev,
                    0,
                    act_bytes,
                    runtime.stream_ptr(),
                )
                .unwrap();
                for &packed_dev in &packed_devs {
                    cudarc::driver::result::memset_d8_async(
                        packed_dev,
                        0,
                        packed_bytes,
                        runtime.stream_ptr(),
                    )
                    .unwrap();
                }
                cudarc::driver::result::memset_d8_async(
                    out_dev,
                    0,
                    out_bytes,
                    runtime.stream_ptr(),
                )
                .unwrap();
            }
            runtime.synchronize().unwrap();
            let kernel = BlockQuantizedMatMulKernel {
                runtime: runtime.clone(),
                arch: crate::arch::BlockMatmulArchConfig::for_capabilities(runtime.capabilities()),
                format: fmt,
                k,
                n,
                q8: None,
                sealed_bias: None,
                prefill_plan: std::sync::Mutex::new(None),
            };
            BenchItem {
                kernel,
                k,
                n,
                blocks,
                block_bytes,
                act_dev,
                packed_devs,
                out_dev,
                weight_bytes: packed_bytes as f64,
            }
        };

        let free_item = |item: BenchItem| {
            // SAFETY: each pointer came from `alloc_raw` above and is freed once.
            unsafe {
                runtime.free_raw(item.act_dev).ok();
                for packed_dev in item.packed_devs {
                    runtime.free_raw(packed_dev).ok();
                }
                runtime.free_raw(item.out_dev).ok();
            }
        };

        // Ramp GPU clocks for >= 5s before taking timed measurements.
        let ramp = make_item(BlockFormat::Onnx(Format::Q4K), 2048, 6144);
        let ramp_start = std::time::Instant::now();
        while ramp_start.elapsed() < std::time::Duration::from_secs(5) {
            let _ = ramp.measure_captured_us(device, 5);
        }
        let first_q4k_us = ramp.measure_captured_us(device, 15);
        eprintln!(
            "\n=== BlockQuantizedMatMul M=1 Captured-Graph Bandwidth Probe (SMs={}, L2={} KiB) ===",
            runtime.capabilities().multiprocessor_count(),
            runtime.capabilities().l2_cache_size() / 1024,
        );
        // `table` is the production policy; `generic` reproduces the tier-agnostic
        // occupancy/L2 policy; the rest force one M == 1 entry.
        let entry_for = |tiling: crate::arch::DecodeM1Tiling| -> super::M1Entry {
            use crate::arch::DecodeM1Tiling;
            match tiling {
                DecodeM1Tiling::WarpsPerColumn(4) => ("bqmm_fast_m1_w4", 1, 4, 1),
                DecodeM1Tiling::WarpsPerColumn(_) => ("bqmm_fast_m1_w2", 1, 2, 1),
                DecodeM1Tiling::ColumnsPerWarp(4) => ("bqmm_fast_m1_c4", 1, 1, 4),
                DecodeM1Tiling::ColumnsPerWarp(2) => ("bqmm_fast_m1_c2", 1, 1, 2),
                DecodeM1Tiling::ColumnsPerWarp(_) => ("bqmm_fast_m1_w1", 1, 1, 1),
            }
        };
        let arch = crate::arch::BlockMatmulArchConfig::for_capabilities(runtime.capabilities());
        let generic_for = |n: usize, blocks: usize, row_bytes: usize| {
            entry_for(match arch.decode_warps_per_col(n, blocks) {
                1 => crate::arch::DecodeM1Tiling::ColumnsPerWarp(
                    arch.decode_cols_per_warp(n, row_bytes),
                ),
                warps => crate::arch::DecodeM1Tiling::WarpsPerColumn(warps),
            })
        };
        let forced: &[(&str, super::M1Entry)] = &[
            ("w1", ("bqmm_fast_m1_w1", 1, 1, 1)),
            ("c2", ("bqmm_fast_m1_c2", 1, 1, 2)),
            ("c4", ("bqmm_fast_m1_c4", 1, 1, 4)),
            ("w2", ("bqmm_fast_m1_w2", 1, 2, 1)),
            ("w4", ("bqmm_fast_m1_w4", 1, 4, 1)),
        ];
        eprintln!(
            "{:<6} {:>6} {:>7} {:>4} {:>8}  GB/s:   table generic{}",
            "format",
            "K",
            "N",
            "x",
            "MiB",
            forced
                .iter()
                .map(|(name, _)| format!("{name:>7}"))
                .collect::<String>()
        );

        for (model, shapes) in &shape_sets {
            let (mut table_us, mut generic_us, mut best_us) = (0.0f64, 0.0f64, 0.0f64);
            for &(fmt, k, n, calls) in shapes {
                let item = make_item(fmt, k, n);
                let row_bytes = item.blocks * item.block_bytes;
                let measure = |variant: Option<super::M1Entry>| {
                    M1_VARIANT_OVERRIDE.with(|cell| cell.set(variant));
                    let med_us = item.measure_captured_us(device, 15);
                    M1_VARIANT_OVERRIDE.with(|cell| cell.set(None));
                    med_us
                };
                let table = measure(None);
                let generic = measure(Some(generic_for(n, item.blocks, row_bytes)));
                let mut shape_best = table.min(generic);
                let gbps = |us: f64| item.weight_bytes / (us * 1e3);
                let mut row = format!("{:>7.1}{:>8.1}", gbps(table), gbps(generic));
                for &(_, entry) in forced {
                    let us = measure(Some(entry));
                    shape_best = shape_best.min(us);
                    row.push_str(&format!("{:>7.1}", gbps(us)));
                }
                table_us += table * calls as f64;
                generic_us += generic * calls as f64;
                best_us += shape_best * calls as f64;
                eprintln!(
                    "{:<6} {:>6} {:>7} {:>4} {:>8.2}  {row}",
                    block_format_label(fmt),
                    k,
                    n,
                    calls,
                    item.weight_bytes / (1024.0 * 1024.0),
                );
                free_item(item);
            }
            eprintln!(
                "  -> {model} GEMV-only ms/tok: table {:.2}, generic {:.2}, best-per-shape {:.2}",
                table_us / 1e3,
                generic_us / 1e3,
                best_us / 1e3,
            );
        }

        let end_q4k_us = ramp.measure_captured_us(device, 15);
        let drift_pct = (end_q4k_us - first_q4k_us) / first_q4k_us * 100.0;
        eprintln!(
            "Clock drift check (q4_k gate/up): start={first_q4k_us:.2} us, end={end_q4k_us:.2} us ({drift_pct:+.1}%)\n"
        );
        free_item(ramp);

        fn block_format_label(format: BlockFormat) -> &'static str {
            match format {
                BlockFormat::Onnx(format) => format.name().trim_start_matches("gguf:"),
                _ => "other",
            }
        }
    }
}

#[cfg(test)]
mod arithmetic_claim_tests {
    #[test]
    fn claim_refuses_quantized_arithmetic_before_device_or_format_resolution() {
        let mut node =
            nxrt_ir::Node::new(nxrt_ir::NodeId(0), "BlockQuantizedMatMul", vec![], vec![]);
        node.attributes.insert(
            "activation_arithmetic".into(),
            nxrt_ir::Attribute::String(b"q8_0".to_vec()),
        );
        node.attributes
            .insert("block_layout_version".into(), nxrt_ir::Attribute::Int(2));
        let reason =
            super::unsupported_reason(&node).expect("CUDA must decline explicit q8 arithmetic");
        assert!(
            reason.contains("activation_arithmetic") && reason.contains("CUDA EP"),
            "{reason}"
        );
    }
}
