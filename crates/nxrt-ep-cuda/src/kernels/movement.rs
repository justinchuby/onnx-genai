//! Dtype-agnostic CUDA kernels for ONNX construction and movement operators.

use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use cudarc::driver::{LaunchConfig, PushKernelArg, sys::CUdeviceptr};
use nxrt_ep_api::{
    DeviceGraphResource, DevicePtrMut, EpError, Kernel, KernelFactory, Result, TensorMut,
    TensorView, ViewOutput, WorkspaceLayout, WorkspaceView,
};
use nxrt_ir::transpose::packed_lane_bits;
use nxrt_ir::{Attribute, DataType, Node, compute_contiguous_strides};

use super::elementwise::{broadcast_strides, u64_bytes};
use crate::device_metadata::DeviceMetadataCache;
use crate::error::{driver_err, not_implemented};
use crate::runtime::{CudaRuntime, cuptr};

const BLOCK: u32 = 256;

/// Production-path counters for explicit CUDA `Transpose` materialization.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MovementExecutionStats {
    pub transpose_launches: u64,
    pub capture_recordings: u64,
    pub persistent_metadata_bytes: u64,
    pub materialization_bytes: u64,
}

static TRANSPOSE_LAUNCHES: AtomicU64 = AtomicU64::new(0);
static TRANSPOSE_CAPTURE_RECORDINGS: AtomicU64 = AtomicU64::new(0);
static TRANSPOSE_METADATA_BYTES_LAST: AtomicU64 = AtomicU64::new(0);
static TRANSPOSE_MATERIALIZATION_BYTES_LAST: AtomicU64 = AtomicU64::new(0);

pub fn movement_execution_stats() -> MovementExecutionStats {
    MovementExecutionStats {
        transpose_launches: TRANSPOSE_LAUNCHES.load(Ordering::Relaxed),
        capture_recordings: TRANSPOSE_CAPTURE_RECORDINGS.load(Ordering::Relaxed),
        persistent_metadata_bytes: TRANSPOSE_METADATA_BYTES_LAST.load(Ordering::Relaxed),
        materialization_bytes: TRANSPOSE_MATERIALIZATION_BYTES_LAST.load(Ordering::Relaxed),
    }
}

pub fn reset_movement_execution_stats() {
    TRANSPOSE_LAUNCHES.store(0, Ordering::Relaxed);
    TRANSPOSE_CAPTURE_RECORDINGS.store(0, Ordering::Relaxed);
    TRANSPOSE_METADATA_BYTES_LAST.store(0, Ordering::Relaxed);
    TRANSPOSE_MATERIALIZATION_BYTES_LAST.store(0, Ordering::Relaxed);
}

const MOVEMENT_SOURCE: &str = r#"
extern "C" __global__ void expand_bytes(
    const unsigned char* input, unsigned char* output,
    const unsigned long long* metadata, int rank,
    int elem_bytes, unsigned long long elements) {
  const unsigned long long* dims = metadata;
  const unsigned long long* strides = metadata + rank;
  for (unsigned long long out = blockIdx.x * blockDim.x + threadIdx.x; out < elements;
       out += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long rem = out, src = 0;
    for (int axis = rank - 1; axis >= 0; --axis) {
      unsigned long long coord = rem % dims[axis];
      rem /= dims[axis];
      src += coord * strides[axis];
    }
    for (int byte = 0; byte < elem_bytes; ++byte)
      output[out * elem_bytes + byte] = input[src * elem_bytes + byte];
  }
}

extern "C" __global__ void transpose_bytes(
    const unsigned char* input, unsigned char* output,
    const unsigned long long* metadata, int rank,
    int elem_bytes, unsigned long long elements) {
  const unsigned long long* dims = metadata;
  const unsigned long long* strides = metadata + rank;
  for (unsigned long long out = blockIdx.x * blockDim.x + threadIdx.x; out < elements;
       out += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long rem = out, src = 0;
    for (int axis = rank - 1; axis >= 0; --axis) {
      unsigned long long coord = rem % dims[axis];
      rem /= dims[axis];
      src += coord * strides[axis];
    }
    for (int byte = 0; byte < elem_bytes; ++byte)
      output[out * elem_bytes + byte] = input[src * elem_bytes + byte];
  }
}

extern "C" __global__ void transpose_packed(
    const unsigned char* input, unsigned char* output,
    const unsigned long long* metadata, int rank,
    int bits, unsigned long long elements) {
  const unsigned long long* dims = metadata;
  const unsigned long long* strides = metadata + rank;
  const unsigned int lanes = 8 / bits;
  const unsigned int mask = (1u << bits) - 1;
  const unsigned long long bytes = elements / lanes + (elements % lanes != 0);
  // Own the entire destination byte; threads never race on packed lanes.
  for (unsigned long long byte = blockIdx.x * blockDim.x + threadIdx.x; byte < bytes;
       byte += (unsigned long long)gridDim.x * blockDim.x) {
    const unsigned long long first = byte * lanes;
    unsigned int packed = 0;
    for (unsigned int lane = 0; lane < lanes && lane < elements - first; ++lane) {
      unsigned long long rem = first + lane, src = 0;
      for (int axis = rank - 1; axis >= 0; --axis) {
        const unsigned long long coord = rem % dims[axis];
        rem /= dims[axis];
        src += coord * strides[axis];
      }
      const unsigned int value = (input[src / lanes] >> ((src % lanes) * bits)) & mask;
      packed |= value << (lane * bits);
    }
    output[byte] = (unsigned char)packed;
  }
}

extern "C" __global__ void slice_bytes(
    const unsigned char* input, unsigned char* output,
    const unsigned long long* dims, const long long* strides,
    long long base, int rank, int elem_bytes, unsigned long long elements) {
  for (unsigned long long out = blockIdx.x * blockDim.x + threadIdx.x; out < elements;
       out += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long rem = out;
    long long src = base;
    for (int axis = rank - 1; axis >= 0; --axis) {
      unsigned long long coord = rem % dims[axis];
      rem /= dims[axis];
      src += (long long)coord * strides[axis];
    }
    for (int byte = 0; byte < elem_bytes; ++byte)
      output[out * elem_bytes + byte] = input[src * elem_bytes + byte];
  }
}

extern "C" __global__ void tile_bytes(
    const unsigned char* input, unsigned char* output,
    const unsigned long long* metadata, int rank,
    int elem_bytes, unsigned long long elements) {
  const unsigned long long* out_dims = metadata;
  const unsigned long long* in_dims = metadata + rank;
  const unsigned long long* in_strides = metadata + 2 * rank;
  for (unsigned long long out = blockIdx.x * blockDim.x + threadIdx.x; out < elements;
       out += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long rem = out, src = 0;
    for (int axis = rank - 1; axis >= 0; --axis) {
      unsigned long long coord = rem % out_dims[axis];
      rem /= out_dims[axis];
      src += (coord % in_dims[axis]) * in_strides[axis];
    }
    for (int byte = 0; byte < elem_bytes; ++byte)
      output[out * elem_bytes + byte] = input[src * elem_bytes + byte];
  }
}

extern "C" __global__ void concat_chunk_bytes(
    const unsigned char* input, unsigned char* output,
    unsigned long long elements, unsigned long long input_axis,
    unsigned long long output_axis, unsigned long long axis_prefix,
    unsigned long long inner, int elem_bytes) {
  for (unsigned long long src = blockIdx.x * blockDim.x + threadIdx.x; src < elements;
       src += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long inner_index = src % inner;
    unsigned long long axis_index = (src / inner) % input_axis;
    unsigned long long outer = src / (inner * input_axis);
    unsigned long long dst = ((outer * output_axis + axis_prefix + axis_index) * inner)
                           + inner_index;
    for (int byte = 0; byte < elem_bytes; ++byte)
      output[dst * elem_bytes + byte] = input[src * elem_bytes + byte];
  }
}

extern "C" __global__ void split_chunk_bytes(
    const unsigned char* input, unsigned char* output,
    unsigned long long elements, unsigned long long input_axis,
    unsigned long long output_axis, unsigned long long axis_prefix,
    unsigned long long inner, int elem_bytes) {
  for (unsigned long long dst = blockIdx.x * blockDim.x + threadIdx.x; dst < elements;
       dst += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long inner_index = dst % inner;
    unsigned long long axis_index = (dst / inner) % output_axis;
    unsigned long long outer = dst / (inner * output_axis);
    unsigned long long src = ((outer * input_axis + axis_prefix + axis_index) * inner)
                           + inner_index;
    for (int byte = 0; byte < elem_bytes; ++byte)
      output[dst * elem_bytes + byte] = input[src * elem_bytes + byte];
  }
}

// Copy into a contiguous output of `rank` <= 4 coalesced dims, counted in
// units of sizeof(U). Dims and source strides are right-aligned in four
// slots (slot 3 innermost). Offsets wrap in I: every partial sum is the offset
// of a real source element, so the modular result is exact whenever the
// largest source offset fits I.
template <typename U, typename I>
__device__ __forceinline__ void strided_copy_impl(
    const U* __restrict__ input, U* __restrict__ output, int rank,
    I d1, I d2, I d3, I s0, I s1, I s2, I s3, I base, I total) {
  // The loop counter stays 64-bit so the grid stride cannot wrap past `total`.
  for (unsigned long long index = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
       index < (unsigned long long)total;
       index += (unsigned long long)gridDim.x * blockDim.x) {
    const I out = (I)index;
    I rem = out;
    I src = base;
    if (rank == 1) {
      src += rem * s3;
    } else {
      src += (rem % d3) * s3;
      rem /= d3;
      if (rank == 2) {
        src += rem * s2;
      } else {
        src += (rem % d2) * s2;
        rem /= d2;
        if (rank == 3) {
          src += rem * s1;
        } else {
          src += (rem % d1) * s1 + (rem / d1) * s0;
        }
      }
    }
    output[out] = input[src];
  }
}

#define STRIDED_COPY_ENTRY(NAME, U, I)                                                   \
  extern "C" __global__ void NAME(const U* __restrict__ input, U* __restrict__ output,  \
                                  int rank, I d1, I d2, I d3, I s0, I s1, I s2, I s3,   \
                                  I base, I total) {                                     \
    strided_copy_impl<U, I>(input, output, rank, d1, d2, d3, s0, s1, s2, s3, base,       \
                            total);                                                      \
  }

STRIDED_COPY_ENTRY(strided_copy_u1_32, unsigned char, unsigned int)
STRIDED_COPY_ENTRY(strided_copy_u2_32, unsigned short, unsigned int)
STRIDED_COPY_ENTRY(strided_copy_u4_32, unsigned int, unsigned int)
STRIDED_COPY_ENTRY(strided_copy_u8_32, uint2, unsigned int)
STRIDED_COPY_ENTRY(strided_copy_u16_32, uint4, unsigned int)
STRIDED_COPY_ENTRY(strided_copy_u1_64, unsigned char, unsigned long long)
STRIDED_COPY_ENTRY(strided_copy_u2_64, unsigned short, unsigned long long)
STRIDED_COPY_ENTRY(strided_copy_u4_64, unsigned int, unsigned long long)
STRIDED_COPY_ENTRY(strided_copy_u8_64, uint2, unsigned long long)
STRIDED_COPY_ENTRY(strided_copy_u16_64, uint4, unsigned long long)

// Batched 2D transpose through a 32x32 shared tile:
// out[b][r][c] = in[base + b * batch_stride + r + c * col_stride], so both the
// source rows and the output rows are read and written coalesced.
template <typename U>
__device__ __forceinline__ void transpose_tiled_impl(
    const U* __restrict__ input, U* __restrict__ output,
    unsigned long long rows, unsigned long long cols, unsigned long long base,
    unsigned long long batch_stride, unsigned long long col_stride) {
  __shared__ U tile[32][33];
  const unsigned long long r0 = (unsigned long long)blockIdx.x * 32ULL;
  const unsigned long long c0 = (unsigned long long)blockIdx.y * 32ULL;
  const unsigned long long b = blockIdx.z;
  const U* src = input + base + b * batch_stride;
  U* dst = output + b * rows * cols;
  const unsigned long long r = r0 + threadIdx.x;
  for (unsigned int j = threadIdx.y; j < 32U; j += blockDim.y) {
    const unsigned long long c = c0 + j;
    if (r < rows && c < cols) {
      tile[j][threadIdx.x] = src[r + c * col_stride];
    }
  }
  __syncthreads();
  const unsigned long long c = c0 + threadIdx.x;
  for (unsigned int j = threadIdx.y; j < 32U; j += blockDim.y) {
    const unsigned long long rr = r0 + j;
    if (rr < rows && c < cols) {
      dst[rr * cols + c] = tile[threadIdx.x][j];
    }
  }
}

#define TRANSPOSE_TILED_ENTRY(NAME, U)                                                   \
  extern "C" __global__ void NAME(const U* __restrict__ input, U* __restrict__ output,  \
                                  unsigned long long rows, unsigned long long cols,      \
                                  unsigned long long base,                               \
                                  unsigned long long batch_stride,                       \
                                  unsigned long long col_stride) {                       \
    transpose_tiled_impl<U>(input, output, rows, cols, base, batch_stride, col_stride);  \
  }

TRANSPOSE_TILED_ENTRY(transpose_tiled_u1, unsigned char)
TRANSPOSE_TILED_ENTRY(transpose_tiled_u2, unsigned short)
TRANSPOSE_TILED_ENTRY(transpose_tiled_u4, unsigned int)
TRANSPOSE_TILED_ENTRY(transpose_tiled_u8, uint2)
"#;

fn arity(
    op: &str,
    inputs: &[TensorView],
    outputs: &[TensorMut],
    min: usize,
    max: usize,
    out: usize,
) -> Result<()> {
    if !(min..=max).contains(&inputs.len()) || outputs.len() != out {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep {op}: expected {min}..={max} inputs and {out} outputs, got {} and {}",
            inputs.len(),
            outputs.len()
        )));
    }
    Ok(())
}

fn require_dense(op: &str, inputs: &[TensorView], outputs: &[TensorMut]) -> Result<()> {
    if inputs.iter().any(|v| !v.is_absent() && !v.is_contiguous())
        || outputs.iter().any(|v| !v.is_contiguous())
    {
        return Err(not_implemented(format!(
            "{op} with non-contiguous input/output"
        )));
    }
    Ok(())
}

fn fixed_width(op: &str, dtype: DataType) -> Result<usize> {
    let bytes = dtype.byte_size();
    if bytes == 0 {
        Err(not_implemented(format!(
            "{op} for packed or variable-width dtype {dtype:?}"
        )))
    } else {
        Ok(bytes)
    }
}

fn product(dims: &[usize], op: &str) -> Result<usize> {
    dims.iter().try_fold(1usize, |n, &d| {
        n.checked_mul(d)
            .ok_or_else(|| EpError::KernelFailed(format!("cuda_ep {op}: shape product overflow")))
    })
}

fn grid(elements: usize) -> u32 {
    (elements as u64).div_ceil(BLOCK as u64).clamp(1, 65_535) as u32
}

/// A materializing copy into a contiguous output, reduced to the cheapest
/// kernel that reproduces it.
#[derive(Clone, Debug, PartialEq, Eq)]
enum CopyPlan {
    /// `strided_copy_*`: up to four coalesced dims (outermost first) and their
    /// source strides, both counted in `unit`-byte copy units.
    Strided {
        unit: usize,
        dims: Vec<u64>,
        strides: Vec<i64>,
        base: i64,
    },
    /// `transpose_tiled_*`: `out[b][r][c] = in[base + b * batch_stride + r +
    /// c * col_stride]`, in elements.
    Transpose {
        elem: usize,
        batch: u64,
        rows: u64,
        cols: u64,
        base: i64,
        batch_stride: i64,
        col_stride: i64,
    },
    /// More than four coalesced dims: the metadata-table kernels.
    Generic,
}

/// Plan copying the source elements at `base + sum(coord[k] * strides[k])`
/// (in elements) into a contiguous output of shape `dims`. Unit axes are
/// dropped and axes that are also contiguous in the source are merged; a
/// source-contiguous inner run is copied in the widest unit (up to 16 bytes)
/// that divides the run, every stride, the base offset and both pointers.
fn plan_copy(
    dims: &[usize],
    strides: &[i64],
    base: i64,
    elem: usize,
    input_ptr: u64,
    output_ptr: u64,
) -> CopyPlan {
    if dims.contains(&0) {
        return CopyPlan::Strided {
            unit: elem,
            dims: vec![0],
            strides: vec![1],
            base: 0,
        };
    }
    // A view may start at any byte, so copy element-misaligned tensors in
    // bytes: each element becomes an inner axis of `elem` contiguous bytes.
    if !input_ptr.is_multiple_of(elem as u64) || !output_ptr.is_multiple_of(elem as u64) {
        let width = elem as i64;
        let byte_dims = dims.iter().copied().chain([elem]).collect::<Vec<_>>();
        let byte_strides = strides
            .iter()
            .map(|&stride| stride * width)
            .chain([1])
            .collect::<Vec<_>>();
        return plan_copy(
            &byte_dims,
            &byte_strides,
            base * width,
            1,
            input_ptr,
            output_ptr,
        );
    }
    let mut axes: Vec<(u64, i64)> = Vec::with_capacity(dims.len());
    for (&dim, &stride) in dims.iter().zip(strides).rev() {
        if dim == 1 {
            continue;
        }
        match axes.last_mut() {
            Some(inner) if stride == inner.1 * inner.0 as i64 => inner.0 *= dim as u64,
            _ => axes.push((dim as u64, stride)),
        }
    }
    axes.reverse();
    if axes.is_empty() {
        axes.push((1, 1));
    }
    let rank = axes.len();
    let (inner_dim, inner_stride) = axes[rank - 1];
    if inner_stride != 1
        && (2..=3).contains(&rank)
        && axes[rank - 2].1 == 1
        && matches!(elem, 1 | 2 | 4 | 8)
    {
        let (rows, _) = axes[rank - 2];
        let (batch, batch_stride) = if rank == 3 { axes[0] } else { (1, 0) };
        if rows.div_ceil(32) <= i32::MAX as u64
            && inner_dim.div_ceil(32) <= 65_535
            && batch <= 65_535
        {
            return CopyPlan::Transpose {
                elem,
                batch,
                rows,
                cols: inner_dim,
                base,
                batch_stride,
                col_stride: inner_stride,
            };
        }
    }
    if rank > 4 {
        return CopyPlan::Generic;
    }
    let mut unit = elem;
    if inner_stride == 1 {
        for candidate in [16usize, 8, 4, 2] {
            if candidate <= elem || candidate % elem != 0 {
                continue;
            }
            let lanes = (candidate / elem) as u64;
            if inner_dim.is_multiple_of(lanes)
                && axes[..rank - 1]
                    .iter()
                    .all(|&(_, stride)| stride.rem_euclid(lanes as i64) == 0)
                && base.rem_euclid(lanes as i64) == 0
                && input_ptr.is_multiple_of(candidate as u64)
                && output_ptr.is_multiple_of(candidate as u64)
            {
                unit = candidate;
                break;
            }
        }
    }
    let lanes = (unit / elem) as i64;
    let dims = axes
        .iter()
        .enumerate()
        .map(|(axis, &(dim, _))| {
            if axis == rank - 1 {
                dim / lanes as u64
            } else {
                dim
            }
        })
        .collect();
    let strides = axes
        .iter()
        .enumerate()
        .map(|(axis, &(_, stride))| {
            if axis == rank - 1 {
                stride
            } else {
                stride / lanes
            }
        })
        .collect();
    CopyPlan::Strided {
        unit,
        dims,
        strides,
        base: base / lanes,
    }
}

/// Launch a [`CopyPlan`] other than [`CopyPlan::Generic`]. `input_units` bounds
/// the source offsets so 32-bit indexing is chosen only when it is exact.
fn launch_copy_plan(
    runtime: &CudaRuntime,
    op: &str,
    plan: &CopyPlan,
    input_ptr: CUdeviceptr,
    output_ptr: CUdeviceptr,
    input_bytes: usize,
) -> Result<()> {
    match plan {
        CopyPlan::Generic => Err(EpError::KernelFailed(format!(
            "cuda_ep {op}: the generic copy plan needs the metadata-table kernels"
        ))),
        CopyPlan::Strided {
            unit,
            dims,
            strides,
            base,
        } => {
            let total = dims.iter().product::<u64>();
            if total == 0 {
                return Ok(());
            }
            let rank = dims.len();
            let mut slot_dims = [1u64; 4];
            let mut slot_strides = [0i64; 4];
            slot_dims[4 - rank..].copy_from_slice(dims);
            slot_strides[4 - rank..].copy_from_slice(strides);
            let narrow = total <= u32::MAX as u64 && (input_bytes / unit) as u64 <= u32::MAX as u64;
            let entry = match (unit, narrow) {
                (1, true) => "strided_copy_u1_32",
                (2, true) => "strided_copy_u2_32",
                (4, true) => "strided_copy_u4_32",
                (8, true) => "strided_copy_u8_32",
                (16, true) => "strided_copy_u16_32",
                (1, false) => "strided_copy_u1_64",
                (2, false) => "strided_copy_u2_64",
                (4, false) => "strided_copy_u4_64",
                (8, false) => "strided_copy_u8_64",
                (16, false) => "strided_copy_u16_64",
                _ => {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep {op}: no strided copy kernel for {unit}-byte units"
                    )));
                }
            };
            let func = runtime.nvrtc_function("movement_ops", MOVEMENT_SOURCE, entry)?;
            let rank = rank as i32;
            let mut builder = runtime.stream().launch_builder(&func);
            builder.arg(&input_ptr).arg(&output_ptr).arg(&rank);
            // Two's-complement truncation: offsets wrap in the kernel's index
            // width, which `narrow` guarantees holds the largest offset.
            let narrow_args = [
                slot_dims[1] as u32,
                slot_dims[2] as u32,
                slot_dims[3] as u32,
                slot_strides[0] as u32,
                slot_strides[1] as u32,
                slot_strides[2] as u32,
                slot_strides[3] as u32,
                *base as u32,
                total as u32,
            ];
            let wide_args = [
                slot_dims[1],
                slot_dims[2],
                slot_dims[3],
                slot_strides[0] as u64,
                slot_strides[1] as u64,
                slot_strides[2] as u64,
                slot_strides[3] as u64,
                *base as u64,
                total,
            ];
            if narrow {
                for value in &narrow_args {
                    builder.arg(value);
                }
            } else {
                for value in &wide_args {
                    builder.arg(value);
                }
            }
            // SAFETY: the plan addresses only source elements of the checked
            // input view and `total` units of the contiguous output.
            unsafe {
                builder.launch(LaunchConfig {
                    grid_dim: (grid(total as usize), 1, 1),
                    block_dim: (BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map(|_| ())
            .map_err(|e| driver_err(&format!("launch {entry}"), e))
        }
        CopyPlan::Transpose {
            elem,
            batch,
            rows,
            cols,
            base,
            batch_stride,
            col_stride,
        } => {
            let entry = match elem {
                1 => "transpose_tiled_u1",
                2 => "transpose_tiled_u2",
                4 => "transpose_tiled_u4",
                8 => "transpose_tiled_u8",
                _ => {
                    return Err(EpError::KernelFailed(format!(
                        "cuda_ep {op}: no tiled transpose for {elem}-byte elements"
                    )));
                }
            };
            let func = runtime.nvrtc_function("movement_ops", MOVEMENT_SOURCE, entry)?;
            let base = *base as u64;
            let batch_stride = *batch_stride as u64;
            let col_stride = *col_stride as u64;
            let mut builder = runtime.stream().launch_builder(&func);
            builder
                .arg(&input_ptr)
                .arg(&output_ptr)
                .arg(rows)
                .arg(cols)
                .arg(&base)
                .arg(&batch_stride)
                .arg(&col_stride);
            // SAFETY: as above; the grid covers rows x cols x batch exactly.
            unsafe {
                builder.launch(LaunchConfig {
                    grid_dim: (
                        rows.div_ceil(32) as u32,
                        cols.div_ceil(32) as u32,
                        *batch as u32,
                    ),
                    block_dim: (32, 8, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map(|_| ())
            .map_err(|e| driver_err(&format!("launch {entry}"), e))
        }
    }
}

fn host_ints(runtime: &CudaRuntime, view: &TensorView, op: &str) -> Result<Vec<i64>> {
    if !matches!(view.dtype, DataType::Int32 | DataType::Int64) {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep {op}: integer metadata input must be Int32 or Int64, got {:?}",
            view.dtype
        )));
    }
    if !view.is_contiguous() {
        return Err(not_implemented(format!("{op} with strided metadata input")));
    }
    let mut bytes = vec![0u8; view.dtype.storage_bytes(view.numel())];
    if !bytes.is_empty() {
        unsafe { runtime.dtoh(&mut bytes, cuptr(view.data_ptr::<u8>() as *const c_void))? };
    }
    Ok(match view.dtype {
        DataType::Int32 => bytes
            .chunks_exact(4)
            .map(|v| i32::from_ne_bytes(v.try_into().unwrap()) as i64)
            .collect(),
        DataType::Int64 => bytes
            .chunks_exact(8)
            .map(|v| i64::from_ne_bytes(v.try_into().unwrap()))
            .collect(),
        _ => unreachable!(),
    })
}

fn persistent_metadata_payload(values: &[u64]) -> Vec<u8> {
    let sentinel = [0u64];
    u64_bytes(if values.is_empty() { &sentinel } else { values }).to_vec()
}

#[derive(Clone, Debug)]
pub(super) struct PersistentMetadata {
    storage: DeviceMetadataCache<Vec<u64>>,
}

impl PersistentMetadata {
    pub(super) fn new(runtime: Arc<CudaRuntime>) -> Self {
        Self {
            storage: DeviceMetadataCache::new(runtime),
        }
    }

    pub(super) fn stage(&self, values: &[u64], label: &str) -> Result<Self> {
        let mut candidate = self.clone();
        candidate.storage.get_or_prepare(
            label,
            |cached| cached.as_slice() == values,
            || Ok((values.to_vec(), persistent_metadata_payload(values))),
        )?;
        Ok(candidate)
    }

    pub(super) fn ptr(&self, op: &str) -> Result<CUdeviceptr> {
        self.storage.allocation().map(|allocation| allocation.ptr()).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "cuda_ep {op}: persistent metadata has not been prepared; stage the exact metadata before launching or capturing"
            ))
        })
    }

    pub(super) fn allocation_bytes(&self) -> usize {
        self.storage
            .allocation()
            .map_or(0, |allocation| allocation.bytes())
    }

    pub(super) fn device_graph_resource(&self) -> Option<DeviceGraphResource> {
        self.storage.device_graph_resource()
    }
}

pub(super) fn launch_persistent_metadata(
    runtime: &CudaRuntime,
    entry: &'static str,
    input: &TensorView,
    output: &mut TensorMut,
    metadata_ptr: CUdeviceptr,
) -> Result<()> {
    let elements = output.numel();
    if elements == 0 {
        return Ok(());
    }
    let elem_bytes = i32::try_from(fixed_width(entry, input.dtype)?).map_err(|_| {
        EpError::KernelFailed(format!("cuda_ep {entry}: element width exceeds i32"))
    })?;
    launch_metadata_movement(
        runtime,
        entry,
        input,
        output,
        metadata_ptr,
        elem_bytes,
        elements,
    )
}

fn launch_metadata_movement(
    runtime: &CudaRuntime,
    entry: &'static str,
    input: &TensorView,
    output: &mut TensorMut,
    metadata_ptr: CUdeviceptr,
    width: i32,
    work_items: usize,
) -> Result<()> {
    if work_items == 0 {
        return Ok(());
    }
    let rank = i32::try_from(output.shape.len())
        .map_err(|_| EpError::KernelFailed(format!("cuda_ep {entry}: rank exceeds i32")))?;
    let elements_u64 = output.numel() as u64;
    let func = runtime.nvrtc_function("movement_ops", MOVEMENT_SOURCE, entry)?;
    let input_ptr = cuptr(input.data_ptr::<u8>() as *const c_void);
    let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
    let mut builder = runtime.stream().launch_builder(&func);
    builder
        .arg(&input_ptr)
        .arg(&output_ptr)
        .arg(&metadata_ptr)
        .arg(&rank)
        .arg(&width)
        .arg(&elements_u64);
    unsafe {
        builder.launch(LaunchConfig {
            grid_dim: (grid(work_items), 1, 1),
            block_dim: (BLOCK, 1, 1),
            shared_mem_bytes: 0,
        })
    }
    .map_err(|e| driver_err(&format!("launch {entry}"), e))?;
    Ok(())
}

fn copy_reshape(
    runtime: &CudaRuntime,
    op: &str,
    input: &TensorView,
    output: &mut TensorMut,
) -> Result<()> {
    if input.dtype != output.dtype || input.numel() != output.numel() {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep {op}: input/output dtype and element count must match"
        )));
    }
    let bytes = input.dtype.storage_bytes(input.numel());
    if bytes != 0 {
        let src = cuptr(input.data_ptr::<u8>() as *const c_void);
        let dst = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
        if src != dst {
            // Stream-ordered device copy on the EP's compute stream: the producer
            // that wrote `input` and every downstream consumer of `output` are
            // enqueued on the same stream, so the copy is implicitly ordered with
            // both without a host-blocking `synchronize()`. This keeps Reshape/
            // Squeeze off the default-stream `cuMemcpyDtoD` sync path (which drains
            // the stream on every call and is illegal during CUDA-graph capture),
            // while preserving the same-stream ordering that guarantees correctness.
            unsafe {
                runtime.dtod_async(src, dst, bytes)?;
            }
        }
    }
    Ok(())
}

pub struct ReshapeFactory {
    pub runtime: Arc<CudaRuntime>,
}
pub struct SqueezeFactory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for ReshapeFactory {
    fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ReshapeKernel {
            runtime: self.runtime.clone(),
            warmed_signature: Mutex::new(None),
        }))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ReshapeCaptureSignature {
    dtype: DataType,
    input_shape: Vec<usize>,
    output_shape: Vec<usize>,
}

#[derive(Debug)]
struct ReshapeKernel {
    runtime: Arc<CudaRuntime>,
    warmed_signature: Mutex<Option<ReshapeCaptureSignature>>,
}

impl Kernel for ReshapeKernel {
    fn may_produce_views(&self, _input_dtypes: &[DataType]) -> bool {
        true
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        arity("Reshape", inputs, outputs, 1, 2, 1)?;
        require_dense("Reshape", inputs, outputs)?;
        let capturing = self.runtime.is_capturing()?;
        let signature = ReshapeCaptureSignature {
            dtype: inputs[0].dtype,
            input_shape: inputs[0].shape.to_vec(),
            output_shape: outputs[0].shape.to_vec(),
        };
        let mut warmed_signature = self.warmed_signature.lock().map_err(|_| {
            EpError::KernelFailed("cuda_ep Reshape: capture signature lock was poisoned".into())
        })?;
        if capturing && warmed_signature.as_ref() != Some(&signature) {
            return Err(EpError::KernelFailed(
                "cuda_ep Reshape: shape or dtype changed during CUDA graph capture; warm the exact signature first".into(),
            ));
        }
        copy_reshape(&self.runtime, "Reshape", &inputs[0], &mut outputs[0])?;
        if !capturing {
            *warmed_signature = Some(signature);
        }
        Ok(())
    }

    fn supports_strided_input(&self, _idx: usize) -> bool {
        false
    }

    /// Zero-copy fast path: a `Reshape` of a dense/contiguous input is a pure
    /// metadata reinterpretation of the same device bytes, so alias the input's
    /// backing buffer instead of issuing a full device-to-device copy (the
    /// dominant per-forward cost measured on decode — 416 calls/forward). The
    /// executor records the alias, pins the source buffer for the lifetime of
    /// the view's consumers, and skips both allocation and `execute`.
    ///
    /// Capture-safety: this launches nothing, so nothing is recorded into either
    /// device-graph slot — a view is trivially replay-stable (the pinned source
    /// keeps a fixed pointer across capture and every replay; the Stage-2 buffer
    /// signature rebuilds the plan if a source is ever reallocated). The
    /// executor-resolved `output_shapes` is authoritative, so we never read the
    /// device-resident shape operand (`inputs[1]`) — a host sync that would be
    /// illegal during capture. Warming the capture signature here keeps
    /// `capture_support()` reporting `Supported` so the classifier folds this
    /// node into the surrounding captured segment rather than an eager seam.
    fn view_outputs(
        &self,
        inputs: &[TensorView],
        output_shapes: &[Vec<usize>],
        num_outputs: usize,
    ) -> Option<Vec<ViewOutput>> {
        if num_outputs != 1 || output_shapes.len() != 1 {
            return None;
        }
        let data = inputs.first()?;
        // Sub-byte / zero-width element types have no fixed element stride, and a
        // strided input cannot be flattened to a contiguous view without moving
        // bytes: fall back to the copy path in both cases.
        if data.dtype.byte_size() == 0 || !data.is_contiguous() {
            return None;
        }
        let shape = output_shapes[0].clone();
        // A reshape preserves element count; guard against any shape-inference
        // disagreement (and integer overflow) before aliasing.
        let out_numel = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
        if out_numel != data.numel() {
            return None;
        }
        // Only commit capture metadata after the alias layout is representable.
        let strides = compute_contiguous_strides(&shape).ok()?;
        if let Ok(mut warmed) = self.warmed_signature.lock() {
            *warmed = Some(ReshapeCaptureSignature {
                dtype: data.dtype,
                input_shape: data.shape.to_vec(),
                output_shape: shape.clone(),
            });
        }
        Some(vec![ViewOutput {
            input_index: 0,
            strides,
            shape,
            byte_offset: data.byte_offset,
        }])
    }

    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        match self.warmed_signature.lock() {
            Ok(signature) if signature.is_some() => nxrt_ep_api::CaptureSupport::Supported,
            Ok(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "Reshape must warm its exact shape/dtype copy signature before capture",
            ),
            Err(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "Reshape capture signature lock was poisoned",
            ),
        }
    }
}

macro_rules! copy_factory {
    ($factory:ident, $kernel:ident, $op:literal, $min:literal, $max:literal) => {
        impl KernelFactory for $factory {
            fn create(&self, _node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
                Ok(Box::new($kernel {
                    runtime: self.runtime.clone(),
                    warmed_signature: Mutex::new(None),
                }))
            }
        }
        #[derive(Debug)]
        struct $kernel {
            runtime: Arc<CudaRuntime>,
            warmed_signature: Mutex<Option<ReshapeCaptureSignature>>,
        }
        impl Kernel for $kernel {
            fn may_produce_views(&self, _input_dtypes: &[DataType]) -> bool {
                true
            }
            fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
                arity($op, inputs, outputs, $min, $max, 1)?;
                require_dense($op, inputs, outputs)?;
                let capturing = self.runtime.is_capturing()?;
                let mut warmed = self.warmed_signature.lock().map_err(|_| {
                    EpError::KernelFailed(format!(
                        "cuda_ep {}: capture signature lock was poisoned",
                        $op
                    ))
                })?;
                if capturing {
                    let sig = warmed.as_ref().ok_or_else(|| {
                        EpError::KernelFailed(format!(
                            "cuda_ep {}: capture started before the fixed shape was warmed",
                            $op
                        ))
                    })?;
                    if sig.dtype != inputs[0].dtype
                        || sig.input_shape != inputs[0].shape
                        || sig.output_shape != outputs[0].shape
                    {
                        return Err(EpError::KernelFailed(format!(
                            "cuda_ep {}: shape or dtype changed during CUDA graph capture",
                            $op
                        )));
                    }
                }
                copy_reshape(&self.runtime, $op, &inputs[0], &mut outputs[0])?;
                if !capturing {
                    *warmed = Some(ReshapeCaptureSignature {
                        dtype: inputs[0].dtype,
                        input_shape: inputs[0].shape.to_vec(),
                        output_shape: outputs[0].shape.to_vec(),
                    });
                }
                Ok(())
            }
            fn supports_strided_input(&self, _idx: usize) -> bool {
                false
            }
            fn view_outputs(
                &self,
                inputs: &[TensorView],
                output_shapes: &[Vec<usize>],
                num_outputs: usize,
            ) -> Option<Vec<ViewOutput>> {
                if num_outputs != 1 || output_shapes.len() != 1 {
                    return None;
                }
                let data = inputs.first()?;
                if data.dtype.byte_size() == 0 || !data.is_contiguous() {
                    return None;
                }
                let shape = output_shapes[0].clone();
                let out_numel = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
                if out_numel != data.numel() {
                    return None;
                }
                let strides = compute_contiguous_strides(&shape).ok()?;
                if let Ok(mut warmed) = self.warmed_signature.lock() {
                    *warmed = Some(ReshapeCaptureSignature {
                        dtype: data.dtype,
                        input_shape: data.shape.to_vec(),
                        output_shape: shape.clone(),
                    });
                }
                Some(vec![ViewOutput {
                    input_index: 0,
                    strides,
                    shape,
                    byte_offset: data.byte_offset,
                }])
            }
            fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
                match self.warmed_signature.lock() {
                    Ok(signature) if signature.is_some() => nxrt_ep_api::CaptureSupport::Supported,
                    Ok(_) => nxrt_ep_api::CaptureSupport::unsupported(format!(
                        "{} must warm its exact shape/dtype signature before capture",
                        $op
                    )),
                    Err(_) => nxrt_ep_api::CaptureSupport::unsupported(format!(
                        "{} capture signature lock was poisoned",
                        $op
                    )),
                }
            }
        }
    };
}
copy_factory!(SqueezeFactory, SqueezeKernel, "Squeeze", 1, 2);

pub struct IdentityFactory {
    pub runtime: Arc<CudaRuntime>,
}
pub struct FlattenFactory {
    pub runtime: Arc<CudaRuntime>,
}
copy_factory!(IdentityFactory, IdentityKernel, "Identity", 1, 1);
copy_factory!(FlattenFactory, FlattenKernel, "Flatten", 1, 1);

pub struct UnsqueezeFactory {
    pub runtime: Arc<CudaRuntime>,
}
impl KernelFactory for UnsqueezeFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(UnsqueezeKernel {
            runtime: self.runtime.clone(),
            axes: node
                .attr("axes")
                .and_then(Attribute::as_ints)
                .map(<[i64]>::to_vec),
            warmed_signature: Mutex::new(None),
        }))
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct UnsqueezeCaptureSignature {
    dtype: DataType,
    input_shape: Vec<usize>,
    output_shape: Vec<usize>,
    axes_len: usize,
}
#[derive(Debug)]
struct UnsqueezeKernel {
    runtime: Arc<CudaRuntime>,
    axes: Option<Vec<i64>>,
    warmed_signature: Mutex<Option<UnsqueezeCaptureSignature>>,
}
impl Kernel for UnsqueezeKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        arity("Unsqueeze", inputs, outputs, 1, 2, 1)?;
        require_dense("Unsqueeze", inputs, outputs)?;
        let capturing = self.runtime.is_capturing()?;
        let mut warmed_signature = self.warmed_signature.lock().map_err(|_| {
            EpError::KernelFailed("cuda_ep Unsqueeze: capture signature lock was poisoned".into())
        })?;
        let axes_len = if capturing {
            let signature = warmed_signature.as_ref().ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep Unsqueeze: capture started before the fixed shape was warmed".into(),
                )
            })?;
            if signature.dtype != inputs[0].dtype
                || signature.input_shape != inputs[0].shape
                || signature.output_shape != outputs[0].shape
            {
                return Err(EpError::KernelFailed(
                    "cuda_ep Unsqueeze: shape or dtype changed during CUDA graph capture".into(),
                ));
            }
            signature.axes_len
        } else if let Some(axes_input) = inputs.get(1).filter(|v| !v.is_absent()) {
            if axes_input.shape.len() > 1 {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep Unsqueeze: expected 1D axes tensor, got shape {:?}",
                    axes_input.shape
                )));
            }
            axes_input.numel()
        } else {
            self.axes
                .as_ref()
                .ok_or_else(|| {
                    EpError::KernelFailed(
                        "cuda_ep Unsqueeze: axes input or attribute is required".into(),
                    )
                })?
                .len()
        };
        if outputs[0].shape.len() != inputs[0].shape.len() + axes_len {
            return Err(EpError::KernelFailed(
                "cuda_ep Unsqueeze: output rank mismatch".into(),
            ));
        }
        copy_reshape(&self.runtime, "Unsqueeze", &inputs[0], &mut outputs[0])?;
        if !capturing {
            *warmed_signature = Some(UnsqueezeCaptureSignature {
                dtype: inputs[0].dtype,
                input_shape: inputs[0].shape.to_vec(),
                output_shape: outputs[0].shape.to_vec(),
                axes_len,
            });
        }
        Ok(())
    }
    fn may_produce_views(&self, _input_dtypes: &[DataType]) -> bool {
        true
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        false
    }
    fn view_outputs(
        &self,
        inputs: &[TensorView],
        output_shapes: &[Vec<usize>],
        num_outputs: usize,
    ) -> Option<Vec<ViewOutput>> {
        if num_outputs != 1 || output_shapes.len() != 1 {
            return None;
        }
        let data = inputs.first()?;
        if data.dtype.byte_size() == 0 || !data.is_contiguous() {
            return None;
        }
        let axes_len = if let Some(axes_input) = inputs.get(1).filter(|v| !v.is_absent()) {
            if axes_input.shape.len() > 1 {
                return None;
            }
            axes_input.numel()
        } else {
            self.axes.as_ref()?.len()
        };
        let shape = output_shapes[0].clone();
        if shape.len() != data.shape.len() + axes_len {
            return None;
        }
        let out_numel = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))?;
        if out_numel != data.numel() {
            return None;
        }
        let strides = compute_contiguous_strides(&shape).ok()?;
        if let Ok(mut warmed) = self.warmed_signature.lock() {
            *warmed = Some(UnsqueezeCaptureSignature {
                dtype: data.dtype,
                input_shape: data.shape.to_vec(),
                output_shape: shape.clone(),
                axes_len,
            });
        }
        Some(vec![ViewOutput {
            input_index: 0,
            strides,
            shape,
            byte_offset: data.byte_offset,
        }])
    }
    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        match self.warmed_signature.lock() {
            Ok(signature) if signature.is_some() => nxrt_ep_api::CaptureSupport::Supported,
            Ok(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "Unsqueeze must warm its fixed axes/shape signature before capture",
            ),
            Err(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "Unsqueeze capture signature lock was poisoned",
            ),
        }
    }
}

pub struct ExpandFactory {
    pub runtime: Arc<CudaRuntime>,
}
impl KernelFactory for ExpandFactory {
    fn create(&self, _: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ExpandKernel {
            runtime: self.runtime.clone(),
            metadata: Mutex::new(PersistentMetadata::new(self.runtime.clone())),
            warmed_signature: Mutex::new(None),
        }))
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct ExpandCaptureSignature {
    dtype: DataType,
    input_shape: Vec<usize>,
    output_shape: Vec<usize>,
}
#[derive(Debug)]
struct ExpandKernel {
    runtime: Arc<CudaRuntime>,
    metadata: Mutex<PersistentMetadata>,
    warmed_signature: Mutex<Option<ExpandCaptureSignature>>,
}
impl Kernel for ExpandKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        arity("Expand", inputs, outputs, 2, 2, 1)?;
        require_dense("Expand", inputs, outputs)?;
        if inputs[0].dtype != outputs[0].dtype {
            return Err(EpError::KernelFailed(
                "cuda_ep Expand: output dtype must match input".into(),
            ));
        }
        let out_shape = outputs[0].shape.to_vec();
        let expected =
            nxrt_ir::broadcast_shapes(inputs[0].shape, &out_shape).map_err(EpError::Ir)?;
        if expected != out_shape {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Expand: output shape {out_shape:?}, expected broadcast shape {expected:?}"
            )));
        }
        let capturing = self.runtime.is_capturing()?;
        let signature = ExpandCaptureSignature {
            dtype: inputs[0].dtype,
            input_shape: inputs[0].shape.to_vec(),
            output_shape: out_shape.clone(),
        };
        let mut warmed_signature = self.warmed_signature.lock().map_err(|_| {
            EpError::KernelFailed("cuda_ep Expand: capture signature lock was poisoned".into())
        })?;
        if capturing && warmed_signature.as_ref() != Some(&signature) {
            return Err(EpError::KernelFailed(
                "cuda_ep Expand: shape or dtype changed during CUDA graph capture; warm the exact signature first".into(),
            ));
        }
        let mut metadata = out_shape.iter().map(|&v| v as u64).collect::<Vec<_>>();
        metadata.extend(broadcast_strides(inputs[0].shape, &out_shape)?);
        let mut metadata_cache = self.metadata.lock().map_err(|_| {
            EpError::KernelFailed("cuda_ep Expand: metadata lock was poisoned".into())
        })?;
        let metadata_candidate = metadata_cache.stage(&metadata, "Expand metadata")?;
        let metadata_ptr = metadata_candidate.ptr("Expand")?;
        launch_persistent_metadata(
            &self.runtime,
            "expand_bytes",
            &inputs[0],
            &mut outputs[0],
            metadata_ptr,
        )?;
        if !capturing {
            *metadata_cache = metadata_candidate;
            *warmed_signature = Some(signature);
        }
        Ok(())
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        false
    }
    fn device_graph_resources(&self) -> Vec<DeviceGraphResource> {
        self.metadata
            .lock()
            .ok()
            .and_then(|metadata| metadata.device_graph_resource())
            .into_iter()
            .collect()
    }
    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        match self.warmed_signature.lock() {
            Ok(signature) if signature.is_some() => nxrt_ep_api::CaptureSupport::Supported,
            Ok(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "Expand must warm its exact shape/dtype signature before capture",
            ),
            Err(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "Expand capture signature lock was poisoned",
            ),
        }
    }
}

pub struct TransposeFactory {
    pub runtime: Arc<CudaRuntime>,
}
impl KernelFactory for TransposeFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let perm = node
            .attr("perm")
            .and_then(Attribute::as_ints)
            .map(<[i64]>::to_vec);
        Ok(Box::new(TransposeKernel {
            runtime: self.runtime.clone(),
            perm,
            metadata: Mutex::new(PersistentMetadata::new(self.runtime.clone())),
            warmed_signature: Mutex::new(None),
        }))
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct TransposeCaptureSignature {
    dtype: DataType,
    input_shape: Vec<usize>,
    output_shape: Vec<usize>,
    perm: Vec<i64>,
}
#[derive(Debug)]
struct TransposeKernel {
    runtime: Arc<CudaRuntime>,
    perm: Option<Vec<i64>>,
    metadata: Mutex<PersistentMetadata>,
    warmed_signature: Mutex<Option<TransposeCaptureSignature>>,
}
impl Kernel for TransposeKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        arity("Transpose", inputs, outputs, 1, 1, 1)?;
        require_dense("Transpose", inputs, outputs)?;
        if inputs[0].dtype != outputs[0].dtype {
            return Err(EpError::KernelFailed(
                "cuda_ep Transpose: output dtype must match input".into(),
            ));
        }
        let rank = inputs[0].shape.len();
        let perm = self
            .perm
            .clone()
            .unwrap_or_else(|| (0..rank as i64).rev().collect());
        if perm.len() != rank {
            return Err(EpError::KernelFailed(
                "cuda_ep Transpose: perm rank mismatch".into(),
            ));
        }
        let in_strides = compute_contiguous_strides(inputs[0].shape)?;
        let mut seen = vec![false; rank];
        let mut expected = Vec::with_capacity(rank);
        let mut metadata = outputs[0]
            .shape
            .iter()
            .map(|&v| v as u64)
            .collect::<Vec<_>>();
        for &axis in &perm {
            let axis = usize::try_from(axis).map_err(|_| {
                EpError::KernelFailed("cuda_ep Transpose: negative perm axis".into())
            })?;
            if axis >= rank || seen[axis] {
                return Err(EpError::KernelFailed(
                    "cuda_ep Transpose: perm must be an axis permutation".into(),
                ));
            }
            seen[axis] = true;
            expected.push(inputs[0].shape[axis]);
            metadata.push(in_strides[axis] as u64);
        }
        if outputs[0].shape != expected {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Transpose: output shape {:?}, expected {expected:?}",
                outputs[0].shape
            )));
        }
        let capturing = self.runtime.is_capturing()?;
        let signature = TransposeCaptureSignature {
            dtype: inputs[0].dtype,
            input_shape: inputs[0].shape.to_vec(),
            output_shape: outputs[0].shape.to_vec(),
            perm: perm.clone(),
        };
        let mut warmed_signature = self.warmed_signature.lock().map_err(|_| {
            EpError::KernelFailed("cuda_ep Transpose: capture signature lock was poisoned".into())
        })?;
        if capturing && warmed_signature.as_ref() != Some(&signature) {
            return Err(EpError::KernelFailed(
                "cuda_ep Transpose: shape or dtype changed during CUDA graph capture; warm the exact signature first".into(),
            ));
        }
        let mut persistent = self.metadata.lock().map_err(|_| {
            EpError::KernelFailed("cuda_ep Transpose: metadata lock was poisoned".into())
        })?;
        let metadata_candidate = persistent.stage(&metadata, "Transpose metadata")?;
        let metadata_ptr = metadata_candidate.ptr("Transpose")?;
        let metadata_bytes = metadata_candidate.allocation_bytes();
        if let Some(bits) = packed_lane_bits(inputs[0].dtype) {
            let work_items = outputs[0].byte_size();
            launch_metadata_movement(
                &self.runtime,
                "transpose_packed",
                &inputs[0],
                &mut outputs[0],
                metadata_ptr,
                bits as i32,
                work_items,
            )?;
        } else {
            let elem = fixed_width("Transpose", inputs[0].dtype)?;
            let input_ptr = cuptr(inputs[0].data_ptr::<u8>() as *const c_void);
            let output_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
            let strides = metadata[rank..]
                .iter()
                .map(|&stride| stride as i64)
                .collect::<Vec<_>>();
            let plan = plan_copy(outputs[0].shape, &strides, 0, elem, input_ptr, output_ptr);
            if plan == CopyPlan::Generic {
                launch_persistent_metadata(
                    &self.runtime,
                    "transpose_bytes",
                    &inputs[0],
                    &mut outputs[0],
                    metadata_ptr,
                )?;
            } else if outputs[0].numel() != 0 {
                launch_copy_plan(
                    &self.runtime,
                    "Transpose",
                    &plan,
                    input_ptr,
                    output_ptr,
                    inputs[0].byte_size(),
                )?;
            }
        }
        TRANSPOSE_LAUNCHES.fetch_add(1, Ordering::Relaxed);
        TRANSPOSE_METADATA_BYTES_LAST.store(metadata_bytes as u64, Ordering::Relaxed);
        TRANSPOSE_MATERIALIZATION_BYTES_LAST
            .store(outputs[0].byte_size() as u64, Ordering::Relaxed);
        if capturing {
            TRANSPOSE_CAPTURE_RECORDINGS.fetch_add(1, Ordering::Relaxed);
        }
        if !capturing {
            *persistent = metadata_candidate;
            *warmed_signature = Some(signature);
        }
        Ok(())
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        false
    }
    /// A permutation that keeps every non-unit axis in order moves only unit
    /// axes, so each element keeps its contiguous offset and the output can
    /// alias the input (decode-time `[1, 1, C] -> [1, C, 1]` transposes).
    fn view_outputs(
        &self,
        inputs: &[TensorView],
        output_shapes: &[Vec<usize>],
        num_outputs: usize,
    ) -> Option<Vec<ViewOutput>> {
        if num_outputs != 1 || output_shapes.len() != 1 {
            return None;
        }
        let data = inputs.first()?;
        if data.dtype.byte_size() == 0 || !data.is_contiguous() {
            return None;
        }
        let rank = data.shape.len();
        let perm = self
            .perm
            .clone()
            .unwrap_or_else(|| (0..rank as i64).rev().collect());
        if perm.len() != rank {
            return None;
        }
        let mut seen = vec![false; rank];
        let mut kept = Vec::with_capacity(rank);
        let mut shape = Vec::with_capacity(rank);
        for &axis in &perm {
            let axis = usize::try_from(axis).ok().filter(|&axis| axis < rank)?;
            if std::mem::replace(&mut seen[axis], true) {
                return None;
            }
            shape.push(data.shape[axis]);
            if data.shape[axis] != 1 {
                kept.push(axis);
            }
        }
        if output_shapes[0] != shape || !kept.is_sorted() {
            return None;
        }
        let strides = compute_contiguous_strides(&shape).ok()?;
        // Outside capture, also stage the materialization metadata: a later
        // capture that cannot take the view (a bound output) materializes
        // with whatever this warmup left, so a warmed signature must always
        // have its metadata.
        if !self.runtime.is_capturing().ok()? {
            let in_strides = compute_contiguous_strides(data.shape).ok()?;
            let metadata = shape
                .iter()
                .map(|&dim| dim as u64)
                .chain(perm.iter().map(|&axis| in_strides[axis as usize] as u64))
                .collect::<Vec<_>>();
            let mut warmed = self.warmed_signature.lock().ok()?;
            let mut persistent = self.metadata.lock().ok()?;
            let staged = persistent.stage(&metadata, "Transpose metadata").ok()?;
            *persistent = staged;
            *warmed = Some(TransposeCaptureSignature {
                dtype: data.dtype,
                input_shape: data.shape.to_vec(),
                output_shape: shape.clone(),
                perm,
            });
        }
        Some(vec![ViewOutput {
            input_index: 0,
            strides,
            shape,
            byte_offset: data.byte_offset,
        }])
    }
    fn device_graph_resources(&self) -> Vec<DeviceGraphResource> {
        self.metadata
            .lock()
            .ok()
            .and_then(|metadata| metadata.device_graph_resource())
            .into_iter()
            .collect()
    }
    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        match self.warmed_signature.lock() {
            Ok(signature) if signature.is_some() => nxrt_ep_api::CaptureSupport::Supported,
            Ok(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "Transpose must warm its exact shape/dtype signature before capture",
            ),
            Err(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "Transpose capture signature lock was poisoned",
            ),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct SlicePlan {
    start: i64,
    step: i64,
    count: usize,
}
fn slice_plan(
    shape: &[usize],
    starts: &[i64],
    ends: &[i64],
    axes: &[i64],
    steps: &[i64],
) -> Result<Vec<SlicePlan>> {
    if starts.len() != ends.len() || starts.len() != axes.len() || starts.len() != steps.len() {
        return Err(EpError::KernelFailed(
            "cuda_ep Slice: starts/ends/axes/steps length mismatch".into(),
        ));
    }
    let rank = shape.len();
    let mut plan = shape
        .iter()
        .map(|&count| SlicePlan {
            start: 0,
            step: 1,
            count,
        })
        .collect::<Vec<_>>();
    for i in 0..starts.len() {
        let axis = if axes[i] < 0 {
            axes[i] + rank as i64
        } else {
            axes[i]
        };
        if !(0..rank as i64).contains(&axis) {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Slice: axis {} out of range",
                axes[i]
            )));
        }
        let dim = shape[axis as usize] as i64;
        let step = steps[i];
        if step == 0 {
            return Err(EpError::KernelFailed(
                "cuda_ep Slice: step must be non-zero".into(),
            ));
        }
        if dim == 0 {
            plan[axis as usize] = SlicePlan {
                start: 0,
                step,
                count: 0,
            };
            continue;
        }
        let mut start = starts[i];
        let mut end = ends[i];
        if start < 0 {
            start += dim;
        }
        if end < 0 {
            end += dim;
        }
        let (start, end) = if step < 0 {
            (start.clamp(0, dim - 1), end.clamp(-1, dim - 1))
        } else {
            (start.clamp(0, dim), end.clamp(0, dim))
        };
        let count = if step > 0 && end > start {
            ((end - start + step - 1) / step) as usize
        } else if step < 0 && start > end {
            ((start - end + (-step) - 1) / (-step)) as usize
        } else {
            0
        };
        plan[axis as usize] = SlicePlan { start, step, count };
    }
    Ok(plan)
}

/// The two tables are read together and share one physical lifetime. This
/// invocation-local description owns no device memory or cached binding state.
struct SliceMetadataPayload {
    layout: WorkspaceLayout<2>,
    values: Vec<u64>,
}

impl SliceMetadataPayload {
    fn layout_for(rank: usize) -> Result<WorkspaceLayout<2>> {
        let table = std::alloc::Layout::array::<u64>(rank.max(1)).map_err(|_| {
            EpError::KernelFailed(format!(
                "cuda_ep Slice: metadata rank {rank} exceeds addressable u64 table capacity; reduce the prepared tensor rank"
            ))
        })?;
        WorkspaceLayout::new([table; 2]).map_err(|source| EpError::Backend {
            operation: "plan CUDA Slice metadata tables",
            source: Box::new(source),
        })
    }

    fn new(dims: &[usize], strides: &[i64]) -> Result<Self> {
        if dims.len() != strides.len() {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Slice: metadata dimensions rank {} differs from signed-strides rank {}; rebuild both tables from the same slice plan",
                dims.len(),
                strides.len()
            )));
        }
        let layout = Self::layout_for(dims.len())?;
        let mut values = Vec::with_capacity(layout.bytes() / std::mem::size_of::<u64>());
        if dims.is_empty() {
            values.extend([0, 0]);
        } else {
            values.extend(dims.iter().map(|&value| value as u64));
            values.extend(strides.iter().map(|&value| value as u64));
        }
        Ok(Self { layout, values })
    }

    fn pointers(&self, metadata: &PersistentMetadata) -> Result<(CUdeviceptr, CUdeviceptr)> {
        let ptr = metadata.ptr("Slice")?;
        let [dims, strides] = self
            .layout
            .bind(Some(WorkspaceView::new(
                DevicePtrMut(ptr as *mut c_void),
                metadata.allocation_bytes(),
            )))
            .map_err(|source| EpError::Backend {
                operation: "bind CUDA Slice metadata tables",
                source: Box::new(source),
            })?;
        Ok((
            cuptr(dims.ptr().0.cast_const()),
            cuptr(strides.ptr().0.cast_const()),
        ))
    }
}

pub struct SliceFactory {
    pub runtime: Arc<CudaRuntime>,
}
impl KernelFactory for SliceFactory {
    fn create(&self, _: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(SliceKernel {
            runtime: self.runtime.clone(),
            metadata: Mutex::new(PersistentMetadata::new(self.runtime.clone())),
            warmed_signature: Mutex::new(None),
        }))
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct SliceCaptureSignature {
    dtype: DataType,
    input_shape: Vec<usize>,
    output_shape: Vec<usize>,
    plan: Vec<SlicePlan>,
}
#[derive(Debug)]
struct SliceKernel {
    runtime: Arc<CudaRuntime>,
    metadata: Mutex<PersistentMetadata>,
    warmed_signature: Mutex<Option<SliceCaptureSignature>>,
}
impl Kernel for SliceKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        arity("Slice", inputs, outputs, 3, 5, 1)?;
        require_dense("Slice", inputs, outputs)?;
        if inputs[0].dtype != outputs[0].dtype {
            return Err(EpError::KernelFailed(
                "cuda_ep Slice: output dtype must match data".into(),
            ));
        }
        let capturing = self.runtime.is_capturing()?;
        let mut warmed_signature = self.warmed_signature.lock().map_err(|_| {
            EpError::KernelFailed("cuda_ep Slice: capture signature lock was poisoned".into())
        })?;
        let plan = if capturing {
            let signature = warmed_signature.as_ref().ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep Slice: capture started before the fixed bounds were warmed".into(),
                )
            })?;
            if signature.dtype != inputs[0].dtype
                || signature.input_shape != inputs[0].shape
                || signature.output_shape != outputs[0].shape
            {
                return Err(EpError::KernelFailed(
                    "cuda_ep Slice: shape or dtype changed during CUDA graph capture".into(),
                ));
            }
            signature.plan.clone()
        } else {
            let starts = host_ints(&self.runtime, &inputs[1], "Slice")?;
            let ends = host_ints(&self.runtime, &inputs[2], "Slice")?;
            let axes = if inputs.get(3).is_some_and(|v| !v.is_absent()) {
                host_ints(&self.runtime, &inputs[3], "Slice")?
            } else {
                (0..starts.len() as i64).collect()
            };
            let steps = if inputs.get(4).is_some_and(|v| !v.is_absent()) {
                host_ints(&self.runtime, &inputs[4], "Slice")?
            } else {
                vec![1; starts.len()]
            };
            slice_plan(inputs[0].shape, &starts, &ends, &axes, &steps)?
        };
        let expected = plan.iter().map(|p| p.count).collect::<Vec<_>>();
        if outputs[0].shape != expected {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Slice: output shape {:?}, expected {expected:?}",
                outputs[0].shape
            )));
        }
        if outputs[0].numel() == 0 {
            if !capturing {
                *warmed_signature = Some(SliceCaptureSignature {
                    dtype: inputs[0].dtype,
                    input_shape: inputs[0].shape.to_vec(),
                    output_shape: outputs[0].shape.to_vec(),
                    plan,
                });
            }
            return Ok(());
        }
        if expected.is_empty() {
            copy_reshape(&self.runtime, "Slice", &inputs[0], &mut outputs[0])?;
            if !capturing {
                *warmed_signature = Some(SliceCaptureSignature {
                    dtype: inputs[0].dtype,
                    input_shape: inputs[0].shape.to_vec(),
                    output_shape: outputs[0].shape.to_vec(),
                    plan,
                });
            }
            return Ok(());
        }
        let contiguous = compute_contiguous_strides(inputs[0].shape)?;
        let strides = plan
            .iter()
            .zip(&contiguous)
            .map(|(p, &s)| p.step * s)
            .collect::<Vec<_>>();
        let base = plan
            .iter()
            .zip(&contiguous)
            .map(|(p, &s)| p.start * s)
            .sum::<i64>();
        let func = self
            .runtime
            .nvrtc_function("movement_ops", MOVEMENT_SOURCE, "slice_bytes")?;
        let payload = SliceMetadataPayload::new(&expected, &strides)?;
        let mut metadata_cache = self.metadata.lock().map_err(|_| {
            EpError::KernelFailed("cuda_ep Slice: metadata lock was poisoned".into())
        })?;
        let metadata_candidate = metadata_cache.stage(&payload.values, "Slice metadata")?;
        let (dims_ptr, strides_ptr) = payload.pointers(&metadata_candidate)?;
        let input_ptr = cuptr(inputs[0].data_ptr::<u8>() as *const c_void);
        let output_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        let elem_bytes = fixed_width("Slice", inputs[0].dtype)?;
        let copy_plan = plan_copy(&expected, &strides, base, elem_bytes, input_ptr, output_ptr);
        if copy_plan != CopyPlan::Generic {
            launch_copy_plan(
                &self.runtime,
                "Slice",
                &copy_plan,
                input_ptr,
                output_ptr,
                inputs[0].byte_size(),
            )?;
        } else {
            let rank = expected.len() as i32;
            let elem_bytes = elem_bytes as i32;
            let elements = outputs[0].numel() as u64;
            let mut builder = self.runtime.stream().launch_builder(&func);
            builder
                .arg(&input_ptr)
                .arg(&output_ptr)
                .arg(&dims_ptr)
                .arg(&strides_ptr)
                .arg(&base)
                .arg(&rank)
                .arg(&elem_bytes)
                .arg(&elements);
            unsafe {
                builder.launch(LaunchConfig {
                    grid_dim: (grid(outputs[0].numel()), 1, 1),
                    block_dim: (BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|e| driver_err("launch slice_bytes", e))?;
        }
        if !capturing {
            *metadata_cache = metadata_candidate;
            *warmed_signature = Some(SliceCaptureSignature {
                dtype: inputs[0].dtype,
                input_shape: inputs[0].shape.to_vec(),
                output_shape: outputs[0].shape.to_vec(),
                plan,
            });
        }
        Ok(())
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        false
    }
    fn device_graph_resources(&self) -> Vec<DeviceGraphResource> {
        self.metadata
            .lock()
            .ok()
            .and_then(|metadata| metadata.device_graph_resource())
            .into_iter()
            .collect()
    }

    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        match self.warmed_signature.lock() {
            Ok(signature) if signature.is_some() => nxrt_ep_api::CaptureSupport::Supported,
            Ok(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "Slice must warm its fixed bounds/shape signature before capture",
            ),
            Err(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "Slice capture signature lock was poisoned",
            ),
        }
    }
}

pub struct TileFactory {
    pub runtime: Arc<CudaRuntime>,
}
impl KernelFactory for TileFactory {
    fn create(&self, _: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(TileKernel {
            runtime: self.runtime.clone(),
            metadata: Mutex::new(PersistentMetadata::new(self.runtime.clone())),
            warmed_signature: Mutex::new(None),
        }))
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
struct TileCaptureSignature {
    dtype: DataType,
    input_shape: Vec<usize>,
    output_shape: Vec<usize>,
}
#[derive(Debug)]
struct TileKernel {
    runtime: Arc<CudaRuntime>,
    metadata: Mutex<PersistentMetadata>,
    warmed_signature: Mutex<Option<TileCaptureSignature>>,
}
impl Kernel for TileKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        arity("Tile", inputs, outputs, 2, 2, 1)?;
        require_dense("Tile", inputs, outputs)?;
        if inputs[0].dtype != outputs[0].dtype {
            return Err(EpError::KernelFailed(
                "cuda_ep Tile: output dtype must match input".into(),
            ));
        }
        let capturing = self.runtime.is_capturing()?;
        let signature = TileCaptureSignature {
            dtype: inputs[0].dtype,
            input_shape: inputs[0].shape.to_vec(),
            output_shape: outputs[0].shape.to_vec(),
        };
        let mut warmed_signature = self.warmed_signature.lock().map_err(|_| {
            EpError::KernelFailed("cuda_ep Tile: capture signature lock was poisoned".into())
        })?;
        if capturing && warmed_signature.as_ref() != Some(&signature) {
            return Err(EpError::KernelFailed(
                "cuda_ep Tile: shape or dtype changed during CUDA graph capture; warm the exact signature first".into(),
            ));
        }
        // The `repeats` input only *validates* the output geometry; the
        // `tile_bytes` kernel derives everything from the input/output shapes.
        // Because `output[i] == input[i] * repeats[i]`, a warmed
        // (dtype, input_shape, output_shape) signature fixes `repeats` exactly, so
        // we only pay the device->host `repeats` read (a per-call sync that is
        // illegal mid-capture) the first time we see a signature. Steady-state
        // decode and capture reuse the cached geometry with no host read.
        if warmed_signature.as_ref() != Some(&signature) {
            let repeats = host_ints(&self.runtime, &inputs[1], "Tile")?;
            if repeats.len() != inputs[0].shape.len() || repeats.iter().any(|&r| r < 0) {
                return Err(EpError::KernelFailed(
                    "cuda_ep Tile: repeats must be non-negative and match input rank".into(),
                ));
            }
            let expected = inputs[0]
                .shape
                .iter()
                .zip(&repeats)
                .map(|(&d, &r)| d * r as usize)
                .collect::<Vec<_>>();
            if outputs[0].shape != expected {
                return Err(EpError::KernelFailed(
                    "cuda_ep Tile: output shape does not match repeats".into(),
                ));
            }
        }
        let mut metadata = outputs[0]
            .shape
            .iter()
            .map(|&v| v as u64)
            .collect::<Vec<_>>();
        metadata.extend(inputs[0].shape.iter().map(|&v| v as u64));
        metadata.extend(
            compute_contiguous_strides(inputs[0].shape)?
                .iter()
                .map(|&v| v as u64),
        );
        let mut metadata_cache = self.metadata.lock().map_err(|_| {
            EpError::KernelFailed("cuda_ep Tile: metadata lock was poisoned".into())
        })?;
        let metadata_candidate = metadata_cache.stage(&metadata, "Tile metadata")?;
        let metadata_ptr = metadata_candidate.ptr("Tile")?;
        launch_persistent_metadata(
            &self.runtime,
            "tile_bytes",
            &inputs[0],
            &mut outputs[0],
            metadata_ptr,
        )?;
        if !capturing {
            *metadata_cache = metadata_candidate;
            *warmed_signature = Some(signature);
        }
        Ok(())
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        false
    }
    fn device_graph_resources(&self) -> Vec<DeviceGraphResource> {
        self.metadata
            .lock()
            .ok()
            .and_then(|metadata| metadata.device_graph_resource())
            .into_iter()
            .collect()
    }
    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        match self.warmed_signature.lock() {
            Ok(signature) if signature.is_some() => nxrt_ep_api::CaptureSupport::Supported,
            Ok(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "Tile must warm its fixed shape/dtype signature before capture",
            ),
            Err(_) => {
                nxrt_ep_api::CaptureSupport::unsupported("Tile capture signature lock was poisoned")
            }
        }
    }
}

pub struct ConcatFactory {
    pub runtime: Arc<CudaRuntime>,
}
impl KernelFactory for ConcatFactory {
    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(ConcatKernel {
            runtime: self.runtime.clone(),
            axis: node.attr("axis").and_then(Attribute::as_int).unwrap_or(0),
            fixed_input_shapes: (!input_shapes.is_empty()
                && input_shapes.iter().all(|shape| !shape.is_empty()))
            .then(|| input_shapes.to_vec()),
        }))
    }
}
#[derive(Debug)]
struct ConcatKernel {
    runtime: Arc<CudaRuntime>,
    axis: i64,
    fixed_input_shapes: Option<Vec<Vec<usize>>>,
}
impl Kernel for ConcatKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.is_empty() || outputs.len() != 1 {
            return Err(EpError::KernelFailed(
                "cuda_ep Concat: requires inputs and one output".into(),
            ));
        }
        let capturing = self.runtime.is_capturing()?;
        if capturing
            && self.fixed_input_shapes.as_ref().is_none_or(|shapes| {
                shapes.len() != inputs.len()
                    || shapes
                        .iter()
                        .zip(inputs)
                        .any(|(shape, input)| shape != input.shape)
            })
        {
            return Err(EpError::KernelFailed(
                "cuda_ep Concat: input shape changed during CUDA graph capture".into(),
            ));
        }
        require_dense("Concat", inputs, outputs)?;
        let rank = inputs[0].shape.len();
        let axis = if self.axis < 0 {
            self.axis + rank as i64
        } else {
            self.axis
        };
        if !(0..rank as i64).contains(&axis) {
            return Err(EpError::KernelFailed(
                "cuda_ep Concat: axis out of range".into(),
            ));
        }
        let axis = axis as usize;
        let dtype = inputs[0].dtype;
        let elem_bytes = fixed_width("Concat", dtype)? as i32;
        let mut expected = inputs[0].shape.to_vec();
        expected[axis] = 0;
        for input in inputs {
            if input.dtype != dtype
                || input.shape.len() != rank
                || (0..rank).any(|d| d != axis && input.shape[d] != inputs[0].shape[d])
            {
                return Err(EpError::KernelFailed(
                    "cuda_ep Concat: incompatible input dtype or shape".into(),
                ));
            }
            expected[axis] += input.shape[axis];
        }
        if outputs[0].dtype != dtype || outputs[0].shape != expected {
            return Err(EpError::KernelFailed(
                "cuda_ep Concat: output dtype or shape mismatch".into(),
            ));
        }
        let inner = product(&expected[axis + 1..], "Concat")? as u64;
        let output_axis = expected[axis] as u64;
        let output_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        let func =
            self.runtime
                .nvrtc_function("movement_ops", MOVEMENT_SOURCE, "concat_chunk_bytes")?;
        let mut prefix = 0u64;
        for input in inputs {
            let elements = input.numel() as u64;
            if elements != 0 {
                let input_ptr = cuptr(input.data_ptr::<u8>() as *const c_void);
                let input_axis = input.shape[axis] as u64;
                let mut builder = self.runtime.stream().launch_builder(&func);
                builder
                    .arg(&input_ptr)
                    .arg(&output_ptr)
                    .arg(&elements)
                    .arg(&input_axis)
                    .arg(&output_axis)
                    .arg(&prefix)
                    .arg(&inner)
                    .arg(&elem_bytes);
                unsafe {
                    builder.launch(LaunchConfig {
                        grid_dim: (grid(input.numel()), 1, 1),
                        block_dim: (BLOCK, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(|e| driver_err("launch concat_chunk_bytes", e))?;
            }
            prefix += input.shape[axis] as u64;
        }
        if capturing {
            Ok(())
        } else {
            self.runtime.synchronize()
        }
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        false
    }
    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        if self.fixed_input_shapes.is_some() {
            nxrt_ep_api::CaptureSupport::Supported
        } else {
            nxrt_ep_api::CaptureSupport::unsupported(
                "Concat requires a fixed-shape signature for capture",
            )
        }
    }
}

fn even_split(dim: usize, n: usize) -> Result<Vec<usize>> {
    if n == 0 {
        return Err(EpError::KernelFailed("cuda_ep Split: zero outputs".into()));
    }
    if dim.is_multiple_of(n) {
        return Ok(vec![dim / n; n]);
    }
    let chunk = dim / n + 1;
    if chunk * (n - 1) > dim {
        return Err(EpError::KernelFailed(
            "cuda_ep Split: too many outputs for axis extent".into(),
        ));
    }
    let mut sizes = vec![chunk; n - 1];
    sizes.push(dim - chunk * (n - 1));
    Ok(sizes)
}

/// Resolve a (possibly negative) axis attribute against a concrete rank.
fn resolve_split_axis(axis_attr: i64, rank: usize) -> Option<usize> {
    let axis = if axis_attr < 0 {
        axis_attr + rank as i64
    } else {
        axis_attr
    };
    if (0..rank as i64).contains(&axis) {
        Some(axis as usize)
    } else {
        None
    }
}

/// Per-output offsets/sizes that are fully known at build time for the static,
/// single-data-input Split form. Precomputing these once lets the launch path
/// avoid any host read of split sizes and, crucially, drop the trailing stream
/// synchronization so the op is safe to record inside a CUDA graph capture.
#[derive(Debug, Clone)]
struct StaticSplitPlan {
    axis: usize,
    axis_extent: usize,
    sizes: Vec<usize>,
}

/// Detect the CUDA-graph-capturable Split form at build time.
///
/// Capturable requires a single data input (no runtime split-size tensor),
/// statically known split sizes (from the `split` attribute or an even split
/// derived from `num_outputs`/output count), and an axis that resolves to a
/// concrete in-range dimension. The two-input / data-dependent form returns
/// `None` and keeps the host-read-plus-synchronize path.
fn build_static_split_plan(
    node: &Node,
    input_shapes: &[Vec<usize>],
    axis_attr: i64,
    split: Option<&[i64]>,
    num_outputs: Option<i64>,
) -> Option<StaticSplitPlan> {
    // A resolved data shape must be available; the test/introspection path that
    // supplies no shapes cannot be planned statically.
    let data_shape = input_shapes.first()?;
    if data_shape.is_empty() {
        return None;
    }
    // Reject the data-dependent form: any wired second input carries runtime
    // split sizes that would require a host read.
    if input_shapes.get(1).is_some_and(|shape| !shape.is_empty()) {
        return None;
    }
    let axis = resolve_split_axis(axis_attr, data_shape.len())?;
    let axis_extent = data_shape[axis];
    let output_count = node.outputs().len();
    if output_count == 0 {
        return None;
    }
    let sizes: Vec<usize> = if let Some(split) = split {
        split
            .iter()
            .map(|&value| usize::try_from(value).ok())
            .collect::<Option<Vec<_>>>()?
    } else {
        let count = num_outputs
            .and_then(|value| usize::try_from(value).ok())
            .unwrap_or(output_count);
        even_split(axis_extent, count).ok()?
    };
    if sizes.len() != output_count || sizes.iter().sum::<usize>() != axis_extent {
        return None;
    }
    Some(StaticSplitPlan {
        axis,
        axis_extent,
        sizes,
    })
}

pub struct SplitFactory {
    pub runtime: Arc<CudaRuntime>,
}
impl KernelFactory for SplitFactory {
    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let axis = node.attr("axis").and_then(Attribute::as_int).unwrap_or(0);
        let split = node
            .attr("split")
            .and_then(Attribute::as_ints)
            .map(<[i64]>::to_vec);
        let num_outputs = node.attr("num_outputs").and_then(Attribute::as_int);
        let static_plan =
            build_static_split_plan(node, input_shapes, axis, split.as_deref(), num_outputs);
        Ok(Box::new(SplitKernel {
            runtime: self.runtime.clone(),
            axis,
            split,
            num_outputs,
            static_plan: Mutex::new(static_plan),
            constant_split_input: false,
        }))
    }
}
#[derive(Debug)]
struct SplitKernel {
    runtime: Arc<CudaRuntime>,
    axis: i64,
    split: Option<Vec<i64>>,
    num_outputs: Option<i64>,
    /// Capturable plan from attributes/even split or a warmed constant split-size
    /// initializer; genuinely dynamic runtime split sizes leave this `None`.
    static_plan: Mutex<Option<StaticSplitPlan>>,
    constant_split_input: bool,
}
impl SplitKernel {
    /// Launch one copy kernel per output on the runtime stream. Validates each
    /// output's dtype/shape against the chosen split. Does not synchronize:
    /// the copies are ordered on the stream and callers add a host sync only
    /// for the dynamic form.
    fn launch_copies(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        axis: usize,
        sizes: &[usize],
    ) -> Result<()> {
        let dtype = inputs[0].dtype;
        let elem_bytes = fixed_width("Split", dtype)? as i32;
        let inner = product(&inputs[0].shape[axis + 1..], "Split")? as u64;
        let input_axis = inputs[0].shape[axis] as u64;
        let input_ptr = cuptr(inputs[0].data_ptr::<u8>() as *const c_void);
        let func =
            self.runtime
                .nvrtc_function("movement_ops", MOVEMENT_SOURCE, "split_chunk_bytes")?;
        let mut prefix = 0u64;
        for (output, &size) in outputs.iter_mut().zip(sizes) {
            let mut expected = inputs[0].shape.to_vec();
            expected[axis] = size;
            if output.dtype != dtype || output.shape != expected {
                return Err(EpError::KernelFailed(
                    "cuda_ep Split: output dtype or shape mismatch".into(),
                ));
            }
            let elements = output.numel() as u64;
            if elements != 0 {
                let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
                let output_axis = size as u64;
                let mut builder = self.runtime.stream().launch_builder(&func);
                builder
                    .arg(&input_ptr)
                    .arg(&output_ptr)
                    .arg(&elements)
                    .arg(&input_axis)
                    .arg(&output_axis)
                    .arg(&prefix)
                    .arg(&inner)
                    .arg(&elem_bytes);
                unsafe {
                    builder.launch(LaunchConfig {
                        grid_dim: (grid(output.numel()), 1, 1),
                        block_dim: (BLOCK, 1, 1),
                        shared_mem_bytes: 0,
                    })
                }
                .map_err(|e| driver_err("launch split_chunk_bytes", e))?;
            }
            prefix += size as u64;
        }
        Ok(())
    }

    /// Derive the split plan from the already-resolved output shapes.
    ///
    /// The executor pre-allocates each Split output at its statically-inferred
    /// shape, so the split sizes are fully determined by `outputs[i].shape[axis]`
    /// — no host read of the split-size input and no trailing synchronization are
    /// required. Returns `None` (falling back to the host-read path) whenever the
    /// outputs are not concretely and consistently sized, e.g. a genuinely
    /// data-dependent split whose output shapes shape-inference could not resolve;
    /// such regions are structurally declined for capture anyway.
    ///
    /// This is byte-identical to the host-read path: `launch_copies` performs the
    /// same per-output stream-ordered copies with the same offsets.
    fn plan_from_outputs(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
    ) -> Option<(usize, Vec<usize>)> {
        if outputs.is_empty() {
            return None;
        }
        let in_shape = &inputs[0].shape;
        let rank = in_shape.len();
        if rank == 0 {
            return None;
        }
        let axis = if self.axis < 0 {
            self.axis + rank as i64
        } else {
            self.axis
        };
        if !(0..rank as i64).contains(&axis) {
            return None;
        }
        let axis = axis as usize;
        let mut sizes = Vec::with_capacity(outputs.len());
        for output in outputs {
            if output.shape.len() != rank {
                return None;
            }
            // Every non-split dimension must match the input; only `axis` differs.
            for (dim, (&out_extent, &in_extent)) in
                output.shape.iter().zip(in_shape.iter()).enumerate()
            {
                if dim != axis && out_extent != in_extent {
                    return None;
                }
            }
            sizes.push(output.shape[axis]);
        }
        if sizes.iter().sum::<usize>() != in_shape[axis] {
            return None;
        }
        Some((axis, sizes))
    }
}
impl Kernel for SplitKernel {
    fn set_constant_inputs(&mut self, constant_inputs: &[bool]) {
        self.constant_split_input = constant_inputs.get(1).copied().unwrap_or(false);
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        arity("Split", inputs, outputs, 1, 2, outputs.len())?;
        if outputs.is_empty() {
            return Err(EpError::KernelFailed("cuda_ep Split: no outputs".into()));
        }
        require_dense("Split", inputs, outputs)?;
        let rank = inputs[0].shape.len();
        // Capture-safe fast path: when the outputs are concretely sized (the
        // common case, including this model's GatedDeltaNet Split whose sizes come
        // from a `Constant` node rather than a graph initializer), the split sizes
        // are fully determined by the output shapes. Copying from them avoids the
        // host read of the split-size input and the trailing synchronization that
        // otherwise de-captures the surrounding decode block. Caching the derived
        // plan lets `capture_support` report `Supported` once the shape is warmed.
        if let Some((axis, sizes)) = self.plan_from_outputs(inputs, outputs) {
            *self.static_plan.lock().map_err(|_| {
                EpError::KernelFailed("cuda_ep Split: static plan lock was poisoned".into())
            })? = Some(StaticSplitPlan {
                axis,
                axis_extent: inputs[0].shape[axis],
                sizes: sizes.clone(),
            });
            return self.launch_copies(inputs, outputs, axis, &sizes);
        }
        // Capturable fast path: the static, single-data-input form was planned
        // at build time, so no host read of split sizes and no trailing
        // synchronization are needed. Copies are ordered on the stream, which is
        // exactly what makes this recordable inside a CUDA graph capture.
        let runtime_split_input = inputs.get(1).is_some_and(|v| !v.is_absent());
        let static_plan = self
            .static_plan
            .lock()
            .map_err(|_| {
                EpError::KernelFailed("cuda_ep Split: static plan lock was poisoned".into())
            })?
            .clone();
        if let Some(plan) = static_plan
            && (!runtime_split_input || self.constant_split_input)
            && plan.axis < rank
            && inputs[0].shape[plan.axis] == plan.axis_extent
            && plan.sizes.len() == outputs.len()
        {
            return self.launch_copies(inputs, outputs, plan.axis, &plan.sizes);
        }
        let axis = if self.axis < 0 {
            self.axis + rank as i64
        } else {
            self.axis
        };
        if !(0..rank as i64).contains(&axis) {
            return Err(EpError::KernelFailed(
                "cuda_ep Split: axis out of range".into(),
            ));
        }
        let axis = axis as usize;
        if runtime_split_input && self.constant_split_input && self.runtime.is_capturing()? {
            return Err(EpError::KernelFailed(
                "cuda_ep Split: constant split sizes were not warmed before CUDA graph capture"
                    .into(),
            ));
        }
        let sizes_i64 = if runtime_split_input {
            host_ints(&self.runtime, &inputs[1], "Split")?
        } else if let Some(split) = &self.split {
            split.clone()
        } else {
            let n = self
                .num_outputs
                .and_then(|v| usize::try_from(v).ok())
                .unwrap_or(outputs.len());
            even_split(inputs[0].shape[axis], n)?
                .into_iter()
                .map(|v| v as i64)
                .collect()
        };
        let sizes = sizes_i64
            .into_iter()
            .map(|v| {
                usize::try_from(v)
                    .map_err(|_| EpError::KernelFailed("cuda_ep Split: negative split size".into()))
            })
            .collect::<Result<Vec<_>>>()?;
        if sizes.len() != outputs.len() || sizes.iter().sum::<usize>() != inputs[0].shape[axis] {
            return Err(EpError::KernelFailed(
                "cuda_ep Split: split sizes do not match outputs/axis".into(),
            ));
        }
        if runtime_split_input && self.constant_split_input {
            *self.static_plan.lock().map_err(|_| {
                EpError::KernelFailed("cuda_ep Split: static plan lock was poisoned".into())
            })? = Some(StaticSplitPlan {
                axis,
                axis_extent: inputs[0].shape[axis],
                sizes: sizes.clone(),
            });
            return self.launch_copies(inputs, outputs, axis, &sizes);
        }
        self.launch_copies(inputs, outputs, axis, &sizes)?;
        self.runtime.synchronize()
    }
    fn supports_strided_input(&self, _: usize) -> bool {
        false
    }
    fn capture_support(&self) -> nxrt_ep_api::CaptureSupport {
        match self.static_plan.lock() {
            Ok(plan) if plan.is_some() => nxrt_ep_api::CaptureSupport::Supported,
            Ok(_) if self.constant_split_input => nxrt_ep_api::CaptureSupport::unsupported(
                "Split must warm its constant split-size initializer before capture",
            ),
            Ok(_) => nxrt_ep_api::CaptureSupport::unsupported(
                "Split reads dynamic split sizes on the host and performs a trailing stream synchronization",
            ),
            Err(_) => {
                nxrt_ep_api::CaptureSupport::unsupported("Split static plan lock was poisoned")
            }
        }
    }
}

#[cfg(test)]
mod metadata_tests {
    use super::*;

    #[test]
    fn copy_plans_coalesce_widen_and_tile() {
        let aligned = 256u64;
        // Slicing 2048 of 6144 f32 columns: 16-byte units, row stride in units.
        assert_eq!(
            plan_copy(
                &[1, 512, 2048],
                &[3_145_728, 6144, 1],
                2048,
                4,
                aligned,
                aligned
            ),
            CopyPlan::Strided {
                unit: 16,
                dims: vec![512, 512],
                strides: vec![1536, 1],
                base: 512,
            }
        );
        // An odd start keeps 4-byte units; a misaligned pointer narrows too.
        assert!(matches!(
            plan_copy(&[512, 2048], &[6144, 1], 1, 4, aligned, aligned),
            CopyPlan::Strided { unit: 4, .. }
        ));
        assert!(matches!(
            plan_copy(&[512, 2048], &[6144, 1], 0, 4, aligned + 8, aligned),
            CopyPlan::Strided { unit: 8, .. }
        ));
        // [1, 512, 6144] -> [1, 6144, 512] is one tiled 2D transpose.
        assert_eq!(
            plan_copy(
                &[1, 6144, 512],
                &[3_145_728, 1, 6144],
                0,
                4,
                aligned,
                aligned
            ),
            CopyPlan::Transpose {
                elem: 4,
                batch: 1,
                rows: 6144,
                cols: 512,
                base: 0,
                batch_stride: 0,
                col_stride: 6144,
            }
        );
        // A permutation that only moves unit axes is a contiguous copy.
        assert_eq!(
            plan_copy(&[1, 8, 64], &[64, 64, 1], 0, 4, aligned, aligned),
            CopyPlan::Strided {
                unit: 16,
                dims: vec![128],
                strides: vec![1],
                base: 0,
            }
        );
        // Reversed runs stay element-wise; five uncoalescable axes fall back.
        assert!(matches!(
            plan_copy(&[5, 30], &[96, -3], 90, 4, aligned, aligned),
            CopyPlan::Strided { unit: 4, .. }
        ));
        assert_eq!(
            plan_copy(&[2, 3, 2, 3, 2], &[1, 2, 6, 12, 36], 0, 4, aligned, aligned),
            CopyPlan::Generic
        );
        // An element-misaligned view copies bytes; empty outputs plan nothing.
        assert_eq!(
            plan_copy(&[2, 3], &[1, 2], 0, 8, aligned + 1, aligned),
            CopyPlan::Strided {
                unit: 1,
                dims: vec![2, 3, 8],
                strides: vec![8, 16, 1],
                base: 0,
            }
        );
        assert!(matches!(
            plan_copy(&[1 << 32, 1 << 32, 0, 2], &[0, 0, 2, 1], 0, 4, aligned, aligned),
            CopyPlan::Strided { ref dims, .. } if dims == &[0]
        ));
    }

    #[test]
    fn slice_payload_preserves_dims_signed_strides_and_aligned_regions() {
        let payload = SliceMetadataPayload::new(&[2, 2], &[8, -2]).unwrap();
        assert_eq!(payload.values, [2, 2, 8, (-2i64) as u64]);
        assert_eq!(payload.layout.bytes(), 32);
        let mut backing = [0u64; 4];
        let start = backing.as_mut_ptr() as usize;
        let regions = payload
            .layout
            .bind(Some(WorkspaceView::new(
                DevicePtrMut(start as *mut c_void),
                32,
            )))
            .unwrap();
        assert_eq!(regions.map(|region| region.bytes()), [16, 16]);
        assert_eq!(
            regions.map(|region| region.ptr().0 as usize - start),
            [0, 16]
        );
        let signed = persistent_metadata_payload(&payload.values)
            .chunks_exact(8)
            .map(|bytes| i64::from_ne_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(signed, [2, 2, 8, -2]);
    }

    #[test]
    fn slice_payload_sentinels_and_complete_span_are_checked() {
        let payload = SliceMetadataPayload::new(&[], &[]).unwrap();
        assert_eq!(payload.values, [0, 0]);
        assert_eq!(payload.layout.bytes(), 16);
        let mut backing = [0u64; 2];
        let ptr = DevicePtrMut(backing.as_mut_ptr().cast());
        assert_eq!(
            payload
                .layout
                .bind(Some(WorkspaceView::new(ptr, 16)))
                .unwrap()
                .map(|region| region.bytes()),
            [8, 8]
        );
        for offered in [
            None,
            Some(WorkspaceView::new(ptr, 15)),
            Some(WorkspaceView::new(
                DevicePtrMut(ptr.0.cast::<u8>().wrapping_add(1).cast()),
                16,
            )),
        ] {
            assert!(payload.layout.bind(offered).is_err());
        }
        let error = SliceMetadataPayload::new(&[2, 3], &[1])
            .err()
            .unwrap()
            .to_string();
        assert!(
            error.contains("dimensions rank 2")
                && error.contains("signed-strides rank 1")
                && error.contains("same slice plan")
        );
    }

    #[test]
    fn slice_payload_rejects_individual_and_composite_layout_overflow() {
        let message = SliceMetadataPayload::layout_for(usize::MAX)
            .unwrap_err()
            .to_string();
        assert!(message.contains("Slice") && message.contains("reduce the prepared tensor rank"));
        let message = SliceMetadataPayload::layout_for(isize::MAX as usize / 8)
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("plan CUDA Slice metadata")
                && message.contains("addressable")
                && message.contains("reduce the prepared shape")
        );
    }

    #[test]
    fn persistent_payload_preserves_initialized_scalar_and_signed_bits() {
        assert_eq!(persistent_metadata_payload(&[]), 0u64.to_ne_bytes());
        let bytes = persistent_metadata_payload(&[3, (-2i64) as u64, 11]);
        let signed = bytes
            .chunks_exact(8)
            .map(|bytes| i64::from_ne_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        assert_eq!(signed, [3, -2, 11]);
    }
}
