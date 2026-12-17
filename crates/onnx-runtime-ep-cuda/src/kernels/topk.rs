//! Deterministic `TopK` across all ONNX float and integer value dtypes,
//! optimized for small router K values.

use std::ffi::c_void;
use std::sync::{Arc, Mutex};

use cudarc::driver::{LaunchConfig, PushKernelArg, sys::CUdeviceptr};
use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{DataType, Node};

use crate::error::{driver_err, not_implemented};
use crate::runtime::{CudaRuntime, cuptr};

const BLOCK: u32 = 256;
const MAX_BLOCK_SMEM_BYTES: u64 = 48 * 1024;

pub(crate) const TOPK_VALUE_DTYPES: &[DataType] = &[
    DataType::Float16,
    DataType::BFloat16,
    DataType::Float32,
    DataType::Float64,
    DataType::Int8,
    DataType::Int16,
    DataType::Int32,
    DataType::Int64,
    DataType::Uint8,
    DataType::Uint16,
    DataType::Uint32,
    DataType::Uint64,
];

const SOURCE: &str = concat!(
    r#"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
"#,
    include_str!("topk_order.cuh"),
    r#"
template <typename Key, bool IsFloat>
struct TopkCmp;

template <typename Key>
struct TopkCmp<Key, true> {
  static __device__ __forceinline__ bool cmp(
      Key a, Key b, long long ia, long long ib, int largest) {
    return before_float_onnx(a, b, ia, ib, largest);
  }
};

template <typename Key>
struct TopkCmp<Key, false> {
  static __device__ __forceinline__ bool cmp(
      Key a, Key b, long long ia, long long ib, int largest) {
    return before_int(a, b, ia, ib, largest);
  }
};

template <typename Key, bool IsFloat>
__device__ __forceinline__ bool topk_before(
    Key a, Key b, long long ia, long long ib, int largest) {
  return TopkCmp<Key, IsFloat>::cmp(a, b, ia, ib, largest);
}

template <typename Key, bool IsFloat>
__device__ __forceinline__ bool topk_wins(
    Key va, long long ia, Key vb, long long ib, int largest) {
  if (ib < 0) return true;   // the incumbent is empty; anything real wins
  if (ia < 0) return false;  // the challenger is empty; it never wins
  return topk_before<Key, IsFloat>(va, vb, ia, ib, largest);
}

template <typename T, typename Key, bool IsFloat>
__device__ void topk_typed(
    const T* input, T* values, long long* indices,
    unsigned long long slices, unsigned long long width,
    unsigned long long inner, unsigned long long k, int largest) {
  for (unsigned long long slice = blockIdx.x * blockDim.x + threadIdx.x; slice < slices;
       slice += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long outer = slice / inner, i = slice % inner;
    for (unsigned long long out = 0; out < k; ++out) {
      long long best_index = -1;
      Key best{};
      T best_value{};
      for (unsigned long long candidate = 0; candidate < width; ++candidate) {
        bool used = false;
        for (unsigned long long prior = 0; prior < out; ++prior)
          if (indices[(outer * k + prior) * inner + i] == (long long)candidate) used = true;
        if (used) continue;
        T raw_value = input[(outer * width + candidate) * inner + i];
        Key value = static_cast<Key>(raw_value);
        if (best_index < 0 ||
            topk_before<Key, IsFloat>(value, best, (long long)candidate, best_index, largest)) {
          best = value;
          best_value = raw_value;
          best_index = (long long)candidate;
        }
      }
      unsigned long long offset = (outer * k + out) * inner + i;
      values[offset] = best_value;
      indices[offset] = best_index;
    }
  }
}

// One CUDA block cooperatively reduces a single slice, striding the width
// across its threads and combining with the exact total order (`before` /
// `before_int` + lower-index tie-break). Dynamic shared memory holds:
//   picked:  long long[k]         (8-byte aligned)
//   red_idx: long long[blockDim.x] (8-byte aligned)
//   red_key: Key[blockDim.x]      (naturally aligned for 1/2/4/8-byte keys)
template <typename T, typename Key, bool IsFloat>
__device__ void topk_block_typed(
    const T* input, T* values, long long* indices,
    unsigned long long slices, unsigned long long width,
    unsigned long long inner, unsigned long long k, int largest) {
  extern __shared__ unsigned char topk_smem[];
  long long* picked = reinterpret_cast<long long*>(topk_smem);
  long long* red_idx = picked + k;
  Key* red_key = reinterpret_cast<Key*>(red_idx + blockDim.x);
  const unsigned int tid = threadIdx.x;
  for (unsigned long long slice = blockIdx.x; slice < slices; slice += gridDim.x) {
    const unsigned long long outer = slice / inner, i = slice % inner;
    for (unsigned long long out = 0; out < k; ++out) {
      long long best_index = -1;
      Key best{};
      for (unsigned long long candidate = tid; candidate < width;
           candidate += blockDim.x) {
        bool used = false;
        for (unsigned long long prior = 0; prior < out; ++prior)
          if (picked[prior] == (long long)candidate) used = true;
        if (used) continue;
        const Key value =
            static_cast<Key>(input[(outer * width + candidate) * inner + i]);
        if (topk_wins<Key, IsFloat>(value, (long long)candidate, best, best_index, largest)) {
          best = value;
          best_index = (long long)candidate;
        }
      }
      red_key[tid] = best;
      red_idx[tid] = best_index;
      __syncthreads();
      for (unsigned int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
          if (topk_wins<Key, IsFloat>(red_key[tid + stride], red_idx[tid + stride],
                                      red_key[tid], red_idx[tid], largest)) {
            red_key[tid] = red_key[tid + stride];
            red_idx[tid] = red_idx[tid + stride];
          }
        }
        __syncthreads();
      }
      const long long winner = red_idx[0];
      const unsigned long long offset = (outer * k + out) * inner + i;
      if (tid == 0) {
        picked[out] = winner;
        values[offset] = input[(outer * width + winner) * inner + i];
        indices[offset] = winner;
      }
      __syncthreads();
    }
  }
}

#define DEFINE_TOPK_PAIR(suffix, T, Key, IsFloat) \
extern "C" __global__ void topk_##suffix( \
    const T* input, T* values, long long* indices, \
    unsigned long long slices, unsigned long long width, \
    unsigned long long inner, unsigned long long k, int largest) { \
  topk_typed<T, Key, IsFloat>(input, values, indices, slices, width, inner, k, largest); \
} \
extern "C" __global__ void topk_block_##suffix( \
    const T* input, T* values, long long* indices, \
    unsigned long long slices, unsigned long long width, \
    unsigned long long inner, unsigned long long k, int largest) { \
  topk_block_typed<T, Key, IsFloat>(input, values, indices, slices, width, inner, k, largest); \
}

DEFINE_TOPK_PAIR(f32, float, float, true)
DEFINE_TOPK_PAIR(f16, __half, float, true)
DEFINE_TOPK_PAIR(bf16, __nv_bfloat16, float, true)
DEFINE_TOPK_PAIR(f64, double, double, true)
DEFINE_TOPK_PAIR(i8, signed char, signed char, false)
DEFINE_TOPK_PAIR(i16, short, short, false)
DEFINE_TOPK_PAIR(i32, int, int, false)
DEFINE_TOPK_PAIR(i64, long long, long long, false)
DEFINE_TOPK_PAIR(u8, unsigned char, unsigned char, false)
DEFINE_TOPK_PAIR(u16, unsigned short, unsigned short, false)
DEFINE_TOPK_PAIR(u32, unsigned int, unsigned int, false)
DEFINE_TOPK_PAIR(u64, unsigned long long, unsigned long long, false)
"#
);

fn dtype_entries(dtype: DataType) -> Option<(&'static str, &'static str, usize)> {
    Some(match dtype {
        DataType::Float32 => ("topk_f32", "topk_block_f32", 4),
        DataType::Float16 => ("topk_f16", "topk_block_f16", 4),
        DataType::BFloat16 => ("topk_bf16", "topk_block_bf16", 4),
        DataType::Float64 => ("topk_f64", "topk_block_f64", 8),
        DataType::Int8 => ("topk_i8", "topk_block_i8", 1),
        DataType::Int16 => ("topk_i16", "topk_block_i16", 2),
        DataType::Int32 => ("topk_i32", "topk_block_i32", 4),
        DataType::Int64 => ("topk_i64", "topk_block_i64", 8),
        DataType::Uint8 => ("topk_u8", "topk_block_u8", 1),
        DataType::Uint16 => ("topk_u16", "topk_block_u16", 2),
        DataType::Uint32 => ("topk_u32", "topk_block_u32", 4),
        DataType::Uint64 => ("topk_u64", "topk_block_u64", 8),
        _ => return None,
    })
}

pub struct TopKFactory {
    pub runtime: Arc<CudaRuntime>,
}

impl KernelFactory for TopKFactory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let bool_attr = |name: &str, default: bool| -> Result<bool> {
            match node.attr(name) {
                None => Ok(default),
                Some(attribute) => match attribute.as_int() {
                    Some(0) => Ok(false),
                    Some(1) => Ok(true),
                    _ => Err(EpError::KernelFailed(format!(
                        "cuda_ep TopK: {name} must be 0 or 1"
                    ))),
                },
            }
        };
        Ok(Box::new(TopKKernel {
            runtime: self.runtime.clone(),
            axis: node.attr("axis").and_then(|a| a.as_int()).unwrap_or(-1),
            largest: bool_attr("largest", true)?,
            _sorted: bool_attr("sorted", true)?,
            warmed_signature: Mutex::new(None),
        }))
    }
}

struct TopKKernel {
    runtime: Arc<CudaRuntime>,
    axis: i64,
    largest: bool,
    _sorted: bool,
    warmed_signature: Mutex<Option<TopKCaptureSignature>>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct TopKCaptureSignature {
    input_shape: Vec<usize>,
    values_shape: Vec<usize>,
    indices_shape: Vec<usize>,
    k_ptr: CUdeviceptr,
    k: usize,
}

impl Kernel for TopKKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        if inputs.len() != 2 || outputs.len() != 2 {
            return Err(EpError::KernelFailed(
                "cuda_ep TopK: expected 2 inputs and 2 outputs".into(),
            ));
        }
        let input = &inputs[0];
        let k_input = &inputs[1];
        if !input.is_contiguous()
            || !k_input.is_contiguous()
            || outputs.iter().any(|v| !v.is_contiguous())
        {
            return Err(not_implemented("TopK with non-contiguous tensors"));
        }
        let Some((function, block_function, key_bytes)) = dtype_entries(input.dtype) else {
            return Err(not_implemented(format!(
                "TopK dtype {:?} unsupported",
                input.dtype
            )));
        };
        if outputs[0].dtype != input.dtype {
            return Err(not_implemented(
                "TopK requires matching input and output value dtypes",
            ));
        }
        if outputs[1].dtype != DataType::Int64 {
            return Err(EpError::KernelFailed(
                "cuda_ep TopK: indices output must be Int64".into(),
            ));
        }
        if k_input.dtype != DataType::Int64 || k_input.numel() != 1 {
            return Err(EpError::KernelFailed(
                "cuda_ep TopK: K must be an Int64 scalar".into(),
            ));
        }
        let rank = input.shape.len();
        let normalized = if self.axis < 0 {
            self.axis + rank as i64
        } else {
            self.axis
        };
        if normalized < 0 || normalized as usize >= rank {
            return Err(EpError::KernelFailed(
                "cuda_ep TopK: axis out of range".into(),
            ));
        }
        let capturing = self.runtime.is_capturing()?;
        let k_ptr = cuptr(k_input.data_ptr::<i64>() as *const c_void);
        let mut warmed = self.warmed_signature.lock().map_err(|_| {
            EpError::KernelFailed("cuda_ep TopK: capture signature lock was poisoned".into())
        })?;
        let raw_k = if capturing {
            let signature = warmed.as_ref().ok_or_else(|| {
                EpError::KernelFailed(
                    "cuda_ep TopK: K must be warmed before CUDA graph capture".into(),
                )
            })?;
            if signature.input_shape != input.shape
                || signature.values_shape != outputs[0].shape
                || signature.indices_shape != outputs[1].shape
                || signature.k_ptr != k_ptr
            {
                return Err(EpError::KernelFailed(
                    "cuda_ep TopK: shape or K input changed during CUDA graph capture; warm the exact signature first".into(),
                ));
            }
            signature.k as i64
        } else {
            let mut bytes = [0_u8; 8];
            unsafe { self.runtime.dtoh(&mut bytes, k_ptr)? };
            i64::from_ne_bytes(bytes)
        };
        if raw_k < 0 {
            return Err(EpError::KernelFailed(
                "cuda_ep TopK: K must be non-negative".into(),
            ));
        }
        let axis = normalized as usize;
        let width = input.shape[axis];
        let k = raw_k as usize;
        if k > width {
            return Err(EpError::KernelFailed(
                "cuda_ep TopK: K exceeds selected axis".into(),
            ));
        }
        let mut expected = input.shape.to_vec();
        expected[axis] = k;
        if outputs[0].shape != expected || outputs[1].shape != expected {
            return Err(EpError::KernelFailed(
                "cuda_ep TopK: output shapes are invalid".into(),
            ));
        }
        if k == 0 {
            if !capturing {
                *warmed = Some(TopKCaptureSignature {
                    input_shape: input.shape.to_vec(),
                    values_shape: outputs[0].shape.to_vec(),
                    indices_shape: outputs[1].shape.to_vec(),
                    k_ptr,
                    k,
                });
            }
            return Ok(());
        }
        let inner = input.shape[axis + 1..].iter().product::<usize>();
        let outer = input.shape[..axis].iter().product::<usize>();
        let slices = outer * inner;
        let input_ptr = cuptr(input.data_ptr::<u8>() as *const c_void);
        let values_ptr = cuptr(outputs[0].data_ptr_mut::<u8>() as *const c_void);
        let indices_ptr = cuptr(outputs[1].data_ptr_mut::<i64>() as *const c_void);
        let slices = slices as u64;
        let width = width as u64;
        let inner = inner as u64;
        let k_u64 = k as u64;
        let largest = i32::from(self.largest);
        // The default `topk_*` kernel maps one slice to one thread, which is
        // ideal when there are enough slices to fill the device but collapses
        // to a single active thread at decode (`slices == 1`, e.g. a 64-expert
        // MoE router). When the slice count cannot saturate the device and the
        // dynamic shared memory fits in the default 48 KiB block budget, launch
        // the block-per-slice `topk_block_*` kernel instead: it reduces each
        // slice across a whole block and is byte-identical.
        let sm_count = u64::from(self.runtime.capabilities().multiprocessor_count());
        let block_smem = (k as u64)
            .checked_add(u64::from(BLOCK))
            .and_then(|slots| slots.checked_mul(std::mem::size_of::<i64>() as u64))
            .and_then(|idx_bytes| idx_bytes.checked_add(u64::from(BLOCK) * key_bytes as u64));
        let use_block = slices > 0
            && width > 1
            && slices <= sm_count
            && block_smem.is_some_and(|bytes| bytes <= MAX_BLOCK_SMEM_BYTES);
        if use_block {
            let block_func = self
                .runtime
                .nvrtc_function("topk_v2", SOURCE, block_function)?;
            let shared_mem_bytes = u32::try_from(block_smem.unwrap()).map_err(|_| {
                EpError::KernelFailed("cuda_ep TopK: shared memory exceeds CUDA limits".into())
            })?;
            let mut builder = self.runtime.stream().launch_builder(&block_func);
            builder
                .arg(&input_ptr)
                .arg(&values_ptr)
                .arg(&indices_ptr)
                .arg(&slices)
                .arg(&width)
                .arg(&inner)
                .arg(&k_u64)
                .arg(&largest);
            unsafe {
                builder.launch(LaunchConfig {
                    grid_dim: (slices.clamp(1, 65_535) as u32, 1, 1),
                    block_dim: (BLOCK, 1, 1),
                    shared_mem_bytes,
                })
            }
            .map_err(|e| driver_err("launch TopK", e))?;
        } else {
            let func = self.runtime.nvrtc_function("topk_v2", SOURCE, function)?;
            let mut builder = self.runtime.stream().launch_builder(&func);
            builder
                .arg(&input_ptr)
                .arg(&values_ptr)
                .arg(&indices_ptr)
                .arg(&slices)
                .arg(&width)
                .arg(&inner)
                .arg(&k_u64)
                .arg(&largest);
            unsafe {
                builder.launch(LaunchConfig {
                    grid_dim: (
                        (slices.div_ceil(BLOCK as u64).clamp(1, 65_535) as u32),
                        1,
                        1,
                    ),
                    block_dim: (BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|e| driver_err("launch TopK", e))?;
        }
        if !capturing {
            *warmed = Some(TopKCaptureSignature {
                input_shape: input.shape.to_vec(),
                values_shape: outputs[0].shape.to_vec(),
                indices_shape: outputs[1].shape.to_vec(),
                k_ptr,
                k,
            });
            self.runtime.synchronize()?;
        }
        Ok(())
    }

    fn supports_strided_input(&self, _: usize) -> bool {
        false
    }
    fn capture_support(&self) -> onnx_runtime_ep_api::CaptureSupport {
        match self.warmed_signature.lock() {
            Ok(signature) if signature.is_some() => onnx_runtime_ep_api::CaptureSupport::Supported,
            Ok(_) => onnx_runtime_ep_api::CaptureSupport::unsupported(
                "TopK requires an eager warmup to fold its scalar K input before capture",
            ),
            Err(_) => onnx_runtime_ep_api::CaptureSupport::unsupported(
                "TopK capture signature lock was poisoned",
            ),
        }
    }
}
