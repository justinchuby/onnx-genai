//! Common ONNX `Resize` modes implemented with N-D NVRTC interpolation.

use std::ffi::c_void;
use std::sync::Arc;

use cudarc::driver::{LaunchConfig, PushKernelArg};
use onnx_runtime_ep_api::{
    CapacityRange, EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata,
    TensorMut, TensorView, WorkspaceLifetime, WorkspacePreparation, WorkspaceRequirement,
    WorkspaceView,
};
use onnx_runtime_ir::{Attribute, DataType, Node};

use crate::error::{driver_err, not_implemented};
use crate::runtime::{CudaRuntime, cuptr};

use super::metadata_workspace::{
    MetadataWorkspace, checked_metadata_strides, checked_tensor_bytes,
};

const BLOCK: u32 = 256;
const SOURCE: &str = r#"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ float load_resize_value(
    const void* values, int dtype, unsigned long long index) {
  if (dtype == 0) return ((const float*)values)[index];
  if (dtype == 1) return __half2float(((const __half*)values)[index]);
  return __bfloat162float(((const __nv_bfloat16*)values)[index]);
}

__device__ __forceinline__ void store_resize_value(
    void* values, int dtype, unsigned long long index, float value) {
  if (dtype == 0) ((float*)values)[index] = value;
  else if (dtype == 1) ((__half*)values)[index] = __float2half_rn(value);
  else ((__nv_bfloat16*)values)[index] = __float2bfloat16_rn(value);
}

__device__ __forceinline__ double source_coordinate(
    unsigned long long output_index, unsigned long long input_size,
    unsigned long long output_size, double scale, int coordinate_mode) {
  const double x = (double)output_index;
  if (coordinate_mode == 0) return (x + 0.5) / scale - 0.5;
  if (coordinate_mode == 1)
    return output_size <= 1 ? 0.0
                            : x * (double)(input_size - 1) / (double)(output_size - 1);
  return x / scale;
}

__device__ __forceinline__ unsigned long long nearest_index(
    double coordinate, unsigned long long size, int nearest_mode) {
  const double lower = floor(coordinate);
  const double fraction = coordinate - lower;
  double selected;
  if (nearest_mode == 0) selected = fraction <= 0.5 ? lower : lower + 1.0;
  else if (nearest_mode == 1) selected = fraction < 0.5 ? lower : lower + 1.0;
  else if (nearest_mode == 2) selected = lower;
  else selected = ceil(coordinate);
  selected = fmax(0.0, fmin(selected, (double)(size - 1)));
  return (unsigned long long)selected;
}

template <bool Symmetric>
__device__ __forceinline__ void resize_nd_impl(
    const void* input, void* output, const unsigned long long* integer_metadata,
    const double* scales, unsigned long long output_elements, int rank, int dtype,
    int interpolation_mode, int coordinate_mode, int nearest_mode) {
  const unsigned long long* input_dimensions = integer_metadata;
  const unsigned long long* output_dimensions = integer_metadata + rank;
  const unsigned long long* input_strides = integer_metadata + rank * 2;
  const unsigned long long* output_strides = integer_metadata + rank * 3;
  for (unsigned long long output_linear =
           blockIdx.x * blockDim.x + threadIdx.x;
       output_linear < output_elements;
       output_linear += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long remaining = output_linear;
    unsigned long long lower_offset = 0;
    unsigned long long upper_delta[16];
    double upper_weight[16];
    for (int axis = 0; axis < rank; ++axis) {
      const unsigned long long output_coordinate =
          remaining / output_strides[axis];
      remaining %= output_strides[axis];
      double coordinate;
      if (Symmetric) {
        coordinate = scales[rank + axis] + ((double)output_coordinate + 0.5) / scales[axis] - 0.5;
      } else {
        coordinate = source_coordinate(
            output_coordinate, input_dimensions[axis], output_dimensions[axis],
            scales[axis], coordinate_mode);
      }
      if (interpolation_mode == 0) {
        lower_offset += nearest_index(coordinate, input_dimensions[axis], nearest_mode)
                        * input_strides[axis];
        upper_delta[axis] = 0;
        upper_weight[axis] = 0.0;
      } else {
        const long long lower_raw = (long long)floor(coordinate);
        const double fraction = coordinate - (double)lower_raw;
        const long long upper_raw = lower_raw + 1;
        const unsigned long long lower =
            (unsigned long long)max(0LL, min(lower_raw, (long long)input_dimensions[axis] - 1));
        const unsigned long long upper =
            (unsigned long long)max(0LL, min(upper_raw, (long long)input_dimensions[axis] - 1));
        lower_offset += lower * input_strides[axis];
        upper_delta[axis] = (upper - lower) * input_strides[axis];
        upper_weight[axis] = fraction;
      }
    }
    if (interpolation_mode == 0) {
      store_resize_value(output, dtype, output_linear,
                         load_resize_value(input, dtype, lower_offset));
      continue;
    }
    double sum = 0.0;
    const unsigned long long combinations = 1ULL << rank;
    for (unsigned long long combination = 0; combination < combinations; ++combination) {
      unsigned long long input_offset = lower_offset;
      double weight = 1.0;
      for (int axis = 0; axis < rank; ++axis) {
        if ((combination >> axis) & 1ULL) {
          input_offset += upper_delta[axis];
          weight *= upper_weight[axis];
        } else {
          weight *= 1.0 - upper_weight[axis];
        }
      }
      sum += (double)load_resize_value(input, dtype, input_offset) * weight;
    }
    store_resize_value(output, dtype, output_linear, (float)sum);
  }
}

extern "C" __global__ void resize_nd(
    const void* input, void* output, const unsigned long long* metadata,
    const double* scales, unsigned long long elements, int rank, int dtype,
    int interpolation_mode, int coordinate_mode, int nearest_mode) {
  resize_nd_impl<false>(input, output, metadata, scales, elements, rank, dtype,
                        interpolation_mode, coordinate_mode, nearest_mode);
}

extern "C" __global__ void resize_nd_symmetric(
    const void* input, void* output, const unsigned long long* metadata,
    const double* scales, unsigned long long elements, int rank, int dtype,
    int interpolation_mode, int coordinate_mode, int nearest_mode) {
  resize_nd_impl<true>(input, output, metadata, scales, elements, rank, dtype,
                       interpolation_mode, coordinate_mode, nearest_mode);
}
"#;

const SEP_SOURCE: &str = r#"
#include <cuda_fp16.h>
#include <cuda_bf16.h>

__device__ __forceinline__ double load_sep_f64(
    const void* values, int dtype, unsigned long long index) {
  if (dtype == 0) return (double)((const float*)values)[index];
  if (dtype == 1) return (double)__half2float(((const __half*)values)[index]);
  if (dtype == 2) return (double)__bfloat162float(((const __nv_bfloat16*)values)[index]);
  return ((const double*)values)[index];
}

__device__ __forceinline__ void store_sep_f64(
    void* values, int dtype, unsigned long long index, double value) {
  if (dtype == 0) ((float*)values)[index] = (float)value;
  else if (dtype == 1) ((__half*)values)[index] = __float2half_rn((float)value);
  else if (dtype == 2) ((__nv_bfloat16*)values)[index] = __float2bfloat16_rn((float)value);
  else ((double*)values)[index] = value;
}

__device__ __forceinline__ double sep_source_coord(
    unsigned long long output_index, unsigned long long input_size,
    unsigned long long output_size, double scale,
    double roi_start, double roi_end, int coord_mode) {
  const double x = (double)output_index;
  if (coord_mode == 0) {
    return (x + 0.5) / scale - 0.5;
  } else if (coord_mode == 1) {
    return output_size > 1 ? ((x + 0.5) / scale - 0.5) : 0.0;
  } else if (coord_mode == 2) {
    return output_size <= 1
               ? 0.0
               : x * (double)(input_size > 0 ? input_size - 1 : 0) /
                     (double)(output_size - 1);
  } else if (coord_mode == 3) {
    return x / scale;
  } else if (coord_mode == 4) {
    const double input_span = (double)(input_size > 0 ? input_size - 1 : 0);
    if (output_size > 1) {
      const double last = (double)(output_size - 1);
      if (output_index == 0) return roi_start * input_span;
      if (output_index + 1 == output_size) return roi_end * input_span;
      const double t = x / last;
      return ((1.0 - t) * roi_start + t * roi_end) * input_span;
    }
    return (0.5 * roi_start + 0.5 * roi_end) * input_span;
  } else {
    const double exact_output = (double)input_size * scale;
    const double adjustment = exact_output == 0.0 ? 0.0 : (double)output_size / exact_output;
    const double offset = (double)input_size * 0.5 * (1.0 - adjustment);
    return offset + (x + 0.5) / scale - 0.5;
  }
}

__device__ __forceinline__ unsigned long long sep_nearest_index(
    double coordinate, unsigned long long size, int nearest_mode) {
  const double lower = floor(coordinate);
  const double fraction = coordinate - lower;
  double selected;
  if (nearest_mode == 0) selected = fraction <= 0.5 ? lower : lower + 1.0;
  else if (nearest_mode == 1) selected = fraction < 0.5 ? lower : lower + 1.0;
  else if (nearest_mode == 2) selected = lower;
  else selected = ceil(coordinate);
  selected = fmax(0.0, fmin(selected, (double)(size - 1)));
  return (unsigned long long)selected;
}

__device__ __forceinline__ double sep_cubic_weight(double distance, double a) {
  const double x = fabs(distance);
  if (x <= 1.0) {
    return ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0;
  } else if (x < 2.0) {
    return (((a * x - 5.0 * a) * x + 8.0 * a) * x) - 4.0 * a;
  }
  return 0.0;
}

extern "C" __global__ void resize_axis_1d(
    const void* src, void* dst,
    unsigned long long outer, unsigned long long in_dim,
    unsigned long long out_dim, unsigned long long inner,
    double scale, double roi_start, double roi_end,
    int src_dtype, int dst_dtype,
    int mode, int coord_mode, int nearest_mode,
    double cubic_coeff_a, int exclude_outside, int antialias) {
  const unsigned long long total = outer * out_dim * inner;
  const unsigned long long out_plane = out_dim * inner;
  const unsigned long long in_plane = in_dim * inner;
  const long long max_idx = (long long)in_dim - 1;
  for (unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
       idx < total;
       idx += (unsigned long long)gridDim.x * blockDim.x) {
    const unsigned long long o = idx / out_plane;
    const unsigned long long rem = idx % out_plane;
    const unsigned long long out_x = rem / inner;
    const unsigned long long in_i = rem % inner;
    const unsigned long long base_src = o * in_plane + in_i;
    const double coord = sep_source_coord(
        out_x, in_dim, out_dim, scale, roi_start, roi_end, coord_mode);
    if (coord_mode == 5 && (!isfinite(coord) || coord < 0.0 || coord > (double)max_idx)) {
      store_sep_f64(dst, dst_dtype, idx, 0.0);
      continue;
    }
    double out_val = 0.0;
    if (mode == 0) {
      const unsigned long long src_x = sep_nearest_index(coord, in_dim, nearest_mode);
      out_val = load_sep_f64(src, src_dtype, base_src + src_x * inner);
    } else if (mode == 1) {
      if (antialias && scale < 1.0) {
        const long long fl = (long long)floor(coord);
        const double frac = coord - (double)fl;
        const double ratio = (frac == 0.0) ? 1.0 : frac;
        const long long base = (frac == 0.0) ? (fl - 1) : fl;
        const long long start = (long long)floor(-1.0 / scale) + 1;
        const long long end = 2 - start;
        double sum = 0.0;
        double w_lo = 0.0;
        double w_hi = 0.0;
        for (long long i = start; i < end; ++i) {
          const long long index = base + i;
          if (exclude_outside && (index < 0 || index > max_idx)) continue;
          const double arg = ((double)i - ratio) * scale;
          const double w = fmax(0.0, fmin(1.0, 1.0 - fabs(arg)));
          sum += w;
          if (index <= 0) w_lo += w;
          else if (index >= max_idx) w_hi += w;
        }
        double acc = 0.0;
        if (sum != 0.0) {
          if (in_dim == 1) {
            acc = load_sep_f64(src, src_dtype, base_src);
          } else {
            if (w_lo != 0.0) {
              acc += (w_lo / sum) * load_sep_f64(src, src_dtype, base_src);
            }
            for (long long i = start; i < end; ++i) {
              const long long index = base + i;
              if (index <= 0 || index >= max_idx) continue;
              const double arg = ((double)i - ratio) * scale;
              const double w = fmax(0.0, fmin(1.0, 1.0 - fabs(arg)));
              if (w == 0.0) continue;
              acc += (w / sum) * load_sep_f64(src, src_dtype, base_src + (unsigned long long)index * inner);
            }
            if (w_hi != 0.0) {
              acc += (w_hi / sum) * load_sep_f64(src, src_dtype, base_src + (unsigned long long)max_idx * inner);
            }
          }
        }
        out_val = acc;
      } else {
        const long long low = (long long)floor(coord);
        const double frac = coord - (double)low;
        if (frac == 0.0 || !isfinite(frac)) {
          const unsigned long long c0 = (unsigned long long)max(0LL, min(low, max_idx));
          out_val = load_sep_f64(src, src_dtype, base_src + c0 * inner);
        } else {
          const unsigned long long c0 = (unsigned long long)max(0LL, min(low, max_idx));
          const unsigned long long c1 = (unsigned long long)max(0LL, min(low + 1, max_idx));
          out_val = (1.0 - frac) * load_sep_f64(src, src_dtype, base_src + c0 * inner) +
                    frac * load_sep_f64(src, src_dtype, base_src + c1 * inner);
        }
      }
    } else {
      if (antialias && scale < 1.0) {
        const long long fl = (long long)floor(coord);
        const double frac = coord - (double)fl;
        const double ratio = (frac == 0.0) ? 1.0 : frac;
        const long long base = (frac == 0.0) ? (fl - 1) : fl;
        const long long start = (long long)floor(-2.0 / scale) + 1;
        const long long end = 2 - start;
        double sum = 0.0;
        double w_lo = 0.0;
        double w_hi = 0.0;
        for (long long i = start; i < end; ++i) {
          const long long index = base + i;
          if (exclude_outside && (index < 0 || index > max_idx)) continue;
          const double arg = ((double)i - ratio) * scale;
          const double w = sep_cubic_weight(arg, cubic_coeff_a);
          sum += w;
          if (index <= 0) w_lo += w;
          else if (index >= max_idx) w_hi += w;
        }
        double acc = 0.0;
        if (sum != 0.0) {
          if (in_dim == 1) {
            acc = load_sep_f64(src, src_dtype, base_src);
          } else {
            if (w_lo != 0.0) {
              acc += (w_lo / sum) * load_sep_f64(src, src_dtype, base_src);
            }
            for (long long i = start; i < end; ++i) {
              const long long index = base + i;
              if (index <= 0 || index >= max_idx) continue;
              const double arg = ((double)i - ratio) * scale;
              const double w = sep_cubic_weight(arg, cubic_coeff_a);
              if (w == 0.0) continue;
              acc += (w / sum) * load_sep_f64(src, src_dtype, base_src + (unsigned long long)index * inner);
            }
            if (w_hi != 0.0) {
              acc += (w_hi / sum) * load_sep_f64(src, src_dtype, base_src + (unsigned long long)max_idx * inner);
            }
          }
        }
        out_val = acc;
      } else {
        const long long base = (long long)floor(coord);
        double ws[4];
        double sum = 0.0;
        double w_lo = 0.0;
        double w_hi = 0.0;
        for (int t = 0; t < 4; ++t) {
          const long long index = base + (long long)(t - 1);
          double w = sep_cubic_weight(coord - (double)index, cubic_coeff_a);
          if (exclude_outside && (index < 0 || index > max_idx)) w = 0.0;
          ws[t] = w;
          sum += w;
          if (index <= 0) w_lo += w;
          else if (index >= max_idx) w_hi += w;
        }
        double acc = 0.0;
        const double inv = (exclude_outside && sum != 0.0) ? (1.0 / sum) : 1.0;
        if (in_dim == 1) {
          if (sum != 0.0) {
            acc = (sum * inv) * load_sep_f64(src, src_dtype, base_src);
          }
        } else {
          if (w_lo != 0.0) {
            acc += (w_lo * inv) * load_sep_f64(src, src_dtype, base_src);
          }
          for (int t = 0; t < 4; ++t) {
            const long long index = base + (long long)(t - 1);
            if (index <= 0 || index >= max_idx) continue;
            const double w = ws[t] * inv;
            if (w == 0.0) continue;
            acc += w * load_sep_f64(src, src_dtype, base_src + (unsigned long long)index * inner);
          }
          if (w_hi != 0.0) {
            acc += (w_hi * inv) * load_sep_f64(src, src_dtype, base_src + (unsigned long long)max_idx * inner);
          }
        }
        out_val = acc;
      }
    }
    store_sep_f64(dst, dst_dtype, idx, out_val);
  }
}

extern "C" __global__ void resize_tf_outside_cast(
    const double* src, void* dst,
    const unsigned long long* dims,
    const double* rois,
    unsigned long long total, int rank, int dst_dtype, double extrap_val) {
  const unsigned long long* in_dims = dims;
  const unsigned long long* out_dims = dims + rank;
  const double* roi_starts = rois;
  const double* roi_ends = rois + rank;
  for (unsigned long long idx = blockIdx.x * blockDim.x + threadIdx.x;
       idx < total;
       idx += (unsigned long long)gridDim.x * blockDim.x) {
    unsigned long long rem = idx;
    bool outside = false;
    for (int axis = rank - 1; axis >= 0; --axis) {
      const unsigned long long od = out_dims[axis];
      const unsigned long long out_x = rem % od;
      rem /= od;
      const unsigned long long id = in_dims[axis];
      const double c = sep_source_coord(
          out_x, id, od, 1.0, roi_starts[axis], roi_ends[axis], 4);
      if (!isfinite(c) || c < 0.0 || c > (double)(id - 1)) {
        outside = true;
      }
    }
    store_sep_f64(dst, dst_dtype, idx, outside ? extrap_val : src[idx]);
  }
}
"#;

#[derive(Clone, Copy, PartialEq, Eq)]
enum InterpolationMode {
    Nearest,
    Linear,
    Cubic,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum CoordinateMode {
    HalfPixel,
    PytorchHalfPixel,
    AlignCorners,
    Asymmetric,
    TfCropAndResize,
    HalfPixelSymmetric,
}

impl CoordinateMode {
    pub(super) fn parse(value: &str) -> std::result::Result<Self, String> {
        match value {
            "half_pixel" => Ok(Self::HalfPixel),
            "pytorch_half_pixel" => Ok(Self::PytorchHalfPixel),
            "align_corners" => Ok(Self::AlignCorners),
            "asymmetric" => Ok(Self::Asymmetric),
            "tf_crop_and_resize" => Ok(Self::TfCropAndResize),
            "half_pixel_symmetric" => Ok(Self::HalfPixelSymmetric),
            other => Err(format!(
                "coordinate_transformation_mode {other:?} unsupported; expected half_pixel, \
                 pytorch_half_pixel, align_corners, asymmetric, tf_crop_and_resize, or \
                 half_pixel_symmetric"
            )),
        }
    }

    fn code(self) -> i32 {
        match self {
            Self::HalfPixel => 0,
            Self::PytorchHalfPixel => 1,
            Self::AlignCorners => 2,
            Self::Asymmetric => 3,
            Self::TfCropAndResize => 4,
            Self::HalfPixelSymmetric => 5,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NearestMode {
    RoundPreferFloor,
    RoundPreferCeil,
    Floor,
    Ceil,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AspectPolicy {
    Stretch,
    NotLarger,
    NotSmaller,
}

impl AspectPolicy {
    fn parse(value: &str) -> std::result::Result<Self, String> {
        match value {
            "stretch" => Ok(Self::Stretch),
            "not_larger" => Ok(Self::NotLarger),
            "not_smaller" => Ok(Self::NotSmaller),
            other => Err(format!(
                "keep_aspect_ratio_policy {other:?} unsupported; expected stretch, not_larger, or not_smaller"
            )),
        }
    }
}

pub struct ResizeFactory {
    pub runtime: Arc<CudaRuntime>,
    pub since_version: u32,
}

impl KernelFactory for ResizeFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let mode = match node
            .attr("mode")
            .and_then(Attribute::as_str)
            .unwrap_or("nearest")
        {
            "nearest" => InterpolationMode::Nearest,
            "linear" => InterpolationMode::Linear,
            "cubic" => InterpolationMode::Cubic,
            other => {
                return Err(not_implemented(format!(
                    "Resize mode {other:?} (supported: nearest, linear, cubic)"
                )));
            }
        };
        let coordinate_default = if self.since_version == 10 {
            "asymmetric"
        } else {
            "half_pixel"
        };
        let coordinate_mode = CoordinateMode::parse(
            node.attr("coordinate_transformation_mode")
                .and_then(Attribute::as_str)
                .unwrap_or(coordinate_default),
        )
        .map_err(|reason| not_implemented(format!("Resize {reason}")))?;
        let nearest_default = if self.since_version == 10 {
            "floor"
        } else {
            "round_prefer_floor"
        };
        let nearest_mode = match node
            .attr("nearest_mode")
            .and_then(Attribute::as_str)
            .unwrap_or(nearest_default)
        {
            "round_prefer_floor" => NearestMode::RoundPreferFloor,
            "round_prefer_ceil" => NearestMode::RoundPreferCeil,
            "floor" => NearestMode::Floor,
            "ceil" => NearestMode::Ceil,
            other => {
                return Err(not_implemented(format!("Resize nearest_mode {other:?}")));
            }
        };
        let antialias = match node.attr("antialias").and_then(Attribute::as_int) {
            None | Some(0) => false,
            Some(1) => true,
            Some(other) => {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep Resize: antialias must be 0 or 1, got {other}"
                )));
            }
        };
        let exclude_outside = match node.attr("exclude_outside").and_then(Attribute::as_int) {
            None | Some(0) => false,
            Some(1) => true,
            Some(other) => {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep Resize: exclude_outside must be 0 or 1, got {other}"
                )));
            }
        };
        let aspect_policy = AspectPolicy::parse(
            node.attr("keep_aspect_ratio_policy")
                .and_then(Attribute::as_str)
                .unwrap_or("stretch"),
        )
        .map_err(|reason| not_implemented(format!("Resize {reason}")))?;
        let cubic_coeff_a = node
            .attr("cubic_coeff_a")
            .and_then(Attribute::as_float)
            .unwrap_or(-0.75) as f64;
        let extrapolation_value = node
            .attr("extrapolation_value")
            .and_then(Attribute::as_float)
            .unwrap_or(0.0) as f64;
        Ok(Box::new(ResizeKernel {
            runtime: self.runtime.clone(),
            since_version: self.since_version,
            mode,
            coordinate_mode,
            nearest_mode,
            antialias,
            exclude_outside,
            aspect_policy,
            cubic_coeff_a,
            extrapolation_value,
            axes: node
                .attr("axes")
                .and_then(Attribute::as_ints)
                .map(<[i64]>::to_vec),
        }))
    }
}

struct ResizeKernel {
    runtime: Arc<CudaRuntime>,
    since_version: u32,
    mode: InterpolationMode,
    coordinate_mode: CoordinateMode,
    nearest_mode: NearestMode,
    antialias: bool,
    exclude_outside: bool,
    aspect_policy: AspectPolicy,
    cubic_coeff_a: f64,
    extrapolation_value: f64,
    axes: Option<Vec<i64>>,
}

fn device_bytes(runtime: &CudaRuntime, input: &TensorView) -> Result<Vec<u8>> {
    if !input.is_contiguous() {
        return Err(not_implemented("Resize with strided control input"));
    }
    let mut bytes =
        vec![0; checked_tensor_bytes("Resize", "control input", input.dtype, input.shape)?];
    if !bytes.is_empty() {
        unsafe { runtime.dtoh(&mut bytes, cuptr(input.data_ptr::<u8>() as *const c_void))? };
    }
    Ok(bytes)
}

fn device_f32(runtime: &CudaRuntime, input: &TensorView, name: &str) -> Result<Vec<f32>> {
    if input.dtype != DataType::Float32 {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep Resize: {name} must be Float32"
        )));
    }
    Ok(device_bytes(runtime, input)?
        .chunks_exact(4)
        .map(|bytes| f32::from_ne_bytes(bytes.try_into().expect("four-byte chunk")))
        .collect())
}

fn device_i64(runtime: &CudaRuntime, input: &TensorView, name: &str) -> Result<Vec<i64>> {
    if input.dtype != DataType::Int64 {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep Resize: {name} must be Int64"
        )));
    }
    Ok(device_bytes(runtime, input)?
        .chunks_exact(8)
        .map(|bytes| i64::from_ne_bytes(bytes.try_into().expect("eight-byte chunk")))
        .collect())
}

fn device_f64_values(runtime: &CudaRuntime, input: &TensorView, name: &str) -> Result<Vec<f64>> {
    let bytes = device_bytes(runtime, input)?;
    match input.dtype {
        DataType::Float32 => Ok(bytes
            .chunks_exact(4)
            .map(|c| f64::from(f32::from_ne_bytes(c.try_into().expect("4 bytes"))))
            .collect()),
        DataType::Float64 => Ok(bytes
            .chunks_exact(8)
            .map(|c| f64::from_ne_bytes(c.try_into().expect("8 bytes")))
            .collect()),
        DataType::Float16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| {
                half::f16::from_bits(u16::from_ne_bytes(c.try_into().expect("2 bytes"))).to_f64()
            })
            .collect()),
        DataType::BFloat16 => Ok(bytes
            .chunks_exact(2)
            .map(|c| {
                half::bf16::from_bits(u16::from_ne_bytes(c.try_into().expect("2 bytes"))).to_f64()
            })
            .collect()),
        other => Err(EpError::KernelFailed(format!(
            "cuda_ep Resize: {name} must be a floating-point tensor, got {other:?}"
        ))),
    }
}

fn dtype_code(dtype: DataType) -> Result<i32> {
    match dtype {
        DataType::Float32 => Ok(0),
        DataType::Float16 => Ok(1),
        DataType::BFloat16 => Ok(2),
        DataType::Float64 => Ok(3),
        other => Err(not_implemented(format!(
            "Resize dtype {other:?} (supported: Float32, Float16, BFloat16, Float64)"
        ))),
    }
}

fn round_aspect_extent(input: usize, numerator: usize, denominator: usize) -> Result<usize> {
    let product = (input as u128)
        .checked_mul(numerator as u128)
        .ok_or_else(|| {
            EpError::KernelFailed("cuda_ep Resize: aspect-ratio extent overflow".into())
        })?;
    let denominator = denominator as u128;
    usize::try_from((product + denominator / 2) / denominator).map_err(|_| {
        EpError::KernelFailed("cuda_ep Resize: aspect-ratio output extent exceeds usize".into())
    })
}

fn separable_axis_order(in_shape: &[usize], out_shape: &[usize]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..in_shape.len()).collect();
    order.sort_by(|&a, &b| {
        let lhs = (out_shape[a] as u128) * (in_shape[b] as u128);
        let rhs = (out_shape[b] as u128) * (in_shape[a] as u128);
        lhs.cmp(&rhs).then_with(|| a.cmp(&b))
    });
    order
}

struct SeparableSchedule {
    scales: Vec<f64>,
    roi_starts: Vec<f64>,
    roi_ends: Vec<f64>,
    pass_axes: Vec<usize>,
    has_outside: bool,
    num_bufs: usize,
    buf_bytes: usize,
    meta_bytes: usize,
    total_bytes: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ResizeControl {
    Scales(usize),
    Sizes(usize),
}

fn select_control(since_version: u32, inputs: &[TensorMetadata<'_>]) -> Result<ResizeControl> {
    if since_version == 10 {
        return inputs
            .get(1)
            .filter(|input| input.present)
            .map(|_| ResizeControl::Scales(1))
            .ok_or_else(|| {
                EpError::KernelFailed("cuda_ep Resize-10: scales input 1 must be present".into())
            });
    }
    let nonempty = |slot: usize| -> Result<bool> {
        let Some(input) = inputs.get(slot).filter(|input| input.present) else {
            return Ok(false);
        };
        let elements = if input.shape.contains(&0) {
            Some(0)
        } else {
            onnx_runtime_ir::checked_numel(input.shape)
        };
        elements.map(|elements| elements != 0).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "cuda_ep Resize: control input {slot} element count overflows; reduce its shape"
            ))
        })
    };
    match (nonempty(2)?, nonempty(3)?) {
        (true, false) => Ok(ResizeControl::Scales(2)),
        (false, true) => Ok(ResizeControl::Sizes(3)),
        _ => Err(EpError::KernelFailed(
            "cuda_ep Resize: exactly one non-empty scales or sizes input is required".into(),
        )),
    }
}

struct ResizeMetadata {
    workspace: MetadataWorkspace,
    control: ResizeControl,
    symmetric: bool,
    integer_bytes: usize,
}

fn resize_metadata(
    since_version: u32,
    coordinate_mode: CoordinateMode,
    inputs: &[TensorMetadata<'_>],
    outputs: &[OutputMetadata<'_>],
) -> Result<ResizeMetadata> {
    if inputs.is_empty()
        || !inputs[0].present
        || outputs.len() != 1
        || (since_version == 10 && inputs.len() != 2)
        || (since_version >= 11 && !(1..=4).contains(&inputs.len()))
    {
        return Err(EpError::KernelFailed(
            "cuda_ep Resize: invalid input/output metadata arity".into(),
        ));
    }
    let rank = inputs[0].shape.len();
    if rank > 16 {
        return Err(not_implemented("Resize rank greater than 16"));
    }
    if inputs[0].shape.contains(&0) {
        return Err(not_implemented("Resize with an empty input dimension"));
    }
    dtype_code(inputs[0].dtype)?;
    checked_tensor_bytes("Resize", "input", inputs[0].dtype, inputs[0].shape)?;
    let control = select_control(since_version, inputs)?;
    let symmetric = matches!(coordinate_mode, CoordinateMode::HalfPixelSymmetric)
        && matches!(control, ResizeControl::Scales(_));
    let integer_bytes = rank * 32; // rank <= 16; four u64 arrays.
    let bytes = integer_bytes + rank * 8 * if symmetric { 2 } else { 1 };
    Ok(ResizeMetadata {
        workspace: MetadataWorkspace::for_bytes("Resize", bytes, &outputs[0])?,
        control,
        symmetric,
        integer_bytes,
    })
}

fn scaled_extent(axis: usize, input: usize, scale: f64) -> Result<usize> {
    let extent = (input as f64 * scale).floor();
    if !scale.is_finite()
        || scale <= 0.0
        || !extent.is_finite()
        || extent < 0.0
        || extent >= isize::MAX as f64
    {
        return Err(EpError::KernelFailed(format!(
            "cuda_ep Resize: scale {scale} produces an unaddressable extent at axis {axis}; use a positive finite scale and reduce the resized shape"
        )));
    }
    Ok(extent as usize)
}

impl ResizeKernel {
    fn use_fast_nd_path(&self, dtype: DataType) -> bool {
        matches!(
            self.mode,
            InterpolationMode::Nearest | InterpolationMode::Linear
        ) && matches!(
            self.coordinate_mode,
            CoordinateMode::HalfPixel
                | CoordinateMode::AlignCorners
                | CoordinateMode::Asymmetric
                | CoordinateMode::HalfPixelSymmetric
        ) && !self.antialias
            && !self.exclude_outside
            && self.aspect_policy == AspectPolicy::Stretch
            && matches!(
                dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            )
    }

    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        if outputs.len() != 1
            || (self.since_version == 10 && inputs.len() != 2)
            || (self.since_version >= 11 && !(1..=4).contains(&inputs.len()))
        {
            return Err(EpError::KernelFailed(
                "cuda_ep Resize: invalid input/output arity".into(),
            ));
        }
        if self.runtime.is_capturing()? {
            return Err(not_implemented(
                "Resize during CUDA graph capture because scales/sizes are device inputs",
            ));
        }
        if self.use_fast_nd_path(inputs[0].dtype) {
            return self.run_fast_nd(inputs, outputs, workspace);
        }
        self.run_separable(inputs, outputs, workspace)
    }

    fn plan_separable(
        &self,
        inputs: &[TensorView],
        output_shape: &[usize],
    ) -> Result<SeparableSchedule> {
        let metadata: [_; 4] = std::array::from_fn(|index| {
            inputs.get(index).map_or(
                TensorMetadata::new(DataType::Undefined, &[], false),
                |input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()),
            )
        });
        let control = select_control(self.since_version, &metadata[..inputs.len()])?;
        let input = &inputs[0];
        let rank = input.shape.len();
        if rank > 16 {
            return Err(not_implemented("Resize rank greater than 16"));
        }
        let axes = normalize_axes(self.axes.as_deref(), rank)?;
        let (scales_input, sizes_input) = match control {
            ResizeControl::Scales(slot) => (Some(&inputs[slot]), None),
            ResizeControl::Sizes(slot) => (None, Some(&inputs[slot])),
        };
        let mut scales = vec![1.0_f64; rank];
        let mut expected = input.shape.to_vec();
        if let Some(scales_input) = scales_input {
            if self.aspect_policy != AspectPolicy::Stretch {
                return Err(EpError::KernelFailed(
                    "cuda_ep Resize: scales cannot be used with keep_aspect_ratio_policy != stretch"
                        .into(),
                ));
            }
            let values = device_f32(&self.runtime, scales_input, "scales")?;
            if values.len() != axes.len() {
                return Err(EpError::KernelFailed(
                    "cuda_ep Resize: scales length must match resize axes".into(),
                ));
            }
            for (&axis, &scale) in axes.iter().zip(&values) {
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(EpError::KernelFailed(
                        "cuda_ep Resize: scales must be positive and finite".into(),
                    ));
                }
                scales[axis] = f64::from(scale);
                expected[axis] = scaled_extent(axis, input.shape[axis], scales[axis])?;
            }
        } else if let Some(sizes_input) = sizes_input {
            let values = device_i64(&self.runtime, sizes_input, "sizes")?;
            if values.len() != axes.len() {
                return Err(EpError::KernelFailed(
                    "cuda_ep Resize: sizes length must match resize axes".into(),
                ));
            }
            let requested = values
                .iter()
                .map(|&size| {
                    usize::try_from(size)
                        .ok()
                        .filter(|&v| v > 0)
                        .ok_or_else(|| {
                            EpError::KernelFailed(
                                "cuda_ep Resize: sizes must be positive and addressable".into(),
                            )
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            match self.aspect_policy {
                AspectPolicy::Stretch => {
                    for (&axis, &size) in axes.iter().zip(&requested) {
                        expected[axis] = size;
                        scales[axis] = size as f64 / input.shape[axis] as f64;
                    }
                }
                policy => {
                    if axes.is_empty() {
                        return Err(EpError::KernelFailed(
                            "cuda_ep Resize: aspect-ratio policy requires at least one axis".into(),
                        ));
                    }
                    if axes.iter().any(|&axis| input.shape[axis] == 0) {
                        return Err(EpError::KernelFailed(
                            "cuda_ep Resize: aspect-ratio policy requires non-empty input extents on selected axes"
                                .into(),
                        ));
                    }
                    let (numerator, denominator) = axes
                        .iter()
                        .zip(&requested)
                        .map(|(&axis, &size)| (size, input.shape[axis]))
                        .reduce(|left, right| {
                            let order = (left.0 as u128 * right.1 as u128)
                                .cmp(&(right.0 as u128 * left.1 as u128));
                            if (policy == AspectPolicy::NotLarger && order.is_le())
                                || (policy == AspectPolicy::NotSmaller && order.is_ge())
                            {
                                left
                            } else {
                                right
                            }
                        })
                        .expect("axes is non-empty");
                    let common_scale = numerator as f64 / denominator as f64;
                    for &axis in &axes {
                        expected[axis] =
                            round_aspect_extent(input.shape[axis], numerator, denominator)?;
                        scales[axis] = common_scale;
                    }
                }
            }
        }
        if output_shape != expected {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Resize: output shape {output_shape:?}, expected {expected:?}",
            )));
        }
        let mut roi_starts = vec![0.0_f64; rank];
        let mut roi_ends = vec![1.0_f64; rank];
        let is_tf = self.coordinate_mode == CoordinateMode::TfCropAndResize;
        if is_tf {
            let roi_input = inputs
                .get(1)
                .filter(|t| !t.is_absent() && !t.shape.contains(&0))
                .ok_or_else(|| {
                    EpError::KernelFailed(
                        "cuda_ep Resize: tf_crop_and_resize requires a non-empty roi input".into(),
                    )
                })?;
            let roi_vals = device_f64_values(&self.runtime, roi_input, "roi")?;
            if roi_vals.len() != 2 * axes.len() {
                return Err(EpError::KernelFailed(format!(
                    "cuda_ep Resize: roi length {} does not match 2 * axes.len() ({})",
                    roi_vals.len(),
                    2 * axes.len()
                )));
            }
            for (idx, &axis) in axes.iter().enumerate() {
                roi_starts[axis] = roi_vals[idx];
                roi_ends[axis] = roi_vals[axes.len() + idx];
            }
        }
        if output_shape.contains(&0) {
            return Ok(SeparableSchedule {
                scales,
                roi_starts,
                roi_ends,
                pass_axes: Vec::new(),
                has_outside: false,
                num_bufs: 0,
                buf_bytes: 0,
                meta_bytes: 0,
                total_bytes: 0,
            });
        }
        if input.shape.contains(&0) {
            return Err(not_implemented("Resize with an empty input dimension"));
        }
        let order = separable_axis_order(input.shape, output_shape);
        let has_outside = is_tf
            && axes.iter().any(|&axis| {
                let s = roi_starts[axis];
                let e = roi_ends[axis];
                !s.is_finite() || !e.is_finite() || s < 0.0 || s > 1.0 || e < 0.0 || e > 1.0
            });
        let pass_axes: Vec<usize> = order
            .into_iter()
            .filter(|&axis| {
                axes.contains(&axis)
                    && (input.shape[axis] != output_shape[axis]
                        || (scales[axis] - 1.0).abs() > 0.0
                        || (is_tf && (roi_starts[axis] != 0.0 || roi_ends[axis] != 1.0)))
            })
            .collect();
        let num_bufs = if has_outside {
            pass_axes.len().min(2)
        } else {
            pass_axes.len().saturating_sub(1).min(2)
        };
        let mut cur = input.shape.to_vec();
        let mut max_elems = 0usize;
        for (pass_i, &axis) in pass_axes.iter().enumerate() {
            cur[axis] = output_shape[axis];
            let writes_to_output = pass_i + 1 == pass_axes.len() && !has_outside;
            if !writes_to_output {
                let elems = onnx_runtime_ir::checked_numel(&cur).ok_or_else(|| {
                    EpError::KernelFailed(
                        "cuda_ep Resize: intermediate element count overflows".into(),
                    )
                })?;
                max_elems = max_elems.max(elems);
            }
        }
        let buf_bytes = if num_bufs == 0 {
            0
        } else {
            max_elems.checked_mul(size_of::<f64>()).ok_or_else(|| {
                EpError::KernelFailed("cuda_ep Resize: scratch size overflows".into())
            })?
        };
        let meta_bytes = if has_outside { rank * 32 } else { 0 };
        let total_bytes = buf_bytes
            .checked_mul(num_bufs)
            .and_then(|b| b.checked_add(meta_bytes))
            .ok_or_else(|| {
                EpError::KernelFailed("cuda_ep Resize: total workspace overflows".into())
            })?;
        Ok(SeparableSchedule {
            scales,
            roi_starts,
            roi_ends,
            pass_axes,
            has_outside,
            num_bufs,
            buf_bytes,
            meta_bytes,
            total_bytes,
        })
    }

    fn run_separable(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let input = &inputs[0];
        let output = &mut outputs[0];
        if input.dtype != output.dtype || !input.is_contiguous() || !output.is_contiguous() {
            return Err(not_implemented(
                "Resize requires contiguous input/output with matching dtypes",
            ));
        }
        let dtype = dtype_code(input.dtype)?;
        if matches!(input.dtype, DataType::Float16 | DataType::BFloat16) {
            self.runtime.require_nvrtc_half_headers("Resize")?;
        }
        let schedule = self.plan_separable(inputs, output.shape)?;
        let out_bytes = checked_tensor_bytes("Resize", "output", output.dtype, output.shape)?;
        if output.numel() == 0 {
            return Ok(());
        }
        let rank = input.shape.len();
        if rank == 0 || (schedule.pass_axes.is_empty() && !schedule.has_outside) {
            unsafe {
                self.runtime.dtod(
                    cuptr(input.data_ptr::<u8>() as *const c_void),
                    cuptr(output.data_ptr_mut::<u8>() as *const c_void),
                    out_bytes,
                )?;
            }
            return self.runtime.synchronize();
        }
        let ws_base = if schedule.total_bytes == 0 {
            0u64
        } else {
            let w = workspace
                .filter(|w| w.bytes() >= schedule.total_bytes)
                .ok_or_else(|| {
                    EpError::KernelFailed(format!(
                        "cuda_ep Resize: separable execution needs {} bytes of executor workspace",
                        schedule.total_bytes
                    ))
                })?;
            cuptr(w.ptr().0 as *const c_void)
        };
        let buf0 = ws_base;
        let buf1 = ws_base + schedule.buf_bytes as u64;
        let meta_ptr = ws_base + (schedule.buf_bytes * schedule.num_bufs) as u64;
        let func_1d = self
            .runtime
            .nvrtc_function("resize_sep_v2", SEP_SOURCE, "resize_axis_1d")?;
        let mode_code = match self.mode {
            InterpolationMode::Nearest => 0i32,
            InterpolationMode::Linear => 1,
            InterpolationMode::Cubic => 2,
        };
        let coord_code = self.coordinate_mode.code();
        let nearest_code = match self.nearest_mode {
            NearestMode::RoundPreferFloor => 0i32,
            NearestMode::RoundPreferCeil => 1,
            NearestMode::Floor => 2,
            NearestMode::Ceil => 3,
        };
        let exclude_i = i32::from(self.exclude_outside);
        let antialias_i = i32::from(self.antialias);
        let input_ptr = cuptr(input.data_ptr::<u8>() as *const c_void);
        let output_ptr = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
        let mut cur_shape = input.shape.to_vec();
        let mut src_ptr = input_ptr;
        let mut src_dtype = dtype;
        let mut use_buf0 = true;
        let last_idx = schedule.pass_axes.len() - 1;
        for (pass_i, &axis) in schedule.pass_axes.iter().enumerate() {
            let outer = cur_shape[..axis].iter().product::<usize>() as u64;
            let in_dim = cur_shape[axis] as u64;
            let out_dim = output.shape[axis] as u64;
            let inner = cur_shape[axis + 1..].iter().product::<usize>() as u64;
            let is_last = pass_i == last_idx;
            let (dst_ptr, dst_dtype) = if is_last && !schedule.has_outside {
                (output_ptr, dtype)
            } else if use_buf0 {
                (buf0, 3i32)
            } else {
                (buf1, 3i32)
            };
            let total = outer * out_dim * inner;
            let scale = schedule.scales[axis];
            let r_start = schedule.roi_starts[axis];
            let r_end = schedule.roi_ends[axis];
            let mut builder = self.runtime.stream().launch_builder(&func_1d);
            builder
                .arg(&src_ptr)
                .arg(&dst_ptr)
                .arg(&outer)
                .arg(&in_dim)
                .arg(&out_dim)
                .arg(&inner)
                .arg(&scale)
                .arg(&r_start)
                .arg(&r_end)
                .arg(&src_dtype)
                .arg(&dst_dtype)
                .arg(&mode_code)
                .arg(&coord_code)
                .arg(&nearest_code)
                .arg(&self.cubic_coeff_a)
                .arg(&exclude_i)
                .arg(&antialias_i);
            unsafe {
                builder.launch(LaunchConfig {
                    grid_dim: (
                        total.div_ceil(u64::from(BLOCK)).clamp(1, 65_535) as u32,
                        1,
                        1,
                    ),
                    block_dim: (BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|e| driver_err("launch Resize separable 1D", e))?;
            cur_shape[axis] = output.shape[axis];
            src_ptr = dst_ptr;
            src_dtype = dst_dtype;
            use_buf0 = !use_buf0;
        }
        if schedule.has_outside {
            let mut payload = Vec::with_capacity(schedule.meta_bytes);
            for &d in input.shape {
                payload.extend_from_slice(&(d as u64).to_ne_bytes());
            }
            for &d in output.shape {
                payload.extend_from_slice(&(d as u64).to_ne_bytes());
            }
            for &v in &schedule.roi_starts {
                payload.extend_from_slice(&v.to_ne_bytes());
            }
            for &v in &schedule.roi_ends {
                payload.extend_from_slice(&v.to_ne_bytes());
            }
            unsafe {
                self.runtime.htod(&payload, meta_ptr)?;
            }
            let dims_ptr = meta_ptr;
            let rois_ptr = meta_ptr + (rank * 16) as u64;
            let total = output.numel() as u64;
            let rank_i = rank as i32;
            let func_tf = self.runtime.nvrtc_function(
                "resize_sep_v2",
                SEP_SOURCE,
                "resize_tf_outside_cast",
            )?;
            let mut builder = self.runtime.stream().launch_builder(&func_tf);
            builder
                .arg(&src_ptr)
                .arg(&output_ptr)
                .arg(&dims_ptr)
                .arg(&rois_ptr)
                .arg(&total)
                .arg(&rank_i)
                .arg(&dtype)
                .arg(&self.extrapolation_value);
            unsafe {
                builder.launch(LaunchConfig {
                    grid_dim: (
                        total.div_ceil(u64::from(BLOCK)).clamp(1, 65_535) as u32,
                        1,
                        1,
                    ),
                    block_dim: (BLOCK, 1, 1),
                    shared_mem_bytes: 0,
                })
            }
            .map_err(|e| driver_err("launch Resize tf_crop_and_resize finalize", e))?;
        }
        self.runtime.synchronize()
    }

    fn run_fast_nd(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let metadata: [_; 4] = std::array::from_fn(|index| {
            inputs.get(index).map_or(
                TensorMetadata::new(DataType::Undefined, &[], false),
                |input| TensorMetadata::new(input.dtype, input.shape, !input.is_absent()),
            )
        });
        let plan = resize_metadata(
            self.since_version,
            self.coordinate_mode,
            &metadata[..inputs.len()],
            &[OutputMetadata::from_view(&outputs[0])],
        )?;
        let upload = plan.workspace.bind(workspace)?;
        let input = &inputs[0];
        let output = &mut outputs[0];
        if input.dtype != output.dtype || !input.is_contiguous() || !output.is_contiguous() {
            return Err(not_implemented(
                "Resize requires contiguous input/output with matching dtypes",
            ));
        }
        if input.shape.contains(&0) {
            return Err(not_implemented("Resize with an empty input dimension"));
        }
        let dtype = dtype_code(input.dtype)?;
        if dtype != 0 {
            self.runtime.require_nvrtc_half_headers("Resize")?;
        }
        let rank = input.shape.len();
        if rank > 16 {
            return Err(not_implemented("Resize rank greater than 16"));
        }
        let axes = normalize_axes(self.axes.as_deref(), rank)?;
        let (scales_input, sizes_input) = match plan.control {
            ResizeControl::Scales(slot) => (Some(&inputs[slot]), None),
            ResizeControl::Sizes(slot) => (None, Some(&inputs[slot])),
        };
        let mut scales = vec![1.0_f64; rank];
        let mut expected = input.shape.to_vec();
        if let Some(scales_input) = scales_input {
            let values = device_f32(&self.runtime, scales_input, "scales")?;
            if values.len() != axes.len() {
                return Err(EpError::KernelFailed(
                    "cuda_ep Resize: scales length must match resize axes".into(),
                ));
            }
            for (&axis, &scale) in axes.iter().zip(&values) {
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(EpError::KernelFailed(
                        "cuda_ep Resize: scales must be positive and finite".into(),
                    ));
                }
                scales[axis] = f64::from(scale);
                expected[axis] = scaled_extent(axis, input.shape[axis], scales[axis])?;
            }
        } else if let Some(sizes_input) = sizes_input {
            let values = device_i64(&self.runtime, sizes_input, "sizes")?;
            if values.len() != axes.len() {
                return Err(EpError::KernelFailed(
                    "cuda_ep Resize: sizes length must match resize axes".into(),
                ));
            }
            for (&axis, &size) in axes.iter().zip(&values) {
                let size = usize::try_from(size)
                    .ok()
                    .filter(|&value| value > 0)
                    .ok_or_else(|| {
                        EpError::KernelFailed(
                            "cuda_ep Resize: sizes must be positive and addressable".into(),
                        )
                    })?;
                expected[axis] = size;
                scales[axis] = size as f64 / input.shape[axis] as f64;
            }
        }
        if output.shape != expected {
            return Err(EpError::KernelFailed(format!(
                "cuda_ep Resize: output shape {:?}, expected {expected:?}",
                output.shape
            )));
        }
        checked_tensor_bytes("Resize", "output", output.dtype, output.shape)?;
        if output.numel() == 0 {
            return Ok(());
        }
        let symmetric = plan.symmetric;
        if symmetric {
            // Sizes specify the exact extent, so only scales can truncate it.
            // Append one offset per axis to the combined descriptor payload.
            scales.reserve(rank);
            for axis in 0..rank {
                let input_width = input.shape[axis] as f64;
                let adjustment = output.shape[axis] as f64 / (input_width * scales[axis]);
                scales.push(input_width * 0.5 * (1.0 - adjustment));
            }
        }
        let input_strides = checked_metadata_strides("Resize", "input", input.shape)?;
        let output_strides = checked_metadata_strides("Resize", "output", output.shape)?;
        let integer_metadata = input
            .shape
            .iter()
            .chain(output.shape)
            .map(|&value| value as u64)
            .chain(input_strides.into_iter().map(|value| value as u64))
            .chain(output_strides.into_iter().map(|value| value as u64))
            .collect::<Vec<_>>();
        let mut payload = Vec::with_capacity(plan.integer_bytes + scales.len() * 8);
        for value in integer_metadata {
            payload.extend_from_slice(&value.to_ne_bytes());
        }
        for value in scales {
            payload.extend_from_slice(&value.to_ne_bytes());
        }
        let entry = if symmetric {
            "resize_nd_symmetric"
        } else {
            "resize_nd"
        };
        let function = self
            .runtime
            .nvrtc_function("resize_common_v2", SOURCE, entry)?;
        let integer_pointer = upload.upload_bytes(&self.runtime, &payload)?;
        let scale_pointer = integer_pointer + plan.integer_bytes as u64;
        let input_pointer = cuptr(input.data_ptr::<u8>() as *const c_void);
        let output_pointer = cuptr(output.data_ptr_mut::<u8>() as *const c_void);
        let output_elements = output.numel() as u64;
        let rank = rank as i32;
        let interpolation_mode = match self.mode {
            InterpolationMode::Nearest => 0i32,
            InterpolationMode::Linear => 1,
            InterpolationMode::Cubic => unreachable!("Cubic uses separable path"),
        };
        let coordinate_mode = match self.coordinate_mode {
            CoordinateMode::HalfPixel | CoordinateMode::HalfPixelSymmetric => 0i32,
            CoordinateMode::AlignCorners => 1,
            CoordinateMode::Asymmetric => 2,
            CoordinateMode::PytorchHalfPixel | CoordinateMode::TfCropAndResize => {
                unreachable!("mode uses separable path")
            }
        };
        let nearest_mode = match self.nearest_mode {
            NearestMode::RoundPreferFloor => 0i32,
            NearestMode::RoundPreferCeil => 1,
            NearestMode::Floor => 2,
            NearestMode::Ceil => 3,
        };
        let mut builder = self.runtime.stream().launch_builder(&function);
        builder
            .arg(&input_pointer)
            .arg(&output_pointer)
            .arg(&integer_pointer)
            .arg(&scale_pointer)
            .arg(&output_elements)
            .arg(&rank)
            .arg(&dtype)
            .arg(&interpolation_mode)
            .arg(&coordinate_mode)
            .arg(&nearest_mode);
        let launch = unsafe {
            builder.launch(LaunchConfig {
                grid_dim: (
                    output_elements.div_ceil(BLOCK as u64).clamp(1, 65_535) as u32,
                    1,
                    1,
                ),
                block_dim: (BLOCK, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(|error| driver_err("launch Resize", error));
        launch.and_then(|_| self.runtime.synchronize())
    }
}

fn normalize_axes(raw: Option<&[i64]>, rank: usize) -> Result<Vec<usize>> {
    let Some(raw) = raw.filter(|values| !values.is_empty()) else {
        return Ok((0..rank).collect());
    };
    let mut axes = Vec::with_capacity(raw.len());
    for &raw_axis in raw {
        let axis = if raw_axis < 0 {
            raw_axis + rank as i64
        } else {
            raw_axis
        };
        if axis < 0 || axis as usize >= rank || axes.contains(&(axis as usize)) {
            return Err(EpError::KernelFailed(
                "cuda_ep Resize: axes must be unique and in range".into(),
            ));
        }
        axes.push(axis as usize);
    }
    Ok(axes)
}

impl Kernel for ResizeKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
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
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let Some(input0) = inputs.first().filter(|i| i.present) else {
            return Ok(WorkspacePreparation::Deferred);
        };
        if self.use_fast_nd_path(input0.dtype) {
            return Ok(WorkspacePreparation::Ready(
                resize_metadata(self.since_version, self.coordinate_mode, inputs, outputs)?
                    .workspace
                    .requirement(),
            ));
        }
        if let Some(OutputMetadata::Tensor {
            shape: out_shape, ..
        }) = outputs.first()
            && out_shape.contains(&0)
        {
            return Ok(WorkspacePreparation::Ready(WorkspaceRequirement::NONE));
        }
        Ok(WorkspacePreparation::Deferred)
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        output_metadata: &[OutputMetadata<'_>],
        cached: Option<WorkspacePreparation>,
    ) -> Result<onnx_runtime_ep_api::WorkspaceExecutionPreparation> {
        if let Some(WorkspacePreparation::Ready(req)) = cached {
            return Ok(onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready(
                req,
            ));
        }
        let Some(input0) = inputs.first() else {
            return Ok(onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready(
                WorkspaceRequirement::NONE,
            ));
        };
        let Some(output0) = outputs.first() else {
            return Ok(onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready(
                WorkspaceRequirement::NONE,
            ));
        };
        if self.use_fast_nd_path(input0.dtype) {
            return Ok(onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready(
                resize_metadata(
                    self.since_version,
                    self.coordinate_mode,
                    metadata,
                    output_metadata,
                )?
                .workspace
                .requirement(),
            ));
        }
        let schedule = self.plan_separable(inputs, output0.shape)?;
        if schedule.total_bytes == 0 {
            return Ok(onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready(
                WorkspaceRequirement::NONE,
            ));
        }
        Ok(onnx_runtime_ep_api::WorkspaceExecutionPreparation::Ready(
            WorkspaceRequirement {
                capacity: CapacityRange::exact(schedule.total_bytes as u64),
                alignment: 8,
                lifetime: WorkspaceLifetime::StepScoped,
            },
        ))
    }
    fn capture_support(&self) -> onnx_runtime_ep_api::CaptureSupport {
        onnx_runtime_ep_api::CaptureSupport::unsupported(
            "Resize reads device scales/sizes and uploads borrowed metadata eagerly",
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{NodeId, ValueId};

    #[test]
    fn selected_control_source_drives_one_exact_integer_double_composite() {
        let mut inputs = [
            TensorMetadata::new(DataType::Float32, &[2, 2], true),
            TensorMetadata::new(DataType::Float32, &[0], true),
            TensorMetadata::new(DataType::Float32, &[2], true),
            TensorMetadata::new(DataType::Int64, &[0], true),
        ];
        let outputs = [OutputMetadata::Unresolved {
            dtype: DataType::Float32,
        }];
        let scales =
            resize_metadata(11, CoordinateMode::HalfPixelSymmetric, &inputs, &outputs).unwrap();
        assert_eq!(scales.control, ResizeControl::Scales(2));
        assert!(scales.symmetric);
        assert_eq!(scales.integer_bytes, 64);
        assert_eq!(scales.workspace.requirement().capacity.minimum(), 96);
        inputs[2].shape = &[0];
        inputs[3].shape = &[2];
        let sizes =
            resize_metadata(11, CoordinateMode::HalfPixelSymmetric, &inputs, &outputs).unwrap();
        assert_eq!(sizes.control, ResizeControl::Sizes(3));
        assert!(!sizes.symmetric);
        assert_eq!(sizes.workspace.requirement().capacity.minimum(), 80);
        inputs[2].shape = &[2];
        assert!(select_control(11, &inputs).is_err());
    }
    #[test]
    fn resize_zero_rank_preserves_versioned_control_rules_and_known_empty_output() {
        let scalar = [
            TensorMetadata::new(DataType::Float32, &[], true),
            TensorMetadata::new(DataType::Float32, &[0], true),
        ];
        let plan = resize_metadata(
            10,
            CoordinateMode::Asymmetric,
            &scalar,
            &[OutputMetadata::tensor(DataType::Float32, &[])],
        )
        .unwrap();
        assert_eq!(
            plan.workspace.requirement(),
            onnx_runtime_ep_api::WorkspaceRequirement::NONE
        );
        assert!(select_control(11, &scalar).is_err());
        let rank17 = [1; 17];
        let invalid = [
            TensorMetadata::new(DataType::Float32, &rank17, true),
            scalar[1],
        ];
        assert!(
            resize_metadata(
                10,
                CoordinateMode::Asymmetric,
                &invalid,
                &[OutputMetadata::Unresolved {
                    dtype: DataType::Float32
                }]
            )
            .is_err()
        );
        let data = [
            TensorMetadata::new(DataType::Float32, &[2, 2], true),
            TensorMetadata::new(DataType::Float32, &[2], true),
        ];
        assert_eq!(
            resize_metadata(
                10,
                CoordinateMode::Asymmetric,
                &data,
                &[OutputMetadata::tensor(DataType::Float32, &[0, 0])]
            )
            .unwrap()
            .workspace
            .requirement(),
            onnx_runtime_ep_api::WorkspaceRequirement::NONE
        );
    }
    #[test]
    fn scaled_extents_reject_nonfinite_or_unaddressable_values_before_casting() {
        assert_eq!(scaled_extent(0, 2, 1.6).unwrap(), 3);
        assert_eq!(scaled_extent(0, 2, 0.1).unwrap(), 0);
        for scale in [f64::NAN, f64::INFINITY, 0.0, -1.0, 1e300] {
            assert!(
                scaled_extent(3, 2, scale)
                    .unwrap_err()
                    .to_string()
                    .contains("axis 3")
            );
        }
        assert!(scaled_extent(0, isize::MAX as usize, 2.0).is_err());
    }

    fn resize_node(name: &str, attribute: Attribute) -> Node {
        let mut node = Node::new(
            NodeId(0),
            "Resize",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2)],
        );
        node.attributes.insert(name.into(), attribute);
        node
    }

    #[test]
    fn claim_admits_opset29_modes_and_rejects_invalid_modes_fail_closed() {
        for (name, attribute) in [
            ("mode", Attribute::String(b"cubic".to_vec())),
            (
                "coordinate_transformation_mode",
                Attribute::String(b"tf_crop_and_resize".to_vec()),
            ),
            (
                "coordinate_transformation_mode",
                Attribute::String(b"pytorch_half_pixel".to_vec()),
            ),
            ("antialias", Attribute::Int(1)),
            ("exclude_outside", Attribute::Int(1)),
            (
                "keep_aspect_ratio_policy",
                Attribute::String(b"not_larger".to_vec()),
            ),
            (
                "keep_aspect_ratio_policy",
                Attribute::String(b"not_smaller".to_vec()),
            ),
        ] {
            assert_eq!(
                crate::kernels::standard_claims::unsupported_reason(
                    &resize_node(name, attribute),
                    &[],
                    &[DataType::Float64, DataType::Float32],
                ),
                None,
                "valid opset <= 29 Resize attribute {name} must be admitted"
            );
        }
        for (name, attribute, expected) in [
            (
                "mode",
                Attribute::String(b"spline".to_vec()),
                "mode \"spline\" unsupported",
            ),
            (
                "coordinate_transformation_mode",
                Attribute::String(b"unknown_coord".to_vec()),
                "coordinate_transformation_mode \"unknown_coord\" unsupported",
            ),
            ("antialias", Attribute::Int(2), "must be 0 or 1"),
            ("exclude_outside", Attribute::Int(2), "must be 0 or 1"),
            (
                "keep_aspect_ratio_policy",
                Attribute::String(b"unknown_policy".to_vec()),
                "keep_aspect_ratio_policy \"unknown_policy\" unsupported",
            ),
        ] {
            let reason = crate::kernels::standard_claims::unsupported_reason(
                &resize_node(name, attribute),
                &[],
                &[DataType::Float32, DataType::Float32],
            )
            .expect("invalid Resize mode must be rejected");
            assert!(reason.contains(expected), "{reason}");
        }
    }
}
