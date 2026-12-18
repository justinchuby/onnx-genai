//! Inference BatchNormalization with one whole-call storage snapshot.

use super::{norm_ops::NormAcc, typed_workspace::TypedWorkspace};
use crate::{
    dispatch_float,
    dtype::{
        NumericElem, to_dense_into, validate_f32_widen_input, validate_host_output,
        write_dense,
    },
};
use nxrt_ep_ops::arithmetic::ComputeDomain;
use nxrt_ep_api::{
    EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    WorkspacePreparation, WorkspaceView,
};
use nxrt_ir::Node;

const OP: &str = "BatchNormalization";
const INPUTS: [&str; 5] = ["X", "scale", "B", "input_mean", "input_var"];
/// Minimum total elements before fanning out channel planes across workers.
const MIN_PARALLEL_ELEMENTS: usize = 64 * 1024;
/// Minimum elements per parallel task to amortize dispatch overhead.
const MIN_TASK_ELEMENTS: usize = 16 * 1024;
fn fail(why: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{OP}: {why}"))
}

pub struct BatchNormalizationFactory;
impl KernelFactory for BatchNormalizationFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let training = node
            .attr("training_mode")
            .and_then(|a| a.as_int())
            .unwrap_or(0);
        if training != 0 {
            return Err(fail(format!(
                "training_mode={training} is unsupported by the inference-only CPU EP; set training_mode=0 or select an EP supporting training"
            )));
        }
        Ok(Box::new(BatchNormalization {
            epsilon: node
                .attr("epsilon")
                .and_then(|a| a.as_float())
                .unwrap_or(1e-5),
        }))
    }
}
struct BatchNormalization {
    epsilon: f32,
}
struct Geometry {
    count: usize,
    channels: usize,
    spatial: usize,
}
impl Geometry {
    fn new(inputs: &[TensorMetadata<'_>], outputs: &[OutputMetadata<'_>]) -> Result<Self> {
        let [x, scale, bias, mean, variance] = inputs else {
            return Err(fail(format!(
                "expected exactly 5 present inputs {INPUTS:?}, got {}; bind all five inputs",
                inputs.len()
            )));
        };
        if !x.present || !super::FLOAT_DTYPES.contains(&x.dtype) {
            return Err(fail(format!(
                "X must be a present floating tensor, got present={} dtype {:?}; bind supported floating X",
                x.present, x.dtype
            )));
        }
        if x.shape.len() < 2 {
            return Err(fail(format!(
                "X shape {:?} must have rank at least 2 (N,C,...); provide batch and channel axes",
                x.shape
            )));
        }
        let channels = x.shape[1];
        let product = |dims: &[usize]| {
            dims.iter()
                .rev()
                .try_fold(1usize, |n, &d| n.checked_mul(d))
                .ok_or_else(|| {
                    fail(format!(
                        "X shape {:?} overflows dense indexing; reduce dimensions",
                        x.shape
                    ))
                })
        };
        let count = product(x.shape)?;
        let spatial = product(&x.shape[2..])?;
        if channels == 0 || spatial == 0 {
            return Err(fail(format!(
                "X shape {:?} has empty channel or spatial dimensions; provide nonempty C and spatial axes (empty N is supported)",
                x.shape
            )));
        }
        for (name, parameter) in INPUTS[1..].iter().zip([scale, bias, mean, variance]) {
            if !parameter.present || parameter.dtype != x.dtype || parameter.shape != [channels] {
                return Err(fail(format!(
                    "{name} must be present with X dtype {:?} and shape [{channels}], got present={} dtype {:?} shape {:?}; bind a matching channel vector",
                    x.dtype, parameter.present, parameter.dtype, parameter.shape
                )));
            }
        }
        let [y] = outputs else {
            return Err(fail(format!(
                "inference mode produces exactly 1 output, got {}; bind only Y",
                outputs.len()
            )));
        };
        match y {
            OutputMetadata::Tensor { dtype, shape }
                if *dtype == x.dtype && shape.as_ref() == x.shape => {}
            OutputMetadata::Unresolved { dtype } if *dtype == x.dtype => {}
            _ => {
                return Err(fail(format!(
                    "Y {y:?} must match X dtype {:?} and complete shape {:?}; bind a matching output",
                    x.dtype, x.shape
                )));
            }
        }
        // Even empty N retains real channel parameters; validate their capacity.
        dispatch_float!(x.dtype, OP, T => {
            std::alloc::Layout::array::<T>(channels).map_err(|_| fail(format!("channel count {channels} exceeds {:?} storage capacity; reduce C", x.dtype)))?;
            Ok(())
        })?;
        Ok(Self {
            count,
            channels,
            spatial,
        })
    }
    fn workspace<T: NumericElem + Default>(&self) -> Result<TypedWorkspace<T, 1>> {
        TypedWorkspace::new(OP, [("X/Y snapshot", self.count)])
    }
}

// Prove all offset arithmetic used by the existing scalar gather/scatter fits
// the host pointer domain, including negative strides and packed byte origins.
// Allocation bounds remain the owning EP's responsibility, as for TensorView.
fn addresses(
    name: &str,
    base: usize,
    byte_offset: usize,
    shape: &[usize],
    strides: &[i64],
    width: usize,
) -> Result<()> {
    let error = || {
        fail(format!(
            "{name} shape {shape:?}, strides {strides:?}, byte_offset {byte_offset} has an unaddressable storage range; bind valid Host backing with representable strides and offsets"
        ))
    };
    let origin = base.checked_add(byte_offset).ok_or_else(error)?;
    if shape.contains(&0) {
        return Ok(());
    }
    let (mut low, mut high) = (0i128, 0i128);
    for (&dim, &stride) in shape.iter().zip(strides) {
        let extent = ((dim - 1) as i128)
            .checked_mul(i128::from(stride))
            .ok_or_else(error)?;
        if extent < 0 {
            low = low.checked_add(extent).ok_or_else(error)?;
        } else {
            high = high.checked_add(extent).ok_or_else(error)?;
        }
    }
    let span = high
        .checked_sub(low)
        .and_then(|v| v.checked_add(1))
        .and_then(|v| v.checked_mul(width as i128))
        .ok_or_else(error)?;
    if span > isize::MAX as i128 {
        return Err(error());
    }
    let first = low
        .checked_mul(width as i128)
        .and_then(|v| isize::try_from(v).ok())
        .ok_or_else(error)?;
    let end = high
        .checked_add(1)
        .and_then(|v| v.checked_mul(width as i128))
        .and_then(|v| isize::try_from(v).ok())
        .ok_or_else(error)?;
    origin.checked_add_signed(first).ok_or_else(error)?;
    origin.checked_add_signed(end).ok_or_else(error)?;
    Ok(())
}

/// Validated, read-only rank-one parameter. No parameter tensor is copied;
/// real X/Y stay untouched until all parameter reads and computations finish.
#[derive(Clone, Copy)]
struct ChannelReader<T> {
    origin: crate::strided::SyncConstPtr<T>,
    stride: isize,
    count: usize,
}
impl<T: NumericElem> ChannelReader<T> {
    fn new(name: &str, view: &TensorView, channels: usize) -> Result<Self> {
        validate_f32_widen_input(OP, view).map_err(|e| {
            fail(format!(
                "invalid {name}: {e}; bind a valid Host channel vector"
            ))
        })?;
        if view.dtype != T::DTYPE || view.shape != [channels] {
            return Err(fail(format!(
                "{name} must be {:?} shape [{channels}], got {:?} {:?}; bind the matching channel vector",
                T::DTYPE,
                view.dtype,
                view.shape
            )));
        }
        addresses(
            name,
            view.data.0 as usize,
            view.byte_offset,
            view.shape,
            view.strides,
            size_of::<T>(),
        )?;
        let stride = if channels == 1 {
            0
        } else {
            isize::try_from(view.strides[0]).map_err(|_| {
                fail(format!(
                    "{name} stride {} is not host-addressable; materialize a valid channel vector",
                    view.strides[0]
                ))
            })?
        };
        Ok(Self {
            origin: crate::strided::SyncConstPtr(view.data_ptr::<T>()),
            stride,
            count: channels,
        })
    }
    #[inline]
    fn get(&self, channel: usize) -> T::Acc {
        debug_assert!(channel < self.count);
        // SAFETY: construction proves Host access, dtype, complete rank-one
        // geometry and all offset/address arithmetic; callers index within C.
        // EP owns backing bounds/lifetime; arbitrary byte alignment is allowed.
        unsafe {
            self.origin
                .as_ptr()
                .offset(channel as isize * self.stride)
                .read_unaligned()
        }
        .to_acc()
    }
}

#[cold]
fn fill_nan_plane_f32(slice: &mut [f32], mean: f32, std_dev: f32, scale: f32, bias: f32) {
    let param_nan = [mean, std_dev, scale, bias]
        .into_iter()
        .find(|v| v.is_nan())
        .map(|v| f32::from_bits(v.to_bits() | 0x0040_0000))
        .unwrap_or(f32::NAN);
    for value in slice {
        *value = if value.is_nan() {
            f32::from_bits(value.to_bits() | 0x0040_0000)
        } else {
            param_nan
        };
    }
}

#[cold]
fn fill_nan_plane_f64(slice: &mut [f64], mean: f64, std_dev: f64, scale: f64, bias: f64) {
    let param_nan = [mean, std_dev, scale, bias]
        .into_iter()
        .find(|v| v.is_nan())
        .map(|v| f64::from_bits(v.to_bits() | 0x0008_0000_0000_0000))
        .unwrap_or(f64::NAN);
    for value in slice {
        *value = if value.is_nan() {
            f64::from_bits(value.to_bits() | 0x0008_0000_0000_0000)
        } else {
            param_nan
        };
    }
}

#[inline]
fn batch_norm_f32_plane(slice: &mut [f32], mean: f32, std_dev: f32, scale: f32, bias: f32) {
    if mean.is_nan() || std_dev.is_nan() || scale.is_nan() || bias.is_nan() {
        fill_nan_plane_f32(slice, mean, std_dev, scale, bias);
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if slice.len() >= 8 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime AVX2 detection verified; all accesses stay within `slice`.
        unsafe {
            batch_norm_f32_avx2(slice, mean, std_dev, scale, bias);
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if slice.len() >= 4 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: runtime NEON detection verified; all accesses stay within `slice`.
        unsafe {
            batch_norm_f32_neon(slice, mean, std_dev, scale, bias);
        }
        return;
    }
    for value in slice {
        *value = ((*value - mean) / std_dev) * scale + bias;
    }
}

#[inline]
fn batch_norm_f64_plane(slice: &mut [f64], mean: f64, std_dev: f64, scale: f64, bias: f64) {
    if mean.is_nan() || std_dev.is_nan() || scale.is_nan() || bias.is_nan() {
        fill_nan_plane_f64(slice, mean, std_dev, scale, bias);
        return;
    }
    #[cfg(all(target_arch = "x86_64", not(miri)))]
    if slice.len() >= 4 && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: runtime AVX2 detection verified; all accesses stay within `slice`.
        unsafe {
            batch_norm_f64_avx2(slice, mean, std_dev, scale, bias);
        }
        return;
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    if slice.len() >= 2 && std::arch::is_aarch64_feature_detected!("neon") {
        // SAFETY: runtime NEON detection verified; all accesses stay within `slice`.
        unsafe {
            batch_norm_f64_neon(slice, mean, std_dev, scale, bias);
        }
        return;
    }
    for value in slice {
        *value = ((*value - mean) / std_dev) * scale + bias;
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn batch_norm_f32_avx2(slice: &mut [f32], mean: f32, std_dev: f32, scale: f32, bias: f32) {
    use std::arch::x86_64::*;

    let len = slice.len();
    let ptr = slice.as_mut_ptr();
    let vmean = _mm256_set1_ps(mean);
    let vstd = _mm256_set1_ps(std_dev);
    let vscale = _mm256_set1_ps(scale);
    let vbias = _mm256_set1_ps(bias);
    let mut i = 0usize;
    // Separate sub -> div -> mul -> add (no FMA, no reciprocal approx) preserves
    // 0-ULP bit identity with the scalar reference.
    unsafe {
        while i + 32 <= len {
            let x0 = _mm256_loadu_ps(ptr.add(i));
            let x1 = _mm256_loadu_ps(ptr.add(i + 8));
            let x2 = _mm256_loadu_ps(ptr.add(i + 16));
            let x3 = _mm256_loadu_ps(ptr.add(i + 24));
            let y0 = _mm256_add_ps(
                _mm256_mul_ps(_mm256_div_ps(_mm256_sub_ps(x0, vmean), vstd), vscale),
                vbias,
            );
            let y1 = _mm256_add_ps(
                _mm256_mul_ps(_mm256_div_ps(_mm256_sub_ps(x1, vmean), vstd), vscale),
                vbias,
            );
            let y2 = _mm256_add_ps(
                _mm256_mul_ps(_mm256_div_ps(_mm256_sub_ps(x2, vmean), vstd), vscale),
                vbias,
            );
            let y3 = _mm256_add_ps(
                _mm256_mul_ps(_mm256_div_ps(_mm256_sub_ps(x3, vmean), vstd), vscale),
                vbias,
            );
            _mm256_storeu_ps(ptr.add(i), y0);
            _mm256_storeu_ps(ptr.add(i + 8), y1);
            _mm256_storeu_ps(ptr.add(i + 16), y2);
            _mm256_storeu_ps(ptr.add(i + 24), y3);
            i += 32;
        }
        while i + 8 <= len {
            let x = _mm256_loadu_ps(ptr.add(i));
            let y = _mm256_add_ps(
                _mm256_mul_ps(_mm256_div_ps(_mm256_sub_ps(x, vmean), vstd), vscale),
                vbias,
            );
            _mm256_storeu_ps(ptr.add(i), y);
            i += 8;
        }
    }
    for value in &mut slice[i..] {
        *value = ((*value - mean) / std_dev) * scale + bias;
    }
}

#[cfg(all(target_arch = "x86_64", not(miri)))]
#[target_feature(enable = "avx2")]
unsafe fn batch_norm_f64_avx2(slice: &mut [f64], mean: f64, std_dev: f64, scale: f64, bias: f64) {
    use std::arch::x86_64::*;

    let len = slice.len();
    let ptr = slice.as_mut_ptr();
    let vmean = _mm256_set1_pd(mean);
    let vstd = _mm256_set1_pd(std_dev);
    let vscale = _mm256_set1_pd(scale);
    let vbias = _mm256_set1_pd(bias);
    let mut i = 0usize;
    unsafe {
        while i + 16 <= len {
            let x0 = _mm256_loadu_pd(ptr.add(i));
            let x1 = _mm256_loadu_pd(ptr.add(i + 4));
            let x2 = _mm256_loadu_pd(ptr.add(i + 8));
            let x3 = _mm256_loadu_pd(ptr.add(i + 12));
            let y0 = _mm256_add_pd(
                _mm256_mul_pd(_mm256_div_pd(_mm256_sub_pd(x0, vmean), vstd), vscale),
                vbias,
            );
            let y1 = _mm256_add_pd(
                _mm256_mul_pd(_mm256_div_pd(_mm256_sub_pd(x1, vmean), vstd), vscale),
                vbias,
            );
            let y2 = _mm256_add_pd(
                _mm256_mul_pd(_mm256_div_pd(_mm256_sub_pd(x2, vmean), vstd), vscale),
                vbias,
            );
            let y3 = _mm256_add_pd(
                _mm256_mul_pd(_mm256_div_pd(_mm256_sub_pd(x3, vmean), vstd), vscale),
                vbias,
            );
            _mm256_storeu_pd(ptr.add(i), y0);
            _mm256_storeu_pd(ptr.add(i + 4), y1);
            _mm256_storeu_pd(ptr.add(i + 8), y2);
            _mm256_storeu_pd(ptr.add(i + 12), y3);
            i += 16;
        }
        while i + 4 <= len {
            let x = _mm256_loadu_pd(ptr.add(i));
            let y = _mm256_add_pd(
                _mm256_mul_pd(_mm256_div_pd(_mm256_sub_pd(x, vmean), vstd), vscale),
                vbias,
            );
            _mm256_storeu_pd(ptr.add(i), y);
            i += 4;
        }
    }
    for value in &mut slice[i..] {
        *value = ((*value - mean) / std_dev) * scale + bias;
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon")]
unsafe fn batch_norm_f32_neon(slice: &mut [f32], mean: f32, std_dev: f32, scale: f32, bias: f32) {
    use std::arch::aarch64::*;

    let len = slice.len();
    let ptr = slice.as_mut_ptr();
    let vmean = vdupq_n_f32(mean);
    let vstd = vdupq_n_f32(std_dev);
    let vscale = vdupq_n_f32(scale);
    let vbias = vdupq_n_f32(bias);
    let mut i = 0usize;
    // Separate sub -> div -> mul -> add preserves 0-ULP bit identity with scalar.
    unsafe {
        while i + 16 <= len {
            let x0 = vld1q_f32(ptr.add(i));
            let x1 = vld1q_f32(ptr.add(i + 4));
            let x2 = vld1q_f32(ptr.add(i + 8));
            let x3 = vld1q_f32(ptr.add(i + 12));
            let y0 = vaddq_f32(
                vmulq_f32(vdivq_f32(vsubq_f32(x0, vmean), vstd), vscale),
                vbias,
            );
            let y1 = vaddq_f32(
                vmulq_f32(vdivq_f32(vsubq_f32(x1, vmean), vstd), vscale),
                vbias,
            );
            let y2 = vaddq_f32(
                vmulq_f32(vdivq_f32(vsubq_f32(x2, vmean), vstd), vscale),
                vbias,
            );
            let y3 = vaddq_f32(
                vmulq_f32(vdivq_f32(vsubq_f32(x3, vmean), vstd), vscale),
                vbias,
            );
            vst1q_f32(ptr.add(i), y0);
            vst1q_f32(ptr.add(i + 4), y1);
            vst1q_f32(ptr.add(i + 8), y2);
            vst1q_f32(ptr.add(i + 12), y3);
            i += 16;
        }
        while i + 4 <= len {
            let x = vld1q_f32(ptr.add(i));
            let y = vaddq_f32(
                vmulq_f32(vdivq_f32(vsubq_f32(x, vmean), vstd), vscale),
                vbias,
            );
            vst1q_f32(ptr.add(i), y);
            i += 4;
        }
    }
    for value in &mut slice[i..] {
        *value = ((*value - mean) / std_dev) * scale + bias;
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
#[target_feature(enable = "neon")]
unsafe fn batch_norm_f64_neon(slice: &mut [f64], mean: f64, std_dev: f64, scale: f64, bias: f64) {
    use std::arch::aarch64::*;

    let len = slice.len();
    let ptr = slice.as_mut_ptr();
    let vmean = vdupq_n_f64(mean);
    let vstd = vdupq_n_f64(std_dev);
    let vscale = vdupq_n_f64(scale);
    let vbias = vdupq_n_f64(bias);
    let mut i = 0usize;
    unsafe {
        while i + 8 <= len {
            let x0 = vld1q_f64(ptr.add(i));
            let x1 = vld1q_f64(ptr.add(i + 2));
            let x2 = vld1q_f64(ptr.add(i + 4));
            let x3 = vld1q_f64(ptr.add(i + 6));
            let y0 = vaddq_f64(
                vmulq_f64(vdivq_f64(vsubq_f64(x0, vmean), vstd), vscale),
                vbias,
            );
            let y1 = vaddq_f64(
                vmulq_f64(vdivq_f64(vsubq_f64(x1, vmean), vstd), vscale),
                vbias,
            );
            let y2 = vaddq_f64(
                vmulq_f64(vdivq_f64(vsubq_f64(x2, vmean), vstd), vscale),
                vbias,
            );
            let y3 = vaddq_f64(
                vmulq_f64(vdivq_f64(vsubq_f64(x3, vmean), vstd), vscale),
                vbias,
            );
            vst1q_f64(ptr.add(i), y0);
            vst1q_f64(ptr.add(i + 2), y1);
            vst1q_f64(ptr.add(i + 4), y2);
            vst1q_f64(ptr.add(i + 6), y3);
            i += 8;
        }
        while i + 2 <= len {
            let x = vld1q_f64(ptr.add(i));
            let y = vaddq_f64(
                vmulq_f64(vdivq_f64(vsubq_f64(x, vmean), vstd), vscale),
                vbias,
            );
            vst1q_f64(ptr.add(i), y);
            i += 2;
        }
    }
    for value in &mut slice[i..] {
        *value = ((*value - mean) / std_dev) * scale + bias;
    }
}

/// L1-resident staging buffer size for 16-bit (`f16` / `bf16`) SIMD normalization.
const HALF_STAGE_CHUNK: usize = 256;

trait BatchNormElem: NumericElem + Send
where
    Self::Acc: Sync,
{
    fn normalize_plane(
        slice: &mut [Self],
        mean: Self::Acc,
        std_dev: Self::Acc,
        scale: Self::Acc,
        bias: Self::Acc,
        standard_fp_mode: bool,
    );
}

impl BatchNormElem for f32 {
    #[inline]
    fn normalize_plane(
        slice: &mut [Self],
        mean: f32,
        std_dev: f32,
        scale: f32,
        bias: f32,
        _standard_fp_mode: bool,
    ) {
        batch_norm_f32_plane(slice, mean, std_dev, scale, bias);
    }
}

impl BatchNormElem for f64 {
    #[inline]
    fn normalize_plane(
        slice: &mut [Self],
        mean: f64,
        std_dev: f64,
        scale: f64,
        bias: f64,
        _standard_fp_mode: bool,
    ) {
        batch_norm_f64_plane(slice, mean, std_dev, scale, bias);
    }
}

impl BatchNormElem for half::f16 {
    #[inline]
    fn normalize_plane(
        slice: &mut [Self],
        mean: f32,
        std_dev: f32,
        scale: f32,
        bias: f32,
        standard_fp_mode: bool,
    ) {
        use half::slice::HalfFloatSliceExt;

        if !standard_fp_mode {
            for value in slice {
                *value = half::f16::from_f32(((value.to_f32() - mean) / std_dev) * scale + bias);
            }
            return;
        }
        let mut buf = [0.0f32; HALF_STAGE_CHUNK];
        for chunk in slice.chunks_mut(HALF_STAGE_CHUNK) {
            let n = chunk.len();
            let bits = chunk.reinterpret_cast_mut();
            crate::dtype::widen_f16_slice_into(bits, &mut buf[..n]);
            batch_norm_f32_plane(&mut buf[..n], mean, std_dev, scale, bias);
            crate::dtype::narrow_f16_slice_into(&buf[..n], bits);
        }
    }
}

impl BatchNormElem for half::bf16 {
    #[inline]
    fn normalize_plane(
        slice: &mut [Self],
        mean: f32,
        std_dev: f32,
        scale: f32,
        bias: f32,
        standard_fp_mode: bool,
    ) {
        use half::slice::HalfFloatSliceExt;

        if !standard_fp_mode {
            for value in slice {
                *value = half::bf16::from_f32(((value.to_f32() - mean) / std_dev) * scale + bias);
            }
            return;
        }
        let mut buf = [0.0f32; HALF_STAGE_CHUNK];
        for chunk in slice.chunks_mut(HALF_STAGE_CHUNK) {
            let n = chunk.len();
            let bits = chunk.reinterpret_cast_mut();
            crate::dtype::widen_bf16_slice_quieting_into(bits, &mut buf[..n]);
            batch_norm_f32_plane(&mut buf[..n], mean, std_dev, scale, bias);
            crate::dtype::narrow_bf16_slice_into(&buf[..n], bits);
        }
    }
}

impl BatchNormalization {
    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let metadata = inputs
            .iter()
            .map(|x| TensorMetadata::new(x.dtype, x.shape, !x.is_absent()))
            .collect::<smallvec::SmallVec<[_; 5]>>();
        let facts = outputs
            .iter()
            .map(OutputMetadata::from_view)
            .collect::<smallvec::SmallVec<[_; 1]>>();
        let geometry = Geometry::new(&metadata, &facts)?;
        validate_f32_widen_input(OP, &inputs[0])
            .map_err(|e| fail(format!("invalid X: {e}; bind valid floating Host input")))?;
        validate_host_output(OP, &outputs[0])?;
        for (name, base, offset, shape, strides, width) in [
            (
                "X",
                inputs[0].data.0 as usize,
                inputs[0].byte_offset,
                inputs[0].shape,
                inputs[0].strides,
                inputs[0].dtype.byte_size(),
            ),
            (
                "Y",
                outputs[0].data.0 as usize,
                outputs[0].byte_offset,
                outputs[0].shape,
                outputs[0].strides,
                outputs[0].dtype.byte_size(),
            ),
        ] {
            addresses(name, base, offset, shape, strides, width)?;
        }
        dispatch_float!(inputs[0].dtype,OP,T=>self.typed::<T>(inputs,&mut outputs[0],&geometry,workspace))
    }
    fn typed<T: BatchNormElem + Default>(
        &self,
        inputs: &[TensorView],
        output: &mut TensorMut,
        geometry: &Geometry,
        workspace: Option<WorkspaceView>,
    ) -> Result<()>
    where
        T::Acc: NormAcc + Sync,
    {
        let scale = ChannelReader::<T>::new("scale", &inputs[1], geometry.channels)?;
        let bias = ChannelReader::<T>::new("B", &inputs[2], geometry.channels)?;
        let mean = ChannelReader::<T>::new("input_mean", &inputs[3], geometry.channels)?;
        let variance = ChannelReader::<T>::new("input_var", &inputs[4], geometry.channels)?;
        let plan = geometry.workspace::<T>()?;
        let epsilon = <T::Acc as NormAcc>::from_f32(self.epsilon);
        let standard_fp_mode = crate::task_runtime::caller_has_standard_fp_mode();
        // SAFETY: executor lends exclusive live Host scratch disjoint from all
        // tensors. The helper validates the complete binding before initializing.
        unsafe {
            plan.with_buffers(workspace, |[snapshot]| {
                to_dense_into(OP, &inputs[0], snapshot)?;
                let spatial = geometry.spatial;
                let channels = geometry.channels;
                let total_planes = geometry.count / spatial;
                let min_planes = MIN_TASK_ELEMENTS.div_ceil(spatial).max(1);
                let run_planes = |plane_start: usize, run: &mut [T]| {
                    for (offset, slice) in run.chunks_exact_mut(spatial).enumerate() {
                        let channel = (plane_start + offset) % channels;
                        let s = scale.get(channel);
                        let b = bias.get(channel);
                        let m = mean.get(channel);
                        let std_dev = variance.get(channel).c_add(epsilon).sqrt();
                        T::normalize_plane(slice, m, std_dev, s, b, standard_fp_mode);
                    }
                };
                if geometry.count >= MIN_PARALLEL_ELEMENTS
                    && total_planes >= min_planes.saturating_mul(2)
                    && standard_fp_mode
                {
                    if crate::kernels::decoded_projection::in_explicit_rayon_pool() {
                        if rayon::current_num_threads() > 1 {
                            use rayon::prelude::*;
                            snapshot
                                .par_chunks_mut(min_planes * spatial)
                                .enumerate()
                                .for_each(|(chunk, run)| {
                                    run_planes(chunk * min_planes, run);
                                });
                            return write_dense(output, snapshot);
                        }
                    } else if crate::task_runtime::can_parallelize() {
                        crate::task_runtime::chunk_runs_mut(
                            snapshot,
                            spatial,
                            min_planes,
                            run_planes,
                        );
                        return write_dense(output, snapshot);
                    }
                }
                run_planes(0, snapshot);
                // Every source and parameter read finishes before real Y is changed.
                write_dense(output, snapshot)
            })
        }
    }
}
impl Kernel for BatchNormalization {
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let geometry = Geometry::new(inputs, outputs)?;
        let requirement =
            dispatch_float!(inputs[0].dtype,OP,T=>Ok(geometry.workspace::<T>()?.requirement()))?;
        Ok(WorkspacePreparation::Ready(requirement))
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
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
    fn supports_strided_input(&self, _index: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests;
