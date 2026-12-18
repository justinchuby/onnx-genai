//! Standard channel-wise normalization kernels and `PRelu`.
//!
//! All kernels accept f32/f64/f16/bf16 storage. f64 computes and accumulates in
//! f64, while f32/f16/bf16 compute and accumulate in f32. GroupNormalization
//! keeps the schema-version distinction: opset 18 affine parameters are
//! per-group, while opset 21 parameters are per-channel.

use std::mem::MaybeUninit;

use nxrt_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use nxrt_ir::{DataType, Node, Shape};

use super::add::{broadcast_apply, require_same_dtype};
use super::check_arity;
use super::layernorm::simd_row;
use crate::dispatch_float;
use crate::dtype::{
    NumericElem, output_direct_write_eligible, slice_byte_range, to_dense,
    to_dense_f32_widen, validate_host_output, write_dense, write_dense_f32_narrow,
};
use nxrt_ep_ops::arithmetic::ComputeDomain;

#[cfg(not(miri))]
const MIN_PARALLEL_NORM_ELEMENTS: usize = 16 * 1024;

fn checked_shape_product(op: &str, name: &str, dims: &[usize]) -> Result<usize> {
    nxrt_ir::checked_numel(dims).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{op}: {name} shape {dims:?} overflows dense element count; reduce tensor dimensions"
        ))
    })
}

fn require_matching_output_dtype(op: &str, input: &TensorView, output: &TensorMut) -> Result<()> {
    if output.dtype != input.dtype {
        return Err(EpError::KernelFailed(format!(
            "{op}: output dtype {:?} must match X dtype {:?}",
            output.dtype, input.dtype
        )));
    }
    Ok(())
}

/// Runs `fill` into `outputs[0]` directly via `&mut [MaybeUninit<f32>]` when
/// `outputs[0]` is a disjoint, aligned, contiguous Host `Float32` buffer
/// (returning `Ok(None)`). Otherwise stages into an uninitialized `Vec<f32>`
/// without zero-filling and returns `Ok(Some(staged))` so the caller can drop
/// all borrowed input slices before publishing via `write_dense_f32_narrow`
/// (preventing Stacked Borrows protector conflicts on aliased in-place outputs).
fn prepare_f32_norm_output(
    op: &str,
    out: &mut TensorMut,
    total_elems: usize,
    read_ranges: &[core::ops::Range<usize>],
    fill: impl FnOnce(&mut [MaybeUninit<f32>]),
) -> Result<Option<Vec<f32>>> {
    validate_host_output(op, out)?;
    if total_elems == 0 {
        return Ok(None);
    }
    if output_direct_write_eligible(out, total_elems, read_ranges) {
        // SAFETY: `output_direct_write_eligible` proved `out` is a validated,
        // aligned, contiguous Host Float32 buffer of `total_elems` elements
        // disjoint from all `read_ranges`. Writing through `&mut [MaybeUninit<f32>]`
        // stays sound on uninitialized `HostAllocator` outputs.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(out.data_ptr_mut::<MaybeUninit<f32>>(), total_elems)
        };
        fill(dst);
        return Ok(None);
    }
    let mut staged = Vec::<f32>::with_capacity(total_elems);
    fill(&mut staged.spare_capacity_mut()[..total_elems]);
    // SAFETY: `fill` initializes every element in `0..total_elems`.
    unsafe { staged.set_len(total_elems) };
    Ok(Some(staged))
}

/// Writes `((x[i] - mean) * inv_std) * scale + bias` with scalar per-channel
/// `scale` and `bias` through raw pointer `dst`, keeping separate
/// sub/mul/mul/add operations so vector lanes remain bit-identical to the
/// scalar formula and never overflow on extreme `inv_std * scale`.
///
/// # Safety
/// `dst` must point to `x.len()` aligned, writable `f32` slots disjoint
/// from `x`.
#[inline]
unsafe fn normalize_scalar_affine_ptr(
    x: &[f32],
    mean: f32,
    inv_std: f32,
    scale: f32,
    bias: f32,
    dst: *mut f32,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx512f") {
            // SAFETY: guarded by runtime `avx512f` detection and caller pointer contract.
            unsafe { normalize_scalar_affine_avx512(x, mean, inv_std, scale, bias, dst) };
            return;
        }
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: guarded by runtime `avx2` detection and caller pointer contract.
            unsafe { normalize_scalar_affine_avx2(x, mean, inv_std, scale, bias, dst) };
            return;
        }
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        // SAFETY: NEON is baseline on AArch64 and caller guarantees pointer bounds.
        unsafe { normalize_scalar_affine_neon(x, mean, inv_std, scale, bias, dst) };
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    // SAFETY: caller guarantees `dst` has `x.len()` writable slots.
    unsafe {
        normalize_scalar_affine_scalar(x, mean, inv_std, scale, bias, dst);
    }
}

#[inline]
unsafe fn normalize_scalar_affine_scalar(
    x: &[f32],
    mean: f32,
    inv_std: f32,
    scale: f32,
    bias: f32,
    dst: *mut f32,
) {
    for (i, &val) in x.iter().enumerate() {
        // SAFETY: `i < x.len()` and caller guarantees `dst` covers `x.len()` writable f32s.
        unsafe {
            dst.add(i).write(((val - mean) * inv_std) * scale + bias);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
unsafe fn normalize_scalar_affine_avx512(
    x: &[f32],
    mean: f32,
    inv_std: f32,
    scale: f32,
    bias: f32,
    dst: *mut f32,
) {
    use std::arch::x86_64::*;

    unsafe {
        let n = x.len();
        let xp = x.as_ptr();
        let mean_v = _mm512_set1_ps(mean);
        let inv_v = _mm512_set1_ps(inv_std);
        let scale_v = _mm512_set1_ps(scale);
        let bias_v = _mm512_set1_ps(bias);
        let mut i = 0;
        while i + 16 <= n {
            let norm = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xp.add(i)), mean_v), inv_v);
            let out = _mm512_add_ps(_mm512_mul_ps(norm, scale_v), bias_v);
            _mm512_storeu_ps(dst.add(i), out);
            i += 16;
        }
        normalize_scalar_affine_scalar(&x[i..], mean, inv_std, scale, bias, dst.add(i));
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn normalize_scalar_affine_avx2(
    x: &[f32],
    mean: f32,
    inv_std: f32,
    scale: f32,
    bias: f32,
    dst: *mut f32,
) {
    use std::arch::x86_64::*;

    unsafe {
        let n = x.len();
        let xp = x.as_ptr();
        let mean_v = _mm256_set1_ps(mean);
        let inv_v = _mm256_set1_ps(inv_std);
        let scale_v = _mm256_set1_ps(scale);
        let bias_v = _mm256_set1_ps(bias);
        let mut i = 0;
        while i + 8 <= n {
            let norm = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(xp.add(i)), mean_v), inv_v);
            let out = _mm256_add_ps(_mm256_mul_ps(norm, scale_v), bias_v);
            _mm256_storeu_ps(dst.add(i), out);
            i += 8;
        }
        normalize_scalar_affine_scalar(&x[i..], mean, inv_std, scale, bias, dst.add(i));
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
unsafe fn normalize_scalar_affine_neon(
    x: &[f32],
    mean: f32,
    inv_std: f32,
    scale: f32,
    bias: f32,
    dst: *mut f32,
) {
    use std::arch::aarch64::*;

    unsafe {
        let n = x.len();
        let xp = x.as_ptr();
        let mean_v = vdupq_n_f32(mean);
        let inv_v = vdupq_n_f32(inv_std);
        let scale_v = vdupq_n_f32(scale);
        let bias_v = vdupq_n_f32(bias);
        let mut i = 0;
        while i + 16 <= n {
            let o0 = vaddq_f32(
                vmulq_f32(
                    vmulq_f32(vsubq_f32(vld1q_f32(xp.add(i)), mean_v), inv_v),
                    scale_v,
                ),
                bias_v,
            );
            let o1 = vaddq_f32(
                vmulq_f32(
                    vmulq_f32(vsubq_f32(vld1q_f32(xp.add(i + 4)), mean_v), inv_v),
                    scale_v,
                ),
                bias_v,
            );
            let o2 = vaddq_f32(
                vmulq_f32(
                    vmulq_f32(vsubq_f32(vld1q_f32(xp.add(i + 8)), mean_v), inv_v),
                    scale_v,
                ),
                bias_v,
            );
            let o3 = vaddq_f32(
                vmulq_f32(
                    vmulq_f32(vsubq_f32(vld1q_f32(xp.add(i + 12)), mean_v), inv_v),
                    scale_v,
                ),
                bias_v,
            );
            vst1q_f32(dst.add(i), o0);
            vst1q_f32(dst.add(i + 4), o1);
            vst1q_f32(dst.add(i + 8), o2);
            vst1q_f32(dst.add(i + 12), o3);
            i += 16;
        }
        while i + 4 <= n {
            let out = vaddq_f32(
                vmulq_f32(
                    vmulq_f32(vsubq_f32(vld1q_f32(xp.add(i)), mean_v), inv_v),
                    scale_v,
                ),
                bias_v,
            );
            vst1q_f32(dst.add(i), out);
            i += 4;
        }
        normalize_scalar_affine_scalar(&x[i..], mean, inv_std, scale, bias, dst.add(i));
    }
}

pub(super) trait NormAcc: ComputeDomain + PartialOrd {
    fn from_f32(value: f32) -> Self;
    fn sqrt(self) -> Self;
}

impl NormAcc for f32 {
    fn from_f32(value: f32) -> Self {
        value
    }

    fn sqrt(self) -> Self {
        self.sqrt()
    }
}

impl NormAcc for f64 {
    fn from_f32(value: f32) -> Self {
        value as f64
    }

    fn sqrt(self) -> Self {
        self.sqrt()
    }
}

fn parameter<T: NumericElem>(op: &str, input: &TensorView) -> Result<Vec<T::Acc>> {
    require_same_dtype(op, input, T::DTYPE)?;
    Ok(to_dense::<T>(input)?.into_iter().map(T::to_acc).collect())
}

fn write_output<T: NumericElem>(out: &mut TensorMut, values: Vec<T::Acc>) -> Result<()> {
    let values = values.into_iter().map(T::from_acc).collect::<Vec<_>>();
    write_dense::<T>(out, &values)
}

fn require_x_output_shape(op: &str, input: &TensorView, output: &TensorMut) -> Result<()> {
    if input.shape != output.shape {
        return Err(EpError::KernelFailed(format!(
            "{op}: output shape {:?} must match X shape {:?}",
            output.shape, input.shape
        )));
    }
    Ok(())
}

fn require_channel_vector(op: &str, name: &str, shape: &[usize], len: usize) -> Result<()> {
    if shape != [len] {
        return Err(EpError::KernelFailed(format!(
            "{op}: {name} must have shape [{len}], got {shape:?}"
        )));
    }
    Ok(())
}

pub struct InstanceNormFactory;

impl KernelFactory for InstanceNormFactory {
    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(InstanceNormKernel {
            epsilon: node
                .attr("epsilon")
                .and_then(|a| a.as_float())
                .unwrap_or(1e-5),
        }))
    }
}

pub struct InstanceNormKernel {
    epsilon: f32,
}

impl Kernel for InstanceNormKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("InstanceNormalization", inputs, outputs, 3, 3, 1)?;
        match inputs[0].dtype {
            DataType::Float32 | DataType::Float16 | DataType::BFloat16 => {
                instance_norm_f32_domain(inputs, outputs, self.epsilon)
            }
            _ => dispatch_float!(inputs[0].dtype, "InstanceNormalization", T =>
                instance_norm_typed::<T>(inputs, outputs, self.epsilon)
            ),
        }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

fn instance_norm_f32_domain(
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    epsilon: f32,
) -> Result<()> {
    const OP: &str = "InstanceNormalization";
    let shape = inputs[0].shape;
    if shape.len() < 3 {
        return Err(EpError::KernelFailed(
            "InstanceNormalization: X must have rank at least 3 (N,C,spatial...)".into(),
        ));
    }
    require_x_output_shape(OP, &inputs[0], &outputs[0])?;
    require_matching_output_dtype(OP, &inputs[0], &outputs[0])?;
    let channels = shape[1];
    let spatial = checked_shape_product(OP, "spatial", &shape[2..])?;
    if channels == 0 || spatial == 0 {
        return Err(EpError::KernelFailed(
            "InstanceNormalization: channel and spatial dimensions must be non-empty".into(),
        ));
    }
    let total_elems = checked_shape_product(OP, "X", shape)?;
    require_same_dtype(OP, &inputs[1], inputs[0].dtype)?;
    require_same_dtype(OP, &inputs[2], inputs[0].dtype)?;
    require_channel_vector(OP, "scale", inputs[1].shape, channels)?;
    require_channel_vector(OP, "B", inputs[2].shape, channels)?;

    let staged = {
        let scale = to_dense_f32_widen(OP, &inputs[1])?;
        let bias = to_dense_f32_widen(OP, &inputs[2])?;
        let x = to_dense_f32_widen(OP, &inputs[0])?;
        let spatial_f32 = spatial as f32;
        let work_groups = total_elems / spatial;
        let x_ref: &[f32] = &x;
        let scale_ref: &[f32] = &scale;
        let bias_ref: &[f32] = &bias;
        let read_ranges = [
            slice_byte_range(x_ref),
            slice_byte_range(scale_ref),
            slice_byte_range(bias_ref),
        ];

        prepare_f32_norm_output(OP, &mut outputs[0], total_elems, &read_ranges, |dst_all| {
            let run_group = |instance_channel: usize, dst: &mut [MaybeUninit<f32>]| {
                let channel = instance_channel % channels;
                let src = &x_ref[instance_channel * spatial..(instance_channel + 1) * spatial];
                let mean = simd_row::row_mean(src, spatial_f32);
                let variance = simd_row::row_variance(src, mean, spatial_f32);
                let inv_std = 1.0f32 / (variance + epsilon).sqrt();
                // SAFETY: `dst` has `spatial == src.len()` aligned writable slots
                // disjoint from `src`.
                unsafe {
                    normalize_scalar_affine_ptr(
                        src,
                        mean,
                        inv_std,
                        scale_ref[channel],
                        bias_ref[channel],
                        dst.as_mut_ptr().cast::<f32>(),
                    );
                }
            };

            #[cfg(not(miri))]
            if total_elems >= MIN_PARALLEL_NORM_ELEMENTS && work_groups > 1 {
                crate::task_runtime::chunks_mut(dst_all, spatial, 1, |instance_channel, dst| {
                    run_group(instance_channel, dst);
                });
                return;
            }
            let _ = work_groups;
            for (instance_channel, dst) in dst_all.chunks_exact_mut(spatial).enumerate() {
                run_group(instance_channel, dst);
            }
        })?
    };
    if let Some(staged) = staged {
        write_dense_f32_narrow(OP, &mut outputs[0], &staged)?;
    }
    Ok(())
}

fn instance_norm_typed<T: NumericElem>(
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    epsilon: f32,
) -> Result<()>
where
    T::Acc: NormAcc,
{
    let shape = inputs[0].shape;
    if shape.len() < 3 {
        return Err(EpError::KernelFailed(
            "InstanceNormalization: X must have rank at least 3 (N,C,spatial...)".into(),
        ));
    }
    require_x_output_shape("InstanceNormalization", &inputs[0], &outputs[0])?;
    let channels = shape[1];
    let spatial = checked_shape_product("InstanceNormalization", "spatial", &shape[2..])?;
    if channels == 0 || spatial == 0 {
        return Err(EpError::KernelFailed(
            "InstanceNormalization: channel and spatial dimensions must be non-empty".into(),
        ));
    }
    let scale = parameter::<T>("InstanceNormalization", &inputs[1])?;
    let bias = parameter::<T>("InstanceNormalization", &inputs[2])?;
    require_channel_vector("InstanceNormalization", "scale", inputs[1].shape, channels)?;
    require_channel_vector("InstanceNormalization", "B", inputs[2].shape, channels)?;
    let x = parameter::<T>("InstanceNormalization", &inputs[0])?;
    let epsilon = <T::Acc as NormAcc>::from_f32(epsilon);
    let one = <T::Acc as NormAcc>::from_f32(1.0);
    let mut y = vec![T::Acc::default(); x.len()];
    for (instance_channel, slice) in x.chunks_exact(spatial).enumerate() {
        let channel = instance_channel % channels;
        let mean = slice
            .iter()
            .copied()
            .fold(T::Acc::default(), ComputeDomain::c_add)
            .c_div_usize(spatial);
        let variance = slice
            .iter()
            .map(|&value| {
                let centered = value.c_sub(mean);
                centered.c_mul(centered)
            })
            .fold(T::Acc::default(), ComputeDomain::c_add)
            .c_div_usize(spatial);
        let inv_std = one.c_div(variance.c_add(epsilon).sqrt());
        let base = instance_channel * spatial;
        for (offset, &value) in slice.iter().enumerate() {
            y[base + offset] = value
                .c_sub(mean)
                .c_mul(inv_std)
                .c_mul(scale[channel])
                .c_add(bias[channel]);
        }
    }
    write_output::<T>(&mut outputs[0], y)
}

#[derive(Clone, Copy)]
enum GroupAffine {
    PerGroup,
    PerChannel,
}

pub struct GroupNormFactory {
    pub since_version: u64,
}

impl KernelFactory for GroupNormFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        opset: u64,
        _shapes: &[Shape],
        _dtypes: &[DataType],
    ) -> Option<String> {
        nxrt_ep_ops::group_normalization::unsupported_stash(node, opset)
    }

    fn create(&self, node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        if let Some(reason) = nxrt_ep_ops::group_normalization::unsupported_stash(node, self.since_version) {
            return Err(EpError::KernelFailed(reason));
        }
        let num_groups = node
            .attr("num_groups")
            .and_then(|a| a.as_int())
            .ok_or_else(|| {
                EpError::KernelFailed(
                    "GroupNormalization: required num_groups attribute is missing".into(),
                )
            })?;
        if num_groups <= 0 {
            return Err(EpError::KernelFailed(format!(
                "GroupNormalization: num_groups must be positive, got {num_groups}"
            )));
        }
        Ok(Box::new(GroupNormKernel {
            num_groups: num_groups as usize,
            epsilon: node
                .attr("epsilon")
                .and_then(|a| a.as_float())
                .unwrap_or(1e-5),
            affine: if self.since_version >= 21 {
                GroupAffine::PerChannel
            } else {
                GroupAffine::PerGroup
            },
        }))
    }
}

pub struct GroupNormKernel {
    num_groups: usize,
    epsilon: f32,
    affine: GroupAffine,
}

impl Kernel for GroupNormKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("GroupNormalization", inputs, outputs, 3, 3, 1)?;
        match inputs[0].dtype {
            DataType::Float32 | DataType::Float16 | DataType::BFloat16 => {
                group_norm_f32_domain(inputs, outputs, self.num_groups, self.epsilon, self.affine)
            }
            _ => dispatch_float!(inputs[0].dtype, "GroupNormalization", T =>
                group_norm_typed::<T>(inputs, outputs, self.num_groups, self.epsilon, self.affine)
            ),
        }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

fn group_norm_f32_domain(
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    num_groups: usize,
    epsilon: f32,
    affine: GroupAffine,
) -> Result<()> {
    const OP: &str = "GroupNormalization";
    let shape = inputs[0].shape;
    if shape.len() < 3 {
        return Err(EpError::KernelFailed(
            "GroupNormalization: X must have rank at least 3 (N,C,spatial...)".into(),
        ));
    }
    require_x_output_shape(OP, &inputs[0], &outputs[0])?;
    require_matching_output_dtype(OP, &inputs[0], &outputs[0])?;
    let channels = shape[1];
    if channels == 0 || !channels.is_multiple_of(num_groups) {
        return Err(EpError::KernelFailed(format!(
            "GroupNormalization: channel count {channels} must be non-zero and divisible by num_groups {num_groups}"
        )));
    }
    let spatial = checked_shape_product(OP, "spatial", &shape[2..])?;
    if spatial == 0 {
        return Err(EpError::KernelFailed(
            "GroupNormalization: spatial dimensions must be non-empty".into(),
        ));
    }
    let channels_per_group = channels / num_groups;
    let group_size = channels_per_group.checked_mul(spatial).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "{OP}: group size {channels_per_group} * {spatial} overflows usize; reduce dimensions"
        ))
    })?;
    let total_elems = checked_shape_product(OP, "X", shape)?;
    let affine_len = match affine {
        GroupAffine::PerGroup => num_groups,
        GroupAffine::PerChannel => channels,
    };
    require_same_dtype(OP, &inputs[1], inputs[0].dtype)?;
    require_same_dtype(OP, &inputs[2], inputs[0].dtype)?;
    require_channel_vector(OP, "scale", inputs[1].shape, affine_len)?;
    require_channel_vector(OP, "bias", inputs[2].shape, affine_len)?;

    let staged = {
        let scale = to_dense_f32_widen(OP, &inputs[1])?;
        let bias = to_dense_f32_widen(OP, &inputs[2])?;
        let x = to_dense_f32_widen(OP, &inputs[0])?;
        let group_size_f32 = group_size as f32;
        let work_groups = total_elems / group_size;
        let x_ref: &[f32] = &x;
        let scale_ref: &[f32] = &scale;
        let bias_ref: &[f32] = &bias;
        let read_ranges = [
            slice_byte_range(x_ref),
            slice_byte_range(scale_ref),
            slice_byte_range(bias_ref),
        ];

        prepare_f32_norm_output(OP, &mut outputs[0], total_elems, &read_ranges, |dst_all| {
            let run_group = |flat_group: usize, dst: &mut [MaybeUninit<f32>]| {
                let group = flat_group % num_groups;
                let src = &x_ref[flat_group * group_size..(flat_group + 1) * group_size];
                let mean = simd_row::row_mean(src, group_size_f32);
                let variance = simd_row::row_variance(src, mean, group_size_f32);
                let inv_std = 1.0f32 / (variance + epsilon).sqrt();
                match affine {
                    GroupAffine::PerGroup => {
                        // SAFETY: `dst` covers `group_size == src.len()` aligned
                        // writable slots disjoint from `src`.
                        unsafe {
                            normalize_scalar_affine_ptr(
                                src,
                                mean,
                                inv_std,
                                scale_ref[group],
                                bias_ref[group],
                                dst.as_mut_ptr().cast::<f32>(),
                            );
                        }
                    }
                    GroupAffine::PerChannel => {
                        let first_channel = group * channels_per_group;
                        for ch in 0..channels_per_group {
                            let c = first_channel + ch;
                            let off = ch * spatial;
                            let ch_src = &src[off..off + spatial];
                            // SAFETY: disjoint channel slice of `spatial` writable f32s.
                            unsafe {
                                normalize_scalar_affine_ptr(
                                    ch_src,
                                    mean,
                                    inv_std,
                                    scale_ref[c],
                                    bias_ref[c],
                                    dst[off..off + spatial].as_mut_ptr().cast::<f32>(),
                                );
                            }
                        }
                    }
                }
            };

            #[cfg(not(miri))]
            if total_elems >= MIN_PARALLEL_NORM_ELEMENTS && work_groups > 1 {
                crate::task_runtime::chunks_mut(dst_all, group_size, 1, |flat_group, dst| {
                    run_group(flat_group, dst);
                });
                return;
            }
            let _ = work_groups;
            for (flat_group, dst) in dst_all.chunks_exact_mut(group_size).enumerate() {
                run_group(flat_group, dst);
            }
        })?
    };
    if let Some(staged) = staged {
        write_dense_f32_narrow(OP, &mut outputs[0], &staged)?;
    }
    Ok(())
}

fn group_norm_typed<T: NumericElem>(
    inputs: &[TensorView],
    outputs: &mut [TensorMut],
    num_groups: usize,
    epsilon: f32,
    affine: GroupAffine,
) -> Result<()>
where
    T::Acc: NormAcc,
{
    let shape = inputs[0].shape;
    if shape.len() < 3 {
        return Err(EpError::KernelFailed(
            "GroupNormalization: X must have rank at least 3 (N,C,spatial...)".into(),
        ));
    }
    require_x_output_shape("GroupNormalization", &inputs[0], &outputs[0])?;
    let channels = shape[1];
    if channels == 0 || !channels.is_multiple_of(num_groups) {
        return Err(EpError::KernelFailed(format!(
            "GroupNormalization: channel count {channels} must be non-zero and divisible by num_groups {num_groups}"
        )));
    }
    let spatial = checked_shape_product("GroupNormalization", "spatial", &shape[2..])?;
    if spatial == 0 {
        return Err(EpError::KernelFailed(
            "GroupNormalization: spatial dimensions must be non-empty".into(),
        ));
    }
    let affine_len = match affine {
        GroupAffine::PerGroup => num_groups,
        GroupAffine::PerChannel => channels,
    };
    let scale = parameter::<T>("GroupNormalization", &inputs[1])?;
    let bias = parameter::<T>("GroupNormalization", &inputs[2])?;
    require_channel_vector("GroupNormalization", "scale", inputs[1].shape, affine_len)?;
    require_channel_vector("GroupNormalization", "bias", inputs[2].shape, affine_len)?;

    let x = parameter::<T>("GroupNormalization", &inputs[0])?;
    let channels_per_group = channels / num_groups;
    let group_size = channels_per_group.checked_mul(spatial).ok_or_else(|| {
        EpError::KernelFailed(format!(
            "GroupNormalization: group size {channels_per_group} * {spatial} overflows usize; reduce dimensions"
        ))
    })?;
    let groups_per_instance = num_groups;
    let epsilon = <T::Acc as NormAcc>::from_f32(epsilon);
    let one = <T::Acc as NormAcc>::from_f32(1.0);
    let mut y = vec![T::Acc::default(); x.len()];
    for (flat_group, slice) in x.chunks_exact(group_size).enumerate() {
        let group = flat_group % groups_per_instance;
        let mean = slice
            .iter()
            .copied()
            .fold(T::Acc::default(), ComputeDomain::c_add)
            .c_div_usize(group_size);
        let variance = slice
            .iter()
            .map(|&value| {
                let centered = value.c_sub(mean);
                centered.c_mul(centered)
            })
            .fold(T::Acc::default(), ComputeDomain::c_add)
            .c_div_usize(group_size);
        let inv_std = one.c_div(variance.c_add(epsilon).sqrt());
        let base = flat_group * group_size;
        for ch in 0..channels_per_group {
            let channel = group * channels_per_group + ch;
            let affine_index = match affine {
                GroupAffine::PerGroup => group,
                GroupAffine::PerChannel => channel,
            };
            let s = scale[affine_index];
            let b = bias[affine_index];
            let ch_off = ch * spatial;
            for (offset, &value) in slice[ch_off..ch_off + spatial].iter().enumerate() {
                y[base + ch_off + offset] = value.c_sub(mean).c_mul(inv_std).c_mul(s).c_add(b);
            }
        }
    }
    write_output::<T>(&mut outputs[0], y)
}

pub struct PReluFactory;

impl KernelFactory for PReluFactory {
    fn create(&self, _node: &Node, _input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(PReluKernel))
    }
}

pub struct PReluKernel;

impl Kernel for PReluKernel {
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity("PRelu", inputs, outputs, 2, 2, 1)?;
        match inputs[0].dtype {
            DataType::Float32 | DataType::Float16 | DataType::BFloat16 => {
                prelu_f32_domain(inputs, outputs)
            }
            _ => dispatch_float!(inputs[0].dtype, "PRelu", T => prelu_typed::<T>(inputs, outputs)),
        }
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

/// Writes `if x[i] >= 0.0 { x[i] } else { x[i] * slope }` through raw pointer
/// `dst`. Ordered `>= 0.0` preserves `-0.0` and propagates `NaN` bit-identically
/// to the scalar definition.
#[inline]
unsafe fn prelu_scalar_slope_ptr(x: &[f32], slope: f32, dst: *mut f32) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: guarded by runtime `avx2` detection and caller pointer contract.
        unsafe { prelu_scalar_slope_avx2(x, slope, dst) };
        return;
    }
    #[cfg(all(target_arch = "aarch64", not(miri)))]
    {
        // SAFETY: NEON is baseline on AArch64 and caller guarantees pointer bounds.
        unsafe { prelu_scalar_slope_neon(x, slope, dst) };
    }
    #[cfg(not(all(target_arch = "aarch64", not(miri))))]
    // SAFETY: caller guarantees `dst` covers `x.len()` aligned writable f32s.
    unsafe {
        prelu_scalar_slope_scalar(x, slope, dst);
    }
}

#[inline]
unsafe fn prelu_scalar_slope_scalar(x: &[f32], slope: f32, dst: *mut f32) {
    for (i, &val) in x.iter().enumerate() {
        // SAFETY: `i < x.len()` and caller guarantees `dst` covers `x.len()` writable f32s.
        unsafe {
            dst.add(i)
                .write(if val >= 0.0 { val } else { val * slope });
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn prelu_scalar_slope_avx2(x: &[f32], slope: f32, dst: *mut f32) {
    use std::arch::x86_64::*;

    unsafe {
        let n = x.len();
        let xp = x.as_ptr();
        let zero = _mm256_setzero_ps();
        let slope_v = _mm256_set1_ps(slope);
        let mut i = 0;
        while i + 8 <= n {
            let v = _mm256_loadu_ps(xp.add(i));
            let mask = _mm256_cmp_ps::<_CMP_GE_OQ>(v, zero);
            let neg = _mm256_mul_ps(v, slope_v);
            _mm256_storeu_ps(dst.add(i), _mm256_blendv_ps(neg, v, mask));
            i += 8;
        }
        prelu_scalar_slope_scalar(&x[i..], slope, dst.add(i));
    }
}

#[cfg(all(target_arch = "aarch64", not(miri)))]
unsafe fn prelu_scalar_slope_neon(x: &[f32], slope: f32, dst: *mut f32) {
    use std::arch::aarch64::*;

    unsafe {
        let n = x.len();
        let xp = x.as_ptr();
        let zero = vdupq_n_f32(0.0);
        let slope_v = vdupq_n_f32(slope);
        let mut i = 0;
        while i + 16 <= n {
            let v0 = vld1q_f32(xp.add(i));
            let v1 = vld1q_f32(xp.add(i + 4));
            let v2 = vld1q_f32(xp.add(i + 8));
            let v3 = vld1q_f32(xp.add(i + 12));
            let o0 = vbslq_f32(vcgeq_f32(v0, zero), v0, vmulq_f32(v0, slope_v));
            let o1 = vbslq_f32(vcgeq_f32(v1, zero), v1, vmulq_f32(v1, slope_v));
            let o2 = vbslq_f32(vcgeq_f32(v2, zero), v2, vmulq_f32(v2, slope_v));
            let o3 = vbslq_f32(vcgeq_f32(v3, zero), v3, vmulq_f32(v3, slope_v));
            vst1q_f32(dst.add(i), o0);
            vst1q_f32(dst.add(i + 4), o1);
            vst1q_f32(dst.add(i + 8), o2);
            vst1q_f32(dst.add(i + 12), o3);
            i += 16;
        }
        while i + 4 <= n {
            let v = vld1q_f32(xp.add(i));
            let out = vbslq_f32(vcgeq_f32(v, zero), v, vmulq_f32(v, slope_v));
            vst1q_f32(dst.add(i), out);
            i += 4;
        }
        prelu_scalar_slope_scalar(&x[i..], slope, dst.add(i));
    }
}

/// Classifies unidirectional right-aligned broadcast of `slope_shape` onto
/// `x_shape`. When at most one axis of `slope_shape` is non-unit (`> 1`),
/// returns `Some((axis_len, inner))` so `X` decomposes into contiguous slices
/// of `inner` elements sharing a single scalar slope (`slope[slice_idx % axis_len]`).
fn classify_prelu_broadcast(
    x_shape: &[usize],
    slope_shape: &[usize],
) -> Result<Option<(usize, usize)>> {
    if slope_shape.len() > x_shape.len() {
        return Err(EpError::KernelFailed(format!(
            "PRelu: slope rank {} exceeds X rank {}",
            slope_shape.len(),
            x_shape.len()
        )));
    }
    let rank_diff = x_shape.len() - slope_shape.len();
    let mut non_unit_axis: Option<usize> = None;
    let mut multi_axis = false;
    for (axis, &x_dim) in x_shape.iter().enumerate() {
        let s_dim = if axis < rank_diff {
            1
        } else {
            slope_shape[axis - rank_diff]
        };
        if s_dim != 1 && s_dim != x_dim {
            return Err(EpError::KernelFailed(format!(
                "PRelu: slope shape {slope_shape:?} is not unidirectionally broadcastable to X shape {x_shape:?}"
            )));
        }
        if s_dim > 1 {
            if non_unit_axis.is_some() {
                multi_axis = true;
            } else {
                non_unit_axis = Some(axis);
            }
        }
    }
    if multi_axis {
        return Ok(None);
    }
    let total = checked_shape_product("PRelu", "X", x_shape)?;
    if total == 0 {
        return Ok(Some((1, 0)));
    }
    match non_unit_axis {
        None => Ok(Some((1, total))),
        Some(axis) => {
            let axis_len = x_shape[axis];
            let inner = checked_shape_product("PRelu", "inner", &x_shape[axis + 1..])?;
            Ok(Some((axis_len, inner)))
        }
    }
}

fn prelu_f32_domain(inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
    const OP: &str = "PRelu";
    require_x_output_shape(OP, &inputs[0], &outputs[0])?;
    require_matching_output_dtype(OP, &inputs[0], &outputs[0])?;
    let x_shape = inputs[0].shape;
    let slope_shape = inputs[1].shape;
    let fast_layout = classify_prelu_broadcast(x_shape, slope_shape)?;
    let total_elems = checked_shape_product(OP, "X", x_shape)?;
    require_same_dtype(OP, &inputs[1], inputs[0].dtype)?;

    let staged = {
        let x = to_dense_f32_widen(OP, &inputs[0])?;
        let slope = to_dense_f32_widen(OP, &inputs[1])?;
        let x_ref: &[f32] = &x;
        let slope_ref: &[f32] = &slope;
        let read_ranges = [slice_byte_range(x_ref), slice_byte_range(slope_ref)];

        prepare_f32_norm_output(OP, &mut outputs[0], total_elems, &read_ranges, |dst_all| {
            if let Some((axis_len, inner)) = fast_layout {
                if axis_len == 1 {
                    let s = slope_ref[0];
                    #[cfg(not(miri))]
                    if total_elems >= MIN_PARALLEL_NORM_ELEMENTS {
                        const CHUNK: usize = 8192;
                        crate::task_runtime::chunks_mut(dst_all, CHUNK, 1, |chunk_idx, dst| {
                            let start = chunk_idx * CHUNK;
                            let src = &x_ref[start..start + dst.len()];
                            // SAFETY: disjoint writable slice of length `dst.len()`.
                            unsafe {
                                prelu_scalar_slope_ptr(src, s, dst.as_mut_ptr().cast::<f32>());
                            }
                        });
                        return;
                    }
                    // SAFETY: `dst_all` covers `total_elems == x_ref.len()` writable f32s.
                    unsafe {
                        prelu_scalar_slope_ptr(x_ref, s, dst_all.as_mut_ptr().cast::<f32>());
                    }
                    return;
                }
                if inner > 1 {
                    let run_slice = |slice_idx: usize, dst: &mut [MaybeUninit<f32>]| {
                        let s = slope_ref[slice_idx % axis_len];
                        let src = &x_ref[slice_idx * inner..(slice_idx + 1) * inner];
                        // SAFETY: `dst` covers `inner == src.len()` writable f32s.
                        unsafe {
                            prelu_scalar_slope_ptr(src, s, dst.as_mut_ptr().cast::<f32>());
                        }
                    };
                    #[cfg(not(miri))]
                    if total_elems >= MIN_PARALLEL_NORM_ELEMENTS && total_elems / inner > 1 {
                        crate::task_runtime::chunks_mut(dst_all, inner, 1, |slice_idx, dst| {
                            run_slice(slice_idx, dst);
                        });
                        return;
                    }
                    for (slice_idx, dst) in dst_all.chunks_exact_mut(inner).enumerate() {
                        run_slice(slice_idx, dst);
                    }
                    return;
                }
                // `inner == 1` (e.g. last-axis slope `[C]` on `[N, C]`): walk rows of `axis_len`.
                let run_row = |row_idx: usize, dst: &mut [MaybeUninit<f32>]| {
                    let src = &x_ref[row_idx * axis_len..(row_idx + 1) * axis_len];
                    for ((&v, &s), out_slot) in src.iter().zip(slope_ref).zip(dst.iter_mut()) {
                        out_slot.write(if v >= 0.0 { v } else { v * s });
                    }
                };
                #[cfg(not(miri))]
                if total_elems >= MIN_PARALLEL_NORM_ELEMENTS && total_elems / axis_len > 1 {
                    crate::task_runtime::chunks_mut(dst_all, axis_len, 1, |row_idx, dst| {
                        run_row(row_idx, dst);
                    });
                    return;
                }
                for (row_idx, dst) in dst_all.chunks_exact_mut(axis_len).enumerate() {
                    run_row(row_idx, dst);
                }
                return;
            }
            // General multi-axis broadcast: write directly into `dst_all` without
            // materializing a full-tensor `slopes` buffer.
            broadcast_apply(slope_ref, slope_shape, x_shape, |i, s| {
                let v = x_ref[i];
                dst_all[i].write(if v >= 0.0 { v } else { v * s });
            })
            .expect("broadcastability was validated by classify_prelu_broadcast");
        })?
    };
    if let Some(staged) = staged {
        write_dense_f32_narrow(OP, &mut outputs[0], &staged)?;
    }
    Ok(())
}

fn prelu_typed<T: NumericElem>(inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()>
where
    T::Acc: NormAcc,
{
    require_x_output_shape("PRelu", &inputs[0], &outputs[0])?;
    if inputs[1].shape.len() > inputs[0].shape.len() {
        return Err(EpError::KernelFailed(format!(
            "PRelu: slope rank {} exceeds X rank {}",
            inputs[1].shape.len(),
            inputs[0].shape.len()
        )));
    }
    let x = parameter::<T>("PRelu", &inputs[0])?;
    let slope = parameter::<T>("PRelu", &inputs[1])?;
    let zero = <T::Acc as NormAcc>::from_f32(0.0);
    let total_elems = checked_shape_product("PRelu", "X", inputs[0].shape)?;
    let mut y = vec![T::Acc::default(); total_elems];
    broadcast_apply(&slope, inputs[1].shape, inputs[0].shape, |i, s| {
        let value = x[i];
        y[i] = if value >= zero { value } else { value.c_mul(s) };
    })
    .map_err(|_| {
        EpError::KernelFailed(format!(
            "PRelu: slope shape {:?} is not unidirectionally broadcastable to X shape {:?}",
            inputs[1].shape, inputs[0].shape
        ))
    })?;
    write_output::<T>(&mut outputs[0], y)
}

#[cfg(test)]
mod tests {
    use super::GroupNormFactory;
    use crate::CpuExecutionProvider;
    use crate::kernels::testutil::{Owned, PreparedTestKernel};
    use nxrt_ep_api::{ExecutionProvider, KernelFactory};
    use nxrt_ir::{Attribute, DataType, Graph, Node, NodeId, static_shape};
    use nxrt_loader::Model;

    fn model_node(
        op: &str,
        opset: u64,
        input_shapes: &[&[usize]],
        output_shape: &[usize],
        attrs: &[(&str, Attribute)],
    ) -> (Graph, NodeId) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), opset);
        let inputs = input_shapes
            .iter()
            .enumerate()
            .map(|(i, shape)| {
                let value = graph.create_named_value(
                    format!("input_{i}"),
                    DataType::Float32,
                    static_shape(shape.iter().copied()),
                );
                graph.add_input(value);
                Some(value)
            })
            .collect();
        let output = graph.create_named_value(
            "Y",
            DataType::Float32,
            static_shape(output_shape.iter().copied()),
        );
        let mut node = Node::new(NodeId(0), op, inputs, vec![output]);
        for (name, value) in attrs {
            node.attributes.insert((*name).into(), value.clone());
        }
        let node = graph.insert_node(node);
        graph.add_output(output);
        (graph, node)
    }

    fn assert_close(got: &[f32], want: &[f32]) {
        assert_eq!(got.len(), want.len());
        for (i, (&got, &want)) in got.iter().zip(want).enumerate() {
            assert!(
                (got - want).abs() < 1e-5,
                "index {i}: got {got}, want {want}"
            );
        }
    }

    /// Run a norm op with the given inputs and dtype, returning widened f32.
    fn run_norm(
        op: &str,
        opset: u64,
        input_shapes: &[&[usize]],
        output_shape: &[usize],
        attrs: &[(&str, Attribute)],
        dtype: DataType,
        inputs: &[&[f32]],
    ) -> Vec<f32> {
        let (graph, node) = model_node(op, opset, input_shapes, output_shape, attrs);
        let model = Model::new(&graph);
        let owned: Vec<Owned> = input_shapes
            .iter()
            .zip(inputs)
            .map(|(shape, data)| match dtype {
                DataType::BFloat16 => Owned::bf16(shape, data),
                _ => Owned::f32(shape, data),
            })
            .collect();
        let views: Vec<_> = owned.iter().map(|o| o.view()).collect();
        let mut y = Owned::zeros(dtype, output_shape);
        CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node), &[], opset)
            .unwrap()
            .execute_prepared(&views, &mut [y.view_mut()])
            .unwrap();
        match dtype {
            DataType::BFloat16 => y.to_bf16_as_f32(),
            _ => y.to_f32(),
        }
    }

    fn assert_bf16_close(got: &[f32], reference: &[f32]) {
        assert_eq!(got.len(), reference.len());
        for (i, (&g, &r)) in got.iter().zip(reference).enumerate() {
            assert!(
                (g - r).abs() <= 0.05 * r.abs().max(1.0),
                "index {i}: bf16 {g} vs f32 {r}"
            );
        }
    }

    #[test]
    fn batch_normalization_bf16_matches_widened_f32_reference() {
        let shapes: &[&[usize]] = &[&[1, 2, 2], &[2], &[2], &[2], &[2]];
        let inputs: &[&[f32]] = &[
            &[1.0, 3.0, 10.0, 14.0],
            &[2.0, 0.5],
            &[1.0, -1.0],
            &[2.0, 12.0],
            &[1.0, 4.0],
        ];
        let attrs = &[("epsilon", Attribute::Float(0.0))];
        let reference = run_norm(
            "BatchNormalization",
            15,
            shapes,
            &[1, 2, 2],
            attrs,
            DataType::Float32,
            inputs,
        );
        let bf16 = run_norm(
            "BatchNormalization",
            15,
            shapes,
            &[1, 2, 2],
            attrs,
            DataType::BFloat16,
            inputs,
        );
        assert_bf16_close(&bf16, &reference);
    }

    #[test]
    fn instance_normalization_bf16_matches_widened_f32_reference() {
        let shapes: &[&[usize]] = &[&[1, 2, 2], &[2], &[2]];
        let inputs: &[&[f32]] = &[&[1.0, 3.0, 2.0, 6.0], &[2.0, 0.5], &[1.0, -1.0]];
        let attrs = &[("epsilon", Attribute::Float(0.0))];
        let reference = run_norm(
            "InstanceNormalization",
            6,
            shapes,
            &[1, 2, 2],
            attrs,
            DataType::Float32,
            inputs,
        );
        let bf16 = run_norm(
            "InstanceNormalization",
            6,
            shapes,
            &[1, 2, 2],
            attrs,
            DataType::BFloat16,
            inputs,
        );
        assert_bf16_close(&bf16, &reference);
    }

    #[test]
    fn group_normalization_bf16_matches_widened_f32_reference() {
        let shapes: &[&[usize]] = &[&[1, 4, 1], &[2], &[2]];
        let inputs: &[&[f32]] = &[&[1.0, 3.0, 10.0, 14.0], &[2.0, 0.5], &[1.0, -1.0]];
        let attrs = &[
            ("num_groups", Attribute::Int(2)),
            ("epsilon", Attribute::Float(0.0)),
        ];
        let reference = run_norm(
            "GroupNormalization",
            18,
            shapes,
            &[1, 4, 1],
            attrs,
            DataType::Float32,
            inputs,
        );
        let bf16 = run_norm(
            "GroupNormalization",
            18,
            shapes,
            &[1, 4, 1],
            attrs,
            DataType::BFloat16,
            inputs,
        );
        assert_bf16_close(&bf16, &reference);
    }

    #[test]
    fn prelu_bf16_matches_widened_f32_reference() {
        let shapes: &[&[usize]] = &[&[1, 2, 2, 2], &[2, 1, 1]];
        let inputs: &[&[f32]] = &[&[-1.0, 2.0, -3.0, 4.0, -1.0, 2.0, -3.0, 4.0], &[0.1, 0.5]];
        let reference = run_norm(
            "PRelu",
            16,
            shapes,
            &[1, 2, 2, 2],
            &[],
            DataType::Float32,
            inputs,
        );
        let bf16 = run_norm(
            "PRelu",
            16,
            shapes,
            &[1, 2, 2, 2],
            &[],
            DataType::BFloat16,
            inputs,
        );
        assert_bf16_close(&bf16, &reference);
    }

    #[test]
    fn batch_normalization_inference_matches_reference() {
        let (graph, node) = model_node(
            "BatchNormalization",
            15,
            &[&[1, 2, 2], &[2], &[2], &[2], &[2]],
            &[1, 2, 2],
            &[("epsilon", Attribute::Float(0.0))],
        );
        let model = Model::new(&graph);
        let x = Owned::f32(&[1, 2, 2], &[1.0, 3.0, 10.0, 14.0]);
        let scale = Owned::f32(&[2], &[2.0, 0.5]);
        let bias = Owned::f32(&[2], &[1.0, -1.0]);
        let mean = Owned::f32(&[2], &[2.0, 12.0]);
        let variance = Owned::f32(&[2], &[1.0, 4.0]);
        let mut y = Owned::zeros_f32(&[1, 2, 2]);
        CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node), &[], 15)
            .unwrap()
            .execute_prepared(
                &[
                    x.view(),
                    scale.view(),
                    bias.view(),
                    mean.view(),
                    variance.view(),
                ],
                &mut [y.view_mut()],
            )
            .unwrap();
        assert_close(&y.to_f32(), &[-1.0, 3.0, -1.5, -0.5]);
    }

    #[test]
    fn batch_normalization_preserves_f64_precision() {
        let (graph, node) = model_node(
            "BatchNormalization",
            15,
            &[&[1, 1, 1], &[1], &[1], &[1], &[1]],
            &[1, 1, 1],
            &[("epsilon", Attribute::Float(0.0))],
        );
        let model = Model::new(&graph);
        let x = Owned::f64(&[1, 1, 1], &[16_777_217.0]);
        let scale = Owned::f64(&[1], &[1.0]);
        let bias = Owned::f64(&[1], &[0.0]);
        let mean = Owned::f64(&[1], &[0.0]);
        let variance = Owned::f64(&[1], &[1.0]);
        let mut y = Owned::zeros(DataType::Float64, &[1, 1, 1]);
        CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node), &[], 15)
            .unwrap()
            .execute_prepared(
                &[
                    x.view(),
                    scale.view(),
                    bias.view(),
                    mean.view(),
                    variance.view(),
                ],
                &mut [y.view_mut()],
            )
            .unwrap();
        assert_eq!(y.to_f64(), vec![16_777_217.0]);
    }

    #[test]
    fn instance_normalization_matches_reference() {
        let (graph, node) = model_node(
            "InstanceNormalization",
            6,
            &[&[1, 2, 2], &[2], &[2]],
            &[1, 2, 2],
            &[("epsilon", Attribute::Float(0.0))],
        );
        let model = Model::new(&graph);
        let x = Owned::f32(&[1, 2, 2], &[1.0, 3.0, 2.0, 6.0]);
        let scale = Owned::f32(&[2], &[2.0, 0.5]);
        let bias = Owned::f32(&[2], &[1.0, -1.0]);
        let mut y = Owned::zeros_f32(&[1, 2, 2]);
        CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node), &[], 6)
            .unwrap()
            .execute_prepared(&[x.view(), scale.view(), bias.view()], &mut [y.view_mut()])
            .unwrap();
        assert_close(&y.to_f32(), &[-1.0, 3.0, -1.5, -0.5]);
    }

    #[test]
    fn group_normalization_opset18_per_group_matches_reference() {
        let (graph, node) = model_node(
            "GroupNormalization",
            18,
            &[&[1, 4, 1], &[2], &[2]],
            &[1, 4, 1],
            &[
                ("num_groups", Attribute::Int(2)),
                ("epsilon", Attribute::Float(0.0)),
            ],
        );
        let model = Model::new(&graph);
        let x = Owned::f32(&[1, 4, 1], &[1.0, 3.0, 10.0, 14.0]);
        let scale = Owned::f32(&[2], &[2.0, 0.5]);
        let bias = Owned::f32(&[2], &[1.0, -1.0]);
        let mut y = Owned::zeros_f32(&[1, 4, 1]);
        CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node), &[], 18)
            .unwrap()
            .execute_prepared(&[x.view(), scale.view(), bias.view()], &mut [y.view_mut()])
            .unwrap();
        assert_close(&y.to_f32(), &[-1.0, 3.0, -1.5, -0.5]);
    }

    #[test]
    fn group_normalization_claim_rejects_non_float_stash_at_21() {
        let mut node = Node::new(NodeId(0), "GroupNormalization", vec![], vec![]);
        node.attributes.insert("num_groups".into(), Attribute::Int(2));
        node.attributes.insert("stash_type".into(), Attribute::Int(10));
        let factory = GroupNormFactory { since_version: 21 };
        assert!(factory.unsupported_reason(&node, 21, &[], &[]).unwrap().contains("stash_type=10"));
        assert!(GroupNormFactory { since_version: 18 }.unsupported_reason(&node, 18, &[], &[]).is_none());
    }

    #[test]
    fn group_normalization_opset21_uses_per_channel_affine() {
        let (graph, node) = model_node(
            "GroupNormalization",
            21,
            &[&[1, 4, 1], &[4], &[4]],
            &[1, 4, 1],
            &[
                ("num_groups", Attribute::Int(2)),
                ("epsilon", Attribute::Float(0.0)),
            ],
        );
        let model = Model::new(&graph);
        let x = Owned::f32(&[1, 4, 1], &[1.0, 3.0, 10.0, 14.0]);
        let scale = Owned::f32(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let bias = Owned::f32(&[4], &[0.0, 10.0, 20.0, 30.0]);
        let mut y = Owned::zeros_f32(&[1, 4, 1]);
        CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node), &[], 21)
            .unwrap()
            .execute_prepared(&[x.view(), scale.view(), bias.view()], &mut [y.view_mut()])
            .unwrap();
        assert_close(&y.to_f32(), &[-1.0, 12.0, 17.0, 34.0]);
    }

    #[test]
    fn batch_normalization_rejects_training_and_extra_outputs() {
        let (mut graph, node) = model_node(
            "BatchNormalization",
            15,
            &[&[1, 1, 2], &[1], &[1], &[1], &[1]],
            &[1, 1, 2],
            &[("training_mode", Attribute::Int(1))],
        );
        let ep = CpuExecutionProvider::new().unwrap();
        let err = match ep.get_kernel(graph.node(node), &[], 15) {
            Ok(_) => panic!("training BatchNormalization must be rejected"),
            Err(err) => err,
        };
        assert!(err.to_string().contains("training_mode=1"));

        graph
            .node_mut(node)
            .attributes_mut()
            .insert("training_mode".into(), Attribute::Int(0));
        let x = Owned::f32(&[1, 1, 2], &[1.0, 2.0]);
        let param = Owned::f32(&[1], &[1.0]);
        let mut y = Owned::zeros_f32(&[1, 1, 2]);
        let mut extra = Owned::zeros_f32(&[1]);
        let err = ep
            .get_kernel(graph.node(node), &[], 15)
            .unwrap()
            .execute_prepared(
                &[
                    x.view(),
                    param.view(),
                    param.view(),
                    param.view(),
                    param.view(),
                ],
                &mut [y.view_mut(), extra.view_mut()],
            )
            .unwrap_err();
        assert!(err.to_string().contains("exactly 1 output"));
    }

    #[test]
    fn prelu_broadcasts_per_channel_slope() {
        let (graph, node) = model_node(
            "PRelu",
            16,
            &[&[1, 2, 2, 2], &[2, 1, 1]],
            &[1, 2, 2, 2],
            &[],
        );
        let model = Model::new(&graph);
        let x = Owned::f32(&[1, 2, 2, 2], &[-1.0, 2.0, -3.0, 4.0, -1.0, 2.0, -3.0, 4.0]);
        let slope = Owned::f32(&[2, 1, 1], &[0.1, 0.5]);
        let mut y = Owned::zeros_f32(&[1, 2, 2, 2]);
        CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node), &[], 16)
            .unwrap()
            .execute_prepared(&[x.view(), slope.view()], &mut [y.view_mut()])
            .unwrap();
        assert_close(&y.to_f32(), &[-0.1, 2.0, -0.3, 4.0, -0.5, 2.0, -1.5, 4.0]);
    }

    #[test]
    fn prelu_broadcasts_scalar_slope() {
        let (graph, node) = model_node("PRelu", 16, &[&[2, 2], &[]], &[2, 2], &[]);
        let model = Model::new(&graph);
        let x = Owned::f32(&[2, 2], &[-2.0, -1.0, 0.0, 3.0]);
        let slope = Owned::f32(&[], &[0.25]);
        let mut y = Owned::zeros_f32(&[2, 2]);
        CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node), &[], 16)
            .unwrap()
            .execute_prepared(&[x.view(), slope.view()], &mut [y.view_mut()])
            .unwrap();
        assert_close(&y.to_f32(), &[-0.5, -0.25, 0.0, 3.0]);
    }

    #[test]
    fn prelu_preserves_f64_precision() {
        let (graph, node) = model_node("PRelu", 16, &[&[1], &[]], &[1], &[]);
        let model = Model::new(&graph);
        let x = Owned::f64(&[1], &[-16_777_217.0]);
        let slope = Owned::f64(&[], &[1.0]);
        let mut y = Owned::zeros(DataType::Float64, &[1]);
        CpuExecutionProvider::new()
            .unwrap()
            .get_kernel(model.graph.node(node), &[], 16)
            .unwrap()
            .execute_prepared(&[x.view(), slope.view()], &mut [y.view_mut()])
            .unwrap();
        assert_eq!(y.to_f64(), vec![-16_777_217.0]);
    }

    #[test]
    fn norm_ops_accept_uninitialized_outputs_and_in_place_aliasing() {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut, Kernel, TensorMut, TensorView};
        use nxrt_ir::{DeviceId, compute_contiguous_strides};
        use std::mem::MaybeUninit;

        let shape = [2usize, 4, 5];
        let strides = compute_contiguous_strides(&shape).unwrap();
        let x_vals: Vec<f32> = (0..40).map(|i| (i as f32 - 20.0) * 0.25).collect();
        let s2 = [1.5f32, -0.5];
        let b2 = [0.25f32, -1.0];
        let s4 = [1.0f32, 2.0, -0.5, 0.75];
        let b4 = [0.1f32, -0.2, 0.3, -0.4];

        for (opset, scale, bias) in [(18u64, &s2[..], &b2[..]), (21u64, &s4[..], &b4[..])] {
            let (graph, node) = model_node(
                "GroupNormalization",
                opset,
                &[&shape, &[scale.len()], &[bias.len()]],
                &shape,
                &[
                    ("num_groups", Attribute::Int(2)),
                    ("epsilon", Attribute::Float(1e-5)),
                ],
            );
            let kernel = CpuExecutionProvider::new()
                .unwrap()
                .get_kernel(graph.node(node), &[], opset)
                .unwrap();

            let s_shape = [scale.len()];
            let s_strides = [1i64];
            let xv = TensorView::new(
                DevicePtr(x_vals.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let sv = TensorView::new(
                DevicePtr(scale.as_ptr().cast()),
                DataType::Float32,
                &s_shape,
                &s_strides,
                DeviceId::cpu(),
            );
            let bv = TensorView::new(
                DevicePtr(bias.as_ptr().cast()),
                DataType::Float32,
                &s_shape,
                &s_strides,
                DeviceId::cpu(),
            );

            let mut uninit = vec![MaybeUninit::<f32>::uninit(); x_vals.len()];
            let y_out = TensorMut::new(
                DevicePtrMut(uninit.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            kernel.execute(&[xv, sv, bv], &mut [y_out]).unwrap();
            let got_uninit: Vec<f32> = uninit
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();

            // In-place alias: `outputs[0]` shares `inputs[0]`'s buffer.
            let mut aliased = x_vals.clone();
            let alias_ptr = aliased.as_mut_ptr();
            let x_alias = TensorView::new(
                DevicePtr(alias_ptr.cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let y_alias = TensorMut::new(
                DevicePtrMut(alias_ptr.cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            kernel.execute(&[x_alias, sv, bv], &mut [y_alias]).unwrap();
            assert_close(&got_uninit, &aliased);
        }

        // InstanceNormalization into MaybeUninit<f32>.
        {
            let (graph, node) = model_node(
                "InstanceNormalization",
                6,
                &[&shape, &[4], &[4]],
                &shape,
                &[("epsilon", Attribute::Float(1e-5))],
            );
            let kernel = CpuExecutionProvider::new()
                .unwrap()
                .get_kernel(graph.node(node), &[], 6)
                .unwrap();
            let s_shape = [4usize];
            let s_strides = [1i64];
            let xv = TensorView::new(
                DevicePtr(x_vals.as_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            let sv = TensorView::new(
                DevicePtr(s4.as_ptr().cast()),
                DataType::Float32,
                &s_shape,
                &s_strides,
                DeviceId::cpu(),
            );
            let bv = TensorView::new(
                DevicePtr(b4.as_ptr().cast()),
                DataType::Float32,
                &s_shape,
                &s_strides,
                DeviceId::cpu(),
            );
            let mut uninit = vec![MaybeUninit::<f32>::uninit(); x_vals.len()];
            let y_out = TensorMut::new(
                DevicePtrMut(uninit.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            kernel.execute(&[xv, sv, bv], &mut [y_out]).unwrap();
            let got: Vec<f32> = uninit
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            assert!(got.iter().all(|v| v.is_finite()));
        }

        // PRelu into MaybeUninit<f32> across scalar, per-channel, last-axis, and multi-axis
        // slopes, plus special values (`-0.0` preserved, `NaN` propagated).
        let x_special: Vec<f32> = [-0.0, 0.0, -2.0, 3.0, f32::NAN, -0.5, 1.5, -4.0]
            .into_iter()
            .cycle()
            .take(40)
            .collect();
        let xv = TensorView::new(
            DevicePtr(x_special.as_ptr().cast()),
            DataType::Float32,
            &shape,
            &strides,
            DeviceId::cpu(),
        );
        let scalar_slope = [0.25f32];
        let chan_slope = [0.1f32, 0.2, 0.3, 0.4];
        let last_slope = [0.1f32, 0.2, 0.3, 0.4, 0.5];
        let multi_slope: Vec<f32> = (0..20).map(|i| 0.05 * (i + 1) as f32).collect();

        for (s_shape, s_vals) in [
            (&[][..], &scalar_slope[..]),
            (&[4, 1][..], &chan_slope[..]),
            (&[5][..], &last_slope[..]),
            (&[4, 5][..], &multi_slope[..]),
        ] {
            let s_strides = compute_contiguous_strides(s_shape).unwrap();
            let sv = TensorView::new(
                DevicePtr(s_vals.as_ptr().cast()),
                DataType::Float32,
                s_shape,
                &s_strides,
                DeviceId::cpu(),
            );
            let mut uninit = vec![MaybeUninit::<f32>::uninit(); x_special.len()];
            let y_out = TensorMut::new(
                DevicePtrMut(uninit.as_mut_ptr().cast()),
                DataType::Float32,
                &shape,
                &strides,
                DeviceId::cpu(),
            );
            super::PReluKernel.execute(&[xv, sv], &mut [y_out]).unwrap();
            let got: Vec<f32> = uninit
                .into_iter()
                .map(|v| unsafe { v.assume_init() })
                .collect();
            assert_eq!(got[0].to_bits(), (-0.0f32).to_bits(), "preserve -0.0");
            assert_eq!(got[1].to_bits(), 0.0f32.to_bits(), "preserve +0.0");
            assert!(got[4].is_nan(), "propagate NaN");
        }
    }

    #[test]
    #[cfg(not(miri))]
    fn parallel_simd_group_instance_and_prelu_match_f64_reference() {
        let (n, c, h, w) = (2usize, 32usize, 17usize, 19usize);
        let spatial = h * w;
        let shape = [n, c, h, w];
        let total = n * c * spatial;
        let x_vals: Vec<f32> = (0..total)
            .map(|i| ((i * 31 % 97) as f32 - 48.0) * 0.0625)
            .collect();
        let scale_c: Vec<f32> = (0..c).map(|i| 0.5 + i as f32 * 0.05).collect();
        let bias_c: Vec<f32> = (0..c).map(|i| -0.5 + i as f32 * 0.03).collect();
        let eps = 1e-5f32;

        // GroupNormalization (opset 21, num_groups = 8, per-channel affine).
        let gn_got = run_norm(
            "GroupNormalization",
            21,
            &[&shape, &[c], &[c]],
            &shape,
            &[
                ("num_groups", Attribute::Int(8)),
                ("epsilon", Attribute::Float(eps)),
            ],
            DataType::Float32,
            &[&x_vals, &scale_c, &bias_c],
        );
        let cpg = c / 8;
        let gsize = cpg * spatial;
        let mut gn_want = vec![0.0f32; total];
        for fg in 0..(n * 8) {
            let g = fg % 8;
            let src = &x_vals[fg * gsize..(fg + 1) * gsize];
            let mean = src.iter().map(|&v| f64::from(v)).sum::<f64>() / gsize as f64;
            let var = src
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                / gsize as f64;
            let inv = 1.0 / (var + f64::from(eps)).sqrt();
            for ch in 0..cpg {
                let chan = g * cpg + ch;
                for s in 0..spatial {
                    let idx = fg * gsize + ch * spatial + s;
                    gn_want[idx] = (((f64::from(x_vals[idx]) - mean) * inv)
                        * f64::from(scale_c[chan])
                        + f64::from(bias_c[chan])) as f32;
                }
            }
        }
        assert_close(&gn_got, &gn_want);

        // InstanceNormalization.
        let in_got = run_norm(
            "InstanceNormalization",
            6,
            &[&shape, &[c], &[c]],
            &shape,
            &[("epsilon", Attribute::Float(eps))],
            DataType::Float32,
            &[&x_vals, &scale_c, &bias_c],
        );
        let mut in_want = vec![0.0f32; total];
        for ic in 0..(n * c) {
            let chan = ic % c;
            let src = &x_vals[ic * spatial..(ic + 1) * spatial];
            let mean = src.iter().map(|&v| f64::from(v)).sum::<f64>() / spatial as f64;
            let var = src
                .iter()
                .map(|&v| {
                    let d = f64::from(v) - mean;
                    d * d
                })
                .sum::<f64>()
                / spatial as f64;
            let inv = 1.0 / (var + f64::from(eps)).sqrt();
            for s in 0..spatial {
                let idx = ic * spatial + s;
                in_want[idx] = (((f64::from(x_vals[idx]) - mean) * inv) * f64::from(scale_c[chan])
                    + f64::from(bias_c[chan])) as f32;
            }
        }
        assert_close(&in_got, &in_want);

        // PRelu per-channel `[c, 1, 1]`.
        let prelu_got = run_norm(
            "PRelu",
            16,
            &[&shape, &[c, 1, 1]],
            &shape,
            &[],
            DataType::Float32,
            &[&x_vals, &scale_c],
        );
        let mut prelu_want = vec![0.0f32; total];
        for ic in 0..(n * c) {
            let s = scale_c[ic % c];
            for o in 0..spatial {
                let idx = ic * spatial + o;
                let v = x_vals[idx];
                prelu_want[idx] = if v >= 0.0 { v } else { v * s };
            }
        }
        assert_eq!(prelu_got, prelu_want);
    }

    #[test]
    fn norm_variance_overflow_and_huge_prefix_empty_f64_prelu_stay_sound() {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut, Kernel, TensorMut, TensorView};
        use nxrt_ir::DeviceId;

        // 1. Variance sum overflows f32 while true variance is finite (~2.13e37):
        //    must fall back to f64 variance instead of collapsing output to bias (0.0).
        let a = f32::from_bits(0x5f35_04f3);
        let b = 2.0f32.powi(51);
        let mut row = Vec::with_capacity(16);
        row.push(a);
        row.push(-a);
        for _ in 0..7 {
            row.push(b);
            row.push(-b);
        }
        let scale = [1.0f32];
        let bias = [0.0f32];
        let got = run_norm(
            "InstanceNormalization",
            6,
            &[&[1, 1, 16], &[1], &[1]],
            &[1, 1, 16],
            &[("epsilon", Attribute::Float(0.0))],
            DataType::Float32,
            &[&row, &scale, &bias],
        );
        assert!(
            got[0].is_finite() && (got[0] - std::f32::consts::SQRT_2 * 2.0).abs() < 1e-3,
            "variance overflow collapsed normalized output: got[0]={}",
            got[0]
        );

        // 2. Float64 PRelu with huge-prefix empty shape `[1 << 62, 4, 0, 4]` must
        //    validate and return Ok(()) without overflowing shape product.
        let empty_shape = [1usize << 62, 4, 0, 4];
        let empty_strides = [0i64, 0, 4, 1];
        let slope_val = [0.25f64];
        let slope_shape: [usize; 0] = [];
        let slope_strides: [i64; 0] = [];
        let mut dummy = [0.0f64; 1];
        let xv = TensorView::new(
            DevicePtr(dummy.as_ptr().cast()),
            DataType::Float64,
            &empty_shape,
            &empty_strides,
            DeviceId::cpu(),
        );
        let sv = TensorView::new(
            DevicePtr(slope_val.as_ptr().cast()),
            DataType::Float64,
            &slope_shape,
            &slope_strides,
            DeviceId::cpu(),
        );
        let mut yv = TensorMut::new(
            DevicePtrMut(dummy.as_mut_ptr().cast()),
            DataType::Float64,
            &empty_shape,
            &empty_strides,
            DeviceId::cpu(),
        );
        super::PReluKernel
            .execute(&[xv, sv], std::slice::from_mut(&mut yv))
            .unwrap();
    }
}
