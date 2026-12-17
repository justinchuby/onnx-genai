//! ONNX `Resize` (opset 10+): N-D nearest, linear, and cubic interpolation.

use std::borrow::Cow;
use std::mem::MaybeUninit;

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, DataType, Node};

use super::{check_arity, to_dense_i64};
use crate::dtype::{
    NumericElem, output_direct_write_eligible_typed, slice_byte_range, to_dense, to_dense_borrowed,
    to_dense_f32_widen, validate_host_output, write_dense,
};
use crate::strided::next_index;

const OP: &str = "Resize";
const MIN_PARALLEL_RESIZE_ELEMENTS: usize = if cfg!(miri) { 64 } else { 16 * 1024 };
const RESIZE_TASK_WORK_ELEMS: usize = if cfg!(miri) { 16 } else { 8 * 1024 };

#[cfg(test)]
static PARALLEL_RESIZE_NATIVE_DISPATCHES: std::sync::atomic::AtomicUsize =
    std::sync::atomic::AtomicUsize::new(0);

#[inline]
fn record_parallel_resize_dispatch(backend: crate::task_runtime::Backend) {
    #[cfg(test)]
    if matches!(backend, crate::task_runtime::Backend::Native) {
        PARALLEL_RESIZE_NATIVE_DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    #[cfg(not(test))]
    let _ = backend;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Nearest,
    Linear,
    Cubic,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CoordinateMode {
    HalfPixel,
    PytorchHalfPixel,
    AlignCorners,
    Asymmetric,
    TfCropAndResize,
    HalfPixelSymmetric,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NearestMode {
    RoundPreferFloor,
    RoundPreferCeil,
    Floor,
    Ceil,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AspectPolicy {
    Stretch,
    NotLarger,
    NotSmaller,
}

pub struct ResizeFactory {
    pub since_version: u32,
}

pub struct ResizeKernel {
    since_version: u32,
    mode: Mode,
    coordinate_mode: CoordinateMode,
    nearest_mode: NearestMode,
    cubic_coeff_a: f64,
    exclude_outside: bool,
    extrapolation_value: f32,
    antialias: bool,
    axes: Option<Vec<i64>>,
    aspect_policy: AspectPolicy,
}

fn unsupported_attribute(name: &str, value: &str, expected: &str) -> EpError {
    EpError::KernelFailed(format!(
        "{OP}: WHAT: unsupported {name} {value:?}. WHY: this value is not implemented by the \
         native CPU kernel. HOW: use one of {expected}, or route this node to another EP."
    ))
}

impl KernelFactory for ResizeFactory {
    fn create(&self, node: &Node, _shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(self.parse(node)?))
    }
}

impl ResizeFactory {
    /// Parse the ONNX sampling attributes for a CPU or device kernel.
    pub fn parse(&self, node: &Node) -> Result<ResizeKernel> {
        let mode = match node
            .attr("mode")
            .and_then(Attribute::as_str)
            .unwrap_or("nearest")
        {
            "nearest" => Mode::Nearest,
            "linear" => Mode::Linear,
            "cubic" => Mode::Cubic,
            other => {
                return Err(unsupported_attribute(
                    "mode",
                    other,
                    "nearest, linear, or cubic",
                ));
            }
        };
        let coordinate_default = if self.since_version == 10 {
            "asymmetric"
        } else {
            "half_pixel"
        };
        let coordinate_mode = match node
            .attr("coordinate_transformation_mode")
            .and_then(Attribute::as_str)
            .unwrap_or(coordinate_default)
        {
            "half_pixel" => CoordinateMode::HalfPixel,
            "pytorch_half_pixel" => CoordinateMode::PytorchHalfPixel,
            "align_corners" => CoordinateMode::AlignCorners,
            "asymmetric" => CoordinateMode::Asymmetric,
            "tf_crop_and_resize" => CoordinateMode::TfCropAndResize,
            "half_pixel_symmetric" => CoordinateMode::HalfPixelSymmetric,
            other => {
                return Err(unsupported_attribute(
                    "coordinate_transformation_mode",
                    other,
                    "half_pixel, pytorch_half_pixel, align_corners, asymmetric, \
                     tf_crop_and_resize, or half_pixel_symmetric",
                ));
            }
        };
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
                return Err(unsupported_attribute(
                    "nearest_mode",
                    other,
                    "round_prefer_floor, round_prefer_ceil, floor, or ceil",
                ));
            }
        };
        let aspect_policy = match node
            .attr("keep_aspect_ratio_policy")
            .and_then(Attribute::as_str)
            .unwrap_or("stretch")
        {
            "stretch" => AspectPolicy::Stretch,
            "not_larger" => AspectPolicy::NotLarger,
            "not_smaller" => AspectPolicy::NotSmaller,
            other => {
                return Err(unsupported_attribute(
                    "keep_aspect_ratio_policy",
                    other,
                    "stretch, not_larger, or not_smaller",
                ));
            }
        };

        Ok(ResizeKernel {
            since_version: self.since_version,
            mode,
            coordinate_mode,
            nearest_mode,
            cubic_coeff_a: node
                .attr("cubic_coeff_a")
                .and_then(Attribute::as_float)
                .unwrap_or(-0.75) as f64,
            exclude_outside: node
                .attr("exclude_outside")
                .and_then(Attribute::as_int)
                .unwrap_or(0)
                != 0,
            extrapolation_value: node
                .attr("extrapolation_value")
                .and_then(Attribute::as_float)
                .unwrap_or(0.0),
            antialias: node
                .attr("antialias")
                .and_then(Attribute::as_int)
                .unwrap_or(0)
                != 0,
            axes: node
                .attr("axes")
                .and_then(Attribute::as_ints)
                .map(<[i64]>::to_vec),
            aspect_policy,
        })
    }
}

fn normalize_axes(raw: Option<&[i64]>, rank: usize) -> Result<Vec<usize>> {
    let Some(raw) = raw.filter(|axes| !axes.is_empty()) else {
        return Ok((0..rank).collect());
    };
    let mut axes = Vec::with_capacity(raw.len());
    for &axis in raw {
        let Some(normalized) = super::try_resolve_axis(axis, rank) else {
            return Err(EpError::KernelFailed(format!(
                "{OP}: WHAT: axis {axis} is out of range for rank {rank}. \
                 WHY: every resize axis must identify an input dimension. \
                 HOW: use axes in [-{rank}, {rank})."
            )));
        };
        if axes.contains(&normalized) {
            return Err(EpError::KernelFailed(format!(
                "{OP}: WHAT: axis {axis} appears more than once. \
                 WHY: Resize axes must be unique. HOW: remove the duplicate axis."
            )));
        }
        axes.push(normalized);
    }
    Ok(axes)
}

fn checked_numel(shape: &[usize], what: &str) -> Result<usize> {
    shape.iter().try_fold(1usize, |n, &dim| {
        n.checked_mul(dim).ok_or_else(|| {
            EpError::KernelFailed(format!(
                "{OP}: WHAT: {what} shape {shape:?} overflows usize. \
                 WHY: its element count is not addressable. HOW: use smaller extents."
            ))
        })
    })
}

fn contiguous_strides(shape: &[usize]) -> Result<Vec<usize>> {
    let mut strides = vec![1usize; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1]
            .checked_mul(shape[axis + 1])
            .ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "{OP}: shape {shape:?} overflows while computing strides"
                ))
            })?;
    }
    Ok(strides)
}

fn round_aspect_extent(input: usize, numerator: usize, denominator: usize) -> Result<usize> {
    let product = (input as u128)
        .checked_mul(numerator as u128)
        .ok_or_else(|| EpError::KernelFailed(format!("{OP}: aspect-ratio extent overflow")))?;
    let denominator = denominator as u128;
    usize::try_from((product + denominator / 2) / denominator).map_err(|_| {
        EpError::KernelFailed(format!("{OP}: aspect-ratio output extent exceeds usize"))
    })
}

impl ResizeKernel {
    fn validate_output_shape(
        &self,
        input_shape: &[usize],
        output_shape: &[usize],
        axes: &[usize],
        scales: Option<&[f32]>,
        sizes: Option<&[i64]>,
    ) -> Result<Vec<f64>> {
        if output_shape.len() != input_shape.len() {
            return Err(EpError::KernelFailed(format!(
                "{OP}: WHAT: output rank {} does not match input rank {}. \
                 WHY: Resize preserves rank. HOW: allocate an output with rank {}.",
                output_shape.len(),
                input_shape.len(),
                input_shape.len()
            )));
        }
        let mut expected = input_shape.to_vec();
        let mut effective_scales = vec![1.0f64; input_shape.len()];
        if let Some(scales) = scales {
            if self.aspect_policy != AspectPolicy::Stretch {
                return Err(EpError::KernelFailed(format!(
                    "{OP}: WHAT: scales were supplied with keep_aspect_ratio_policy other \
                         than \"stretch\". WHY: ONNX permits aspect-ratio policies only with \
                         sizes. HOW: use sizes or set keep_aspect_ratio_policy=\"stretch\"."
                )));
            }
            for (&axis, &scale) in axes.iter().zip(scales) {
                if !scale.is_finite() || scale <= 0.0 {
                    return Err(EpError::KernelFailed(format!(
                        "{OP}: WHAT: scale {scale} for axis {axis} is not positive and finite. \
                         WHY: ONNX Resize scales must be > 0. HOW: provide a positive finite scale."
                    )));
                }
                let extent = (input_shape[axis] as f64) * f64::from(scale);
                if extent > usize::MAX as f64 {
                    return Err(EpError::KernelFailed(format!(
                        "{OP}: WHAT: scale {scale} makes axis {axis} exceed usize. \
                         WHY: the output extent is not addressable. HOW: use a smaller scale."
                    )));
                }
                expected[axis] = extent.floor() as usize;
                effective_scales[axis] = f64::from(scale);
            }
        } else if let Some(sizes) = sizes {
            let requested = sizes
                .iter()
                .enumerate()
                .map(|(index, &size)| {
                    usize::try_from(size)
                        .ok()
                        .filter(|&size| size > 0)
                        .ok_or_else(|| {
                            EpError::KernelFailed(format!(
                                "{OP}: WHAT: size {size} at position {index} is not positive. \
                             WHY: ONNX Resize sizes must be > 0. HOW: provide positive sizes."
                            ))
                        })
                })
                .collect::<Result<Vec<_>>>()?;
            match self.aspect_policy {
                AspectPolicy::Stretch => {
                    for (&axis, &size) in axes.iter().zip(&requested) {
                        expected[axis] = size;
                        effective_scales[axis] = if input_shape[axis] == 0 {
                            1.0
                        } else {
                            size as f64 / input_shape[axis] as f64
                        };
                    }
                }
                policy => {
                    if axes.is_empty() {
                        return Err(EpError::KernelFailed(format!(
                            "{OP}: aspect-ratio policy requires at least one resize axis"
                        )));
                    }
                    if axes.iter().any(|&axis| input_shape[axis] == 0) {
                        return Err(EpError::KernelFailed(format!(
                            "{OP}: WHAT: aspect-ratio resize has a zero input extent. \
                             WHY: the common scale would divide by zero. \
                             HOW: use non-empty resized dimensions."
                        )));
                    }
                    let (numerator, denominator) = axes
                        .iter()
                        .zip(&requested)
                        .map(|(&axis, &size)| (size, input_shape[axis]))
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
                    for &axis in axes {
                        expected[axis] =
                            round_aspect_extent(input_shape[axis], numerator, denominator)?;
                        effective_scales[axis] = common_scale;
                    }
                }
            }
        }
        if expected != output_shape {
            return Err(EpError::KernelFailed(format!(
                "{OP}: WHAT: output shape {output_shape:?} does not match the shape {expected:?} \
                 requested by scales/sizes. WHY: the executor buffer and Resize geometry disagree. \
                 HOW: run ONNX shape inference or allocate the requested output shape."
            )));
        }
        Ok(effective_scales)
    }

    fn coordinate(
        &self,
        output_index: usize,
        input_size: usize,
        output_size: usize,
        scale: f64,
        roi_start: f64,
        roi_end: f64,
    ) -> f64 {
        let x = output_index as f64;
        match self.coordinate_mode {
            CoordinateMode::HalfPixel => (x + 0.5) / scale - 0.5,
            CoordinateMode::PytorchHalfPixel => {
                if output_size > 1 {
                    (x + 0.5) / scale - 0.5
                } else {
                    0.0
                }
            }
            CoordinateMode::AlignCorners => {
                if output_size <= 1 {
                    0.0
                } else {
                    x * (input_size.saturating_sub(1)) as f64
                        / (output_size.saturating_sub(1)) as f64
                }
            }
            CoordinateMode::Asymmetric => x / scale,
            CoordinateMode::TfCropAndResize => {
                let input_span = input_size.saturating_sub(1) as f64;
                if output_size > 1 {
                    let last = (output_size - 1) as f64;
                    if x == 0.0 {
                        roi_start * input_span
                    } else if x == last {
                        roi_end * input_span
                    } else {
                        let t = x / last;
                        ((1.0 - t) * roi_start + t * roi_end) * input_span
                    }
                } else {
                    (0.5 * roi_start + 0.5 * roi_end) * input_span
                }
            }
            CoordinateMode::HalfPixelSymmetric => {
                let exact_output = input_size as f64 * scale;
                let adjustment = if exact_output == 0.0 {
                    0.0
                } else {
                    output_size as f64 / exact_output
                };
                let offset = input_size as f64 * 0.5 * (1.0 - adjustment);
                offset + (x + 0.5) / scale - 0.5
            }
        }
    }

    fn nearest_index(&self, coordinate: f64, size: usize) -> usize {
        let floor = coordinate.floor();
        let fraction = coordinate - floor;
        let index = match self.nearest_mode {
            NearestMode::RoundPreferFloor => {
                if fraction <= 0.5 {
                    floor
                } else {
                    floor + 1.0
                }
            }
            NearestMode::RoundPreferCeil => {
                if fraction < 0.5 {
                    floor
                } else {
                    floor + 1.0
                }
            }
            NearestMode::Floor => floor,
            NearestMode::Ceil => coordinate.ceil(),
        };
        index.clamp(0.0, size.saturating_sub(1) as f64) as usize
    }

    fn cubic_weight(&self, distance: f64) -> f64 {
        let x = distance.abs();
        if x <= 1.0 {
            (self.cubic_coeff_a + 2.0) * x.powi(3) - (self.cubic_coeff_a + 3.0) * x.powi(2) + 1.0
        } else if x < 2.0 {
            self.cubic_coeff_a * x.powi(3) - 5.0 * self.cubic_coeff_a * x.powi(2)
                + 8.0 * self.cubic_coeff_a * x
                - 4.0 * self.cubic_coeff_a
        } else {
            0.0
        }
    }

    fn axis_samples(&self, coordinate: f64, size: usize, scale: f64) -> Result<Vec<(usize, f64)>> {
        match self.mode {
            Mode::Nearest => Ok(vec![(self.nearest_index(coordinate, size), 1.0)]),
            Mode::Linear => {
                if self.antialias && scale < 1.0 {
                    return self.antialias_samples(coordinate, size, scale, 1.0, |x| {
                        (1.0 - x.abs()).clamp(0.0, 1.0)
                    });
                }
                let low = coordinate.floor() as i64;
                let fraction = coordinate - low as f64;
                if fraction == 0.0 || !fraction.is_finite() {
                    Ok(vec![(low.clamp(0, size as i64 - 1) as usize, 1.0)])
                } else {
                    Ok(vec![
                        (low.clamp(0, size as i64 - 1) as usize, 1.0 - fraction),
                        (
                            low.saturating_add(1).clamp(0, size as i64 - 1) as usize,
                            fraction,
                        ),
                    ])
                }
            }
            Mode::Cubic => {
                if self.antialias && scale < 1.0 {
                    return self.antialias_samples(coordinate, size, scale, 2.0, |x| {
                        self.cubic_weight(x)
                    });
                }
                let base = coordinate.floor() as i64;
                let mut samples = Vec::with_capacity(4);
                let mut sum = 0.0;
                for offset in -1..=2 {
                    let index = base.saturating_add(offset);
                    let mut weight = self.cubic_weight(coordinate - index as f64);
                    if self.exclude_outside && (index < 0 || index >= size as i64) {
                        weight = 0.0;
                    }
                    sum += weight;
                    samples.push((index.clamp(0, size as i64 - 1) as usize, weight));
                }
                if self.exclude_outside && sum != 0.0 {
                    for (_, weight) in &mut samples {
                        *weight /= sum;
                    }
                }
                Ok(samples)
            }
        }
    }

    /// ONNX opset 18+ antialiasing filter (`_linear_coeffs_antialias` /
    /// `_cubic_coeffs_antialias` in ONNX reference `op_resize.py`).
    fn antialias_samples(
        &self,
        coordinate: f64,
        size: usize,
        scale: f64,
        base_radius: f64,
        kernel: impl Fn(f64) -> f64,
    ) -> Result<Vec<(usize, f64)>> {
        let floor = coordinate.floor() as i64;
        let frac = coordinate - floor as f64;
        let (ratio, base) = if frac == 0.0 {
            (1.0, floor.saturating_sub(1))
        } else {
            (frac, floor)
        };
        let start = (-base_radius / scale).floor() as i64 + 1;
        let end = 2_i64.saturating_sub(start);
        let max_index = size as i64 - 1;
        let tap_count = usize::try_from(end.saturating_sub(start).max(0)).map_err(|_| {
            EpError::KernelFailed(format!(
                "{OP}: antialias filter window ({start}..{end}) for scale={scale} exceeds addressable capacity"
            ))
        })?;
        // Only allocate up to the distinct clamped input indices (`size`) rather
        // than the raw filter width when downsampling extreme extents, and fail
        // cleanly via `try_reserve` if the requested table cannot fit in memory.
        let reserve = tap_count.min(size).min(1024);
        let mut samples: Vec<(usize, f64)> = Vec::new();
        samples.try_reserve(reserve).map_err(|err| {
            EpError::KernelFailed(format!(
                "{OP}: cannot allocate antialias filter taps ({tap_count} taps for scale={scale}): {err}"
            ))
        })?;
        let mut sum = 0.0;
        for i in start..end {
            let index = base.saturating_add(i);
            if self.exclude_outside && (index < 0 || index > max_index) {
                continue;
            }
            let arg = (i as f64 - ratio) * scale;
            let weight = kernel(arg);
            if weight == 0.0 {
                continue;
            }
            sum += weight;
            let clamped = index.clamp(0, max_index) as usize;
            if let Some(last) = samples.last_mut()
                && last.0 == clamped
            {
                last.1 += weight;
            } else {
                samples.try_reserve(1).map_err(|err| {
                    EpError::KernelFailed(format!(
                        "{OP}: cannot grow antialias filter taps ({} taps): {err}",
                        samples.len() + 1
                    ))
                })?;
                samples.push((clamped, weight));
            }
        }
        if sum != 0.0 {
            for (_, weight) in &mut samples {
                *weight /= sum;
            }
        } else if samples.is_empty() {
            samples.push((0, 0.0));
        }
        Ok(samples)
    }

    fn separable_interpolate(
        mut current: Vec<f64>,
        input_shape: &[usize],
        output_shape: &[usize],
        sample_maps: &[Vec<Vec<(usize, f64)>>],
        outside_maps: &[Vec<bool>],
        extrapolation_value: f64,
    ) -> Result<Vec<f64>> {
        let rank = input_shape.len();
        let mut shape = input_shape.to_vec();

        // Process shrinking axes before expanding axes (ordered by ascending
        // out_dim / in_dim ratio) so mixed shrink+expand resizes never allocate
        // an unnecessarily huge intermediate buffer.
        let mut axis_order: Vec<usize> = (0..rank).collect();
        axis_order.sort_by(|&a, &b| {
            let lhs = (output_shape[a] as u128) * (input_shape[b] as u128);
            let rhs = (output_shape[b] as u128) * (input_shape[a] as u128);
            lhs.cmp(&rhs).then_with(|| a.cmp(&b))
        });

        for axis in axis_order {
            let in_dim = shape[axis];
            let out_dim = output_shape[axis];
            let axis_map = &sample_maps[axis];
            let is_identity = in_dim == out_dim
                && axis_map.iter().enumerate().all(|(idx, taps)| {
                    taps.len() == 1 && taps[0].0 == idx && (taps[0].1 - 1.0).abs() == 0.0
                });
            if is_identity {
                continue;
            }
            let outer = checked_numel(&shape[..axis], "intermediate outer")?;
            let inner = checked_numel(&shape[axis + 1..], "intermediate inner")?;
            let mut next_shape = shape.clone();
            next_shape[axis] = out_dim;
            let next_len = checked_numel(&next_shape, "intermediate")?;
            let mut next = Vec::<f64>::new();
            next.try_reserve_exact(next_len).map_err(|err| {
                EpError::KernelFailed(format!(
                    "{OP}: WHAT: cannot allocate intermediate buffer of {next_len} f64 elements \
                     for shape {next_shape:?} ({err}). WHY: Resize intermediate exceeds available \
                     memory. HOW: reduce resized dimensions."
                ))
            })?;
            next.resize(next_len, 0.0);
            let in_slab = in_dim * inner;
            let out_slab = out_dim * inner;
            let process_outer = |o: usize, dst_slab: &mut [f64]| {
                let src_base = o * in_slab;
                for (out_idx, taps) in axis_map.iter().enumerate() {
                    let dst_slice = &mut dst_slab[out_idx * inner..][..inner];
                    for &(in_idx, weight) in taps {
                        let src_slice = &current[src_base + in_idx * inner..][..inner];
                        for (dst, &src) in dst_slice.iter_mut().zip(src_slice) {
                            *dst += src * weight;
                        }
                    }
                }
            };
            if outer >= 2
                && next_len >= MIN_PARALLEL_RESIZE_ELEMENTS
                && crate::task_runtime::caller_has_standard_fp_mode()
            {
                let min_outer = (RESIZE_TASK_WORK_ELEMS / out_slab.max(1)).clamp(1, outer);
                if outer / min_outer >= 2 {
                    let backend = crate::task_runtime::chunk_runs_mut(
                        &mut next,
                        out_slab,
                        min_outer,
                        |start_o, dst_run| {
                            let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                            for (local_o, dst_slab) in dst_run.chunks_exact_mut(out_slab).enumerate()
                            {
                                process_outer(start_o + local_o, dst_slab);
                            }
                        },
                    );
                    record_parallel_resize_dispatch(backend);
                } else {
                    for (o, dst_slab) in next.chunks_exact_mut(out_slab).enumerate() {
                        process_outer(o, dst_slab);
                    }
                }
            } else {
                for (o, dst_slab) in next.chunks_exact_mut(out_slab).enumerate() {
                    process_outer(o, dst_slab);
                }
            }
            current = next;
            shape = next_shape;
        }

        let has_outside = outside_maps
            .iter()
            .any(|axis_out| axis_out.iter().any(|&v| v));
        if !has_outside {
            return Ok(current);
        }
        let mut output_index = vec![0usize; rank];
        let total = current.len();
        for (linear_index, slot) in current.iter_mut().enumerate() {
            let outside = (0..rank).any(|axis| outside_maps[axis][output_index[axis]]);
            if outside {
                *slot = extrapolation_value;
            }
            if linear_index + 1 < total {
                next_index(output_shape, &mut output_index);
            }
        }
        Ok(current)
    }

    fn weighted_sample_nd<T: Copy>(
        input: &[T],
        to_f64: impl Copy + Fn(T) -> f64,
        strides: &[usize],
        row_samples: &[&[(usize, f64)]],
        x_taps: &[(usize, f64)],
        last_stride: usize,
        axis: usize,
        offset: usize,
        weight: f64,
    ) -> f64 {
        if axis == row_samples.len() {
            return x_taps
                .iter()
                .map(|&(ix, wx)| to_f64(input[offset + ix * last_stride]) * (weight * wx))
                .sum();
        }
        row_samples[axis]
            .iter()
            .map(|&(index, axis_weight)| {
                Self::weighted_sample_nd(
                    input,
                    to_f64,
                    strides,
                    row_samples,
                    x_taps,
                    last_stride,
                    axis + 1,
                    offset + index * strides[axis],
                    weight * axis_weight,
                )
            })
            .sum()
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_nearest_into<T: Copy + Send + Sync>(
        input: &[T],
        input_strides: &[usize],
        output_shape: &[usize],
        output_numel: usize,
        sample_maps: &[Vec<Vec<(usize, f64)>>],
        outside_maps: &[Vec<bool>],
        extrapolation_value: T,
        dst: &mut [MaybeUninit<T>],
    ) {
        let rank = output_shape.len();
        if rank == 0 {
            dst[0].write(input[0]);
            return;
        }
        let last_axis = rank - 1;
        let last_dim = output_shape[last_axis];
        let outer_rows = output_numel / last_dim;
        let last_outside = &outside_maps[last_axis];
        let last_has_outside = last_outside.iter().any(|&v| v);
        let last_samples = &sample_maps[last_axis];
        let last_stride = input_strides[last_axis];

        if outer_rows == 1 {
            let mut row_base = 0usize;
            for axis in 0..last_axis {
                if outside_maps[axis][0] {
                    for slot in dst.iter_mut() {
                        slot.write(extrapolation_value);
                    }
                    return;
                }
                row_base += sample_maps[axis][0][0].0 * input_strides[axis];
            }
            let fill_span = |start_w: usize, run: &mut [MaybeUninit<T>]| {
                if last_has_outside {
                    for (local_w, slot) in run.iter_mut().enumerate() {
                        let ow = start_w + local_w;
                        slot.write(if last_outside[ow] {
                            extrapolation_value
                        } else {
                            input[row_base + last_samples[ow][0].0 * last_stride]
                        });
                    }
                } else {
                    for (local_w, slot) in run.iter_mut().enumerate() {
                        let ow = start_w + local_w;
                        slot.write(input[row_base + last_samples[ow][0].0 * last_stride]);
                    }
                }
            };
            if last_dim >= MIN_PARALLEL_RESIZE_ELEMENTS {
                let min_elems = RESIZE_TASK_WORK_ELEMS.clamp(1, last_dim);
                if last_dim / min_elems >= 2 {
                    let backend = crate::task_runtime::chunk_runs_mut(dst, 1, min_elems, fill_span);
                    record_parallel_resize_dispatch(backend);
                    return;
                }
            }
            fill_span(0, dst);
            return;
        }

        let cached_x_off: Option<Vec<usize>> = (last_dim <= 65_536).then(|| {
            (0..last_dim)
                .map(|ow| {
                    if last_outside[ow] {
                        0
                    } else {
                        last_samples[ow][0].0 * last_stride
                    }
                })
                .collect()
        });

        let fill_row = |row_idx: usize, row_dst: &mut [MaybeUninit<T>]| {
            let mut rem = row_idx;
            let mut row_base = 0usize;
            for axis in (0..last_axis).rev() {
                let c = rem % output_shape[axis];
                rem /= output_shape[axis];
                if outside_maps[axis][c] {
                    for slot in row_dst.iter_mut() {
                        slot.write(extrapolation_value);
                    }
                    return;
                }
                row_base += sample_maps[axis][c][0].0 * input_strides[axis];
            }
            if let Some(x_off) = cached_x_off.as_deref() {
                if last_has_outside {
                    for (ow, slot) in row_dst.iter_mut().enumerate() {
                        slot.write(if last_outside[ow] {
                            extrapolation_value
                        } else {
                            input[row_base + x_off[ow]]
                        });
                    }
                } else {
                    for (ow, slot) in row_dst.iter_mut().enumerate() {
                        slot.write(input[row_base + x_off[ow]]);
                    }
                }
            } else if last_has_outside {
                for (ow, slot) in row_dst.iter_mut().enumerate() {
                    slot.write(if last_outside[ow] {
                        extrapolation_value
                    } else {
                        input[row_base + last_samples[ow][0].0 * last_stride]
                    });
                }
            } else {
                for (ow, slot) in row_dst.iter_mut().enumerate() {
                    slot.write(input[row_base + last_samples[ow][0].0 * last_stride]);
                }
            }
        };

        if output_numel >= MIN_PARALLEL_RESIZE_ELEMENTS {
            let min_rows = (RESIZE_TASK_WORK_ELEMS / last_dim.max(1)).clamp(1, outer_rows);
            if outer_rows / min_rows >= 2 {
                let backend = crate::task_runtime::chunk_runs_mut(
                    dst,
                    last_dim,
                    min_rows,
                    |start_r, run| {
                        for (local_r, row_dst) in run.chunks_exact_mut(last_dim).enumerate() {
                            fill_row(start_r + local_r, row_dst);
                        }
                    },
                );
                record_parallel_resize_dispatch(backend);
                return;
            }
        }
        for (r, row_dst) in dst.chunks_exact_mut(last_dim).enumerate() {
            fill_row(r, row_dst);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_weighted_into<T: Copy + Send + Sync>(
        input: &[T],
        to_f64: impl Copy + Fn(T) -> f64 + Sync,
        from_f64: impl Copy + Fn(f64) -> T + Sync,
        input_strides: &[usize],
        output_shape: &[usize],
        output_numel: usize,
        sample_maps: &[Vec<Vec<(usize, f64)>>],
        outside_maps: &[Vec<bool>],
        extrapolation_value: T,
        dst: &mut [MaybeUninit<T>],
    ) {
        let rank = output_shape.len();
        if rank == 0 {
            dst[0].write(input[0]);
            return;
        }
        let last_axis = rank - 1;
        let last_dim = output_shape[last_axis];
        let outer_rows = output_numel / last_dim;
        let last_outside = &outside_maps[last_axis];
        let last_all_outside = last_outside.iter().all(|&v| v);
        if last_all_outside {
            for slot in dst.iter_mut() {
                slot.write(extrapolation_value);
            }
            return;
        }
        let last_has_outside = last_outside.iter().any(|&v| v);
        let last_samples = &sample_maps[last_axis];
        let last_stride = input_strides[last_axis];

        let fill_rows = |start_r: usize, run: &mut [MaybeUninit<T>]| {
            let mut row_samples: Vec<&[(usize, f64)]> = vec![&[]; last_axis];
            for (local_r, row_dst) in run.chunks_exact_mut(last_dim).enumerate() {
                let mut rem = start_r + local_r;
                let mut row_outside = false;
                for axis in (0..last_axis).rev() {
                    let c = rem % output_shape[axis];
                    rem /= output_shape[axis];
                    if outside_maps[axis][c] {
                        row_outside = true;
                    } else {
                        row_samples[axis] = &sample_maps[axis][c];
                    }
                }
                if row_outside {
                    for slot in row_dst.iter_mut() {
                        slot.write(extrapolation_value);
                    }
                    continue;
                }

                // Fast path for 1D or 2D-spatial resize where all axes before
                // `rank - 2` have a single tap (e.g. `[N, C, H, W]` bilinear/bicubic).
                let single_outer_prefix =
                    last_axis == 0 || row_samples[..last_axis.saturating_sub(1)].iter().all(|s| s.len() == 1);
                if single_outer_prefix && last_axis >= 1 {
                    let mut outer_off = 0usize;
                    let mut outer_w = 1.0f64;
                    for axis in 0..last_axis - 1 {
                        let (idx, w) = row_samples[axis][0];
                        outer_off += idx * input_strides[axis];
                        outer_w *= w;
                    }
                    let y_axis = last_axis - 1;
                    let y_taps = row_samples[y_axis];
                    let y_stride = input_strides[y_axis];
                    if last_stride == 1 && !last_has_outside {
                        for (ow, slot) in row_dst.iter_mut().enumerate() {
                            let x_taps = &last_samples[ow];
                            let mut total = -0.0f64;
                            for &(iy, wy) in y_taps {
                                let row_y = outer_off + iy * y_stride;
                                let w_y = outer_w * wy;
                                let mut row_acc = -0.0f64;
                                for &(ix, wx) in x_taps {
                                    row_acc += to_f64(input[row_y + ix]) * (w_y * wx);
                                }
                                total += row_acc;
                            }
                            slot.write(from_f64(total));
                        }
                    } else {
                        for (ow, slot) in row_dst.iter_mut().enumerate() {
                            if last_outside[ow] {
                                slot.write(extrapolation_value);
                                continue;
                            }
                            let x_taps = &last_samples[ow];
                            let mut total = -0.0f64;
                            for &(iy, wy) in y_taps {
                                let row_y = outer_off + iy * y_stride;
                                let w_y = outer_w * wy;
                                let mut row_acc = -0.0f64;
                                for &(ix, wx) in x_taps {
                                    row_acc +=
                                        to_f64(input[row_y + ix * last_stride]) * (w_y * wx);
                                }
                                total += row_acc;
                            }
                            slot.write(from_f64(total));
                        }
                    }
                } else {
                    // Exact per-axis recursive grouping for arbitrary N-D multi-axis
                    // resize (O(rank) stack space, zero Cartesian product allocation,
                    // bit-identical reduction order to nested axis summation).
                    for (ow, slot) in row_dst.iter_mut().enumerate() {
                        if last_outside[ow] {
                            slot.write(extrapolation_value);
                            continue;
                        }
                        let x_taps = &last_samples[ow];
                        let total = Self::weighted_sample_nd(
                            input,
                            to_f64,
                            input_strides,
                            &row_samples,
                            x_taps,
                            last_stride,
                            0,
                            0,
                            1.0,
                        );
                        slot.write(from_f64(total));
                    }
                }
            }
        };

        if outer_rows >= 2
            && output_numel >= MIN_PARALLEL_RESIZE_ELEMENTS
            && crate::task_runtime::caller_has_standard_fp_mode()
        {
            let min_rows = (RESIZE_TASK_WORK_ELEMS / last_dim.max(1)).clamp(1, outer_rows);
            if outer_rows / min_rows >= 2 {
                let backend = crate::task_runtime::chunk_runs_mut(
                    dst,
                    last_dim,
                    min_rows,
                    |start_r, run| {
                        let _fp_guard = crate::task_runtime::StandardFpModeGuard::enter();
                        fill_rows(start_r, run);
                    },
                );
                record_parallel_resize_dispatch(backend);
                return;
            }
        }
        fill_rows(0, dst);
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_typed<T>(
        &self,
        input_view: &TensorView,
        output_mut: &mut TensorMut,
        input_strides: &[usize],
        output_numel: usize,
        sample_maps: &[Vec<Vec<(usize, f64)>>],
        outside_maps: &[Vec<bool>],
        extrapolation_value: T,
        to_f64: impl Copy + Fn(T) -> f64 + Sync,
        from_f64: impl Copy + Fn(f64) -> T + Sync,
    ) -> Result<()>
    where
        T: NumericElem + Copy + Send + Sync,
    {
        if self.mode != Mode::Nearest && self.antialias {
            // Materialize the single f64 working buffer once (for Float64 this
            // avoids double-copying strided inputs), then release the input view
            // before checking direct output eligibility.
            let input_f64 = if T::DTYPE == DataType::Float64 {
                to_dense::<f64>(input_view)?
            } else {
                let input = to_dense_borrowed::<T>(OP, input_view)?;
                let mut buf = Vec::<f64>::new();
                buf.try_reserve_exact(input.len()).map_err(|err| {
                    EpError::KernelFailed(format!(
                        "{OP}: WHAT: cannot allocate {} f64 input elements ({err}). \
                         WHY: Resize antialias buffer exceeds available memory. \
                         HOW: reduce input dimensions.",
                        input.len()
                    ))
                })?;
                buf.extend(input.iter().map(|&v| to_f64(v)));
                buf
            };
            let output_f64 = Self::separable_interpolate(
                input_f64,
                input_view.shape,
                output_mut.shape,
                sample_maps,
                outside_maps,
                f64::from(self.extrapolation_value),
            )?;
            // `input_view` is no longer read after `separable_interpolate`, so
            // any aligned contiguous host output can be written directly.
            if output_direct_write_eligible_typed::<T>(output_mut, output_numel, &[]) {
                // SAFETY: `output_direct_write_eligible_typed` proved aligned,
                // contiguous host storage of `output_numel` `T`s.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        output_mut.data_ptr_mut::<MaybeUninit<T>>(),
                        output_numel,
                    )
                };
                for (slot, val) in dst.iter_mut().zip(output_f64) {
                    slot.write(from_f64(val));
                }
                return Ok(());
            }
            let staged: Vec<T> = output_f64.into_iter().map(from_f64).collect();
            return write_dense::<T>(output_mut, &staged);
        }

        let input = to_dense_borrowed::<T>(OP, input_view)?;
        let src_range = match &input {
            Cow::Borrowed(slice) => Some(slice_byte_range(slice)),
            Cow::Owned(_) => None,
        };
        let direct =
            output_direct_write_eligible_typed::<T>(output_mut, output_numel, src_range.as_slice());

        if direct {
            // SAFETY: `output_direct_write_eligible_typed` proved aligned,
            // contiguous host storage of `output_numel` `T`s disjoint from `input`.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    output_mut.data_ptr_mut::<MaybeUninit<T>>(),
                    output_numel,
                )
            };
            if self.mode == Mode::Nearest {
                Self::execute_nearest_into(
                    &input,
                    input_strides,
                    output_mut.shape,
                    output_numel,
                    sample_maps,
                    outside_maps,
                    extrapolation_value,
                    dst,
                );
            } else {
                Self::execute_weighted_into(
                    &input,
                    to_f64,
                    from_f64,
                    input_strides,
                    output_mut.shape,
                    output_numel,
                    sample_maps,
                    outside_maps,
                    extrapolation_value,
                    dst,
                );
            }
            return Ok(());
        }

        let mut staged = Vec::<T>::new();
        staged.try_reserve_exact(output_numel).map_err(|err| {
            EpError::KernelFailed(format!(
                "{OP}: WHAT: cannot allocate {output_numel} output elements ({err}). \
                 WHY: Resize output exceeds available memory. HOW: reduce output dimensions."
            ))
        })?;
        let dst = &mut staged.spare_capacity_mut()[..output_numel];
        if self.mode == Mode::Nearest {
            Self::execute_nearest_into(
                &input,
                input_strides,
                output_mut.shape,
                output_numel,
                sample_maps,
                outside_maps,
                extrapolation_value,
                dst,
            );
        } else {
            Self::execute_weighted_into(
                &input,
                to_f64,
                from_f64,
                input_strides,
                output_mut.shape,
                output_numel,
                sample_maps,
                outside_maps,
                extrapolation_value,
                dst,
            );
        }
        // SAFETY: both `execute_*_into` helpers initialize all `output_numel` slots.
        unsafe { staged.set_len(output_numel) };
        drop(input);
        write_dense::<T>(output_mut, &staged)
    }
}

/// Validated per-axis samples shared by CPU execution and GPU upload.
pub struct ResizeSamplingTables {
    pub sample_maps: Vec<Vec<Vec<(usize, f64)>>>,
    pub outside_maps: Vec<Vec<bool>>,
    pub nearest: bool,
    pub extrapolation: f32,
}

impl ResizeKernel {
    /// Compute ONNX sampling coordinates and weights without reading X data.
    pub fn sampling_tables(
        &self,
        inputs: &[TensorView],
        output_shape: &[usize],
    ) -> Result<ResizeSamplingTables> {
        if self.since_version == 10 {
            if inputs.len() != 2 {
                return Err(EpError::KernelFailed(format!(
                    "{OP}: expected X and scales for opset 10"
                )));
            }
        } else if !(1..=4).contains(&inputs.len()) {
            return Err(EpError::KernelFailed(format!(
                "{OP}: expected up to four input slots"
            )));
        }

        let axes = normalize_axes(self.axes.as_deref(), inputs[0].shape.len())?;
        let (roi_input, scales_input, sizes_input) = if self.since_version == 10 {
            (None, inputs.get(1).filter(|input| !input.is_absent()), None)
        } else {
            (
                inputs.get(1).filter(|input| !input.is_absent()),
                inputs
                    .get(2)
                    .filter(|input| !input.is_absent() && input.numel() != 0),
                inputs
                    .get(3)
                    .filter(|input| !input.is_absent() && input.numel() != 0),
            )
        };
        if scales_input.is_some() == sizes_input.is_some() {
            return Err(EpError::KernelFailed(format!(
                "{OP}: WHAT: expected exactly one non-empty scales or sizes input. \
                 WHY: Resize geometry would otherwise be missing or ambiguous. \
                 HOW: provide scales in slot 2 or sizes in slot 3, but not both."
            )));
        }

        let scales_data = scales_input
            .map(|input| to_dense_f32_widen(OP, input).map(|values| values.into_owned()))
            .transpose()?;
        let sizes_data = sizes_input.map(to_dense_i64).transpose()?;
        let control_len = scales_data
            .as_ref()
            .map_or_else(|| sizes_data.as_ref().map_or(0, Vec::len), Vec::len);
        if control_len != axes.len() {
            return Err(EpError::KernelFailed(format!(
                "{OP}: WHAT: scales/sizes has {control_len} values for {} selected axes {axes:?}. \
                 WHY: ONNX requires one value per resize axis. \
                 HOW: provide exactly {} values.",
                axes.len(),
                axes.len()
            )));
        }

        let effective_scales = self.validate_output_shape(
            inputs[0].shape,
            output_shape,
            &axes,
            scales_data.as_deref(),
            sizes_data.as_deref(),
        )?;
        let roi = if self.coordinate_mode == CoordinateMode::TfCropAndResize {
            let roi_input = roi_input.ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "{OP}: WHAT: tf_crop_and_resize has no ROI input. \
                     WHY: this coordinate mode needs start/end coordinates for each resize axis. \
                     HOW: provide a ROI vector with {} values.",
                    2 * axes.len()
                ))
            })?;
            let roi: Vec<f64> = if roi_input.dtype == onnx_runtime_ir::DataType::Float64 {
                to_dense::<f64>(roi_input)?
            } else {
                to_dense_f32_widen(OP, roi_input)?
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect()
            };
            if roi.len() != 2 * axes.len() {
                return Err(EpError::KernelFailed(format!(
                    "{OP}: WHAT: ROI has {} values, expected {} for axes {axes:?}. \
                     WHY: ROI is [starts..., ends...]. HOW: provide two values per resize axis.",
                    roi.len(),
                    2 * axes.len()
                )));
            }
            roi
        } else {
            vec![0.0; 2 * axes.len()]
        };

        if output_shape.contains(&0) {
            return Ok(ResizeSamplingTables {
                sample_maps: Vec::new(),
                outside_maps: Vec::new(),
                nearest: self.mode == Mode::Nearest,
                extrapolation: self.extrapolation_value,
            });
        }
        if inputs[0].shape.contains(&0) {
            return Err(EpError::KernelFailed(format!(
                "{OP}: WHAT: input shape {:?} contains a zero extent for non-empty output {output_shape:?}. \
                 WHY: interpolation cannot sample an empty axis. \
                 HOW: provide non-empty resized axes or an empty output shape.",
                inputs[0].shape
            )));
        }

        let mut axis_positions = vec![None; output_shape.len()];
        for (position, &axis) in axes.iter().enumerate() {
            axis_positions[axis] = Some(position);
        }
        let mut sample_maps = Vec::with_capacity(output_shape.len());
        let mut outside_maps = Vec::with_capacity(output_shape.len());
        for axis in 0..output_shape.len() {
            let mut axis_samples = Vec::with_capacity(output_shape[axis]);
            let mut axis_outside = Vec::with_capacity(output_shape[axis]);
            for output_axis_index in 0..output_shape[axis] {
                if let Some(position) = axis_positions[axis] {
                    let coordinate = self.coordinate(
                        output_axis_index,
                        inputs[0].shape[axis],
                        output_shape[axis],
                        effective_scales[axis],
                        roi[position],
                        roi[axes.len() + position],
                    );
                    let outside = self.coordinate_mode == CoordinateMode::TfCropAndResize
                        && (!coordinate.is_finite()
                            || coordinate < 0.0
                            || coordinate > inputs[0].shape[axis].saturating_sub(1) as f64);
                    axis_outside.push(outside);
                    if outside {
                        axis_samples.push(Vec::new());
                    } else {
                        axis_samples.push(self.axis_samples(
                            coordinate,
                            inputs[0].shape[axis],
                            effective_scales[axis],
                        )?);
                    }
                } else {
                    axis_outside.push(false);
                    axis_samples.push(vec![(output_axis_index, 1.0)]);
                }
            }
            sample_maps.push(axis_samples);
            outside_maps.push(axis_outside);
        }

        Ok(ResizeSamplingTables {
            sample_maps,
            outside_maps,
            nearest: self.mode == Mode::Nearest,
            extrapolation: self.extrapolation_value,
        })
    }
}

impl Kernel for ResizeKernel {
    fn uses_workspace(&self) -> bool {
        false
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity(OP, inputs, outputs, 1, 4, 1)?;
        inputs[0].validate()?;
        if !inputs[0].device.is_host_accessible() {
            return Err(EpError::InvalidTensorView {
                reason: format!(
                    "{OP}: input 0 is on non-host device {:?}; transfer it to CPU first",
                    inputs[0].device
                ),
            });
        }
        validate_host_output(OP, &outputs[0])?;
        if inputs[0].dtype != outputs[0].dtype {
            return Err(EpError::KernelFailed(format!(
                "{OP}: WHAT: input dtype {:?} differs from output dtype {:?}. \
                 WHY: Resize preserves the element type. HOW: allocate Y with X's dtype.",
                inputs[0].dtype, outputs[0].dtype
            )));
        }
        if !matches!(
            inputs[0].dtype,
            DataType::Float32 | DataType::Float64 | DataType::Float16 | DataType::BFloat16
        ) {
            return Err(EpError::KernelFailed(format!(
                "{OP}: unsupported dtype {:?}; expected Float16, BFloat16, Float32, or Float64",
                inputs[0].dtype
            )));
        }
        let plan = self.sampling_tables(inputs, outputs[0].shape)?;
        if outputs[0].shape.contains(&0) {
            return Ok(());
        }
        let input_strides = contiguous_strides(inputs[0].shape)?;
        let output_numel = checked_numel(outputs[0].shape, "output")?;
        let ResizeSamplingTables {
            sample_maps,
            outside_maps,
            ..
        } = plan;

        match inputs[0].dtype {
            DataType::Float64 => self.execute_typed::<f64>(
                &inputs[0],
                &mut outputs[0],
                &input_strides,
                output_numel,
                &sample_maps,
                &outside_maps,
                f64::from(self.extrapolation_value),
                |v| v,
                |v| v,
            ),
            DataType::Float32 => self.execute_typed::<f32>(
                &inputs[0],
                &mut outputs[0],
                &input_strides,
                output_numel,
                &sample_maps,
                &outside_maps,
                self.extrapolation_value,
                f64::from,
                |v| v as f32,
            ),
            DataType::Float16 => self.execute_typed::<half::f16>(
                &inputs[0],
                &mut outputs[0],
                &input_strides,
                output_numel,
                &sample_maps,
                &outside_maps,
                half::f16::from_f32(self.extrapolation_value),
                |v| f64::from(v.to_f32()),
                |v| half::f16::from_f32(v as f32),
            ),
            DataType::BFloat16 => self.execute_typed::<half::bf16>(
                &inputs[0],
                &mut outputs[0],
                &input_strides,
                output_numel,
                &sample_maps,
                &outside_maps,
                half::bf16::from_f32(self.extrapolation_value),
                |v| f64::from(v.to_f32()),
                |v| half::bf16::from_f32(v as f32),
            ),
            _ => unreachable!("dtype validated above"),
        }
    }

    fn supports_strided_input(&self, input_idx: usize) -> bool {
        input_idx < 4
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::{build_cpu_registry, testutil::Owned};
    use onnx_runtime_ep_api::TensorView;
    use onnx_runtime_ir::{DataType, Node, NodeId};

    fn node(attrs: &[(&str, Attribute)]) -> Node {
        let mut node = Node::new(NodeId(0), OP, vec![], vec![]);
        for (name, value) in attrs {
            node.attributes.insert((*name).into(), value.clone());
        }
        node
    }

    fn kernel(opset: u32, attrs: &[(&str, Attribute)]) -> Box<dyn Kernel> {
        ResizeFactory {
            since_version: opset,
        }
        .create(&node(attrs), &[])
        .unwrap()
    }

    fn absent(dtype: DataType) -> TensorView<'static> {
        TensorView::absent(dtype)
    }

    fn run_scales(
        opset: u32,
        attrs: &[(&str, Attribute)],
        input: &Owned,
        scales: &[f32],
        output_shape: &[usize],
    ) -> Vec<f32> {
        let scales = Owned::f32(&[scales.len()], scales);
        let mut output = Owned::zeros(input.dtype, output_shape);
        let inputs = if opset == 10 {
            vec![input.view(), scales.view()]
        } else {
            vec![
                input.view(),
                absent(DataType::Float32),
                scales.view(),
                absent(DataType::Int64),
            ]
        };
        kernel(opset, attrs)
            .execute(&inputs, &mut [output.view_mut()])
            .unwrap();
        match input.dtype {
            DataType::Float16 => output.to_f16_as_f32(),
            DataType::BFloat16 => output.to_bf16_as_f32(),
            _ => output.to_f32(),
        }
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        for (index, (&actual, &expected)) in actual.iter().zip(expected).enumerate() {
            assert!(
                (actual - expected).abs() <= 1e-5,
                "element {index}: actual {actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn resize_nearest_asymmetric_opset10_upscale() {
        let input = Owned::f32(&[1, 1, 2, 2], &[1., 2., 3., 4.]);
        let actual = run_scales(10, &[], &input, &[1., 1., 2., 2.], &[1, 1, 4, 4]);
        assert_eq!(
            actual,
            vec![
                1., 1., 2., 2., 1., 1., 2., 2., 3., 3., 4., 4., 3., 3., 4., 4.
            ]
        );
    }

    #[test]
    fn resize_linear_half_pixel_bilinear_upscale() {
        let input = Owned::f32(&[1, 1, 2, 2], &[1., 2., 3., 4.]);
        let actual = run_scales(
            11,
            &[("mode", Attribute::String("linear".into()))],
            &input,
            &[1., 1., 2., 2.],
            &[1, 1, 4, 4],
        );
        assert_close(
            &actual,
            &[
                1., 1.25, 1.75, 2., 1.5, 1.75, 2.25, 2.5, 2.5, 2.75, 3.25, 3.5, 3., 3.25, 3.75, 4.,
            ],
        );
    }

    #[test]
    fn resize_linear_align_corners_bilinear() {
        let input = Owned::f32(&[1, 1, 2, 2], &[1., 2., 3., 4.]);
        let actual = run_scales(
            11,
            &[
                ("mode", Attribute::String("linear".into())),
                (
                    "coordinate_transformation_mode",
                    Attribute::String("align_corners".into()),
                ),
            ],
            &input,
            &[1., 1., 1.5, 1.5],
            &[1, 1, 3, 3],
        );
        assert_close(&actual, &[1., 1.5, 2., 2., 2.5, 3., 3., 3.5, 4.]);
    }

    #[test]
    fn resize_linear_asymmetric_and_sizes_downscale() {
        let input = Owned::f32(&[1, 1, 1, 4], &[0., 10., 20., 30.]);
        let actual = run_scales(
            11,
            &[
                ("mode", Attribute::String("linear".into())),
                (
                    "coordinate_transformation_mode",
                    Attribute::String("asymmetric".into()),
                ),
            ],
            &input,
            &[1., 1., 1., 0.5],
            &[1, 1, 1, 2],
        );
        assert_close(&actual, &[0., 20.]);

        let sizes = Owned::i64(&[4], &[1, 1, 1, 2]);
        let mut output = Owned::zeros_f32(&[1, 1, 1, 2]);
        kernel(
            11,
            &[
                ("mode", Attribute::String("linear".into())),
                (
                    "coordinate_transformation_mode",
                    Attribute::String("asymmetric".into()),
                ),
            ],
        )
        .execute(
            &[
                input.view(),
                absent(DataType::Float32),
                absent(DataType::Float32),
                sizes.view(),
            ],
            &mut [output.view_mut()],
        )
        .unwrap();
        assert_close(&output.to_f32(), &[0., 20.]);
    }

    #[test]
    fn resize_nearest_modes_choose_ties_as_specified() {
        let input = Owned::f32(&[1, 4], &[0., 10., 20., 30.]);
        let attrs = [
            (
                "coordinate_transformation_mode",
                Attribute::String("half_pixel".into()),
            ),
            (
                "nearest_mode",
                Attribute::String("round_prefer_floor".into()),
            ),
        ];
        assert_eq!(
            run_scales(11, &attrs, &input, &[1., 0.5], &[1, 2]),
            vec![0., 20.]
        );
        let attrs = [
            (
                "coordinate_transformation_mode",
                Attribute::String("half_pixel".into()),
            ),
            (
                "nearest_mode",
                Attribute::String("round_prefer_ceil".into()),
            ),
        ];
        assert_eq!(
            run_scales(11, &attrs, &input, &[1., 0.5], &[1, 2]),
            vec![10., 30.]
        );
    }

    #[test]
    fn resize_axes_and_half_pixel_symmetric() {
        let input = Owned::f32(&[1, 1, 4], &[0., 10., 20., 30.]);
        let actual = run_scales(
            18,
            &[
                ("mode", Attribute::String("linear".into())),
                (
                    "coordinate_transformation_mode",
                    Attribute::String("half_pixel_symmetric".into()),
                ),
                ("axes", Attribute::Ints(vec![-1])),
            ],
            &input,
            &[0.6],
            &[1, 1, 2],
        );
        assert_close(&actual, &[6.666_666_5, 23.333_334]);
    }

    #[test]
    fn resize_tf_crop_and_resize_uses_roi_and_extrapolation() {
        let input = Owned::f32(&[1, 1, 1, 3], &[10., 20., 30.]);
        let roi = Owned::f32(&[8], &[0., 0., 0., -0.5, 1., 1., 1., 1.5]);
        let sizes = Owned::i64(&[4], &[1, 1, 1, 3]);
        let mut output = Owned::zeros_f32(&[1, 1, 1, 3]);
        kernel(
            11,
            &[
                ("mode", Attribute::String("linear".into())),
                (
                    "coordinate_transformation_mode",
                    Attribute::String("tf_crop_and_resize".into()),
                ),
                ("extrapolation_value", Attribute::Float(-1.)),
            ],
        )
        .execute(
            &[
                input.view(),
                roi.view(),
                absent(DataType::Float32),
                sizes.view(),
            ],
            &mut [output.view_mut()],
        )
        .unwrap();
        assert_eq!(output.to_f32(), vec![-1., 20., -1.]);
    }

    #[test]
    fn resize_cubic_exclude_outside_and_float16_bfloat16() {
        let input = Owned::f32(&[1, 1, 1, 4], &[0., 10., 20., 30.]);
        let actual = run_scales(
            11,
            &[
                ("mode", Attribute::String("cubic".into())),
                ("exclude_outside", Attribute::Int(1)),
            ],
            &input,
            &[1., 1., 1., 2.],
            &[1, 1, 1, 8],
        );
        assert_eq!(actual.len(), 8);
        assert!(actual.iter().all(|value| value.is_finite()));

        for input in [
            Owned::f16(&[1, 1, 2], &[0., 10.]),
            Owned::bf16(&[1, 1, 2], &[0., 10.]),
        ] {
            let actual = run_scales(
                11,
                &[("mode", Attribute::String("linear".into()))],
                &input,
                &[1., 1., 2.],
                &[1, 1, 4],
            );
            assert_close(&actual, &[0., 2.5, 7.5, 10.]);
        }
    }

    #[test]
    fn resize_antialias_linear_1d_2d_3d_matches_onnx_and_pytorch() {
        // 2D bilinear 6x6 -> 2x2 downsampling (scale = 1/3):
        // - exclude_outside=0 matches ONNX reference op_resize.py
        // - exclude_outside=1 matches both ONNX op_resize.py and PyTorch interpolate(..., antialias=True)
        let data_6x6: Vec<f32> = (1..=36).map(|v| v as f32).collect();
        let input = Owned::f32(&[1, 1, 6, 6], &data_6x6);
        let sizes = Owned::i64(&[4], &[1, 1, 2, 2]);

        let mut out_excl0 = Owned::f32(&[1, 1, 2, 2], &[f32::NAN; 4]);
        kernel(
            18,
            &[
                ("mode", Attribute::String("linear".into())),
                ("antialias", Attribute::Int(1)),
                ("exclude_outside", Attribute::Int(0)),
            ],
        )
        .execute(
            &[
                input.view(),
                absent(DataType::Float32),
                absent(DataType::Float32),
                sizes.view(),
            ],
            &mut [out_excl0.view_mut()],
        )
        .unwrap();
        assert_close(
            &out_excl0.to_f32(),
            &[8.777_778, 11.555_555, 25.444_445, 28.222_221],
        );

        let mut out_excl1 = Owned::f32(&[1, 1, 2, 2], &[f32::NAN; 4]);
        kernel(
            18,
            &[
                ("mode", Attribute::String("linear".into())),
                ("antialias", Attribute::Int(1)),
                ("exclude_outside", Attribute::Int(1)),
            ],
        )
        .execute(
            &[
                input.view(),
                absent(DataType::Float32),
                absent(DataType::Float32),
                sizes.view(),
            ],
            &mut [out_excl1.view_mut()],
        )
        .unwrap();
        assert_close(&out_excl1.to_f32(), &[9.75, 12.25, 24.75, 27.25]);

        // 1D linear antialias downsampling (6 -> 2, exclude_outside=1): [2.25, 4.75].
        let input_1d = Owned::f32(&[1, 1, 6], &[1., 2., 3., 4., 5., 6.]);
        let sizes_1d = Owned::i64(&[3], &[1, 1, 2]);
        let mut out_1d = Owned::f32(&[1, 1, 2], &[f32::NAN; 2]);
        kernel(
            18,
            &[
                ("mode", Attribute::String("linear".into())),
                ("antialias", Attribute::Int(1)),
                ("exclude_outside", Attribute::Int(1)),
            ],
        )
        .execute(
            &[
                input_1d.view(),
                absent(DataType::Float32),
                absent(DataType::Float32),
                sizes_1d.view(),
            ],
            &mut [out_1d.view_mut()],
        )
        .unwrap();
        assert_close(&out_1d.to_f32(), &[2.25, 4.75]);

        // 3D trilinear antialias downsampling: constant tensor preserves value,
        // linear ramp is exact under separable antialias weights.
        let ramp_3d: Vec<f32> = (0..64).map(|i| i as f32).collect();
        let input_3d = Owned::f32(&[1, 1, 4, 4, 4], &ramp_3d);
        let sizes_3d = Owned::i64(&[5], &[1, 1, 2, 2, 2]);
        let mut out_3d = Owned::f32(&[1, 1, 2, 2, 2], &[f32::NAN; 8]);
        kernel(
            18,
            &[
                ("mode", Attribute::String("linear".into())),
                ("antialias", Attribute::Int(1)),
                ("exclude_outside", Attribute::Int(1)),
            ],
        )
        .execute(
            &[
                input_3d.view(),
                absent(DataType::Float32),
                absent(DataType::Float32),
                sizes_3d.view(),
            ],
            &mut [out_3d.view_mut()],
        )
        .unwrap();
        assert!(out_3d.to_f32().iter().all(|v| v.is_finite()));
        assert!((out_3d.to_f32()[0] + out_3d.to_f32()[7] - 63.0).abs() <= 1e-4);
    }

    #[test]
    fn resize_antialias_cubic_matches_onnx_default_and_pytorch_a_neg_half() {
        let data_6x6: Vec<f32> = (1..=36).map(|v| v as f32).collect();
        let input = Owned::f32(&[1, 1, 6, 6], &data_6x6);
        let sizes = Owned::i64(&[4], &[1, 1, 2, 2]);

        // Default cubic_coeff_a = -0.75, exclude_outside = 0 (ONNX reference).
        let mut out_default = Owned::f32(&[1, 1, 2, 2], &[f32::NAN; 4]);
        kernel(
            18,
            &[
                ("mode", Attribute::String("cubic".into())),
                ("antialias", Attribute::Int(1)),
            ],
        )
        .execute(
            &[
                input.view(),
                absent(DataType::Float32),
                absent(DataType::Float32),
                sizes.view(),
            ],
            &mut [out_default.view_mut()],
        )
        .unwrap();
        assert_close(
            &out_default.to_f32(),
            &[7.697_530_7, 10.783_951, 26.216_05, 29.302_47],
        );

        // Default cubic_coeff_a = -0.75, exclude_outside = 1 (ONNX reference).
        let mut out_excl1 = Owned::f32(&[1, 1, 2, 2], &[f32::NAN; 4]);
        kernel(
            18,
            &[
                ("mode", Attribute::String("cubic".into())),
                ("antialias", Attribute::Int(1)),
                ("exclude_outside", Attribute::Int(1)),
            ],
        )
        .execute(
            &[
                input.view(),
                absent(DataType::Float32),
                absent(DataType::Float32),
                sizes.view(),
            ],
            &mut [out_excl1.view_mut()],
        )
        .unwrap();
        assert_close(
            &out_excl1.to_f32(),
            &[8.727_273, 11.519_481, 25.480_52, 28.272_728],
        );

        // cubic_coeff_a = -0.5, exclude_outside = 1 (PyTorch F.interpolate bicubic antialias=True).
        let mut out_pt = Owned::f32(&[1, 1, 2, 2], &[f32::NAN; 4]);
        kernel(
            18,
            &[
                ("mode", Attribute::String("cubic".into())),
                ("cubic_coeff_a", Attribute::Float(-0.5)),
                ("antialias", Attribute::Int(1)),
                ("exclude_outside", Attribute::Int(1)),
            ],
        )
        .execute(
            &[
                input.view(),
                absent(DataType::Float32),
                absent(DataType::Float32),
                sizes.view(),
            ],
            &mut [out_pt.view_mut()],
        )
        .unwrap();
        assert_close(
            &out_pt.to_f32(),
            &[8.921_053, 11.657_895, 25.342_106, 28.078_947],
        );
    }

    #[test]
    fn resize_antialias_is_noop_for_upsampling_and_nearest() {
        let input = Owned::f32(&[1, 1, 2, 2], &[1., 2., 3., 4.]);
        for mode in ["nearest", "linear", "cubic"] {
            let without = run_scales(
                18,
                &[
                    ("mode", Attribute::String(mode.into())),
                    ("antialias", Attribute::Int(0)),
                ],
                &input,
                &[1., 1., 2., 2.],
                &[1, 1, 4, 4],
            );
            let with = run_scales(
                18,
                &[
                    ("mode", Attribute::String(mode.into())),
                    ("antialias", Attribute::Int(1)),
                ],
                &input,
                &[1., 1., 2., 2.],
                &[1, 1, 4, 4],
            );
            assert_close(&with, &without);
        }
        // Nearest ignores antialias even when downsampling.
        let down_in = Owned::f32(&[1, 1, 4, 4], &(0..16).map(|i| i as f32).collect::<Vec<_>>());
        let nearest_no_aa = run_scales(
            18,
            &[
                ("mode", Attribute::String("nearest".into())),
                ("antialias", Attribute::Int(0)),
            ],
            &down_in,
            &[1., 1., 0.5, 0.5],
            &[1, 1, 2, 2],
        );
        let nearest_aa = run_scales(
            18,
            &[
                ("mode", Attribute::String("nearest".into())),
                ("antialias", Attribute::Int(1)),
            ],
            &down_in,
            &[1., 1., 0.5, 0.5],
            &[1, 1, 2, 2],
        );
        assert_eq!(nearest_aa, nearest_no_aa);
    }

    #[test]
    fn resize_antialias_shrinks_before_expanding_to_avoid_blowup() {
        // [1, 32768] -> [32768, 1]: expanding axis 0 first would try to allocate
        // a 32768x32768 f64 intermediate (8 GiB); shrinking axis 1 first uses a
        // 1x1 intermediate (8 bytes) before expanding to 32768x1 (128 KiB).
        let input = Owned::f32(&[1, 32_768], &vec![3.5; 32_768]);
        let sizes = Owned::i64(&[2], &[32_768, 1]);
        let mut output = Owned::f32(&[32_768, 1], &vec![f32::NAN; 32_768]);
        kernel(
            18,
            &[
                ("mode", Attribute::String("linear".into())),
                ("antialias", Attribute::Int(1)),
            ],
        )
        .execute(
            &[
                input.view(),
                absent(DataType::Float32),
                absent(DataType::Float32),
                sizes.view(),
            ],
            &mut [output.view_mut()],
        )
        .unwrap();
        let vals = output.to_f32();
        assert_eq!(vals.len(), 32_768);
        assert!((vals[0] - 3.5).abs() <= 1e-5);
        assert!((vals[32_767] - 3.5).abs() <= 1e-5);
    }

    #[test]
    fn resize_aspect_ratio_uses_common_scale_for_coords_and_antialias() {
        // 4x5 -> requested sizes [2, 4] with not_larger selects common_scale = 0.5
        // and output shape [2, 3]. Using rounded_extent / input_extent (3/5 = 0.6)
        // would shift coordinates on axis 1 and diverge from ONNX/ORT.
        let data: Vec<f32> = (0..20).map(|v| v as f32).collect();
        let input = Owned::f32(&[4, 5], &data);
        let sizes = Owned::i64(&[2], &[2, 4]);

        let mut out_no_aa = Owned::f32(&[2, 3], &[f32::NAN; 6]);
        kernel(
            18,
            &[
                ("mode", Attribute::String("linear".into())),
                (
                    "keep_aspect_ratio_policy",
                    Attribute::String("not_larger".into()),
                ),
            ],
        )
        .execute(
            &[
                input.view(),
                absent(DataType::Float32),
                absent(DataType::Float32),
                sizes.view(),
            ],
            &mut [out_no_aa.view_mut()],
        )
        .unwrap();
        assert_close(&out_no_aa.to_f32(), &[3.0, 5.0, 6.5, 13.0, 15.0, 16.5]);

        let mut out_aa = Owned::f32(&[2, 3], &[f32::NAN; 6]);
        kernel(
            18,
            &[
                ("mode", Attribute::String("linear".into())),
                ("antialias", Attribute::Int(1)),
                (
                    "keep_aspect_ratio_policy",
                    Attribute::String("not_larger".into()),
                ),
            ],
        )
        .execute(
            &[
                input.view(),
                absent(DataType::Float32),
                absent(DataType::Float32),
                sizes.view(),
            ],
            &mut [out_aa.view_mut()],
        )
        .unwrap();
        assert_close(&out_aa.to_f32(), &[3.75, 5.625, 7.0, 12.5, 14.375, 15.75]);
    }

    #[test]
    fn resize_float64_preserves_full_precision_across_modes() {
        let make_f64 = |shape: &[usize], vals: &[f64]| Owned {
            bytes: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            shape: shape.to_vec(),
            strides: onnx_runtime_ir::compute_contiguous_strides(shape).unwrap(),
            dtype: DataType::Float64,
        };
        let exact = 16_777_217.0_f64; // Not representable in f32 (rounds to 16_777_216.0).
        let input = make_f64(&[1, 4], &[exact, exact, exact, exact]);
        let sizes = Owned::i64(&[2], &[1, 2]);
        for (mode, antialias) in [
            ("nearest", 0),
            ("linear", 0),
            ("linear", 1),
            ("cubic", 1),
        ] {
            let mut output = Owned::zeros(DataType::Float64, &[1, 2]);
            kernel(
                18,
                &[
                    ("mode", Attribute::String(mode.into())),
                    ("antialias", Attribute::Int(antialias)),
                ],
            )
            .execute(
                &[
                    input.view(),
                    absent(DataType::Float32),
                    absent(DataType::Float32),
                    sizes.view(),
                ],
                &mut [output.view_mut()],
            )
            .unwrap();
            let actual = to_dense::<f64>(&output.view()).unwrap();
            for &v in &actual {
                assert!(
                    (v - exact).abs() <= 1e-9,
                    "mode={mode} antialias={antialias}: expected {exact}, got {v}"
                );
            }
        }
    }

    #[test]
    fn resize_antialias_handles_empty_batch_and_extreme_tf_crop_and_resize_roi() {
        // 1. Valid empty batch on untouched axis with antialiased downsampling.
        let empty_x = Owned::f32(&[0, 3, 8, 8], &[]);
        let scales = Owned::f32(&[2], &[0.5, 0.5]);
        let mut empty_y = Owned::f32(&[0, 3, 4, 4], &[]);
        kernel(
            18,
            &[
                ("mode", Attribute::String("linear".into())),
                ("antialias", Attribute::Int(1)),
                ("axes", Attribute::Ints(vec![-2, -1])),
            ],
        )
        .execute(
            &[empty_x.view(), absent(DataType::Float32), scales.view()],
            &mut [empty_y.view_mut()],
        )
        .unwrap();
        assert!(empty_y.to_f32().is_empty());

        // 2. tf_crop_and_resize with extreme negative finite ROI wholly outside [0, size-1]
        // must return extrapolation_value without overflowing i64 tap indices.
        let x = Owned::f32(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let roi = Owned::f32(&[2], &[-1e20, -5e19]);
        let scale = Owned::f32(&[1], &[0.5]);
        let mut y = Owned::f32(&[2], &[f32::NAN; 2]);
        kernel(
            18,
            &[
                ("mode", Attribute::String("linear".into())),
                ("antialias", Attribute::Int(1)),
                (
                    "coordinate_transformation_mode",
                    Attribute::String("tf_crop_and_resize".into()),
                ),
                ("extrapolation_value", Attribute::Float(-7.5)),
            ],
        )
        .execute(&[x.view(), roi.view(), scale.view()], &mut [y.view_mut()])
        .unwrap();
        assert_close(&y.to_f32(), &[-7.5, -7.5]);

        // 3. Extreme finite start with in-bounds end (`[-f64::MAX, 1.0]`) must still
        // sample the in-bounds endpoint (`input[3] = 4.0`) instead of yielding NaN.
        let make_f64 = |shape: &[usize], vals: &[f64]| Owned {
            bytes: vals.iter().flat_map(|v| v.to_le_bytes()).collect(),
            shape: shape.to_vec(),
            strides: onnx_runtime_ir::compute_contiguous_strides(shape).unwrap(),
            dtype: DataType::Float64,
        };
        let x_f64 = make_f64(&[4], &[1.0, 2.0, 3.0, 4.0]);
        let roi_f64 = make_f64(&[2], &[-f64::MAX, 1.0]);
        let mut y_f64 = Owned::zeros(DataType::Float64, &[2]);
        kernel(
            18,
            &[
                ("mode", Attribute::String("linear".into())),
                ("antialias", Attribute::Int(0)),
                (
                    "coordinate_transformation_mode",
                    Attribute::String("tf_crop_and_resize".into()),
                ),
                ("extrapolation_value", Attribute::Float(-7.5)),
            ],
        )
        .execute(
            &[x_f64.view(), roi_f64.view(), scale.view()],
            &mut [y_f64.view_mut()],
        )
        .unwrap();
        let got_f64 = to_dense::<f64>(&y_f64.view()).unwrap();
        assert_eq!(got_f64, vec![-7.5, 4.0]);
    }

    #[test]
    fn resize_registry_covers_opset10_through_latest() {
        let registry = build_cpu_registry().unwrap();
        assert!(registry.lookup(OP, "", 9).is_none());
        assert!(registry.lookup(OP, "", 10).is_some());
        assert!(registry.lookup(OP, "", 11).is_some());
        assert!(registry.lookup(OP, "", 25).is_some());
    }

    #[test]
    fn resize_parallel_task_runtime_modes_validation_and_miri_aliasing() {
        use onnx_runtime_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        use std::sync::atomic::Ordering;

        let pool_width = crate::task_runtime::testing::pool_width();
        if cfg!(miri) {
            assert!(
                pool_width >= 2,
                "parallel Resize Miri test requires at least 2 task workers (got {pool_width})"
            );
        }
        let expect_native = pool_width >= 2;

        // 1. Upfront host-device & dtype validation even on empty outputs.
        let gpu_x = TensorView::new(
            DevicePtr(std::ptr::NonNull::<f32>::dangling().as_ptr().cast()),
            DataType::Float32,
            &[1, 0, 2, 2],
            &[0, 4, 2, 1],
            DeviceId::cuda(0),
        );
        let scales = Owned::f32(&[4], &[1.0, 1.0, 2.0, 2.0]);
        let mut empty_y = Owned::zeros_f32(&[1, 0, 4, 4]);
        let k_lin = ResizeFactory { since_version: 11 }
            .parse(&node(&[("mode", Attribute::String("linear".into()))]))
            .unwrap();
        assert!(
            k_lin
                .execute(
                    &[gpu_x, TensorView::absent(DataType::Float32), scales.view()],
                    &mut [empty_y.view_mut()]
                )
                .unwrap_err()
                .to_string()
                .contains("non-host")
        );
        let bool_x = Owned::zeros(DataType::Bool, &[1, 0, 2, 2]);
        let mut bool_y = Owned::zeros(DataType::Bool, &[1, 0, 4, 4]);
        assert!(
            k_lin
                .execute(
                    &[
                        bool_x.view(),
                        TensorView::absent(DataType::Float32),
                        scales.view()
                    ],
                    &mut [bool_y.view_mut()]
                )
                .unwrap_err()
                .to_string()
                .contains("unsupported dtype")
        );

        // 2. Parallel nearest, linear, and antialias separable resize via task_runtime.
        let (c, ih, iw, oh, ow) = if cfg!(miri) {
            (4usize, 4usize, 4usize, 6usize, 6usize)
        } else {
            (16usize, 16usize, 16usize, 36usize, 36usize)
        };
        let x_data: Vec<f32> = (0..c * ih * iw)
            .map(|i| ((i % 31) as f32 - 15.0) * 0.125)
            .collect();
        let x = Owned::f32(&[1, c, ih, iw], &x_data);
        let sizes = Owned::i64(&[4], &[1, c as i64, oh as i64, ow as i64]);

        for (mode_name, antialias) in [("nearest", 0i64), ("linear", 0i64), ("linear", 1i64)] {
            let kernel = ResizeFactory { since_version: 18 }
                .parse(&node(&[
                    ("mode", Attribute::String(mode_name.into())),
                    ("antialias", Attribute::Int(antialias)),
                ]))
                .unwrap();
            let mut y = Owned::zeros_f32(&[1, c, oh, ow]);
            let before = PARALLEL_RESIZE_NATIVE_DISPATCHES.load(Ordering::Relaxed);
            kernel
                .execute(
                    &[
                        x.view(),
                        TensorView::absent(DataType::Float32),
                        TensorView::absent(DataType::Float32),
                        sizes.view(),
                    ],
                    &mut [y.view_mut()],
                )
                .unwrap();
            let after = PARALLEL_RESIZE_NATIVE_DISPATCHES.load(Ordering::Relaxed);
            if expect_native {
                assert!(
                    after > before,
                    "Resize mode={mode_name} antialias={antialias} expected Backend::Native parallel dispatch"
                );
            }
            // Verify channel 0 matches a 1-channel serial execution bit-identically.
            let x0 = Owned::f32(&[1, 1, ih, iw], &x_data[..ih * iw]);
            let sizes0 = Owned::i64(&[4], &[1, 1, oh as i64, ow as i64]);
            let mut y0 = Owned::zeros_f32(&[1, 1, oh, ow]);
            kernel
                .execute(
                    &[
                        x0.view(),
                        TensorView::absent(DataType::Float32),
                        TensorView::absent(DataType::Float32),
                        sizes0.view(),
                    ],
                    &mut [y0.view_mut()],
                )
                .unwrap();
            let got = y.to_f32();
            let want = y0.to_f32();
            for i in 0..oh * ow {
                assert_eq!(
                    got[i].to_bits(),
                    want[i].to_bits(),
                    "Resize parity mismatch for mode={mode_name} antialias={antialias} at {i}"
                );
            }

            // 2b. Aligned, truly uninitialized MaybeUninit<f32> output directly
            //     exercises the direct-write path under Miri strict provenance.
            let uninit_shape = [1, c, oh, ow];
            let uninit_strides = [(c * oh * ow) as i64, (oh * ow) as i64, ow as i64, 1];
            let mut uninit_out: Vec<MaybeUninit<f32>> = vec![MaybeUninit::uninit(); c * oh * ow];
            let mut uninit_view = TensorMut::new(
                DevicePtrMut(uninit_out.as_mut_ptr().cast()),
                DataType::Float32,
                &uninit_shape,
                &uninit_strides,
                DeviceId::cpu(),
            );
            kernel
                .execute(
                    &[
                        x.view(),
                        TensorView::absent(DataType::Float32),
                        TensorView::absent(DataType::Float32),
                        sizes.view(),
                    ],
                    std::slice::from_mut(&mut uninit_view),
                )
                .unwrap();
            for (i, slot) in uninit_out.iter().enumerate() {
                // SAFETY: Resize must initialize every element of `uninit_out`.
                let v = unsafe { slot.assume_init() };
                assert_eq!(
                    v.to_bits(),
                    got[i].to_bits(),
                    "uninit direct-write mismatch for mode={mode_name} antialias={antialias} at {i}"
                );
            }

            // 2c. Partially overlapping input & output derived from ONE aligned
            //     mutable buffer must stage cleanly and match disjoint reference.
            let ov_in = [1usize, 1, 2, 2];
            let ov_out = [1usize, 1, 2, 3];
            let mut shared = vec![1.5f32, -2.0, 3.25, 4.5, 0.0, 0.0, 0.0, 0.0];
            let ov_sizes = Owned::i64(&[4], &[1, 1, 2, 3]);
            let ref_x = Owned::f32(&ov_in, &shared[..4]);
            let mut ref_y = Owned::zeros_f32(&ov_out);
            kernel
                .execute(
                    &[
                        ref_x.view(),
                        TensorView::absent(DataType::Float32),
                        TensorView::absent(DataType::Float32),
                        ov_sizes.view(),
                    ],
                    &mut [ref_y.view_mut()],
                )
                .unwrap();
            let base = shared.as_mut_ptr();
            let x_ov = TensorView::new(
                DevicePtr(base.cast_const().cast()),
                DataType::Float32,
                &ov_in,
                &[4, 4, 2, 1],
                DeviceId::cpu(),
            );
            let mut y_ov = TensorMut::new(
                DevicePtrMut(unsafe { base.add(1).cast() }),
                DataType::Float32,
                &ov_out,
                &[6, 6, 3, 1],
                DeviceId::cpu(),
            );
            kernel
                .execute(
                    &[
                        x_ov,
                        TensorView::absent(DataType::Float32),
                        TensorView::absent(DataType::Float32),
                        ov_sizes.view(),
                    ],
                    std::slice::from_mut(&mut y_ov),
                )
                .unwrap();
            let exp_ov = ref_y.to_f32();
            for i in 0..6 {
                assert_eq!(
                    shared[1 + i].to_bits(),
                    exp_ov[i].to_bits(),
                    "overlapping Resize mismatch for mode={mode_name} antialias={antialias} at {i}"
                );
            }
        }

        // 3. Multi-axis cancellation parity: preserve exact per-axis reduction
        //    grouping (`[2, 2, 2] -> [1, 1, 1]` returns 1.0, not 0.0).
        {
            let x3 = Owned {
                bytes: [8.0f64, 0.0, 0.0, 0.0, 8e16, 0.0, -8e16, 0.0]
                    .iter()
                    .flat_map(|v| v.to_le_bytes())
                    .collect(),
                shape: vec![2, 2, 2],
                strides: vec![4, 2, 1],
                dtype: DataType::Float64,
            };
            let s3 = Owned::i64(&[3], &[1, 1, 1]);
            let mut y3 = Owned::zeros(DataType::Float64, &[1, 1, 1]);
            k_lin
                .execute(
                    &[
                        x3.view(),
                        TensorView::absent(DataType::Float32),
                        TensorView::absent(DataType::Float32),
                        s3.view(),
                    ],
                    &mut [y3.view_mut()],
                )
                .unwrap();
            let got = to_dense::<f64>(&y3.view()).unwrap();
            assert_eq!(got, vec![1.0]);

            // 2D fast path must also preserve -0.0 sign bit identically to f64::sum().
            let neg_zero_in = Owned::f32(&[2, 2], &[-0.0, -0.0, -0.0, -0.0]);
            let s2 = Owned::i64(&[2], &[1, 1]);
            let mut neg_zero_out = Owned::zeros_f32(&[1, 1]);
            k_lin
                .execute(
                    &[
                        neg_zero_in.view(),
                        TensorView::absent(DataType::Float32),
                        TensorView::absent(DataType::Float32),
                        s2.view(),
                    ],
                    &mut [neg_zero_out.view_mut()],
                )
                .unwrap();
            assert_eq!(neg_zero_out.to_f32()[0].to_bits(), (-0.0f32).to_bits());
        }

        // 4. Wide single-row nearest resize (`[1, 1, N]`) must parallelize along
        //    the last axis rather than degenerating to serial.
        {
            let wide_in = if cfg!(miri) { 32usize } else { 8192usize };
            let wide_out = if cfg!(miri) { 96usize } else { 32_768usize };
            let x_wide = Owned::f32(
                &[1, 1, wide_in],
                &(0..wide_in).map(|v| v as f32).collect::<Vec<_>>(),
            );
            let s_wide = Owned::i64(&[3], &[1, 1, wide_out as i64]);
            let mut y_wide = Owned::zeros_f32(&[1, 1, wide_out]);
            let k_near = ResizeFactory { since_version: 18 }
                .parse(&node(&[("mode", Attribute::String("nearest".into()))]))
                .unwrap();
            let before = PARALLEL_RESIZE_NATIVE_DISPATCHES.load(Ordering::Relaxed);
            k_near
                .execute(
                    &[
                        x_wide.view(),
                        TensorView::absent(DataType::Float32),
                        TensorView::absent(DataType::Float32),
                        s_wide.view(),
                    ],
                    &mut [y_wide.view_mut()],
                )
                .unwrap();
            let after = PARALLEL_RESIZE_NATIVE_DISPATCHES.load(Ordering::Relaxed);
            if expect_native {
                assert!(
                    after > before,
                    "wide single-row nearest Resize expected Backend::Native parallel dispatch"
                );
            }
            assert_eq!(y_wide.to_f32()[0], 0.0);
            assert_eq!(y_wide.to_f32()[wide_out - 1], (wide_in - 1) as f32);
        }
    }
}
