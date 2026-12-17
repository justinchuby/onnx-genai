//! ONNX `Resize` (opset 10+): N-D nearest, linear, and cubic interpolation.

use onnx_runtime_ep_api::{EpError, Kernel, KernelFactory, Result, TensorMut, TensorView};
use onnx_runtime_ir::{Attribute, Node};
use rayon::prelude::*;

use super::{check_arity, to_dense_i64};
use crate::dtype::{to_dense, to_dense_f32_widen, write_dense, write_dense_f32_narrow};
use crate::strided::next_index;

const OP: &str = "Resize";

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
        let normalized = if axis < 0 { axis + rank as i64 } else { axis };
        if normalized < 0 || normalized as usize >= rank {
            return Err(EpError::KernelFailed(format!(
                "{OP}: WHAT: axis {axis} is out of range for rank {rank}. \
                 WHY: every resize axis must identify an input dimension. \
                 HOW: use axes in [-{rank}, {rank})."
            )));
        }
        let normalized = normalized as usize;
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
            for o in 0..outer {
                let src_base = o * in_dim * inner;
                let dst_base = o * out_dim * inner;
                for (out_idx, taps) in axis_map.iter().enumerate() {
                    let dst_slice = &mut next[dst_base + out_idx * inner..][..inner];
                    for &(in_idx, weight) in taps {
                        let src_slice = &current[src_base + in_idx * inner..][..inner];
                        for (dst, &src) in dst_slice.iter_mut().zip(src_slice) {
                            *dst += src * weight;
                        }
                    }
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

    fn weighted_sample<T: Copy>(
        input: &[T],
        to_f64: impl Copy + Fn(T) -> f64,
        strides: &[usize],
        samples: &[&[(usize, f64)]],
        axis: usize,
        offset: usize,
        weight: f64,
    ) -> f64 {
        if axis == samples.len() {
            return to_f64(input[offset]) * weight;
        }
        samples[axis]
            .iter()
            .map(|&(index, axis_weight)| {
                Self::weighted_sample(
                    input,
                    to_f64,
                    strides,
                    samples,
                    axis + 1,
                    offset + index * strides[axis],
                    weight * axis_weight,
                )
            })
            .sum()
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_nearest<T: Copy + Send + Sync>(
        input: &[T],
        input_strides: &[usize],
        output_shape: &[usize],
        output_numel: usize,
        sample_maps: &[Vec<Vec<(usize, f64)>>],
        outside_maps: &[Vec<bool>],
        extrapolation_value: T,
    ) -> Vec<T> {
        let sample = |linear_index: usize| {
            let mut remaining = linear_index;
            let mut offset = 0usize;
            for axis in (0..output_shape.len()).rev() {
                let output_axis_index = remaining % output_shape[axis];
                remaining /= output_shape[axis];
                if outside_maps[axis][output_axis_index] {
                    return extrapolation_value;
                }
                offset += sample_maps[axis][output_axis_index][0].0 * input_strides[axis];
            }
            input[offset]
        };
        let parallel_threshold = rayon::current_num_threads().saturating_mul(32 * 1024);
        if output_numel >= parallel_threshold {
            (0..output_numel).into_par_iter().map(sample).collect()
        } else {
            (0..output_numel).map(sample).collect()
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_weighted<T: Copy>(
        input: &[T],
        to_f64: impl Copy + Fn(T) -> f64,
        from_f64: impl Copy + Fn(f64) -> T,
        input_strides: &[usize],
        output_shape: &[usize],
        output_numel: usize,
        sample_maps: &[Vec<Vec<(usize, f64)>>],
        outside_maps: &[Vec<bool>],
        extrapolation_value: T,
    ) -> Vec<T> {
        let mut output = Vec::with_capacity(output_numel);
        let mut output_index = vec![0usize; output_shape.len()];
        let mut selected_samples: Vec<&[(usize, f64)]> = vec![&[]; output_shape.len()];
        for linear_index in 0..output_numel {
            let outside_roi =
                (0..output_index.len()).any(|axis| outside_maps[axis][output_index[axis]]);
            output.push(if outside_roi {
                extrapolation_value
            } else {
                for axis in 0..output_index.len() {
                    selected_samples[axis] = &sample_maps[axis][output_index[axis]];
                }
                from_f64(Self::weighted_sample(
                    input,
                    to_f64,
                    input_strides,
                    &selected_samples,
                    0,
                    0,
                    1.0,
                ))
            });
            if linear_index + 1 < output_numel {
                next_index(output_shape, &mut output_index);
            }
        }
        output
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
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        check_arity(OP, inputs, outputs, 1, 4, 1)?;
        if inputs[0].dtype != outputs[0].dtype {
            return Err(EpError::KernelFailed(format!(
                "{OP}: WHAT: input dtype {:?} differs from output dtype {:?}. \
                 WHY: Resize preserves the element type. HOW: allocate Y with X's dtype.",
                inputs[0].dtype, outputs[0].dtype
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

        if inputs[0].dtype == onnx_runtime_ir::DataType::Float64 {
            let input = to_dense::<f64>(&inputs[0])?;
            let extrap = f64::from(self.extrapolation_value);
            let output = if self.mode == Mode::Nearest {
                Self::execute_nearest(
                    &input,
                    &input_strides,
                    outputs[0].shape,
                    output_numel,
                    &sample_maps,
                    &outside_maps,
                    extrap,
                )
            } else if self.antialias {
                Self::separable_interpolate(
                    input,
                    inputs[0].shape,
                    outputs[0].shape,
                    &sample_maps,
                    &outside_maps,
                    extrap,
                )?
            } else {
                Self::execute_weighted(
                    &input,
                    |v| v,
                    |v| v,
                    &input_strides,
                    outputs[0].shape,
                    output_numel,
                    &sample_maps,
                    &outside_maps,
                    extrap,
                )
            };
            return write_dense::<f64>(&mut outputs[0], &output);
        }

        let input = to_dense_f32_widen(OP, &inputs[0])?;
        if self.mode == Mode::Nearest {
            let output = Self::execute_nearest(
                &input,
                &input_strides,
                outputs[0].shape,
                output_numel,
                &sample_maps,
                &outside_maps,
                self.extrapolation_value,
            );
            return write_dense_f32_narrow(OP, &mut outputs[0], &output);
        }

        if self.antialias {
            let mut input_f64 = Vec::<f64>::new();
            input_f64.try_reserve_exact(input.len()).map_err(|err| {
                EpError::KernelFailed(format!(
                    "{OP}: WHAT: cannot allocate {} f64 input elements ({err}). \
                     WHY: Resize antialias buffer exceeds available memory. \
                     HOW: reduce input dimensions.",
                    input.len()
                ))
            })?;
            input_f64.extend(input.iter().map(|&v| f64::from(v)));
            let output_f64 = Self::separable_interpolate(
                input_f64,
                inputs[0].shape,
                outputs[0].shape,
                &sample_maps,
                &outside_maps,
                f64::from(self.extrapolation_value),
            )?;
            let output: Vec<f32> = output_f64.into_iter().map(|v| v as f32).collect();
            return write_dense_f32_narrow(OP, &mut outputs[0], &output);
        }

        let output = Self::execute_weighted(
            &input,
            f64::from,
            |v| v as f32,
            &input_strides,
            outputs[0].shape,
            output_numel,
            &sample_maps,
            &outside_maps,
            self.extrapolation_value,
        );
        write_dense_f32_narrow(OP, &mut outputs[0], &output)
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
}
