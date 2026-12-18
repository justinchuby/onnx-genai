//! Portable sampling geometry for ONNX `Resize` and legacy `Upsample`.

use std::borrow::Cow;

use nxrt_ep_api::tensor::host::{to_dense_bytes, to_dense_f32, to_dense_i64};
use nxrt_ep_api::{EpError, Result, TensorView};
use nxrt_ir::{Attribute, DataType, Node, try_resolve_axis};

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

enum GeometryInputs {
    Resize10,
    Resize11,
    UpsampleAttribute(Vec<f32>),
    UpsampleInput,
}

/// Parsed sampling rules, independent of data dtype, storage and backend admission.
pub struct ResizeSampling {
    geometry: GeometryInputs,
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

/// Ordered per-axis taps and extrapolation masks; empty for an empty output.
pub struct ResizeSamplingTables {
    pub sample_maps: Vec<Vec<Vec<(usize, f64)>>>,
    pub outside_maps: Vec<Vec<bool>>,
    pub nearest: bool,
    pub extrapolation: f32,
}

fn unsupported_attribute(name: &str, value: &str, expected: &str) -> EpError {
    EpError::KernelFailed(format!(
        "{OP}: WHAT: unsupported {name} {value:?}. WHY: this value is not implemented by the \
         sampling plan. HOW: use one of {expected}, or route this node to another EP."
    ))
}

fn normalize_axes(raw: Option<&[i64]>, rank: usize) -> Result<Vec<usize>> {
    let Some(raw) = raw.filter(|axes| !axes.is_empty()) else {
        return Ok((0..rank).collect());
    };
    let mut axes = Vec::with_capacity(raw.len());
    for &axis in raw {
        let Some(normalized) = try_resolve_axis(axis, rank) else {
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

fn round_aspect_extent(input: usize, numerator: usize, denominator: usize) -> Result<usize> {
    let product = (input as u128)
        .checked_mul(numerator as u128)
        .ok_or_else(|| EpError::KernelFailed(format!("{OP}: aspect-ratio extent overflow")))?;
    let denominator = denominator as u128;
    usize::try_from((product + denominator / 2) / denominator).map_err(|_| {
        EpError::KernelFailed(format!("{OP}: aspect-ratio output extent exceeds usize"))
    })
}

fn decode_control<const WIDTH: usize, T>(
    input: &TensorView,
    decode: impl Fn([u8; WIDTH]) -> T,
) -> Result<Vec<T>> {
    let bytes = to_dense_bytes(input)?;
    let (elements, _) = bytes.as_chunks::<WIDTH>();
    let mut values = Vec::new();
    values.try_reserve_exact(elements.len()).map_err(|err| {
        EpError::KernelFailed(format!(
            "{OP}: cannot decode {} {:?} control values ({err}); reduce the control tensor shape",
            elements.len(),
            input.dtype
        ))
    })?;
    values.extend(elements.iter().copied().map(decode));
    Ok(values)
}

fn read_float_control(input: &TensorView) -> Result<Vec<f32>> {
    match input.dtype {
        DataType::Float32 => to_dense_f32(input),
        DataType::Float16 => decode_control(input, |bytes| {
            half::f16::from_bits(u16::from_ne_bytes(bytes)).to_f32()
        }),
        DataType::BFloat16 => decode_control(input, |bytes| {
            half::bf16::from_bits(u16::from_ne_bytes(bytes)).to_f32()
        }),
        DataType::Float64 => decode_control(input, |bytes| f64::from_ne_bytes(bytes) as f32),
        dtype => Err(EpError::KernelFailed(format!(
            "{OP}: control dtype {dtype:?} is not floating-point; use FP16, BF16, FP32 or FP64"
        ))),
    }
}

fn validate_upsample_scales(scales: &[f32], rank: usize) -> Result<()> {
    if scales.len() != rank {
        return Err(EpError::KernelFailed(format!(
            "Upsample: expected one scale per input axis ({rank}), got {}; supply {rank} scales",
            scales.len()
        )));
    }
    if let Some(scale) = scales
        .iter()
        .find(|scale| !scale.is_finite() || **scale < 1.0)
    {
        return Err(EpError::KernelFailed(format!(
            "Upsample scale must be finite and at least 1, got {scale}; use Resize for downsampling"
        )));
    }
    Ok(())
}

impl ResizeSampling {
    /// Parse the attributes for a resolved Resize kernel revision.
    pub fn parse_resize(node: &Node, since_version: u32) -> Result<Self> {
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
        let geometry = if since_version == 10 {
            GeometryInputs::Resize10
        } else {
            GeometryInputs::Resize11
        };
        Self::parse_attributes(geometry, mode, |name| node.attr(name))
    }

    /// Parse Upsample's versioned scale sources and use asymmetric Resize geometry.
    pub fn parse_upsample(node: &Node, opset: u64, rank: usize) -> Result<Self> {
        let invalid =
            |reason: &str| EpError::KernelFailed(format!("Upsample opset {opset}: {reason}"));
        let mode = match node.attr("mode") {
            None => "nearest",
            Some(mode) => mode.as_str().ok_or_else(|| {
                invalid("mode must be a string; use nearest or the opset's linear mode")
            })?,
        };
        let (geometry, allowed): (_, &[&str]) = match opset {
            1..=6 if matches!(node.inputs(), [Some(_)]) && rank == 4 => {
                let scale = |name| {
                    node.attr(name)
                        .and_then(Attribute::as_float)
                        .ok_or_else(|| {
                            invalid("provide Float height_scale and width_scale attributes")
                        })
                };
                let scales = vec![1.0, 1.0, scale("height_scale")?, scale("width_scale")?];
                (
                    GeometryInputs::UpsampleAttribute(scales),
                    &["height_scale", "width_scale"],
                )
            }
            7..=8 if matches!(node.inputs(), [Some(_)]) => {
                let Some(Attribute::Floats(scales)) = node.attr("scales") else {
                    return Err(invalid("provide a Float list in the scales attribute"));
                };
                (
                    GeometryInputs::UpsampleAttribute(scales.clone()),
                    &["scales"],
                )
            }
            9 if matches!(node.inputs(), [Some(_), Some(_)]) => {
                (GeometryInputs::UpsampleInput, &[])
            }
            1..=6 => return Err(invalid("provide a single rank-4 input X")),
            7..=8 => return Err(invalid("provide a single input X")),
            9 => return Err(invalid("provide X and a scales input")),
            _ => {
                return Err(invalid(
                    "use Upsample opset 1 through 9 or replace the node with Resize",
                ));
            }
        };
        let mode = match (opset, mode) {
            (_, "nearest") => Mode::Nearest,
            (1..=6, "bilinear") | (7..=9, "linear") => Mode::Linear,
            (1..=6, _) => return Err(invalid("set mode to nearest or bilinear")),
            _ => return Err(invalid("set mode to nearest or linear")),
        };
        if let Some(name) = node
            .attributes
            .keys()
            .find(|name| name.as_str() != "mode" && !allowed.contains(&name.as_str()))
        {
            return Err(invalid(&format!("remove unsupported attribute {name:?}")));
        }
        if let GeometryInputs::UpsampleAttribute(scales) = &geometry {
            validate_upsample_scales(scales, rank)?;
        }
        Self::parse_attributes(geometry, mode, |_| None)
    }

    fn parse_attributes<'a>(
        geometry: GeometryInputs,
        mode: Mode,
        attr: impl Fn(&str) -> Option<&'a Attribute>,
    ) -> Result<Self> {
        let legacy = !matches!(geometry, GeometryInputs::Resize11);
        let coordinate_default = if legacy { "asymmetric" } else { "half_pixel" };
        let coordinate_mode = match attr("coordinate_transformation_mode")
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
        let nearest_default = if legacy {
            "floor"
        } else {
            "round_prefer_floor"
        };
        let nearest_mode = match attr("nearest_mode")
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
        let aspect_policy = match attr("keep_aspect_ratio_policy")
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

        Ok(Self {
            geometry,
            mode,
            coordinate_mode,
            nearest_mode,
            cubic_coeff_a: attr("cubic_coeff_a")
                .and_then(Attribute::as_float)
                .unwrap_or(-0.75) as f64,
            exclude_outside: attr("exclude_outside")
                .and_then(Attribute::as_int)
                .unwrap_or(0)
                != 0,
            extrapolation_value: attr("extrapolation_value")
                .and_then(Attribute::as_float)
                .unwrap_or(0.0),
            antialias: attr("antialias").and_then(Attribute::as_int).unwrap_or(0) != 0,
            axes: attr("axes")
                .and_then(Attribute::as_ints)
                .map(<[i64]>::to_vec),
            aspect_policy,
        })
    }

    /// Whether the node requested antialiasing.
    pub fn antialias(&self) -> bool {
        self.antialias
    }

    /// Compute sampling coordinates and weights from X's shape and host controls, without reading X.
    pub fn sampling_tables(
        &self,
        inputs: &[TensorView],
        output_shape: &[usize],
    ) -> Result<ResizeSamplingTables> {
        match self.geometry {
            GeometryInputs::Resize10 if inputs.len() != 2 => {
                return Err(EpError::KernelFailed(format!(
                    "{OP}: expected X and scales for opset 10"
                )));
            }
            GeometryInputs::Resize11 if !(1..=4).contains(&inputs.len()) => {
                return Err(EpError::KernelFailed(format!(
                    "{OP}: expected up to four input slots"
                )));
            }
            _ => {}
        }
        let [input, ..] = inputs else {
            return Err(EpError::KernelFailed("Upsample: expected input X".into()));
        };
        let input_shape = input.shape;
        let axes = normalize_axes(self.axes.as_deref(), input_shape.len())?;
        let (roi_input, scales_data, sizes_data) = match &self.geometry {
            GeometryInputs::UpsampleAttribute(scales) => {
                (None, Some(Cow::Borrowed(scales.as_slice())), None)
            }
            GeometryInputs::UpsampleInput => {
                let [_, scales] = inputs else {
                    return Err(EpError::KernelFailed(
                        "Upsample: expected X and a scales input".into(),
                    ));
                };
                if scales.is_absent()
                    || scales.dtype != DataType::Float32
                    || scales.shape != [input_shape.len()]
                {
                    return Err(EpError::KernelFailed(format!(
                        "Upsample: supply scales as a vector of {} FP32 values (one per input axis)",
                        input_shape.len()
                    )));
                }
                let scales = to_dense_f32(scales)?;
                validate_upsample_scales(&scales, input_shape.len())?;
                (None, Some(Cow::Owned(scales)), None)
            }
            geometry => {
                let (roi_input, scales_input, sizes_input) =
                    if matches!(geometry, GeometryInputs::Resize10) {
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
                    .map(read_float_control)
                    .transpose()?
                    .map(Cow::Owned);
                let sizes_data = sizes_input.map(to_dense_i64).transpose()?;
                (roi_input, scales_data, sizes_data)
            }
        };
        let control_len = scales_data.as_ref().map_or_else(
            || sizes_data.as_ref().map_or(0, Vec::len),
            |scales| scales.len(),
        );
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
            input_shape,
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
            let roi: Vec<f64> = if roi_input.dtype == DataType::Float64 {
                decode_control(roi_input, f64::from_ne_bytes)?
            } else {
                read_float_control(roi_input)?
                    .into_iter()
                    .map(f64::from)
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
        if input_shape.contains(&0) {
            return Err(EpError::KernelFailed(format!(
                "{OP}: WHAT: input shape {input_shape:?} contains a zero extent for non-empty output {output_shape:?}. \
                 WHY: interpolation cannot sample an empty axis. \
                 HOW: provide non-empty resized axes or an empty output shape."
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
                        input_shape[axis],
                        output_shape[axis],
                        effective_scales[axis],
                        roi[position],
                        roi[axes.len() + position],
                    );
                    let outside = self.coordinate_mode == CoordinateMode::TfCropAndResize
                        && (!coordinate.is_finite()
                            || coordinate < 0.0
                            || coordinate > input_shape[axis].saturating_sub(1) as f64);
                    axis_outside.push(outside);
                    if outside {
                        axis_samples.push(Vec::new());
                    } else {
                        axis_samples.push(self.axis_samples(
                            coordinate,
                            input_shape[axis],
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
                    return self
                        .antialias_samples(coordinate, size, scale, 2.0, |x| self.cubic_weight(x));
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::Owned;
    use nxrt_ep_api::DevicePtr;
    use nxrt_ir::{DeviceId, NodeId, ValueId};

    #[test]
    fn resize_reads_strided_half_scales() {
        let x = Owned::zeros_f32(&[2, 2]);
        let node = Node::new(NodeId(0), OP, vec![], vec![]);
        let sampling = ResizeSampling::parse_resize(&node, 10).unwrap();
        for (dtype, bits) in [
            (DataType::Float16, [0x4000u16, 0, 0x4200]),
            (DataType::BFloat16, [0x4000, 0, 0x4040]),
        ] {
            let scales = TensorView::new(
                DevicePtr(bits.as_ptr().cast()),
                dtype,
                &[2],
                &[2],
                DeviceId::cpu(),
            );
            let plan = sampling
                .sampling_tables(&[x.view(), scales], &[4, 6])
                .unwrap();
            assert_eq!(plan.sample_maps[0][2], [(1, 1.0)]);
            assert_eq!(plan.sample_maps[1][2], [(0, 1.0)]);
            assert_eq!(plan.sample_maps[1][3], [(1, 1.0)]);
        }
    }

    #[test]
    fn resize_keeps_fp64_roi_boundary_with_int32_sizes() {
        let x = Owned::zeros_f32(&[2]);
        let sizes = Owned::i32(&[1], &[2]);
        let roi = [0.0, f64::NAN, 1.0 + f64::EPSILON];
        let roi = TensorView::new(
            DevicePtr(roi.as_ptr().cast()),
            DataType::Float64,
            &[2],
            &[2],
            DeviceId::cpu(),
        );
        let mut node = Node::new(NodeId(0), OP, vec![], vec![]);
        node.attributes.insert(
            "coordinate_transformation_mode".into(),
            Attribute::String("tf_crop_and_resize".into()),
        );
        let plan = ResizeSampling::parse_resize(&node, 11)
            .unwrap()
            .sampling_tables(
                &[
                    x.view(),
                    roi,
                    TensorView::absent(DataType::Float32),
                    sizes.view(),
                ],
                &[2],
            )
            .unwrap();
        assert_eq!(plan.outside_maps, [vec![false, true]]);
        assert_eq!(plan.sample_maps[0], [vec![(0, 1.0)], vec![]]);
    }

    #[test]
    fn resize_legacy_upsample_resolves_attribute_and_runtime_scales() {
        let x = Owned::zeros_f32(&[1, 1, 2, 2]);
        let mut node = Node::new(
            NodeId(0),
            "Upsample",
            vec![Some(ValueId(0))],
            vec![ValueId(2)],
        );
        node.attributes.extend([
            ("mode".into(), Attribute::String("bilinear".into())),
            ("height_scale".into(), Attribute::Float(2.0)),
            ("width_scale".into(), Attribute::Float(2.0)),
        ]);
        let old = ResizeSampling::parse_upsample(&node, 6, 4)
            .unwrap()
            .sampling_tables(&[x.view()], &[1, 1, 4, 4])
            .unwrap();
        node.attributes.clear();
        node.attributes.extend([
            ("mode".into(), Attribute::String("linear".into())),
            ("scales".into(), Attribute::Floats(vec![1.0, 1.0, 2.0, 2.0])),
        ]);
        let newer = ResizeSampling::parse_upsample(&node, 8, 4)
            .unwrap()
            .sampling_tables(&[x.view()], &[1, 1, 4, 4])
            .unwrap();
        assert_eq!(old.sample_maps[3][1], [(0, 0.5), (1, 0.5)]);
        assert_eq!(newer.sample_maps, old.sample_maps);
        assert!(ResizeSampling::parse_upsample(&node, 6, 4).is_err());

        let node = Node::new(
            NodeId(0),
            "Upsample",
            vec![Some(ValueId(0)), Some(ValueId(1))],
            vec![ValueId(2)],
        );
        let runtime = ResizeSampling::parse_upsample(&node, 9, 4).unwrap();
        for factor in [2, 3] {
            let scales = Owned::f32(&[4], &[1.0, 1.0, 2.0, factor as f32]);
            let plan = runtime
                .sampling_tables(&[x.view(), scales.view()], &[1, 1, 4, 2 * factor])
                .unwrap();
            assert_eq!(plan.sample_maps[3][factor - 1], [(0, 1.0)]);
            assert_eq!(plan.sample_maps[3][factor], [(1, 1.0)]);
        }
        let scales = Owned::f32(&[4], &[1.0, 1.0, 0.5, 2.0]);
        assert!(
            runtime
                .sampling_tables(&[x.view(), scales.view()], &[1, 1, 1, 4])
                .is_err()
        );
    }
}
