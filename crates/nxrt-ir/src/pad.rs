//! Shared ONNX Pad dtype and packed-coordinate contracts for native EPs.

use crate::DataType;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Mode {
    Constant,
    Reflect,
    Edge,
    Wrap,
}

/// Packed elements can be moved without conversion, but their raw encoding
/// must be in the Pad schema at the effective opset.
pub fn validate_dtype(dtype: DataType, opset: u64) -> Result<(), String> {
    let since = match dtype {
        DataType::Int4 | DataType::Uint4 => 21,
        DataType::Float4E2M1 => 23,
        DataType::Float8E8M0 => 24,
        DataType::Int2 | DataType::Uint2 => 25,
        other if other.byte_size() != 0 => return Ok(()),
        other => {
            return Err(format!(
                "Pad has no native storage path for {other:?}; use a supported fixed-width dtype"
            ));
        }
    };
    if opset < since {
        return Err(format!(
            "Pad: {dtype:?} requires opset {since} or later, got {opset}; export the model with a newer opset"
        ));
    }
    Ok(())
}

/// The pinned ONNX reference casts numeric zero to the tensor's dtype.
/// E8M0 has no zero; its reference conversion produces the NaN code 0xff.
pub fn default_fill_byte(dtype: DataType) -> u8 {
    if dtype == DataType::Float8E8M0 {
        0xff
    } else {
        0
    }
}

pub struct PackedAxis {
    pub crop_start: usize,
    pub cropped: usize,
    pub pad_begin: i64,
    pub output: usize,
}

/// For indexed modes, the sampling domain is the cropped input, not the
/// original axis. A constant pad of a fully cropped axis has no source lanes.
pub fn packed_axis(
    mode: Mode,
    axis: usize,
    dim: usize,
    begin: i64,
    end: i64,
) -> Result<PackedAxis, String> {
    if i64::try_from(dim).is_err() {
        return Err(format!(
            "Pad: input extent {dim} on axis {axis} exceeds signed coordinate range; reduce the input shape"
        ));
    }
    let output = dim as i128 + i128::from(begin) + i128::from(end);
    let output = usize::try_from(output)
        .ok()
        .filter(|&n| i64::try_from(n).is_ok())
        .ok_or_else(|| format!(
            "Pad: axis {axis} (extent {dim}) with pads ({begin}, {end}) has an invalid output extent; reduce padding/cropping"
        ))?;
    let crop_start = u128::from(begin.min(0).unsigned_abs());
    let crop_end = u128::from(end.min(0).unsigned_abs());
    let cropped = (dim as u128).saturating_sub(crop_start + crop_end) as usize;
    let pad_begin = begin.max(0);
    let pad_end = end.max(0);
    if output != 0 && mode != Mode::Constant && cropped == 0 {
        return Err(format!(
            "Pad: {mode:?} cannot sample axis {axis} after cropping removes every element; reduce the crop or use constant mode"
        ));
    }
    if mode == Mode::Reflect
        && (pad_begin != 0 || pad_end != 0)
        && (cropped < 2
            || pad_begin as u128 >= cropped as u128
            || pad_end as u128 >= cropped as u128
            || 2 * (cropped as u128 - 1) > i64::MAX as u128)
    {
        return Err(format!(
            "Pad: reflect pads at axis {axis} must fit the cropped extent {cropped} (at least two elements, each pad smaller than the extent); reduce padding/cropping"
        ));
    }
    Ok(PackedAxis {
        crop_start: crop_start.min(dim as u128) as usize,
        cropped,
        pad_begin,
        output,
    })
}

/// ONNX padding parameters shared by a plugin's shape and compute paths.
#[derive(Clone, Debug)]
pub struct Parameters {
    pub mode: Mode,
    pub pads: Option<Vec<i64>>,
    pub value: f32,
    pub value_input: bool,
    pub axes_input: bool,
}

impl Parameters {
    pub fn parse(node: &crate::Node, opset: u64) -> Result<Self, &'static str> {
        if node.op_type != "Pad"
            || !node.is_default_domain()
            || opset < 2
            || !node.inputs.first().is_some_and(Option::is_some)
            || !matches!(node.outputs.as_slice(), [Some(_)])
        {
            return Err("Pad needs a data input and one tensor output");
        }
        let modern = opset >= 11;
        if (modern && (node.inputs.len() > 4 || !node.inputs.get(1).is_some_and(Option::is_some)))
            || (!modern && node.inputs.len() != 1)
        {
            return Err(
                "Pad expects attribute pads before opset 11 and a pads input from opset 11",
            );
        }
        let axes_input = node.inputs.get(3).is_some_and(Option::is_some);
        if axes_input && opset < 18 {
            return Err("Pad axes input requires opset 18 or later");
        }
        let mut mode = Mode::Constant;
        let mut pads = None;
        let mut fill = 0.0;
        for (name, value) in &node.attributes {
            match name.as_str() {
                "mode" => {
                    mode = match value.as_str() {
                        Some("constant") => Mode::Constant,
                        Some("reflect") => Mode::Reflect,
                        Some("edge") => Mode::Edge,
                        Some("wrap") if opset >= 19 => Mode::Wrap,
                        _ => {
                            return Err(
                                "Pad mode must be constant, reflect, edge, or wrap at opset 19+",
                            );
                        }
                    }
                }
                "pads" if !modern => {
                    pads = Some(
                        value
                            .as_ints()
                            .ok_or("Pad pads attribute must be an integer list")?
                            .to_vec(),
                    )
                }
                "value" if !modern => {
                    fill = value
                        .as_float()
                        .ok_or("Pad value attribute must be floating point")?
                }
                _ => return Err("Pad attribute is invalid for the operator revision"),
            }
        }
        if !modern && pads.is_none() {
            return Err("Pad attribute pads is missing");
        }
        Ok(Self {
            mode,
            pads,
            value: fill,
            value_input: node.inputs.get(2).is_some_and(Option::is_some),
            axes_input,
        })
    }

    pub fn plan(
        &self,
        shape: &[usize],
        runtime_pads: Option<&[i64]>,
        axes: Option<&[i64]>,
    ) -> Result<Vec<PackedAxis>, String> {
        let pads = self
            .pads
            .as_deref()
            .or(runtime_pads)
            .ok_or("Pad requires padding values")?;
        let selected = if self.axes_input {
            crate::squeeze::normalize_axes(axes.ok_or("Pad axes input is missing")?, shape.len())
                .map_err(|reason| format!("Pad: {reason}"))?
        } else {
            (0..shape.len()).collect()
        };
        if pads.len() != selected.len().saturating_mul(2) {
            return Err(format!(
                "Pad has {} pad entries for {} axes; supply a begin and end pad for each axis",
                pads.len(),
                selected.len()
            ));
        }
        let mut bounds = vec![(0, 0); shape.len()];
        for (index, axis) in selected.into_iter().enumerate() {
            bounds[axis] = (pads[index], pads[index + pads.len() / 2]);
        }
        bounds
            .into_iter()
            .zip(shape)
            .enumerate()
            .map(|(axis, ((begin, end), &dim))| packed_axis(self.mode, axis, dim, begin, end))
            .collect()
    }
}
