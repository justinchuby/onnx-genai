//! One borrowed layout for external float conversion and final output staging.
//! Original weight views keep cache identity; this owns no backing or policy.
use std::{alloc::Layout, ops::Range};

use onnx_runtime_ep_api::{Result, TensorMut, TensorView, WorkspaceLayout, WorkspaceRequirement};
use onnx_runtime_ir::DataType;

use super::error;
use crate::kernels::projection_input::ProjectionInput;

pub(super) struct FloatingWorkspace<'a> {
    pub(super) activation: ProjectionInput<'a>,
    pub(super) bias: Option<ProjectionInput<'a>>,
    pub(super) layout: WorkspaceLayout<3>,
    pub(super) direct_output: bool,
    pub(super) output_elements: usize,
}

/// Descriptor-only checked span. Strided gaps conservatively count as overlap;
/// actual allocation bounds and initialized logical values belong to the owner.
fn storage_span(name: &str, view: &TensorView) -> Result<Option<Range<usize>>> {
    view.validate().map_err(|source| {
        error(format!(
            "{name} descriptor is invalid: {source}; bind valid Host storage"
        ))
    })?;
    if !view.device.is_host_accessible() {
        return Err(error(format!(
            "{name} must be Host-accessible, got {:?}; explicitly transfer it to CPU",
            view.device
        )));
    }
    if view.shape.contains(&0) {
        return Ok(None);
    }
    let bytes = view.dtype.byte_size();
    if bytes == 0 {
        return Err(error(format!(
            "{name} has unsupported zero-width dtype {:?}; bind a supported numeric tensor",
            view.dtype
        )));
    }
    let invalid = || {
        error(format!(
            "{name} shape {:?}, strides {:?}, byte_offset {} has an unaddressable byte span; bind valid Host storage with representable strides and offsets",
            view.shape, view.strides, view.byte_offset
        ))
    };
    let (mut low, mut high) = (0i128, 0i128);
    for (&dim, &stride) in view.shape.iter().zip(view.strides) {
        let extent = ((dim - 1) as i128)
            .checked_mul(i128::from(stride))
            .ok_or_else(invalid)?;
        if extent < 0 {
            low = low.checked_add(extent).ok_or_else(invalid)?;
        } else {
            high = high.checked_add(extent).ok_or_else(invalid)?;
        }
    }
    let low = low.checked_mul(bytes as i128).ok_or_else(invalid)?;
    let high = high
        .checked_add(1)
        .and_then(|n| n.checked_mul(bytes as i128))
        .ok_or_else(invalid)?;
    if high
        .checked_sub(low)
        .filter(|&n| n <= isize::MAX as i128)
        .is_none()
    {
        return Err(invalid());
    }
    let origin = (view.data.0 as usize)
        .checked_add(view.byte_offset)
        .ok_or_else(invalid)?;
    let address = |offset| {
        isize::try_from(offset)
            .ok()
            .and_then(|offset| origin.checked_add_signed(offset))
            .ok_or_else(invalid)
    };
    Ok(Some(address(low)?..address(high)?))
}

impl<'a> FloatingWorkspace<'a> {
    pub(super) fn new(
        k: usize,
        n: usize,
        inputs: &'a [TensorView<'a>],
        output: &TensorMut,
    ) -> Result<Self> {
        if !(3..=6).contains(&inputs.len()) {
            return Err(error(
                "float workspace needs 3..=6 input slots; bind complete MatMulNBits inputs",
            ));
        }
        let shape = inputs[0].shape;
        if shape.last() != Some(&k) {
            return Err(error(format!(
                "float workspace A must have rank >= 1 and last dimension K={k}, got {shape:?}; bind matching activation geometry"
            )));
        }
        let leading = &shape[..shape.len() - 1];
        if output.shape.last() != Some(&n) || output.shape[..output.shape.len() - 1] != *leading {
            return Err(error(format!(
                "float workspace Y shape {:?} must equal A leading shape {leading:?} followed by N={n}; bind matching output geometry",
                output.shape
            )));
        }
        if !output.device.is_host_accessible()
            || !matches!(
                output.dtype,
                DataType::Float32 | DataType::Float16 | DataType::BFloat16
            )
        {
            return Err(error(format!(
                "Y must be Host-accessible Float32, Float16 or BFloat16, got {:?} on {:?}; bind a supported CPU output",
                output.dtype, output.device
            )));
        }
        let output_elements = onnx_runtime_ir::checked_numel(output.shape)
            .ok_or_else(|| error("Y element count overflows; reduce output dimensions"))?;
        let output_layout = Layout::array::<f32>(output_elements).map_err(|_| {
            error("Y exceeds addressable f32 compute capacity; reduce output dimensions")
        })?;
        let output_view = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(output.data.0.cast_const()),
            output.dtype,
            output.shape,
            output.strides,
            output.device,
        )
        .with_byte_offset(output.byte_offset);
        let output_span = storage_span("Y", &output_view)?;
        let mut direct_output = output.dtype == DataType::Float32
            && output.is_contiguous()
            && output_span
                .as_ref()
                .is_none_or(|span| span.start.is_multiple_of(align_of::<f32>()));
        const NAMES: [&str; 6] = ["A", "B", "scales", "zero_points", "g_idx", "bias"];
        for (index, input) in inputs
            .iter()
            .enumerate()
            .filter(|(_, input)| !input.is_absent())
        {
            let source = storage_span(NAMES[index], input)?;
            if let (Some(source), Some(target)) = (source, &output_span)
                && source.start < target.end
                && target.start < source.end
            {
                direct_output = false;
            }
        }
        let activation = ProjectionInput::new("MatMulNBits", "A", &inputs[0])?;
        let bias = inputs
            .get(5)
            .filter(|v| !v.is_absent())
            .map(|v| {
                if v.shape != [n] {
                    return Err(error(format!(
                        "bias must have shape [{n}], got {:?}; bind one bias per output feature",
                        v.shape
                    )));
                }
                ProjectionInput::new("MatMulNBits", "bias", v)
            })
            .transpose()?;
        let region = |name: &str, elements| {
            Layout::array::<f32>(elements).map_err(|_| {
                error(format!(
                    "{name} conversion exceeds addressable capacity; reduce tensor dimensions"
                ))
            })
        };
        let layout = WorkspaceLayout::new([
            region(
                "A",
                if output_elements == 0 {
                    0
                } else {
                    activation.staging_elements()
                },
            )?,
            region(
                "bias",
                if output_elements == 0 {
                    0
                } else {
                    bias.as_ref().map_or(0, ProjectionInput::staging_elements)
                },
            )?,
            if direct_output {
                Layout::new::<[f32; 0]>()
            } else {
                output_layout
            },
        ])?;
        Ok(Self {
            activation,
            bias,
            layout,
            direct_output,
            output_elements,
        })
    }

    pub(super) fn requirement(&self) -> WorkspaceRequirement {
        if self.layout.bytes() == 0 {
            return WorkspaceRequirement::NONE;
        }
        WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::exact(self.layout.bytes() as u64),
            alignment: self.layout.alignment(),
            ..WorkspaceRequirement::NONE
        }
    }
}
