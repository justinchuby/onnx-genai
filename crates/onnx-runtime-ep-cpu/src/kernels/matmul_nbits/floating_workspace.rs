//! One borrowed layout for external float conversion and final output staging.
//! Original weight views keep cache identity; this owns no backing or policy.
use std::alloc::Layout;

use onnx_runtime_ep_api::{Result, TensorMut, TensorView, WorkspaceLayout, WorkspaceRequirement};
use onnx_runtime_ir::DataType;

use super::decoder_workspace::DecoderPlan;
use super::dense_inputs::DenseInputSources;
use super::{MatMulNBitsKernel, error};
use crate::kernels::projection_input::ProjectionInput;
use crate::strided::validate_host_storage;

pub(super) struct FloatingWorkspace<'a> {
    pub(super) activation: ProjectionInput<'a>,
    pub(super) bias: Option<ProjectionInput<'a>>,
    pub(super) layout: WorkspaceLayout<8>,
    preferred_layout: WorkspaceLayout<8>,
    pub(super) decoder: Option<DecoderPlan>,
    pub(super) can_prepack: bool,
    pub(super) dense: Option<crate::kernels::matmul::dense_workspace::Plan>,
    pub(super) borrowed_int4: Option<super::BorrowedInt4<'a>>,
    #[cfg(target_arch = "x86_64")]
    pub(super) quant: Option<super::gebp_workspace::QuantWorkspace<'a>>,
    pub(super) weights: DenseInputSources<'a>,
    pub(super) direct_output: bool,
    pub(super) output_elements: usize,
}

impl<'a> FloatingWorkspace<'a> {
    pub(super) fn new(
        kernel: &MatMulNBitsKernel,
        inputs: &'a [TensorView<'a>],
        output: &TensorMut,
    ) -> Result<Self> {
        let (k, n) = (kernel.k, kernel.n);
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
        let output_view = TensorView::new(
            onnx_runtime_ep_api::DevicePtr(output.data.0.cast_const()),
            output.dtype,
            output.shape,
            output.strides,
            output.device,
        )
        .with_byte_offset(output.byte_offset);
        let output_geometry = match output.dtype {
            DataType::Float32 => validate_host_storage::<f32>("MatMulNBits", "Y", &output_view)?,
            DataType::Float16 => {
                validate_host_storage::<half::f16>("MatMulNBits", "Y", &output_view)?
            }
            DataType::BFloat16 => {
                validate_host_storage::<half::bf16>("MatMulNBits", "Y", &output_view)?
            }
            _ => unreachable!("validated output dtype"),
        };
        let output_elements = output_geometry.elements();
        let output_layout = Layout::array::<f32>(output_elements).map_err(|_| {
            error("Y exceeds addressable f32 compute capacity; reduce output dimensions")
        })?;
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
        let weights = DenseInputSources::new(
            kernel,
            &inputs[1],
            &inputs[2],
            inputs.get(3).filter(|v| !v.is_absent()),
            inputs.get(4).filter(|v| !v.is_absent()),
        )?;
        let direct_output = output.dtype == DataType::Float32
            && output.is_contiguous()
            && (output_elements == 0 || output_view.data_ptr::<f32>().is_aligned())
            && !activation.geometry().overlaps(output_geometry)
            && !bias
                .as_ref()
                .is_some_and(|v| v.geometry().overlaps(output_geometry))
            && !weights.overlaps(output_geometry);
        // A/Y leading dimensions already match. A nonempty Y proves N>0;
        // reuse its checked element count rather than rescan the shape.
        let decoder = if output_elements == 0 {
            None
        } else {
            Some(DecoderPlan::new(output_elements / n, k, n)?)
        };
        let can_prepack = kernel.can_prepack_inputs(inputs);
        let borrowed_int4 = if output_elements == 0 || kernel.round_affine_weights {
            None
        } else {
            super::BorrowedInt4::new(kernel, inputs, can_prepack)
        };
        #[cfg(target_arch = "x86_64")]
        let quant = if output_elements == 0 {
            None
        } else {
            super::gebp_workspace::QuantWorkspace::new(
                kernel,
                inputs,
                output_elements / n,
                borrowed_int4,
            )?
        };
        let mut dense = if output_elements == 0
            || output_elements / n <= 1
            || kernel.k == 0
            || kernel.round_affine_weights
            || kernel.weight_prepacked
            // A cache miss may stream rows even when the expanded full f32 B
            // cannot form a Rust slice. Do not reject that reachable decoder
            // merely to plan an impossible dense materialization.
            || k.checked_mul(n).is_none_or(|elements| Layout::array::<f32>(elements).is_err())
            || borrowed_int4.is_some()
            || (kernel.bits == 2 && inputs.get(4).is_none_or(|v| v.is_absent()))
            || (kernel.bits == 4
                && kernel.accuracy_level == 4
                && inputs.get(4).is_none_or(|v| v.is_absent()))
        {
            None
        } else {
            #[cfg(target_arch = "x86_64")]
            let quant_completes = quant.as_ref().is_some_and(|p| p.is_int8());
            #[cfg(not(target_arch = "x86_64"))]
            let quant_completes = false;
            if quant_completes {
                None
            } else {
                crate::kernels::matmul::dense_workspace::Plan::optional(
                    crate::backend::CpuBackend::auto_detect(),
                    output_elements / n,
                    k,
                    n,
                    crate::kernels::matmul::dense_workspace::Scheduling::Parallel,
                )?
            }
        };
        let (layout, preferred_layout) = if output_elements == 0 {
            (WorkspaceLayout::EMPTY, WorkspaceLayout::EMPTY)
        } else {
            let [packed, scales, zero_points, groups] = weights.regions()?;
            let decoded_projection = decoder
                .as_ref()
                .map(DecoderPlan::region)
                .transpose()?
                .unwrap_or(Layout::new::<()>());
            #[cfg(target_arch = "x86_64")]
            let decoded_projection = {
                let quant_bytes = quant.as_ref().map_or(0, |p| p.region().size());
                Layout::array::<f32>(decoded_projection.size().max(quant_bytes) / std::mem::size_of::<f32>())
                    .map_err(|_| error("decoder/GEBP phase exceeds addressable capacity; reduce projection dimensions"))?
            };
            let regions = [
                region("A", activation.staging_elements())?,
                region(
                    "bias",
                    bias.as_ref().map_or(0, ProjectionInput::staging_elements),
                )?,
                if direct_output {
                    Layout::new::<[f32; 0]>()
                } else {
                    output_layout
                },
                packed,
                scales,
                zero_points,
                groups,
                decoded_projection,
            ];
            let layout = WorkspaceLayout::new(regions)?;
            let mut preferred_regions = regions;
            preferred_regions[7] = Layout::array::<f32>(
                decoded_projection
                    .size()
                    .max(dense.as_ref().map_or(0, |p| p.region().size()))
                    / std::mem::size_of::<f32>(),
            )
            .map_err(|_| {
                error("preferred dense GEMM phase exceeds capacity; reduce projection dimensions")
            })?;
            // All regions already have valid Layouts. This constructor can
            // fail only when their aggregate exceeds addressable capacity;
            // optional packing must not invalidate the executable minimum.
            let preferred = match WorkspaceLayout::new(preferred_regions) {
                Ok(preferred) => preferred,
                Err(_) => {
                    dense = None;
                    layout
                }
            };
            (layout, preferred)
        };
        Ok(Self {
            activation,
            bias,
            decoder,
            can_prepack,
            dense,
            borrowed_int4,
            #[cfg(target_arch = "x86_64")]
            quant,
            weights,
            layout,
            preferred_layout,
            direct_output,
            output_elements,
        })
    }

    /// Select one complete funded layout before reading any input. Intermediate
    /// offers retain the baseline; no NN owner is allocated or re-requested.
    pub(super) fn layout_for_offer(
        &self,
        workspace: Option<onnx_runtime_ep_api::WorkspaceView>,
    ) -> WorkspaceLayout<8> {
        if workspace.map_or(0, |v| v.bytes()) >= self.preferred_layout.bytes() {
            self.preferred_layout
        } else {
            self.layout
        }
    }

    pub(super) fn requirement(&self) -> WorkspaceRequirement {
        if self.layout.bytes() == 0 {
            return WorkspaceRequirement::NONE;
        }
        WorkspaceRequirement {
            capacity: onnx_runtime_ep_api::CapacityRange::new(
                self.layout.bytes() as u64,
                self.preferred_layout.bytes() as u64,
            )
            .expect("optional NN phase extends the executable minimum"),
            alignment: self.layout.alignment(),
            ..WorkspaceRequirement::NONE
        }
    }
}
