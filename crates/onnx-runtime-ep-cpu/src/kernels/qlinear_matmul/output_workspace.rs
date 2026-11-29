//! One accumulator plus an optional whole-result publication stage.
//! Planning validates descriptors only; it never reads input payloads.
use super::Geometry;
use crate::strided::{HostStorageGeometry, validate_host_storage};
use onnx_runtime_ep_api::{
    CapacityRange, DevicePtr, EpError, Result, TensorMut, TensorView, WorkspaceLayout,
    WorkspaceRequirement, WorkspaceView,
};
use onnx_runtime_ir::DataType;
use std::alloc::Layout;

pub(super) fn accumulator_region(geometry: &Geometry) -> Result<Layout> {
    Layout::array::<i32>(geometry.tile_len).map_err(|_| EpError::KernelFailed(format!(
        "QLinearMatMul accumulator [{}, {}] exceeds addressable i32 workspace; reduce the matrix dimensions",
        geometry.m, geometry.n
    )))
}

fn geometry(name: &str, view: &TensorView<'_>) -> Result<HostStorageGeometry> {
    match view.dtype {
        DataType::Int8 => validate_host_storage::<i8>("QLinearMatMul", name, view),
        DataType::Uint8 => validate_host_storage::<u8>("QLinearMatMul", name, view),
        DataType::Float32 => validate_host_storage::<f32>("QLinearMatMul", name, view),
        DataType::Float16 => validate_host_storage::<half::f16>("QLinearMatMul", name, view),
        DataType::BFloat16 => validate_host_storage::<half::bf16>("QLinearMatMul", name, view),
        other => Err(EpError::KernelFailed(format!(
            "QLinearMatMul: {name} has unsupported storage {other:?}; bind Int8/Uint8 operands and zero points with supported floating scales"
        ))),
    }
}

pub(super) struct Plan {
    layout: WorkspaceLayout<2>,
    staged: bool,
}

impl Plan {
    /// The caller has checked arity and resolved matrix geometry. All source
    /// spans, including negative strides and offsets, must be validated before
    /// admitting a direct mutable output borrow. Bounding spans may stage a
    /// sparse disjoint view conservatively; they must never miss an overlap.
    pub(super) fn new(g: &Geometry, inputs: &[TensorView], output: &TensorMut) -> Result<Self> {
        if output.shape != g.output_shape.as_slice() {
            return Err(EpError::KernelFailed(format!(
                "QLinearMatMul: output shape {:?} must be {:?}; bind the resolved matrix result shape",
                output.shape, g.output_shape
            )));
        }
        if !matches!(output.dtype, DataType::Int8 | DataType::Uint8) {
            return Err(EpError::KernelFailed(format!(
                "QLinearMatMul: output requires Int8 or Uint8, got {:?}; bind quantized output storage",
                output.dtype
            )));
        }
        let out = TensorView::new(
            DevicePtr(output.data.0.cast_const()),
            output.dtype,
            output.shape,
            output.strides,
            output.device,
        )
        .with_byte_offset(output.byte_offset);
        let out = geometry("output", &out)?;
        let mut staged = !output.is_contiguous();
        for (name, input) in [
            "A",
            "a_scale",
            "a_zero_point",
            "B",
            "b_scale",
            "b_zero_point",
            "y_scale",
            "y_zero_point",
        ]
        .into_iter()
        .zip(inputs)
        {
            // Do not short-circuit validation when an earlier source overlaps.
            staged |= geometry(name, input)?.overlaps(out);
        }
        let publication = Layout::array::<u8>(if staged { g.result_len } else { 0 })
            .map_err(|_| EpError::KernelFailed(format!(
                "QLinearMatMul output stage for {} bytes exceeds addressable workspace; reduce the broadcast result dimensions",
                g.result_len
            )))?;
        Ok(Self {
            layout: WorkspaceLayout::new([accumulator_region(g)?, publication])?,
            staged,
        })
    }

    pub(super) fn staged(&self) -> bool {
        self.staged
    }

    pub(super) fn requirement(&self) -> WorkspaceRequirement {
        if self.layout.bytes() == 0 {
            return WorkspaceRequirement::NONE;
        }
        WorkspaceRequirement {
            capacity: CapacityRange::exact(self.layout.bytes() as u64),
            alignment: self.layout.alignment(),
            ..WorkspaceRequirement::NONE
        }
    }

    pub(super) fn bind(&self, workspace: Option<WorkspaceView>) -> Result<[WorkspaceView; 2]> {
        self.layout
            .bind(workspace)
            .map_err(|source| EpError::Backend {
                operation: "QLinearMatMul output workspace",
                source: Box::new(source),
            })
    }
}
