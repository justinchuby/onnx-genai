//! One operation loan for accumulation, publication and portable payloads.
//! Planning validates descriptors only; it never reads input payloads.
use super::super::packed_bytes::PackedByteSource;
use super::quant_sources::{OutputQuantization, QuantSource};
use super::{Geometry, QgemmRoute, is_quantized, qgemm_native};
use crate::strided::{HostStorageGeometry, validate_host_storage};
use onnx_runtime_ep_api::{
    CapacityRange, DevicePtr, EpError, Result, TensorMut, TensorView, WorkspaceLayout,
    WorkspaceRequirement, WorkspaceView,
};
use onnx_runtime_ir::DataType;
use onnx_runtime_ir::qlinear_matmul::{ScaleSupport, ScaleType};
use std::alloc::Layout;

pub(super) fn accumulator_region(geometry: &Geometry) -> Result<Layout> {
    Layout::array::<i32>(geometry.tile_len).map_err(|_| EpError::KernelFailed(format!(
        "QLinearMatMul accumulator [{}, {}] exceeds addressable i32 workspace; reduce the matrix dimensions",
        geometry.m, geometry.n
    )))
}

fn output_geometry(view: &TensorView<'_>) -> Result<HostStorageGeometry> {
    match view.dtype {
        DataType::Int8 => validate_host_storage::<i8>("QLinearMatMul", "output", view),
        DataType::Uint8 => validate_host_storage::<u8>("QLinearMatMul", "output", view),
        dtype => Err(EpError::KernelFailed(format!(
            "QLinearMatMul: output requires Int8 or Uint8, got {dtype:?}; bind quantized output storage"
        ))),
    }
}

pub(super) enum AccumulationPlan {
    #[cfg(feature = "mlas")]
    Mlas(QgemmRoute),
    Native(qgemm_native::Plan),
}
impl AccumulationPlan {
    fn new(route: Option<QgemmRoute>, g: &Geometry) -> Result<Self> {
        #[cfg(feature = "mlas")]
        if let Some(route) = route {
            return Ok(Self::Mlas(route));
        }
        #[cfg(not(feature = "mlas"))]
        let _ = route;
        let (m, k, n) = if g.result_len == 0 {
            (0, 0, 0)
        } else {
            (g.m, g.k, g.n)
        };
        Ok(Self::Native(qgemm_native::Plan::new(m, k, n)?))
    }
    fn allocation_layout(&self) -> Layout {
        match self {
            #[cfg(feature = "mlas")]
            Self::Mlas(_) => Layout::new::<()>(),
            Self::Native(plan) => plan.allocation_layout(),
        }
    }
    pub(super) fn flips(&self) -> (bool, bool) {
        match self {
            #[cfg(feature = "mlas")]
            Self::Mlas(route) => (route.flip_a, route.flip_b),
            Self::Native(_) => (false, false),
        }
    }
}

pub(super) struct Plan<'a> {
    layout: WorkspaceLayout<11>,
    staged: bool,
    pub(super) a: PackedByteSource<'a>,
    pub(super) b: PackedByteSource<'a>,
    pub(super) a_quant: QuantSource<'a>,
    pub(super) b_quant: QuantSource<'a>,
    pub(super) y_quant: OutputQuantization<'a>,
    pub(super) accumulation: AccumulationPlan,
    pub(super) scale_type: ScaleType,
}

impl<'a> Plan<'a> {
    /// Descriptor-only planning. Every source is validated, even after an
    /// earlier overlap has already selected conservative publication staging.
    pub(super) fn new(
        g: &Geometry,
        inputs: &[TensorView<'a>],
        output: &TensorMut,
        support: ScaleSupport,
    ) -> Result<Self> {
        if !is_quantized(inputs[0].dtype)
            || !is_quantized(inputs[3].dtype)
            || !is_quantized(output.dtype)
        {
            return Err(EpError::KernelFailed(
                "QLinearMatMul: A, B, and output must have Int8 or Uint8 dtype".into(),
            ));
        }
        if inputs[2].dtype != inputs[0].dtype || inputs[5].dtype != inputs[3].dtype {
            return Err(EpError::KernelFailed(
                "QLinearMatMul: each input zero_point must match its quantized input dtype".into(),
            ));
        }
        if inputs[7].dtype != output.dtype {
            return Err(EpError::KernelFailed(
                "QLinearMatMul: output dtype must match y_zero_point dtype".into(),
            ));
        }
        if output.shape != g.output_shape.as_slice() {
            return Err(EpError::KernelFailed(format!(
                "QLinearMatMul: output shape {:?} must be {:?}; bind the resolved matrix result shape",
                output.shape, g.output_shape
            )));
        }
        let scale_type =
            ScaleType::resolve(support, inputs[1].dtype, inputs[4].dtype, inputs[6].dtype)
                .map_err(|reason| EpError::KernelFailed(format!("QLinearMatMul: {reason}")))?;
        let a = PackedByteSource::quantized("QLinearMatMul", "A", &inputs[0])?;
        let b = PackedByteSource::quantized("QLinearMatMul", "B", &inputs[3])?;
        let a_quant = QuantSource::new(
            &inputs[1],
            &inputs[2],
            inputs[0].shape,
            super::QuantAxis::Row,
        )?;
        let b_quant = QuantSource::new(
            &inputs[4],
            &inputs[5],
            inputs[3].shape,
            super::QuantAxis::Column,
        )?;
        let y_quant = OutputQuantization::new(&inputs[6], &inputs[7])?;
        let out = TensorView::new(
            DevicePtr(output.data.0.cast_const()),
            output.dtype,
            output.shape,
            output.strides,
            output.device,
        )
        .with_byte_offset(output.byte_offset);
        let out = output_geometry(&out)?;
        let [a_scale, a_zero] = a_quant.spans();
        let [b_scale, b_zero] = b_quant.spans();
        let [y_scale, y_zero] = y_quant.spans();
        let staged = !output.is_contiguous()
            || [
                a.geometry(),
                a_scale,
                a_zero,
                b.geometry(),
                b_scale,
                b_zero,
                y_scale,
                y_zero,
            ]
            .into_iter()
            .any(|source| source.overlaps(out));
        let active = g.result_len != 0;
        let route = active
            .then(|| {
                QgemmRoute::select(
                    a_quant.is_per_axis(),
                    inputs[0].dtype == DataType::Int8,
                    inputs[3].dtype == DataType::Int8,
                    g,
                )
            })
            .flatten();
        let a_bytes = if active && (a.copy_bytes() != 0 || route.is_some_and(|r| r.flip_a)) {
            a.geometry().elements()
        } else {
            0
        };
        let b_bytes = if active && (b.copy_bytes() != 0 || route.is_some_and(|r| r.flip_b)) {
            b.geometry().elements()
        } else {
            0
        };
        let region = |elements: usize, width: usize, alignment: usize, name: &str| {
            if elements == 0 {
                return Ok(Layout::new::<()>());
            }
            elements.checked_mul(width).and_then(|bytes| Layout::from_size_align(bytes, alignment).ok()).ok_or_else(|| EpError::KernelFailed(format!(
                "QLinearMatMul {name} region with {elements} entries exceeds addressable workspace; reduce matrix or batch dimensions"
            )))
        };
        let rows = if active { g.m } else { 0 };
        let columns = if active { g.n } else { 0 };
        let epilogue = if active && !a_quant.is_per_axis() {
            g.n
        } else {
            0
        };
        let epilogue_layout = if matches!(scale_type, ScaleType::Float32) {
            region(epilogue, 4, std::mem::align_of::<f32>(), "f32 epilogue")?
        } else {
            region(epilogue, 8, std::mem::align_of::<f64>(), "typed epilogue")?
        };
        let accumulation = AccumulationPlan::new(route, g)?;
        let layout = WorkspaceLayout::new([
            accumulator_region(g)?,
            region(if staged { g.result_len } else { 0 }, 1, 1, "publication")?,
            region(a_bytes, 1, 1, "A snapshot")?,
            region(b_bytes, 1, 1, "B snapshot")?,
            region(rows, 4, std::mem::align_of::<i32>(), "A zero-points")?,
            region(
                if active { a_quant.scale_lanes() } else { 0 },
                4,
                std::mem::align_of::<f32>(),
                "A scales",
            )?,
            region(columns, 4, std::mem::align_of::<i32>(), "B zero-points")?,
            region(columns, 4, std::mem::align_of::<f32>(), "B scales")?,
            epilogue_layout,
            region(
                if route.is_some() { columns } else { 0 },
                1,
                1,
                "MLAS zero-point bytes",
            )?,
            accumulation.allocation_layout(),
        ])?;
        Ok(Self {
            layout,
            staged,
            a,
            b,
            a_quant,
            b_quant,
            y_quant,
            accumulation,
            scale_type,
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

    pub(super) fn bind(&self, workspace: Option<WorkspaceView>) -> Result<[WorkspaceView; 11]> {
        self.layout
            .bind(workspace)
            .map_err(|source| EpError::Backend {
                operation: "QLinearMatMul operation workspace",
                source: Box::new(source),
            })
    }
}
