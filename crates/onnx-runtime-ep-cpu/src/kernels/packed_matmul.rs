//! Dense projection that reads packed weights a block at a time.
use onnx_runtime_ep_api::{
    DevicePtr, EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata, TensorMut,
    TensorView, WorkspaceExecutionPreparation, WorkspacePreparation,
    resources::KernelExecutionContext,
};
use onnx_runtime_ir::{DataType, Node, dequantize_packed::Metadata, packed_matmul::OP};

use super::{host_rows::Rows, packed_bank, typed_workspace::TypedWorkspace};

pub(super) const INPUT_DTYPES: &[(usize, &[DataType])] =
    &[(0, &[DataType::Float32]), (1, &[DataType::Uint8])];
pub(super) const OUTPUT_DTYPES: &[(usize, &[DataType])] = &[(0, &[DataType::Float32])];

pub(super) struct Factory;

struct PackedMatMul {
    weights: Metadata,
    width: usize,
    depth: usize,
}

fn invalid(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{OP}: {detail}"))
}

impl KernelFactory for Factory {
    fn create(&self, node: &Node, _: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let weights = Metadata::from_node(node).map_err(invalid)?;
        let &[width, depth] = weights.shape() else {
            return Err(invalid("set shape to [output_width, input_width]"));
        };
        if width == 0 || depth == 0 || weights.dtype() != DataType::Float32 {
            return Err(invalid(
                "use positive weight dimensions and FLOAT projection",
            ));
        }
        Ok(Box::new(PackedMatMul {
            weights,
            width,
            depth,
        }))
    }
}

impl PackedMatMul {
    fn plan(&self, inputs: &[TensorView], outputs: &[TensorMut]) -> Result<TypedWorkspace<f32, 2>> {
        let [x, packed] = inputs else {
            return Err(invalid("bind activation X and packed weights W"));
        };
        let &[rows, depth] = x.shape else {
            return Err(invalid("bind X with shape [rows, input_width]"));
        };
        if depth != self.depth || x.dtype != DataType::Float32 {
            return Err(invalid(format!(
                "bind FLOAT X with input width {}",
                self.depth
            )));
        }
        match outputs {
            [] => {} // Workspace may be requested before allocating Y.
            [y] if y.shape == [rows, self.width] && y.dtype == DataType::Float32 => {}
            _ => {
                return Err(invalid(format!(
                    "bind FLOAT Y with shape [{rows}, {}]",
                    self.width
                )));
            }
        }
        self.weights
            .validate_input(packed.dtype, packed.shape)
            .map_err(invalid)?;
        let elements = rows.checked_mul(self.width).ok_or_else(|| {
            invalid("output element count overflows; reduce projection dimensions")
        })?;
        let scratch = if rows == 0 {
            0
        } else {
            Rows::new(OP, "X", x)?.scratch_len()
        };
        TypedWorkspace::new(OP, [("Y staging", elements), ("activation row", scratch)])
    }
}

impl Kernel for PackedMatMul {
    fn workspace_requirement(
        &self,
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        Ok(WorkspacePreparation::Deferred)
    }

    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        _: &[TensorMetadata<'_>],
        _: &[OutputMetadata<'_>],
        _: Option<WorkspacePreparation>,
    ) -> Result<WorkspaceExecutionPreparation> {
        Ok(WorkspaceExecutionPreparation::Ready(
            self.plan(inputs, outputs)?.requirement(),
        ))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.execute_in_context(inputs, outputs, KernelExecutionContext::new(None, None))
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: KernelExecutionContext<'_>,
    ) -> Result<()> {
        let [y] = outputs else {
            return Err(invalid("bind one FLOAT output Y"));
        };
        let plan = self.plan(inputs, std::slice::from_ref(y))?;
        let x = &inputs[0];
        if x.shape[0] == 0 {
            return Ok(());
        }
        let view = TensorView::new(
            DevicePtr(y.data.0.cast_const()),
            y.dtype,
            y.shape,
            y.strides,
            y.device,
        )
        .with_byte_offset(y.byte_offset);
        crate::strided::validate_host_storage::<f32>(OP, "Y", &view)?;
        let rows = Rows::new(OP, "X", x)?;
        let packed = packed_bank::Prepared::new(OP, "W", &inputs[1], &self.weights)?;
        // SAFETY: execution workspace is exclusively loaned and disjoint from
        // every tensor. Publish Y only after all input reads have finished.
        unsafe {
            plan.with_buffers(context.workspace(), |[staged, scratch]| {
                let bank = packed.read();
                for (row, out) in staged.chunks_exact_mut(self.width).enumerate() {
                    bank.project(0, rows.get(row, scratch)?, out);
                }
                crate::dtype::write_dense(y, staged)
                    .map_err(|error| invalid(format!("cannot publish Y: {error}")))
            })
        }
    }
}
