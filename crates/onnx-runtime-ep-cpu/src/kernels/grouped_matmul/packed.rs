//! One admitted operation lane for packed grouped output, X rows and routes.
use super::RouteSource;
use crate::{
    kernels::{host_rows::Rows, typed_workspace::ValueIndexWorkspace},
    strided::validate_host_storage,
};
use onnx_runtime_ep_api::{
    DevicePtr, EpError, Kernel, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    WorkspaceExecutionPreparation, WorkspacePreparation, WorkspaceRequirement, WorkspaceView,
    packed_routed::{GroupLayout, packed_group_layout, packed_group_metadata_layout},
};
use onnx_runtime_ir::{
    dequantize_packed::Metadata, packed_routed::Op, quantized_grouped::PACKED_OP,
};
pub(super) struct Packed {
    pub(super) metadata: Metadata,
}
fn error(detail: impl std::fmt::Display) -> EpError {
    EpError::KernelFailed(format!("{PACKED_OP}: {detail}"))
}
impl Packed {
    fn plan(l: GroupLayout, row_elements: usize) -> Result<ValueIndexWorkspace<f32, 2>> {
        // Snapshot rows use the scalar traversal, so only borrowable rows need
        // a permutation. Preparation and execution share this exact layout.
        let indices = if l.k != 0 && l.routes > 1 && row_elements == 0 {
            l.routes.checked_mul(2).ok_or_else(|| {
                error("routing order workspace length overflows; reduce group_indices dimensions")
            })?
        } else {
            l.routes
        };
        ValueIndexWorkspace::new(
            PACKED_OP,
            [("Y staging", l.lanes), ("activation row", row_elements)],
            ("routing indices and order", indices),
        )
    }
    fn run(
        &self,
        x: &[TensorView],
        y: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        let l = packed_group_layout(&self.metadata, x, y)?;
        // Preserve Packed's read-free early return, including invalid route
        // values and device pointers that will never be accessed.
        if l.lanes == 0 {
            return Ok(());
        }
        let bank = crate::kernels::packed_bank::Prepared::new(
            PACKED_OP,
            "packed weights",
            &x[1],
            &self.metadata,
        )?;
        let route_source = RouteSource::new(Op::GroupedMatMul { transposed: true }, &x[2])
            .map_err(|e| error(format!("group_indices input 2: {e}")))?;
        let out = &y[0];
        let view = TensorView::new(
            DevicePtr(out.data.0.cast_const()),
            out.dtype,
            out.shape,
            out.strides,
            out.device,
        )
        .with_byte_offset(out.byte_offset);
        validate_host_storage::<f32>(PACKED_OP, "Y", &view)?;
        let rows = if l.k == 0 {
            validate_host_storage::<f32>(PACKED_OP, "X", &x[0])?;
            None
        } else {
            Some(Rows::new(PACKED_OP, "X", &x[0])?)
        };
        let plan = Self::plan(l, rows.as_ref().map_or(0, Rows::scratch_len))?;
        // SAFETY: the execution owner lends exclusive Host backing disjoint
        // from tensors. Complete binding/initialization precedes value reads.
        unsafe {
            plan.with_buffers(workspace, |[output, row_scratch], indices| {
                let (routes, order) = indices.split_at_mut(l.routes);
                route_source
                    .copy_into(l.groups, routes)
                    .map_err(|e| error(format!("group_indices input 2: {e}")))?;
                if let Some(rows) = rows {
                    let bank = bank.read();
                    let mut values = [0f32; 256];
                    let reusable_rows = rows.scratch_len() == 0 && !order.is_empty();
                    if reusable_rows {
                        // Sort an occurrence permutation within the same admitted
                        // lane. Source route values and output positions stay intact.
                        for (index, slot) in order.iter_mut().enumerate() {
                            *slot = index;
                        }
                        order.sort_unstable_by_key(|&index| routes[index]);
                    }
                    let repeated_experts = reusable_rows
                        && order
                            .windows(2)
                            .any(|pair| routes[pair[0]] == routes[pair[1]]);
                    if repeated_experts {
                        // Same-expert occurrences share decoded blocks, not a
                        // decoded bank. All reads use the existing operation lane.
                        let mut start = 0;
                        while start < order.len() {
                            let expert = routes[order[start]];
                            let mut end = start + 1;
                            while end < order.len() && routes[order[end]] == expert {
                                end += 1;
                            }
                            let occurrences = &order[start..end];
                            if occurrences.len() == 1 {
                                let occurrence = occurrences[0];
                                let activation =
                                    rows.get(occurrence / l.selections, row_scratch)?;
                                for (column, out) in output
                                    [occurrence * l.n..(occurrence + 1) * l.n]
                                    .iter_mut()
                                    .enumerate()
                                {
                                    *out = bank.dot(expert * l.n + column, activation, &mut values);
                                }
                            } else {
                                let width = bank.block_width();
                                for column in 0..l.n {
                                    for block in 0..l.k / width {
                                        let weights = bank.decode_block(
                                            expert * l.n + column,
                                            block,
                                            &mut values,
                                        );
                                        let offset = block * width;
                                        for &occurrence in occurrences {
                                            let activation =
                                                rows.get(occurrence / l.selections, row_scratch)?;
                                            let out = &mut output[occurrence * l.n + column];
                                            let mut sum = *out;
                                            for (&a, &weight) in activation[offset..offset + width]
                                                .iter()
                                                .zip(weights)
                                            {
                                                sum += a * weight;
                                            }
                                            *out = sum;
                                        }
                                    }
                                }
                            }
                            start = end;
                        }
                    } else {
                        // Unique routes and strided/unaligned rows retain the
                        // original one-snapshot-per-token traversal.
                        for (token, outputs) in
                            output.chunks_exact_mut(l.selections * l.n).enumerate()
                        {
                            let activation = rows.get(token, row_scratch)?;
                            for (selection, row) in outputs.chunks_exact_mut(l.n).enumerate() {
                                let expert = routes[token * l.selections + selection];
                                for (column, out) in row.iter_mut().enumerate() {
                                    *out = bank.dot(expert * l.n + column, activation, &mut values);
                                }
                            }
                        }
                    }
                }
                // K==0 reduces to initialized +0 after route validation. No X or
                // bank values are read, and expert*N is never computed needlessly.
                crate::dtype::write_dense(&mut y[0], output)
                    .map_err(|e| error(format!("Y publication: {e}")))
            })
        }
    }
}
impl Kernel for Packed {
    fn supports_strided_input(&self, index: usize) -> bool {
        matches!(index, 0 | 2)
    }
    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let l = packed_group_metadata_layout(&self.metadata, inputs, outputs)?;
        if l.lanes == 0 {
            Ok(WorkspacePreparation::Ready(WorkspaceRequirement::NONE))
        } else if l.k == 0 {
            Ok(WorkspacePreparation::Ready(Self::plan(l, 0)?.requirement()))
        } else {
            // Shape/dtype cannot prove final-origin alignment or row strides.
            Self::plan(l, l.k)?;
            Ok(WorkspacePreparation::Deferred)
        }
    }
    fn workspace_requirement_for_execution(
        &self,
        inputs: &[TensorView],
        outputs: &[TensorMut],
        metadata: &[TensorMetadata<'_>],
        facts: &[OutputMetadata<'_>],
        _: Option<WorkspacePreparation>,
    ) -> Result<WorkspaceExecutionPreparation> {
        let l = packed_group_metadata_layout(&self.metadata, metadata, facts)?;
        if inputs.len() != metadata.len()
            || inputs.iter().zip(metadata).any(|(view, meta)| {
                view.dtype != meta.dtype
                    || view.shape != meta.shape
                    || (!view.is_absent() != meta.present && !view.shape.contains(&0))
            })
        {
            return Err(error(
                "input views differ from workspace metadata; refresh metadata for the actual bindings",
            ));
        }
        if !outputs.is_empty() {
            packed_group_layout(&self.metadata, inputs, outputs)?;
        }
        if l.lanes == 0 {
            return Ok(WorkspaceExecutionPreparation::Ready(
                WorkspaceRequirement::NONE,
            ));
        }
        let row_elements = if l.k == 0 {
            validate_host_storage::<f32>(PACKED_OP, "X", &inputs[0])?;
            0
        } else {
            Rows::new(PACKED_OP, "X", &inputs[0])?.scratch_len()
        };
        Ok(WorkspaceExecutionPreparation::Ready(
            Self::plan(l, row_elements)?.requirement(),
        ))
    }
    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }
    fn execute_with_workspace(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        self.run(inputs, outputs, workspace)
    }
}

#[cfg(test)]
mod tests;
