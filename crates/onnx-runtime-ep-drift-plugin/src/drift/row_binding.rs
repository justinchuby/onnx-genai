//! Select compressed source bytes for a compact input binding. The GPU still
//! computes the original ONNX indices and verifies the bound row identities.

use onnx_runtime_ep_api::TensorView;
use onnx_runtime_ir::{DataType, Graph, ValueId, WeightRef, as_static_shape};
use onnx_runtime_session::{HostTensorRef, InferenceSession};

use super::{Result, invalid};

pub(super) struct RowBinding {
    session: InferenceSession,
    inputs: Vec<(usize, String)>,
    pub bank_slot: usize,
    pub first_port: usize,
    pub row_bytes: usize,
    pub row_limit: usize,
    pub count: usize,
}

impl RowBinding {
    pub fn plan(
        graph: &Graph,
        bank_slot: usize,
        indices: ValueId,
        first_port: usize,
        row_limit: usize,
        row_bytes: usize,
    ) -> Option<Self> {
        let output = graph.value(indices);
        if output.dtype != DataType::Int64 || row_limit > i32::MAX as usize {
            return None;
        }
        let count = onnx_runtime_ir::checked_numel(&as_static_shape(output.tensor_shape()?)?)?;
        // Bound host staging even when a long prompt selects many rows.
        const MAX_COMPACT_BYTES: usize = 4 * 1024 * 1024;
        if count == 0 || count.checked_mul(row_bytes)? > MAX_COMPACT_BYTES {
            return None;
        }
        let nodes = graph.nodes_between(&graph.inputs, &[indices]);
        if nodes.len() > 128
            || nodes.iter().any(|&id| {
                let node = graph.node(id);
                !node.is_default_domain()
                    || node.has_runtime_artifact()
                    || !matches!(
                        node.op_type.as_str(),
                        "Add"
                            | "And"
                            | "BitwiseXor"
                            | "Concat"
                            | "Constant"
                            | "Equal"
                            | "Mod"
                            | "Mul"
                            | "Not"
                            | "Reshape"
                            | "Shape"
                            | "Slice"
                            | "Unsqueeze"
                            | "Where"
                    )
            })
        {
            return None;
        }
        let mut values: std::collections::HashSet<_> = nodes
            .iter()
            .flat_map(|&id| graph.node(id).input_values())
            .collect();
        values.insert(indices);
        let mut inputs = Vec::new();
        let mut ids = Vec::new();
        for (slot, &value) in graph.inputs.iter().enumerate() {
            if !values.contains(&value) {
                continue;
            }
            let port = graph.value(value);
            if !matches!(
                port.dtype,
                DataType::Int32 | DataType::Int64 | DataType::Bool
            ) || onnx_runtime_ir::checked_numel(&as_static_shape(port.tensor_shape()?)?)? > 4096
            {
                return None;
            }
            inputs.push((slot, port.name.clone()?));
            ids.push(value);
        }
        if values.iter().any(|&value| {
            graph
                .initializers
                .get(&value)
                .is_some_and(|weight| !matches!(weight, WeightRef::Inline(_)))
        }) {
            return None;
        }
        let mut compact = graph.clone();
        compact.set_outputs(vec![indices]);
        compact.set_inputs(ids);
        let live: std::collections::HashSet<_> = nodes.into_iter().collect();
        let discard: Vec<_> = compact
            .nodes
            .keys()
            .filter(|id| !live.contains(id))
            .collect();
        compact.remove_nodes(&discard);
        compact.initializers.retain(|id, _| values.contains(id));
        compact.validate().ok()?;
        Some(Self {
            session: InferenceSession::from_graph(compact).ok()?,
            inputs,
            bank_slot,
            first_port,
            row_bytes,
            row_limit,
            count,
        })
    }

    pub fn data_bytes(&self) -> usize {
        (self.count * self.row_bytes).next_multiple_of(4)
    }

    pub fn identities_bytes(&self) -> usize {
        self.count * 4
    }

    pub fn prepare(&mut self, inputs: &[TensorView<'_>]) -> Result<[Vec<u8>; 2]> {
        let feeds = self
            .inputs
            .iter()
            .map(|(slot, name)| {
                let input = &inputs[*slot];
                // SAFETY: graph dispatch validated these dense host input views.
                let bytes = unsafe {
                    std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size())
                };
                HostTensorRef::new(input.dtype, input.shape, bytes)
                    .map(|view| (name.as_str(), view))
                    .map_err(|error| invalid(format!("bind packed row index operand: {error}")))
            })
            .collect::<Result<Vec<_>>>()?;
        let output = self
            .session
            .run_host_inputs(&feeds)
            .map_err(|error| invalid(format!("select compressed source rows: {error}")))?;
        let [indices] = output.as_slice() else {
            return Err(invalid("packed row binding needs one index tensor"));
        };
        let indices = onnx_runtime_ir::read_vec_le::<i64>(indices.as_bytes())
            .map_err(|error| invalid(format!("decode packed row identities: {error}")))?;
        if indices.len() != self.count {
            return Err(invalid("packed row binding index count changed"));
        }
        let bank = &inputs[self.bank_slot];
        // SAFETY: the validated graph input covers the original packed table.
        let source = unsafe { std::slice::from_raw_parts(bank.data_ptr::<u8>(), bank.byte_size()) };
        let mut data = Vec::with_capacity(self.data_bytes());
        let mut identities = Vec::with_capacity(self.identities_bytes());
        let row_limit = self.row_limit as i64;
        for index in indices {
            let index = if index < 0 { index + row_limit } else { index };
            let row = usize::try_from(index)
                .ok()
                .filter(|&row| row < self.row_limit)
                .ok_or_else(|| invalid("whole graph index is outside the packed row table"))?;
            let start = row * self.row_bytes;
            let span = source
                .get(start..start + self.row_bytes)
                .ok_or_else(|| invalid("packed row binding exceeds the source table"))?;
            data.extend_from_slice(span);
            identities.extend_from_slice(&(row as i32).to_le_bytes());
        }
        data.resize(self.data_bytes(), 0);
        Ok([data, identities])
    }
}
