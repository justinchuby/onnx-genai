//! Select compressed source bytes for a compact input binding. The GPU still
//! computes the original ONNX indices and verifies the bound row identities.

use onnx_runtime_ep_api::TensorView;
use onnx_runtime_ir::{DataType, Graph, ValueId, WeightRef, as_static_shape};
use onnx_runtime_session::{HostTensorRef, InferenceSession};

use super::{Result, invalid};

struct FastNgramEval {
    past_slot: usize,
    tok_slot: usize,
    context: usize,
    heads_per_order: usize,
    eos_token: i64,
    multipliers: Vec<i64>,
    head_vocab_sizes: Vec<i64>,
    head_offsets: Vec<i64>,
}

impl FastNgramEval {
    fn eval(&self, inputs: &[TensorView<'_>], out: &mut Vec<i64>) -> Result<()> {
        let past_in = &inputs[self.past_slot];
        let tok_in = &inputs[self.tok_slot];
        if past_in.dtype != DataType::Int64
            || tok_in.dtype != DataType::Int64
            || past_in.byte_size() != self.context * 8
            || tok_in.byte_size() != 8
        {
            return Err(invalid(
                "fast n-gram row binding received unexpected token input layout",
            ));
        }
        // SAFETY: graph dispatch validated dense host Int64 inputs with exact byte sizes above.
        let past_bytes =
            unsafe { std::slice::from_raw_parts(past_in.data_ptr::<u8>(), past_in.byte_size()) };
        let tok_bytes =
            unsafe { std::slice::from_raw_parts(tok_in.data_ptr::<u8>(), tok_in.byte_size()) };
        let tok = i64::from_le_bytes(tok_bytes.try_into().unwrap());
        let mut hist = [0i64; 8];
        for (i, chunk) in past_bytes.chunks_exact(8).enumerate() {
            hist[i] = i64::from_le_bytes(chunk.try_into().unwrap());
        }
        let mut shifts = [0i64; 9];
        shifts[0] = tok;
        let mut valid = true;
        for shift in 1..=self.context {
            let prev = hist[self.context - shift];
            valid = valid && (prev != self.eos_token);
            shifts[shift] = if valid { prev } else { self.eos_token };
        }
        out.clear();
        let mut mixed = shifts[0].wrapping_mul(self.multipliers[0]);
        for ord in 1..=self.context {
            mixed ^= shifts[ord].wrapping_mul(self.multipliers[ord]);
            let base = (ord - 1) * self.heads_per_order;
            for h in 0..self.heads_per_order {
                let idx =
                    mixed.rem_euclid(self.head_vocab_sizes[base + h]) + self.head_offsets[base + h];
                out.push(idx);
            }
        }
        Ok(())
    }
}

enum IndexEvaluator {
    FastNgram(FastNgramEval),
    Session {
        session: Box<InferenceSession>,
        inputs: Vec<(usize, String)>,
    },
}

pub(super) struct RowBinding {
    evaluator: IndexEvaluator,
    indices_scratch: Vec<i64>,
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
        if output.dtype() != DataType::Int64 || row_limit > i32::MAX as usize {
            return None;
        }
        let count = onnx_runtime_ir::checked_numel(&as_static_shape(output.tensor_shape()?)?)?;
        // Bound host staging even when a long prompt selects many rows.
        const MAX_COMPACT_BYTES: usize = 4 * 1024 * 1024;
        if count == 0 || count.checked_mul(row_bytes)? > MAX_COMPACT_BYTES {
            return None;
        }
        // Fast path: directly evaluate single-token NGramLookup indices without
        // constructing or running a nested CPU InferenceSession per decode step.
        if let Some(spec) = super::prologue_fusion::match_ngram_hash_for_indices(graph, indices)
            && spec.context <= 8
            && spec.context * spec.heads_per_order == count
            && let (Some(past_slot), Some(tok_slot)) = (
                graph.inputs().iter().position(|&v| v == spec.past_tokens),
                graph.inputs().iter().position(|&v| v == spec.token_ids),
            )
        {
            return Some(Self {
                evaluator: IndexEvaluator::FastNgram(FastNgramEval {
                    past_slot,
                    tok_slot,
                    context: spec.context,
                    heads_per_order: spec.heads_per_order,
                    eos_token: spec.eos_token,
                    multipliers: spec.multipliers,
                    head_vocab_sizes: spec.head_vocab_sizes,
                    head_offsets: spec.head_offsets,
                }),
                indices_scratch: Vec::with_capacity(count),
                bank_slot,
                first_port,
                row_bytes,
                row_limit,
                count,
            });
        }
        let nodes = graph.nodes_between(graph.inputs(), &[indices]);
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
        for (slot, &value) in graph.inputs().iter().enumerate() {
            if !values.contains(&value) {
                continue;
            }
            let port = graph.value(value);
            if !matches!(
                port.dtype(),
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
                .initializers()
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
            .nodes()
            .keys()
            .filter(|id| !live.contains(id))
            .collect();
        compact.remove_nodes(&discard);
        compact.retain_initializers(|id, _| values.contains(id));
        compact.validate().ok()?;
        Some(Self {
            evaluator: IndexEvaluator::Session {
                session: Box::new(InferenceSession::from_graph(compact).ok()?),
                inputs,
            },
            indices_scratch: Vec::with_capacity(count),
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
        match &mut self.evaluator {
            IndexEvaluator::FastNgram(fast) => fast.eval(inputs, &mut self.indices_scratch)?,
            IndexEvaluator::Session {
                session,
                inputs: session_inputs,
            } => {
                let feeds = session_inputs
                    .iter()
                    .map(|(slot, name)| {
                        let input = &inputs[*slot];
                        // SAFETY: graph dispatch validated these dense host input views.
                        let bytes = unsafe {
                            std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size())
                        };
                        HostTensorRef::new(input.dtype, input.shape, bytes)
                            .map(|view| (name.as_str(), view))
                            .map_err(|error| {
                                invalid(format!("bind packed row index operand: {error}"))
                            })
                    })
                    .collect::<Result<Vec<_>>>()?;
                let output = session
                    .run_host_inputs(&feeds)
                    .map_err(|error| invalid(format!("select compressed source rows: {error}")))?;
                let [indices] = output.as_slice() else {
                    return Err(invalid("packed row binding needs one index tensor"));
                };
                self.indices_scratch = onnx_runtime_ir::read_vec_le::<i64>(indices.as_bytes())
                    .map_err(|error| invalid(format!("decode packed row identities: {error}")))?;
            }
        }
        if self.indices_scratch.len() != self.count {
            return Err(invalid("packed row binding index count changed"));
        }
        let bank = &inputs[self.bank_slot];
        // SAFETY: the validated graph input covers the original packed table.
        let source = unsafe { std::slice::from_raw_parts(bank.data_ptr::<u8>(), bank.byte_size()) };
        let mut data = Vec::with_capacity(self.data_bytes());
        let mut identities = Vec::with_capacity(self.identities_bytes());
        let row_limit = self.row_limit as i64;
        for &index in &self.indices_scratch {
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
