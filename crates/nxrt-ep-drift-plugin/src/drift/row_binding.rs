//! Select compressed source bytes for a compact input binding. The GPU still
//! computes the original ONNX indices and verifies the bound row identities.

use std::{collections::HashSet, sync::Arc};

use nxrt_ep_api::{
    ExecutionProvider, GraphKernelCompiler, GraphKernelScope, Kernel, TensorBodyOutputStorage,
    TensorBodyRequest, TensorView,
    resources::{ExecutionResources, KernelExecutionContext},
};
use nxrt_ir::{DataType, Graph, TensorData, ValueId, WeightRef, as_static_shape, checked_numel};

use super::{Result, invalid};

pub(crate) struct RowIndexCompiler {
    pub compiler: Arc<dyn GraphKernelCompiler>,
    pub host: Arc<dyn ExecutionProvider>,
    pub execution_resources: Option<Arc<ExecutionResources>>,
    pub scope: GraphKernelScope,
}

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
    Input(usize),
    Inline(Arc<TensorData>),
    Body {
        kernel: Box<dyn Kernel>,
        input_slots: Vec<usize>,
    },
}

impl IndexEvaluator {
    fn plan(
        graph: &Graph,
        indices: ValueId,
        count: usize,
        compiler: Option<&RowIndexCompiler>,
    ) -> Result<Option<Self>> {
        const MAX_INDEX_INPUT_ELEMENTS: usize = 4096;
        // Only computed indices need a tensor body. Direct inputs keep their
        // graph slot; immutable leaves retain their original inline owner.
        if graph.is_constant_initializer(indices) {
            return Ok(match graph.initializers().get(&indices) {
                Some(WeightRef::Inline(data))
                    if data.dtype == DataType::Int64
                        && data.checked_expected_bytes() == Some(count * 8)
                        && data.data.len() == count * 8 =>
                {
                    Some(Self::Inline(Arc::clone(data)))
                }
                _ => None,
            });
        }
        if let Some(slot) = graph.inputs().iter().position(|&value| value == indices) {
            return Ok((count <= MAX_INDEX_INPUT_ELEMENTS).then_some(Self::Input(slot)));
        }
        // Evaluate a matched single-token n-gram without invoking the host body.
        if let Some(spec) = super::prologue_fusion::match_ngram_hash_for_indices(graph, indices)
            && spec.context <= 8
            && spec.context * spec.heads_per_order == count
            && let (Some(past_slot), Some(tok_slot)) = (
                graph.inputs().iter().position(|&v| v == spec.past_tokens),
                graph.inputs().iter().position(|&v| v == spec.token_ids),
            )
        {
            return Ok(Some(Self::FastNgram(FastNgramEval {
                past_slot,
                tok_slot,
                context: spec.context,
                heads_per_order: spec.heads_per_order,
                eos_token: spec.eos_token,
                multipliers: spec.multipliers,
                head_vocab_sizes: spec.head_vocab_sizes,
                head_offsets: spec.head_offsets,
            })));
        }
        let Some(compiler) = compiler else {
            return Ok(None);
        };
        let nodes = graph.nodes_between(graph.inputs(), &[indices]);
        if nodes.is_empty()
            || nodes.len() > 128
            || nodes.iter().any(|&id| {
                let node = graph.node(id);
                node.has_runtime_artifact()
                    || graph
                        .effective_opset(node)
                        .is_none_or(|opset| !super::row_host::admits_node(node, opset))
            })
        {
            return Ok(None);
        }
        let operands: HashSet<_> = nodes
            .iter()
            .flat_map(|&id| graph.node(id).input_values())
            .collect();
        if operands.iter().any(|value| {
            graph.sparse_initializers().contains_key(value)
                || graph
                    .initializers()
                    .get(value)
                    .is_some_and(|weight| !matches!(weight, WeightRef::Inline(_)))
        }) {
            return Ok(None);
        }
        let mut inputs = Vec::new();
        let mut input_slots = Vec::new();
        for (slot, &value) in graph.inputs().iter().enumerate() {
            if !operands.contains(&value) || graph.is_constant_initializer(value) {
                continue;
            }
            let port = graph.value(value);
            if !matches!(
                port.dtype(),
                DataType::Int32 | DataType::Int64 | DataType::Bool
            ) || !port
                .tensor_shape()
                .and_then(|shape| as_static_shape(shape))
                .and_then(|shape| checked_numel(&shape))
                .is_some_and(|n| n <= MAX_INDEX_INPUT_ELEMENTS)
            {
                return Ok(None);
            }
            inputs.push(value);
            input_slots.push(slot);
        }
        let kernel = compiler.compiler.compile_tensor_body(
            TensorBodyRequest {
                initializer_resolver: None,
                execution_resources: compiler.execution_resources.as_ref(),
                output_storage: TensorBodyOutputStorage::KernelOwned,
                scope: compiler.scope,
                graph,
                nodes: &nodes,
                inputs: &inputs,
                outputs: &[indices],
            },
            Arc::clone(&compiler.host),
        )?;
        if !kernel.has_kernel_sized_outputs() {
            return Err(invalid(
                "compact packed row index compiler must produce a kernel-owned host output",
            ));
        }
        Ok(Some(Self::Body {
            kernel,
            input_slots,
        }))
    }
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
        compiler: Option<&RowIndexCompiler>,
    ) -> Result<Option<Self>> {
        let output = graph.value(indices);
        if output.dtype() != DataType::Int64 || row_limit > i32::MAX as usize || row_bytes == 0 {
            return Ok(None);
        }
        // Bound host staging even when a long prompt selects many rows.
        const MAX_COMPACT_BYTES: usize = 4 * 1024 * 1024;
        let Some(count) = output
            .tensor_shape()
            .and_then(|shape| as_static_shape(shape))
            .and_then(|shape| checked_numel(&shape))
            .filter(|&count| (1..=MAX_COMPACT_BYTES / row_bytes).contains(&count))
        else {
            return Ok(None);
        };
        let Some(evaluator) = IndexEvaluator::plan(graph, indices, count, compiler)? else {
            return Ok(None);
        };
        Ok(Some(Self {
            evaluator,
            indices_scratch: Vec::with_capacity(count),
            bank_slot,
            first_port,
            row_bytes,
            row_limit,
            count,
        }))
    }

    pub fn data_bytes(&self) -> usize {
        (self.count * self.row_bytes).next_multiple_of(4)
    }

    pub fn identities_bytes(&self) -> usize {
        self.count * 4
    }

    pub fn prepare(
        &mut self,
        inputs: &[TensorView<'_>],
        context: KernelExecutionContext<'_>,
    ) -> Result<[Vec<u8>; 2]> {
        let mut decode = |bytes: &[u8]| {
            let (indices, tail) = bytes.as_chunks::<8>();
            if indices.len() != self.count || !tail.is_empty() {
                return Err(invalid(format!(
                    "packed row binding expected {} Int64 indices, got {} bytes; preserve the compiled index shape",
                    self.count,
                    bytes.len()
                )));
            }
            self.indices_scratch.clear();
            self.indices_scratch
                .extend(indices.iter().copied().map(i64::from_le_bytes));
            Ok(())
        };
        match &self.evaluator {
            IndexEvaluator::FastNgram(fast) => fast.eval(inputs, &mut self.indices_scratch)?,
            IndexEvaluator::Input(slot) => {
                let input = &inputs[*slot];
                // SAFETY: graph dispatch validated the exact nonempty dense host input.
                let bytes = unsafe {
                    std::slice::from_raw_parts(input.data_ptr::<u8>(), input.byte_size())
                };
                decode(bytes)?;
            }
            IndexEvaluator::Inline(data) => decode(&data.data)?,
            IndexEvaluator::Body {
                kernel,
                input_slots,
            } => {
                let feeds: Vec<_> = input_slots.iter().map(|&slot| inputs[slot]).collect();
                let outputs = kernel
                    .execute_kernel_sized(&feeds, &[true], context.for_workspace(None))
                    .map_err(|error| {
                        invalid(format!("evaluate compact packed row indices: {error}"))
                    })?;
                let [Some(indices)] = outputs.as_slice() else {
                    return Err(invalid(format!(
                        "compact packed row index body returned {} slots; return exactly one present Int64 output",
                        outputs.len()
                    )));
                };
                if indices.dtype != DataType::Int64
                    || checked_numel(&indices.shape) != Some(self.count)
                {
                    return Err(invalid(format!(
                        "compact packed row index body returned {:?} {:?}; expected {} Int64 elements",
                        indices.dtype, indices.shape, self.count
                    )));
                }

                decode(&indices.bytes)?;
            }
        }
        if self.indices_scratch.len() != self.count {
            return Err(invalid(format!(
                "packed row binding expected {} indices, got {}; preserve the compiled index shape",
                self.count,
                self.indices_scratch.len()
            )));
        }
        let bank = &inputs[self.bank_slot];
        // SAFETY: the validated graph input covers the original packed table.
        let source = unsafe { std::slice::from_raw_parts(bank.data_ptr::<u8>(), bank.byte_size()) };
        let mut data = Vec::with_capacity(self.data_bytes());
        let mut identities = Vec::with_capacity(self.identities_bytes());
        let row_limit = self.row_limit as i64;
        for &identity in &self.indices_scratch {
            let index = if identity < 0 {
                identity + row_limit
            } else {
                identity
            };
            let row = usize::try_from(index)
                .ok()
                .filter(|&row| row < self.row_limit)
                .ok_or_else(|| invalid(format!(
                    "whole graph index {identity} is outside the packed row table; use [{}, {row_limit})",
                    -row_limit
                )))?;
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

#[cfg(test)]
mod tests {
    use super::*;
    use nxrt_ep_api::DevicePtr;
    use nxrt_ir::{DeviceId, Node, NodeId, static_shape};

    #[test]
    fn compact_row_body_binds_positional_inputs() -> anyhow::Result<()> {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let bank = graph.create_value(DataType::Uint8, static_shape([9]));
        let input = graph.create_value(DataType::Int64, static_shape([2]));
        let offset = graph.create_value(DataType::Int64, static_shape([]));
        let indices = graph.create_value(DataType::Int64, static_shape([2]));
        graph.set_inputs(vec![bank, input]);
        graph.set_outputs(vec![indices]);
        graph.set_initializer(
            offset,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Int64, vec![], 1_i64.to_le_bytes().to_vec()).into(),
            ),
        );
        graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(input), Some(offset)],
            vec![indices],
        ));
        let compiler = RowIndexCompiler {
            compiler: Arc::new(nxrt_executor::NativeGraphCompiler::default()),
            host: Arc::new(super::super::row_host::RowHost::new(
                nxrt_tensor::host_allocator(),
            )),
            execution_resources: None,
            scope: GraphKernelScope::Unscoped,
        };
        assert!(RowBinding::plan(&graph, 0, indices, 0, 3, 3, None)?.is_none());
        let mut unsupported = graph.clone();
        let id = unsupported.value(indices).producer().unwrap();
        unsupported.replace_node(
            id,
            Node::new(id, "Identity", vec![Some(input)], vec![indices]),
        );
        assert!(RowBinding::plan(&unsupported, 0, indices, 0, 3, 3, Some(&compiler))?.is_none());
        let mut plan = RowBinding::plan(&graph, 0, indices, 0, 3, 3, Some(&compiler))?
            .expect("small integer index cone should bind compact rows");
        let packed = [1_u8, 2, 3, 4, 5, 6, 7, 8, 9];
        let cpu = DeviceId::cpu();
        let mut prepare = |raw: [i64; 2]| {
            let bank = TensorView::new(
                DevicePtr(packed.as_ptr().cast()),
                DataType::Uint8,
                &[9],
                &[1],
                cpu,
            );
            let input = TensorView::new(
                DevicePtr(raw.as_ptr().cast()),
                DataType::Int64,
                &[2],
                &[1],
                cpu,
            );
            plan.prepare(&[bank, input], KernelExecutionContext::new(None, None))
        };
        let [bytes, ids] = prepare([-2, -1])?;
        assert_eq!(bytes, [7, 8, 9, 1, 2, 3, 0, 0]);
        assert_eq!(nxrt_ir::read_vec_le::<i32>(&ids)?, [2, 0]);
        let [bytes, ids] = prepare([0, 1])?;
        assert_eq!(bytes, [4, 5, 6, 7, 8, 9, 0, 0]);
        assert_eq!(nxrt_ir::read_vec_le::<i32>(&ids)?, [1, 2]);
        Ok(())
    }

    #[test]
    fn compact_row_primitives_execute_as_one_selected_host_graph() -> anyhow::Result<()> {
        fn node(
            graph: &mut Graph,
            op: &str,
            inputs: Vec<Option<ValueId>>,
            dtype: DataType,
            dims: &[usize],
            attr: Option<(&str, nxrt_ir::Attribute)>,
        ) -> ValueId {
            let result = graph.create_value(dtype, static_shape(dims.iter().copied()));
            let mut node = Node::new(NodeId(0), op, inputs, vec![result]);
            if let Some((name, value)) = attr {
                node.attributes.insert(name.into(), value);
            }
            graph.insert_node(node);
            result
        }

        fn ints(graph: &mut Graph, values: &[i64]) -> ValueId {
            let shape = [values.len()];
            let result = graph.create_value(DataType::Int64, static_shape(shape));
            graph.set_initializer(
                result,
                WeightRef::Inline(
                    TensorData::from_raw(
                        DataType::Int64,
                        shape.to_vec(),
                        values
                            .iter()
                            .flat_map(|value| value.to_le_bytes())
                            .collect(),
                    )
                    .into(),
                ),
            );
            result
        }

        use nxrt_ir::Attribute;
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 18);
        let bank = graph.create_value(DataType::Uint8, static_shape([9]));
        let input = graph.create_value(DataType::Int64, static_shape([2]));
        graph.set_inputs(vec![bank, input]);
        let [zero, one, two] = [
            ints(&mut graph, &[0]),
            ints(&mut graph, &[1]),
            ints(&mut graph, &[2]),
        ];
        let always = graph.create_value(DataType::Bool, static_shape([]));
        graph.set_initializer(
            always,
            WeightRef::Inline(TensorData::from_raw(DataType::Bool, vec![], vec![1]).into()),
        );
        let shape = node(
            &mut graph,
            "Shape",
            vec![Some(input)],
            DataType::Int64,
            &[1],
            None,
        );
        let factor = node(
            &mut graph,
            "Constant",
            vec![],
            DataType::Int64,
            &[],
            Some(("value_int", Attribute::Int(2))),
        );
        let mut binary = |op, left, right, dtype, dims: &[usize]| {
            node(
                &mut graph,
                op,
                vec![Some(left), Some(right)],
                dtype,
                dims,
                None,
            )
        };
        let modulus = binary("Add", shape, one, DataType::Int64, &[1]);
        let scaled = binary("Mul", input, factor, DataType::Int64, &[2]);
        let mixed = binary("BitwiseXor", scaled, one, DataType::Int64, &[2]);
        let modded = binary("Mod", mixed, modulus, DataType::Int64, &[2]);
        let equal = binary("Equal", modded, one, DataType::Bool, &[2]);
        let not = node(
            &mut graph,
            "Not",
            vec![Some(equal)],
            DataType::Bool,
            &[2],
            None,
        );
        let predicate = node(
            &mut graph,
            "And",
            vec![Some(not), Some(always)],
            DataType::Bool,
            &[2],
            None,
        );
        let selected = node(
            &mut graph,
            "Where",
            vec![Some(predicate), Some(modded), Some(zero)],
            DataType::Int64,
            &[2],
            None,
        );
        let mut slice = |start, end| {
            node(
                &mut graph,
                "Slice",
                vec![Some(selected), Some(start), Some(end), None, Some(one)],
                DataType::Int64,
                &[1],
                None,
            )
        };
        let head = slice(zero, one);
        let tail = slice(one, two);
        let mut unsqueeze = |value| {
            node(
                &mut graph,
                "Unsqueeze",
                vec![Some(value), Some(zero)],
                DataType::Int64,
                &[1, 1],
                None,
            )
        };
        let head = unsqueeze(head);
        let tail = unsqueeze(tail);
        let merged = node(
            &mut graph,
            "Concat",
            vec![Some(head), Some(tail)],
            DataType::Int64,
            &[2, 1],
            Some(("axis", Attribute::Int(0))),
        );
        let indices = node(
            &mut graph,
            "Reshape",
            vec![Some(merged), Some(shape)],
            DataType::Int64,
            &[2],
            None,
        );
        graph.set_outputs(vec![indices]);

        let compiler = RowIndexCompiler {
            compiler: Arc::new(nxrt_executor::NativeGraphCompiler::default()),
            host: Arc::new(super::super::row_host::RowHost::new(
                nxrt_tensor::host_allocator(),
            )),
            execution_resources: None,
            scope: GraphKernelScope::Unscoped,
        };
        let mut plan = RowBinding::plan(&graph, 0, indices, 0, 3, 3, Some(&compiler))?
            .expect("the compact Host leaf must compile the full portable primitive body");
        let oracle = RowIndexCompiler {
            host: Arc::new(nxrt_ep_cpu::CpuExecutionProvider::new()?),
            ..compiler
        };
        let mut reference = RowBinding::plan(&graph, 0, indices, 0, 3, 3, Some(&oracle))?
            .expect("the previous CPU provider must execute this compact body too");
        let packed = [1_u8, 2, 3, 4, 5, 6, 7, 8, 9];
        let cpu = DeviceId::cpu();
        for (raw, expected) in [([-1_i64, 0], [2, 0]), ([2, -1], [2, 2])] {
            let inputs = [
                TensorView::new(
                    DevicePtr(packed.as_ptr().cast()),
                    DataType::Uint8,
                    &[9],
                    &[1],
                    cpu,
                ),
                TensorView::new(
                    DevicePtr(raw.as_ptr().cast()),
                    DataType::Int64,
                    &[2],
                    &[1],
                    cpu,
                ),
            ];
            let context = KernelExecutionContext::new(None, None);
            let [rows, ids] = plan.prepare(&inputs, context)?;
            let [expected_rows, expected_ids] = reference.prepare(&inputs, context)?;
            assert_eq!(rows, expected_rows);
            assert_eq!(ids, expected_ids);
            assert_eq!(nxrt_ir::read_vec_le::<i32>(&ids)?, expected);
            for (row, index) in rows[..6].chunks_exact(3).zip(expected) {
                let offset = index as usize * 3;
                assert_eq!(row, &packed[offset..offset + 3]);
            }
        }
        Ok(())
    }
}
