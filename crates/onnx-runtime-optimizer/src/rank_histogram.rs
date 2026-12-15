//! Recognize histogram lookup of the number of row entries <= each rank.
use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, RUNTIME_DOMAIN, ValueId, WeightRef, as_static_shape,
    graph_rewrite::{OptimizationPass, PassContext, Result},
};

pub const OP: &str = "CountLessOrEqual";

pub struct RankHistogramLookup;

impl OptimizationPass for RankHistogramLookup {
    fn name(&self) -> &str {
        "RankHistogramLookup"
    }

    fn run(&self, graph: &mut Graph, _: &PassContext) -> Result<()> {
        let matches: Vec<_> = graph
            .nodes
            .values()
            .filter_map(|node| {
                let (counts, ranks) = recognize(graph, node)?;
                let mut replacement = node.clone();
                replacement.domain = RUNTIME_DOMAIN.into();
                replacement.op_type = OP.into();
                replacement.version = Some(1);
                replacement.inputs = vec![Some(counts), Some(ranks)];
                Some((node.id, replacement))
            })
            .collect();
        if !matches.is_empty() {
            graph
                .opset_imports
                .entry(RUNTIME_DOMAIN.into())
                .or_insert(1);
            for (id, node) in matches {
                // Leave any shared producers in place. Liveness cleanup
                // removes the histogram when nothing else consumes it.
                graph.replace_node(id, node);
            }
        }
        Ok(())
    }
}

fn recognize(graph: &Graph, terminal: &Node) -> Option<(ValueId, ValueId)> {
    let matcher = Lookup(graph);
    if !plain(terminal, "Where") || terminal.outputs.len() != 1 {
        return None;
    }
    let [condition, zero, selected] = operands(terminal)?;
    matcher.literal(zero, &[], &[0])?;
    let [ranks, minimum] = matcher.inputs(condition, "Less")?;
    let [prefix, indices] = matcher.axis_inputs(selected, "GatherElements", 1)?;
    let [clamped, index_minimum] = matcher.inputs(indices, "Sub")?;
    let [lower, maximum] = matcher.inputs(clamped, "Min")?;
    if index_minimum != minimum || matcher.inputs(lower, "Max")? != [ranks, minimum] {
        return None;
    }
    let [counts] = matcher.scalar_extreme(minimum, "ReduceMin")?;
    if matcher.scalar_extreme(maximum, "ReduceMax")? != [counts] {
        return None;
    }
    let [histogram, axis] = matcher.inputs(prefix, "CumSum")?;
    matcher.literal(axis, &[], &[1])?;
    let scatter = matcher.node(histogram, "ScatterElements")?;
    if scatter.attributes.len() != 2
        || scatter.attr("axis")?.as_int()? != 1
        || !matches!(scatter.attr("reduction"), Some(Attribute::String(mode)) if mode == b"add")
    {
        return None;
    }
    let [empty, positions, ones] = operands(scatter)?;
    if matcher.inputs(positions, "Sub")? != [counts, minimum] {
        return None;
    }

    let count_shape = as_static_shape(graph.value(counts).tensor_shape()?)?;
    let [batch, _] = count_shape.as_slice() else {
        return None;
    };
    let rank_shape = as_static_shape(graph.value(ranks).tensor_shape()?)?;
    let [rank_batch, _] = rank_shape.as_slice() else {
        return None;
    };
    if rank_batch != batch
        || [counts, ranks, terminal.output_values().next()?]
            .into_iter()
            .any(|id| graph.value(id).dtype() != DataType::Int64)
    {
        return None;
    }
    if let Some(tensor) = matcher.inline(ones) {
        if tensor.dtype != DataType::Int64
            || tensor.dims != count_shape
            || tensor.checked_expected_bytes() != Some(tensor.data.len())
            || !tensor
                .data
                .chunks_exact(8)
                .all(|word| word == 1_i64.to_le_bytes())
        {
            return None;
        }
    } else {
        let count_shape = matcher.fill(ones, 1)?;
        if matcher.inputs(count_shape, "Shape")? != [counts] {
            return None;
        }
    }

    let [batch_value, width] = matcher.axis_inputs(matcher.fill(empty, 0)?, "Concat", 0)?;
    if matcher
        .literal(batch_value, &[1], &[i64::try_from(*batch).ok()?])
        .is_none()
    {
        let batch = matcher.unsqueeze(batch_value)?;
        let gather = matcher.node(batch, "Gather")?;
        if !plain(gather, "Gather") && !matches!(gather.attr("axis"), Some(Attribute::Int(0))) {
            return None;
        }
        if gather.attributes.len() > 1 {
            return None;
        }
        let [shape, axis] = operands(gather)?;
        matcher.literal(axis, &[], &[0])?;
        if matcher.inputs(shape, "Shape")? != [counts] {
            return None;
        }
    }
    let [span, increment] = matcher.inputs(matcher.unsqueeze(width)?, "Add")?;
    matcher.literal(increment, &[], &[1])?;
    if matcher.inputs(span, "Sub")? != [maximum, minimum] {
        return None;
    }
    Some((counts, ranks))
}

fn plain(node: &Node, op: &str) -> bool {
    node.is_default_domain()
        && node.op_type == op
        && node.attributes.is_empty()
        && !node.has_runtime_artifact()
        && node.overload.is_empty()
}

fn operands<const N: usize>(node: &Node) -> Option<[ValueId; N]> {
    node.inputs
        .iter()
        .copied()
        .collect::<Option<Vec<_>>>()?
        .try_into()
        .ok()
}

struct Lookup<'a>(&'a Graph);

impl<'a> Lookup<'a> {
    fn node(&self, output: ValueId, op: &str) -> Option<&'a Node> {
        let node = self.0.node(self.0.value(output).producer()?);
        (node.is_default_domain()
            && node.op_type == op
            && node.outputs.as_slice() == [Some(output)]
            && !node.has_runtime_artifact()
            && node.overload.is_empty())
        .then_some(node)
    }

    fn inputs<const N: usize>(&self, output: ValueId, op: &str) -> Option<[ValueId; N]> {
        let node = self.node(output, op)?;
        if !node.attributes.is_empty() {
            return None;
        }
        operands(node)
    }

    fn axis_inputs<const N: usize>(
        &self,
        output: ValueId,
        op: &str,
        axis: i64,
    ) -> Option<[ValueId; N]> {
        let node = self.node(output, op)?;
        if node.attributes.len() != 1 || node.attr("axis")?.as_int()? != axis {
            return None;
        }
        operands(node)
    }

    fn scalar_extreme(&self, output: ValueId, op: &str) -> Option<[ValueId; 1]> {
        let node = self.node(output, op)?;
        if node.attributes.len() != 1 || node.attr("keepdims")?.as_int()? != 0 {
            return None;
        }
        operands(node)
    }

    fn fill(&self, value: ValueId, scalar: i64) -> Option<ValueId> {
        let node = self.node(value, "ConstantOfShape")?;
        let Some(Attribute::Tensor(fill)) = node.attr("value") else {
            return None;
        };
        if node.attributes.len() != 1
            || fill.dtype != DataType::Int64
            || fill.dims != [1]
            || fill.data.as_ref() != scalar.to_le_bytes()
        {
            return None;
        }
        let [shape] = operands(node)?;
        Some(shape)
    }

    fn unsqueeze(&self, output: ValueId) -> Option<ValueId> {
        let [input, axes] = self.inputs(output, "Unsqueeze")?;
        self.literal(axes, &[1], &[0])?;
        Some(input)
    }

    fn inline(&self, value: ValueId) -> Option<&'a onnx_runtime_ir::TensorData> {
        if !self.0.is_constant_initializer(value) {
            return None;
        }
        match self.0.initializers().get(&value)? {
            WeightRef::Inline(value) => Some(value),
            _ => None,
        }
    }

    fn literal(&self, value: ValueId, shape: &[usize], expected: &[i64]) -> Option<()> {
        let tensor = self.inline(value)?;
        (tensor.dtype == DataType::Int64
            && tensor.dims == shape
            && onnx_runtime_ir::read_vec_le::<i64>(&tensor.data)
                .ok()?
                .as_slice()
                == expected)
            .then_some(())
    }
}
