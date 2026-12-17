//! Opt-in lowering for the fixed, all-visible Host producer graph.

use onnx_runtime_ir::{
    Attribute, DataType, Dim, Graph, Node, NodeId, TensorData, ValueId, WeightRef,
};

fn input(node: &Node, index: usize) -> Result<ValueId, String> {
    node.inputs().get(index).copied().flatten().ok_or_else(|| {
        format!(
            "logical attention prefix requires input {index} of {}",
            node.op_type
        )
    })
}

fn producer<'a>(graph: &'a Graph, value: ValueId, op_type: &str) -> Result<&'a Node, String> {
    graph
        .value(value)
        .producer()
        .and_then(|id| graph.try_node(id))
        .filter(|node| node.domain().is_empty() && node.op_type == op_type)
        .ok_or_else(|| format!("logical attention prefix expected {value:?} from {op_type}"))
}

fn i64_vector(graph: &mut Graph, name: &str, values: &[i64]) -> ValueId {
    let value = graph.create_named_value(name, DataType::Int64, vec![Dim::Static(values.len())]);
    let bytes = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    graph.set_initializer(
        value,
        WeightRef::Inline(TensorData::from_raw(DataType::Int64, vec![values.len()], bytes).into()),
    );
    value
}

fn append(graph: &mut Graph, op_type: &str, inputs: &[ValueId], output: ValueId) {
    graph.insert_node(Node::new(
        NodeId(0),
        op_type,
        inputs.iter().copied().map(Some).collect(),
        vec![output],
    ));
}

pub(super) fn lower(graph: &mut Graph, capacity: usize) -> Result<(), String> {
    let attention = graph
        .nodes()
        .values()
        .filter(|node| node.domain().is_empty() && node.op_type == "Attention")
        .map(|node| node.id())
        .collect::<Vec<_>>();
    if attention.is_empty() {
        return Err("logical prefix requires fixed all-visible Attention".into());
    }
    let mut verified = Vec::new();
    let mut shared = None;
    for id in attention {
        let node = graph.node(id);
        if node.inputs().len() != 4 || node.outputs().len() != 1 {
            return Err(format!(
                "logical prefix requires the fixed Attention ABI at {id:?}"
            ));
        }
        let mask = input(node, 3)?;
        let causal = producer(graph, mask, "LessOrEqual")?;
        let slots = input(causal, 0)?;
        let canonical_slots = matches!(graph.initializers().get(&slots), Some(WeightRef::Inline(t))
            if t.dtype == DataType::Int64 && t.dims == [capacity]
                && t.data.len() == capacity.saturating_mul(8)
                && t.data.chunks_exact(8).enumerate().all(|(i, bytes)| bytes == (i as i64).to_le_bytes()));
        if !canonical_slots {
            return Err(format!(
                "logical prefix requires causal slots [0, {capacity}) at {id:?}"
            ));
        }
        let position_view = input(causal, 1)?;
        let positions = input(producer(graph, position_view, "Unsqueeze")?, 0)?;
        if shared.is_some_and(|previous| previous != (mask, positions)) {
            return Err(
                "fixed Attention layers disagree on their shared causal mask or positions".into(),
            );
        }
        shared = Some((mask, positions));
        let verify_cast = |slot| {
            let output = input(node, slot)?;
            let cast = producer(graph, output, "Cast")?;
            let present = input(cast, 0)?;
            let scatter = producer(graph, present, "ScatterElements")?;
            let indices = producer(graph, input(scatter, 1)?, "Expand")?;
            let index_positions = producer(graph, input(indices, 0)?, "Unsqueeze")?;
            if input(index_positions, 0)? != positions
                || !matches!(scatter.attributes.get("axis"), Some(Attribute::Int(2)))
                || graph.value(present).shape().get(2) != Some(&Dim::Static(capacity))
                || graph.value(present).shape().len() != 4
                || graph.value(output).shape().len() != 4
                || graph.value(output).dtype() != DataType::Float32
                || graph.value(output).is_graph_output()
                || graph.num_uses(output) != 1
            {
                return Err(format!(
                    "logical prefix requires exclusive BNSH K/V casts and shared write positions at {id:?} input {slot}"
                ));
            }
            Ok((cast.id(), present, output))
        };
        verified.push((id, verify_cast(1)?, verify_cast(2)?));
    }
    let (mask, positions) = shared.ok_or("logical prefix has no shared causal mask")?;
    if graph.value(mask).dtype() != DataType::Bool
        || graph.value(mask).shape().len() != 4
        || graph.value(positions).dtype() != DataType::Int64
        || graph.value(positions).shape().len() != 2
    {
        return Err(
            "logical prefix requires rank-four boolean masks and rank-two INT64 positions".into(),
        );
    }

    let shape_param = i64_vector(graph, "logical_prefix_flatten", &[-1]);
    let zero = i64_vector(graph, "logical_prefix_zero", &[0]);
    let sentinel = i64_vector(graph, "logical_prefix_empty_position", &[-1]);
    let one = i64_vector(graph, "logical_prefix_one", &[1]);
    let kv_axis = i64_vector(graph, "logical_prefix_kv_axis", &[2]);
    let mask_axis = i64_vector(graph, "logical_prefix_mask_axis", &[3]);
    let flat_len = Dim::Symbolic(graph.create_symbol(None));
    let flat = graph.create_value(DataType::Int64, vec![flat_len]);
    append(graph, "Reshape", &[positions, shape_param], flat);
    // The sentinel gives empty position tensors an exclusive end of zero.
    let sentinel_len = Dim::Symbolic(graph.create_symbol(None));
    let with_sentinel = graph.create_value(DataType::Int64, vec![sentinel_len]);
    let mut concat = Node::new(
        NodeId(0),
        "Concat",
        vec![Some(flat), Some(sentinel)],
        vec![with_sentinel],
    );
    concat.attributes.insert("axis".into(), Attribute::Int(0));
    graph.insert_node(concat);
    let max = graph.create_value(DataType::Int64, vec![Dim::Static(1)]);
    append(graph, "ReduceMax", &[with_sentinel, zero], max);
    let end = graph.create_value(DataType::Int64, vec![Dim::Static(1)]);
    append(graph, "Add", &[max, one], end);
    let active = Dim::Symbolic(graph.intern_symbol("logical_attention_prefix"));
    let slice = |graph: &mut Graph, value, axis_value, axis: usize| {
        let input = graph.value(value);
        let mut shape = input.shape().to_vec();
        shape[axis] = active;
        let output = graph.create_value(input.dtype(), shape);
        append(graph, "Slice", &[value, zero, end, axis_value], output);
        output
    };
    let mask = slice(graph, mask, mask_axis, 3);
    for (id, key, value) in verified {
        for (cast, present, output) in [key, value] {
            let sliced = slice(graph, present, kv_axis, 2);
            let mut cast_node = graph.node(cast).clone();
            cast_node.set_input(0, Some(sliced));
            let shape = graph.value(sliced).shape().to_vec();
            graph
                .value_mut(output)
                .set_tensor_facts(DataType::Float32, shape);
            graph.replace_node(cast, cast_node);
        }
        let mut node = graph.node(id).clone();
        node.set_input(3, Some(mask));
        graph.replace_node(id, node);
    }
    Ok(())
}
