use super::{emit_float_node, emit_node, inline_constant, int64_vector};
use crate::{Attribute, DataType, Dim, Graph, Node, NodeId, ValueId};

fn expand(graph: &mut Graph, value: ValueId, axis: i64) -> ValueId {
    let axis = int64_vector(graph, &[axis]);
    emit_float_node(graph, "Unsqueeze", 13, vec![Some(value), Some(axis)])
}

fn multiply(graph: &mut Graph, a: ValueId, b: ValueId) -> ValueId {
    emit_float_node(graph, "Mul", 14, vec![Some(a), Some(b)])
}

fn scratch(graph: &mut Graph) -> ValueId {
    let value = graph.create_value(DataType::Float32, vec![]);
    graph.mark_value_shape_unknown(value);
    value
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let [
        Some(bank),
        Some(x),
        Some(dt),
        Some(a),
        Some(b),
        Some(c),
        Some(ids),
    ] = node.inputs.as_slice()
    else {
        return Err("provide SsmScan state bank, X, dt, A, B, C, and state IDs".into());
    };
    let [Some(y), Some(snapshots)] = node.outputs.as_slice() else {
        return Err("provide SsmScan Y and state snapshot outputs".into());
    };
    if node.attributes.keys().any(|key| key != "snapshot_count") {
        return Err("remove unsupported SsmScan attributes; use snapshot_count".into());
    }
    let k = match node.attr("snapshot_count") {
        None => 1,
        Some(Attribute::Int(k)) if (1..=i64::from(i32::MAX)).contains(k) => *k,
        _ => return Err("set SsmScan snapshot_count to a positive INT32-sized integer".into()),
    };
    let shape = |id, name, dtype, rank| -> Result<Vec<Dim>, String> {
        let value = graph.value(id);
        if value.dtype() == dtype
            && let Some(shape) = value.tensor_shape()
            && shape.len() == rank
        {
            return Ok(shape.clone());
        }
        Err(format!("declare SsmScan {name} as rank-{rank} {dtype:?}"))
    };
    let xs = shape(*x, "X", DataType::Float32, 4)?;
    let ss = shape(*bank, "state bank", DataType::Float32, 4)?;
    let ds = shape(*dt, "dt", DataType::Float32, 3)?;
    let aas = shape(*a, "A", DataType::Float32, 2)?;
    let bs = shape(*b, "B", DataType::Float32, 4)?;
    let cs = shape(*c, "C", DataType::Float32, 4)?;
    let is = shape(*ids, "state IDs", DataType::Int32, 1)?;
    let (heads, groups) = match (xs[2].as_static(), bs[2].as_static()) {
        (Some(h), Some(g)) if g > 0 && h > 0 && h % g == 0 => (h, g),
        _ => return Err(
            "declare positive static SsmScan head and group counts with heads divisible by groups"
                .into(),
        ),
    };
    let decay_width = aas[1]
        .as_static()
        .ok_or("declare the static SsmScan A width")?;
    if decay_width == 0 || (decay_width != 1 && k != 1) {
        return Err(
            "use snapshot_count=1 with per-state SsmScan decay; A width must be positive".into(),
        );
    }
    if xs[1].as_static() == Some(0) {
        return Err("provide at least one SsmScan token".into());
    }
    for (label, dims) in [
        ("batch", vec![xs[0], ds[0], bs[0], cs[0], is[0]]),
        ("tokens", vec![xs[1], ds[1], bs[1], cs[1]]),
        ("heads", vec![xs[2], ss[1], ds[2], aas[0]]),
        ("head width", vec![xs[3], ss[2]]),
        ("groups", vec![bs[2], cs[2]]),
        ("state width", vec![ss[3], bs[3], cs[3]]),
    ] {
        let mut sizes = dims.into_iter().filter_map(Dim::as_static);
        if let Some(first) = sizes.next()
            && (first == 0 || sizes.any(|size| size != first))
        {
            return Err(format!(
                "SsmScan {label} dimensions must be positive and match across inputs"
            ));
        }
    }
    if decay_width != 1 && ss[3].as_static().is_some_and(|s| s != decay_width) {
        return Err("SsmScan A width must be 1 or equal the state width".into());
    }

    // Gather accepts negative indices. GGML state slots are nonnegative.
    let scalar = |graph: &mut Graph, n: i32| {
        inline_constant(graph, DataType::Int32, vec![], n.to_le_bytes().to_vec())
    };
    let zero = scalar(graph, 0);
    let invalid = scalar(graph, i32::MAX);
    let negative = emit_node(
        graph,
        "Less",
        13,
        vec![Some(*ids), Some(zero)],
        DataType::Bool,
        [],
    );
    let ids = emit_node(
        graph,
        "Where",
        16,
        vec![Some(negative), Some(invalid), Some(*ids)],
        DataType::Int32,
        [],
    );
    let state = emit_float_node(graph, "Gather", 13, vec![Some(*bank), Some(ids)]);
    let dt = emit_float_node(graph, "Softplus", 1, vec![Some(*dt)]);
    let dt = expand(graph, dt, -1);
    let x_step = multiply(graph, *x, dt);
    let decay = multiply(graph, dt, *a);
    let decay = emit_float_node(graph, "Exp", 13, vec![Some(decay)]);
    let group_ids = int64_vector(
        graph,
        &(0..heads)
            .map(|head| (head / (heads / groups)) as i64)
            .collect::<Vec<_>>(),
    );
    let [b, c] = [*b, *c].map(|value| {
        emit_node(
            graph,
            "Gather",
            13,
            vec![Some(value), Some(group_ids)],
            DataType::Float32,
            [("axis", Attribute::Int(2))],
        )
    });

    let mut body = Graph::new();
    body.opset_imports.insert(String::new(), 18);
    let mut symbols = std::collections::HashMap::new();
    let mut input = |name, shape: Vec<Dim>| {
        let shape = shape
            .into_iter()
            .map(|dim| match dim {
                Dim::Static(_) => dim,
                Dim::Symbolic(symbol) => Dim::Symbolic(
                    *symbols
                        .entry(symbol)
                        .or_insert_with(|| body.create_symbol(None)),
                ),
            })
            .collect();
        let id = body.create_named_value(name, DataType::Float32, shape);
        body.add_input(id);
        id
    };
    let (batch, head, dim, width) = (xs[0], xs[2], xs[3], ss[3]);
    let s = input("state", vec![batch, head, dim, width]);
    let x_in = input("x_dt", vec![batch, head, dim]);
    let decay_in = input("decay", vec![batch, head, aas[1]]);
    let b_in = input("b", vec![batch, head, width]);
    let c_in = input("c", vec![batch, head, width]);
    let x_in = expand(&mut body, x_in, -1);
    let decay_in = expand(&mut body, decay_in, 2);
    let b_in = expand(&mut body, b_in, 2);
    let c_in = expand(&mut body, c_in, 2);
    let decayed = multiply(&mut body, s, decay_in);
    let driven = multiply(&mut body, x_in, b_in);
    let present = emit_float_node(&mut body, "Add", 14, vec![Some(decayed), Some(driven)]);
    let weighted = multiply(&mut body, present, c_in);
    let last = int64_vector(&mut body, &[-1]);
    let output = emit_node(
        &mut body,
        "ReduceSum",
        13,
        vec![Some(weighted), Some(last)],
        DataType::Float32,
        [("keepdims", Attribute::Int(0))],
    );
    body.add_output(present);
    body.add_output(output);
    let final_state = scratch(graph);
    let mut outputs = vec![final_state, *y];
    let all_states = if k > 1 {
        let inner_copy = emit_float_node(&mut body, "Identity", 16, vec![Some(present)]);
        body.add_output(inner_copy);
        let all = scratch(graph);
        outputs.push(all);
        Some(all)
    } else {
        None
    };
    let mut scan = Node::new(
        NodeId(0),
        "Scan",
        [state, x_step, decay, b, c].into_iter().map(Some).collect(),
        outputs,
    );
    scan.version = Some(18);
    scan.attributes
        .insert("num_scan_inputs".into(), Attribute::Int(4));
    scan.attributes
        .insert("scan_input_axes".into(), Attribute::Ints(vec![1; 4]));
    scan.attributes.insert(
        "scan_output_axes".into(),
        Attribute::Ints(if k > 1 { vec![1, 0] } else { vec![1] }),
    );
    if k > 1 {
        scan.attributes
            .insert("scan_output_directions".into(), Attribute::Ints(vec![0, 1]));
    }
    let scan = graph.insert_node(scan);
    graph.subgraphs.insert((scan, "body".into()), body);
    let mut last = if let Some(all) = all_states
        && let Some(tokens) = xs[1].as_static()
    {
        let positions = int64_vector(graph, &(0..k.min(tokens as i64)).collect::<Vec<_>>());
        Node::new(
            node.id,
            "Gather",
            vec![Some(all), Some(positions)],
            vec![*snapshots],
        )
    } else if let Some(all) = all_states {
        let starts = int64_vector(graph, &[0]);
        let ends = int64_vector(graph, &[k]);
        Node::new(
            node.id,
            "Slice",
            vec![Some(all), Some(starts), Some(ends)],
            vec![*snapshots],
        )
    } else {
        let axes = int64_vector(graph, &[0]);
        Node::new(
            node.id,
            "Unsqueeze",
            vec![Some(final_state), Some(axes)],
            vec![*snapshots],
        )
    };
    last.name.clone_from(&node.name);
    last.version = Some(13);
    Ok(last)
}
