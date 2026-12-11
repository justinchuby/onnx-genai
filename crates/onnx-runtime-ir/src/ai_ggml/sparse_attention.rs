use super::{emit_float_node, emit_node, glu_scalar, inline_constant, int64_vector};
use crate::{Attribute, DataType, Graph, Node, NodeId, ValueId, dequantize_packed::Metadata};

fn dimensions(
    graph: &Graph,
    value: ValueId,
    name: &str,
    rank: usize,
) -> Result<Vec<usize>, String> {
    let shape = graph
        .value(value)
        .tensor_shape()
        .filter(|s| s.len() == rank)
        .and_then(|s| s.iter().map(|d| d.as_static()).collect::<Option<Vec<_>>>())
        .ok_or_else(|| format!("declare {name} with a static rank-{rank} shape"))?;
    if shape.iter().any(|&d| d == 0 || d >= i32::MAX as usize) {
        return Err(format!(
            "declare {name} with positive dimensions below INT32_MAX"
        ));
    }
    Ok(shape)
}

fn dtype(graph: &Graph, id: ValueId, port: &str, accepted: &[DataType]) -> Result<(), String> {
    let actual = graph.value(id).dtype;
    if !accepted.contains(&actual) {
        return Err(format!("{port} has type {actual:?}; provide {accepted:?}"));
    }
    Ok(())
}

fn reshape(graph: &mut Graph, id: ValueId, shape: &[i64], dtype: DataType) -> ValueId {
    let shape = int64_vector(graph, shape);
    emit_node(graph, "Reshape", 14, vec![Some(id), Some(shape)], dtype, [])
}

fn cast(graph: &mut Graph, id: ValueId, to: DataType) -> ValueId {
    if graph.value(id).dtype == to {
        return id;
    }
    emit_node(
        graph,
        "Cast",
        19,
        vec![Some(id)],
        to,
        [("to", Attribute::Int(to as i64))],
    )
}

fn gather(graph: &mut Graph, data: ValueId, indices: ValueId, axis: i64) -> ValueId {
    emit_node(
        graph,
        "Gather",
        13,
        vec![Some(data), Some(indices)],
        graph.value(data).dtype,
        [("axis", Attribute::Int(axis))],
    )
}

fn tile_axes(graph: &mut Graph, data: ValueId, from: &[usize], to: &[usize]) -> ValueId {
    let mut data = data;
    for (axis, (&a, &b)) in from.iter().zip(to).enumerate() {
        if a != 1 && a != b {
            let indices = int64_vector(graph, &(0..b).map(|i| (i % a) as i64).collect::<Vec<_>>());
            data = gather(graph, data, indices, axis as i64);
        }
    }
    data
}

fn finish(node: &Node, op: &str, version: i64, inputs: Vec<Option<ValueId>>) -> Node {
    let mut replacement = node.clone();
    replacement.domain.clear();
    replacement.op_type = op.into();
    replacement.version = Some(version);
    replacement.inputs = inputs;
    replacement.attributes.clear();
    replacement
}

pub(super) fn lower_indexer(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(q), Some(k), Some(w), Some(mask)], [Some(output)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err("provide LightningIndexer Q, K, weights, mask, and one output".into());
    };
    dtype(graph, *q, "LightningIndexer Q", &[DataType::Float32])?;
    dtype(graph, *w, "LightningIndexer weights", &[DataType::Float32])?;
    dtype(
        graph,
        *output,
        "LightningIndexer output",
        &[DataType::Float32, DataType::Undefined],
    )?;
    dtype(
        graph,
        *mask,
        "LightningIndexer mask",
        &[DataType::Float16, DataType::Float32],
    )?;
    let qs = dimensions(graph, *q, "LightningIndexer Q", 4)?;
    let (streams, tokens, heads, depth) = (qs[0], qs[1], qs[2], qs[3]);
    let ms = dimensions(graph, *mask, "LightningIndexer mask", 3)?;
    if ms[1] != tokens
        || !streams.is_multiple_of(ms[0])
        || dimensions(graph, *w, "LightningIndexer weights", 3)? != [streams, tokens, heads]
    {
        return Err("LightningIndexer mask and weights must match Q tokens, heads and streams; mask streams must divide Q streams".into());
    }
    let keys = ms[2];
    let expected = [streams, keys, depth];
    let k = if graph.value(*k).dtype == DataType::Uint8 {
        if node
            .attributes
            .keys()
            .any(|key| !matches!(key.as_str(), "format" | "shape"))
        {
            return Err("use format and shape for packed LightningIndexer K".into());
        }
        let metadata = Metadata::from_node(node)?;
        let bytes = dimensions(graph, *k, "LightningIndexer packed K", 1)?;
        if metadata.shape() != expected || bytes[0] != metadata.packed_bytes() {
            return Err(format!(
                "declare packed LightningIndexer K with logical shape {expected:?} and its exact byte span"
            ));
        }
        let result = graph.create_value(DataType::Float32, crate::static_shape(expected));
        let mut decode = Node::new(NodeId(0), "DequantizePacked", vec![Some(*k)], vec![result]);
        decode.version = Some(29);
        decode.attributes.clone_from(&node.attributes);
        graph.insert_node(decode);
        result
    } else {
        if !node.attributes.is_empty() {
            return Err("remove packed attributes from typed LightningIndexer K".into());
        }
        dtype(
            graph,
            *k,
            "LightningIndexer K",
            &[
                DataType::Float32,
                DataType::Float16,
                DataType::BFloat16,
                DataType::Float8E4M3FN,
            ],
        )?;
        if dimensions(graph, *k, "LightningIndexer K", 3)? != expected {
            return Err(format!(
                "declare LightningIndexer K with shape {expected:?}"
            ));
        }
        cast(graph, *k, DataType::Float32)
    };
    let hf = i64::try_from(
        tokens
            .checked_mul(heads)
            .ok_or("LightningIndexer token-head extent overflows")?,
    )
    .map_err(|_| "LightningIndexer token-head extent exceeds INT64")?;
    let q = reshape(graph, *q, &[0, hf, depth as i64], DataType::Float32);
    let k = emit_node(
        graph,
        "Transpose",
        13,
        vec![Some(k)],
        DataType::Float32,
        [("perm", Attribute::Ints(vec![0, 2, 1]))],
    );
    let dot = emit_float_node(graph, "MatMul", 13, vec![Some(q), Some(k)]);
    let dot = reshape(
        graph,
        dot,
        &[0, tokens as i64, heads as i64, keys as i64],
        DataType::Float32,
    );
    let dot = emit_float_node(graph, "Relu", 14, vec![Some(dot)]);
    let axis = int64_vector(graph, &[-1]);
    let weights = emit_float_node(graph, "Unsqueeze", 13, vec![Some(*w), Some(axis)]);
    let weighted = emit_float_node(graph, "Mul", 14, vec![Some(dot), Some(weights)]);
    let axis = int64_vector(graph, &[2]);
    let score = emit_node(
        graph,
        "ReduceSum",
        13,
        vec![Some(weighted), Some(axis)],
        DataType::Float32,
        [("keepdims", Attribute::Int(0))],
    );
    let mask = cast(graph, *mask, DataType::Float32);
    let mask = tile_axes(graph, mask, &ms, &[streams, tokens, keys]);
    Ok(finish(node, "Add", 14, vec![Some(score), Some(mask)]))
}

fn i32_scalar(graph: &mut Graph, value: i32) -> ValueId {
    inline_constant(graph, DataType::Int32, vec![], value.to_le_bytes().to_vec())
}

fn bounded(graph: &mut Graph, indices: ValueId, end: i32) -> ValueId {
    let zero = i32_scalar(graph, 0);
    let end = i32_scalar(graph, end);
    let negative = emit_node(
        graph,
        "Less",
        13,
        vec![Some(indices), Some(zero)],
        DataType::Bool,
        [],
    );
    let indices = emit_node(
        graph,
        "Where",
        16,
        vec![Some(negative), Some(end), Some(indices)],
        DataType::Int32,
        [],
    );
    let in_range = emit_node(
        graph,
        "Less",
        13,
        vec![Some(indices), Some(end)],
        DataType::Bool,
        [],
    );
    emit_node(
        graph,
        "Where",
        16,
        vec![Some(in_range), Some(indices), Some(end)],
        DataType::Int32,
        [],
    )
}

fn expand(graph: &mut Graph, src: ValueId, shape: &[usize]) -> ValueId {
    let shape = int64_vector(graph, &shape.iter().map(|&n| n as i64).collect::<Vec<_>>());
    emit_node(
        graph,
        "Expand",
        13,
        vec![Some(src), Some(shape)],
        graph.value(src).dtype,
        [],
    )
}

pub(super) fn lower_mask(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(mask), Some(picks), optional @ ..], [Some(output)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err(
            "provide TopKMask mask, picks, optional scores, blocks and extra cells, and one output"
                .into(),
        );
    };
    if optional.len() > 3 || !node.attributes.is_empty() {
        return Err("TopKMask takes at most five input positions and has no attributes".into());
    }
    dtype(
        graph,
        *mask,
        "TopKMask mask",
        &[DataType::Float16, DataType::Float32],
    )?;
    let result_type = graph.value(*mask).dtype;
    dtype(
        graph,
        *output,
        "TopKMask output",
        &[result_type, DataType::Undefined],
    )?;
    dtype(graph, *picks, "TopKMask picks", &[DataType::Int32])?;
    let ms = dimensions(graph, *mask, "TopKMask mask", 4)?;
    let ps = dimensions(graph, *picks, "TopKMask picks", 4)?;
    let [batch, heads, rows, top] = [ps[0], ps[1], ps[2], ps[3]];
    let cells = ms[3];
    if ms[..3].iter().zip(&ps).any(|(&a, &b)| !b.is_multiple_of(a)) {
        return Err(
            "TopKMask mask row extents must divide the corresponding pick row extents".into(),
        );
    }
    let scores = optional.first().copied().flatten();
    let blocks = optional.get(1).copied().flatten();
    let extra = optional.get(2).copied().flatten();
    let ss = scores
        .map(|id| {
            dtype(graph, id, "TopKMask scores", &[DataType::Float32])?;
            let s = dimensions(graph, id, "TopKMask scores", 4)?;
            if s[..3] != ps[..3] {
                return Err("TopKMask scores must share the pick row dimensions".into());
            }
            Ok::<_, String>(s)
        })
        .transpose()?;
    let bs = blocks
        .map(|id| {
            dtype(graph, id, "TopKMask blocks", &[DataType::Int32])?;
            dimensions(graph, id, "TopKMask blocks", 2)
        })
        .transpose()?;
    let es = extra
        .map(|id| {
            dtype(graph, id, "TopKMask extra cells", &[DataType::Int32])?;
            let s = dimensions(graph, id, "TopKMask extra cells", 4)?;
            if s[..3] != ps[..3] {
                return Err("TopKMask extra cells must share the pick row dimensions".into());
            }
            Ok::<_, String>(s)
        })
        .transpose()?;
    let candidates = bs
        .as_ref()
        .map(|s| s[0])
        .or_else(|| ss.as_ref().map(|s| s[3]))
        .unwrap_or(cells);
    if ss.as_ref().is_some_and(|s| s[3] != candidates) {
        return Err("TopKMask score count must match the block table rows".into());
    }

    let ninf = glu_scalar(graph, f32::NEG_INFINITY);
    let zero_i32 = i32_scalar(graph, 0);
    let candidate_end = i32_scalar(graph, candidates as i32);
    let cell_end = i32_scalar(graph, cells as i32);
    let mut picks = bounded(graph, *picks, candidates as i32);
    if let Some(scores) = scores {
        let in_range = emit_node(
            graph,
            "Less",
            13,
            vec![Some(picks), Some(candidate_end)],
            DataType::Bool,
            [],
        );
        let safe = emit_node(
            graph,
            "Where",
            16,
            vec![Some(in_range), Some(picks), Some(zero_i32)],
            DataType::Int32,
            [],
        );
        let selected = emit_node(
            graph,
            "GatherElements",
            13,
            vec![Some(scores), Some(safe)],
            DataType::Float32,
            [("axis", Attribute::Int(3))],
        );
        let valid = emit_node(
            graph,
            "Less",
            13,
            vec![Some(ninf), Some(selected)],
            DataType::Bool,
            [],
        );
        picks = emit_node(
            graph,
            "Where",
            16,
            vec![Some(valid), Some(picks), Some(candidate_end)],
            DataType::Int32,
            [],
        );
    }
    let mut pick_width = top;
    let picks = if let (Some(blocks), Some(shape)) = (blocks, bs) {
        pick_width = top
            .checked_mul(shape[1])
            .filter(|n| *n < i32::MAX as usize)
            .ok_or("TopKMask selected cell extent exceeds INT32")?;
        let flat = reshape(graph, picks, &[-1], DataType::Int32);
        let found = emit_node(
            graph,
            "Less",
            13,
            vec![Some(flat), Some(candidate_end)],
            DataType::Bool,
            [],
        );
        let safe = emit_node(
            graph,
            "Where",
            16,
            vec![Some(found), Some(flat), Some(zero_i32)],
            DataType::Int32,
            [],
        );
        let chosen = gather(graph, blocks, safe, 0);
        let expanded = reshape(graph, flat, &[-1, 1], DataType::Int32);
        let found = emit_node(
            graph,
            "Less",
            13,
            vec![Some(expanded), Some(candidate_end)],
            DataType::Bool,
            [],
        );
        let chosen = emit_node(
            graph,
            "Where",
            16,
            vec![Some(found), Some(chosen), Some(cell_end)],
            DataType::Int32,
            [],
        );
        reshape(
            graph,
            chosen,
            &[batch as i64, heads as i64, rows as i64, pick_width as i64],
            DataType::Int32,
        )
    } else {
        let valid = emit_node(
            graph,
            "Less",
            13,
            vec![Some(picks), Some(candidate_end)],
            DataType::Bool,
            [],
        );
        emit_node(
            graph,
            "Where",
            16,
            vec![Some(valid), Some(picks), Some(cell_end)],
            DataType::Int32,
            [],
        )
    };
    let zero = glu_scalar(graph, 0.);
    let one = glu_scalar(graph, 1.);
    let empty = expand(graph, zero, &[batch, heads, rows, cells + 1]);
    let scatter = |graph: &mut Graph, base, indices, width| {
        let indices = bounded(graph, indices, cells as i32);
        let active = expand(graph, one, &[batch, heads, rows, width]);
        emit_node(
            graph,
            "ScatterElements",
            18,
            vec![Some(base), Some(indices), Some(active)],
            DataType::Float32,
            [
                ("axis", Attribute::Int(3)),
                ("reduction", Attribute::String(b"max".to_vec())),
            ],
        )
    };
    let live = scatter(graph, empty, picks, pick_width);
    let live = if let (Some(extra), Some(shape)) = (extra, es) {
        scatter(graph, live, extra, shape[3])
    } else {
        live
    };
    let start = int64_vector(graph, &[0]);
    let end = int64_vector(graph, &[cells as i64]);
    let axis = int64_vector(graph, &[3]);
    let live = emit_float_node(
        graph,
        "Slice",
        13,
        vec![Some(live), Some(start), Some(end), Some(axis)],
    );
    let live = emit_node(
        graph,
        "Less",
        13,
        vec![Some(zero), Some(live)],
        DataType::Bool,
        [],
    );
    let mask = cast(graph, *mask, DataType::Float32);
    let mask = tile_axes(graph, mask, &ms, &[batch, heads, rows, cells]);
    if result_type == DataType::Float32 {
        Ok(finish(
            node,
            "Where",
            16,
            vec![Some(live), Some(mask), Some(ninf)],
        ))
    } else {
        let selected =
            emit_float_node(graph, "Where", 16, vec![Some(live), Some(mask), Some(ninf)]);
        let mut result = finish(node, "Cast", 19, vec![Some(selected)]);
        result
            .attributes
            .insert("to".into(), Attribute::Int(result_type as i64));
        Ok(result)
    }
}
