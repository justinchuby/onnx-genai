mod grouped_rows;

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
    let actual = graph.value(id).dtype();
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
    if graph.value(id).dtype() == to {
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
        graph.value(data).dtype(),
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
    let q_dims = graph
        .value(*q)
        .tensor_shape()
        .filter(|s| s.len() == 4)
        .cloned()
        .ok_or("declare LightningIndexer Q with rank-4 shape")?;
    let w_dims = graph
        .value(*w)
        .tensor_shape()
        .filter(|s| s.len() == 3)
        .cloned()
        .ok_or("declare LightningIndexer weights with rank-3 shape")?;
    let m_dims = graph
        .value(*mask)
        .tensor_shape()
        .filter(|s| s.len() == 3)
        .cloned()
        .ok_or("declare LightningIndexer mask with rank-3 shape")?;
    let k_is_packed = graph.value(*k).dtype() == DataType::Uint8;
    let all_static = !k_is_packed
        && q_dims.iter().all(|d| d.as_static().is_some())
        && w_dims.iter().all(|d| d.as_static().is_some())
        && m_dims.iter().all(|d| d.as_static().is_some());
    if !k_is_packed && !all_static {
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
        let k_dims = graph
            .value(*k)
            .tensor_shape()
            .filter(|s| s.len() == 3)
            .cloned()
            .ok_or("declare LightningIndexer K with rank-3 shape")?;
        let compat = |a: crate::Dim, b: crate::Dim| match (a.as_static(), b.as_static()) {
            (Some(a), Some(b)) => a == b,
            _ => true,
        };
        if !compat(q_dims[0], w_dims[0])
            || !compat(q_dims[1], w_dims[1])
            || !compat(q_dims[2], w_dims[2])
            || !compat(q_dims[0], k_dims[0])
            || !compat(q_dims[3], k_dims[2])
            || !compat(q_dims[1], m_dims[1])
            || !compat(k_dims[1], m_dims[2])
        {
            return Err("LightningIndexer dynamic Q/K/weights/mask shapes disagree".into());
        }
        let k = cast(graph, *k, DataType::Float32);
        let k_t = emit_node(
            graph,
            "Transpose",
            13,
            vec![Some(k)],
            DataType::Float32,
            [("perm", Attribute::Ints(vec![0, 2, 1]))],
        );
        let axis1 = int64_vector(graph, &[1]);
        let k_4d = emit_float_node(graph, "Unsqueeze", 13, vec![Some(k_t), Some(axis1)]);
        let dot = emit_float_node(graph, "MatMul", 13, vec![Some(*q), Some(k_4d)]);
        let dot = emit_float_node(graph, "Relu", 14, vec![Some(dot)]);
        let axis_last = int64_vector(graph, &[-1]);
        let weights = emit_float_node(graph, "Unsqueeze", 13, vec![Some(*w), Some(axis_last)]);
        let weighted = emit_float_node(graph, "Mul", 14, vec![Some(dot), Some(weights)]);
        let axis2 = int64_vector(graph, &[2]);
        let score = emit_node(
            graph,
            "ReduceSum",
            13,
            vec![Some(weighted), Some(axis2)],
            DataType::Float32,
            [("keepdims", Attribute::Int(0))],
        );
        let mask = cast(graph, *mask, DataType::Float32);
        let mask = match (q_dims[0].as_static(), m_dims[0].as_static()) {
            (Some(qs), Some(ms)) if ms == 1 || ms == qs => mask,
            (Some(qs), Some(ms)) if ms > 0 && qs.is_multiple_of(ms) => {
                let idx =
                    int64_vector(graph, &(0..qs).map(|i| (i % ms) as i64).collect::<Vec<_>>());
                gather(graph, mask, idx, 0)
            }
            (None, Some(1)) => mask,
            (a, b) if a == b => mask,
            _ => {
                return Err(
                    "LightningIndexer dynamic mask streams must be 1, match Q streams, or statically divide Q streams"
                        .into(),
                );
            }
        };
        return Ok(finish(node, "Add", 14, vec![Some(score), Some(mask)]));
    }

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
    let k = if graph.value(*k).dtype() == DataType::Uint8 {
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
        graph.value(src).dtype(),
        [],
    )
}

struct Selection {
    scores: Option<ValueId>,
    blocks: Option<(ValueId, usize)>,
    extra: Option<(ValueId, usize)>,
    candidates: usize,
}

fn selection(
    graph: &Graph,
    optional: &[Option<ValueId>],
    ps: &[usize],
    cells: usize,
) -> Result<Selection, String> {
    let scores = optional.first().copied().flatten();
    let blocks = optional.get(1).copied().flatten();
    let extra = optional.get(2).copied().flatten();
    let ss = scores
        .map(|id| {
            dtype(graph, id, "TopK selection scores", &[DataType::Float32])?;
            let s = dimensions(graph, id, "TopK selection scores", 4)?;
            if s[..3] != ps[..3] {
                return Err("TopK selection scores must share the pick row dimensions".into());
            }
            Ok::<_, String>(s)
        })
        .transpose()?;
    let bs = blocks
        .map(|id| {
            dtype(graph, id, "TopK selection blocks", &[DataType::Int32])?;
            dimensions(graph, id, "TopK selection blocks", 2)
        })
        .transpose()?;
    let es = extra
        .map(|id| {
            dtype(graph, id, "TopK selection extra cells", &[DataType::Int32])?;
            let s = dimensions(graph, id, "TopK selection extra cells", 4)?;
            if s[..3] != ps[..3] {
                return Err("TopK selection extra cells must share the pick row dimensions".into());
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
        return Err("TopK selection score count must match the block table rows".into());
    }

    Ok(Selection {
        scores,
        blocks: blocks.zip(bs.map(|s| s[1])),
        extra: extra.zip(es.map(|s| s[3])),
        candidates,
    })
}

fn filter_picks(graph: &mut Graph, picks: ValueId, selection: &Selection) -> ValueId {
    let candidates = selection.candidates;
    let scores = selection.scores;
    let zero_i32 = i32_scalar(graph, 0);
    let candidate_end = i32_scalar(graph, candidates as i32);
    let mut picks = bounded(graph, picks, candidates as i32);
    if let Some(scores) = scores {
        let ninf = glu_scalar(graph, f32::NEG_INFINITY);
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
    picks
}

fn selected_cells(
    graph: &mut Graph,
    picks: ValueId,
    ps: [usize; 4],
    selection: &Selection,
    cells: usize,
) -> Result<(ValueId, usize), String> {
    let [batch, heads, rows, top] = ps;
    let candidates = selection.candidates;
    let zero_i32 = i32_scalar(graph, 0);
    let candidate_end = i32_scalar(graph, candidates as i32);
    let cell_end = i32_scalar(graph, cells as i32);
    let picks = filter_picks(graph, picks, selection);
    let mut pick_width = top;
    let picks = if let Some((blocks, block_width)) = selection.blocks {
        pick_width = top
            .checked_mul(block_width)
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
    Ok((picks, pick_width))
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
    let result_type = graph.value(*mask).dtype();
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
    let selection = selection(graph, optional, &ps, cells)?;
    let (picks, pick_width) =
        selected_cells(graph, *picks, [batch, heads, rows, top], &selection, cells)?;
    let ninf = glu_scalar(graph, f32::NEG_INFINITY);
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
    let live = if let Some((extra, width)) = selection.extra {
        scatter(graph, live, extra, width)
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

pub(super) fn lower_rows(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let ([Some(picks), optional @ ..], [Some(output)]) =
        (node.inputs.as_slice(), node.outputs.as_slice())
    else {
        return Err(
            "provide TopKRows picks, optional scores, blocks and extra cells, and one output"
                .into(),
        );
    };
    if optional.len() > 3
        || node
            .attributes
            .keys()
            .any(|name| !matches!(name.as_str(), "num_cells" | "capacity" | "group_size"))
    {
        return Err("TopKRows and TopKRowsMask take up to four input positions and attributes num_cells, capacity and group_size".into());
    }
    let int_attr = |name: &str| {
        node.attr(name)
            .and_then(Attribute::as_int)
            .and_then(|n| usize::try_from(n).ok())
            .filter(|&n| n > 0 && n < i32::MAX as usize)
            .ok_or_else(|| {
                format!(
                    "set {} {name} to a positive integer below INT32_MAX",
                    node.op_type
                )
            })
    };
    let cells = int_attr("num_cells")?;
    let ps: [usize; 4] = dimensions(graph, *picks, "TopKRows picks", 4)?
        .try_into()
        .expect("validated rank four");
    let [batch, heads, rows, top] = ps;
    dtype(graph, *picks, "TopKRows picks", &[DataType::Int32])?;
    let selection = selection(graph, optional, &ps, cells)?;
    let group = if node.attr("group_size").is_some() {
        int_attr("group_size")?
    } else {
        1
    };
    if group > 32 {
        return Err("TopKRows group_size must be from 1 through 32".into());
    }
    let list = node.op_type == super::TOP_K_ROWS;
    let result_type = graph.value(*output).dtype();
    dtype(
        graph,
        *output,
        "TopKRows output",
        if list {
            &[DataType::Int32, DataType::Undefined]
        } else {
            &[DataType::Float32, DataType::Float16, DataType::Undefined]
        },
    )?;
    if group > 1 {
        let capacity = node
            .attr("capacity")
            .map(|_| int_attr("capacity"))
            .transpose()?;
        return grouped_rows::lower(
            graph,
            node,
            *picks,
            ps,
            &selection,
            cells,
            group,
            capacity,
            list,
            result_type,
        );
    }
    let expanded_width = top
        .checked_mul(selection.blocks.map_or(1, |(_, width)| width))
        .and_then(|width| width.checked_add(selection.extra.map_or(0, |(_, width)| width)))
        .filter(|&n| n < i32::MAX as usize)
        .ok_or("TopKRows capacity exceeds INT32 after expanding blocks and extra cells")?;
    let capacity = if node.attr("capacity").is_some() {
        int_attr("capacity")?
    } else {
        expanded_width
    };
    if capacity < expanded_width {
        return Err(format!(
            "TopKRows capacity {capacity} must be at least {expanded_width}"
        ));
    }
    let count = int64_vector(graph, &[top as i64]);
    let sorted = graph.create_value(DataType::Int32, crate::static_shape(ps));
    let positions = graph.create_value(DataType::Int64, crate::static_shape(ps));
    let mut top_k = Node::new(
        NodeId(0),
        "TopK",
        vec![Some(*picks), Some(count)],
        vec![sorted, positions],
    );
    top_k.version = Some(11);
    top_k.attributes.insert("largest".into(), Attribute::Int(0));
    graph.insert_node(top_k);
    let (selected, width) = selected_cells(graph, sorted, ps, &selection, cells)?;
    let sentinel = i32_scalar(graph, -1);
    let end = i32_scalar(graph, cells as i32);
    let zero = glu_scalar(graph, 0.);
    let empty = expand(graph, zero, &[batch, heads, rows, capacity]);
    let predicate = emit_node(
        graph,
        "Less",
        13,
        vec![Some(empty), Some(zero)],
        DataType::Bool,
        [],
    );
    let empty = emit_node(
        graph,
        "Where",
        16,
        vec![Some(predicate), Some(sentinel), Some(sentinel)],
        DataType::Int32,
        [],
    );
    let scatter = |graph: &mut Graph, table, src, offset, width| {
        let src = bounded(graph, src, cells as i32);
        let live = emit_node(
            graph,
            "Less",
            13,
            vec![Some(src), Some(end)],
            DataType::Bool,
            [],
        );
        let src = emit_node(
            graph,
            "Where",
            16,
            vec![Some(live), Some(src), Some(sentinel)],
            DataType::Int32,
            [],
        );
        let mut index = inline_constant(
            graph,
            DataType::Int32,
            vec![1, 1, 1, width],
            (offset..offset + width)
                .flat_map(|i| (i as i32).to_le_bytes())
                .collect(),
        );
        // ScatterElements needs an index per row. Gather broadcasts the
        // positional i32 words through the three singleton row axes.
        for (axis, extent) in [batch, heads, rows].into_iter().enumerate() {
            if extent > 1 {
                let zeros = int64_vector(graph, &vec![0; extent]);
                index = gather(graph, index, zeros, axis as i64);
            }
        }
        emit_node(
            graph,
            "ScatterElements",
            18,
            vec![Some(table), Some(index), Some(src)],
            DataType::Int32,
            [("axis", Attribute::Int(3))],
        )
    };
    let values = scatter(graph, empty, selected, 0, width);
    let values = if let Some((extra, extra_width)) = selection.extra {
        scatter(graph, values, extra, width, extra_width)
    } else {
        values
    };
    if list {
        return Ok(finish(node, "Identity", 19, vec![Some(values)]));
    }
    let valid = emit_node(
        graph,
        "Less",
        13,
        vec![Some(sentinel), Some(values)],
        DataType::Bool,
        [],
    );
    let ninf = glu_scalar(graph, f32::NEG_INFINITY);
    if result_type == DataType::Float16 {
        let mask = emit_float_node(
            graph,
            "Where",
            16,
            vec![Some(valid), Some(zero), Some(ninf)],
        );
        let mut result = finish(node, "Cast", 19, vec![Some(mask)]);
        result
            .attributes
            .insert("to".into(), Attribute::Int(DataType::Float16 as i64));
        Ok(result)
    } else {
        Ok(finish(
            node,
            "Where",
            16,
            vec![Some(valid), Some(zero), Some(ninf)],
        ))
    }
}
