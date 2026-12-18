use super::{
    Selection, bounded, emit_float_node, emit_node, expand, filter_picks, finish, gather,
    glu_scalar, i32_scalar, inline_constant, int64_vector, reshape,
};
use crate::{Attribute, DataType, Graph, Node, NodeId, ValueId};

fn compare(graph: &mut Graph, op: &str, a: ValueId, b: ValueId) -> ValueId {
    emit_node(graph, op, 13, vec![Some(a), Some(b)], DataType::Bool, [])
}

fn choose(graph: &mut Graph, dtype: DataType, cond: ValueId, yes: ValueId, no: ValueId) -> ValueId {
    emit_node(
        graph,
        "Where",
        16,
        vec![Some(cond), Some(yes), Some(no)],
        dtype,
        [],
    )
}

fn range(graph: &mut Graph, shape: Vec<usize>, values: impl IntoIterator<Item = i32>) -> ValueId {
    inline_constant(
        graph,
        DataType::Int32,
        shape,
        values.into_iter().flat_map(i32::to_le_bytes).collect(),
    )
}

fn gather_elements(graph: &mut Graph, input: ValueId, indices: ValueId) -> ValueId {
    emit_node(
        graph,
        "GatherElements",
        13,
        vec![Some(input), Some(indices)],
        graph.value(input).dtype(),
        [("axis", Attribute::Int(3))],
    )
}

fn scatter(
    graph: &mut Graph,
    input: ValueId,
    indices: ValueId,
    updates: ValueId,
    reduce_max: bool,
) -> ValueId {
    let reduction = if reduce_max {
        b"max".to_vec()
    } else {
        b"none".to_vec()
    };
    emit_node(
        graph,
        "ScatterElements",
        18,
        vec![Some(input), Some(indices), Some(updates)],
        graph.value(input).dtype(),
        [
            ("axis", Attribute::Int(3)),
            ("reduction", Attribute::String(reduction)),
        ],
    )
}

fn concat(graph: &mut Graph, a: ValueId, b: ValueId) -> ValueId {
    emit_node(
        graph,
        "Concat",
        13,
        vec![Some(a), Some(b)],
        DataType::Float32,
        [("axis", Attribute::Int(3))],
    )
}

fn top_k(graph: &mut Graph, keys: ValueId, shape: [usize; 4]) -> [ValueId; 2] {
    let count = int64_vector(graph, &[shape[3] as i64]);
    let values = graph.create_value(DataType::Int32, crate::static_shape(shape));
    let positions = graph.create_value(DataType::Int64, crate::static_shape(shape));
    let mut node = Node::new(
        NodeId(0),
        "TopK",
        vec![Some(keys), Some(count)],
        vec![values, positions],
    );
    node.version = Some(11);
    node.attributes.insert("largest".into(), Attribute::Int(0));
    graph.insert_node(node);
    [values, positions]
}

fn broadcast_words(graph: &mut Graph, mut value: ValueId, rows: [usize; 3]) -> ValueId {
    for (axis, extent) in rows.into_iter().enumerate() {
        if extent != 1 {
            let indices = int64_vector(graph, &vec![0; extent]);
            value = gather(graph, value, indices, axis as i64);
        }
    }
    value
}

fn write_slots(
    graph: &mut Graph,
    target: ValueId,
    src: ValueId,
    rows: [usize; 3],
    offset: usize,
    width: usize,
) -> ValueId {
    let positions = range(
        graph,
        vec![1, 1, 1, width],
        (offset..offset + width).map(|index| index as i32),
    );
    let positions = broadcast_words(graph, positions, rows);
    scatter(graph, target, positions, src, false)
}

fn fill_int(graph: &mut Graph, rows: [usize; 3], width: usize, value: i32) -> ValueId {
    let row = range(
        graph,
        vec![1, 1, 1, width],
        std::iter::repeat_n(value, width),
    );
    broadcast_words(graph, row, rows)
}

fn valid_cells(graph: &mut Graph, values: ValueId, cells: usize, minus_one: ValueId) -> ValueId {
    let values = bounded(graph, values, cells as i32);
    let end = i32_scalar(graph, cells as i32);
    let live = compare(graph, "Less", values, end);
    choose(graph, DataType::Int32, live, values, minus_one)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn lower(
    graph: &mut Graph,
    node: &Node,
    picks: ValueId,
    shape: [usize; 4],
    selection: &Selection,
    cells: usize,
    group: usize,
    capacity: Option<usize>,
    list: bool,
    result_type: DataType,
) -> Result<Node, String> {
    let [batch, heads, rows, top] = shape;
    let groups = rows.div_ceil(group);
    let padded_rows = groups * group;
    let u = selection.candidates;
    let keep = u.min(group * top);
    let block_width = selection.blocks.map_or(1, |(_, n)| n);
    let extras = selection.extra.map_or(0, |(_, n)| n);
    let picked_width = keep
        .checked_mul(block_width)
        .ok_or("grouped TopKRows block extent overflows")?;
    let extra_width = group
        .checked_mul(extras)
        .ok_or("grouped TopKRows extra extent overflows")?;
    let natural = picked_width
        .checked_add(extra_width)
        .ok_or("grouped TopKRows capacity overflows")?;
    let capacity = capacity.unwrap_or(natural);
    if capacity < natural || capacity >= i32::MAX as usize || padded_rows >= i32::MAX as usize {
        return Err(format!(
            "grouped TopKRows capacity must be at least {natural}, with capacity and padded rows below INT32_MAX"
        ));
    }
    let group_shape = [batch, heads, groups];
    let zero = glu_scalar(graph, 0.);
    let one = glu_scalar(graph, 1.);
    let minus_one = i32_scalar(graph, -1);
    let candidate_end = i32_scalar(graph, u as i32);
    let index_zero = i32_scalar(graph, 0);

    // Keep per-row membership for later visibility. The extra candidate
    // index U absorbs invalid picks with zero updates.
    let picks = filter_picks(graph, picks, selection);
    let valid = compare(graph, "Less", picks, candidate_end);
    let updates = choose(graph, DataType::Float32, valid, one, zero);
    let init = expand(graph, zero, &[batch, heads, rows, u + 1]);
    let membership = scatter(graph, init, picks, updates, true);
    let row_flags = inline_constant(
        graph,
        DataType::Float32,
        vec![1, 1, padded_rows, 1],
        (0..padded_rows)
            .flat_map(|r| (if r < rows { 1.0f32 } else { 0. }).to_le_bytes())
            .collect(),
    );
    let row_live = compare(graph, "Less", zero, row_flags);
    let padded = int64_vector(
        graph,
        &(0..padded_rows)
            .map(|r| r.min(rows - 1) as i64)
            .collect::<Vec<_>>(),
    );
    let membership = gather(graph, membership, padded, 2);
    let membership = choose(graph, DataType::Float32, row_live, membership, zero);
    let bh = batch
        .checked_mul(heads)
        .and_then(|n| i64::try_from(n).ok())
        .ok_or("grouped TopKRows batch-head extent overflows")?;
    let grouped = reshape(
        graph,
        membership,
        &[bh, groups as i64, group as i64, (u + 1) as i64],
        DataType::Float32,
    );
    let axis = int64_vector(graph, &[2]);
    let union = emit_node(
        graph,
        "ReduceMax",
        18,
        vec![Some(grouped), Some(axis)],
        DataType::Float32,
        [("keepdims", Attribute::Int(0))],
    );
    let union = reshape(
        graph,
        union,
        &[batch as i64, heads as i64, groups as i64, (u + 1) as i64],
        DataType::Float32,
    );
    let candidates = range(graph, vec![1, 1, 1, u + 1], (0..=u).map(|i| i as i32));
    let live = compare(graph, "Less", zero, union);
    let keys = choose(graph, DataType::Int32, live, candidates, candidate_end);
    let [candidate, _] = top_k(graph, keys, [batch, heads, groups, keep]);
    let picked = if let Some((table, _)) = selection.blocks {
        let flat = reshape(graph, candidate, &[-1], DataType::Int32);
        let live = compare(graph, "Less", flat, candidate_end);
        let safe = choose(graph, DataType::Int32, live, flat, index_zero);
        let decoded = gather(graph, table, safe, 0);
        reshape(
            graph,
            decoded,
            &[
                batch as i64,
                heads as i64,
                groups as i64,
                picked_width as i64,
            ],
            DataType::Int32,
        )
    } else {
        candidate
    };
    let candidate = if block_width == 1 {
        candidate
    } else {
        let labels = int64_vector(
            graph,
            &(0..picked_width)
                .map(|p| (p / block_width) as i64)
                .collect::<Vec<_>>(),
        );
        gather(graph, candidate, labels, 3)
    };
    let alive = compare(graph, "Less", candidate, candidate_end);
    let picked = valid_cells(graph, picked, cells, minus_one);
    let picked = choose(graph, DataType::Int32, alive, picked, minus_one);
    let mut values = fill_int(graph, group_shape, capacity, -1);
    values = write_slots(graph, values, picked, group_shape, 0, picked_width);
    let mut order = choose(graph, DataType::Float32, alive, one, zero);
    if let Some((extra, _)) = selection.extra {
        let extra = gather(graph, extra, padded, 2);
        let extra = choose(graph, DataType::Int32, row_live, extra, minus_one);
        let extra = reshape(
            graph,
            extra,
            &[
                batch as i64,
                heads as i64,
                groups as i64,
                extra_width as i64,
            ],
            DataType::Int32,
        );
        let extra = valid_cells(graph, extra, cells, minus_one);
        values = write_slots(graph, values, extra, group_shape, picked_width, extra_width);
        let marked = expand(graph, one, &[batch, heads, groups, extra_width]);
        order = concat(graph, order, marked);
    }
    if capacity > natural {
        let padding = expand(graph, zero, &[batch, heads, groups, capacity - natural]);
        order = concat(graph, order, padding);
    }
    // The live blocks and the extras retain their relative positions.
    // Sorting moves unused candidate slots behind the extras.
    let positions = range(
        graph,
        vec![1, 1, 1, capacity],
        (0..capacity).map(|p| p as i32),
    );
    let order = compare(graph, "Less", zero, order);
    let dead = i32_scalar(graph, i32::MAX);
    let keys = choose(graph, DataType::Int32, order, positions, dead);
    let [_, indices] = top_k(graph, keys, [batch, heads, groups, capacity]);
    let values = gather_elements(graph, values, indices);
    if list {
        return Ok(finish(node, "Identity", 19, vec![Some(values)]));
    }

    let mut labels = fill_int(graph, group_shape, capacity, u as i32);
    labels = write_slots(graph, labels, candidate, group_shape, 0, picked_width);
    let labels = gather_elements(graph, labels, indices);
    let group_rows = int64_vector(
        graph,
        &(0..padded_rows)
            .map(|r| (r / group) as i64)
            .collect::<Vec<_>>(),
    );
    let labels = gather(graph, labels, group_rows, 2);
    let hit = gather_elements(graph, membership, labels);
    let owners = range(
        graph,
        vec![capacity],
        (0..capacity).map(|slot| {
            if slot >= picked_width && slot < natural {
                ((slot - picked_width) / extras) as i32
            } else {
                -1
            }
        }),
    );
    let owners = gather(graph, owners, indices, 0);
    let owners = gather(graph, owners, group_rows, 2);
    let row_ids = range(
        graph,
        vec![1, 1, padded_rows, 1],
        (0..padded_rows).map(|r| (r % group) as i32),
    );
    let own = compare(graph, "Equal", owners, row_ids);
    let visible = choose(graph, DataType::Float32, own, one, hit);
    let values = gather(graph, values, group_rows, 2);
    let cell_valid = compare(graph, "Less", minus_one, values);
    let visible = choose(graph, DataType::Float32, cell_valid, visible, zero);
    let live = compare(graph, "Less", zero, visible);
    let ninf = glu_scalar(graph, f32::NEG_INFINITY);
    if result_type == DataType::Float16 {
        let mask = emit_float_node(graph, "Where", 16, vec![Some(live), Some(zero), Some(ninf)]);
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
            vec![Some(live), Some(zero), Some(ninf)],
        ))
    }
}
