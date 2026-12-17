use super::{AttentionExtras, emit_node, int64_vector, lower_flash_attn_ext_rows};
use crate::{Attribute, DataType, Graph, Node, ValueId, static_shape};

fn shape<const N: usize>(graph: &Graph, id: ValueId, label: &str) -> Result<[usize; N], String> {
    let dims = graph.value(id).tensor_shape()
        .and_then(|s| s.iter().map(|d| d.as_static()).collect::<Option<Vec<_>>>())
        .and_then(|s| <[usize; N]>::try_from(s).ok())
        .filter(|s| s.iter().all(|&d| d > 0 && d < i32::MAX as usize))
        .ok_or_else(|| format!("declare grouped FlashAttnExt {label} with {N} positive static dimensions below INT32_MAX"))?;
    Ok(dims)
}

fn reshape(graph: &mut Graph, value: ValueId, dims: &[usize]) -> Result<ValueId, String> {
    let target: Vec<_> = dims
        .iter()
        .map(|&n| i64::try_from(n).map_err(|_| "grouped attention dimension exceeds INT64"))
        .collect::<Result<_, _>>()?;
    let target = int64_vector(graph, &target);
    let result = emit_node(
        graph,
        "Reshape",
        14,
        vec![Some(value), Some(target)],
        graph.value(value).dtype(),
        [],
    );
    graph
        .value_mut(result)
        .set_shape(static_shape(dims.iter().copied()));
    graph.mark_value_shape_known(result);
    Ok(result)
}

fn swap_middle(graph: &mut Graph, value: ValueId) -> ValueId {
    emit_node(
        graph,
        "Transpose",
        13,
        vec![Some(value)],
        graph.value(value).dtype(),
        [("perm", Attribute::Ints(vec![0, 2, 1, 3]))],
    )
}

fn expand_group_axis(
    graph: &mut Graph,
    value: ValueId,
    axis: i64,
    indices: impl IntoIterator<Item = i64>,
) -> ValueId {
    let indices = int64_vector(graph, &indices.into_iter().collect::<Vec<_>>());
    emit_node(
        graph,
        "Gather",
        13,
        vec![Some(value), Some(indices)],
        graph.value(value).dtype(),
        [("axis", Attribute::Int(axis))],
    )
}

struct Groups {
    batch: usize,
    groups: usize,
    size: usize,
    slices: usize,
    padded: usize,
}

impl Groups {
    fn fold(
        &self,
        graph: &mut Graph,
        tensor: ValueId,
        heads: usize,
        channels: usize,
    ) -> Result<ValueId, String> {
        let packed = self
            .size
            .checked_mul(channels)
            .ok_or("grouped attention row width overflows")?;
        let x = reshape(graph, tensor, &[self.batch, heads, self.groups, packed])?;
        let x = swap_middle(graph, x);
        reshape(graph, x, &[self.slices, heads, self.size, channels])
    }

    fn unfold(
        &self,
        graph: &mut Graph,
        tensor: ValueId,
        heads: usize,
        channels: usize,
    ) -> Result<ValueId, String> {
        let packed = self
            .size
            .checked_mul(channels)
            .ok_or("grouped attention output row width overflows")?;
        let x = reshape(graph, tensor, &[self.batch, self.groups, heads, packed])?;
        let x = swap_middle(graph, x);
        reshape(graph, x, &[self.batch, heads, self.padded, channels])
    }
}

pub(super) fn lower(graph: &mut Graph, node: &Node) -> Result<Node, String> {
    let [
        Some(q),
        Some(k),
        Some(v),
        Some(mask),
        Some(rows),
        extras @ ..,
    ] = node.inputs.as_slice()
    else {
        return Err(
            "provide grouped FlashAttnExt Q, shared K and V, padded mask, and group row indices"
                .into(),
        );
    };
    let [Some(y)] = node.outputs.as_slice() else {
        return Err("provide grouped FlashAttnExt output".into());
    };
    let group = node
        .attr("group_size")
        .and_then(Attribute::as_int)
        .and_then(|s| usize::try_from(s).ok())
        .filter(|&s| s > 0)
        .ok_or("set grouped FlashAttnExt group_size to a positive integer")?;
    let [batch, heads, tokens, depth] = shape(graph, *q, "Q")?;
    let [rows_batch, rows_heads, groups, slots] = shape(graph, *rows, "indices [B,1,G,S]")?;
    if rows_batch != batch || rows_heads != 1 || groups != tokens.div_ceil(group) {
        return Err("grouped FlashAttnExt indices must be [B,1,ceil(T/group_size),S]".into());
    }
    let slices = batch
        .checked_mul(groups)
        .filter(|&n| n < i32::MAX as usize)
        .ok_or("grouped FlashAttnExt batch times group count exceeds INT32")?;
    let padded = groups
        .checked_mul(group)
        .filter(|&n| n < i32::MAX as usize)
        .ok_or("grouped FlashAttnExt padded query count exceeds INT32")?;
    let geometry = Groups {
        batch,
        groups,
        size: group,
        slices,
        padded,
    };
    let [mask_batch, mask_heads, mask_tokens, mask_slots] = shape(graph, *mask, "mask")?;
    if !matches!(mask_batch, 1) && mask_batch != batch
        || !matches!(mask_heads, 1) && mask_heads != heads
        || mask_tokens != padded
        || mask_slots != slots
    {
        return Err("grouped FlashAttnExt mask must be [B or 1,H or 1,G*group_size,S]".into());
    }
    let [vk_batch, value_heads, rows_k, value_depth] = shape(graph, *v, "V")?;
    let [key_batch, key_heads, keys, key_depth] = shape(graph, *k, "K")?;
    if vk_batch != 1
        || key_batch != 1
        || keys != rows_k
        || key_heads != value_heads
        || !heads.is_multiple_of(key_heads)
        || depth != key_depth
    {
        return Err("grouped FlashAttnExt requires matching shared K/V cache rows and heads, with Q depth matching K".into());
    }
    let expected = [batch, heads, tokens, value_depth];
    if graph.value(*y).dtype() != DataType::Undefined
        && graph.value(*y).dtype() != DataType::Float32
    {
        return Err("grouped FlashAttnExt output must be FLOAT".into());
    }
    if graph.value(*y).tensor_shape().is_some_and(|s| {
        s.len() != 4
            || s.iter()
                .zip(expected)
                .any(|(dim, n)| dim.as_static().is_some_and(|m| m != n))
    }) {
        return Err(format!(
            "declare grouped FlashAttnExt output as {expected:?}"
        ));
    }
    if graph.value(*q).dtype() != DataType::Float32 {
        return Err("grouped FlashAttnExt Q must be FLOAT".into());
    }
    if !matches!(
        graph.value(*rows).dtype(),
        DataType::Int32 | DataType::Int64
    ) {
        return Err("grouped FlashAttnExt indices must be INT32 or INT64".into());
    }
    let extras = AttentionExtras::parse(extras)?;
    let mut mask = match graph.value(*mask).dtype() {
        DataType::Float32 => *mask,
        DataType::Float16 => emit_node(
            graph,
            "Cast",
            19,
            vec![Some(*mask)],
            DataType::Float32,
            [("to", Attribute::Int(DataType::Float32 as i64))],
        ),
        _ => return Err("grouped FlashAttnExt mask must be FLOAT or FLOAT16".into()),
    };
    if mask_batch == 1 && batch > 1 {
        mask = expand_group_axis(graph, mask, 0, std::iter::repeat_n(0, batch));
    }
    let mask = geometry.fold(graph, mask, mask_heads, slots)?;
    let q = if padded > tokens {
        // Added queries are discarded. Their K/V visibility comes from
        // the caller's padded mask and never changes the original rows.
        expand_group_axis(graph, *q, 2, (0..padded).map(|n| n.min(tokens - 1) as i64))
    } else {
        *q
    };
    let q = geometry.fold(graph, q, heads, depth)?;
    let indices = reshape(graph, *rows, &[slices, slots])?;
    let value = graph.create_value(
        DataType::Float32,
        static_shape([slices, heads, group, value_depth]),
    );
    let mut attention = node.clone();
    attention.inputs = vec![Some(q), Some(*k), Some(*v), Some(mask), Some(indices)];
    attention.outputs = vec![Some(value)];
    attention.attributes.remove("group_size");
    attention.name.clear();
    if let Some((table, bins)) = extras.bias {
        let [tb, th, tt, width] = shape(graph, table, "bias table")?;
        let bin_shape = shape(graph, bins, "bias indices")?;
        if [tb, th, tt] != [batch, heads, padded] || bin_shape != [batch, padded, slots] {
            return Err(
                "grouped bias table and indices must cover the padded query geometry".into(),
            );
        }
        attention
            .inputs
            .push(Some(geometry.fold(graph, table, heads, width)?));
        attention
            .inputs
            .push(Some(reshape(graph, bins, &[slices, group, slots])?));
    }
    if let Some(sinks) = extras.sinks {
        attention.inputs.push(Some(sinks));
    }
    let attention = lower_flash_attn_ext_rows(graph, &attention)?;
    graph.insert_node(attention);
    let result = geometry.unfold(graph, value, heads, value_depth)?;
    let mut lowered = if padded == tokens {
        Node::new(node.id, "Identity", vec![Some(result)], vec![*y])
    } else {
        let start = int64_vector(graph, &[0]);
        let end = int64_vector(graph, &[tokens as i64]);
        let axis = int64_vector(graph, &[2]);
        Node::new(
            node.id,
            "Slice",
            vec![Some(result), Some(start), Some(end), Some(axis)],
            vec![*y],
        )
    };
    lowered.name.clone_from(&node.name);
    lowered.version = Some(13);
    Ok(lowered)
}
