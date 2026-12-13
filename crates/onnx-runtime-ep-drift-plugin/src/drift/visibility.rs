//! Lower positive membership in a bounded set of signed indices.
use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};
use onnx_runtime_ir::{
    Attribute, DataType, Graph, Node, RUNTIME_DOMAIN, ValueId, WeightRef, as_static_shape,
};

use super::Result;
use super::builder::{Builder, Tensor, Value};

pub(super) const OP: &str = "DriftIndexVisibility";
const MAX_THREADGROUP_WIDTH: usize = 65_536;
const MAX_WIDTH: usize = 1_048_576;

pub(super) struct Fuse;

impl OptimizationPass for Fuse {
    fn name(&self) -> &str {
        OP
    }

    fn run(
        &self,
        graph: &mut Graph,
        _: &PassContext,
    ) -> onnx_runtime_ir::graph_rewrite::Result<()> {
        let replacements: Vec<_> = graph
            .nodes
            .values()
            .filter_map(|node| {
                let indices = recognize(graph, node)?;
                let mut replacement = node.clone();
                replacement.op_type = OP.into();
                replacement.domain = RUNTIME_DOMAIN.into();
                replacement.version = Some(1);
                replacement.inputs = vec![Some(indices)];
                Some(replacement)
            })
            .collect();
        if !replacements.is_empty() {
            graph
                .opset_imports
                .entry(RUNTIME_DOMAIN.into())
                .or_insert(1);
        }
        for node in replacements {
            graph.replace_node(node.id, node);
        }
        Ok(())
    }
}

fn recognize(graph: &Graph, terminal: &Node) -> Option<ValueId> {
    let [counts, zero] = binary(terminal, "Greater")?;
    let [Some(output)] = terminal.outputs.as_slice() else {
        return None;
    };
    let shape = as_static_shape(graph.value(*output).tensor_shape()?)?;
    let [1, rows, width @ 1..=MAX_WIDTH] = shape.as_slice() else {
        return None;
    };
    if *rows == 0 || graph.value(*output).dtype != DataType::Bool || !literal(graph, zero, 0) {
        return None;
    }
    let scatter = producer(graph, counts, "ScatterElements")?;
    if scatter.attributes.len() != 2
        || !matches!(
            scatter.attr("axis").and_then(Attribute::as_int),
            Some(-1 | 2)
        )
        || !matches!(scatter.attr("reduction"), Some(Attribute::String(mode)) if mode == b"add")
    {
        return None;
    }
    let [Some(empty), Some(safe), Some(updates)] = scatter.inputs.as_slice() else {
        return None;
    };
    let clamp = binary(producer(graph, *safe, "Min")?, "Min")?;
    let [indices, lower] = binary(producer(graph, clamp[0], "Max")?, "Max")?;
    if !literal(graph, lower, 0) || !literal(graph, clamp[1], i64::try_from(*width).ok()? - 1) {
        return None;
    }
    let cast = producer(graph, *updates, "Cast")?;
    let [Some(valid)] = cast.inputs.as_slice() else {
        return None;
    };
    if cast.attributes.len() != 1
        || cast.attr("to").and_then(Attribute::as_int) != Some(DataType::Int64 as i64)
    {
        return None;
    }
    let [at_least_zero, below_width] = binary(producer(graph, *valid, "And")?, "And")?;
    let [low_input, min] = binary(
        producer(graph, at_least_zero, "GreaterOrEqual")?,
        "GreaterOrEqual",
    )?;
    let [high_input, max] = binary(producer(graph, below_width, "Less")?, "Less")?;
    if low_input != indices
        || high_input != indices
        || !literal(graph, min, 0)
        || !literal(graph, max, i64::try_from(*width).ok()?)
    {
        return None;
    }
    let input_shape = as_static_shape(graph.value(indices).tensor_shape()?)?;
    let [1, input_rows, count @ 1..=MAX_WIDTH] = input_shape.as_slice() else {
        return None;
    };
    if input_rows != rows || *count > *width || graph.value(indices).dtype != DataType::Int64 {
        return None;
    }
    let zero_base = inline(graph, *empty).is_some_and(|empty| {
        empty.dims == shape
            && empty.dtype == DataType::Int64
            && empty.data.iter().all(|&byte| byte == 0)
    }) || producer(graph, *empty, "ConstantOfShape")
        .and_then(|node| super::graph::int64_fill_value(graph, node, &shape))
        == Some(0);
    zero_base.then_some(indices)
}

fn inline(graph: &Graph, id: ValueId) -> Option<&onnx_runtime_ir::TensorData> {
    if !graph.is_constant_initializer(id) {
        return None;
    }
    let WeightRef::Inline(tensor) = graph.initializers.get(&id)? else {
        return None;
    };
    (tensor.checked_expected_bytes() == Some(tensor.data.len())).then_some(tensor)
}

fn literal(graph: &Graph, id: ValueId, value: i64) -> bool {
    inline(graph, id).is_some_and(|tensor| {
        tensor.dtype == DataType::Int64
            && matches!(tensor.dims.as_slice(), [] | [1])
            && tensor.data.as_slice() == value.to_le_bytes()
    })
}

fn producer<'a>(graph: &'a Graph, id: ValueId, op: &str) -> Option<&'a Node> {
    let node = graph.node(graph.value(id).producer?);
    plain(node, op).then_some(node)
}

fn plain(node: &Node, op: &str) -> bool {
    node.is_default_domain()
        && node.op_type == op
        && node.overload.is_empty()
        && !node.has_runtime_artifact()
        && node.outputs.len() == 1
}

fn binary(node: &Node, op: &str) -> Option<[ValueId; 2]> {
    let [Some(a), Some(b)] = node.inputs.as_slice() else {
        return None;
    };
    (plain(node, op) && node.attributes.is_empty()).then_some([*a, *b])
}

pub(super) fn emit(builder: &mut Builder, indices: &Value, output: Tensor) -> Result<Value> {
    Ok(emit_mask(builder, indices, output, false)?.0)
}

pub(super) fn emit_mask(
    builder: &mut Builder,
    indices: &Value,
    output: Tensor,
    bound: bool,
) -> Result<(Value, Option<Value>)> {
    let [1, 1, rows, width] = output.shape() else {
        return Err(super::invalid(
            "index visibility requires a batch of mask rows",
        ));
    };
    let [1, 1, input_rows, words_per_row] = indices.shape() else {
        return Err(super::invalid(
            "index visibility requires paired INT64 rank rows",
        ));
    };
    let count = words_per_row / 2;
    if input_rows != rows
        || (bound && rows != 1)
        || !(1..=MAX_WIDTH as i32).contains(&width)
        || words_per_row % 2 != 0
        || count > width
    {
        return Err(super::invalid(
            "index visibility rank and mask geometry differ",
        ));
    }
    const THREADS: u32 = 128;
    let words = (width as u32).div_ceil(32);
    let bound_init = if bound {
        "threadgroup atomic_int last_block; int private_end = 0; if (local == 0) atomic_store_explicit(&last_block, 0, memory_order_relaxed);"
    } else {
        ""
    };
    let track = if bound {
        "private_end = max(private_end, rank / 4 + 1);"
    } else {
        ""
    };
    let reduce = if bound {
        "int end = simd_max(private_end); if (local % 32 == 0) atomic_fetch_max_explicit(&last_block, end, memory_order_relaxed);"
    } else {
        ""
    };
    let publish = if bound {
        "if (local == 0) args.limit.Write(int4(atomic_load_explicit(&last_block, memory_order_relaxed)), 0, 0, 0);"
    } else {
        ""
    };
    let mut outputs = vec![(c"output", output)];
    if bound {
        outputs.push((c"limit", Tensor::new([1; 4], super::builder::Scalar::I32)?));
    }
    let shader = if (width as usize) <= MAX_THREADGROUP_WIDTH {
        format!(
            r#"
MAIN_FUNCTION($0) {{
  threadgroup atomic_uint visible[{words}];
  int local = ucl::GetLocalId<0>();
  int row = ucl::GetGlobalId<1>();
  {bound_init}
  for (int word = local; word < {words}; word += {THREADS}) {{
    atomic_store_explicit(&visible[word], 0u, memory_order_relaxed);
  }}
  ucl::SyncThreads<WorkGroup, Local>();
  for (int slice = local; slice < args.indices.Slices(); slice += {THREADS}) {{
    int4 ranks = args.indices.Read(row, 0, slice);
    for (int lane = 0; lane < 4; lane += 2) {{
      int rank = ranks[lane];
      if (slice * 2 + lane / 2 < {count} && ranks[lane + 1] == 0 &&
          rank >= 0 && rank < {width}) {{
        {track}
        atomic_fetch_or_explicit(&visible[rank / 32], 1u << (rank % 32), memory_order_relaxed);
      }}
    }}
  }}
  {reduce}
  ucl::SyncThreads<WorkGroup, Local>();
  {publish}
  for (int slice = local; slice < args.output.Slices(); slice += {THREADS}) {{
    uint word = atomic_load_explicit(&visible[slice / 8], memory_order_relaxed);
    int4 mask = args.output::zero_value;
    for (int lane = 0; lane < 4; ++lane) {{
      if (slice * 4 + lane < {width}) mask[lane] = (word >> (slice % 8 * 4 + lane)) & 1u;
    }}
    args.output.Write(mask, row, 0, slice);
  }}
}}
"#
        )
    } else {
        // Large widths (64K..1M) exceed Metal's 32 KiB threadgroup memory limit
        // for a workgroup bitmap. Clear the row directly in device memory, sync
        // at device scope, then mark the <= count active positions idempotently.
        format!(
            r#"
MAIN_FUNCTION($0) {{
  int local = ucl::GetLocalId<0>();
  int row = ucl::GetGlobalId<1>();
  {bound_init}
  device int4* out_v4 = reinterpret_cast<device int4*>(args.output.GetHandle());
  for (int slice = local; slice < args.output.Slices(); slice += {THREADS}) {{
    out_v4[args.output.GetAddress(row, 0, slice)] = int4(0);
  }}
  threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
  device atomic_int* out_i32 = reinterpret_cast<device atomic_int*>(args.output.GetHandle());
  for (int slice = local; slice < args.indices.Slices(); slice += {THREADS}) {{
    int4 ranks = args.indices.Read(row, 0, slice);
    for (int lane = 0; lane < 4; lane += 2) {{
      int rank = ranks[lane];
      if (slice * 2 + lane / 2 < {count} && ranks[lane + 1] == 0 &&
          rank >= 0 && rank < {width}) {{
        {track}
        int addr = args.output.GetAddress(row, 0, rank / 4) * 4 + (rank & 3);
        atomic_store_explicit(&out_i32[addr], 1, memory_order_relaxed);
      }}
    }}
  }}
  {reduce}
  ucl::SyncThreads<WorkGroup, Local>();
  {publish}
}}
"#
        )
    };
    // SAFETY: one workgroup owns a row. Signed INT64 indices outside the
    // output width are skipped before indexing the workgroup bitmap.
    let mut values = unsafe {
        builder.shader(
            &shader,
            &[(c"indices", indices)],
            &outputs,
            Some([THREADS, rows as u32, 1]),
            Some([THREADS, 1, 1]),
        )
    }?;
    let limit = if bound { values.pop() } else { None };
    Ok((values.remove(0), limit))
}
