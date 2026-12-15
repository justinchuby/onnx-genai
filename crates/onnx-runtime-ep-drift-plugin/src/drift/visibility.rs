//! Lower positive membership in a bounded set of signed indices.
use std::sync::LazyLock;

use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};
use onnx_runtime_ir::pattern::{Match, MatchSession, Pattern};
use onnx_runtime_ir::{Attribute, DataType, Graph, Node, ValueId, WeightRef, as_static_shape};
use onnx_runtime_optimizer::recognition::{capture_node, capture_value};

use super::builder::{Builder, Tensor, Value};
use super::rewrite::{compile_pattern, drift_node, no_artifacts_or_overload, structural_options};
use super::{DRIFT_DOMAIN, Result};

pub(super) const OP: &str = "IndexVisibility";
pub(super) const MAX_COMPACT_COUNT: usize = 4096;
const MAX_THREADGROUP_WIDTH: usize = 65_536;
const MAX_WIDTH: usize = 1_048_576;

static INDEX_VISIBILITY: LazyLock<Pattern> = LazyLock::new(|| {
    compile_pattern(
        "(empty, indices, lower, upper, min_v, max_v, zero) => {
            clamped_lo = Max(indices, lower)
            safe = Min(clamped_lo, upper)
            at_least_zero = GreaterOrEqual(indices, min_v)
            below_width = Less(indices, max_v)
            valid = And(at_least_zero, below_width)
            updates = Cast(valid)
            counts = ScatterElements(empty, safe, updates)
            out = Greater(counts, zero)
            return out
        }",
    )
});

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
        let session = MatchSession::new(graph)?;
        let mut replacements = Vec::new();
        for matched in session.find_matches(&INDEX_VISIBILITY, structural_options())? {
            if let Some(replacement) = recognize(graph, &matched) {
                replacements.push(replacement);
            }
        }
        if !replacements.is_empty() {
            graph.opset_imports.entry(DRIFT_DOMAIN.into()).or_insert(1);
        }
        for node in replacements {
            graph.replace_node(node.id, node);
        }
        Ok(())
    }
}

fn recognize(graph: &Graph, matched: &Match<'_>) -> Option<Node> {
    if !no_artifacts_or_overload(graph, matched) {
        return None;
    }
    let out_node = graph.node(capture_node(matched, "out").ok()?);
    let scatter = graph.node(capture_node(matched, "counts").ok()?);
    let cast = graph.node(capture_node(matched, "updates").ok()?);
    for name in [
        "out",
        "clamped_lo",
        "safe",
        "at_least_zero",
        "below_width",
        "valid",
    ] {
        if !graph
            .node(capture_node(matched, name).ok()?)
            .attributes
            .is_empty()
        {
            return None;
        }
    }
    let output = capture_value(matched, "out").ok()?;
    let shape = as_static_shape(graph.value(output).tensor_shape()?)?;
    let [1, rows, width @ 1..=MAX_WIDTH] = shape.as_slice() else {
        return None;
    };
    let width_i64 = i64::try_from(*width).ok()?;
    let empty = capture_value(matched, "empty").ok()?;
    let indices = capture_value(matched, "indices").ok()?;
    let lower = capture_value(matched, "lower").ok()?;
    let upper = capture_value(matched, "upper").ok()?;
    let min_v = capture_value(matched, "min_v").ok()?;
    let max_v = capture_value(matched, "max_v").ok()?;
    let zero = capture_value(matched, "zero").ok()?;
    if *rows == 0
        || graph.value(output).dtype() != DataType::Bool
        || !literal(graph, zero, 0)
        || scatter.attributes.len() != 2
        || !matches!(
            scatter.attr("axis").and_then(Attribute::as_int),
            Some(-1 | 2)
        )
        || !matches!(scatter.attr("reduction"), Some(Attribute::String(mode)) if mode == b"add")
        || !literal(graph, lower, 0)
        || !literal(graph, upper, width_i64 - 1)
        || cast.attributes.len() != 1
        || cast.attr("to").and_then(Attribute::as_int) != Some(DataType::Int64 as i64)
        || !literal(graph, min_v, 0)
        || !literal(graph, max_v, width_i64)
    {
        return None;
    }
    let input_shape = as_static_shape(graph.value(indices).tensor_shape()?)?;
    let [1, input_rows, count @ 1..=MAX_WIDTH] = input_shape.as_slice() else {
        return None;
    };
    if input_rows != rows || *count > *width || graph.value(indices).dtype() != DataType::Int64 {
        return None;
    }
    let zero_base = inline(graph, empty).is_some_and(|empty| {
        empty.dims == shape
            && empty.dtype == DataType::Int64
            && empty.data.iter().all(|&byte| byte == 0)
    }) || graph
        .value(empty)
        .producer()
        .map(|id| graph.node(id))
        .filter(|node| {
            node.is_default_domain()
                && node.op_type == "ConstantOfShape"
                && node.overload.is_empty()
                && !node.has_runtime_artifact()
        })
        .and_then(|node| super::graph::int64_fill_value(graph, node, &shape))
        == Some(0);
    if !zero_base {
        return None;
    }
    let mut replacement = drift_node(out_node.id, OP, vec![Some(indices)], vec![output]);
    replacement.name.clone_from(&out_node.name);
    Some(replacement)
}

fn inline(graph: &Graph, id: ValueId) -> Option<&onnx_runtime_ir::TensorData> {
    if !graph.is_constant_initializer(id) {
        return None;
    }
    let WeightRef::Inline(tensor) = graph.initializers().get(&id)? else {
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

/// Filter, sort ascending, and deduplicate `[1, 1, rows, 2 * count]` signed
/// INT64 physical KV indices into compact `unique_keys: [1, 1, rows, aligned]`
/// and per-row `counts: [1, 1, rows, 4]` without materializing an O(rows * ctx)
/// boolean visibility mask.
pub(super) fn emit_compact_indices(
    builder: &mut Builder,
    indices: &Value,
    width: usize,
) -> Result<(Value, Value)> {
    use super::builder::Scalar;

    let [1, 1, rows, words_per_row] = indices.shape() else {
        return Err(super::invalid(
            "compact index visibility requires paired INT64 rank rows",
        ));
    };
    let count = (words_per_row / 2) as usize;
    if rows <= 0
        || words_per_row % 2 != 0
        || !(1..=MAX_COMPACT_COUNT).contains(&count)
        || !(1..=MAX_WIDTH).contains(&width)
    {
        return Err(super::invalid(
            "compact index visibility geometry exceeds bounds",
        ));
    }
    const THREADS: u32 = 128;
    let slot_w = count.next_power_of_two().max(64);
    let out_width = count.div_ceil(4) * 4;
    let shader = format!(
        r#"
MAIN_FUNCTION($0) {{
  threadgroup int buf[{slot_w}];
  threadgroup uint sg_tot[4];
  int local = ucl::GetLocalId<0>();
  int sg = local >> 5;
  int lane = local & 31;
  int row = ucl::GetGlobalId<1>();

  // Pass 1: count valid indices owned by this thread.
  int in_chunk = ({count} + {THREADS} - 1) / {THREADS};
  int i0 = local * in_chunk;
  int i1 = min({count}, i0 + in_chunk);
  uint my_valid = 0u;
  for (int i = i0; i < i1; ++i) {{
    int4 pair = args.indices.Read(row, 0, i >> 1);
    int lo = (i & 1) == 0 ? pair.x : pair.z;
    int hi = (i & 1) == 0 ? pair.y : pair.w;
    if (hi == 0 && lo >= 0 && lo < {width}) ++my_valid;
  }}
  uint sg_inc = simd_prefix_inclusive_sum(my_valid);
  uint sg_exc = sg_inc - my_valid;
  if (lane == 31) sg_tot[sg] = sg_inc;
  ucl::SyncThreads<WorkGroup, Local>();
  uint sg_off = 0u;
  for (int g = 0; g < sg; ++g) sg_off += sg_tot[g];
  uint my_base = sg_off + sg_exc;
  uint total_valid = sg_tot[0] + sg_tot[1] + sg_tot[2] + sg_tot[3];
  if (total_valid == 0u) {{
    if (local == 0) args.counts.Write(int4(0), row, 0, 0);
    return;
  }}

  // Pass 2: compact valid indices into buf[0..total_valid].
  uint dst = my_base;
  for (int i = i0; i < i1; ++i) {{
    int4 pair = args.indices.Read(row, 0, i >> 1);
    int lo = (i & 1) == 0 ? pair.x : pair.z;
    int hi = (i & 1) == 0 ? pair.y : pair.w;
    if (hi == 0 && lo >= 0 && lo < {width}) {{
      buf[dst++] = lo;
    }}
  }}
  uint sort_n = 2u;
  while (sort_n < total_valid) sort_n <<= 1;
  for (uint i = total_valid + uint(local); i < sort_n; i += {THREADS}u) {{
    buf[i] = 0x7fffffff;
  }}
  ucl::SyncThreads<WorkGroup, Local>();

  // In-SRAM ascending bitonic sort over [0..sort_n).
  int sn = int(sort_n);
  for (int w = 2; w <= sn; w <<= 1) {{
    for (int stride = w >> 1; stride > 0; stride >>= 1) {{
      for (int pair = local; pair < (sn >> 1); pair += {THREADS}) {{
        int left = pair + (pair / stride) * stride;
        int right = left + stride;
        int a = buf[left];
        int b = buf[right];
        bool asc = (left & w) == 0;
        if ((a > b) == asc) {{
          buf[left] = b;
          buf[right] = a;
        }}
      }}
      ucl::SyncThreads<WorkGroup, Local>();
    }}
  }}

  // Pass 3: deduplicate sorted valid keys into device unique_keys[row, 0..n_q].
  int tv = int(total_valid);
  int u_chunk = (tv + {THREADS} - 1) / {THREADS};
  int c0 = local * u_chunk;
  int c1 = min(tv, c0 + u_chunk);
  uint u_cnt = 0u;
  for (int i = c0; i < c1; ++i) {{
    if (i == 0 || buf[i] != buf[i - 1]) ++u_cnt;
  }}
  uint u_inc = simd_prefix_inclusive_sum(u_cnt);
  uint u_exc = u_inc - u_cnt;
  if (lane == 31) sg_tot[sg] = u_inc;
  ucl::SyncThreads<WorkGroup, Local>();
  uint u_off = 0u;
  for (int g = 0; g < sg; ++g) u_off += sg_tot[g];
  uint u_base = u_off + u_exc;
  uint total_unique = sg_tot[0] + sg_tot[1] + sg_tot[2] + sg_tot[3];

  device int* out_i32 = reinterpret_cast<device int*>(args.unique_keys.GetHandle());
  uint u_dst = u_base;
  for (int i = c0; i < c1; ++i) {{
    if (i == 0 || buf[i] != buf[i - 1]) {{
      int idx = int(u_dst++);
      int addr = args.unique_keys.GetAddress(row, 0, idx >> 2) * 4 + (idx & 3);
      out_i32[addr] = buf[i];
    }}
  }}
  if (local == 0) {{
    args.counts.Write(int4(int(total_unique), 0, 0, 0), row, 0, 0);
  }}
}}
"#
    );
    let unique_desc = Tensor::new([1, 1, rows, out_width as i32], Scalar::I32)?;
    let counts_desc = Tensor::new([1, 1, rows, 4], Scalar::I32)?;
    // SAFETY: one 128-thread workgroup owns each row; `buf` holds `slot_w`
    // ints (`<= 16 KiB`), and every output index `u_dst` is strictly disjoint.
    let mut outputs = unsafe {
        builder.shader(
            &shader,
            &[(c"indices", indices)],
            &[(c"unique_keys", unique_desc), (c"counts", counts_desc)],
            Some([THREADS, rows as u32, 1]),
            Some([THREADS, 1, 1]),
        )
    }?;
    let counts = outputs.pop().expect("compact visibility counts");
    let unique_keys = outputs.remove(0);
    Ok((unique_keys, counts))
}
