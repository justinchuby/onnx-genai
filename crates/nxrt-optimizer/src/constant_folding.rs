//! Constant folding: replace a node whose inputs are *all* constant
//! (initializers) with a precomputed initializer (see `docs/architecture/ORT2.md` §18.1).
//!
//! ## Boundary (deliberately conservative)
//!
//! Fully general constant folding needs a kernel executor — the optimizer has
//! none — so this pass folds only what the IR can compute *directly and
//! exactly*, reusing the lessons of the loader's "const-fold-lite"
//! (`crates/nxrt-loader/src/shape_inference.rs`):
//!
//! * **`Constant`** nodes are materialized into initializers (always safe).
//! * **`Shape`** on a fully-static input becomes an `int64` initializer.
//! * **Integer `Add`/`Sub`/`Mul`**, integer comparisons, and
//!   **`Where`** evaluate small `int32`/`int64` tensors with multidirectional
//!   broadcasting where the schema supports it. Arithmetic uses checked operations.
//! * **Integer `ReduceMin`/`ReduceMax`** fold nonempty constant tensors over all axes.
//! * **`ConstantOfShape`** fills a bounded shape with exact bytes from a single
//!   integer or FP32 value.
//! * **`Concat`** of constant tensors along a static axis (used to assemble a
//!   `Reshape` shape from a literal prefix plus a folded `Shape` suffix).
//! * **`Gather`**, **`Unsqueeze`**, and **`Range`** on small constant integer
//!   tensors evaluate shape vectors, preserving signed indices, output-axis
//!   semantics, and checked arithmetic.
//! * **Integer `Expand`/`Slice`** and boolean `And` and **boolean-to-FP32/INT64 `Cast`** evaluate
//!   bounded index and mask operands. **FP32 `Trilu`** retains the selected
//!   triangular payload and writes positive zero outside it.
//! * **`ScatterND`** with verified full row-major overwrite reduces to
//!   its updates tensor.
//! * **`Reshape`/`Transpose`** of a constant tensor are pure data relayouts —
//!   no arithmetic, no precision loss, output size never exceeds input size —
//!   so they are folded **regardless of tensor size** (see
//!   [`MAX_WEIGHT_FOLD_ELEMS`]). Model builders emit these around quantized
//!   MoE expert weights to reorder HF's `gate_up_proj` layout into the
//!   interleaved layout `QMoE`'s CPU/CUDA kernels require (e.g. mobius's
//!   `_interleave_gate_up_rows`), relying on the runtime to fold them into a
//!   literal initializer at load time — exactly what stock ORT's own
//!   constant-folding does. Without this, downstream weight-placement
//!   analysis (which requires `QMoE`'s expert-weight inputs to be literal
//!   initializers) fails on a semantically-valid graph.
//!
//! Small shape computations are bounded to [`MAX_FOLD_ELEMS`] elements.
//! `Reshape`/`Transpose` use the much larger
//! [`MAX_WEIGHT_FOLD_ELEMS`] instead, since folding them is just a bounded
//! memcpy/permute with no combinatorial cost. Dispatch is purely on op type —
//! no model-specific names. The invariant is: **never produce a wrong
//! constant.** When in doubt, do not fold.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap, HashSet};

use nxrt_ir::{
    Attribute, DataType, Dim, Graph, NodeId, TensorData, ValueId, WeightRef, as_static_shape,
    broadcast_shapes, checked_numel, read_vec_le, static_shape,
};

use nxrt_ir::graph_rewrite::Result;
use nxrt_ir::graph_rewrite::{OptimizationPass, PassContext};

/// Upper bound on the number of elements this pass will materialize for
/// `Shape`/`Add`/`Sub`/`Mul`/`Concat`. Keeps folding limited to
/// shape-computation-sized tensors.
const MAX_FOLD_ELEMS: usize = 1024;

/// Bound coordinate comparisons across scatter proofs without materializing Concat.
const MAX_SCATTER_COLUMN_CHECKS: usize = 512 * 1024;
/// Cap rank to bound per-element coordinate work in dense folds.
const MAX_DENSE_FOLD_RANK: usize = 16;
/// At most 4 MiB from folds larger than `MAX_FOLD_ELEMS`; the widest supported
/// element takes eight bytes. Shared-storage views do not materialize new bytes.
const DENSE_FOLD_PASS_ELEMS: usize = 512 * 1024;

/// Upper bound on the number of elements `Reshape`/`Transpose` will
/// materialize. These ops never grow data (output size == input size) and
/// perform no arithmetic, so they are safe to fold at weight scale; this is
/// only a sanity ceiling against a corrupt/adversarial shape, not a
/// performance-motivated limit like [`MAX_FOLD_ELEMS`].
///
/// Correctness-wise this bound is deliberately generous. It has no *load-time
/// cost* budget attached: `"basic"` optimization (this pass plus dead-node
/// elimination) now runs unconditionally on the production native-decode load
/// path (`nxrt-engine::native_decode::{load,proposer}`), so a real
/// (non-tiny) model with a long `Reshape`/`Transpose` weight-relayout chain
/// over large expert tensors folds every time that model loads, not just
/// once. That is a legitimate follow-up (a byte/time budget, or scoping the
/// unconditional `"basic"` opt-in more narrowly) tracked separately — it does
/// not change the folds' correctness, which this pass still guarantees.
const MAX_WEIGHT_FOLD_ELEMS: usize = 1 << 30;

/// Folds constant-input nodes into initializers (bounded, integer/shape only).
#[derive(Clone, Copy, Debug, Default)]
pub struct ConstantFolding;

impl OptimizationPass for ConstantFolding {
    fn name(&self) -> &str {
        "ConstantFolding"
    }

    fn run(&self, graph: &mut Graph, _ctx: &PassContext) -> Result<()> {
        let candidates: Vec<NodeId> = graph
            .nodes()
            .iter()
            .filter_map(|(nid, node)| is_candidate(node).then_some(nid))
            .collect();
        let mut unresolved = HashMap::with_capacity(candidates.len());
        let mut dependents: HashMap<ValueId, Vec<NodeId>> =
            HashMap::with_capacity(candidates.len());
        // Match ascending fixpoint passes: higher IDs made ready during a wave
        // join it, while lower/equal IDs wait for the next wave.
        let mut current_wave = BinaryHeap::new();
        let mut next_wave = BinaryHeap::new();

        for nid in candidates {
            let node = graph.node(nid);
            let Some(inputs) = unresolved_inputs(graph, node) else {
                continue;
            };
            let count = inputs.len();
            unresolved.insert(nid, count);
            if count == 0 {
                current_wave.push(Reverse(nid.0));
            } else {
                for input in inputs {
                    dependents.entry(input).or_default().push(nid);
                }
            }
        }

        let mut dense_elements_left = DENSE_FOLD_PASS_ELEMS;
        while !current_wave.is_empty() {
            while let Some(Reverse(raw_nid)) = current_wave.pop() {
                let nid = NodeId(raw_nid);
                if unresolved.remove(&nid).is_none() || !graph.nodes().contains(nid) {
                    continue;
                }
                let node = graph.node(nid);
                let Some(out) = node.outputs()[0] else {
                    continue;
                };
                // Leave unused outputs for DCE without spending fold budget on them.
                if !graph
                    .try_value(out)
                    .is_some_and(|value| value.is_graph_output() || graph.has_uses(out))
                {
                    continue;
                }
                let Some(tensor) = fold_node(graph, node, &mut dense_elements_left) else {
                    continue;
                };

                graph.remove_node(nid);
                // The output survives because it is needed; retype it to the
                // folded tensor and back it with an inline initializer.
                if graph.try_value(out).is_none() {
                    continue;
                }
                let dims = tensor.dims.clone();
                let dtype = tensor.dtype;
                let mut v = graph.value_mut(out);
                v.set_dtype(dtype);
                v.set_shape(static_shape(dims));
                graph.set_initializer(out, WeightRef::Inline(tensor.into()));

                for consumer in dependents.remove(&out).unwrap_or_default() {
                    let Some(count) = unresolved.get_mut(&consumer) else {
                        continue;
                    };
                    *count -= 1;
                    if *count == 0 {
                        let wave = if consumer.0 > nid.0 {
                            &mut current_wave
                        } else {
                            &mut next_wave
                        };
                        wave.push(Reverse(consumer.0));
                    }
                }
            }
            std::mem::swap(&mut current_wave, &mut next_wave);
        }
        fold_scatter_overwrites(graph);
        Ok(())
    }
}

fn is_candidate(node: &nxrt_ir::Node) -> bool {
    matches!(node.domain(), "" | "ai.onnx")
        && node.outputs().len() == 1
        && matches!(
            node.op_type.as_str(),
            "Constant"
                | "Shape"
                | "Identity"
                | "Div"
                | "Min"
                | "Max"
                | "Squeeze"
                | "Add"
                | "Sub"
                | "Mul"
                | "Concat"
                | "Reshape"
                | "Transpose"
                | "Gather"
                | "Unsqueeze"
                | "Range"
                | "ReduceMin"
                | "ReduceMax"
                | "Equal"
                | "Greater"
                | "GreaterOrEqual"
                | "Less"
                | "And"
                | "CumSum"
                | "GatherElements"
                | "ScatterElements"
                | "Where"
                | "ConstantOfShape"
                | "Expand"
                | "Slice"
                | "Cast"
                | "Trilu"
        )
}

fn unresolved_inputs(graph: &Graph, node: &nxrt_ir::Node) -> Option<Vec<ValueId>> {
    match node.op_type.as_str() {
        "Constant" => Some(Vec::new()),
        "Shape" => {
            let [Some(input)] = node.inputs() else {
                return None;
            };
            if static_shape_window(graph, node).is_some() {
                Some(vec![])
            } else {
                Some(vec![*input])
            }
        }
        "Add" | "Sub" | "Mul" | "Div" | "Min" | "Max" | "Equal" | "Greater" | "GreaterOrEqual"
        | "Less" | "And" => {
            if node.inputs().len() != 2 {
                return None;
            }
            let inputs = [node.inputs()[0]?, node.inputs()[1]?];
            Some(
                inputs
                    .into_iter()
                    .filter(|&input| inline_const(graph, input).is_none())
                    .collect(),
            )
        }
        "Concat" | "Gather" | "Unsqueeze" | "Squeeze" | "Range" | "Where" | "ConstantOfShape"
        | "Expand" | "Cast" | "CumSum" | "GatherElements" | "ScatterElements" => {
            if node.inputs().is_empty() {
                return None;
            }
            let inputs: Vec<ValueId> = node.inputs().iter().copied().collect::<Option<_>>()?;
            Some(
                inputs
                    .into_iter()
                    .filter(|&input| inline_const(graph, input).is_none())
                    .collect(),
            )
        }
        "Slice" | "Trilu" | "Identity" | "ReduceMin" | "ReduceMax" => Some(
            node.input_values()
                .filter(|&input| inline_const(graph, input).is_none())
                .collect(),
        ),
        "Reshape" => {
            if node.attr("allowzero").and_then(Attribute::as_int) == Some(1) {
                return None; // rare `allowzero=1` semantics: bail conservatively
            }
            let data = node.inputs().first().copied().flatten()?;
            let shape = node.inputs().get(1).copied().flatten()?;
            Some(
                [data, shape]
                    .into_iter()
                    .filter(|&input| inline_const(graph, input).is_none())
                    .collect(),
            )
        }
        "Transpose" => {
            let data = node.inputs().first().copied().flatten()?;
            Some(
                [data]
                    .into_iter()
                    .filter(|&input| inline_const(graph, input).is_none())
                    .collect(),
            )
        }
        _ => None,
    }
}

fn fold_node(
    graph: &Graph,
    node: &nxrt_ir::Node,
    dense_elements_left: &mut usize,
) -> Option<TensorData> {
    let mut fold_dense = |fold: fn(&Graph, &nxrt_ir::Node, usize) -> Option<TensorData>| {
        let limit = (*dense_elements_left).max(MAX_FOLD_ELEMS);
        let tensor = fold(graph, node, limit)?;
        let elements = tensor.data.len() / tensor.dtype.byte_size();
        if elements > MAX_FOLD_ELEMS {
            *dense_elements_left -= elements;
        }
        Some(tensor)
    };
    match node.op_type.as_str() {
        "Constant" => eval_constant(node),
        "Shape" => fold_shape(graph, node),
        "Identity" => {
            let [Some(input)] = node.inputs() else {
                return None;
            };
            if graph.effective_opset(node)? < 1 || !node.attributes.is_empty() {
                return None;
            }
            let tensor = inline_const(graph, *input)?;
            bounded_int_numel(tensor)?;
            Some(tensor.clone())
        }
        "Add" | "Sub" | "Mul" | "Div" | "Min" | "Max" | "Equal" => {
            fold_binary_int(graph, node, MAX_FOLD_ELEMS)
        }
        "Greater" | "GreaterOrEqual" | "Less" => fold_dense(fold_binary_int),
        "And" => fold_dense(fold_and),
        "CumSum" => fold_dense(fold_cumsum),
        "GatherElements" | "ScatterElements" => fold_dense(fold_indexed_elements),
        "Where" => fold_where(graph, node),
        "ConstantOfShape" => fold_dense(fold_constant_of_shape),
        "Expand" => fold_dense(fold_expand),
        "Slice" => fold_slice(graph, node),
        "Cast" => fold_dense(fold_bool_cast),
        "Trilu" => fold_dense(fold_trilu),
        "Concat" => fold_concat(graph, node),
        "Reshape" => fold_reshape(graph, node),
        "Transpose" => fold_transpose(graph, node),
        "Gather" => fold_gather(graph, node),
        "Unsqueeze" => fold_unsqueeze(graph, node, DENSE_FOLD_PASS_ELEMS),
        "Squeeze" => fold_squeeze(graph, node),
        "Range" => fold_range(graph, node),
        "ReduceMin" | "ReduceMax" => fold_full_integer_extremum(graph, node),
        _ => None,
    }
}

/// Perform the proof after the constant worklist has materialized index cones.
fn fold_scatter_overwrites(graph: &mut Graph) {
    let candidates: Vec<_> = graph
        .nodes()
        .iter()
        .filter_map(|(id, node)| {
            (node.op_type == "ScatterND"
                && matches!(node.domain(), "" | "ai.onnx")
                && node.overload.is_empty()
                && !node.has_runtime_artifact())
            .then_some(id)
        })
        .collect();
    if candidates.is_empty() {
        return;
    }
    let captures: HashSet<_> = graph
        .captured_inputs_by_node()
        .into_values()
        .flatten()
        .collect();
    let mut column_budget = MAX_SCATTER_COLUMN_CHECKS;
    for id in candidates {
        let node = graph.node(id);
        let Some((output, updates)) = full_scatter_overwrite(graph, node, &mut column_budget)
        else {
            continue;
        };
        if graph.value(output).is_graph_output() || captures.contains(&output) {
            // Keep public or lexically captured value names and their metadata.
            let mut identity =
                nxrt_ir::Node::new(id, "Identity", vec![Some(updates)], vec![output]);
            identity.name.clone_from(&node.name);
            identity.domain().clone_from(&node.domain());
            identity.version = node.version;
            identity.doc_string.clone_from(&node.doc_string);
            graph.replace_node(id, identity);
        } else {
            graph.replace_all_uses(output, updates);
            graph.remove_node(id);
        }
    }
}

fn full_scatter_overwrite(
    graph: &Graph,
    node: &nxrt_ir::Node,
    column_budget: &mut usize,
) -> Option<(ValueId, ValueId)> {
    let opset = graph.effective_opset(node)?;
    if opset < 11 {
        return None;
    }
    if !node.attributes.is_empty()
        && (opset < 16
            || node.attributes.len() != 1
            || node.attr("reduction").and_then(Attribute::as_str) != Some("none"))
    {
        return None;
    }
    let [Some(data), Some(indices), Some(updates)] = node.inputs() else {
        return None;
    };
    let [Some(output)] = node.outputs() else {
        return None;
    };
    let (data, updates_value, output_value) = (
        graph.try_value(*data)?,
        graph.try_value(*updates)?,
        graph.try_value(*output)?,
    );
    if data.dtype().byte_size() == 0
        || data.dtype() != updates_value.dtype()
        || data.dtype() != output_value.dtype()
        || updates_value.layout != output_value.layout
        || data.tensor_shape()? != updates_value.tensor_shape()?
        || data.tensor_shape()? != output_value.tensor_shape()?
    {
        return None;
    }
    let shape = as_static_shape(data.tensor_shape()?)?;
    let rank = shape.len();
    let indices_value = graph.try_value(*indices)?;
    if rank == 0 || indices_value.dtype() != DataType::Int64 || indices_value.is_graph_input() {
        return None;
    }
    let indices_shape = as_static_shape(indices_value.tensor_shape()?)?;
    let [index_grid @ .., index_depth] = indices_shape.as_slice() else {
        return None;
    };
    if *index_depth != rank || index_grid != shape {
        return None;
    }
    if let Some(indices) = inline_const(graph, *indices) {
        if indices.dtype != DataType::Int64 || indices.dims != indices_shape {
            return None;
        }
        let values = read_bounded_int(indices)?;
        for (mut row, actual) in values.chunks_exact(rank).enumerate() {
            for (&extent, &coordinate) in shape.iter().rev().zip(actual.iter().rev()) {
                if coordinate != (row % extent) as i64 {
                    return None;
                }
                row /= extent;
            }
        }
    } else {
        prove_scatter_concat_columns(graph, indices_value.producer()?, &shape, column_budget)?;
    }
    Some((*output, *updates))
}

/// Each singleton column supplies one axis of every coordinate. Test those
/// columns directly so a wide index tuple cannot force Concat materialization.
fn prove_scatter_concat_columns(
    graph: &Graph,
    concat: NodeId,
    shape: &[usize],
    budget: &mut usize,
) -> Option<()> {
    let rank = shape.len();
    if rank == 0 {
        return None;
    }
    let rows = bounded_dense_numel(shape, *budget / rank)?;
    let concat = graph.try_node(concat)?;
    if concat.op_type != "Concat"
        || !matches!(concat.domain(), "" | "ai.onnx")
        || !concat.overload.is_empty()
        || concat.has_runtime_artifact()
        || graph.effective_opset(concat)? < 4
        || concat.attributes.len() != 1
        || normalize_axis(concat.attr("axis")?.as_int()?, rank + 1)? != rank
        || concat.inputs().len() != rank
        || concat.inputs().iter().any(Option::is_none)
        || concat.outputs().len() != 1
    {
        return None;
    }

    // Charge attempted proofs too. For an empty grid, each input still needs
    // its metadata and initializer checked.
    *budget = budget.checked_sub(rows.max(1).checked_mul(rank)?)?;
    let column_shape: Vec<_> = shape.iter().copied().chain([1]).collect();
    for (axis, input) in concat.input_values().enumerate() {
        let value = graph.try_value(input)?;
        let column = inline_const(graph, input)?;
        if value.dtype() != DataType::Int64
            || as_static_shape(value.tensor_shape()?)? != column_shape
            || column.dtype != DataType::Int64
            || column.dims != column_shape
        {
            return None;
        }
        bounded_dense_int_numel(column, rows)?;
        if rows != 0 {
            let stride = checked_numel(&shape[axis + 1..])?;
            let extent = shape[axis];
            for (row, bytes) in column.data.chunks_exact(8).enumerate() {
                let actual = i64::from_le_bytes(bytes.try_into().ok()?);
                let expected = i64::try_from((row / stride) % extent).ok()?;
                if actual != expected {
                    return None;
                }
            }
        }
    }
    Some(())
}

/// The inline constant tensor backing `value`, if any (external weights, which
/// are large, are never folded).
fn inline_const(graph: &Graph, value: ValueId) -> Option<&TensorData> {
    if !graph.is_constant_initializer(value) {
        return None;
    }
    match graph.initializers().get(&value)? {
        WeightRef::Inline(t) => Some(t),
        WeightRef::External { .. } | WeightRef::Unresolved { .. } => None,
    }
}

/// Materialize a `Constant` node's value into a concrete [`TensorData`].
fn eval_constant(node: &nxrt_ir::Node) -> Option<TensorData> {
    if let Some(Attribute::Tensor(t)) = node.attr("value") {
        return Some(t.clone());
    }
    if let Some(ints) = node.attr("value_ints").and_then(Attribute::as_ints) {
        let mut data = Vec::with_capacity(ints.len() * 8);
        for &i in ints {
            data.extend_from_slice(&i.to_le_bytes());
        }
        return Some(TensorData::from_raw(
            DataType::Int64,
            vec![ints.len()],
            data,
        ));
    }
    if let Some(i) = node.attr("value_int").and_then(Attribute::as_int) {
        return Some(TensorData::from_raw(
            DataType::Int64,
            Vec::new(),
            i.to_le_bytes().to_vec(),
        ));
    }
    None
}

/// Only the dimensions selected by Shape's slice need to be concrete.
fn static_shape_window<'g>(graph: &'g Graph, node: &nxrt_ir::Node) -> Option<&'g [Dim]> {
    if !node.overload.is_empty() || node.has_runtime_artifact() {
        return None;
    }
    let [Some(input)] = node.inputs() else {
        return None;
    };
    let shape = graph.try_value(*input)?.tensor_shape()?;
    let rank = i64::try_from(shape.len()).ok()?;
    let opset = graph.effective_opset(node)?;
    let (mut start, mut end) = (0, rank);
    for (name, value) in &node.attributes {
        let value = value.as_int()?;
        match name.as_str() {
            "start" if opset >= 15 => start = value,
            "end" if opset >= 15 => end = value,
            _ => return None,
        }
    }
    let clamp = |index: i64| (if index < 0 { index + rank } else { index }).clamp(0, rank) as usize;
    let start = clamp(start);
    let dims = &shape[start..clamp(end).max(start)];
    (dims.len() <= MAX_FOLD_ELEMS
        && dims
            .iter()
            .all(|d| d.as_static().is_some_and(|n| i64::try_from(n).is_ok())))
    .then_some(dims)
}

fn fold_shape(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    let dims = static_shape_window(graph, node)?;
    let mut data = Vec::with_capacity(dims.len() * 8);
    for dim in dims {
        data.extend_from_slice(&i64::try_from(dim.as_static()?).ok()?.to_le_bytes());
    }
    Some(TensorData::from_raw(
        DataType::Int64,
        vec![dims.len()],
        data,
    ))
}

/// Convert a row-major index into an operand index after valid broadcasting.
/// Nonempty operands and the result have already passed the small tensor bound.
fn broadcast_offset(shape: &[usize], output: &[usize], mut index: usize) -> usize {
    let mut offset = 0;
    let mut stride = 1;
    for (&dim, &out_dim) in shape.iter().rev().zip(output.iter().rev()) {
        if dim != 1 {
            offset += (index % out_dim) * stride;
        }
        stride *= dim;
        index /= out_dim;
    }
    offset
}

type IntegerBinary = fn(i64, i64) -> Option<i64>;

/// Fold checked integer arithmetic and comparisons in a bounded shape cone.
fn fold_binary_int(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    let [Some(a), Some(b)] = node.inputs() else {
        return None;
    };
    let (a, b) = (inline_const(graph, *a)?, inline_const(graph, *b)?);
    if a.dtype != b.dtype {
        return None;
    }
    let opset = graph.effective_opset(node);
    if a.dims != b.dims && (opset? < 7 || !node.attributes.is_empty()) {
        return None;
    }
    let (dtype, evaluate): (DataType, IntegerBinary) = match node.op_type.as_str() {
        "Add" => (a.dtype, i64::checked_add),
        "Sub" => (a.dtype, i64::checked_sub),
        "Mul" => (a.dtype, i64::checked_mul),
        "Div" if opset? >= 7 && node.attributes.is_empty() => (a.dtype, i64::checked_div),
        "Min" if opset? >= 12 && node.attributes.is_empty() => (a.dtype, |a, b| Some(a.min(b))),
        "Max" if opset? >= 12 && node.attributes.is_empty() => (a.dtype, |a, b| Some(a.max(b))),
        "Equal" if opset.is_some() && node.attributes.is_empty() => {
            (DataType::Bool, |lhs, rhs| Some(i64::from(lhs == rhs)))
        }
        "Greater" if opset? >= 9 && node.attributes.is_empty() => {
            (DataType::Bool, |lhs, rhs| Some(i64::from(lhs > rhs)))
        }
        "GreaterOrEqual" if opset? >= 12 && node.attributes.is_empty() => {
            (DataType::Bool, |lhs, rhs| Some(i64::from(lhs >= rhs)))
        }
        "Less" if opset? >= 9 && node.attributes.is_empty() => {
            (DataType::Bool, |lhs, rhs| Some(i64::from(lhs < rhs)))
        }
        _ => return None,
    };
    let (left, right) = (read_bounded_int(a)?, read_bounded_int(b)?);
    let output = broadcast_shapes(&a.dims, &b.dims).ok()?;
    let count = bounded_dense_numel(&output, limit)?;
    let mut bytes = Vec::with_capacity(count * dtype.byte_size());
    for i in 0..count {
        let lhs = left[broadcast_offset(&a.dims, &output, i)];
        let rhs = right[broadcast_offset(&b.dims, &output, i)];
        let value = evaluate(lhs, rhs)?;
        match dtype {
            DataType::Int32 => bytes.extend_from_slice(&i32::try_from(value).ok()?.to_le_bytes()),
            DataType::Int64 => bytes.extend_from_slice(&value.to_le_bytes()),
            DataType::Bool => bytes.push(value as u8),
            _ => return None,
        }
    }
    Some(TensorData::from_raw(dtype, output, bytes))
}

/// Select integer values with a constant boolean condition and ONNX broadcast.
fn fold_where(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    if graph.effective_opset(node)? < 9 || !node.attributes.is_empty() {
        return None;
    }
    let [Some(condition), Some(left), Some(right)] = node.inputs() else {
        return None;
    };
    let condition = inline_const(graph, *condition)?;
    let left = inline_const(graph, *left)?;
    let right = inline_const(graph, *right)?;
    if condition.dtype != DataType::Bool || left.dtype != right.dtype {
        return None;
    }
    if bounded_numel(&condition.dims)? != condition.data.len()
        || condition.data.iter().any(|&value| value > 1)
    {
        return None;
    }
    bounded_int_numel(left)?;
    bounded_int_numel(right)?;
    let output = broadcast_shapes(&left.dims, &right.dims).ok()?;
    let output = broadcast_shapes(&condition.dims, &output).ok()?;
    let count = bounded_numel(&output)?;
    let width = left.dtype.byte_size();
    let mut bytes = Vec::with_capacity(count * width);
    for i in 0..count {
        let condition_index = broadcast_offset(&condition.dims, &output, i);
        let selected = if condition.data[condition_index] == 1 {
            left
        } else {
            right
        };
        let offset = broadcast_offset(&selected.dims, &output, i) * width;
        bytes.extend_from_slice(&selected.data[offset..offset + width]);
    }
    Some(TensorData::from_raw(left.dtype, output, bytes))
}

fn fold_expand(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    if graph.effective_opset(node)? < 8 || !node.attributes.is_empty() {
        return None;
    }
    let [Some(data), Some(shape)] = node.inputs() else {
        return None;
    };
    let data = inline_const(graph, *data)?;
    bounded_int_numel(data)?;
    let shape = inline_const(graph, *shape)?;
    if shape.dtype != DataType::Int64 || shape.dims.len() != 1 {
        return None;
    }
    let requested = read_bounded_int(shape)?
        .into_iter()
        .map(|dim| usize::try_from(dim).ok())
        .collect::<Option<Vec<_>>>()?;
    let output = broadcast_shapes(&data.dims, &requested).ok()?;
    let count = bounded_dense_numel(&output, limit)?;
    let width = data.dtype.byte_size();
    let mut bytes = Vec::with_capacity(count * width);
    for i in 0..count {
        let offset = broadcast_offset(&data.dims, &output, i) * width;
        bytes.extend_from_slice(&data.data[offset..offset + width]);
    }
    Some(TensorData::from_raw(data.dtype, output, bytes))
}

/// Fold a single-axis Slice on a bounded integer tensor.
fn fold_slice(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    if graph.effective_opset(node)? < 10 || !node.attributes.is_empty() {
        return None;
    }
    let [Some(data), Some(starts), Some(ends), rest @ ..] = node.inputs() else {
        return None;
    };
    if rest.len() > 2 {
        return None;
    }
    let data = inline_const(graph, *data)?;
    let count = bounded_int_numel(data)?;
    let starts = inline_const(graph, *starts)?;
    let index = |tensor: &TensorData| {
        if tensor.dtype != starts.dtype || tensor.dims != [1] {
            return None;
        }
        read_bounded_int(tensor)?.first().copied().map(i128::from)
    };
    let start = index(starts)?;
    let end = index(inline_const(graph, *ends)?)?;
    let optional = |slot: usize, default| match rest.get(slot).copied().flatten() {
        Some(id) => index(inline_const(graph, id)?),
        None => Some(default),
    };
    let raw_axis = i64::try_from(optional(0, 0)?).ok()?;
    let axis = nxrt_ir::squeeze::normalize_axes(&[raw_axis], data.dims.len()).ok()?[0];
    let step = optional(1, 1)?;
    if step == 0 {
        return None;
    }
    let size = data.dims[axis] as i128;
    let width = data.dtype.byte_size();
    let resolve = |value| if value < 0 { value + size } else { value };
    let (start, span) = if size == 0 {
        (0, 0)
    } else if step > 0 {
        let start = resolve(start).clamp(0, size);
        (start, resolve(end).clamp(0, size) - start)
    } else {
        let start = resolve(start).clamp(0, size - 1);
        (start, start - resolve(end).clamp(-1, size - 1))
    };
    let sliced = if span <= 0 {
        0
    } else {
        ((span - 1) / step.abs() + 1) as usize
    };
    let mut dims = data.dims.clone();
    dims[axis] = sliced;
    let mut bytes = Vec::new();
    if count != 0 && sliced != 0 {
        let outer = checked_numel(&data.dims[..axis])?;
        let inner_bytes = checked_numel(&data.dims[axis + 1..])?.checked_mul(width)?;
        let extent = data.dims[axis];
        bytes.reserve(outer * sliced * inner_bytes);
        for row in 0..outer {
            for index in 0..sliced {
                let source = (start + index as i128 * step) as usize;
                let offset = (row * extent + source) * inner_bytes;
                bytes.extend_from_slice(&data.data[offset..offset + inner_bytes]);
            }
        }
    }
    Some(TensorData::from_raw(data.dtype, dims, bytes))
}

fn bool_data(data: &TensorData, limit: usize) -> Option<&[u8]> {
    (data.dtype == DataType::Bool
        && bounded_dense_numel(&data.dims, limit)? == data.data.len()
        && data.data.iter().all(|&value| value <= 1))
    .then_some(&data.data)
}

fn fold_and(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    if graph.effective_opset(node)? < 7 || !node.attributes.is_empty() {
        return None;
    }
    let [Some(left), Some(right)] = node.inputs() else {
        return None;
    };
    let left = inline_const(graph, *left)?;
    let right = inline_const(graph, *right)?;
    let shape = broadcast_shapes(&left.dims, &right.dims).ok()?;
    let elements = bounded_dense_numel(&shape, limit)?;
    let a = bool_data(left, limit)?;
    let b = bool_data(right, limit)?;
    let bytes = (0..elements)
        .map(|i| {
            a[broadcast_offset(&left.dims, &shape, i)] & b[broadcast_offset(&right.dims, &shape, i)]
        })
        .collect();
    Some(TensorData::from_raw(DataType::Bool, shape, bytes))
}

fn fold_bool_cast(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    if graph.effective_opset(node)? < 6 || node.attributes.len() != 1 {
        return None;
    }
    let to = node.attr("to").and_then(Attribute::as_int)?;
    let [Some(data)] = node.inputs() else {
        return None;
    };
    let data = inline_const(graph, *data)?;
    let values = bool_data(data, limit)?;
    let (dtype, bytes) = match to {
        to if to == i64::from(DataType::Float32.to_onnx()) => (
            DataType::Float32,
            values
                .iter()
                .flat_map(|&value| f32::from(value).to_le_bytes())
                .collect(),
        ),
        to if to == i64::from(DataType::Int64.to_onnx()) => (
            DataType::Int64,
            values
                .iter()
                .flat_map(|&value| i64::from(value).to_le_bytes())
                .collect(),
        ),
        _ => return None,
    };
    Some(TensorData::from_raw(dtype, data.dims.clone(), bytes))
}

fn read_dense_int(tensor: &TensorData, limit: usize) -> Option<Vec<i64>> {
    bounded_dense_int_numel(tensor, limit)?;
    match tensor.dtype {
        DataType::Int32 => Some(read_i32(tensor)?.into_iter().map(i64::from).collect()),
        DataType::Int64 => read_i64(tensor),
        _ => None,
    }
}

fn encode_int(dtype: DataType, shape: Vec<usize>, values: Vec<i64>) -> Option<TensorData> {
    let mut bytes = Vec::with_capacity(values.len() * dtype.byte_size());
    for value in values {
        match dtype {
            DataType::Int32 => bytes.extend_from_slice(&i32::try_from(value).ok()?.to_le_bytes()),
            DataType::Int64 => bytes.extend_from_slice(&value.to_le_bytes()),
            _ => return None,
        }
    }
    Some(TensorData::from_raw(dtype, shape, bytes))
}

fn fold_cumsum(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    if graph.effective_opset(node)? < 11
        || !node.attributes.iter().all(|(name, value)| {
            matches!(name.as_str(), "exclusive" | "reverse")
                && matches!(value.as_int(), Some(0 | 1))
        })
    {
        return None;
    }
    let [Some(input), Some(axis)] = node.inputs() else {
        return None;
    };
    let input = inline_const(graph, *input)?;
    let axis = inline_const(graph, *axis)?;
    if !axis.dims.is_empty() {
        return None;
    }
    let axis = normalize_axis(*read_bounded_int(axis)?.first()?, input.dims.len())?;
    let mut values = read_dense_int(input, limit)?;
    if values.is_empty() {
        return encode_int(input.dtype, input.dims.clone(), values);
    }
    let axis_len = input.dims[axis];
    let stride: usize = input.dims[axis + 1..].iter().product();
    let exclusive = node.attr("exclusive").and_then(Attribute::as_int) == Some(1);
    let reverse = node.attr("reverse").and_then(Attribute::as_int) == Some(1);
    for block in values.chunks_exact_mut(axis_len * stride) {
        for lane in 0..stride {
            let mut sum = 0_i64;
            for i in 0..axis_len {
                let step = if reverse { axis_len - 1 - i } else { i };
                let element = &mut block[step * stride + lane];
                let next = sum.checked_add(*element)?;
                *element = if exclusive { sum } else { next };
                sum = next;
            }
        }
    }
    encode_int(input.dtype, input.dims.clone(), values)
}

fn fold_indexed_elements(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    let version = graph.effective_opset(node)?;
    let (data, indices, updates) = match (node.op_type.as_str(), node.inputs()) {
        ("GatherElements", [Some(data), Some(indices)])
            if version >= 11 && node.attributes.keys().all(|key| key == "axis") =>
        {
            (*data, *indices, None)
        }
        ("ScatterElements", [Some(data), Some(indices), Some(updates)])
            if version >= 16
                && node
                    .attributes
                    .keys()
                    .all(|key| matches!(key.as_str(), "axis" | "reduction"))
                && matches!(node.attr("reduction"), Some(Attribute::String(value)) if value == b"add") =>
        {
            (*data, *indices, Some(*updates))
        }
        _ => return None,
    };
    let data = inline_const(graph, data)?;
    let indices = inline_const(graph, indices)?;
    let rank = data.dims.len();
    let axis_attr = match node.attr("axis") {
        Some(value) => value.as_int()?,
        None => 0,
    };
    let axis = normalize_axis(axis_attr, rank)?;
    if indices.dims.len() != rank
        || indices.dims.iter().zip(&data.dims).enumerate().any(
            |(dimension, (&index_extent, &data_extent))| {
                dimension != axis && index_extent > data_extent
            },
        )
    {
        return None;
    }
    let mut values = read_dense_int(data, limit)?;
    let index_values = read_dense_int(indices, limit)?;
    let offsets = index_values
        .into_iter()
        .enumerate()
        .map(|(mut position, index)| {
            let selected = normalize_axis(index, data.dims[axis])?;
            let mut offset = 0;
            let mut stride = 1;
            for dimension in (0..rank).rev() {
                let extent = indices.dims[dimension];
                let coordinate = if dimension == axis {
                    selected
                } else {
                    position % extent
                };
                offset += coordinate * stride;
                stride *= data.dims[dimension];
                position /= extent;
            }
            Some(offset)
        });
    if let Some(updates) = updates {
        let updates = inline_const(graph, updates)?;
        if updates.dtype != data.dtype || updates.dims != indices.dims {
            return None;
        }
        for (offset, update) in offsets.zip(read_dense_int(updates, limit)?) {
            let value = values.get_mut(offset?)?;
            *value = value.checked_add(update)?;
            if data.dtype == DataType::Int32 {
                i32::try_from(*value).ok()?;
            }
        }
        encode_int(data.dtype, data.dims.clone(), values)
    } else {
        let output = offsets
            .map(|offset| values.get(offset?).copied())
            .collect::<Option<Vec<_>>>()?;
        encode_int(data.dtype, indices.dims.clone(), output)
    }
}

fn fold_trilu(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    if graph.effective_opset(node)? < 14 || node.attributes.keys().any(|name| name != "upper") {
        return None;
    }
    let upper = match node.attr("upper") {
        Some(value) => match value.as_int()? {
            0 => false,
            1 => true,
            _ => return None,
        },
        None => true,
    };
    let [Some(input), rest @ ..] = node.inputs() else {
        return None;
    };
    let k = match rest {
        [] | [None] => 0,
        [Some(k)] => {
            let k = inline_const(graph, *k)?;
            if !k.dims.is_empty() || k.dtype != DataType::Int64 {
                return None;
            }
            *read_bounded_int(k)?.first()?
        }
        _ => return None,
    };
    let data = inline_const(graph, *input)?;
    let [.., rows, columns] = data.dims.as_slice() else {
        return None;
    };
    let count = bounded_dense_numel(&data.dims, limit)?;
    let width = size_of::<f32>();
    if data.dtype != DataType::Float32 || data.data.len() != count * width {
        return None;
    }
    let mut bytes = Vec::with_capacity(data.data.len());
    for (index, payload) in data.data.chunks_exact(width).enumerate() {
        let row = (index / columns) % rows;
        let column = index % columns;
        let diagonal = column as i128 - row as i128;
        let retain = if upper {
            diagonal >= i128::from(k)
        } else {
            diagonal <= i128::from(k)
        };
        bytes.extend_from_slice(if retain {
            payload
        } else {
            &[0_u8; size_of::<f32>()]
        });
    }
    Some(TensorData::from_raw(data.dtype, data.dims.clone(), bytes))
}

/// Materialize a small constant shape using the exact scalar fill bytes.
fn fold_constant_of_shape(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    if graph.effective_opset(node)? < 9 || node.attributes.keys().any(|key| key != "value") {
        return None;
    }
    let [Some(shape)] = node.inputs() else {
        return None;
    };
    let shape = inline_const(graph, *shape)?;
    if shape.dtype != DataType::Int64 || shape.dims.len() != 1 {
        return None;
    }
    let dims = read_bounded_int(shape)?
        .into_iter()
        .map(|dim| usize::try_from(dim).ok())
        .collect::<Option<Vec<_>>>()?;
    let count = bounded_dense_numel(&dims, limit)?;
    let (dtype, fill) = match node.attr("value") {
        Some(Attribute::Tensor(value))
            if value.dims == [1]
                && matches!(
                    value.dtype,
                    DataType::Int32 | DataType::Int64 | DataType::Float32
                )
                && value.dtype.byte_size() == value.data.len() =>
        {
            (value.dtype, value.data.as_ref())
        }
        None => (DataType::Float32, &[0_u8; size_of::<f32>()][..]),
        _ => return None,
    };
    Some(TensorData::from_raw(dtype, dims, fill.repeat(count)))
}

/// Fold `Concat` of same-dtype constant tensors along a static axis.
///
/// Bounded to [`MAX_FOLD_ELEMS`] like the other shape-value folds above —
/// `Concat` here exists only to assemble a `Reshape` shape from a literal
/// prefix plus a folded `Shape` suffix, never to concatenate model weights.
fn fold_concat(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    let axis_attr = node.attr("axis").and_then(Attribute::as_int)?;
    let inputs: Vec<&TensorData> = node
        .inputs()
        .iter()
        .map(|slot| inline_const(graph, (*slot)?))
        .collect::<Option<_>>()?;
    let first = *inputs.first()?;
    if first.dtype == DataType::String || !first.strings.is_empty() {
        return None;
    }
    let elem_size = first.dtype.byte_size();
    if elem_size == 0 {
        return None; // sub-byte packed types unsupported here
    }
    let rank = first.dims.len();
    if rank == 0 {
        return None;
    }
    let axis = normalize_axis(axis_attr, rank)?;
    let mut axis_sum = 0usize;
    for t in &inputs {
        if t.dtype != first.dtype || t.dims.len() != rank {
            return None;
        }
        for (i, (&a, &b)) in t.dims.iter().zip(first.dims.iter()).enumerate() {
            if i != axis && a != b {
                return None;
            }
        }
        axis_sum = axis_sum.checked_add(t.dims[axis])?;
    }
    let mut out_dims = first.dims.clone();
    out_dims[axis] = axis_sum;
    let numel = checked_numel(&out_dims)?;
    if numel > MAX_FOLD_ELEMS {
        return None;
    }
    let outer: usize = out_dims[..axis].iter().product();
    let inner: usize = out_dims[axis + 1..].iter().product();
    let mut out_bytes = vec![0u8; numel.checked_mul(elem_size)?];
    let mut dst = 0usize;
    for o in 0..outer {
        for t in &inputs {
            let slab_len = t.dims[axis].checked_mul(inner)?.checked_mul(elem_size)?;
            let src_off = o.checked_mul(slab_len)?;
            let src = t.data.get(src_off..src_off + slab_len)?;
            out_bytes[dst..dst + slab_len].copy_from_slice(src);
            dst += slab_len;
        }
    }
    Some(TensorData::from_raw(first.dtype, out_dims, out_bytes))
}

fn normalize_axis(axis: i64, rank: usize) -> Option<usize> {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    (0..r).contains(&a).then_some(a as usize)
}

fn bounded_numel(shape: &[usize]) -> Option<usize> {
    bounded_dense_numel(shape, MAX_FOLD_ELEMS)
}

fn bounded_dense_numel(shape: &[usize], limit: usize) -> Option<usize> {
    if shape.len() > MAX_FOLD_ELEMS {
        return None;
    }
    let count = checked_numel(shape)?;
    (count <= limit && (count <= MAX_FOLD_ELEMS || shape.len() <= MAX_DENSE_FOLD_RANK))
        .then_some(count)
}

/// Bound work before reading bytes, including zero-element and scalar cases.
fn bounded_int_numel(tensor: &TensorData) -> Option<usize> {
    bounded_dense_int_numel(tensor, MAX_FOLD_ELEMS)
}

fn bounded_dense_int_numel(tensor: &TensorData, limit: usize) -> Option<usize> {
    if !matches!(tensor.dtype, DataType::Int32 | DataType::Int64) {
        return None;
    }
    let count = bounded_dense_numel(&tensor.dims, limit)?;
    (tensor.checked_expected_bytes()? == tensor.data.len()).then_some(count)
}

fn read_bounded_int(tensor: &TensorData) -> Option<Vec<i64>> {
    read_dense_int(tensor, MAX_FOLD_ELEMS)
}

/// Gather from an integer shape vector. With one data axis, the index shape
/// is also the output shape, including scalar or empty index tensors.
fn fold_gather(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    let opset = graph.effective_opset(node)?;
    let [Some(data), Some(indices)] = node.inputs() else {
        return None;
    };
    let data = inline_const(graph, *data)?;
    let indices = inline_const(graph, *indices)?;
    let [extent] = data.dims.as_slice() else {
        return None;
    };
    if node.attributes.keys().any(|name| name != "axis") {
        return None;
    }
    let axis = match node.attr("axis") {
        Some(axis) => axis.as_int()?,
        None => 0,
    };
    normalize_axis(axis, 1)?;
    bounded_int_numel(data)?;
    let indices_values = read_bounded_int(indices)?;
    let element_bytes = data.dtype.byte_size();
    let mut bytes = Vec::with_capacity(indices_values.len() * element_bytes);
    for index in indices_values {
        if opset < 11 && index < 0 {
            return None;
        }
        let offset = normalize_axis(index, *extent)? * element_bytes;
        bytes.extend_from_slice(&data.data[offset..offset + element_bytes]);
    }
    Some(TensorData::from_raw(
        data.dtype,
        indices.dims.clone(),
        bytes,
    ))
}

/// Insert dimensions using ONNX's output-rank axes and preserve the bytes.
fn fold_squeeze(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    if graph.effective_opset(node)? < 13 || !node.attributes.is_empty() {
        return None;
    }
    let [Some(data), Some(axes)] = node.inputs() else {
        return None;
    };
    let tensor = inline_const(graph, *data)?;
    bounded_int_numel(tensor)?;
    let axes = inline_const(graph, *axes)?;
    if axes.dtype != DataType::Int64 || axes.dims.len() != 1 {
        return None;
    }
    let axes =
        nxrt_ir::squeeze::normalize_axes(&read_bounded_int(axes)?, tensor.dims.len()).ok()?;
    if axes.iter().any(|&axis| tensor.dims[axis] != 1) {
        return None;
    }
    let mut result = tensor.clone();
    result.dims = tensor
        .dims
        .iter()
        .enumerate()
        .filter_map(|(axis, &extent)| (!axes.contains(&axis)).then_some(extent))
        .collect();
    Some(result)
}

fn fold_unsqueeze(graph: &Graph, node: &nxrt_ir::Node, limit: usize) -> Option<TensorData> {
    let opset = graph.effective_opset(node)?;
    let data = inline_const(graph, node.inputs().first().copied().flatten()?)?;
    let count = bounded_dense_int_numel(data, limit)?;
    let axes = match node.inputs() {
        [Some(_)] if opset < 13 && node.attributes.len() == 1 => {
            let axes = node.attr("axes")?.as_ints()?;
            if axes.len() > MAX_FOLD_ELEMS || (opset < 11 && axes.iter().any(|&axis| axis < 0)) {
                return None;
            }
            axes.to_vec()
        }
        [Some(_), Some(axes)] if opset >= 13 && node.attributes.is_empty() => {
            let axes = inline_const(graph, *axes)?;
            if axes.dtype != DataType::Int64 || axes.dims.len() != 1 {
                return None;
            }
            read_bounded_int(axes)?
        }
        _ => return None,
    };
    let rank = data.dims.len().checked_add(axes.len())?;
    if rank > MAX_FOLD_ELEMS || (count > MAX_FOLD_ELEMS && rank > MAX_DENSE_FOLD_RANK) {
        return None;
    }
    let axes = nxrt_ir::squeeze::normalize_axes(&axes, rank).ok()?;
    let mut remaining = data.dims.iter().copied();
    let dims = (0..rank)
        .map(|index| {
            if axes.contains(&index) {
                Some(1)
            } else {
                remaining.next()
            }
        })
        .collect::<Option<Vec<_>>>()?;
    let mut result = data.clone();
    result.name = None;
    result.dims = dims;
    Some(result)
}

/// Emit a bounded integer Range, computing lengths and values without signed
/// overflow at either boundary of the input dtype.
fn fold_full_integer_extremum(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    let version = graph.effective_opset(node)?;
    if version < 12
        || !matches!(node.inputs(), [Some(_)] | [Some(_), None])
        || !node
            .attributes
            .iter()
            .all(|(name, value)| match name.as_str() {
                "keepdims" => matches!(value.as_int(), Some(0 | 1)),
                "noop_with_empty_axes" => version >= 18 && value.as_int() == Some(0),
                _ => false,
            })
    {
        return None;
    }
    let input = inline_const(graph, node.inputs()[0]?)?;
    let values = read_bounded_int(input)?;
    let extremum = if node.op_type == "ReduceMin" {
        values.into_iter().min()?
    } else {
        values.into_iter().max()?
    };
    let dims = if node.attr("keepdims").and_then(Attribute::as_int) == Some(0) {
        Vec::new()
    } else {
        vec![1; input.dims.len()]
    };
    let bytes = match input.dtype {
        DataType::Int64 => extremum.to_le_bytes().to_vec(),
        DataType::Int32 => i32::try_from(extremum).ok()?.to_le_bytes().to_vec(),
        _ => return None,
    };
    Some(TensorData::from_raw(input.dtype, dims, bytes))
}

fn fold_range(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    if graph.effective_opset(node)? < 11 || !node.attributes.is_empty() {
        return None;
    }
    let [Some(start), Some(limit), Some(delta)] = node.inputs() else {
        return None;
    };
    let start = inline_const(graph, *start)?;
    let limit = inline_const(graph, *limit)?;
    let delta = inline_const(graph, *delta)?;
    let dtype = start.dtype;
    let scalar = |tensor: &TensorData| {
        if tensor.dtype != dtype || !tensor.dims.is_empty() {
            return None;
        }
        read_bounded_int(tensor)?.first().copied().map(i128::from)
    };
    let (start, limit, delta) = (scalar(start)?, scalar(limit)?, scalar(delta)?);
    if delta == 0 {
        return None;
    }
    let distance = (limit - start) * delta.signum();
    let count = if distance <= 0 {
        0
    } else {
        1 + (distance - 1) / delta.abs()
    };
    if count > MAX_FOLD_ELEMS as i128 {
        return None;
    }
    let count = count as usize;
    let mut bytes = Vec::with_capacity(count * dtype.byte_size());
    for i in 0..count {
        let value = start + i as i128 * delta;
        match dtype {
            DataType::Int32 => bytes.extend_from_slice(&i32::try_from(value).ok()?.to_le_bytes()),
            DataType::Int64 => bytes.extend_from_slice(&i64::try_from(value).ok()?.to_le_bytes()),
            _ => return None,
        }
    }
    Some(TensorData::from_raw(dtype, vec![count], bytes))
}

/// Fold `Reshape` of a constant tensor. A pure metadata change: the raw
/// bytes are shared without element reordering, so this is safe
/// for any dtype (including sub-byte packed ones) and any size up to
/// [`MAX_WEIGHT_FOLD_ELEMS`].
fn fold_reshape(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    let data_id = node.inputs().first().copied().flatten()?;
    let shape_id = node.inputs().get(1).copied().flatten()?;
    let data = inline_const(graph, data_id)?;
    let shape_tensor = inline_const(graph, shape_id)?;
    if shape_tensor.dtype != DataType::Int64 {
        return None;
    }
    if data.dtype == DataType::String || !data.strings.is_empty() {
        return None;
    }
    let numel = data.checked_numel()?;
    if numel > MAX_WEIGHT_FOLD_ELEMS {
        return None;
    }
    let shape_vals = read_i64(shape_tensor)?;
    let resolved = resolve_reshape_dims(&data.dims, &shape_vals)?;
    if checked_numel(&resolved)? != numel {
        return None;
    }
    // Reshape changes metadata only; retain the same immutable physical bytes.
    let mut reshaped = data.clone();
    reshaped.name = None;
    reshaped.dims = resolved;
    Some(reshaped)
}

/// Resolve ONNX `Reshape` target dims: `0` copies the input dim at that
/// position, at most one `-1` is inferred from the remaining element count,
/// anything else is taken literally.
fn resolve_reshape_dims(input_dims: &[usize], shape_vals: &[i64]) -> Option<Vec<usize>> {
    let mut resolved = Vec::with_capacity(shape_vals.len());
    let mut infer_at: Option<usize> = None;
    for (i, &v) in shape_vals.iter().enumerate() {
        if v == -1 {
            if infer_at.is_some() {
                return None; // at most one -1
            }
            infer_at = Some(i);
            resolved.push(0); // placeholder, filled in below
        } else if v == 0 {
            resolved.push(*input_dims.get(i)?);
        } else {
            resolved.push(usize::try_from(v).ok()?);
        }
    }
    if let Some(i) = infer_at {
        let known = resolved
            .iter()
            .enumerate()
            .filter(|&(idx, _)| idx != i)
            .try_fold(1usize, |acc, (_, &d)| acc.checked_mul(d))?;
        if known == 0 {
            return None; // ambiguous / would divide by zero
        }
        let total = checked_numel(input_dims)?;
        if total % known != 0 {
            return None;
        }
        resolved[i] = total / known;
    }
    Some(resolved)
}

/// Fold `Transpose` of a constant tensor by physically permuting its raw
/// bytes according to `perm` (or the default reversed-axis order). Bounded
/// to [`MAX_WEIGHT_FOLD_ELEMS`]; sub-byte packed dtypes are rejected since
/// permuting axes could split a packed byte across output elements.
fn fold_transpose(graph: &Graph, node: &nxrt_ir::Node) -> Option<TensorData> {
    let input = node.inputs().first().copied().flatten()?;
    let data = inline_const(graph, input)?;
    if data.dtype == DataType::String || !data.strings.is_empty() {
        return None;
    }
    let elem_size = data.dtype.byte_size();
    if elem_size == 0 {
        return None;
    }
    let rank = data.dims.len();
    let perm: Vec<usize> = match node.attr("perm").and_then(Attribute::as_ints) {
        Some(ints) => {
            if ints.len() != rank {
                return None;
            }
            let mut p = Vec::with_capacity(rank);
            for &v in ints {
                let v = usize::try_from(v).ok()?;
                if v >= rank {
                    return None;
                }
                p.push(v);
            }
            p
        }
        None => (0..rank).rev().collect(),
    };
    let mut seen = vec![false; rank];
    for &p in &perm {
        if std::mem::replace(&mut seen[p], true) {
            return None; // not a permutation
        }
    }
    let numel = data.checked_numel()?;
    if numel > MAX_WEIGHT_FOLD_ELEMS {
        return None;
    }
    if data.data.len() != numel.checked_mul(elem_size)? {
        return None; // malformed tensor; be conservative
    }
    let out_dims: Vec<usize> = perm.iter().map(|&p| data.dims[p]).collect();
    let mut in_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        in_strides[i] = in_strides[i + 1].checked_mul(data.dims[i + 1])?;
    }
    let mut out_strides = vec![1usize; rank];
    for i in (0..rank.saturating_sub(1)).rev() {
        out_strides[i] = out_strides[i + 1].checked_mul(out_dims[i + 1])?;
    }
    let mut out_bytes = vec![0u8; numel.checked_mul(elem_size)?];
    let mut idx = vec![0usize; rank];
    for o in 0..numel {
        let mut rem = o;
        for (k, stride) in out_strides.iter().enumerate() {
            idx[k] = rem / stride;
            rem %= stride;
        }
        let mut in_flat = 0usize;
        for (k, &p) in perm.iter().enumerate() {
            in_flat += idx[k] * in_strides[p];
        }
        let src = in_flat * elem_size;
        let dst = o * elem_size;
        out_bytes[dst..dst + elem_size].copy_from_slice(&data.data[src..src + elem_size]);
    }
    Some(TensorData::from_raw(data.dtype, out_dims, out_bytes))
}

fn read_i64(t: &TensorData) -> Option<Vec<i64>> {
    if t.data.len() != t.numel() * 8 {
        return None;
    }
    read_vec_le(&t.data).ok()
}

fn read_i32(t: &TensorData) -> Option<Vec<i32>> {
    if t.data.len() != t.numel() * 4 {
        return None;
    }
    read_vec_le(&t.data).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::DeadNodeElimination;
    use nxrt_ir::{Node, NodeId};
    use nxrt_loader::{Model, encode_model};

    fn int64_tensor(dims: Vec<usize>, vals: &[i64]) -> TensorData {
        let mut data = Vec::new();
        for &v in vals {
            data.extend_from_slice(&v.to_le_bytes());
        }
        TensorData::from_raw(DataType::Int64, dims, data)
    }

    fn const_init(graph: &mut Graph, name: &str, dims: Vec<usize>, vals: &[i64]) -> ValueId {
        let shape = static_shape(dims.clone());
        let v = graph.create_named_value(name, DataType::Int64, shape);
        graph.set_initializer(v, WeightRef::Inline(int64_tensor(dims, vals).into()));
        v
    }

    #[test]
    fn folds_only_the_selected_shape_window() {
        use nxrt_ir::Dim;

        for (start, end, expected) in [
            (None, Some(1), Some(&[7][..])),
            (Some(-1), None, Some(&[11][..])),
            (Some(2), Some(-2), Some(&[][..])),
            (None, None, None),
        ] {
            let mut graph = Graph::new();
            graph.set_opset_import("", 15);
            let n = Dim::Symbolic(graph.intern_symbol("n"));
            let x = graph.create_value(DataType::Float32, vec![Dim::Static(7), n, Dim::Static(11)]);
            let out = graph.create_value(
                DataType::Int64,
                static_shape([expected.map_or(3, <[i64]>::len)]),
            );
            graph.set_inputs(vec![x]);
            graph.set_outputs(vec![out]);
            let mut node = Node::new(NodeId(0), "Shape", vec![Some(x)], vec![out]);
            for (name, bound) in [("start", start), ("end", end)] {
                if let Some(bound) = bound {
                    node.attributes.insert(name.into(), Attribute::Int(bound));
                }
            }
            graph.insert_node(node);
            ConstantFolding
                .run(&mut graph, &PassContext::new())
                .unwrap();

            let folded = inline_const(&graph, out).and_then(read_i64);
            assert_eq!(folded.as_deref(), expected, "Shape [{start:?}:{end:?}]");
            assert!(graph.validate().is_ok());
        }
    }

    #[test]
    fn folds_static_shape_gather_unsqueeze_chain() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let x = graph.create_named_value("x", DataType::Float32, static_shape([2, 3, 7]));
        graph.add_input(x);
        let shape = graph.create_named_value("shape", DataType::Int64, static_shape([3]));
        let index = const_init(&mut graph, "last", vec![], &[-1]);
        let axes = const_init(&mut graph, "axes", vec![1], &[-1]);
        let one = const_init(&mut graph, "one", vec![1], &[1]);
        let two = const_init(&mut graph, "two", vec![], &[2]);
        let alias = graph.create_value(DataType::Int64, static_shape([1]));
        let block_count = graph.create_value(DataType::Int64, vec![]);
        let minimum = const_init(&mut graph, "minimum", vec![1], &[4]);
        let clamped = graph.create_value(DataType::Int64, static_shape([1]));
        let scalar = graph.create_value(DataType::Int64, vec![]);
        graph.insert_node(Node::new(
            NodeId(0),
            "Squeeze",
            vec![Some(minimum), Some(axes)],
            vec![scalar],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(one)],
            vec![alias],
        ));
        let dim = graph.create_named_value("dim", DataType::Int64, vec![]);
        let vector = graph.create_named_value("vector", DataType::Int64, static_shape([1]));
        let output = graph.create_named_value("output", DataType::Int64, static_shape([2]));
        graph.insert_node(Node::new(NodeId(0), "Shape", vec![Some(x)], vec![shape]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Gather",
            vec![Some(shape), Some(index)],
            vec![dim],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Div",
            vec![Some(dim), Some(two)],
            vec![block_count],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Unsqueeze",
            vec![Some(block_count), Some(axes)],
            vec![vector],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Max",
            vec![Some(vector), Some(scalar)],
            vec![clamped],
        ));
        let mut concat = Node::new(
            NodeId(0),
            "Concat",
            vec![Some(alias), Some(clamped)],
            vec![output],
        );
        concat.attributes.insert("axis".into(), Attribute::Int(0));
        graph.insert_node(concat);
        graph.add_output(output);

        ConstantFolding
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.num_nodes(), 0);
        let result = inline_const(&graph, output).expect("shape chain folded");
        assert_eq!(result.dims, [2]);
        assert_eq!(read_i64(result), Some(vec![1, 4]));
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn gather_preserves_int32_data_and_index_shape() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let make_i32 = |graph: &mut Graph, name: &str, shape: Vec<usize>, values: &[i32]| {
            let id = graph.create_named_value(name, DataType::Int32, static_shape(shape.clone()));
            let data = values
                .iter()
                .flat_map(|&value| value.to_le_bytes())
                .collect();
            graph.set_initializer(
                id,
                WeightRef::Inline(TensorData::from_raw(DataType::Int32, shape, data).into()),
            );
            id
        };
        let data = make_i32(&mut graph, "data", vec![3], &[5, -20, 30]);
        let indices = make_i32(&mut graph, "indices", vec![2, 1], &[-3, -1]);
        let bad_indices = const_init(&mut graph, "bad_indices", vec![1], &[-4]);
        let out = graph.create_named_value("out", DataType::Int32, static_shape([2, 1]));
        let mut node = Node::new(
            NodeId(0),
            "Gather",
            vec![Some(data), Some(indices)],
            vec![out],
        );
        node.attributes.insert("axis".into(), Attribute::Int(-1));
        let result = fold_gather(&graph, &node).expect("Gather should fold");
        assert_eq!(result.dtype, DataType::Int32);
        assert_eq!(result.dims, [2, 1]);
        assert_eq!(read_i32(&result), Some(vec![5, 30]));

        node.set_input(1, Some(bad_indices));
        assert!(
            fold_gather(&graph, &node).is_none(),
            "invalid signed index must remain a runtime error"
        );
    }

    #[test]
    fn unsqueeze_validates_output_axes_and_opset_signature() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let data = const_init(&mut graph, "data", vec![2], &[50, -12]);
        let axes = const_init(&mut graph, "axes", vec![2], &[-1, 0]);
        let repeated = const_init(&mut graph, "repeated", vec![2], &[0, -3]);
        let out = graph.create_named_value("out", DataType::Int64, static_shape([1, 2, 1]));
        let mut node = Node::new(
            NodeId(0),
            "Unsqueeze",
            vec![Some(data), Some(axes)],
            vec![out],
        );
        let result = fold_unsqueeze(&graph, &node, MAX_FOLD_ELEMS).expect("Unsqueeze should fold");
        assert_eq!(result.dims, [1, 2, 1]);
        assert_eq!(read_i64(&result), Some(vec![50, -12]));

        node.set_input(1, Some(repeated));
        assert!(fold_unsqueeze(&graph, &node, MAX_FOLD_ELEMS).is_none());
        let trimmed = node.inputs()[..node.inputs().len() - 1].to_vec();
        node.set_inputs(trimmed);
        node.attributes
            .insert("axes".into(), Attribute::Ints(vec![-1, 0]));
        assert!(
            fold_unsqueeze(&graph, &node, MAX_FOLD_ELEMS).is_none(),
            "opset 17 requires axes input"
        );
        graph.set_opset_import(String::new(), 12);
        assert_eq!(
            fold_unsqueeze(&graph, &node, MAX_FOLD_ELEMS).unwrap().dims,
            [1, 2, 1]
        );
        graph.set_opset_import(String::new(), 10);
        assert!(
            fold_unsqueeze(&graph, &node, MAX_FOLD_ELEMS).is_none(),
            "opset 10 axes must be nonnegative"
        );
    }

    #[test]
    fn folds_sliced_position_extent_into_fill() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let data = const_init(&mut graph, "positions", vec![1, 4], &[0, 1, 2, 3]);
        let start = const_init(&mut graph, "start", vec![1], &[1]);
        let end = const_init(&mut graph, "end", vec![1], &[i64::MAX]);
        let axis = const_init(&mut graph, "axis", vec![1], &[-1]);
        let sliced = graph.create_value(DataType::Int64, static_shape([1, 3]));
        let extent = graph.create_value(DataType::Int64, static_shape([1]));
        let fill = graph.create_value(DataType::Float32, static_shape([3]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Slice",
            vec![Some(data), Some(start), Some(end), Some(axis)],
            vec![sliced],
        ));
        let mut max = Node::new(NodeId(0), "ReduceMax", vec![Some(sliced)], vec![extent]);
        max.attributes.insert("keepdims".into(), Attribute::Int(0));
        graph.insert_node(max);
        graph.add_output(sliced);
        graph.add_output(extent);
        ConstantFolding
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(
            read_i64(inline_const(&graph, sliced).unwrap()).unwrap(),
            [1, 2, 3]
        );
        assert_eq!(
            read_i64(inline_const(&graph, extent).unwrap()).unwrap(),
            [3]
        );
        let axes = const_init(&mut graph, "insert", vec![1], &[0]);
        let shape = graph.create_value(DataType::Int64, static_shape([1]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Unsqueeze",
            vec![Some(extent), Some(axes)],
            vec![shape],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "ConstantOfShape",
            vec![Some(shape)],
            vec![fill],
        ));
        graph.add_output(fill);
        ConstantFolding
            .run(&mut graph, &PassContext::new())
            .unwrap();
        let fill = inline_const(&graph, fill).unwrap();
        assert_eq!(fill.dims, [3]);
        assert_eq!(fill.data.as_ref(), &[0; 12]);
    }

    #[test]
    fn full_integer_extrema_keep_shape_and_exact_values() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 29);
        let data = const_init(&mut graph, "indices", vec![1, 3], &[i64::MIN, 4, i64::MAX]);
        let output = graph.create_named_value("result", DataType::Int64, static_shape([1, 1]));
        let mut node = Node::new(NodeId(0), "ReduceMax", vec![Some(data)], vec![output]);
        let maximum = fold_full_integer_extremum(&graph, &node).unwrap();
        assert_eq!(maximum.dims, [1, 1]);
        assert_eq!(read_i64(&maximum), Some(vec![i64::MAX]));
        node.op_type = "ReduceMin".into();
        node.attributes.insert("keepdims".into(), Attribute::Int(0));
        let minimum = fold_full_integer_extremum(&graph, &node).unwrap();
        assert!(minimum.dims.is_empty());
        assert_eq!(read_i64(&minimum), Some(vec![i64::MIN]));
        node.attributes
            .insert("noop_with_empty_axes".into(), Attribute::Int(1));
        assert!(fold_full_integer_extremum(&graph, &node).is_none());
    }

    #[test]
    fn range_folds_signed_values_and_respects_work_bound() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let high = const_init(&mut graph, "high", vec![], &[i64::MAX]);
        let low = const_init(&mut graph, "low", vec![], &[i64::MIN]);
        let step = const_init(&mut graph, "step", vec![], &[i64::MIN]);
        let positive = const_init(&mut graph, "positive", vec![], &[1]);
        let zero = const_init(&mut graph, "zero", vec![], &[0]);
        let out = graph.create_named_value("out", DataType::Int64, static_shape([2]));
        let mut node = Node::new(
            NodeId(0),
            "Range",
            vec![Some(high), Some(low), Some(step)],
            vec![out],
        );
        let result = fold_range(&graph, &node).expect("bounded decreasing range");
        assert_eq!(result.dims, [2]);
        assert_eq!(read_i64(&result), Some(vec![i64::MAX, -1]));

        node.set_input(2, Some(positive));
        assert_eq!(fold_range(&graph, &node).unwrap().dims, [0]);
        let mut swapped = node.inputs().to_vec();
        swapped.swap(0, 1);
        node.set_inputs(swapped);
        assert!(
            fold_range(&graph, &node).is_none(),
            "oversize range must not allocate"
        );
        node.set_input(2, Some(zero));
        assert!(
            fold_range(&graph, &node).is_none(),
            "zero delta must remain an error"
        );
    }

    #[test]
    fn folds_integer_shape_select_cone() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let input = const_init(&mut graph, "input", vec![3], &[-1, 4, 7]);
        let negative_one = const_init(&mut graph, "negative_one", vec![], &[-1]);
        let shape = const_init(&mut graph, "shape", vec![1], &[3]);
        let comparison = graph.create_named_value("comparison", DataType::Bool, static_shape([3]));
        let ones = graph.create_named_value("ones", DataType::Int64, static_shape([3]));
        let output = graph.create_named_value("output", DataType::Int64, static_shape([3]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Equal",
            vec![Some(input), Some(negative_one)],
            vec![comparison],
        ));
        let mut fill = Node::new(NodeId(0), "ConstantOfShape", vec![Some(shape)], vec![ones]);
        fill.attributes.insert(
            "value".into(),
            Attribute::Tensor(int64_tensor(vec![1], &[1])),
        );
        graph.insert_node(fill);
        graph.insert_node(Node::new(
            NodeId(0),
            "Where",
            vec![Some(comparison), Some(ones), Some(input)],
            vec![output],
        ));
        graph.add_output(output);

        ConstantFolding
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.num_nodes(), 0);
        let folded = inline_const(&graph, output).unwrap();
        assert_eq!(folded.dims, [3]);
        assert_eq!(read_i64(folded).unwrap(), [1, 4, 7]);
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn folds_static_segment_start_table() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let increments = const_init(&mut graph, "increments", vec![2, 3], &[0, 1, 0, 1, 0, 1]);
        let markers = const_init(&mut graph, "markers", vec![2, 3], &[0, 7, 0, 4, 0, 9]);
        let empty = const_init(&mut graph, "empty", vec![2, 3], &[0; 6]);
        let axis = const_init(&mut graph, "axis", vec![], &[-1]);
        let ordinal = graph.create_named_value("ordinal", DataType::Int64, static_shape([2, 3]));
        let table = graph.create_named_value("table", DataType::Int64, static_shape([2, 3]));
        let starts = graph.create_named_value("starts", DataType::Int64, static_shape([2, 3]));
        graph.insert_node(Node::new(
            NodeId(0),
            "CumSum",
            vec![Some(increments), Some(axis)],
            vec![ordinal],
        ));
        let mut scatter = Node::new(
            NodeId(0),
            "ScatterElements",
            vec![Some(empty), Some(ordinal), Some(markers)],
            vec![table],
        );
        scatter.attributes.insert("axis".into(), Attribute::Int(-1));
        scatter
            .attributes
            .insert("reduction".into(), Attribute::String(b"add".to_vec()));
        graph.insert_node(scatter);
        let mut gather = Node::new(
            NodeId(0),
            "GatherElements",
            vec![Some(table), Some(ordinal)],
            vec![starts],
        );
        gather.attributes.insert("axis".into(), Attribute::Int(-1));
        graph.insert_node(gather);
        graph.add_output(starts);

        ConstantFolding
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.num_nodes(), 0);
        assert_eq!(
            read_i64(inline_const(&graph, starts).unwrap()).unwrap(),
            [0, 7, 7, 4, 4, 9]
        );
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn folds_scatter_range_updates() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let indices = const_init(&mut graph, "indices", vec![4], &[-1, 0, 1, 2]);
        let zero = const_init(&mut graph, "zero", vec![], &[0]);
        let length = const_init(&mut graph, "length", vec![2, 1], &[1, 2]);
        let lower = graph.create_named_value("lower", DataType::Bool, static_shape([4]));
        let upper = graph.create_named_value("upper", DataType::Bool, static_shape([2, 4]));
        let valid = graph.create_named_value("valid", DataType::Bool, static_shape([2, 4]));
        let updates = graph.create_named_value("updates", DataType::Int64, static_shape([2, 4]));
        for (op, inputs, result) in [
            ("GreaterOrEqual", [indices, zero], lower),
            ("Less", [indices, length], upper),
            ("And", [lower, upper], valid),
        ] {
            graph.insert_node(Node::new(
                NodeId(0),
                op,
                inputs.map(Some).to_vec(),
                vec![result],
            ));
        }
        let mut cast = Node::new(NodeId(0), "Cast", vec![Some(valid)], vec![updates]);
        cast.attributes.insert(
            "to".into(),
            Attribute::Int(i64::from(DataType::Int64.to_onnx())),
        );
        graph.insert_node(cast);
        graph.add_output(updates);

        ConstantFolding
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.num_nodes(), 0);
        let result = inline_const(&graph, updates).unwrap();
        assert_eq!(result.dims, [2, 4]);
        assert_eq!(read_i64(result).unwrap(), [0, 1, 0, 0, 0, 1, 1, 0]);
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn folds_broadcast_integer_comparison_and_selection() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let keys = const_init(&mut graph, "keys", vec![3], &[0, 1, 2]);
        let queries = const_init(&mut graph, "queries", vec![2, 1], &[0, 1]);
        let column_values = const_init(&mut graph, "column_values", vec![3], &[3, 4, 5]);
        let fill = const_init(&mut graph, "fill", vec![], &[99]);
        let mask = graph.create_named_value("mask", DataType::Bool, static_shape([2, 3]));
        let output = graph.create_named_value("output", DataType::Int64, static_shape([2, 3]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Greater",
            vec![Some(keys), Some(queries)],
            vec![mask],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Where",
            vec![Some(mask), Some(fill), Some(column_values)],
            vec![output],
        ));
        graph.add_output(mask);
        graph.add_output(output);

        ConstantFolding
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.num_nodes(), 0);
        let mask = inline_const(&graph, mask).unwrap();
        assert_eq!(mask.dtype, DataType::Bool);
        assert_eq!(&mask.data[..], &[0, 1, 1, 0, 0, 1]);
        let output = inline_const(&graph, output).unwrap();
        assert_eq!(output.dims, [2, 3]);
        assert_eq!(read_i64(output).unwrap(), [3, 99, 99, 3, 4, 99]);
    }

    #[test]
    fn folds_integer_scalar_arithmetic_only_with_required_opset_and_no_overflow() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let scalar = const_init(&mut graph, "scalar", vec![], &[10]);
        let vector = const_init(&mut graph, "vector", vec![2], &[2, 8]);
        let too_large = const_init(&mut graph, "too_large", vec![], &[i64::MAX]);
        let out = graph.create_named_value("out", DataType::Int64, static_shape([2]));
        let mut node = Node::new(
            NodeId(0),
            "Sub",
            vec![Some(scalar), Some(vector)],
            vec![out],
        );
        assert_eq!(
            read_i64(&fold_binary_int(&graph, &node, MAX_FOLD_ELEMS).unwrap()).unwrap(),
            [8, 2]
        );
        graph.set_opset_import(String::new(), 6);
        assert!(
            fold_binary_int(&graph, &node, MAX_FOLD_ELEMS).is_none(),
            "legacy broadcast needs its own schema handling"
        );
        graph.set_opset_import(String::new(), 17);
        node.op_type = "Mul".into();
        node.set_input(0, Some(too_large));
        assert!(fold_binary_int(&graph, &node, MAX_FOLD_ELEMS).is_none());
    }

    #[test]
    fn constant_of_shape_preserves_fp32_fill_bits_and_declines_invalid_or_large_shapes() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let shape = const_init(&mut graph, "shape", vec![2], &[2, 3]);
        let oversized = const_init(
            &mut graph,
            "oversized",
            vec![1],
            &[MAX_FOLD_ELEMS as i64 + 1],
        );
        let negative = const_init(&mut graph, "negative", vec![1], &[-1]);
        let empty = const_init(&mut graph, "empty", vec![0], &[]);
        let out = graph.create_named_value("out", DataType::Float32, static_shape([2, 3]));
        let fill = (-f32::MAX).to_le_bytes();
        let mut node = Node::new(NodeId(0), "ConstantOfShape", vec![Some(shape)], vec![out]);
        node.attributes.insert(
            "value".into(),
            Attribute::Tensor(TensorData::from_raw(
                DataType::Float32,
                vec![1],
                fill.to_vec(),
            )),
        );
        let folded = fold_constant_of_shape(&graph, &node, MAX_FOLD_ELEMS).unwrap();
        assert_eq!(folded.dtype, DataType::Float32);
        assert_eq!(folded.dims, [2, 3]);
        assert_eq!(&folded.data[..], fill.repeat(6));
        node.set_input(0, Some(oversized));
        assert!(fold_constant_of_shape(&graph, &node, MAX_FOLD_ELEMS).is_none());
        node.set_input(0, Some(negative));
        assert!(fold_constant_of_shape(&graph, &node, MAX_FOLD_ELEMS).is_none());
        node.set_input(0, Some(empty));
        let folded = fold_constant_of_shape(&graph, &node, MAX_FOLD_ELEMS).unwrap();
        assert!(folded.dims.is_empty());
        assert_eq!(&folded.data[..], fill);
    }

    #[test]
    fn folds_integer_slice_and_multidirectional_expand() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let data = const_init(&mut graph, "data", vec![5], &[0, 1, 2, 3, 4]);
        let starts = const_init(&mut graph, "starts", vec![1], &[-1]);
        let ends = const_init(&mut graph, "ends", vec![1], &[i64::MIN]);
        let steps = const_init(&mut graph, "steps", vec![1], &[-2]);
        let shape = const_init(&mut graph, "shape", vec![2], &[2, 1]);
        let sliced = graph.create_named_value("sliced", DataType::Int64, static_shape([3]));
        let output = graph.create_named_value("output", DataType::Int64, static_shape([2, 3]));
        graph.insert_node(Node::new(
            NodeId(0),
            "Slice",
            vec![Some(data), Some(starts), Some(ends), None, Some(steps)],
            vec![sliced],
        ));
        graph.insert_node(Node::new(
            NodeId(0),
            "Expand",
            vec![Some(sliced), Some(shape)],
            vec![output],
        ));
        graph.add_output(output);
        ConstantFolding
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.num_nodes(), 0);
        let output = inline_const(&graph, output).unwrap();
        assert_eq!(output.dims, [2, 3]);
        assert_eq!(read_i64(output).unwrap(), [4, 2, 0, 4, 2, 0]);
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn declines_invalid_slice_step_and_unbounded_integer_expand() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let data = const_init(&mut graph, "data", vec![1], &[42]);
        let starts = const_init(&mut graph, "starts", vec![1], &[0]);
        let ends = const_init(&mut graph, "ends", vec![1], &[1]);
        let steps = const_init(&mut graph, "steps", vec![1], &[0]);
        let output = graph.create_named_value("output", DataType::Int64, static_shape([1]));
        let slice = Node::new(
            NodeId(0),
            "Slice",
            vec![Some(data), Some(starts), Some(ends), None, Some(steps)],
            vec![output],
        );
        assert!(fold_slice(&graph, &slice).is_none());

        let shape = const_init(&mut graph, "shape", vec![1], &[MAX_FOLD_ELEMS as i64 + 1]);
        let expand = Node::new(
            NodeId(0),
            "Expand",
            vec![Some(data), Some(shape)],
            vec![output],
        );
        assert!(fold_expand(&graph, &expand, MAX_FOLD_ELEMS).is_none());
    }

    #[test]
    fn folds_bool_cast_to_exact_fp32_zero_and_one() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let condition = raw_const_init(
            &mut graph,
            "condition",
            DataType::Bool,
            vec![3],
            vec![0, 1, 0],
        );
        let malformed = raw_const_init(&mut graph, "malformed", DataType::Bool, vec![1], vec![2]);
        let output = graph.create_named_value("output", DataType::Float32, static_shape([3]));
        let mut node = Node::new(NodeId(0), "Cast", vec![Some(condition)], vec![output]);
        node.attributes.insert(
            "to".into(),
            Attribute::Int(i64::from(DataType::Float32.to_onnx())),
        );
        let folded = fold_bool_cast(&graph, &node, MAX_FOLD_ELEMS).unwrap();
        assert_eq!(folded.dtype, DataType::Float32);
        assert_eq!(folded.dims, [3]);
        assert_eq!(read_vec_le::<f32>(&folded.data).unwrap(), [0.0, 1.0, 0.0]);
        node.set_input(0, Some(malformed));
        assert!(fold_bool_cast(&graph, &node, MAX_FOLD_ELEMS).is_none());
    }

    #[test]
    fn folds_batched_trilu_without_arithmetic_on_selected_bits() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let payload: [u32; 8] = [0x80000000, 0x7fc00007, 0xff800000, 0x7f800000, 1, 2, 3, 4];
        let bits = payload.into_iter().flat_map(u32::to_le_bytes).collect();
        let input = raw_const_init(&mut graph, "input", DataType::Float32, vec![2, 2, 2], bits);
        let lower = const_init(&mut graph, "k", vec![], &[-1]);
        let output = graph.create_named_value("output", DataType::Float32, static_shape([2, 2, 2]));
        let mut trilu = Node::new(NodeId(0), "Trilu", vec![Some(input)], vec![output]);
        let upper = fold_trilu(&graph, &trilu, MAX_FOLD_ELEMS).unwrap();
        assert_eq!(upper.dims, [2, 2, 2]);
        assert_eq!(
            upper.data,
            [payload[0], payload[1], 0, payload[3], 1, 2, 0, 4]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        );

        trilu.push_input(Some(lower));
        trilu.attributes.insert("upper".into(), Attribute::Int(0));
        let lower = fold_trilu(&graph, &trilu, MAX_FOLD_ELEMS).unwrap();
        assert_eq!(
            lower.data,
            [0, 0, payload[2], 0, 0, 0, 3, 0]
                .into_iter()
                .flat_map(u32::to_le_bytes)
                .collect::<Vec<_>>()
        );
    }

    #[test]
    fn does_not_fold_shape_of_unknown_rank_overridable_initializer() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        // Unknown-rank overridable initializer: placeholder shape is `&[]` but
        // `tensor_shape()` is `None` (shape unknown).
        let x = graph.create_named_value("x", DataType::Float32, vec![]);
        graph.value_mut(x).clear_shape();
        graph.add_input(x);
        graph.set_initializer(
            x,
            WeightRef::Inline(
                TensorData::from_raw(DataType::Float32, vec![2, 3], vec![0u8; 24]).into(),
            ),
        );
        let shape_out = graph.create_named_value("shape_out", DataType::Int64, vec![]);
        graph.value_mut(shape_out).clear_shape();
        graph.insert_node(Node::new(
            NodeId(0),
            "Shape",
            vec![Some(x)],
            vec![shape_out],
        ));
        graph.add_output(shape_out);

        assert!(graph.value(x).tensor_shape().is_none());
        ConstantFolding
            .run(&mut graph, &PassContext::new())
            .unwrap();

        assert_eq!(
            graph.num_nodes(),
            1,
            "Shape on an unknown-rank input must NOT fold to a 0-element tensor"
        );
        assert!(inline_const(&graph, shape_out).is_none());
    }

    fn scatter_case(
        dims: &[usize],
        coordinates: Option<&[i64]>,
    ) -> (Graph, ValueId, ValueId, NodeId) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let data = graph.create_named_value(
            "data",
            DataType::Float32,
            static_shape(dims.iter().copied()),
        );
        let updates = graph.create_named_value(
            "updates",
            DataType::Float32,
            static_shape(dims.iter().copied()),
        );
        let out =
            graph.create_named_value("out", DataType::Float32, static_shape(dims.iter().copied()));
        let indices = coordinates.map(|coordinates| {
            const_init(
                &mut graph,
                "indices",
                dims.iter().copied().chain([dims.len()]).collect(),
                coordinates,
            )
        });
        graph.add_input(data);
        graph.add_input(updates);
        let scatter = graph.insert_node(Node::new(
            NodeId(0),
            "ScatterND",
            vec![Some(data), indices, Some(updates)],
            vec![out],
        ));
        (graph, out, updates, scatter)
    }

    #[test]
    fn removes_full_scatter_overwrite_and_preserves_update_value() {
        let (mut graph, scattered, updates, scatter) =
            scatter_case(&[2, 2], Some(&[0, 0, 0, 1, 1, 0, 1, 1]));
        let out = graph.create_named_value("out_abs", DataType::Float32, static_shape([2, 2]));
        let consumer = graph.insert_node(Node::new(
            NodeId(0),
            "Abs",
            vec![Some(scattered)],
            vec![out],
        ));
        graph.add_output(out);
        ConstantFolding
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(graph.try_node(scatter).is_none());
        assert_eq!(graph.node(consumer).inputs(), [Some(updates)]);
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn full_empty_scatter_preserves_public_output_identity() {
        let (mut graph, out, updates, scatter) = scatter_case(&[0, 2], Some(&[]));
        graph.add_output(out);
        ConstantFolding
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert_eq!(graph.node(scatter).op_type, "Identity");
        assert_eq!(graph.node(scatter).inputs(), [Some(updates)]);
        assert_eq!(graph.outputs(), [out]);
        assert_eq!(graph.value(out).name.as_deref(), Some("out"));
        assert_eq!(graph.value(out).shape(), static_shape([0, 2]));
        assert!(graph.validate().is_ok());
    }

    fn scatter_overwrite_is_proven(graph: &Graph, scatter: NodeId) -> bool {
        let mut budget = MAX_SCATTER_COLUMN_CHECKS;
        full_scatter_overwrite(graph, graph.node(scatter), &mut budget).is_some()
    }

    #[test]
    fn retains_scatter_without_exact_overwrite_proof() {
        let (graph, _, _, scatter) = scatter_case(&[2, 2], Some(&[0, 0, 0, 1, 1, 0, 1, 0]));
        assert!(
            !scatter_overwrite_is_proven(&graph, scatter),
            "duplicated index leaves an uncovered coordinate"
        );

        let (mut graph, output, updates, scatter) = scatter_case(&[2], Some(&[0, 1]));
        graph
            .node_mut(scatter)
            .attributes_mut()
            .insert("reduction".into(), Attribute::String(b"add".to_vec()));
        assert!(!scatter_overwrite_is_proven(&graph, scatter));
        graph.node_mut(scatter).attributes_mut().clear();
        graph.value_mut(output).set_dtype(DataType::Float64);
        assert!(!scatter_overwrite_is_proven(&graph, scatter));
        graph.value_mut(output).set_dtype(DataType::Float32);
        graph.value_mut(updates).set_shape(static_shape([1, 2]));
        assert!(!scatter_overwrite_is_proven(&graph, scatter));
    }

    fn scatter_coordinate_columns(width: usize) -> (Graph, NodeId, NodeId, ValueId) {
        let shape = [1, 1, width, width];
        let (mut graph, output, _, scatter) = scatter_case(&shape, None);
        let elements = width * width;
        let zero = vec![0; elements];
        let rows: Vec<_> = (0..elements).map(|row| (row / width) as i64).collect();
        let columns: Vec<_> = (0..elements).map(|row| (row % width) as i64).collect();
        let column_shape = vec![1, 1, width, width, 1];
        let zero = const_init(&mut graph, "zero", column_shape.clone(), &zero);
        let rows = const_init(&mut graph, "rows", column_shape.clone(), &rows);
        let columns = const_init(&mut graph, "columns", column_shape, &columns);
        let indices = graph.create_named_value(
            "grid",
            DataType::Int64,
            static_shape([1, 1, width, width, 4]),
        );
        let mut concat = Node::new(
            NodeId(0),
            "Concat",
            vec![Some(zero), Some(zero), Some(rows), Some(columns)],
            vec![indices],
        );
        concat.attributes.insert("axis".into(), Attribute::Int(-1));
        let concat = graph.insert_node(concat);
        graph.replace_input(scatter, 1, Some(indices));
        graph.add_output(output);
        (graph, scatter, concat, indices)
    }

    #[test]
    fn proves_wide_scatter_overwrite_from_constant_coordinate_columns() {
        for width in [32, 128, 256] {
            let (mut graph, scatter, concat, indices) = scatter_coordinate_columns(width);
            assert!(fold_concat(&graph, graph.node(concat)).is_none());
            ConstantFolding
                .run(&mut graph, &PassContext::new())
                .unwrap();
            assert_eq!(graph.node(scatter).op_type, "Identity");
            assert!(!graph.initializers().contains_key(&indices));
            DeadNodeElimination
                .run(&mut graph, &PassContext::new())
                .unwrap();
            assert!(graph.try_node(concat).is_none());
            assert!(graph.validate().is_ok());
        }
    }

    #[test]
    fn declines_incorrect_or_over_budget_coordinate_columns() {
        let (mut graph, scatter, concat, _) = scatter_coordinate_columns(32);
        let mut budget = 4095;
        assert!(full_scatter_overwrite(&graph, graph.node(scatter), &mut budget).is_none());
        let wrong = graph.node(concat).inputs()[3];
        graph.replace_input(concat, 2, wrong);
        assert!(!scatter_overwrite_is_proven(&graph, scatter));
    }

    #[test]
    fn folds_dense_static_mask_primitives_without_relaxing_integer_arithmetic() {
        for extent in [128, 256] {
            check_dense_static_mask_primitives(extent);
        }
    }

    fn check_dense_static_mask_primitives(extent: usize) {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let shape = const_init(
            &mut graph,
            "shape",
            vec![2],
            &[extent as i64, extent as i64],
        );
        let axes = const_init(&mut graph, "axes", vec![1], &[-1]);
        let axis_values: Vec<_> = (0..extent as i64).collect();
        let row = const_init(&mut graph, "row", vec![extent, 1], &axis_values);
        let column = const_init(&mut graph, "column", vec![extent], &axis_values);
        let add = |graph: &mut Graph, op, inputs: &[ValueId], dims, dtype| {
            let out = graph.create_named_value(op, dtype, dims);
            let node = Node::new(
                NodeId(0),
                op,
                inputs.iter().copied().map(Some).collect(),
                vec![out],
            );
            (graph.insert_node(node), out)
        };
        let (_, fill) = add(
            &mut graph,
            "ConstantOfShape",
            &[shape],
            static_shape([extent, extent]),
            DataType::Float32,
        );
        let (_, trilu) = add(
            &mut graph,
            "Trilu",
            &[fill],
            static_shape([extent, extent]),
            DataType::Float32,
        );
        let (_, condition) = add(
            &mut graph,
            "Greater",
            &[row, column],
            static_shape([extent, extent]),
            DataType::Bool,
        );
        let (cast_node, cast) = add(
            &mut graph,
            "Cast",
            &[condition],
            static_shape([extent, extent]),
            DataType::Float32,
        );
        graph.node_mut(cast_node).attributes_mut().insert(
            "to".into(),
            Attribute::Int(i64::from(DataType::Float32.to_onnx())),
        );
        let (_, expand) = add(
            &mut graph,
            "Expand",
            &[row, shape],
            static_shape([extent, extent]),
            DataType::Int64,
        );
        let (_, unsqueeze) = add(
            &mut graph,
            "Unsqueeze",
            &[expand, axes],
            static_shape([extent, extent, 1]),
            DataType::Int64,
        );
        let (arithmetic, sum) = add(
            &mut graph,
            "Add",
            &[row, column],
            static_shape([extent, extent]),
            DataType::Int64,
        );
        for output in [trilu, cast, unsqueeze, sum] {
            graph.add_output(output);
        }

        ConstantFolding
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(graph.try_node(arithmetic).is_some());
        let triangular = inline_const(&graph, trilu).unwrap();
        assert_eq!(triangular.data.len(), extent * extent * 4);
        let mask = read_vec_le::<f32>(&inline_const(&graph, cast).unwrap().data).unwrap();
        assert_eq!(&mask[extent - 1..extent + 2], &[0.0, 1.0, 0.0]);
        let coordinates = read_i64(inline_const(&graph, unsqueeze).unwrap()).unwrap();
        assert_eq!(&coordinates[extent - 1..extent + 2], &[0, 1, 1]);
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn dense_folding_stops_at_per_pass_budget_and_keeps_small_folds() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let dense_shape = const_init(&mut graph, "dense_shape", vec![2], &[256, 256]);
        let too_large = const_init(&mut graph, "oversized_shape", vec![2], &[512, 1025]);
        let small_shape = const_init(&mut graph, "small_shape", vec![2], &[2, 2]);
        let output = |graph: &mut Graph, name, shape, dims| {
            let out = graph.create_named_value(name, DataType::Float32, dims);
            graph.insert_node(Node::new(
                NodeId(0),
                "ConstantOfShape",
                vec![Some(shape)],
                vec![out],
            ));
            graph.add_output(out);
            out
        };
        let oversized = output(
            &mut graph,
            "oversized",
            too_large,
            static_shape([512, 1025]),
        );
        let dense_count = DENSE_FOLD_PASS_ELEMS / (256 * 256);
        let outputs: Vec<_> = (0..=dense_count)
            .map(|_| output(&mut graph, "", dense_shape, static_shape([256, 256])))
            .collect();
        let small = output(&mut graph, "small", small_shape, static_shape([2, 2]));

        ConstantFolding
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(inline_const(&graph, oversized).is_none());
        assert!(
            outputs[..dense_count]
                .iter()
                .all(|&out| inline_const(&graph, out).is_some())
        );
        assert!(inline_const(&graph, outputs[dense_count]).is_none());
        assert!(inline_const(&graph, small).is_some());
    }

    #[test]
    fn dead_dense_folds_leave_budget_for_live_outputs() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let shape = const_init(&mut graph, "shape", vec![2], &[256, 256]);
        let mut add_fill = || {
            let output = graph.create_value(DataType::Float32, static_shape([256, 256]));
            let node = graph.insert_node(Node::new(
                NodeId(0),
                "ConstantOfShape",
                vec![Some(shape)],
                vec![output],
            ));
            (node, output)
        };
        let dead: Vec<_> = (0..DENSE_FOLD_PASS_ELEMS / (256 * 256))
            .map(|_| add_fill().0)
            .collect();
        let (_, live) = add_fill();
        graph.add_output(live);

        ConstantFolding
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(inline_const(&graph, live).is_some());
        assert!(dead.into_iter().all(|node| graph.try_node(node).is_some()));
        assert!(graph.validate().is_ok());
    }

    #[test]
    fn dense_unsqueeze_views_share_storage_without_spending_fold_budget() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 17);
        let base = const_init(&mut graph, "base", vec![256, 256], &vec![7; 256 * 256]);
        let axes = const_init(&mut graph, "axes", vec![1], &[2]);
        let views: Vec<_> = (0..=DENSE_FOLD_PASS_ELEMS / (256 * 256))
            .map(|_| {
                let view = graph.create_value(DataType::Int64, static_shape([256, 256, 1]));
                graph.insert_node(Node::new(
                    NodeId(0),
                    "Unsqueeze",
                    vec![Some(base), Some(axes)],
                    vec![view],
                ));
                graph.add_output(view);
                view
            })
            .collect();
        let shape = const_init(&mut graph, "shape", vec![2], &[256, 256]);
        let filled = graph.create_value(DataType::Float32, static_shape([256, 256]));
        graph.insert_node(Node::new(
            NodeId(0),
            "ConstantOfShape",
            vec![Some(shape)],
            vec![filled],
        ));
        graph.add_output(filled);

        ConstantFolding
            .run(&mut graph, &PassContext::new())
            .unwrap();
        let base = inline_const(&graph, base).unwrap();
        for view in views {
            let view = inline_const(&graph, view).unwrap();
            assert!(view.data.shares_owner_with(&base.data));
        }
        assert!(inline_const(&graph, filled).is_some());
        assert!(graph.validate().is_ok());
    }

    fn run_reference_ascending_fixpoint(graph: &mut Graph) {
        loop {
            let mut changed = false;
            let node_ids: Vec<NodeId> = graph.nodes().keys().collect();
            for nid in node_ids {
                if !graph.nodes().contains(nid) {
                    continue;
                }
                let node = graph.node(nid).clone();
                if !matches!(node.domain(), "" | "ai.onnx") || node.outputs().len() != 1 {
                    continue;
                }
                let Some(out) = node.outputs()[0] else {
                    continue;
                };
                let folded = fold_node(graph, &node, &mut 0);
                let Some(tensor) = folded else { continue };
                let needed = graph.outputs().contains(&out)
                    || graph.try_value(out).is_some_and(|_| graph.has_uses(out));
                if !needed {
                    continue;
                }

                graph.remove_node(nid);
                if graph.try_value(out).is_some() {
                    let dims = tensor.dims.clone();
                    let dtype = tensor.dtype;
                    let mut v = graph.value_mut(out);
                    v.set_dtype(dtype);
                    v.set_shape(static_shape(dims));
                    graph.set_initializer(out, WeightRef::Inline(tensor.into()));
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn serialized(graph: &Graph) -> Vec<u8> {
        encode_model(&Model::new(graph)).expect("serialize graph")
    }

    fn schedule_sensitive_chain() -> (Graph, ValueId) {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let init = const_init(&mut g, "init", vec![1], &[2]);
        let a = g.create_named_value("a", DataType::Int64, static_shape([1]));
        let b = g.create_named_value("b", DataType::Int64, static_shape([1]));
        let out = g.create_named_value("out", DataType::Int64, static_shape([1]));

        let mut constant = Node::new(NodeId(0), "Constant", vec![], vec![a]);
        constant.attributes.insert(
            "value".into(),
            Attribute::Tensor(int64_tensor(vec![1], &[3])),
        );
        g.insert_node(constant);
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(a), Some(init)],
            vec![b],
        ));
        g.insert_node(Node::new(NodeId(0), "Shape", vec![Some(b)], vec![out]));
        g.add_output(out);
        (g, out)
    }

    #[test]
    fn ascending_wave_folds_constant_add_before_shape_consumer() {
        let (base, out) = schedule_sensitive_chain();
        let mut reference = base.clone();
        let mut worklist = base;
        run_reference_ascending_fixpoint(&mut reference);
        ConstantFolding
            .run(&mut worklist, &PassContext::new())
            .unwrap();

        assert_eq!(worklist.num_nodes(), 0, "Constant, Add, and Shape fold");
        assert!(!worklist.nodes().values().any(|node| node.op_type == "Add"));
        assert_eq!(
            read_i64(inline_const(&worklist, out).unwrap()),
            Some(vec![1])
        );
        assert_eq!(serialized(&worklist), serialized(&reference));
        assert!(worklist.validate().is_ok());
    }

    #[test]
    fn ascending_wave_leaves_lower_dead_producer_unfolded() {
        let mut base = Graph::new();
        base.set_opset_import(String::new(), 17);
        let init = const_init(&mut base, "init", vec![1], &[2]);
        let a = base.create_named_value("a", DataType::Int64, static_shape([1]));
        let b = base.create_named_value("b", DataType::Int64, static_shape([1]));
        let out = base.create_named_value("out", DataType::Int64, static_shape([1]));

        base.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(a), Some(init)],
            vec![b],
        ));
        base.insert_node(Node::new(NodeId(0), "Shape", vec![Some(b)], vec![out]));
        let mut constant = Node::new(NodeId(0), "Constant", vec![], vec![a]);
        constant.attributes.insert(
            "value".into(),
            Attribute::Tensor(int64_tensor(vec![1], &[3])),
        );
        base.insert_node(constant);
        base.add_output(out);

        let mut reference = base.clone();
        let mut worklist = base;
        run_reference_ascending_fixpoint(&mut reference);
        ConstantFolding
            .run(&mut worklist, &PassContext::new())
            .unwrap();

        assert_eq!(worklist.num_nodes(), 1);
        assert_eq!(worklist.nodes().values().next().unwrap().op_type, "Add");
        assert!(inline_const(&worklist, b).is_none());
        assert_eq!(serialized(&worklist), serialized(&reference));
        assert!(worklist.validate().is_ok());
    }

    fn seeded_dag(mut seed: u64, nodes: usize) -> Graph {
        fn next(seed: &mut u64) -> u64 {
            *seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            *seed
        }

        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let init = const_init(&mut g, "init", vec![1], &[1]);
        let values: Vec<ValueId> = (0..nodes)
            .map(|i| g.create_named_value(format!("v{i}"), DataType::Int64, static_shape([1])))
            .collect();
        let mut definitions = Vec::with_capacity(nodes);
        for i in 0..nodes {
            let mut node = if i == 0 || next(&mut seed).is_multiple_of(4) {
                let mut constant = Node::new(NodeId(0), "Constant", vec![], vec![values[i]]);
                constant.attributes.insert(
                    "value".into(),
                    Attribute::Tensor(int64_tensor(vec![1], &[(next(&mut seed) % 8) as i64])),
                );
                constant
            } else if next(&mut seed).is_multiple_of(3) {
                let input = values[(next(&mut seed) as usize) % i];
                Node::new(NodeId(0), "Shape", vec![Some(input)], vec![values[i]])
            } else {
                let pick_input = |seed: &mut u64| {
                    if next(seed).is_multiple_of(4) {
                        init
                    } else {
                        values[(next(seed) as usize) % i]
                    }
                };
                Node::new(
                    NodeId(0),
                    "Add",
                    vec![Some(pick_input(&mut seed)), Some(pick_input(&mut seed))],
                    vec![values[i]],
                )
            };
            node.name = format!("node_{i}");
            definitions.push(node);
        }

        let mut order: Vec<usize> = (0..nodes).collect();
        for i in (1..nodes).rev() {
            order.swap(i, (next(&mut seed) as usize) % (i + 1));
        }
        for index in order {
            g.insert_node(definitions[index].clone());
        }
        for (i, &value) in values.iter().enumerate() {
            if i + 1 == nodes || (i > nodes / 2 && next(&mut seed).is_multiple_of(11)) {
                g.add_output(value);
            }
        }
        g
    }

    #[test]
    fn seeded_dags_are_byte_identical_to_ascending_fixpoint() {
        for seed in 0..32 {
            let base = seeded_dag(seed, 96);
            assert!(base.validate().is_ok(), "seed {seed}");
            let mut reference = base.clone();
            let mut worklist = base;
            run_reference_ascending_fixpoint(&mut reference);
            ConstantFolding
                .run(&mut worklist, &PassContext::new())
                .unwrap();
            assert_eq!(serialized(&worklist), serialized(&reference), "seed {seed}");
        }
    }

    #[test]
    fn folds_add_of_two_const_inputs() {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let a = const_init(&mut g, "a", vec![3], &[1, 2, 3]);
        let b = const_init(&mut g, "b", vec![3], &[10, 20, 30]);
        let out = g.create_named_value("out", DataType::Int64, static_shape([3]));
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(a), Some(b)],
            vec![out],
        ));
        g.add_output(out);

        ConstantFolding.run(&mut g, &PassContext::new()).unwrap();

        assert_eq!(g.num_nodes(), 0, "Add should be folded away");
        let t = inline_const(&g, out).expect("out is now an initializer");
        assert_eq!(read_i64(t).unwrap(), vec![11, 22, 33]);
        assert!(g.validate().is_ok());
    }

    #[test]
    fn initializer_input_default_is_not_folded_as_an_immutable_operand() {
        let mut graph = Graph::new();
        graph.set_opset_import(String::new(), 24);
        let a = const_init(&mut graph, "a", vec![1], &[1]);
        let b = const_init(&mut graph, "b", vec![1], &[2]);
        graph.add_input(a);
        let out = graph.create_named_value("out", DataType::Int64, static_shape([1]));
        let root = graph.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(a), Some(b)],
            vec![out],
        ));
        graph.add_output(out);
        ConstantFolding
            .run(&mut graph, &PassContext::new())
            .unwrap();
        assert!(graph.try_node(root).is_some());
        assert!(!graph.initializers().contains_key(&out));
        assert!(graph.inputs().contains(&a));
    }

    #[test]
    fn folds_sub_and_mul() {
        for (op, expect) in [("Sub", vec![9, 18, 27]), ("Mul", vec![10, 40, 90])] {
            let mut g = Graph::new();
            g.set_opset_import(String::new(), 17);
            let a = const_init(&mut g, "a", vec![3], &[10, 20, 30]);
            let b = const_init(&mut g, "b", vec![3], &[1, 2, 3]);
            let out = g.create_named_value("out", DataType::Int64, static_shape([3]));
            g.insert_node(Node::new(NodeId(0), op, vec![Some(a), Some(b)], vec![out]));
            g.add_output(out);

            ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
            let t = inline_const(&g, out).unwrap();
            assert_eq!(read_i64(t).unwrap(), expect, "op {op}");
        }
    }

    #[test]
    fn does_not_fold_when_one_input_is_non_const() {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let a = const_init(&mut g, "a", vec![3], &[1, 2, 3]);
        // `b` is a graph input, not a constant.
        let b = g.create_named_value("b", DataType::Int64, static_shape([3]));
        g.add_input(b);
        let out = g.create_named_value("out", DataType::Int64, static_shape([3]));
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(a), Some(b)],
            vec![out],
        ));
        g.add_output(out);

        ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
        assert_eq!(g.num_nodes(), 1, "must not fold with a non-const input");
        assert!(inline_const(&g, out).is_none());
        assert!(g.validate().is_ok());
    }

    #[test]
    fn does_not_fold_mismatched_shapes() {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let a = const_init(&mut g, "a", vec![3], &[1, 2, 3]);
        let b = const_init(&mut g, "b", vec![2], &[10, 20]);
        let out = g.create_named_value("out", DataType::Int64, static_shape([3]));
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(a), Some(b)],
            vec![out],
        ));
        g.add_output(out);

        ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
        assert_eq!(g.num_nodes(), 1, "incompatible shapes must stay unfurled");
    }

    #[test]
    fn does_not_fold_overflow() {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let a = const_init(&mut g, "a", vec![1], &[i64::MAX]);
        let b = const_init(&mut g, "b", vec![1], &[1]);
        let out = g.create_named_value("out", DataType::Int64, static_shape([1]));
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(a), Some(b)],
            vec![out],
        ));
        g.add_output(out);

        ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
        assert_eq!(g.num_nodes(), 1, "overflow must abort the fold");
    }

    #[test]
    fn folds_constant_node_to_initializer() {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let out = g.create_named_value("c", DataType::Int64, static_shape([2]));
        let mut node = Node::new(NodeId(0), "Constant", vec![], vec![out]);
        node.attributes.insert(
            "value".into(),
            Attribute::Tensor(int64_tensor(vec![2], &[7, 8])),
        );
        g.insert_node(node);
        // Keep `out` alive with a consumer.
        let sink = g.create_named_value("sink", DataType::Int64, static_shape([2]));
        g.insert_node(Node::new(
            NodeId(0),
            "Identity",
            vec![Some(out)],
            vec![sink],
        ));
        g.add_output(sink);

        ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
        assert!(g.try_node(NodeId(0)).is_none(), "Constant folded away");
        let t = inline_const(&g, out).unwrap();
        assert_eq!(read_i64(t).unwrap(), vec![7, 8]);
        assert!(g.validate().is_ok());
    }

    #[test]
    fn folds_shape_of_static_input() {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let x = g.create_named_value("x", DataType::Float32, static_shape([2, 3, 4]));
        g.add_input(x);
        let out = g.create_named_value("s", DataType::Int64, static_shape([3]));
        g.insert_node(Node::new(NodeId(0), "Shape", vec![Some(x)], vec![out]));
        g.add_output(out);

        ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
        let t = inline_const(&g, out).expect("Shape folded to initializer");
        assert_eq!(read_i64(t).unwrap(), vec![2, 3, 4]);
        assert!(g.validate().is_ok());
    }

    #[test]
    fn folds_transitively_to_fixpoint() {
        // Constant c1, Constant c2, then Add(c1, c2) -> out. All should fold.
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);

        let c1 = g.create_named_value("c1", DataType::Int64, static_shape([2]));
        let mut n1 = Node::new(NodeId(0), "Constant", vec![], vec![c1]);
        n1.attributes.insert(
            "value".into(),
            Attribute::Tensor(int64_tensor(vec![2], &[1, 2])),
        );
        g.insert_node(n1);

        let c2 = g.create_named_value("c2", DataType::Int64, static_shape([2]));
        let mut n2 = Node::new(NodeId(0), "Constant", vec![], vec![c2]);
        n2.attributes.insert(
            "value".into(),
            Attribute::Tensor(int64_tensor(vec![2], &[3, 4])),
        );
        g.insert_node(n2);

        let out = g.create_named_value("out", DataType::Int64, static_shape([2]));
        g.insert_node(Node::new(
            NodeId(0),
            "Add",
            vec![Some(c1), Some(c2)],
            vec![out],
        ));
        g.add_output(out);

        ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
        assert_eq!(g.num_nodes(), 0, "both constants and the Add fold away");
        let t = inline_const(&g, out).unwrap();
        assert_eq!(read_i64(t).unwrap(), vec![4, 6]);
        assert!(g.validate().is_ok());
    }

    fn constant_chain(nodes: usize, reverse_node_ids: bool) -> (Graph, ValueId) {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let zero = const_init(&mut g, "zero", vec![1], &[0]);
        let one = const_init(&mut g, "one", vec![1], &[1]);
        let mut values = Vec::with_capacity(nodes + 1);
        values.push(zero);
        for _ in 0..nodes {
            values.push(g.create_value(DataType::Int64, static_shape([1])));
        }

        if reverse_node_ids {
            for i in (1..=nodes).rev() {
                g.insert_node(Node::new(
                    NodeId(0),
                    "Add",
                    vec![Some(values[i - 1]), Some(one)],
                    vec![values[i]],
                ));
            }
        } else {
            for i in 1..=nodes {
                g.insert_node(Node::new(
                    NodeId(0),
                    "Add",
                    vec![Some(values[i - 1]), Some(one)],
                    vec![values[i]],
                ));
            }
        }

        let out = values[nodes];
        g.add_output(out);
        (g, out)
    }

    #[test]
    fn reverse_node_id_chain_matches_forward_order() {
        let (mut forward, forward_out) = constant_chain(64, false);
        let (mut reverse, reverse_out) = constant_chain(64, true);

        let reverse_ids = reverse.topological_order().unwrap();
        assert!(
            reverse_ids.windows(2).all(|ids| ids[0].0 > ids[1].0),
            "test graph must have reverse dependency NodeIds"
        );

        ConstantFolding
            .run(&mut forward, &PassContext::new())
            .unwrap();
        ConstantFolding
            .run(&mut reverse, &PassContext::new())
            .unwrap();

        assert_eq!(forward.num_nodes(), 0);
        assert_eq!(reverse.num_nodes(), 0);
        assert_eq!(
            inline_const(&forward, forward_out),
            inline_const(&reverse, reverse_out)
        );
        assert_eq!(
            read_i64(inline_const(&reverse, reverse_out).unwrap()),
            Some(vec![64])
        );
        assert!(forward.validate().is_ok());
        assert!(reverse.validate().is_ok());
    }

    #[test]
    fn does_not_fold_float_binary() {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let mk = |g: &mut Graph, name: &str| {
            let v = g.create_named_value(name, DataType::Float32, static_shape([2]));
            g.set_initializer(
                v,
                WeightRef::Inline(
                    TensorData::from_raw(DataType::Float32, vec![2], vec![0u8; 8]).into(),
                ),
            );
            v
        };
        let a = mk(&mut g, "a");
        let b = mk(&mut g, "b");
        let out = g.create_named_value("out", DataType::Float32, static_shape([2]));
        g.insert_node(Node::new(
            NodeId(0),
            "Mul",
            vec![Some(a), Some(b)],
            vec![out],
        ));
        g.add_output(out);

        ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
        assert_eq!(g.num_nodes(), 1, "float folding is out of scope in v1");
    }

    fn raw_const_init(
        graph: &mut Graph,
        name: &str,
        dtype: DataType,
        dims: Vec<usize>,
        data: Vec<u8>,
    ) -> ValueId {
        let shape = static_shape(dims.clone());
        let v = graph.create_named_value(name, dtype, shape);
        graph.set_initializer(
            v,
            WeightRef::Inline(TensorData::from_raw(dtype, dims, data).into()),
        );
        v
    }

    fn ints_attr_node(op_type: &str, inputs: Vec<Option<ValueId>>, outputs: Vec<ValueId>) -> Node {
        Node::new(NodeId(0), op_type, inputs, outputs)
    }

    #[test]
    fn folds_reshape_with_literal_shape() {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let data = raw_const_init(&mut g, "x", DataType::Uint8, vec![2, 3], (0u8..6).collect());
        let shape = const_init(&mut g, "shape", vec![1], &[6]);
        let out = g.create_named_value("out", DataType::Uint8, static_shape([6]));
        g.insert_node(ints_attr_node(
            "Reshape",
            vec![Some(data), Some(shape)],
            vec![out],
        ));
        g.add_output(out);

        let original = g.clone();
        let source = inline_const(&original, data).unwrap();
        ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
        let t = inline_const(&g, out).expect("Reshape folded to initializer");
        assert_eq!(
            t.data.as_ptr(),
            inline_const(&g, data).unwrap().data.as_ptr()
        );
        assert_eq!(t.dims, vec![6]);
        assert_eq!(t.data, (0u8..6).collect::<Vec<_>>());
        assert_eq!(
            t.data.as_ptr(),
            source.data.as_ptr(),
            "metadata-only reshape must share physical bytes"
        );
        assert_eq!(source.dims, vec![2, 3]);
        assert!(g.validate().is_ok());
    }

    #[test]
    fn folds_reshape_with_inferred_dim() {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let data = raw_const_init(&mut g, "x", DataType::Uint8, vec![2, 3], (0u8..6).collect());
        let shape = const_init(&mut g, "shape", vec![2], &[3, -1]);
        let out = g.create_named_value("out", DataType::Uint8, static_shape([3, 2]));
        g.insert_node(ints_attr_node(
            "Reshape",
            vec![Some(data), Some(shape)],
            vec![out],
        ));
        g.add_output(out);

        ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
        let t = inline_const(&g, out).expect("Reshape folded to initializer");
        assert_eq!(t.dims, vec![3, 2]);
        assert_eq!(t.data.as_slice(), (0u8..6).collect::<Vec<_>>());
    }

    #[test]
    fn folds_reshape_beyond_shape_fold_bound() {
        // Reshape/Transpose must fold at weight scale, well past MAX_FOLD_ELEMS
        // (the bound reserved for shape-computation-sized Add/Sub/Mul/Concat).
        let numel = MAX_FOLD_ELEMS * 4;
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let data = raw_const_init(&mut g, "x", DataType::Uint8, vec![numel], vec![0u8; numel]);
        let shape = const_init(&mut g, "shape", vec![2], &[2, (numel / 2) as i64]);
        let out = g.create_named_value("out", DataType::Uint8, static_shape([2, numel / 2]));
        g.insert_node(ints_attr_node(
            "Reshape",
            vec![Some(data), Some(shape)],
            vec![out],
        ));
        g.add_output(out);

        ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
        let t = inline_const(&g, out).expect("large Reshape must still fold");
        assert_eq!(t.dims, vec![2, numel / 2]);
    }

    #[test]
    fn folds_transpose_permutes_bytes() {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        // 2x3 tensor: rows [0,1,2] and [3,4,5]; perm=[1,0] transposes to
        // 3x2: [0,3, 1,4, 2,5].
        let data = raw_const_init(
            &mut g,
            "x",
            DataType::Uint8,
            vec![2, 3],
            vec![0, 1, 2, 3, 4, 5],
        );
        let out = g.create_named_value("out", DataType::Uint8, static_shape([3, 2]));
        let mut node = ints_attr_node("Transpose", vec![Some(data)], vec![out]);
        node.attributes
            .insert("perm".into(), Attribute::Ints(vec![1, 0]));
        g.insert_node(node);
        g.add_output(out);

        let original = g.clone();
        let source = inline_const(&original, data).unwrap();
        ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
        let t = inline_const(&g, out).expect("Transpose folded to initializer");
        assert_eq!(t.dims, vec![3, 2]);
        assert_eq!(t.data, vec![0, 3, 1, 4, 2, 5]);
        assert_eq!(source.data, vec![0, 1, 2, 3, 4, 5]);
        assert_ne!(
            t.data.as_ptr(),
            source.data.as_ptr(),
            "physical reordering requires a fresh immutable payload"
        );
    }

    #[test]
    fn folds_concat_along_axis_zero() {
        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let a = const_init(&mut g, "a", vec![2], &[1, 2]);
        let b = const_init(&mut g, "b", vec![3], &[3, 4, 5]);
        let out = g.create_named_value("out", DataType::Int64, static_shape([5]));
        let mut node = ints_attr_node("Concat", vec![Some(a), Some(b)], vec![out]);
        node.attributes.insert("axis".into(), Attribute::Int(0));
        g.insert_node(node);
        g.add_output(out);

        ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
        let t = inline_const(&g, out).expect("Concat folded to initializer");
        assert_eq!(read_i64(t).unwrap(), vec![1, 2, 3, 4, 5]);
    }

    #[test]
    fn folds_gate_up_interleave_chain_to_a_literal_initializer() {
        // Mirrors mobius's `_interleave_gate_up_rows`: reorder fc1 gate/up
        // rows from HF-concatenated `[E, 2*inter, ...]` layout to QMoE's
        // interleaved `[g_0, u_0, g_1, u_1, ...]` layout, entirely at
        // constant-fold time (relying on Shape(start=2)+Concat+Reshape+
        // Transpose+Concat+Reshape all folding into one literal initializer).
        let num_experts = 2usize;
        let half = 2usize;
        let fc1_out = 2 * half;
        let trailing = 3usize;
        let numel = num_experts * fc1_out * trailing;

        let mut g = Graph::new();
        g.set_opset_import(String::new(), 17);
        let tensor = raw_const_init(
            &mut g,
            "fc1_experts_weights",
            DataType::Uint8,
            vec![num_experts, fc1_out, trailing],
            (0u8..numel as u8).collect(),
        );

        let trailing_shape = g.create_named_value("trailing", DataType::Int64, static_shape([1]));
        let mut shape_node = ints_attr_node("Shape", vec![Some(tensor)], vec![trailing_shape]);
        shape_node
            .attributes
            .insert("start".into(), Attribute::Int(2));
        g.insert_node(shape_node);

        let split_const = g.create_named_value("split_const", DataType::Int64, static_shape([3]));
        let mut split_const_node = ints_attr_node("Constant", vec![], vec![split_const]);
        split_const_node.attributes.insert(
            "value_ints".into(),
            Attribute::Ints(vec![num_experts as i64, 2, half as i64]),
        );
        g.insert_node(split_const_node);

        let split_shape = g.create_named_value("split_shape", DataType::Int64, static_shape([4]));
        let mut split_concat = ints_attr_node(
            "Concat",
            vec![Some(split_const), Some(trailing_shape)],
            vec![split_shape],
        );
        split_concat
            .attributes
            .insert("axis".into(), Attribute::Int(0));
        g.insert_node(split_concat);

        let reshaped = g.create_named_value(
            "reshaped",
            DataType::Uint8,
            static_shape([num_experts, 2, half, trailing]),
        );
        g.insert_node(ints_attr_node(
            "Reshape",
            vec![Some(tensor), Some(split_shape)],
            vec![reshaped],
        ));

        let transposed = g.create_named_value(
            "transposed",
            DataType::Uint8,
            static_shape([num_experts, half, 2, trailing]),
        );
        let mut transpose_node =
            ints_attr_node("Transpose", vec![Some(reshaped)], vec![transposed]);
        transpose_node
            .attributes
            .insert("perm".into(), Attribute::Ints(vec![0, 2, 1, 3]));
        g.insert_node(transpose_node);

        let merge_const = g.create_named_value("merge_const", DataType::Int64, static_shape([2]));
        let mut merge_const_node = ints_attr_node("Constant", vec![], vec![merge_const]);
        merge_const_node.attributes.insert(
            "value_ints".into(),
            Attribute::Ints(vec![num_experts as i64, fc1_out as i64]),
        );
        g.insert_node(merge_const_node);

        let merge_shape = g.create_named_value("merge_shape", DataType::Int64, static_shape([3]));
        let mut merge_concat = ints_attr_node(
            "Concat",
            vec![Some(merge_const), Some(trailing_shape)],
            vec![merge_shape],
        );
        merge_concat
            .attributes
            .insert("axis".into(), Attribute::Int(0));
        g.insert_node(merge_concat);

        let result = g.create_named_value(
            "result",
            DataType::Uint8,
            static_shape([num_experts, fc1_out, trailing]),
        );
        g.insert_node(ints_attr_node(
            "Reshape",
            vec![Some(transposed), Some(merge_shape)],
            vec![result],
        ));
        g.add_output(result);

        ConstantFolding.run(&mut g, &PassContext::new()).unwrap();
        DeadNodeElimination
            .run(&mut g, &PassContext::new())
            .unwrap();

        assert_eq!(
            g.num_nodes(),
            0,
            "the entire interleave chain must fold to a literal initializer"
        );
        let t = inline_const(&g, result).expect("result must be a literal initializer");
        assert_eq!(t.dims, vec![num_experts, fc1_out, trailing]);
        // Expert 0 rows: g0=[0,1,2] g1=[3,4,5] u0=[6,7,8] u1=[9,10,11].
        // Expert 1 rows: g0=[12,13,14] g1=[15,16,17] u0=[18,19,20] u1=[21,22,23].
        // Interleaved as [g0,u0,g1,u1] per expert.
        assert_eq!(
            t.data.as_slice(),
            vec![
                0, 1, 2, 6, 7, 8, 3, 4, 5, 9, 10, 11, //
                12, 13, 14, 18, 19, 20, 15, 16, 17, 21, 22, 23,
            ]
        );
        assert!(g.validate().is_ok());
    }
}
