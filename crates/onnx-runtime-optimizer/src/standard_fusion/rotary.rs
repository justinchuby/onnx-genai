//! Standard `ai.onnx::RotaryEmbedding` (opset 23) recognition and fusion.
//!
//! Recognizes:
//! - GPT-NeoX rotate-half (`interleaved=0`):
//!   - `Add(Mul(x, cos), Mul(Concat(Neg(x2), x1), sin))` where `(x1, x2)` come
//!     from `Split` or `Slice` on `x` (full-dim and partial `rotary_embedding_dim`)
//!   - Direct half-rotation `Concat(Sub(Mul(x1, cos), Mul(x2, sin)), Add(Mul(x1, sin), Mul(x2, cos)))`
//! - GPT-J interleaved (`interleaved=1`):
//!   - Even/odd strided `Slice` (`steps=[2]`) + `Sub`/`Add` + `Unsqueeze` + `Concat` + `Reshape`
//!   - `Reshape([..., half, 2])` + `Split`/`Slice`/`Gather` + `Sub`/`Add` + `Concat` + `Reshape`
//!
//! Traces `cos`/`sin` through shared upstream `Concat(c, c)`, `Tile`, `Unsqueeze`,
//! `Reshape`, constant duplicated halves, and `Gather(cache_2d, position_ids)`
//! without requiring exclusive ownership of those shared cache-preparation nodes
//! (so Q and K both fuse cleanly and `DeadNodeElimination` removes dead cache
//! adapters afterward).

use std::collections::{HashMap, HashSet};
use std::sync::LazyLock;

use onnx_runtime_ir::graph_rewrite::{PassContext, Result};
use onnx_runtime_ir::pattern::{Match, MatchSession};
use onnx_runtime_ir::{Attribute, DataType, Dim, Graph, Node, NodeId, ValueId};

use super::{
    OPSET_ROTARY_EMBEDDING, all_outputs_dtype, all_plain_default, apply_batch_replacements, has_op,
    insert_inline_initializer, is_plain_default_node, is_supported_float, make_standard_node,
    norm_axis, read_i64_vector, region_is_closed, slice_duplicated_const_half,
};
use crate::recognition::{RecognitionRule, capture_node, capture_value};

// ─── Declarative IR pattern rules ────────────────────────────────────────────

static ROPE_ROTATE_HALF_SPLIT: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardRotaryRotateHalfSplit",
        "(x, cos, sin, split_args:slots[0:*]) => {
            x1, x2 = Split(x, ...split_args)
            neg_x2 = Neg(x2)
            rot = Concat(neg_x2, x1)
            xc = Mul(x, cos) | Mul(cos, x)
            rs = Mul(rot, sin) | Mul(sin, rot)
            out = Add(xc, rs) | Add(rs, xc)
            return out
        }",
        "out",
    )
    .expect("built-in RotaryEmbedding(rotate-half split) rule must compile")
});

static ROPE_ROTATE_HALF_SLICE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardRotaryRotateHalfSlice",
        "(x, cos, sin, s1:slots[1:*], s2:slots[1:*]) => {
            x1 = Slice(x, ...s1)
            x2 = Slice(x, ...s2)
            neg_x2 = Neg(x2)
            rot = Concat(neg_x2, x1)
            xc = Mul(x, cos) | Mul(cos, x)
            rs = Mul(rot, sin) | Mul(sin, rot)
            out = Add(xc, rs) | Add(rs, xc)
            return out
        }",
        "out",
    )
    .expect("built-in RotaryEmbedding(rotate-half slice) rule must compile")
});

static ROPE_DIRECT_HALF_SPLIT: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardRotaryDirectHalfSplit",
        "(x, cos, sin, split_args:slots[0:*]) => {
            x1, x2 = Split(x, ...split_args)
            x1c = Mul(x1, cos) | Mul(cos, x1)
            x2s = Mul(x2, sin) | Mul(sin, x2)
            real = Sub(x1c, x2s)
            x1s = Mul(x1, sin) | Mul(sin, x1)
            x2c = Mul(x2, cos) | Mul(cos, x2)
            imag = Add(x1s, x2c) | Add(x2c, x1s)
            out = Concat(real, imag)
            return out
        }",
        "out",
    )
    .expect("built-in RotaryEmbedding(direct-half split) rule must compile")
});

static ROPE_DIRECT_HALF_SLICE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardRotaryDirectHalfSlice",
        "(x, cos, sin, s1:slots[1:*], s2:slots[1:*]) => {
            x1 = Slice(x, ...s1)
            x2 = Slice(x, ...s2)
            x1c = Mul(x1, cos) | Mul(cos, x1)
            x2s = Mul(x2, sin) | Mul(sin, x2)
            real = Sub(x1c, x2s)
            x1s = Mul(x1, sin) | Mul(sin, x1)
            x2c = Mul(x2, cos) | Mul(cos, x2)
            imag = Add(x1s, x2c) | Add(x2c, x1s)
            out = Concat(real, imag)
            return out
        }",
        "out",
    )
    .expect("built-in RotaryEmbedding(direct-half slice) rule must compile")
});

static ROPE_INTERLEAVED_SLICE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardRotaryInterleavedSlice",
        "(x, cos, sin, s1:slots[1:*], s2:slots[1:*], u1:slots[0:*], u2:slots[0:*], out_shape) => {
            x1 = Slice(x, ...s1)
            x2 = Slice(x, ...s2)
            x1c = Mul(x1, cos) | Mul(cos, x1)
            x2s = Mul(x2, sin) | Mul(sin, x2)
            real = Sub(x1c, x2s)
            x1s = Mul(x1, sin) | Mul(sin, x1)
            x2c = Mul(x2, cos) | Mul(cos, x2)
            imag = Add(x1s, x2c) | Add(x2c, x1s)
            ru = Unsqueeze(real, ...u1)
            iu = Unsqueeze(imag, ...u2)
            pairs = Concat(ru, iu)
            out = Reshape(pairs, out_shape)
            return out
        }",
        "out",
    )
    .expect("built-in RotaryEmbedding(interleaved slice) rule must compile")
});

static ROPE_INTERLEAVED_RESHAPE_SPLIT: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardRotaryInterleavedReshapeSplit",
        "(x, pair_shape, cos, sin, split_args:slots[0:*], out_shape) => {
            x_pairs = Reshape(x, pair_shape)
            x1, x2 = Split(x_pairs, ...split_args)
            x1c = Mul(x1, cos) | Mul(cos, x1)
            x2s = Mul(x2, sin) | Mul(sin, x2)
            real = Sub(x1c, x2s)
            x1s = Mul(x1, sin) | Mul(sin, x1)
            x2c = Mul(x2, cos) | Mul(cos, x2)
            imag = Add(x1s, x2c) | Add(x2c, x1s)
            pairs = Concat(real, imag)
            out = Reshape(pairs, out_shape)
            return out
        }",
        "out",
    )
    .expect("built-in RotaryEmbedding(interleaved reshape-split) rule must compile")
});

static ROPE_INTERLEAVED_RESHAPE_SPLIT_SQUEEZE: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardRotaryInterleavedReshapeSplitSqueeze",
        "(x, pair_shape, cos, sin, split_args:slots[0:*], sq1:slots[0:*], sq2:slots[0:*], u1:slots[0:*], u2:slots[0:*], out_shape) => {
            x_pairs = Reshape(x, pair_shape)
            x1_raw, x2_raw = Split(x_pairs, ...split_args)
            x1 = Squeeze(x1_raw, ...sq1)
            x2 = Squeeze(x2_raw, ...sq2)
            x1c = Mul(x1, cos) | Mul(cos, x1)
            x2s = Mul(x2, sin) | Mul(sin, x2)
            real = Sub(x1c, x2s)
            x1s = Mul(x1, sin) | Mul(sin, x1)
            x2c = Mul(x2, cos) | Mul(cos, x2)
            imag = Add(x1s, x2c) | Add(x2c, x1s)
            ru = Unsqueeze(real, ...u1)
            iu = Unsqueeze(imag, ...u2)
            pairs = Concat(ru, iu)
            out = Reshape(pairs, out_shape)
            return out
        }",
        "out",
    )
    .expect("built-in RotaryEmbedding(interleaved reshape-split-squeeze) rule must compile")
});

static ROPE_INTERLEAVED_RESHAPE_GATHER: LazyLock<RecognitionRule> = LazyLock::new(|| {
    RecognitionRule::parse(
        "StandardRotaryInterleavedReshapeGather",
        "(x, pair_shape, idx0, idx1, cos, sin, u1:slots[0:*], u2:slots[0:*], out_shape) => {
            x_pairs = Reshape(x, pair_shape)
            x1 = Gather(x_pairs, idx0)
            x2 = Gather(x_pairs, idx1)
            x1c = Mul(x1, cos) | Mul(cos, x1)
            x2s = Mul(x2, sin) | Mul(sin, x2)
            real = Sub(x1c, x2s)
            x1s = Mul(x1, sin) | Mul(sin, x1)
            x2c = Mul(x2, cos) | Mul(cos, x2)
            imag = Add(x1s, x2c) | Add(x2c, x1s)
            ru = Unsqueeze(real, ...u1)
            iu = Unsqueeze(imag, ...u2)
            pairs = Concat(ru, iu)
            out = Reshape(pairs, out_shape)
            return out
        }",
        "out",
    )
    .expect("built-in RotaryEmbedding(interleaved reshape-gather) rule must compile")
});

// ─── Slice / Split / Unsqueeze / Squeeze / Gather inspection helpers ─────────

#[derive(Clone, Copy, Debug)]
struct Slice1D {
    start: i64,
    end: i64,
    axis: usize,
    step: i64,
}

fn inspect_slice_1d(
    graph: &Graph,
    node: &Node,
    input_rank: usize,
    ctx: &PassContext,
) -> Option<Slice1D> {
    if !is_plain_default_node(node) || node.op_type != "Slice" {
        return None;
    }
    let (starts, ends, axes, steps) = if node.inputs().len() >= 3 {
        let starts = read_i64_vector(graph, node.inputs()[1]?, ctx)?;
        let ends = read_i64_vector(graph, node.inputs()[2]?, ctx)?;
        let axes = match node.inputs().get(3).copied().flatten() {
            Some(v) => read_i64_vector(graph, v, ctx)?,
            None => (0..starts.len() as i64).collect(),
        };
        let steps = match node.inputs().get(4).copied().flatten() {
            Some(v) => read_i64_vector(graph, v, ctx)?,
            None => vec![1; starts.len()],
        };
        (starts, ends, axes, steps)
    } else {
        // Legacy opset <= 9 attribute-based Slice.
        let starts = node.attr("starts")?.as_ints()?.to_vec();
        let ends = node.attr("ends")?.as_ints()?.to_vec();
        let axes = node
            .attr("axes")
            .and_then(Attribute::as_ints)
            .map(<[i64]>::to_vec)
            .unwrap_or_else(|| (0..starts.len() as i64).collect());
        let steps = vec![1; starts.len()];
        (starts, ends, axes, steps)
    };
    if starts.len() != 1 || ends.len() != 1 || axes.len() != 1 || steps.len() != 1 {
        return None;
    }
    let axis = norm_axis(axes[0], input_rank)?;
    Some(Slice1D {
        start: starts[0],
        end: ends[0],
        axis,
        step: steps[0],
    })
}

fn concat_axis(node: &Node, rank: usize) -> Option<usize> {
    if !is_plain_default_node(node) || node.op_type != "Concat" {
        return None;
    }
    let axis = node.attr("axis")?.as_int()?;
    norm_axis(axis, rank)
}

fn split_is_two_equal_halves(
    graph: &Graph,
    node: &Node,
    input_rank: usize,
    last_dim: usize,
    ctx: &PassContext,
) -> bool {
    if !is_plain_default_node(node) || node.op_type != "Split" || node.outputs().len() != 2 {
        return false;
    }
    let axis = node.attr("axis").and_then(Attribute::as_int).unwrap_or(0);
    if norm_axis(axis, input_rank) != Some(input_rank - 1) {
        return false;
    }
    if !last_dim.is_multiple_of(2) || last_dim == 0 {
        return false;
    }
    let half = (last_dim / 2) as i64;
    if let Some(split_attr) = node.attr("split").and_then(Attribute::as_ints) {
        return split_attr == [half, half];
    }
    if let Some(split_input) = node.inputs().get(1).copied().flatten() {
        return read_i64_vector(graph, split_input, ctx).is_some_and(|v| v == [half, half]);
    }
    if let Some(num_outputs) = node.attr("num_outputs").and_then(Attribute::as_int) {
        return num_outputs == 2;
    }
    // Equal split into 2 outputs on an even dimension.
    true
}

fn unsqueeze_axes(
    graph: &Graph,
    node: &Node,
    out_rank: usize,
    ctx: &PassContext,
) -> Option<Vec<usize>> {
    if !is_plain_default_node(node) || node.op_type != "Unsqueeze" {
        return None;
    }
    let raw = if let Some(attr) = node.attr("axes").and_then(Attribute::as_ints) {
        attr.to_vec()
    } else {
        read_i64_vector(graph, node.inputs().get(1).copied().flatten()?, ctx)?
    };
    raw.into_iter().map(|a| norm_axis(a, out_rank)).collect()
}

fn squeeze_axes(
    graph: &Graph,
    node: &Node,
    in_rank: usize,
    ctx: &PassContext,
) -> Option<Vec<usize>> {
    if !is_plain_default_node(node) || node.op_type != "Squeeze" {
        return None;
    }
    let raw = if let Some(attr) = node.attr("axes").and_then(Attribute::as_ints) {
        attr.to_vec()
    } else {
        let v = node.inputs().get(1).copied().flatten()?;
        read_i64_vector(graph, v, ctx)?
    };
    raw.into_iter().map(|a| norm_axis(a, in_rank)).collect()
}

fn slice_is_first_half(s: Slice1D, rank: usize, half: usize) -> bool {
    s.axis == rank - 1 && s.step == 1 && s.start == 0 && s.end == half as i64
}

fn slice_is_second_half(s: Slice1D, rank: usize, half: usize, full: usize) -> bool {
    s.axis == rank - 1
        && s.step == 1
        && s.start == half as i64
        && (s.end >= full as i64 || s.end == i64::MAX)
}

fn slice_is_even_odd(s1: Slice1D, s2: Slice1D, rank: usize, full: usize) -> bool {
    s1.axis == rank - 1
        && s2.axis == rank - 1
        && s1.step == 2
        && s2.step == 2
        && s1.start == 0
        && s2.start == 1
        && s1.end >= full as i64
        && s2.end >= full as i64
}

// ─── Rotary cache resolution ─────────────────────────────────────────────────

#[derive(Clone, Debug)]
enum CacheSource {
    /// Existing SSA value already in `[B, S, half]` (or `[max_pos, half]` with
    /// `position_ids`).
    Direct(ValueId),
    /// Existing 4-D value `[B, 1, S, half]` needing a single zero-copy
    /// `Squeeze(axis=1)` to become `[B, S, half]`.
    SqueezeAxis1(ValueId),
    /// Constant duplicated tensor sliced offline into `[B, S, half]`.
    InlineHalf {
        dtype: DataType,
        dims: Vec<usize>,
        data: Vec<u8>,
    },
}

#[derive(Clone, Debug)]
struct ResolvedRotaryCache {
    cos: CacheSource,
    sin: CacheSource,
    position_ids: Option<ValueId>,
}

/// Unwrap pure shape-broadcast adapters (`Unsqueeze` on singleton dims, or
/// singleton-inserting `Reshape`) to reach a `[B, S, width]` value if present.
fn unwrap_cache_to_3d(
    graph: &Graph,
    mut val: ValueId,
    expected_b: Dim,
    expected_s: Dim,
    expected_width: usize,
    ctx: &PassContext,
) -> ValueId {
    for _ in 0..4 {
        let Some(shape) = graph.value(val).tensor_shape() else {
            break;
        };
        if shape.len() == 3
            && shape[0] == expected_b
            && shape[1] == expected_s
            && shape[2].as_static() == Some(expected_width)
        {
            return val;
        }
        let Some(prod) = graph.value(val).producer() else {
            break;
        };
        let node = graph.node(prod);
        if !is_plain_default_node(node) {
            break;
        }
        match node.op_type.as_str() {
            "Unsqueeze" => {
                let Some(src) = node.inputs().first().copied().flatten() else {
                    break;
                };
                val = src;
            }
            "Reshape" => {
                let Some(src) = node.inputs().first().copied().flatten() else {
                    break;
                };
                let Some(src_shape) = graph.value(src).tensor_shape() else {
                    break;
                };
                // Only unwrap pure singleton-axis insertion/removal preserving
                // exact non-singleton dimensions in order.
                let non_one_src: Vec<Dim> = src_shape
                    .iter()
                    .copied()
                    .filter(|d| d.as_static() != Some(1))
                    .collect();
                let non_one_dst: Vec<Dim> = shape
                    .iter()
                    .copied()
                    .filter(|d| d.as_static() != Some(1))
                    .collect();
                if non_one_src == non_one_dst {
                    val = src;
                } else {
                    break;
                }
            }
            _ => break,
        }
        let _ = ctx;
    }
    val
}

/// Unwrap one level of duplication (`Concat(c, c, axis=-1)` or `Tile(c, [1,..,2])`)
/// if present, optionally peeling `Unsqueeze` around it.
fn unwrap_duplicated_half(
    graph: &Graph,
    mut val: ValueId,
    half: usize,
    ctx: &PassContext,
) -> Option<ValueId> {
    for _ in 0..4 {
        let shape = graph.value(val).tensor_shape()?;
        if shape.last().and_then(|d| d.as_static()) == Some(half) {
            return Some(val);
        }
        let prod = graph.value(val).producer()?;
        let node = graph.node(prod);
        if !is_plain_default_node(node) {
            return None;
        }
        match node.op_type.as_str() {
            "Concat" => {
                if concat_axis(node, shape.len()) != Some(shape.len() - 1) {
                    return None;
                }
                if let [Some(a), Some(b)] = node.inputs()
                    && a == b
                {
                    let a_shape = graph.value(*a).tensor_shape()?;
                    if a_shape.last().and_then(|d| d.as_static()) == Some(half) {
                        return Some(*a);
                    }
                }
                return None;
            }
            "Tile" => {
                let [Some(src), Some(repeats)] = node.inputs() else {
                    return None;
                };
                let reps = read_i64_vector(graph, *repeats, ctx)?;
                if reps.len() == shape.len()
                    && reps[..reps.len() - 1].iter().all(|&r| r == 1)
                    && *reps.last()? == 2
                {
                    let src_shape = graph.value(*src).tensor_shape()?;
                    if src_shape.last().and_then(|d| d.as_static()) == Some(half) {
                        return Some(*src);
                    }
                }
                return None;
            }
            "Unsqueeze" => {
                // Peel Unsqueeze on an earlier axis (not changing the last dim)
                // so `Unsqueeze(Concat(c, c))` is unwrapped seamlessly.
                let axes = unsqueeze_axes(graph, node, shape.len(), ctx)?;
                if axes.contains(&(shape.len() - 1)) {
                    return None;
                }
                val = node.inputs().first().copied().flatten()?;
            }
            "Reshape" => {
                let src = node.inputs().first().copied().flatten()?;
                let src_shape = graph.value(src).tensor_shape()?;
                if src_shape.last() != shape.last() {
                    return None;
                }
                let non_one_src: Vec<Dim> = src_shape
                    .iter()
                    .copied()
                    .filter(|d| d.as_static() != Some(1))
                    .collect();
                let non_one_dst: Vec<Dim> = shape
                    .iter()
                    .copied()
                    .filter(|d| d.as_static() != Some(1))
                    .collect();
                if non_one_src == non_one_dst {
                    val = src;
                } else {
                    return None;
                }
            }
            _ => return None,
        }
    }
    None
}

/// If `val` is produced by `Gather(cache_2d, position_ids, axis=0)` where
/// `cache_2d` is `[max_pos, half]` of `dtype` and `position_ids` is `[B, S]`
/// integer, return `(cache_2d, position_ids)`.
fn unwrap_gather_by_position_ids(
    graph: &Graph,
    val: ValueId,
    expected_b: Dim,
    expected_s: Dim,
    half: usize,
    dtype: DataType,
) -> Option<(ValueId, ValueId)> {
    let prod = graph.value(val).producer()?;
    let node = graph.node(prod);
    if !is_plain_default_node(node) || node.op_type != "Gather" {
        return None;
    }
    let axis = node.attr("axis").and_then(Attribute::as_int).unwrap_or(0);
    if axis != 0 {
        return None;
    }
    let [Some(cache), Some(pos_ids)] = node.inputs() else {
        return None;
    };
    let cache_val = graph.value(*cache);
    let pos_val = graph.value(*pos_ids);
    if cache_val.dtype() != dtype || !matches!(pos_val.dtype(), DataType::Int64 | DataType::Int32) {
        return None;
    }
    let cache_shape = cache_val.tensor_shape()?;
    let pos_shape = pos_val.tensor_shape()?;
    if cache_shape.len() != 2
        || cache_shape[1].as_static() != Some(half)
        || pos_shape.len() != 2
        || pos_shape[0] != expected_b
        || pos_shape[1] != expected_s
    {
        return None;
    }
    Some((*cache, *pos_ids))
}

/// Returns whether casting from `src_dtype` (already known nonnegative) to
/// `dst_dtype` preserves nonnegativity without overflowing or wrapping the sign
/// bit (e.g. `Uint32 -> Int64` is safe, whereas `Uint32 -> Int32` or
/// `Uint64 -> Int64` can wrap high-bit values to negative integers).
fn cast_preserves_nonnegative(src_dtype: DataType, dst_dtype: DataType) -> bool {
    use DataType::*;
    match src_dtype {
        Bool => matches!(
            dst_dtype,
            Bool | Uint8 | Uint16 | Uint32 | Uint64 | Int8 | Int16 | Int32 | Int64
        ),
        Uint8 => matches!(
            dst_dtype,
            Uint8 | Uint16 | Uint32 | Uint64 | Int16 | Int32 | Int64
        ),
        Uint16 => matches!(dst_dtype, Uint16 | Uint32 | Uint64 | Int32 | Int64),
        Uint32 => matches!(dst_dtype, Uint32 | Uint64 | Int64),
        Uint64 => matches!(dst_dtype, Uint64),
        Int8 => matches!(dst_dtype, Int8 | Int16 | Int32 | Int64),
        Int16 => matches!(dst_dtype, Int16 | Int32 | Int64),
        Int32 => matches!(dst_dtype, Int32 | Int64),
        Int64 => matches!(dst_dtype, Int64),
        _ => false,
    }
}

/// Prove that an integer index tensor `val` cannot contain negative values
/// (and when `upper_bound` is known for a constant tensor, stays in bounds).
/// Required before folding `Gather(cache, pos, axis=0)` into `RotaryEmbedding`
/// because ONNX `Gather` accepts negative indices whereas `RotaryEmbedding`
/// rejects negative `position_ids`.
fn is_provably_nonnegative_indices(
    graph: &Graph,
    val: ValueId,
    ctx: &PassContext,
    depth: usize,
) -> bool {
    if depth > 4 {
        return false;
    }
    let v = graph.value(val);
    if matches!(
        v.dtype(),
        DataType::Bool | DataType::Uint8 | DataType::Uint16 | DataType::Uint32 | DataType::Uint64
    ) {
        return true;
    }
    if let Some(elems) = read_all_i64_elements(graph, val, ctx) {
        return elems.iter().all(|&x| x >= 0);
    }
    let Some(prod) = v.producer() else {
        return false;
    };
    let node = graph.node(prod);
    if !is_plain_default_node(node) {
        return false;
    }
    match node.op_type.as_str() {
        "Range" => {
            let [Some(start), _, Some(delta)] = node.inputs() else {
                return false;
            };
            let s = read_i64_vector(graph, *start, ctx);
            let d = read_i64_vector(graph, *delta, ctx);
            matches!((s.as_deref(), d.as_deref()), (Some([s0]), Some([d0])) if *s0 >= 0 && *d0 > 0)
        }
        "Clip" => {
            let Some(min_val) = node.inputs().get(1).copied().flatten() else {
                return false;
            };
            read_i64_vector(graph, min_val, ctx).is_some_and(|m| m.len() == 1 && m[0] >= 0)
        }
        "Cast" => node.inputs().first().copied().flatten().is_some_and(|src| {
            cast_preserves_nonnegative(graph.value(src).dtype(), v.dtype())
                && is_provably_nonnegative_indices(graph, src, ctx, depth + 1)
        }),
        "ArgMax" | "ArgMin" | "NonZero" | "Shape" | "Size" => true,
        "Reshape" | "Unsqueeze" | "Squeeze" | "Slice" | "Expand" | "Tile" | "Identity"
        | "Transpose" => node
            .inputs()
            .first()
            .copied()
            .flatten()
            .is_some_and(|src| is_provably_nonnegative_indices(graph, src, ctx, depth + 1)),
        _ => false,
    }
}

/// Read all elements of a constant N-D Int64/Int32 tensor (from initializer or
/// `Constant` node) for nonnegativity verification.
fn read_all_i64_elements(graph: &Graph, value: ValueId, ctx: &PassContext) -> Option<Vec<i64>> {
    if graph.inputs().contains(&value) {
        return None;
    }
    let decode = |dtype: DataType, dims: &[usize], data: &[u8]| -> Option<Vec<i64>> {
        let numel = onnx_runtime_ir::checked_numel(dims)?;
        match dtype {
            DataType::Int64 => {
                if data.len() != numel.checked_mul(8)? {
                    return None;
                }
                data.chunks_exact(8)
                    .map(|c| Some(i64::from_le_bytes(c.try_into().ok()?)))
                    .collect()
            }
            DataType::Int32 => {
                if data.len() != numel.checked_mul(4)? {
                    return None;
                }
                data.chunks_exact(4)
                    .map(|c| Some(i64::from(i32::from_le_bytes(c.try_into().ok()?))))
                    .collect()
            }
            _ => None,
        }
    };
    if let Some(weight) = graph.initializers().get(&value) {
        return decode(
            weight.dtype(),
            weight.dims(),
            ctx.initializer_bytes(weight)?,
        );
    }
    let prod = graph.value(value).producer()?;
    let node = graph.node(prod);
    if !is_plain_default_node(node) || node.op_type != "Constant" {
        return None;
    }
    if let Some(Attribute::Tensor(tensor)) = node.attr("value") {
        return decode(tensor.dtype, &tensor.dims, &tensor.data);
    }
    None
}

#[derive(Clone, Copy, Debug)]
struct CacheSpec {
    x_is_4d: bool,
    has_trailing_unit_dim: bool,
    expected_b: Dim,
    expected_s: Dim,
    half: usize,
    dtype: DataType,
    needs_dedup: bool,
}

/// Prove that `cache_val`'s shape right-aligned against the `Mul` operand's
/// shape broadcasts along `[B, 1, S, width]` (for 4-D `X`) or `[B, S, width]`
/// (for 3-D `X`), never varying along the head axis `H` or broadcasting across
/// a non-unit batch dimension `B`.
fn cache_broadcast_aligns_with_rope(graph: &Graph, cache_val: ValueId, spec: CacheSpec) -> bool {
    let Some(c_shape) = graph.value(cache_val).tensor_shape() else {
        return false;
    };
    let expected_width = if spec.needs_dedup {
        spec.half * 2
    } else {
        spec.half
    };
    let base_rank = if spec.x_is_4d { 4 } else { 3 };
    let target_rank = base_rank + usize::from(spec.has_trailing_unit_dim);
    if c_shape.len() > target_rank {
        return false;
    }
    let mut aligned = vec![Dim::Static(1); target_rank];
    let offset = target_rank - c_shape.len();
    for (i, &d) in c_shape.iter().enumerate() {
        aligned[offset + i] = d;
    }
    if spec.has_trailing_unit_dim && aligned[base_rank].as_static() != Some(1) {
        return false;
    }
    if spec.x_is_4d {
        // [B, H, S, width]: batch == B, head == 1, seq == S, dim == expected_width.
        aligned[0] == spec.expected_b
            && aligned[1].as_static() == Some(1)
            && aligned[2] == spec.expected_s
            && aligned[3].as_static() == Some(expected_width)
    } else {
        // [B, S, width]: batch == B, seq == S, dim == expected_width.
        aligned[0] == spec.expected_b
            && aligned[1] == spec.expected_s
            && aligned[2].as_static() == Some(expected_width)
    }
}

fn resolve_single_cache_3d(
    graph: &Graph,
    val: ValueId,
    spec: CacheSpec,
    ctx: &PassContext,
) -> Option<CacheSource> {
    if graph.value(val).dtype() != spec.dtype {
        return None;
    }
    if spec.needs_dedup {
        if let Some(half_val) = unwrap_duplicated_half(graph, val, spec.half, ctx) {
            return resolve_single_cache_3d(
                graph,
                half_val,
                CacheSpec {
                    needs_dedup: false,
                    ..spec
                },
                ctx,
            );
        }
        // Fallback: constant duplicated tensor with identical halves.
        if let Some((c_dtype, c_dims, c_data)) =
            slice_duplicated_const_half(graph, val, spec.half, ctx)
            && c_dtype == spec.dtype
        {
            let target_dims = match c_dims.as_slice() {
                [b, s, h]
                    if Dim::Static(*b) == spec.expected_b
                        && Dim::Static(*s) == spec.expected_s
                        && *h == spec.half =>
                {
                    Some(vec![*b, *s, *h])
                }
                [b, 1, s, h]
                    if Dim::Static(*b) == spec.expected_b
                        && Dim::Static(*s) == spec.expected_s
                        && *h == spec.half =>
                {
                    Some(vec![*b, *s, *h])
                }
                _ => None,
            };
            if let Some(dims) = target_dims {
                return Some(CacheSource::InlineHalf {
                    dtype: c_dtype,
                    dims,
                    data: c_data,
                });
            }
        }
        return None;
    }

    let unwrapped =
        unwrap_cache_to_3d(graph, val, spec.expected_b, spec.expected_s, spec.half, ctx);
    if graph.value(unwrapped).dtype() != spec.dtype {
        return None;
    }
    let shape = graph.value(unwrapped).tensor_shape()?;
    if shape.len() == 3
        && shape[0] == spec.expected_b
        && shape[1] == spec.expected_s
        && shape[2].as_static() == Some(spec.half)
    {
        return Some(CacheSource::Direct(unwrapped));
    }
    if shape.len() == 4
        && shape[0] == spec.expected_b
        && shape[1].as_static() == Some(1)
        && shape[2] == spec.expected_s
        && shape[3].as_static() == Some(spec.half)
    {
        return Some(CacheSource::SqueezeAxis1(unwrapped));
    }
    None
}

fn resolve_rotary_cache(
    graph: &Graph,
    cos_val: ValueId,
    sin_val: ValueId,
    spec: CacheSpec,
    ctx: &PassContext,
) -> Option<ResolvedRotaryCache> {
    // Prove broadcast axis alignment at the original Mul operands BEFORE
    // peeling any Unsqueeze/Reshape adapters.
    if !cache_broadcast_aligns_with_rope(graph, cos_val, spec)
        || !cache_broadcast_aligns_with_rope(graph, sin_val, spec)
    {
        return None;
    }

    let cos_src = resolve_single_cache_3d(graph, cos_val, spec, ctx)?;
    let sin_src = resolve_single_cache_3d(graph, sin_val, spec, ctx)?;

    // Fold `Gather(cache_2d, position_ids, axis=0)` into RotaryEmbedding's 4th
    // input ONLY when both tables share identical shapes AND `position_ids` is
    // proven nonnegative (Gather accepts negative indices like -1, whereas
    // RotaryEmbedding rejects them). Otherwise keep the Gather nodes and feed
    // their 3-D outputs to RotaryEmbedding.
    if let (CacheSource::Direct(c3d), CacheSource::Direct(s3d)) = (&cos_src, &sin_src)
        && let (Some((c2d, pos_c)), Some((s2d, pos_s))) = (
            unwrap_gather_by_position_ids(
                graph,
                *c3d,
                spec.expected_b,
                spec.expected_s,
                spec.half,
                spec.dtype,
            ),
            unwrap_gather_by_position_ids(
                graph,
                *s3d,
                spec.expected_b,
                spec.expected_s,
                spec.half,
                spec.dtype,
            ),
        )
        && pos_c == pos_s
        && graph.value(c2d).tensor_shape() == graph.value(s2d).tensor_shape()
        && is_provably_nonnegative_indices(graph, pos_c, ctx, 0)
    {
        return Some(ResolvedRotaryCache {
            cos: CacheSource::Direct(c2d),
            sin: CacheSource::Direct(s2d),
            position_ids: Some(pos_c),
        });
    }

    Some(ResolvedRotaryCache {
        cos: cos_src,
        sin: sin_src,
        position_ids: None,
    })
}

// ─── Partial RoPE wrapper absorption ─────────────────────────────────────────

struct PartialRopeEnvelope {
    full_x: ValueId,
    full_out: ValueId,
    rotary_dim: usize,
    extra_nodes: Vec<NodeId>,
}

/// Check if a full-dim RoPE on `x_rot -> y_rot` is actually the rotated prefix
/// of a partial RoPE:
///   `x_rot = Slice(x, 0..R, axis=-1)` (or `x_rot, x_pass = Split(x, [R, D-R])`)
///   `x_pass = Slice(x, R..D, axis=-1)`
///   `full_out = Concat(y_rot, x_pass, axis=-1)`
/// with no escaping intermediate uses.
fn try_absorb_partial_rope(
    graph: &Graph,
    session: &MatchSession<'_>,
    core_nodes: &[NodeId],
    x_rot: ValueId,
    y_rot: ValueId,
    rot_dim: usize,
    ctx: &PassContext,
) -> Option<PartialRopeEnvelope> {
    if graph.value(y_rot).is_graph_output() {
        return None;
    }
    let y_consumers = graph.consumers(y_rot);
    if y_consumers.len() != 1 {
        return None;
    }
    let outer_concat_id = y_consumers[0];
    let outer_concat = graph.node(outer_concat_id);
    let [Some(first), Some(x_pass)] = outer_concat.inputs() else {
        return None;
    };
    if *first != y_rot {
        return None;
    }
    let [Some(full_out)] = outer_concat.outputs() else {
        return None;
    };
    let full_shape = graph.value(*full_out).tensor_shape()?;
    let rank = full_shape.len();
    if concat_axis(outer_concat, rank) != Some(rank - 1) {
        return None;
    }
    let full_head_dim = full_shape[rank - 1].as_static()?;
    if rot_dim == 0 || rot_dim >= full_head_dim || !rot_dim.is_multiple_of(2) {
        return None;
    }

    let x_rot_prod = graph.value(x_rot).producer()?;
    let x_pass_prod = graph.value(*x_pass).producer()?;
    if !is_plain_default_node(graph.node(x_rot_prod))
        || !is_plain_default_node(graph.node(x_pass_prod))
    {
        return None;
    }

    let (full_x, extra_nodes) = if x_rot_prod == x_pass_prod {
        // Split(x, [R, D-R], axis=-1) -> (x_rot, x_pass)
        let split = graph.node(x_rot_prod);
        if split.op_type != "Split" || split.outputs() != [Some(x_rot), Some(*x_pass)] {
            return None;
        }
        let axis = split.attr("axis").and_then(Attribute::as_int).unwrap_or(0);
        if norm_axis(axis, rank) != Some(rank - 1) {
            return None;
        }
        let full_x = split.inputs().first().copied().flatten()?;
        let x_shape = graph.value(full_x).tensor_shape()?;
        if x_shape != full_shape {
            return None;
        }
        (full_x, vec![x_rot_prod, outer_concat_id])
    } else {
        // Two Slice nodes on the same `full_x`.
        let s_rot = inspect_slice_1d(graph, graph.node(x_rot_prod), rank, ctx)?;
        let s_pass = inspect_slice_1d(graph, graph.node(x_pass_prod), rank, ctx)?;
        let full_x = graph.node(x_rot_prod).inputs().first().copied().flatten()?;
        if graph.node(x_pass_prod).inputs().first().copied().flatten() != Some(full_x) {
            return None;
        }
        let x_shape = graph.value(full_x).tensor_shape()?;
        if x_shape != full_shape {
            return None;
        }
        if s_rot.axis != rank - 1
            || s_rot.step != 1
            || s_rot.start != 0
            || s_rot.end != rot_dim as i64
            || s_pass.axis != rank - 1
            || s_pass.step != 1
            || s_pass.start != rot_dim as i64
            || s_pass.end < full_head_dim as i64
        {
            return None;
        }
        (full_x, vec![x_rot_prod, x_pass_prod, outer_concat_id])
    };

    let mut combined: Vec<NodeId> = core_nodes.to_vec();
    combined.extend_from_slice(&extra_nodes);
    if !region_is_closed(session, &combined, &[*full_out]) {
        return None;
    }

    Some(PartialRopeEnvelope {
        full_x,
        full_out: *full_out,
        rotary_dim: rot_dim,
        extra_nodes,
    })
}

// ─── Materializing planned RotaryEmbedding replacements ─────────────────────

struct PlannedRotary {
    nodes_to_remove: Vec<NodeId>,
    x: ValueId,
    out: ValueId,
    cache: ResolvedRotaryCache,
    interleaved: bool,
    num_heads: Option<i64>,
    rotary_embedding_dim: Option<i64>,
}

fn materialize_cache_source(
    graph: &mut Graph,
    src: CacheSource,
    squeezed_cache: &mut HashMap<ValueId, ValueId>,
    counter: &mut usize,
    emitted: &mut HashSet<NodeId>,
) -> ValueId {
    match src {
        CacheSource::Direct(v) => v,
        CacheSource::SqueezeAxis1(v) => {
            if let Some(&existing) = squeezed_cache.get(&v) {
                return existing;
            }
            let val = graph.value(v);
            let dtype = val.dtype();
            let shape = val.tensor_shape().unwrap().to_vec();
            let squeezed_shape = vec![shape[0], shape[2], shape[3]];
            let axes_name = format!("__std_fusion_rope_squeeze_axes_{counter}");
            *counter += 1;
            let axes_val = insert_inline_initializer(
                graph,
                axes_name,
                DataType::Int64,
                vec![1],
                1i64.to_le_bytes().to_vec(),
            );
            let out_val = graph.create_value(dtype, squeezed_shape);
            let squeeze = make_standard_node(
                "Squeeze",
                13,
                vec![Some(v), Some(axes_val)],
                vec![Some(out_val)],
                HashMap::new(),
            );
            let id = graph.insert_node(squeeze);
            emitted.insert(id);
            squeezed_cache.insert(v, out_val);
            out_val
        }
        CacheSource::InlineHalf { dtype, dims, data } => {
            let name = format!("__std_fusion_rope_cache_half_{counter}");
            *counter += 1;
            insert_inline_initializer(graph, name, dtype, dims, data)
        }
    }
}

fn apply_planned_rotaries(
    graph: &mut Graph,
    plans: Vec<PlannedRotary>,
    emitted: &mut HashSet<NodeId>,
) -> bool {
    if plans.is_empty() {
        return false;
    }
    let mut squeezed_cache = HashMap::new();
    let mut counter = 0usize;
    let mut replacements = Vec::with_capacity(plans.len());
    for plan in plans {
        let cos = materialize_cache_source(
            graph,
            plan.cache.cos,
            &mut squeezed_cache,
            &mut counter,
            emitted,
        );
        let sin = materialize_cache_source(
            graph,
            plan.cache.sin,
            &mut squeezed_cache,
            &mut counter,
            emitted,
        );
        let mut inputs = vec![Some(plan.x), Some(cos), Some(sin)];
        if let Some(pos) = plan.cache.position_ids {
            inputs.push(Some(pos));
        }
        let mut attrs = HashMap::new();
        if plan.interleaved {
            attrs.insert("interleaved".into(), Attribute::Int(1));
        }
        if let Some(nh) = plan.num_heads {
            attrs.insert("num_heads".into(), Attribute::Int(nh));
        }
        if let Some(rd) = plan.rotary_embedding_dim {
            attrs.insert("rotary_embedding_dim".into(), Attribute::Int(rd));
        }
        let fused = make_standard_node(
            "RotaryEmbedding",
            OPSET_ROTARY_EMBEDDING,
            inputs,
            vec![Some(plan.out)],
            attrs,
        );
        replacements.push((plan.nodes_to_remove, fused));
    }
    apply_batch_replacements(graph, replacements, emitted)
}

// ─── Validation per pattern variant ──────────────────────────────────────────

#[derive(Clone, Copy)]
enum RopeVariant {
    RotateHalfSplit,
    RotateHalfSlice,
    DirectHalfSplit,
    DirectHalfSlice,
    InterleavedSlice,
    InterleavedReshapeSplit { squeezed: bool },
    InterleavedReshapeGather,
}

fn build_rotary_plan(
    graph: &Graph,
    session: &MatchSession<'_>,
    matched: &Match<'_>,
    variant: RopeVariant,
    ctx: &PassContext,
) -> Result<Option<PlannedRotary>> {
    let nodes = matched.nodes();
    if !all_plain_default(graph, nodes) {
        return Ok(None);
    }
    let x_rot = capture_value(matched, "x")?;
    let cos_val = capture_value(matched, "cos")?;
    let sin_val = capture_value(matched, "sin")?;
    let y_rot = capture_value(matched, "out")?;

    let dtype = graph.value(x_rot).dtype();
    if !is_supported_float(dtype)
        || graph.value(y_rot).dtype() != dtype
        || !all_outputs_dtype(graph, nodes, dtype)
    {
        return Ok(None);
    }

    let Some(x_rot_shape) = graph.value(x_rot).tensor_shape() else {
        return Ok(None);
    };
    let rank = x_rot_shape.len();
    if rank != 4 && rank != 3 {
        return Ok(None);
    }
    let Some(rot_dim) = x_rot_shape[rank - 1].as_static() else {
        return Ok(None);
    };
    if rot_dim == 0 || !rot_dim.is_multiple_of(2) {
        return Ok(None);
    }
    let half = rot_dim / 2;

    // Validate the variant-specific split/slice/concat/reshape geometry.
    let (interleaved, needs_dedup) = match variant {
        RopeVariant::RotateHalfSplit => {
            let split_node = graph.node(capture_node(matched, "x1")?);
            let concat_node = graph.node(capture_node(matched, "rot")?);
            if !split_is_two_equal_halves(graph, split_node, rank, rot_dim, ctx)
                || concat_axis(concat_node, rank) != Some(rank - 1)
            {
                return Ok(None);
            }
            (false, true)
        }
        RopeVariant::RotateHalfSlice => {
            let s1 = inspect_slice_1d(graph, graph.node(capture_node(matched, "x1")?), rank, ctx);
            let s2 = inspect_slice_1d(graph, graph.node(capture_node(matched, "x2")?), rank, ctx);
            let concat_node = graph.node(capture_node(matched, "rot")?);
            let (Some(s1), Some(s2)) = (s1, s2) else {
                return Ok(None);
            };
            if !slice_is_first_half(s1, rank, half)
                || !slice_is_second_half(s2, rank, half, rot_dim)
                || concat_axis(concat_node, rank) != Some(rank - 1)
            {
                return Ok(None);
            }
            (false, true)
        }
        RopeVariant::DirectHalfSplit => {
            let split_node = graph.node(capture_node(matched, "x1")?);
            let concat_node = graph.node(capture_node(matched, "out")?);
            if !split_is_two_equal_halves(graph, split_node, rank, rot_dim, ctx)
                || concat_axis(concat_node, rank) != Some(rank - 1)
            {
                return Ok(None);
            }
            (false, false)
        }
        RopeVariant::DirectHalfSlice => {
            let s1 = inspect_slice_1d(graph, graph.node(capture_node(matched, "x1")?), rank, ctx);
            let s2 = inspect_slice_1d(graph, graph.node(capture_node(matched, "x2")?), rank, ctx);
            let concat_node = graph.node(capture_node(matched, "out")?);
            let (Some(s1), Some(s2)) = (s1, s2) else {
                return Ok(None);
            };
            if !slice_is_first_half(s1, rank, half)
                || !slice_is_second_half(s2, rank, half, rot_dim)
                || concat_axis(concat_node, rank) != Some(rank - 1)
            {
                return Ok(None);
            }
            (false, false)
        }
        RopeVariant::InterleavedSlice => {
            let s1 = inspect_slice_1d(graph, graph.node(capture_node(matched, "x1")?), rank, ctx);
            let s2 = inspect_slice_1d(graph, graph.node(capture_node(matched, "x2")?), rank, ctx);
            let (Some(s1), Some(s2)) = (s1, s2) else {
                return Ok(None);
            };
            if !slice_is_even_odd(s1, s2, rank, rot_dim) {
                return Ok(None);
            }
            let u1 = unsqueeze_axes(
                graph,
                graph.node(capture_node(matched, "ru")?),
                rank + 1,
                ctx,
            );
            let u2 = unsqueeze_axes(
                graph,
                graph.node(capture_node(matched, "iu")?),
                rank + 1,
                ctx,
            );
            let pairs_concat = graph.node(capture_node(matched, "pairs")?);
            if u1.as_deref() != Some(&[rank])
                || u2.as_deref() != Some(&[rank])
                || concat_axis(pairs_concat, rank + 1) != Some(rank)
                || graph.value(y_rot).tensor_shape() != Some(x_rot_shape)
            {
                return Ok(None);
            }
            (true, false)
        }
        RopeVariant::InterleavedReshapeSplit { squeezed } => {
            let x_pairs = capture_value(matched, "x_pairs")?;
            let Some(pairs_shape) = graph.value(x_pairs).tensor_shape() else {
                return Ok(None);
            };
            if pairs_shape.len() != rank + 1
                || pairs_shape[..rank - 1] != x_rot_shape[..rank - 1]
                || pairs_shape[rank - 1].as_static() != Some(half)
                || pairs_shape[rank].as_static() != Some(2)
            {
                return Ok(None);
            }
            let split_node = graph.node(capture_node(
                matched,
                if squeezed { "x1_raw" } else { "x1" },
            )?);
            if !split_is_two_equal_halves(graph, split_node, rank + 1, 2, ctx) {
                return Ok(None);
            }
            if squeezed {
                let sq1 = squeeze_axes(
                    graph,
                    graph.node(capture_node(matched, "x1")?),
                    rank + 1,
                    ctx,
                );
                let sq2 = squeeze_axes(
                    graph,
                    graph.node(capture_node(matched, "x2")?),
                    rank + 1,
                    ctx,
                );
                let u1 = unsqueeze_axes(
                    graph,
                    graph.node(capture_node(matched, "ru")?),
                    rank + 1,
                    ctx,
                );
                let u2 = unsqueeze_axes(
                    graph,
                    graph.node(capture_node(matched, "iu")?),
                    rank + 1,
                    ctx,
                );
                if sq1.as_deref() != Some(&[rank])
                    || sq2.as_deref() != Some(&[rank])
                    || u1.as_deref() != Some(&[rank])
                    || u2.as_deref() != Some(&[rank])
                {
                    return Ok(None);
                }
            }
            let pairs_concat = graph.node(capture_node(matched, "pairs")?);
            if concat_axis(pairs_concat, rank + 1) != Some(rank)
                || graph.value(y_rot).tensor_shape() != Some(x_rot_shape)
            {
                return Ok(None);
            }
            (true, false)
        }
        RopeVariant::InterleavedReshapeGather => {
            let x_pairs = capture_value(matched, "x_pairs")?;
            let Some(pairs_shape) = graph.value(x_pairs).tensor_shape() else {
                return Ok(None);
            };
            if pairs_shape.len() != rank + 1
                || pairs_shape[..rank - 1] != x_rot_shape[..rank - 1]
                || pairs_shape[rank - 1].as_static() != Some(half)
                || pairs_shape[rank].as_static() != Some(2)
            {
                return Ok(None);
            }
            let g0 = graph.node(capture_node(matched, "x1")?);
            let g1 = graph.node(capture_node(matched, "x2")?);
            let axis0 = g0.attr("axis").and_then(Attribute::as_int).unwrap_or(0);
            let axis1 = g1.attr("axis").and_then(Attribute::as_int).unwrap_or(0);
            if norm_axis(axis0, rank + 1) != Some(rank) || norm_axis(axis1, rank + 1) != Some(rank)
            {
                return Ok(None);
            }
            let idx0 = read_i64_vector(graph, capture_value(matched, "idx0")?, ctx);
            let idx1 = read_i64_vector(graph, capture_value(matched, "idx1")?, ctx);
            if idx0.as_deref() != Some(&[0]) || idx1.as_deref() != Some(&[1]) {
                return Ok(None);
            }
            let u1 = unsqueeze_axes(
                graph,
                graph.node(capture_node(matched, "ru")?),
                rank + 1,
                ctx,
            );
            let u2 = unsqueeze_axes(
                graph,
                graph.node(capture_node(matched, "iu")?),
                rank + 1,
                ctx,
            );
            let pairs_concat = graph.node(capture_node(matched, "pairs")?);
            if u1.as_deref() != Some(&[rank])
                || u2.as_deref() != Some(&[rank])
                || concat_axis(pairs_concat, rank + 1) != Some(rank)
                || graph.value(y_rot).tensor_shape() != Some(x_rot_shape)
            {
                return Ok(None);
            }
            (true, false)
        }
    };

    // Determine (B, S) and optional 3D num_heads.
    let (batch_dim, seq_dim, num_heads) = if rank == 4 {
        // [B, H, S, D]
        (x_rot_shape[0], x_rot_shape[2], None)
    } else {
        // [B, S, hidden] -> single-head 3D RotaryEmbedding requires num_heads=1.
        (x_rot_shape[0], x_rot_shape[1], Some(1i64))
    };

    let has_trailing_unit_dim = matches!(
        variant,
        RopeVariant::InterleavedReshapeSplit { squeezed: false }
    );
    let Some(cache) = resolve_rotary_cache(
        graph,
        cos_val,
        sin_val,
        CacheSpec {
            x_is_4d: rank == 4,
            has_trailing_unit_dim,
            expected_b: batch_dim,
            expected_s: seq_dim,
            half,
            dtype,
            needs_dedup,
        },
        ctx,
    ) else {
        return Ok(None);
    };

    // Attempt to absorb a surrounding partial-RoPE Slice/Split + Concat.
    let (final_x, final_out, rotary_embedding_dim, mut nodes_to_remove) = if let Some(env) =
        try_absorb_partial_rope(graph, session, nodes, x_rot, y_rot, rot_dim, ctx)
    {
        let mut all = nodes.to_vec();
        all.extend(env.extra_nodes);
        (env.full_x, env.full_out, Some(env.rotary_dim as i64), all)
    } else {
        (x_rot, y_rot, None, nodes.to_vec())
    };
    nodes_to_remove.sort_unstable();
    nodes_to_remove.dedup();

    Ok(Some(PlannedRotary {
        nodes_to_remove,
        x: final_x,
        out: final_out,
        cache,
        interleaved,
        num_heads,
        rotary_embedding_dim,
    }))
}

pub(super) fn fuse_rotary_embedding(
    graph: &mut Graph,
    ctx: &PassContext,
    emitted: &mut HashSet<NodeId>,
) -> Result<bool> {
    if !has_op(graph, "Mul") || (!has_op(graph, "Add") && !has_op(graph, "Sub")) {
        return Ok(false);
    }
    let mut changed = false;

    let rules: &[(&RecognitionRule, RopeVariant)] = &[
        (&ROPE_ROTATE_HALF_SPLIT, RopeVariant::RotateHalfSplit),
        (&ROPE_ROTATE_HALF_SLICE, RopeVariant::RotateHalfSlice),
        (&ROPE_DIRECT_HALF_SPLIT, RopeVariant::DirectHalfSplit),
        (&ROPE_DIRECT_HALF_SLICE, RopeVariant::DirectHalfSlice),
        (&ROPE_INTERLEAVED_SLICE, RopeVariant::InterleavedSlice),
        (
            &ROPE_INTERLEAVED_RESHAPE_SPLIT_SQUEEZE,
            RopeVariant::InterleavedReshapeSplit { squeezed: true },
        ),
        (
            &ROPE_INTERLEAVED_RESHAPE_SPLIT,
            RopeVariant::InterleavedReshapeSplit { squeezed: false },
        ),
        (
            &ROPE_INTERLEAVED_RESHAPE_GATHER,
            RopeVariant::InterleavedReshapeGather,
        ),
    ];

    for &(rule, variant) in rules {
        let plans = {
            let session = MatchSession::new(graph)?;
            let mut claimed = HashSet::new();
            let mut plans = Vec::new();
            for (_anchor, matched) in rule.candidates(&session)? {
                if matched.nodes().iter().any(|n| claimed.contains(n)) {
                    continue;
                }
                let Some(plan) = build_rotary_plan(graph, &session, &matched, variant, ctx)? else {
                    continue;
                };
                if plan.nodes_to_remove.iter().any(|n| claimed.contains(n)) {
                    continue;
                }
                claimed.extend(plan.nodes_to_remove.iter().copied());
                plans.push(plan);
            }
            plans
        };
        if apply_planned_rotaries(graph, plans, emitted) {
            changed = true;
        }
    }

    Ok(changed)
}
