//! Lowering for ONNX Sequence ops and PyTorch sequence-producing / sequence-consuming ATen ops.
//!
//! Keeps the variadic ONNX `Split` fast path whenever FX metadata declares a statically known
//! `AsTensors` output tuple, and emits first-class ONNX `Sequence<Tensor>` container ops
//! (`SplitToSequence`, `SequenceConstruct`, `SequenceAt`, `ConcatFromSequence`, `SequenceEmpty`,
//! `SequenceInsert`, `SequenceErase`, `SequenceLength`) when a value flows as a dynamic sequence.

use onnx_runtime_ir::{Attribute, DataType, ValueId};

use crate::error::Result;
use crate::ops::{DispatchOutcome, LoweringCtx};
use crate::promotion::{PromotionKind, PromotionOperand, promote_operands};
use crate::schema::{Argument, SymIntArgument};

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        // Sequence container & Python sequence ops
        "operator.getitem"
            | "builtins.getitem"
            | "_operator.getitem"
            | "aten.getitem"
            | "aten.__getitem__.t"
            | "aten.__getitem__.default"
            | "operator.len"
            | "builtins.len"
            | "aten.len.Tensor"
            | "aten.len.t"
            | "prim.ListConstruct"
            | "aten.list_construct"
            | "sequence.empty"
            | "sequence.construct"
            | "sequence.insert"
            | "sequence.erase"
            | "sequence.at"
            | "sequence.length"
            | "aten.append.t"
            | "aten.insert.t"
            | "aten.pop.t"
            | "aten.delete.t"
            // Sequence-producing / consuming ATen ops
            | "aten.cat.default"
            | "aten.concat.default"
            | "aten.concatenate.default"
            | "aten.stack.default"
            | "aten.hstack.default"
            | "aten.vstack.default"
            | "aten.dstack.default"
            | "aten.column_stack.default"
            | "aten.row_stack.default"
            | "aten.split.Tensor"
            | "aten.split.default"
            | "aten.split.sizes"
            | "aten.split_with_sizes.default"
            | "aten.unsafe_split.Tensor"
            | "aten.unsafe_split_with_sizes.default"
            | "aten.chunk.default"
            | "aten.unsafe_chunk.default"
            | "aten.unbind.int"
            | "aten.tensor_split.sections"
            | "aten.tensor_split.indices"
            | "aten.tensor_split.tensor_indices_or_sections"
            | "aten.hsplit.int"
            | "aten.hsplit.array"
            | "aten.vsplit.int"
            | "aten.vsplit.array"
            | "aten.dsplit.int"
            | "aten.dsplit.array"
            | "aten.atleast_1d.Sequence"
            | "aten.atleast_2d.Sequence"
            | "aten.atleast_3d.Sequence"
            | "aten.repeat_interleave.Tensor"
    )
}

pub fn try_lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Option<DispatchOutcome> {
    if !supports(target) {
        return None;
    }
    Some(lower(ctx, target).into())
}

fn lower(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    match target {
        "sequence.empty" => {
            let dt = ctx.opt_dtype_arg("dtype", 0)?.unwrap_or(DataType::Float32);
            Ok(vec![ctx.builder.sequence_empty(dt)])
        }
        "prim.ListConstruct" | "aten.list_construct" | "sequence.construct" => {
            let items = collect_construct_items(ctx)?;
            if items.is_empty() {
                let dt = ctx.opt_dtype_arg("dtype", 0)?.unwrap_or(DataType::Float32);
                Ok(vec![ctx.builder.sequence_empty(dt)])
            } else {
                let promoted = promote_tensor_list(ctx, &items)?;
                let dt = ctx.builder.dtype(promoted[0]);
                Ok(vec![ctx.builder.sequence_construct(&promoted, dt)])
            }
        }
        "operator.getitem"
        | "builtins.getitem"
        | "_operator.getitem"
        | "aten.getitem"
        | "aten.__getitem__.t"
        | "aten.__getitem__.default"
        | "sequence.at" => lower_getitem(ctx),
        "operator.len" | "builtins.len" | "aten.len.Tensor" | "aten.len.t" | "sequence.length" => {
            lower_len(ctx)
        }
        "aten.append.t" | "aten.insert.t" | "sequence.insert" => lower_insert(ctx, target),
        "aten.pop.t" | "aten.delete.t" | "sequence.erase" => lower_erase(ctx, target),

        // Cat / stack family
        "aten.cat.default" | "aten.concat.default" | "aten.concatenate.default" => {
            let dim = ctx.int_arg("dim", 1, Some(0))?;
            if let Some(seq) = try_sequence_input(ctx, "tensors", 0) {
                return Ok(vec![ctx.builder.concat_from_sequence(seq, dim, false)]);
            }
            let tensors = ctx.tensor_list_arg("tensors", 0)?;
            let promoted = promote_tensor_list(ctx, &tensors)?;
            let adj_dim = if promoted.first().is_some_and(|&v| ctx.builder.is_complex(v)) && dim < 0
            {
                dim - 1
            } else {
                dim
            };
            let out = ctx.builder.concat(&promoted, adj_dim);
            if promoted.first().is_some_and(|&v| ctx.builder.is_complex(v)) {
                ctx.builder.mark_complex(out);
            }
            Ok(vec![out])
        }
        "aten.stack.default" => {
            let dim = ctx.int_arg("dim", 1, Some(0))?;
            if let Some(seq) = try_sequence_input(ctx, "tensors", 0) {
                return Ok(vec![ctx.builder.concat_from_sequence(seq, dim, true)]);
            }
            let tensors = ctx.tensor_list_arg("tensors", 0)?;
            let promoted = promote_tensor_list(ctx, &tensors)?;
            let adj_dim = if promoted.first().is_some_and(|&v| ctx.builder.is_complex(v)) && dim < 0
            {
                dim - 1
            } else {
                dim
            };
            let unsqueezed: Vec<ValueId> = promoted
                .iter()
                .map(|&v| ctx.builder.unsqueeze(v, &[adj_dim]))
                .collect();
            let out = ctx.builder.concat(&unsqueezed, adj_dim);
            if promoted.first().is_some_and(|&v| ctx.builder.is_complex(v)) {
                ctx.builder.mark_complex(out);
            }
            Ok(vec![out])
        }
        "aten.hstack.default" => {
            if let Some(seq) = try_sequence_input(ctx, "tensors", 0) {
                let rank = ctx
                    .builder
                    .sequence_info(seq)
                    .and_then(|i| i.elem_shape.as_ref().map(Vec::len))
                    .unwrap_or(1);
                let axis = if rank <= 1 { 0 } else { 1 };
                return Ok(vec![ctx.builder.concat_from_sequence(seq, axis, false)]);
            }
            let tensors = ctx.tensor_list_arg("tensors", 0)?;
            let promoted = promote_tensor_list(ctx, &tensors)?;
            let prepped: Vec<ValueId> = promoted
                .into_iter()
                .map(|v| atleast_nd(ctx, v, 1))
                .collect();
            let axis = if prepped
                .first()
                .and_then(|&v| ctx.builder.rank(v))
                .unwrap_or(1)
                <= 1
            {
                0
            } else {
                1
            };
            Ok(vec![ctx.builder.concat(&prepped, axis)])
        }
        "aten.vstack.default" | "aten.row_stack.default" => {
            if let Some(seq) = try_sequence_input(ctx, "tensors", 0) {
                return Ok(vec![ctx.builder.concat_from_sequence(seq, 0, false)]);
            }
            let tensors = ctx.tensor_list_arg("tensors", 0)?;
            let promoted = promote_tensor_list(ctx, &tensors)?;
            let prepped: Vec<ValueId> = promoted
                .into_iter()
                .map(|v| atleast_nd(ctx, v, 2))
                .collect();
            Ok(vec![ctx.builder.concat(&prepped, 0)])
        }
        "aten.dstack.default" => {
            if let Some(seq) = try_sequence_input(ctx, "tensors", 0) {
                return Ok(vec![ctx.builder.concat_from_sequence(seq, 2, false)]);
            }
            let tensors = ctx.tensor_list_arg("tensors", 0)?;
            let promoted = promote_tensor_list(ctx, &tensors)?;
            let prepped: Vec<ValueId> = promoted
                .into_iter()
                .map(|v| atleast_nd(ctx, v, 3))
                .collect();
            Ok(vec![ctx.builder.concat(&prepped, 2)])
        }
        "aten.column_stack.default" => {
            let tensors = ctx.tensor_list_arg("tensors", 0)?;
            let promoted = promote_tensor_list(ctx, &tensors)?;
            let prepped: Vec<ValueId> = promoted
                .into_iter()
                .map(|v| match ctx.builder.rank(v) {
                    Some(0) => ctx.builder.unsqueeze(v, &[0, 1]),
                    Some(1) => ctx.builder.unsqueeze(v, &[1]),
                    _ => v,
                })
                .collect();
            Ok(vec![ctx.builder.concat(&prepped, 1)])
        }

        // Split / chunk / unbind / tensor_split family
        "aten.split.Tensor" | "aten.split.default" | "aten.unsafe_split.Tensor" => {
            lower_split_size(ctx)
        }
        "aten.split.sizes"
        | "aten.split_with_sizes.default"
        | "aten.unsafe_split_with_sizes.default" => lower_split_with_sizes(ctx),
        "aten.chunk.default" | "aten.unsafe_chunk.default" => lower_chunk(ctx),
        "aten.unbind.int" => lower_unbind(ctx),
        "aten.tensor_split.sections" => {
            let x = ctx.tensor_arg("self", 0)?;
            let sections = ctx.int_arg("sections", 1, None)?;
            let dim = ctx.int_arg("dim", 2, Some(0))?;
            lower_tensor_split_sections(ctx, x, sections, dim)
        }
        "aten.tensor_split.indices" => {
            let x = ctx.tensor_arg("self", 0)?;
            let indices = ctx.opt_ints_arg("indices", 1)?.unwrap_or_default();
            let dim = ctx.int_arg("dim", 2, Some(0))?;
            lower_tensor_split_indices(ctx, x, &indices, dim)
        }
        "aten.tensor_split.tensor_indices_or_sections" => lower_tensor_split_tensor(ctx),
        "aten.hsplit.int" => {
            let x = ctx.tensor_arg("self", 0)?;
            let sections = ctx.int_arg("sections", 1, None)?;
            let dim = if ctx.builder.rank(x) == Some(1) { 0 } else { 1 };
            lower_tensor_split_sections(ctx, x, sections, dim)
        }
        "aten.hsplit.array" => {
            let x = ctx.tensor_arg("self", 0)?;
            let indices = ctx.opt_ints_arg("indices", 1)?.unwrap_or_default();
            let dim = if ctx.builder.rank(x) == Some(1) { 0 } else { 1 };
            lower_tensor_split_indices(ctx, x, &indices, dim)
        }
        "aten.vsplit.int" => {
            let x = ctx.tensor_arg("self", 0)?;
            let sections = ctx.int_arg("sections", 1, None)?;
            lower_tensor_split_sections(ctx, x, sections, 0)
        }
        "aten.vsplit.array" => {
            let x = ctx.tensor_arg("self", 0)?;
            let indices = ctx.opt_ints_arg("indices", 1)?.unwrap_or_default();
            lower_tensor_split_indices(ctx, x, &indices, 0)
        }
        "aten.dsplit.int" => {
            let x = ctx.tensor_arg("self", 0)?;
            let sections = ctx.int_arg("sections", 1, None)?;
            lower_tensor_split_sections(ctx, x, sections, 2)
        }
        "aten.dsplit.array" => {
            let x = ctx.tensor_arg("self", 0)?;
            let indices = ctx.opt_ints_arg("indices", 1)?.unwrap_or_default();
            lower_tensor_split_indices(ctx, x, &indices, 2)
        }

        // atleast_*d.Sequence
        "aten.atleast_1d.Sequence" => lower_atleast_sequence(ctx, 1),
        "aten.atleast_2d.Sequence" => lower_atleast_sequence(ctx, 2),
        "aten.atleast_3d.Sequence" => lower_atleast_sequence(ctx, 3),

        // repeat_interleave.Tensor (variable per-element repeats)
        "aten.repeat_interleave.Tensor" => lower_repeat_interleave_tensor(ctx),

        _ => unreachable!(),
    }
}

/// Whether the FX node output expects a statically-known tuple (`AsTensors`) rather than a
/// single `Sequence` value.
fn static_tuple_output_count(ctx: &LoweringCtx<'_, '_>) -> Option<usize> {
    if ctx.node.outputs.len() == 1
        && let Argument::AsTensors(list) = &ctx.node.outputs[0]
    {
        return Some(list.len());
    }
    if ctx.node.outputs.len() > 1 {
        return Some(ctx.node.outputs.len());
    }
    None
}

/// Check if argument `(name, pos)` resolves to a tracked ONNX `Sequence` value.
fn try_sequence_input(ctx: &LoweringCtx<'_, '_>, name: &str, pos: usize) -> Option<ValueId> {
    let arg = ctx.find_arg(name, pos)?;
    let fx_name = arg.as_tensor_name()?;
    let &val = ctx.env.get(fx_name)?;
    ctx.builder.is_sequence(val).then_some(val)
}

fn collect_construct_items(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    if ctx.node.inputs.is_empty() {
        return Ok(Vec::new());
    }
    if ctx.node.inputs.len() == 1
        && matches!(
            ctx.node.inputs[0].arg,
            Argument::AsTensors(_) | Argument::AsOptionalTensors(_)
        )
    {
        return ctx.tensor_list_arg(&ctx.node.inputs[0].name, 0);
    }
    let mut items = Vec::with_capacity(ctx.node.inputs.len());
    for named in &ctx.node.inputs {
        if matches!(named.arg, Argument::AsScalarType(_) | Argument::AsNone(_)) {
            continue;
        }
        items.push(ctx.arg_to_tensor(&named.arg, &named.name)?);
    }
    Ok(items)
}

fn lower_getitem(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let container_arg = ctx
        .find_arg("self", 0)
        .or_else(|| ctx.find_arg("a", 0))
        .ok_or_else(|| ctx.err("getitem missing container argument"))?;
    let idx_arg = ctx
        .find_arg("i", 1)
        .or_else(|| ctx.find_arg("b", 1))
        .or_else(|| ctx.find_arg("index", 1))
        .ok_or_else(|| ctx.err("getitem missing index argument"))?;

    // Static tensor list: direct compile-time selection when index is static,
    // or SequenceConstruct + SequenceAt when index is dynamic.
    if let Argument::AsTensors(list) = container_arg {
        let items: Vec<ValueId> = list
            .iter()
            .map(|t| ctx.resolve_tensor_name(&t.name))
            .collect::<Result<_>>()?;
        if items.is_empty() {
            return Err(ctx.err("getitem cannot index into an empty tensor list"));
        }
        if let Some(static_idx) = extract_static_int(ctx, idx_arg) {
            let n = items.len() as i64;
            let norm = if static_idx < 0 {
                static_idx + n
            } else {
                static_idx
            };
            if norm < 0 || norm >= n {
                return Err(ctx.err(format!(
                    "getitem index {static_idx} is out of bounds for list of length {n}"
                )));
            }
            return Ok(vec![items[norm as usize]]);
        }
        let promoted = promote_tensor_list(ctx, &items)?;
        let dt = ctx.builder.dtype(promoted[0]);
        let seq = ctx.builder.sequence_construct(&promoted, dt);
        let idx_val = ctx.arg_to_tensor(idx_arg, "index")?;
        return Ok(vec![ctx.builder.sequence_at(seq, idx_val)]);
    }

    let container = ctx.arg_to_tensor(container_arg, "self")?;
    let idx_val = ctx.arg_to_tensor(idx_arg, "index")?;
    if ctx.builder.is_sequence(container) {
        return Ok(vec![ctx.builder.sequence_at(container, idx_val)]);
    }
    // Tensor indexing fallback: Gather along axis 0.
    let idx_i64 = ctx.builder.cast(idx_val, DataType::Int64);
    Ok(vec![ctx.builder.gather(container, idx_i64, 0)])
}

fn lower_len(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let arg = ctx
        .find_arg("self", 0)
        .or_else(|| ctx.find_arg("a", 0))
        .ok_or_else(|| ctx.err("len missing container argument"))?;
    if let Argument::AsTensors(list) = arg {
        return Ok(vec![ctx.builder.const_i64(list.len() as i64)]);
    }
    let val = ctx.arg_to_tensor(arg, "self")?;
    if ctx.builder.is_sequence(val) {
        return Ok(vec![ctx.builder.sequence_length(val)]);
    }
    if let Some(n) = ctx
        .builder
        .known_shape(val)
        .and_then(|s| s.first())
        .and_then(|d| d.as_static())
    {
        return Ok(vec![ctx.builder.const_i64(n as i64)]);
    }
    let sh = ctx.builder.shape(val, Some(0), Some(1));
    let empty = ctx.builder.const_i64_vec(&[]);
    let out = ctx.builder.reshape(sh, empty, false);
    ctx.builder.set_value_meta(out, DataType::Int64, Vec::new());
    Ok(vec![out])
}

fn lower_insert(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    let seq = ctx.tensor_arg("self", 0)?;
    if !ctx.builder.is_sequence(seq) {
        return Err(ctx.err(format!(
            "{target} expects an ONNX Sequence input, got a tensor"
        )));
    }
    if target == "aten.append.t" {
        let elem = ctx.tensor_arg("el", 1)?;
        return Ok(vec![ctx.builder.sequence_insert(seq, elem, None)]);
    }
    // `aten.insert.t(self, idx, el)` vs `sequence.insert(seq, tensor, pos?)`.
    if target == "aten.insert.t" {
        let pos = ctx.tensor_arg("idx", 1)?;
        let elem = ctx.tensor_arg("el", 2)?;
        return Ok(vec![ctx.builder.sequence_insert(seq, elem, Some(pos))]);
    }
    let elem = ctx.tensor_arg("tensor", 1)?;
    let pos = ctx.opt_tensor_arg("position", 2)?;
    Ok(vec![ctx.builder.sequence_insert(seq, elem, pos)])
}

fn lower_erase(ctx: &mut LoweringCtx<'_, '_>, target: &str) -> Result<Vec<ValueId>> {
    let seq = ctx.tensor_arg("self", 0)?;
    if !ctx.builder.is_sequence(seq) {
        return Err(ctx.err(format!(
            "{target} expects an ONNX Sequence input, got a tensor"
        )));
    }
    let pos = ctx.opt_tensor_arg("position", 1)?;
    if target == "aten.pop.t" {
        let pos_val = pos.unwrap_or_else(|| ctx.builder.const_i64(-1));
        let popped = ctx.builder.sequence_at(seq, pos_val);
        let erased = ctx.builder.sequence_erase(seq, Some(pos_val));
        if ctx.node.outputs.len() >= 2 {
            return Ok(vec![popped, erased]);
        }
        return Ok(vec![popped]);
    }
    Ok(vec![ctx.builder.sequence_erase(seq, pos)])
}

fn lower_split_size(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let dim = ctx.int_arg("dim", 2, Some(0))?;
    let dt = ctx.builder.dtype(x);

    if let Some(num_outs) = static_tuple_output_count(ctx) {
        let split_size = ctx.int_arg("split_size", 1, None)?;
        if let Some(total) = static_axis_extent(ctx, x, dim) {
            if total == 0 && split_size >= 0 {
                // PyTorch `empty(0).split(k)` (including `split(0)`) returns 1 empty tensor of extent 0.
                let split_t = ctx.builder.const_i64_vec(&[0]);
                return Ok(ctx.builder.emit(
                    "Split",
                    vec![Some(x), Some(split_t)],
                    &[dt],
                    vec![("axis", Attribute::Int(dim))],
                ));
            }
            if split_size <= 0 {
                return Err(ctx.err(format!(
                    "split requires positive split_size on non-empty axis (extent {total}), got {split_size}"
                )));
            }
            let mut sizes = Vec::new();
            let mut rem = total;
            while rem > 0 {
                let take = rem.min(split_size);
                sizes.push(take);
                rem -= take;
            }
            let split_t = ctx.builder.const_i64_vec(&sizes);
            return Ok(ctx.builder.emit(
                "Split",
                vec![Some(x), Some(split_t)],
                &vec![dt; sizes.len()],
                vec![("axis", Attribute::Int(dim))],
            ));
        }
        if split_size <= 0 {
            return Err(ctx.err(format!(
                "split requires positive split_size, got {split_size}"
            )));
        }

        // Symbolic extent with statically known output count `n`: compute exact
        // `[split_size, ..., remainder]` sizes from runtime Shape instead of even `num_outputs`.
        let n = num_outs.max(1);
        let norm_dim = if let Some(r) = ctx.builder.rank(x) {
            ctx.normalize_axis(dim, r)?
        } else {
            dim
        };
        let dim_1d = ctx.builder.shape(x, Some(norm_dim), Some(norm_dim + 1));
        let split_t = if n == 1 {
            dim_1d
        } else {
            let zero = ctx.builder.const_i64(0);
            let s_val = ctx.builder.const_i64(split_size);
            let offsets: Vec<i64> = (0..(n - 1)).map(|i| (i as i64) * split_size).collect();
            let offsets_t = ctx.builder.const_i64_vec(&offsets);
            let rem = ctx.builder.sub(dim_1d, offsets_t);
            let rem_nonneg = ctx.builder.max2(rem, zero);
            let head = ctx.builder.min2(rem_nonneg, s_val);
            let tail_off = ctx.builder.const_i64_vec(&[((n - 1) as i64) * split_size]);
            let tail_raw = ctx.builder.sub(dim_1d, tail_off);
            let tail = ctx.builder.max2(tail_raw, zero);
            ctx.builder.concat(&[head, tail], 0)
        };
        return Ok(ctx.builder.emit(
            "Split",
            vec![Some(x), Some(split_t)],
            &vec![dt; n],
            vec![("axis", Attribute::Int(dim))],
        ));
    }

    // Dynamic sequence output -> SplitToSequence.
    let split_arg = ctx
        .find_arg("split_size", 1)
        .ok_or_else(|| ctx.err("split missing split_size argument"))?;
    let split_val = ctx.arg_to_tensor(split_arg, "split_size")?;
    let split_i64 = ctx.builder.cast(split_val, DataType::Int64);
    Ok(vec![ctx.builder.split_to_sequence(
        x,
        Some(split_i64),
        dim,
        true,
    )])
}

fn lower_split_with_sizes(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let sizes = ctx.symints_arg("split_sizes", 1)?;
    let dim = ctx.int_arg("dim", 2, Some(0))?;
    let dt = ctx.builder.dtype(x);
    let split_t = ctx.builder.build_shape_tensor(&sizes);

    if static_tuple_output_count(ctx).is_some() {
        return Ok(ctx.builder.emit(
            "Split",
            vec![Some(x), Some(split_t)],
            &vec![dt; sizes.len()],
            vec![("axis", Attribute::Int(dim))],
        ));
    }
    Ok(vec![ctx.builder.split_to_sequence(
        x,
        Some(split_t),
        dim,
        true,
    )])
}

fn lower_chunk(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let chunks = ctx.int_arg("chunks", 1, None)?;
    if chunks <= 0 {
        return Err(ctx.err(format!("chunk requires chunks > 0, got {chunks}")));
    }
    let dim = ctx.int_arg("dim", 2, Some(0))?;
    let dt = ctx.builder.dtype(x);

    if let Some(num_outs) = static_tuple_output_count(ctx) {
        let n = if num_outs > 0 {
            num_outs
        } else {
            chunks as usize
        };
        return Ok(ctx.builder.emit(
            "Split",
            vec![Some(x)],
            &vec![dt; n],
            vec![
                ("axis", Attribute::Int(dim)),
                ("num_outputs", Attribute::Int(n as i64)),
            ],
        ));
    }

    // Static-dim fast path for sequence output: precompute exact chunk sizes directly.
    if let Some(total) = static_axis_extent(ctx, x, dim) {
        let sizes_vec = if total == 0 {
            vec![0i64; chunks as usize]
        } else {
            let per_chunk = (total + chunks - 1) / chunks;
            let mut sizes = Vec::new();
            let mut rem = total;
            while rem > 0 {
                let take = rem.min(per_chunk);
                sizes.push(take);
                rem -= take;
            }
            sizes
        };
        let sizes = ctx.builder.const_i64_vec(&sizes_vec);
        return Ok(vec![ctx.builder.split_to_sequence(
            x,
            Some(sizes),
            dim,
            true,
        )]);
    }

    // Dynamic sequence output: compute per-chunk sizes matching PyTorch chunk semantics.
    let shape = ctx.builder.shape(x, None, None);
    let dim_idx = ctx.builder.const_i64(dim);
    let dim_size = ctx.builder.gather(shape, dim_idx, 0);
    let chunks_v = ctx.builder.const_i64(chunks);
    let one = ctx.builder.const_i64(1);
    let zero = ctx.builder.const_i64(0);
    let chunks_m1 = ctx.builder.const_i64(chunks - 1);
    let num_plus = ctx.builder.add(dim_size, chunks_m1);
    let raw_per_chunk = ctx.builder.div(num_plus, chunks_v);
    let per_chunk = ctx.builder.max2(raw_per_chunk, one);
    let per_chunk_m1 = ctx.builder.sub(per_chunk, one);
    let count_num = ctx.builder.add(dim_size, per_chunk_m1);
    let raw_count = ctx.builder.div(count_num, per_chunk);
    let is_zero = ctx.builder.equal(dim_size, zero);
    let count = ctx.builder.where_op(is_zero, chunks_v, raw_count);
    let positions = ctx.builder.range(zero, count, one);
    let used = ctx.builder.mul(positions, per_chunk);
    let rem = ctx.builder.sub(dim_size, used);
    let rem_clamped = ctx.builder.max2(rem, zero);
    let sizes = ctx.builder.min2(per_chunk, rem_clamped);
    Ok(vec![ctx.builder.split_to_sequence(
        x,
        Some(sizes),
        dim,
        true,
    )])
}

fn lower_unbind(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let dim = ctx.int_arg("dim", 1, Some(0))?;
    let dt = ctx.builder.dtype(x);

    if let Some(num_outs) = static_tuple_output_count(ctx) {
        let n = num_outs.max(1);
        let parts = ctx.builder.emit(
            "Split",
            vec![Some(x)],
            &vec![dt; n],
            vec![
                ("axis", Attribute::Int(dim)),
                ("num_outputs", Attribute::Int(n as i64)),
            ],
        );
        let ax = ctx.builder.const_i64_vec(&[dim]);
        return Ok(parts
            .into_iter()
            .map(|p| ctx.builder.squeeze(p, Some(ax)))
            .collect());
    }

    Ok(vec![ctx.builder.split_to_sequence(x, None, dim, false)])
}

fn static_axis_extent(ctx: &LoweringCtx<'_, '_>, x: ValueId, dim: i64) -> Option<i64> {
    let shape = ctx.builder.known_shape(x)?;
    let norm = ctx.normalize_axis(dim, shape.len()).ok()? as usize;
    shape[norm].as_static().map(|n| n as i64)
}

fn lower_tensor_split_sections(
    ctx: &mut LoweringCtx<'_, '_>,
    x: ValueId,
    sections: i64,
    dim: i64,
) -> Result<Vec<ValueId>> {
    if sections <= 0 {
        return Err(ctx.err(format!(
            "tensor_split requires sections > 0, got {sections}"
        )));
    }
    let dt = ctx.builder.dtype(x);
    let sizes = if let Some(total) = static_axis_extent(ctx, x, dim) {
        let base = total / sections;
        let rem = total % sections;
        let static_sizes: Vec<i64> = (0..sections).map(|i| base + i64::from(i < rem)).collect();
        ctx.builder.const_i64_vec(&static_sizes)
    } else {
        let shape = ctx.builder.shape(x, None, None);
        let dim_idx = ctx.builder.const_i64(dim);
        let dim_size = ctx.builder.gather(shape, dim_idx, 0);
        let sec_v = ctx.builder.const_i64(sections);
        let base = ctx.builder.div(dim_size, sec_v);
        let rem = ctx.builder.emit1(
            "Mod",
            vec![Some(dim_size), Some(sec_v)],
            DataType::Int64,
            Vec::new(),
        );
        let zero = ctx.builder.const_i64(0);
        let one = ctx.builder.const_i64(1);
        let idx = ctx.builder.range(zero, sec_v, one);
        let idx_lt_rem = ctx.builder.less(idx, rem);
        let extra = ctx.builder.cast(idx_lt_rem, DataType::Int64);
        ctx.builder.add(base, extra)
    };

    if static_tuple_output_count(ctx).is_some() {
        return Ok(ctx.builder.emit(
            "Split",
            vec![Some(x), Some(sizes)],
            &vec![dt; sections as usize],
            vec![("axis", Attribute::Int(dim))],
        ));
    }
    Ok(vec![ctx.builder.split_to_sequence(
        x,
        Some(sizes),
        dim,
        true,
    )])
}

fn lower_tensor_split_indices(
    ctx: &mut LoweringCtx<'_, '_>,
    x: ValueId,
    indices: &[i64],
    dim: i64,
) -> Result<Vec<ValueId>> {
    let dt = ctx.builder.dtype(x);
    let n = indices.len() + 1;

    // Fast static path: normalize against known axis length and check monotonicity.
    if let Some(total) = static_axis_extent(ctx, x, dim) {
        let norm: Vec<i64> = indices
            .iter()
            .map(|&raw| (if raw < 0 { raw + total } else { raw }).clamp(0, total))
            .collect();
        let nondecreasing = norm.windows(2).all(|w| w[0] <= w[1]);
        if nondecreasing {
            let mut sizes = Vec::with_capacity(n);
            let mut prev = 0i64;
            for &pos in &norm {
                sizes.push(pos - prev);
                prev = pos;
            }
            sizes.push(total - prev);
            let split_sizes = ctx.builder.const_i64_vec(&sizes);
            if static_tuple_output_count(ctx).is_some() {
                return Ok(ctx.builder.emit(
                    "Split",
                    vec![Some(x), Some(split_sizes)],
                    &vec![dt; n],
                    vec![("axis", Attribute::Int(dim))],
                ));
            }
            return Ok(vec![ctx.builder.split_to_sequence(
                x,
                Some(split_sizes),
                dim,
                true,
            )]);
        }

        // Decreasing indices produce overlapping slices (and empty slices where start > end);
        // emit exact per-segment Slice nodes instead of Split.
        let ax = ctx.builder.const_i64_vec(&[dim]);
        let mut parts = Vec::with_capacity(n);
        for seg in 0..n {
            let start = if seg == 0 { 0 } else { norm[seg - 1] };
            let raw_end = if seg + 1 == n { total } else { norm[seg] };
            let end = raw_end.max(start);
            let s_t = ctx.builder.const_i64_vec(&[start]);
            let e_t = ctx.builder.const_i64_vec(&[end]);
            parts.push(ctx.builder.slice(x, s_t, e_t, Some(ax), None));
        }
        if static_tuple_output_count(ctx).is_some() {
            return Ok(parts);
        }
        return Ok(vec![ctx.builder.sequence_construct(&parts, dt)]);
    }

    // Dynamic extent path: only use Split when indices are provably nondecreasing
    // (all non-negative nondecreasing, or all negative nondecreasing).
    let provably_nondecreasing = indices.is_empty()
        || (indices.iter().all(|&i| i >= 0) && indices.windows(2).all(|w| w[0] <= w[1]))
        || (indices.iter().all(|&i| i < 0) && indices.windows(2).all(|w| w[0] <= w[1]));

    let shape = ctx.builder.shape(x, None, None);
    let dim_idx = ctx.builder.const_i64(dim);
    let dim_size = ctx.builder.gather(shape, dim_idx, 0);
    let zero_scalar = ctx.builder.const_i64(0);
    let zero_vec = ctx.builder.const_i64_vec(&[0]);
    let dim_vec = ctx.builder.unsqueeze(dim_size, &[0]);

    let norm_bounds = if indices.is_empty() {
        None
    } else {
        let raw_idx = ctx.builder.const_i64_vec(indices);
        let is_neg = ctx.builder.less(raw_idx, zero_scalar);
        let shifted = ctx.builder.add(raw_idx, dim_size);
        let norm_idx = ctx.builder.where_op(is_neg, shifted, raw_idx);
        Some(
            ctx.builder
                .clip(norm_idx, Some(zero_scalar), Some(dim_size)),
        )
    };

    if provably_nondecreasing {
        let split_sizes = match norm_bounds {
            None => dim_vec,
            Some(clamped) => {
                let starts = ctx.builder.concat(&[zero_vec, clamped], 0);
                let ends = ctx.builder.concat(&[clamped, dim_vec], 0);
                let raw_sizes = ctx.builder.sub(ends, starts);
                ctx.builder.max2(raw_sizes, zero_scalar)
            }
        };
        if static_tuple_output_count(ctx).is_some() {
            return Ok(ctx.builder.emit(
                "Split",
                vec![Some(x), Some(split_sizes)],
                &vec![dt; n],
                vec![("axis", Attribute::Int(dim))],
            ));
        }
        return Ok(vec![ctx.builder.split_to_sequence(
            x,
            Some(split_sizes),
            dim,
            true,
        )]);
    }

    let clamped = norm_bounds.expect("non-empty indices");
    let ax = ctx.builder.const_i64_vec(&[dim]);
    let mut parts = Vec::with_capacity(n);
    for seg in 0..n {
        let start_1d = if seg == 0 {
            zero_vec
        } else {
            let idx = ctx.builder.const_i64_vec(&[(seg - 1) as i64]);
            ctx.builder.gather(clamped, idx, 0)
        };
        let raw_end_1d = if seg + 1 == n {
            dim_vec
        } else {
            let idx = ctx.builder.const_i64_vec(&[seg as i64]);
            ctx.builder.gather(clamped, idx, 0)
        };
        let end_1d = ctx.builder.max2(raw_end_1d, start_1d);
        parts.push(ctx.builder.slice(x, start_1d, end_1d, Some(ax), None));
    }
    if static_tuple_output_count(ctx).is_some() {
        return Ok(parts);
    }
    Ok(vec![ctx.builder.sequence_construct(&parts, dt)])
}

fn lower_tensor_split_tensor(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let x = ctx.tensor_arg("self", 0)?;
    let idx_or_sec = ctx.tensor_arg("tensor_indices_or_sections", 1)?;
    let dim = ctx.int_arg("dim", 2, Some(0))?;
    let dt = ctx.builder.dtype(x);
    let idx_i64 = ctx.builder.cast(idx_or_sec, DataType::Int64);

    if ctx.builder.rank(idx_i64) == Some(0) {
        // Dynamic scalar section count -> compute sizes and Split/SplitToSequence.
        let shape = ctx.builder.shape(x, None, None);
        let dim_idx = ctx.builder.const_i64(dim);
        let dim_size = ctx.builder.gather(shape, dim_idx, 0);
        let base = ctx.builder.div(dim_size, idx_i64);
        let rem = ctx.builder.emit1(
            "Mod",
            vec![Some(dim_size), Some(idx_i64)],
            DataType::Int64,
            Vec::new(),
        );
        let zero = ctx.builder.const_i64(0);
        let one = ctx.builder.const_i64(1);
        let range = ctx.builder.range(zero, idx_i64, one);
        let range_lt_rem = ctx.builder.less(range, rem);
        let extra = ctx.builder.cast(range_lt_rem, DataType::Int64);
        let sizes = ctx.builder.add(base, extra);
        if let Some(n) = static_tuple_output_count(ctx) {
            return Ok(ctx.builder.emit(
                "Split",
                vec![Some(x), Some(sizes)],
                &vec![dt; n],
                vec![("axis", Attribute::Int(dim))],
            ));
        }
        return Ok(vec![ctx.builder.split_to_sequence(
            x,
            Some(sizes),
            dim,
            true,
        )]);
    }

    // 1-D runtime tensor of split indices: runtime values may decrease (overlapping slices),
    // so emit per-segment Slice nodes when tuple arity is known.
    let shape = ctx.builder.shape(x, None, None);
    let dim_idx = ctx.builder.const_i64(dim);
    let dim_size = ctx.builder.gather(shape, dim_idx, 0);
    let zero_scalar = ctx.builder.const_i64(0);
    let zero_vec = ctx.builder.const_i64_vec(&[0]);
    let dim_vec = ctx.builder.unsqueeze(dim_size, &[0]);
    let is_neg = ctx.builder.less(idx_i64, zero_scalar);
    let shifted = ctx.builder.add(idx_i64, dim_size);
    let norm_idx = ctx.builder.where_op(is_neg, shifted, idx_i64);
    let clamped = ctx
        .builder
        .clip(norm_idx, Some(zero_scalar), Some(dim_size));

    if let Some(n) = static_tuple_output_count(ctx) {
        let ax = ctx.builder.const_i64_vec(&[dim]);
        let mut parts = Vec::with_capacity(n);
        for seg in 0..n {
            let start_1d = if seg == 0 {
                zero_vec
            } else {
                let idx = ctx.builder.const_i64_vec(&[(seg - 1) as i64]);
                ctx.builder.gather(clamped, idx, 0)
            };
            let raw_end_1d = if seg + 1 == n {
                dim_vec
            } else {
                let idx = ctx.builder.const_i64_vec(&[seg as i64]);
                ctx.builder.gather(clamped, idx, 0)
            };
            let end_1d = ctx.builder.max2(raw_end_1d, start_1d);
            parts.push(ctx.builder.slice(x, start_1d, end_1d, Some(ax), None));
        }
        return Ok(parts);
    }

    let starts = ctx.builder.concat(&[zero_vec, clamped], 0);
    let ends = ctx.builder.concat(&[clamped, dim_vec], 0);
    let raw_sizes = ctx.builder.sub(ends, starts);
    let sizes = ctx.builder.max2(raw_sizes, zero_scalar);
    Ok(vec![ctx.builder.split_to_sequence(
        x,
        Some(sizes),
        dim,
        true,
    )])
}

fn atleast_nd(ctx: &mut LoweringCtx<'_, '_>, x: ValueId, ndim: usize) -> ValueId {
    match (ndim, ctx.builder.rank(x)) {
        (1, Some(0)) => ctx.builder.unsqueeze(x, &[0]),
        (2, Some(0)) => ctx.builder.unsqueeze(x, &[0, 1]),
        (2, Some(1)) => ctx.builder.unsqueeze(x, &[0]),
        (3, Some(0)) => ctx.builder.unsqueeze(x, &[0, 1, 2]),
        (3, Some(1)) => ctx.builder.unsqueeze(x, &[0, 2]),
        (3, Some(2)) => ctx.builder.unsqueeze(x, &[2]),
        _ => x,
    }
}

fn lower_atleast_sequence(ctx: &mut LoweringCtx<'_, '_>, ndim: usize) -> Result<Vec<ValueId>> {
    let tensors = ctx.tensor_list_arg("tensors", 0)?;
    let outs: Vec<ValueId> = tensors
        .into_iter()
        .map(|v| atleast_nd(ctx, v, ndim))
        .collect();
    if static_tuple_output_count(ctx).is_some() {
        Ok(outs)
    } else if outs.is_empty() {
        Ok(vec![ctx.builder.sequence_empty(DataType::Float32)])
    } else {
        let dt = ctx.builder.dtype(outs[0]);
        Ok(vec![ctx.builder.sequence_construct(&outs, dt)])
    }
}

/// Lower `aten.repeat_interleave.Tensor(Tensor repeats, *, int? output_size=None) -> Tensor`
/// and `aten.repeat_interleave.self_Tensor(Tensor self, Tensor repeats, int? dim=None, *, int? output_size=None) -> Tensor`.
fn lower_repeat_interleave_tensor(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let first = ctx
        .find_arg("repeats", 0)
        .or_else(|| ctx.find_arg("self", 0))
        .ok_or_else(|| ctx.err("repeat_interleave.Tensor missing first argument"))?;
    let first_val = ctx.arg_to_tensor(first, "repeats")?;
    let repeats_arg = ctx.opt_tensor_arg("repeats", 1)?;

    // Determine whether this is the 1-tensor indices-only overload `repeat_interleave.Tensor(repeats)`
    // or the 2-tensor overload `(self, repeats, dim=None)`.
    let (data_opt, raw_repeats, dim) = if ctx.find_named("self").is_some()
        && let Some(rep) = repeats_arg
    {
        (Some(first_val), rep, ctx.opt_int_arg("dim", 2)?)
    } else {
        (None, first_val, None)
    };

    let (data_ready, axis) = if let Some(x) = data_opt {
        if let Some(d) = dim
            && ctx.builder.rank(x) != Some(0)
        {
            let norm = if let Some(r) = ctx.builder.rank(x) {
                ctx.normalize_axis(d, r)?
            } else {
                d
            };
            (Some(x), norm)
        } else {
            let neg1 = ctx.builder.const_i64_vec(&[-1]);
            (Some(ctx.builder.reshape(x, neg1, false)), 0i64)
        }
    } else {
        (None, 0i64)
    };

    let mut repeats = ctx.builder.cast(raw_repeats, DataType::Int64);
    if let Some(x) = data_ready {
        let axis_len = ctx.builder.shape(x, Some(axis), Some(axis + 1));
        repeats = ctx.builder.expand(repeats, axis_len);
    }
    let zero_scalar = ctx.builder.const_i64(0);
    let one_scalar = ctx.builder.const_i64(1);
    let ci = ctx.builder.emit1(
        "CumSum",
        vec![Some(repeats), Some(zero_scalar)],
        DataType::Int64,
        Vec::new(),
    );
    let total = ctx.builder.reduce("ReduceSum", repeats, None, false, false);
    let trange = ctx.builder.range(zero_scalar, total, one_scalar);
    let ci_2d = ctx.builder.unsqueeze(ci, &[-1]);
    let rows = ctx.builder.less(trange, ci_2d);
    let rows_i64 = ctx.builder.cast(rows, DataType::Int64);
    let ax0 = ctx.builder.const_i64_vec(&[0]);
    let row_sums = ctx
        .builder
        .reduce("ReduceSum", rows_i64, Some(ax0), false, false);
    let n_rep = ctx.builder.size(repeats);
    let srows = ctx.builder.sub(n_rep, row_sums);
    let neg1 = ctx.builder.const_i64_vec(&[-1]);
    let indices = ctx.builder.reshape(srows, neg1, false);

    if let Some(x) = data_ready {
        Ok(vec![ctx.builder.gather(x, indices, axis)])
    } else {
        Ok(vec![indices])
    }
}

fn extract_static_int(ctx: &LoweringCtx<'_, '_>, arg: &Argument) -> Option<i64> {
    match arg {
        Argument::AsInt(v) | Argument::AsSymInt(SymIntArgument::AsInt(v)) => Some(*v),
        Argument::AsSymInt(SymIntArgument::AsName(name)) => ctx.static_symints.get(name).copied(),
        _ => None,
    }
}

pub(crate) fn promote_tensor_list(
    ctx: &mut LoweringCtx<'_, '_>,
    tensors: &[ValueId],
) -> Result<Vec<ValueId>> {
    if tensors.is_empty() {
        return Ok(Vec::new());
    }
    let ops: Vec<PromotionOperand> = tensors
        .iter()
        .map(|&v| PromotionOperand::Tensor {
            dtype: ctx.builder.dtype(v),
            is_zero_dim: ctx.builder.is_zero_dim(v),
            is_complex: ctx.builder.is_complex(v),
        })
        .collect();
    let res = promote_operands(&ops, PromotionKind::CommonDtype)?;
    Ok(tensors
        .iter()
        .map(|&v| ctx.builder.cast(v, res.result))
        .collect())
}
