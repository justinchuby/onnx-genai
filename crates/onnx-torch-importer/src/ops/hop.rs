//! Lowering for PyTorch Higher-Order Operators (`torch.ops.higher_order.*`) onto ONNX
//! control-flow subgraphs (`If`, `Loop`) and functionalized/inlined subgraphs.

use std::collections::{BTreeMap, HashMap, HashSet};

use onnx_runtime_ir::{Attribute, DataType, Graph, ValueId};

use crate::builder::IrBuilder;
use crate::error::Result;
use crate::ops::{
    DispatchOutcome, LoweringCtx, bind_node_outputs, canonical_target, dispatch_node,
    is_stripped_node,
};
use crate::schema::{
    Argument, Graph as FxGraph, GraphArgument, NamedArgument, Node as FxNode,
    OptionalTensorArgument, SymBoolArgument, SymFloatArgument, SymIntArgument, TensorArgument,
    TensorMeta,
};
use crate::signature::tensor_meta_to_ir;
use crate::{DEFAULT_IMPORT_IR_VERSION, DEFAULT_IMPORT_OPSET_VERSION};

pub fn supports(target: &str) -> bool {
    matches!(
        target,
        "higher_order.cond"
            | "higher_order.while_loop"
            | "higher_order.scan"
            | "higher_order.invoke_subgraph"
            | "higher_order.auto_functionalized"
            | "higher_order.auto_functionalized_v2"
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
        "higher_order.cond" => lower_cond(ctx),
        "higher_order.while_loop" => lower_while_loop(ctx),
        "higher_order.scan" => lower_scan(ctx),
        "higher_order.invoke_subgraph" => lower_invoke_subgraph(ctx),
        "higher_order.auto_functionalized" => lower_auto_functionalized(ctx, false),
        "higher_order.auto_functionalized_v2" => lower_auto_functionalized(ctx, true),
        _ => unreachable!(),
    }
}

/// Extract a required [`GraphArgument`] by name or positional slot.
fn graph_arg<'a>(ctx: &LoweringCtx<'a, '_>, name: &str, pos: usize) -> Result<&'a GraphArgument> {
    let arg = ctx
        .find_arg(name, pos)
        .ok_or_else(|| ctx.err(format!("missing required subgraph argument '{name}'")))?;
    match arg {
        Argument::AsGraph(g) => Ok(g),
        other => Err(ctx.err(format!(
            "expected GraphArgument for '{name}', got {other:?}"
        ))),
    }
}

/// Resolve an optional tensor-tuple argument (`operands`, `carried_inputs`, `additional_inputs`, etc.).
fn resolve_tuple_values(
    ctx: &mut LoweringCtx<'_, '_>,
    name: &str,
    pos: usize,
    required: bool,
) -> Result<Vec<ValueId>> {
    let Some(arg) = ctx.find_arg(name, pos) else {
        if required {
            return Err(ctx.err(format!("missing required argument '{name}'")));
        }
        return Ok(Vec::new());
    };
    match arg {
        Argument::AsNone(_) => Ok(Vec::new()),
        Argument::AsTensors(list) => list
            .iter()
            .map(|t| ctx.resolve_tensor_name(&t.name))
            .collect(),
        Argument::AsOptionalTensors(list) => list
            .iter()
            .filter_map(|item| match item {
                OptionalTensorArgument::AsTensor(t) => Some(ctx.resolve_tensor_name(&t.name)),
                OptionalTensorArgument::AsNone(_) => None,
            })
            .collect(),
        Argument::AsTensor(t) => Ok(vec![ctx.resolve_tensor_name(&t.name)?]),
        Argument::AsInt(v) => Ok(vec![ctx.builder.const_i64(*v)]),
        Argument::AsInts(vs) => Ok(vs.iter().map(|&v| ctx.builder.const_i64(v)).collect()),
        Argument::AsFloat(f) => Ok(vec![ctx.builder.const_f32(f.0 as f32)]),
        Argument::AsFloats(fs) => Ok(fs
            .iter()
            .map(|f| ctx.builder.const_f32(f.0 as f32))
            .collect()),
        Argument::AsBool(b) => Ok(vec![ctx.builder.const_bool(*b)]),
        Argument::AsSymInt(_) | Argument::AsSymFloat(_) | Argument::AsSymBool(_) => {
            Ok(vec![ctx.arg_to_tensor(arg, name)?])
        }
        Argument::AsSymInts(list) => list
            .iter()
            .map(|item| match item {
                SymIntArgument::AsInt(v) => Ok(ctx.builder.const_i64(*v)),
                SymIntArgument::AsName(sym) => {
                    if let Some(&v) = ctx.env.get(sym) {
                        Ok(v)
                    } else if let Some(&c) = ctx.static_symints.get(sym) {
                        Ok(ctx.builder.const_i64(c))
                    } else {
                        Err(ctx.err(format!("unknown SymInt '{sym}' in '{name}'")))
                    }
                }
            })
            .collect(),
        other => Err(ctx.err(format!("expected tensor tuple for '{name}', got {other:?}"))),
    }
}

/// Extract FX SSA name from a subgraph input or output [`Argument`].
fn fx_arg_name(arg: &Argument) -> Option<&str> {
    match arg {
        Argument::AsTensor(t) | Argument::AsOptionalTensor(OptionalTensorArgument::AsTensor(t)) => {
            Some(&t.name)
        }
        Argument::AsSymInt(SymIntArgument::AsName(n))
        | Argument::AsSymFloat(SymFloatArgument::AsName(n))
        | Argument::AsSymBool(SymBoolArgument::AsName(n)) => Some(n),
        _ => None,
    }
}

/// Flatten all output [`Argument`] names from a subgraph's `outputs` list.
fn flatten_fx_outputs(outputs: &[Argument]) -> Vec<Argument> {
    let mut flat = Vec::new();
    for out in outputs {
        match out {
            Argument::AsTensors(list) => {
                for t in list {
                    flat.push(Argument::AsTensor(t.clone()));
                }
            }
            Argument::AsOptionalTensors(list) => {
                for item in list {
                    if let OptionalTensorArgument::AsTensor(t) = item {
                        flat.push(Argument::AsTensor(t.clone()));
                    }
                }
            }
            Argument::AsNone(_) | Argument::AsOptionalTensor(OptionalTensorArgument::AsNone(_)) => {
            }
            other => flat.push(other.clone()),
        }
    }
    flat
}

/// Ensure `outer_val` has a name in `parent_graph`, returning that name.
fn ensure_outer_name(parent: &mut IrBuilder<'_>, outer_val: ValueId) -> String {
    if let Some(name) = parent.graph.value(outer_val).name.clone() {
        return name;
    }
    let name = parent.fresh_name("cap");
    parent
        .graph
        .value_mut(outer_val)
        .set_name(Some(name.clone()));
    name
}

/// Create or reuse a lexical capture placeholder value in `sub_builder` referencing `outer_val`
/// from `parent_builder` by exact ONNX value name (producer-less, not in `inputs` or `initializers`).
fn capture_outer_value(
    parent: &mut IrBuilder<'_>,
    sub: &mut IrBuilder<'_>,
    capture_map: &mut HashMap<ValueId, ValueId>,
    outer_val: ValueId,
) -> ValueId {
    if let Some(&existing) = capture_map.get(&outer_val) {
        return existing;
    }
    let name = ensure_outer_name(parent, outer_val);
    let dtype = parent.dtype(outer_val);
    let known_shape = parent.known_shape(outer_val).map(|s| s.to_vec());
    let is_complex = parent.is_complex(outer_val);

    let local_val = if let Some(shape) = known_shape {
        // Re-intern any symbolic dimensions on the child graph.
        let remapped = remap_shape_symbols(parent.graph, sub.graph, &shape);
        sub.graph.create_named_value(name, dtype, remapped)
    } else {
        let id = sub.graph.create_named_value(name, dtype, Vec::new());
        sub.graph.mark_value_shape_unknown(id);
        id
    };
    if is_complex {
        sub.mark_complex(local_val);
    }
    capture_map.insert(outer_val, local_val);
    local_val
}

fn remap_shape_symbols(
    src: &Graph,
    dst: &mut Graph,
    shape: &[onnx_runtime_ir::Dim],
) -> onnx_runtime_ir::Shape {
    shape
        .iter()
        .map(|d| match d {
            onnx_runtime_ir::Dim::Static(n) => onnx_runtime_ir::Dim::Static(*n),
            onnx_runtime_ir::Dim::Symbolic(sym) => {
                let sym_name = src
                    .symbol_constraints
                    .get(sym)
                    .and_then(|c| c.name.as_deref())
                    .unwrap_or("s");
                onnx_runtime_ir::Dim::Symbolic(dst.intern_symbol(sym_name))
            }
        })
        .collect()
}

/// Collect all FX SSA names referenced inside `fx_graph` that might be free (outer lexical captures).
fn collect_subgraph_live_names(fx_graph: &FxGraph) -> HashSet<String> {
    let mut live = HashSet::new();
    for node in &fx_graph.nodes {
        if is_stripped_node(&node.target) {
            continue;
        }
        for inp in &node.inputs {
            collect_names_from_arg(&inp.arg, &mut live);
        }
    }
    for out in &fx_graph.outputs {
        collect_names_from_arg(out, &mut live);
    }
    live
}

fn collect_names_from_arg(arg: &Argument, out: &mut HashSet<String>) {
    match arg {
        Argument::AsTensor(t) | Argument::AsOptionalTensor(OptionalTensorArgument::AsTensor(t)) => {
            out.insert(t.name.clone());
        }
        Argument::AsTensors(list) => {
            for t in list {
                out.insert(t.name.clone());
            }
        }
        Argument::AsOptionalTensors(list) => {
            for item in list {
                if let OptionalTensorArgument::AsTensor(t) = item {
                    out.insert(t.name.clone());
                }
            }
        }
        Argument::AsSymInt(SymIntArgument::AsName(n))
        | Argument::AsSymFloat(SymFloatArgument::AsName(n))
        | Argument::AsSymBool(SymBoolArgument::AsName(n)) => {
            out.insert(n.clone());
        }
        Argument::AsSymInts(list) => {
            for item in list {
                if let SymIntArgument::AsName(n) = item {
                    out.insert(n.clone());
                }
            }
        }
        Argument::AsGraph(g) => {
            for name in collect_subgraph_live_names(&g.graph) {
                out.insert(name);
            }
        }
        _ => {}
    }
}

/// Lower every node in `fx_graph` into `sub_builder` with the pre-populated `sub_env`.
fn lower_fx_nodes_into(
    sub_builder: &mut IrBuilder<'_>,
    sub_env: &mut HashMap<String, ValueId>,
    constant_inputs: &HashMap<String, crate::schema::ConstantValue>,
    outer_static_symints: &HashMap<String, i64>,
    merged_tensor_values: &BTreeMap<String, TensorMeta>,
    fx_graph: &FxGraph,
) -> Result<Vec<ValueId>> {
    let mut static_symints = outer_static_symints.clone();
    for (name, sym) in &fx_graph.sym_int_values {
        if let Some(c) = sym.as_concrete() {
            static_symints.insert(name.clone(), c);
        }
    }
    let live_fx_values = collect_subgraph_live_names(fx_graph);

    for (idx, fx_node) in fx_graph.nodes.iter().enumerate() {
        if is_stripped_node(&fx_node.target) {
            continue;
        }
        let target = canonical_target(&fx_node.target).to_string();
        let node_label = fx_node
            .name
            .clone()
            .unwrap_or_else(|| format!("sub_node_{idx}_{target}"));

        let mut node_ctx = LoweringCtx {
            builder: sub_builder,
            env: sub_env,
            constant_inputs,
            static_symints: &static_symints,
            fx_tensor_values: merged_tensor_values,
            live_fx_values: &live_fx_values,
            node: fx_node,
            canonical_target: target,
            node_label,
        };

        match dispatch_node(&mut node_ctx) {
            DispatchOutcome::Lowered(outputs) => {
                bind_node_outputs(
                    node_ctx.builder,
                    node_ctx.env,
                    fx_node,
                    &outputs,
                    merged_tensor_values,
                    &live_fx_values,
                )?;
            }
            DispatchOutcome::Error(err) => return Err(err),
            DispatchOutcome::Unsupported => {
                let summary = node_ctx.summarize_inputs();
                return Err(crate::error::ImportError::UnsupportedOps(vec![
                    crate::error::UnsupportedOp {
                        target: fx_node.target.clone(),
                        node_name: fx_node.name.clone(),
                        input_summary: summary,
                    },
                ]));
            }
        }
    }

    let flat_outs = flatten_fx_outputs(&fx_graph.outputs);
    let mut out_vals = Vec::with_capacity(flat_outs.len());
    for out_arg in &flat_outs {
        let val = match out_arg {
            Argument::AsTensor(t)
            | Argument::AsOptionalTensor(OptionalTensorArgument::AsTensor(t)) => *sub_env
                .get(&t.name)
                .ok_or_else(|| crate::error::ImportError::Lowering {
                    node: "subgraph_output".to_string(),
                    target: "subgraph".to_string(),
                    detail: format!(
                        "subgraph output tensor '{}' was not produced during subgraph lowering",
                        t.name
                    ),
                })?,
            Argument::AsSymInt(SymIntArgument::AsName(n))
            | Argument::AsSymFloat(SymFloatArgument::AsName(n))
            | Argument::AsSymBool(SymBoolArgument::AsName(n)) => {
                if let Some(&v) = sub_env.get(n) {
                    v
                } else if let Some(&c) = static_symints.get(n) {
                    sub_builder.const_i64(c)
                } else {
                    return Err(crate::error::ImportError::Lowering {
                        node: "subgraph_output".to_string(),
                        target: "subgraph".to_string(),
                        detail: format!("subgraph output symbol '{n}' was not produced"),
                    });
                }
            }
            Argument::AsInt(v) | Argument::AsSymInt(SymIntArgument::AsInt(v)) => {
                sub_builder.const_i64(*v)
            }
            Argument::AsFloat(f) | Argument::AsSymFloat(SymFloatArgument::AsFloat(f)) => {
                sub_builder.const_f32(f.0 as f32)
            }
            Argument::AsBool(b) | Argument::AsSymBool(SymBoolArgument::AsBool(b)) => {
                sub_builder.const_bool(*b)
            }
            other => {
                return Err(crate::error::ImportError::Lowering {
                    node: "subgraph_output".to_string(),
                    target: "subgraph".to_string(),
                    detail: format!("unsupported subgraph output argument {other:?}"),
                });
            }
        };
        out_vals.push(val);
    }
    Ok(out_vals)
}

/// Prepare a fresh child ONNX [`Graph`] inheriting opset 29 and IR version 14.
fn new_subgraph(name: String) -> Graph {
    let mut g = Graph::new();
    g.name = name;
    g.ir_version = Some(DEFAULT_IMPORT_IR_VERSION);
    g.set_opset_import("", DEFAULT_IMPORT_OPSET_VERSION);
    g
}

/// Propagate extra domain opset imports (rejecting version conflicts) and hoist any model-local
/// `FunctionProto`s emitted inside `sub` up into `parent.model_functions` so serialized ONNX
/// models retain portable fallbacks for ops invoked inside control-flow subgraphs.
fn propagate_domain_opsets(
    ctx_node: &str,
    ctx_target: &str,
    parent: &mut Graph,
    sub: &mut Graph,
) -> Result<()> {
    for (domain, &ver) in sub.opset_imports() {
        if domain.is_empty() {
            continue;
        }
        if let Some(&existing) = parent.opset_imports().get(domain)
            && existing != ver
        {
            return Err(crate::error::ImportError::Lowering {
                node: ctx_node.to_string(),
                target: ctx_target.to_string(),
                detail: format!(
                    "subgraph imports domain '{domain}' at version {ver}, conflicting with \
                     enclosing graph version {existing}"
                ),
            });
        }
        parent.set_opset_import(domain.clone(), ver);
    }
    for (key, func) in std::mem::take(&mut sub.model_functions) {
        parent.model_functions.entry(key).or_insert(func);
    }
    Ok(())
}

/// Ensure any free FX SSA references in `fx_graph` that exist in `outer_env` are captured into `sub`.
fn capture_free_outer_vars(
    ctx: &mut LoweringCtx<'_, '_>,
    sub: &mut IrBuilder<'_>,
    sub_env: &mut HashMap<String, ValueId>,
    capture_map: &mut HashMap<ValueId, ValueId>,
    fx_graph: &FxGraph,
) {
    let mut defined: HashSet<String> = sub_env.keys().cloned().collect();
    for node in &fx_graph.nodes {
        for out in &node.outputs {
            collect_names_from_arg(out, &mut defined);
        }
    }
    let used = collect_subgraph_live_names(fx_graph);
    let mut free_names: Vec<String> = used
        .into_iter()
        .filter(|name| !defined.contains(name) && ctx.env.contains_key(name))
        .collect();
    free_names.sort();
    for name in free_names {
        let outer_val = ctx.env[&name];
        let local_val = capture_outer_value(ctx.builder, sub, capture_map, outer_val);
        sub_env.insert(name, local_val);
    }
}

/// Ensure a subgraph output is locally produced (not a raw lexical capture or input passthrough).
fn materialize_subgraph_output(sub: &mut IrBuilder<'_>, val: ValueId) -> ValueId {
    if sub.graph.value(val).producer().is_none() {
        sub.identity(val)
    } else {
        val
    }
}

/// Convert a condition value to a 0-D scalar `Bool` tensor for ONNX `If` / `Loop`.
fn to_scalar_bool(builder: &mut IrBuilder<'_>, val: ValueId) -> ValueId {
    let b = builder.cast(val, DataType::Bool);
    if builder.rank(b) == Some(0) {
        b
    } else {
        let empty = builder.const_i64_vec(&[]);
        let res = builder.reshape(b, empty, false);
        builder.set_value_meta(res, DataType::Bool, Vec::new());
        res
    }
}

/// Lower `higher_order.cond(pred, true_fn, false_fn, operands)` -> ONNX `If`.
fn lower_cond(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let pred_raw = ctx.tensor_arg("pred", 0)?;
    let pred = to_scalar_bool(ctx.builder, pred_raw);
    let true_fn = graph_arg(ctx, "true_fn", 1)?;
    let false_fn = graph_arg(ctx, "false_fn", 2)?;
    let operands = resolve_tuple_values(ctx, "operands", 3, false)?;

    let (mut then_graph, then_dtypes) = build_if_branch(ctx, true_fn, &operands, "then_branch")?;
    let (mut else_graph, else_dtypes) = build_if_branch(ctx, false_fn, &operands, "else_branch")?;

    if then_dtypes.len() != else_dtypes.len() {
        return Err(ctx.err(format!(
            "higher_order.cond branches returned different numbers of outputs: \
             true_fn returned {}, false_fn returned {}",
            then_dtypes.len(),
            else_dtypes.len()
        )));
    }
    propagate_domain_opsets(
        &ctx.node_label,
        &ctx.node.target,
        ctx.builder.graph,
        &mut then_graph,
    )?;
    propagate_domain_opsets(
        &ctx.node_label,
        &ctx.node.target,
        ctx.builder.graph,
        &mut else_graph,
    )?;

    let out_dtypes = then_dtypes;
    let outs = ctx.builder.emit_with_subgraphs(
        "If",
        vec![Some(pred)],
        &out_dtypes,
        Vec::new(),
        vec![("then_branch", then_graph), ("else_branch", else_graph)],
    );
    Ok(outs)
}

fn build_if_branch(
    ctx: &mut LoweringCtx<'_, '_>,
    branch: &GraphArgument,
    operands: &[ValueId],
    fallback_name: &str,
) -> Result<(Graph, Vec<DataType>)> {
    let sub_name = if branch.name.is_empty() {
        ctx.builder.fresh_name(fallback_name)
    } else {
        ctx.builder.fresh_name(&branch.name)
    };
    let mut sub_graph = new_subgraph(sub_name);
    let mut merged_meta = ctx.fx_tensor_values.clone();
    for (k, v) in &branch.graph.tensor_values {
        merged_meta.insert(k.clone(), v.clone());
    }

    let out_dtypes;
    let visible_names = ctx.builder.visible_value_names();
    let start_id = ctx.builder.next_id();
    let end_id;
    {
        let mut sub_builder = IrBuilder::new_child(&mut sub_graph, start_id, visible_names);
        let mut sub_env: HashMap<String, ValueId> = HashMap::new();
        let mut capture_map: HashMap<ValueId, ValueId> = HashMap::new();

        // Bind each branch graph input to the matching outer operand via lexical capture.
        for (idx, in_arg) in branch.graph.inputs.iter().enumerate() {
            if let Some(in_name) = fx_arg_name(in_arg)
                && let Some(&outer_val) = operands.get(idx)
            {
                let local_val =
                    capture_outer_value(ctx.builder, &mut sub_builder, &mut capture_map, outer_val);
                sub_env.insert(in_name.to_string(), local_val);
            }
        }
        capture_free_outer_vars(
            ctx,
            &mut sub_builder,
            &mut sub_env,
            &mut capture_map,
            &branch.graph,
        );

        let raw_outs = lower_fx_nodes_into(
            &mut sub_builder,
            &mut sub_env,
            ctx.constant_inputs,
            ctx.static_symints,
            &merged_meta,
            &branch.graph,
        )?;
        let mut dts = Vec::with_capacity(raw_outs.len());
        let flat_out_args = flatten_fx_outputs(&branch.graph.outputs);
        for (idx, val) in raw_outs.into_iter().enumerate() {
            let out_val = materialize_subgraph_output(&mut sub_builder, val);
            if let Some(fx_name) = flat_out_args.get(idx).and_then(fx_arg_name)
                && let Some(meta) = merged_meta.get(fx_name)
            {
                let (dt, shape, is_complex) = tensor_meta_to_ir(
                    sub_builder.graph,
                    meta,
                    &format!("cond branch output '{fx_name}'"),
                )?;
                sub_builder.set_value_meta(out_val, dt, shape);
                if is_complex {
                    sub_builder.mark_complex(out_val);
                }
            }
            dts.push(sub_builder.dtype(out_val));
            sub_builder.graph.add_output(out_val);
        }
        out_dtypes = dts;
        end_id = sub_builder.next_id();
    }
    ctx.builder.advance_next_id(end_id);
    Ok((sub_graph, out_dtypes))
}

/// Lower `higher_order.while_loop(cond_fn, body_fn, carried_inputs, additional_inputs)` -> ONNX `Loop`.
fn lower_while_loop(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let cond_fn = graph_arg(ctx, "cond_fn", 0)?;
    let body_fn = graph_arg(ctx, "body_fn", 1)?;
    let carried = resolve_tuple_values(ctx, "carried_inputs", 2, true)?;
    let additional = resolve_tuple_values(ctx, "additional_inputs", 3, false)?;

    // Evaluate initial condition in the outer graph by inlining `cond_fn(carried..., additional...)`.
    let mut init_cond_args = carried.clone();
    init_cond_args.extend_from_slice(&additional);
    let init_cond_outs = inline_fx_graph(ctx, &cond_fn.graph, &init_cond_args)?;
    if init_cond_outs.len() != 1 {
        return Err(ctx.err(format!(
            "higher_order.while_loop cond_fn must return 1 boolean tensor, got {}",
            init_cond_outs.len()
        )));
    }
    let init_cond = to_scalar_bool(ctx.builder, init_cond_outs[0]);

    // Build ONNX Loop body: formal inputs = (iter_num, cond_in, carried_0..carried_{K-1}).
    let body_name = ctx.builder.fresh_name(if body_fn.name.is_empty() {
        "while_loop_body"
    } else {
        &body_fn.name
    });
    let mut body_graph = new_subgraph(body_name);

    // Keep body_fn and cond_fn FX metadata namespaces strictly separate so colliding FX node
    // names (e.g., `add`) never overwrite each other's shape/dtype metadata.
    let mut body_meta = ctx.fx_tensor_values.clone();
    for (k, v) in &body_fn.graph.tensor_values {
        body_meta.insert(k.clone(), v.clone());
    }
    let mut cond_meta = ctx.fx_tensor_values.clone();
    for (k, v) in &cond_fn.graph.tensor_values {
        cond_meta.insert(k.clone(), v.clone());
    }

    let carried_dtypes: Vec<DataType> = carried.iter().map(|&v| ctx.builder.dtype(v)).collect();
    let visible_names = ctx.builder.visible_value_names();
    let start_id = ctx.builder.next_id();
    let end_id;
    {
        let mut sub_builder = IrBuilder::new_child(&mut body_graph, start_id, visible_names);
        let mut capture_map: HashMap<ValueId, ValueId> = HashMap::new();

        // 0: iteration_num (int64 scalar)
        let iter_name = sub_builder.fresh_name("iter_num");
        let iter_val = sub_builder
            .graph
            .create_named_value(iter_name, DataType::Int64, Vec::new());
        sub_builder.graph.add_input(iter_val);

        // 1: cond_in (bool scalar)
        let cond_in_name = sub_builder.fresh_name("cond_in");
        let cond_in_val =
            sub_builder
                .graph
                .create_named_value(cond_in_name, DataType::Bool, Vec::new());
        sub_builder.graph.add_input(cond_in_val);

        // 2..2+K: loop-carried formal inputs
        let mut formal_carried = Vec::with_capacity(carried.len());
        for (i, &outer_c) in carried.iter().enumerate() {
            let dt = ctx.builder.dtype(outer_c);
            let cname = sub_builder.fresh_name(&format!("carry_{i}"));
            let cval = if let Some(sh) = ctx.builder.known_shape(outer_c) {
                let remapped = remap_shape_symbols(ctx.builder.graph, sub_builder.graph, sh);
                sub_builder.graph.create_named_value(cname, dt, remapped)
            } else {
                let id = sub_builder.graph.create_named_value(cname, dt, Vec::new());
                sub_builder.graph.mark_value_shape_unknown(id);
                id
            };
            if ctx.builder.is_complex(outer_c) {
                sub_builder.mark_complex(cval);
            }
            sub_builder.graph.add_input(cval);
            formal_carried.push(cval);
        }

        // Capture additional_inputs lexically.
        let captured_additional: Vec<ValueId> = additional
            .iter()
            .map(|&v| capture_outer_value(ctx.builder, &mut sub_builder, &mut capture_map, v))
            .collect();

        // Lower `body_fn(formal_carried..., captured_additional...)` with its own metadata map.
        let mut body_env: HashMap<String, ValueId> = HashMap::new();
        for (idx, in_arg) in body_fn.graph.inputs.iter().enumerate() {
            if let Some(in_name) = fx_arg_name(in_arg) {
                let bound = if idx < formal_carried.len() {
                    Some(formal_carried[idx])
                } else {
                    captured_additional.get(idx - formal_carried.len()).copied()
                };
                if let Some(v) = bound {
                    body_env.insert(in_name.to_string(), v);
                }
            }
        }
        capture_free_outer_vars(
            ctx,
            &mut sub_builder,
            &mut body_env,
            &mut capture_map,
            &body_fn.graph,
        );
        let next_carried = lower_fx_nodes_into(
            &mut sub_builder,
            &mut body_env,
            ctx.constant_inputs,
            ctx.static_symints,
            &body_meta,
            &body_fn.graph,
        )?;
        if next_carried.len() != carried.len() {
            return Err(ctx.err(format!(
                "higher_order.while_loop body_fn returned {} values, expected {} carried inputs",
                next_carried.len(),
                carried.len()
            )));
        }
        for (slot, (&next_v, &expected_dt)) in
            next_carried.iter().zip(carried_dtypes.iter()).enumerate()
        {
            let actual_dt = sub_builder.dtype(next_v);
            if actual_dt != expected_dt {
                return Err(ctx.err(format!(
                    "higher_order.while_loop body_fn carried output slot {slot} has dtype {actual_dt:?}, \
                     expected {expected_dt:?} matching carried input slot {slot}"
                )));
            }
        }

        // Lower `cond_fn(next_carried..., captured_additional...)` with its own metadata map.
        let mut cond_env: HashMap<String, ValueId> = HashMap::new();
        for (idx, in_arg) in cond_fn.graph.inputs.iter().enumerate() {
            if let Some(in_name) = fx_arg_name(in_arg) {
                let bound = if idx < next_carried.len() {
                    Some(next_carried[idx])
                } else {
                    captured_additional.get(idx - next_carried.len()).copied()
                };
                if let Some(v) = bound {
                    cond_env.insert(in_name.to_string(), v);
                }
            }
        }
        capture_free_outer_vars(
            ctx,
            &mut sub_builder,
            &mut cond_env,
            &mut capture_map,
            &cond_fn.graph,
        );
        let next_cond_outs = lower_fx_nodes_into(
            &mut sub_builder,
            &mut cond_env,
            ctx.constant_inputs,
            ctx.static_symints,
            &cond_meta,
            &cond_fn.graph,
        )?;
        if next_cond_outs.len() != 1 {
            return Err(ctx.err(format!(
                "higher_order.while_loop cond_fn must return 1 boolean tensor, got {}",
                next_cond_outs.len()
            )));
        }
        let next_cond_bool = to_scalar_bool(&mut sub_builder, next_cond_outs[0]);
        let next_cond = materialize_subgraph_output(&mut sub_builder, next_cond_bool);

        // Loop body outputs: [cond_out, next_carried_0..next_carried_{K-1}]
        sub_builder.graph.add_output(next_cond);
        for val in next_carried {
            let out_val = materialize_subgraph_output(&mut sub_builder, val);
            sub_builder.graph.add_output(out_val);
        }
        end_id = sub_builder.next_id();
    }
    ctx.builder.advance_next_id(end_id);

    propagate_domain_opsets(
        &ctx.node_label,
        &ctx.node.target,
        ctx.builder.graph,
        &mut body_graph,
    )?;
    let mut loop_inputs = Vec::with_capacity(2 + carried.len());
    loop_inputs.push(None); // M = None (unbounded trip count)
    loop_inputs.push(Some(init_cond));
    for c in carried {
        loop_inputs.push(Some(c));
    }

    let outs = ctx.builder.emit_with_subgraphs(
        "Loop",
        loop_inputs,
        &carried_dtypes,
        Vec::new(),
        vec![("body", body_graph)],
    );
    Ok(outs)
}

/// Lower `higher_order.scan(combine_fn, init, xs, additional_inputs, reverse=False)` -> native ONNX `Scan`.
fn lower_scan(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let combine_fn = graph_arg(ctx, "combine_fn", 0)?;
    let init = resolve_tuple_values(ctx, "init", 1, true)?;
    let xs = resolve_tuple_values(ctx, "xs", 2, true)?;
    let additional = resolve_tuple_values(ctx, "additional_inputs", 3, false)?;
    let reverse = ctx.bool_arg("reverse", 4, Some(false))?;

    if xs.is_empty() {
        return Ok(init);
    }

    let body_name = ctx.builder.fresh_name(if combine_fn.name.is_empty() {
        "scan_body"
    } else {
        &combine_fn.name
    });
    let mut body_graph = new_subgraph(body_name);
    let mut merged_meta = ctx.fx_tensor_values.clone();
    for (k, v) in &combine_fn.graph.tensor_values {
        merged_meta.insert(k.clone(), v.clone());
    }

    let num_carries = init.len();
    let num_scan_inputs = xs.len();
    let init_dtypes: Vec<DataType> = init.iter().map(|&v| ctx.builder.dtype(v)).collect();
    let num_scan_outputs: usize;
    let out_dtypes: Vec<DataType>;
    let visible_names = ctx.builder.visible_value_names();
    let start_id = ctx.builder.next_id();
    let end_id;
    {
        let mut sub_builder = IrBuilder::new_child(&mut body_graph, start_id, visible_names);
        let mut capture_map: HashMap<ValueId, ValueId> = HashMap::new();

        // Formal inputs of ONNX Scan body: (state_0..state_{K-1}, scan_in_0..scan_in_{N-1}).
        let mut formal_carries = Vec::with_capacity(num_carries);
        for (i, &outer_c) in init.iter().enumerate() {
            let dt = ctx.builder.dtype(outer_c);
            let cname = sub_builder.fresh_name(&format!("scan_carry_{i}"));
            let cval = if let Some(sh) = ctx.builder.known_shape(outer_c) {
                let remapped = remap_shape_symbols(ctx.builder.graph, sub_builder.graph, sh);
                sub_builder.graph.create_named_value(cname, dt, remapped)
            } else {
                let id = sub_builder.graph.create_named_value(cname, dt, Vec::new());
                sub_builder.graph.mark_value_shape_unknown(id);
                id
            };
            sub_builder.graph.add_input(cval);
            formal_carries.push(cval);
        }

        let mut formal_x_elems = Vec::with_capacity(num_scan_inputs);
        for (j, &outer_x) in xs.iter().enumerate() {
            let dt = ctx.builder.dtype(outer_x);
            let xname = sub_builder.fresh_name(&format!("scan_elem_{j}"));
            let xval = if let Some(sh) = ctx.builder.known_shape(outer_x)
                && !sh.is_empty()
            {
                let remapped = remap_shape_symbols(ctx.builder.graph, sub_builder.graph, &sh[1..]);
                sub_builder.graph.create_named_value(xname, dt, remapped)
            } else {
                let id = sub_builder.graph.create_named_value(xname, dt, Vec::new());
                sub_builder.graph.mark_value_shape_unknown(id);
                id
            };
            sub_builder.graph.add_input(xval);
            formal_x_elems.push(xval);
        }

        let captured_additional: Vec<ValueId> = additional
            .iter()
            .map(|&v| capture_outer_value(ctx.builder, &mut sub_builder, &mut capture_map, v))
            .collect();

        // Bind combine_fn inputs: (carries..., x_elems..., additional_inputs...).
        let mut sub_env: HashMap<String, ValueId> = HashMap::new();
        for (idx, in_arg) in combine_fn.graph.inputs.iter().enumerate() {
            if let Some(in_name) = fx_arg_name(in_arg) {
                let bound = if idx < formal_carries.len() {
                    Some(formal_carries[idx])
                } else if idx < formal_carries.len() + formal_x_elems.len() {
                    Some(formal_x_elems[idx - formal_carries.len()])
                } else {
                    captured_additional
                        .get(idx - formal_carries.len() - formal_x_elems.len())
                        .copied()
                };
                if let Some(v) = bound {
                    sub_env.insert(in_name.to_string(), v);
                }
            }
        }
        capture_free_outer_vars(
            ctx,
            &mut sub_builder,
            &mut sub_env,
            &mut capture_map,
            &combine_fn.graph,
        );

        let body_outs = lower_fx_nodes_into(
            &mut sub_builder,
            &mut sub_env,
            ctx.constant_inputs,
            ctx.static_symints,
            &merged_meta,
            &combine_fn.graph,
        )?;
        if body_outs.len() < num_carries {
            return Err(ctx.err(format!(
                "higher_order.scan combine_fn returned {} outputs, fewer than {} init carries",
                body_outs.len(),
                num_carries
            )));
        }
        for (slot, (&next_v, &expected_dt)) in body_outs
            .iter()
            .take(num_carries)
            .zip(init_dtypes.iter())
            .enumerate()
        {
            let actual_dt = sub_builder.dtype(next_v);
            if actual_dt != expected_dt {
                return Err(ctx.err(format!(
                    "higher_order.scan combine_fn carry output slot {slot} has dtype {actual_dt:?}, \
                     expected {expected_dt:?} matching init carry slot {slot}"
                )));
            }
        }
        num_scan_outputs = body_outs.len() - num_carries;

        let mut dts = Vec::with_capacity(body_outs.len());
        for val in body_outs {
            let out_val = materialize_subgraph_output(&mut sub_builder, val);
            dts.push(sub_builder.dtype(out_val));
            sub_builder.graph.add_output(out_val);
        }
        out_dtypes = dts;
        end_id = sub_builder.next_id();
    }
    ctx.builder.advance_next_id(end_id);

    propagate_domain_opsets(
        &ctx.node_label,
        &ctx.node.target,
        ctx.builder.graph,
        &mut body_graph,
    )?;
    let mut scan_inputs = Vec::with_capacity(num_carries + num_scan_inputs);
    for c in init {
        scan_inputs.push(Some(c));
    }
    for x in xs {
        scan_inputs.push(Some(x));
    }

    let dir = i64::from(reverse);
    let mut attrs = vec![
        ("num_scan_inputs", Attribute::Int(num_scan_inputs as i64)),
        ("scan_input_axes", Attribute::Ints(vec![0; num_scan_inputs])),
        (
            "scan_input_directions",
            Attribute::Ints(vec![dir; num_scan_inputs]),
        ),
    ];
    if num_scan_outputs > 0 {
        attrs.push((
            "scan_output_axes",
            Attribute::Ints(vec![0; num_scan_outputs]),
        ));
        attrs.push((
            "scan_output_directions",
            Attribute::Ints(vec![dir; num_scan_outputs]),
        ));
    }

    let outs = ctx.builder.emit_with_subgraphs(
        "Scan",
        scan_inputs,
        &out_dtypes,
        attrs,
        vec![("body", body_graph)],
    );
    Ok(outs)
}

/// Inline an [`FxGraph`] directly into the current `IrBuilder`, binding `inputs` positionally.
fn inline_fx_graph(
    ctx: &mut LoweringCtx<'_, '_>,
    fx_graph: &FxGraph,
    bound_inputs: &[ValueId],
) -> Result<Vec<ValueId>> {
    let mut sub_env = ctx.env.clone();
    for (idx, in_arg) in fx_graph.inputs.iter().enumerate() {
        if let Some(in_name) = fx_arg_name(in_arg)
            && let Some(&val) = bound_inputs.get(idx)
        {
            sub_env.insert(in_name.to_string(), val);
        }
    }
    let mut merged_meta = ctx.fx_tensor_values.clone();
    for (k, v) in &fx_graph.tensor_values {
        merged_meta.insert(k.clone(), v.clone());
    }
    lower_fx_nodes_into(
        ctx.builder,
        &mut sub_env,
        ctx.constant_inputs,
        ctx.static_symints,
        &merged_meta,
        fx_graph,
    )
}

/// Lower `higher_order.invoke_subgraph(subgraph, identifier, *operands)` by inlining the subgraph.
fn lower_invoke_subgraph(ctx: &mut LoweringCtx<'_, '_>) -> Result<Vec<ValueId>> {
    let subgraph = graph_arg(ctx, "subgraph", 0)?;
    let mut operands = Vec::new();
    // PyTorch serializes invoke_subgraph operands either as positional args after `(subgraph, identifier)`
    // or as a named `operands` tensor tuple.
    if let Some(arg) = ctx.find_named("operands") {
        match arg {
            Argument::AsTensors(list) => {
                for t in list {
                    operands.push(ctx.resolve_tensor_name(&t.name)?);
                }
            }
            Argument::AsTensor(t) => operands.push(ctx.resolve_tensor_name(&t.name)?),
            _ => operands.push(ctx.arg_to_tensor(arg, "operands")?),
        }
    } else {
        for (idx, named) in ctx.node.inputs.iter().enumerate() {
            if idx == 0 || named.name == "subgraph" || named.name == "identifier" {
                continue;
            }
            if idx == 1 && matches!(named.arg, Argument::AsString(_) | Argument::AsNone(_)) {
                continue;
            }
            match &named.arg {
                Argument::AsTensors(list) => {
                    for t in list {
                        operands.push(ctx.resolve_tensor_name(&t.name)?);
                    }
                }
                Argument::AsNone(_) => {}
                other => operands.push(ctx.arg_to_tensor(other, &named.name)?),
            }
        }
    }
    inline_fx_graph(ctx, &subgraph.graph, &operands)
}

/// Explicit contract for a registered functionalizable in-place ATen mutation.
struct FunctionalMutationSpec {
    functional_target: &'static str,
    /// Name of the single mutated argument (always `"self"` for standard in-place ATen ops).
    mutated_arg: &'static str,
    /// Whether the underlying PyTorch op returns the mutated tensor (slot 0) in addition to mutating it.
    returns_self: bool,
}

fn resolve_functional_mutation_spec(canonical_inner: &str) -> Option<FunctionalMutationSpec> {
    let functional_target = match canonical_inner {
        "aten.add_.Tensor" => "aten.add.Tensor",
        "aten.add_.Scalar" => "aten.add.Scalar",
        "aten.sub_.Tensor" => "aten.sub.Tensor",
        "aten.sub_.Scalar" => "aten.sub.Scalar",
        "aten.mul_.Tensor" => "aten.mul.Tensor",
        "aten.mul_.Scalar" => "aten.mul.Scalar",
        "aten.div_.Tensor" => "aten.div.Tensor",
        "aten.div_.Scalar" => "aten.div.Scalar",
        "aten.div_.Tensor_mode" => "aten.div.Tensor_mode",
        "aten.div_.Scalar_mode" => "aten.div.Scalar_mode",
        "aten.copy_.default" => "aten.copy.default",
        "aten.zero_.default" => "aten.zero.default",
        "aten.fill_.Scalar" => "aten.fill.Scalar",
        "aten.fill_.Tensor" => "aten.fill.Tensor",
        "aten.relu_.default" => "aten.relu.default",
        "aten.silu_.default" => "aten.silu.default",
        "aten.sigmoid_.default" => "aten.sigmoid.default",
        "aten.tanh_.default" => "aten.tanh.default",
        "aten.abs_.default" => "aten.abs.default",
        "aten.neg_.default" => "aten.neg.default",
        "aten.exp_.default" => "aten.exp.default",
        "aten.log_.default" => "aten.log.default",
        "aten.sqrt_.default" => "aten.sqrt.default",
        "aten.clamp_.default" => "aten.clamp.default",
        "aten.clamp_.Tensor" => "aten.clamp.Tensor",
        "aten.clamp_min_.default" => "aten.clamp_min.default",
        "aten.clamp_max_.default" => "aten.clamp_max.default",
        "aten.masked_fill_.Scalar" => "aten.masked_fill.Scalar",
        "aten.masked_fill_.Tensor" => "aten.masked_fill.Tensor",
        "aten.scatter_.src" => "aten.scatter.src",
        "aten.scatter_.value" => "aten.scatter.value",
        "aten.scatter_add_.default" => "aten.scatter_add.default",
        "aten.index_put_.default" => "aten.index_put.default",
        "aten.pow_.Tensor_Scalar" => "aten.pow.Tensor_Scalar",
        "aten.pow_.Tensor_Tensor" => "aten.pow.Tensor_Tensor",
        _ => return None,
    };
    Some(FunctionalMutationSpec {
        functional_target,
        mutated_arg: "self",
        returns_self: true,
    })
}

/// Lower `higher_order.auto_functionalized` and `higher_order.auto_functionalized_v2`.
fn lower_auto_functionalized(ctx: &mut LoweringCtx<'_, '_>, is_v2: bool) -> Result<Vec<ValueId>> {
    let mutable_op_raw = ctx
        .find_arg("_mutable_op", 0)
        .ok_or_else(|| ctx.err("auto_functionalized missing required '_mutable_op' argument"))?;
    let raw_op_name = match mutable_op_raw {
        Argument::AsOperator(s) | Argument::AsString(s) => s.as_str(),
        other => {
            return Err(ctx.err(format!(
                "auto_functionalized expected AsOperator/AsString for '_mutable_op', got {other:?}"
            )));
        }
    };
    let canonical_inner = canonical_target(raw_op_name);
    let spec = resolve_functional_mutation_spec(canonical_inner).ok_or_else(|| {
        ctx.err(format!(
            "auto_functionalized inner op '{raw_op_name}' does not have a registered functional \
             mutation mapping in onnx-torch-importer; run `ep.run_decompositions()` or replace the \
             custom/mutating op with a functional equivalent before exporting"
        ))
    })?;
    let functional_target = spec.functional_target;

    // Collect bases (for v2) and inner op arguments.
    let mut bases: Vec<ValueId> = Vec::new();
    if is_v2 && let Some(all_bases_arg) = ctx.find_named("_all_bases") {
        match all_bases_arg {
            Argument::AsTensors(list) => {
                for t in list {
                    bases.push(ctx.resolve_tensor_name(&t.name)?);
                }
            }
            Argument::AsTensor(t) => bases.push(ctx.resolve_tensor_name(&t.name)?),
            Argument::AsNone(_) => {}
            other => {
                return Err(ctx.err(format!(
                    "auto_functionalized_v2 expected tensor list for '_all_bases', got {other:?}"
                )));
            }
        }
    }

    // Track v2 base-index bindings and optional slice view metadata per mutated arg name.
    struct BaseBinding {
        stem: String,
        base_idx: usize,
        slice_info: Option<(i64, i64, i64)>,
    }
    let mut base_bindings: Vec<BaseBinding> = Vec::new();
    let mut inner_inputs: Vec<NamedArgument> = Vec::new();

    if is_v2 {
        // Fail closed on strided/offset views (`AsStridedViewInfo`) instead of silently dropping them.
        for named in &ctx.node.inputs {
            if named.name.ends_with("_size")
                || named.name.ends_with("_stride")
                || named.name.ends_with("_storage_offset")
            {
                return Err(ctx.err(format!(
                    "auto_functionalized_v2 view metadata '{}' (as_strided / storage_offset view) \
                     is not supported; materialize the view or run `ep.run_decompositions()` before export",
                    named.name
                )));
            }
        }

        // Scan for complete `<arg>_slice_{dim,start,end}` tuples and reject partial/dynamic slice views.
        let mut slice_dims: HashMap<String, i64> = HashMap::new();
        let mut slice_starts: HashMap<String, i64> = HashMap::new();
        let mut slice_ends: HashMap<String, i64> = HashMap::new();
        let mut slice_stems: HashSet<String> = HashSet::new();
        for named in &ctx.node.inputs {
            if let Some(stem) = named.name.strip_suffix("_slice_dim") {
                slice_stems.insert(stem.to_string());
                if let Argument::AsInt(v) = named.arg {
                    slice_dims.insert(stem.to_string(), v);
                } else {
                    return Err(ctx.err(format!(
                        "auto_functionalized_v2 requires static int for '{}', got {:?}",
                        named.name, named.arg
                    )));
                }
            } else if let Some(stem) = named.name.strip_suffix("_slice_start") {
                slice_stems.insert(stem.to_string());
                if let Argument::AsInt(v) = named.arg {
                    slice_starts.insert(stem.to_string(), v);
                } else {
                    return Err(ctx.err(format!(
                        "auto_functionalized_v2 requires static int for '{}', got {:?}",
                        named.name, named.arg
                    )));
                }
            } else if let Some(stem) = named.name.strip_suffix("_slice_end") {
                slice_stems.insert(stem.to_string());
                if let Argument::AsInt(v) = named.arg {
                    slice_ends.insert(stem.to_string(), v);
                } else {
                    return Err(ctx.err(format!(
                        "auto_functionalized_v2 requires static int for '{}', got {:?}",
                        named.name, named.arg
                    )));
                }
            }
        }

        for named in &ctx.node.inputs {
            if named.name == "_mutable_op"
                || named.name == "_all_bases"
                || named.name == "_op_schema"
                || named.name.ends_with("_slice_dim")
                || named.name.ends_with("_slice_start")
                || named.name.ends_with("_slice_end")
            {
                continue;
            }
            if let Some(stem) = named.name.strip_suffix("_base_index") {
                let Argument::AsInt(base_idx) = named.arg else {
                    return Err(ctx.err(format!(
                        "auto_functionalized_v2 expected integer '{}', got {:?}",
                        named.name, named.arg
                    )));
                };
                let b_idx = usize::try_from(base_idx).map_err(|_| {
                    ctx.err(format!(
                        "auto_functionalized_v2 negative base index {base_idx} for '{stem}'"
                    ))
                })?;
                let slice_info = if slice_stems.contains(stem) {
                    match (
                        slice_dims.get(stem),
                        slice_starts.get(stem),
                        slice_ends.get(stem),
                    ) {
                        (Some(&d), Some(&s), Some(&e)) => Some((d, s, e)),
                        _ => {
                            return Err(ctx.err(format!(
                                "auto_functionalized_v2 has incomplete slice view metadata for '{stem}'; \
                                 expected all of _slice_dim, _slice_start, and _slice_end"
                            )));
                        }
                    }
                } else {
                    None
                };
                base_bindings.push(BaseBinding {
                    stem: stem.to_string(),
                    base_idx: b_idx,
                    slice_info,
                });
                continue;
            }
            inner_inputs.push(named.clone());
        }
        if base_bindings.len() != 1 || base_bindings[0].stem != spec.mutated_arg {
            return Err(ctx.err(format!(
                "auto_functionalized_v2 for '{raw_op_name}' expected exactly one mutated binding for '{}', \
                 found {:?}",
                spec.mutated_arg,
                base_bindings.iter().map(|b| b.stem.as_str()).collect::<Vec<_>>()
            )));
        }
    } else {
        for (idx, named) in ctx.node.inputs.iter().enumerate() {
            if idx == 0 || named.name == "_mutable_op" {
                continue;
            }
            inner_inputs.push(named.clone());
        }
    }

    // For v2, materialize each `<arg>` from `_all_bases[idx]` (slicing if slice view metadata exists)
    // and inject into a local env so the synthetic inner FxNode can reference it by name.
    let mut synthetic_env = ctx.env.clone();
    if is_v2 {
        for binding in &base_bindings {
            let base_val = *bases.get(binding.base_idx).ok_or_else(|| {
                ctx.err(format!(
                    "auto_functionalized_v2 base_index {} out of range for {} bases",
                    binding.base_idx,
                    bases.len()
                ))
            })?;
            let view_val = if let Some((dim, start, end)) = binding.slice_info {
                let st = ctx.builder.const_i64_vec(&[start]);
                let en = ctx.builder.const_i64_vec(&[end]);
                let ax = ctx.builder.const_i64_vec(&[dim]);
                ctx.builder.slice(base_val, st, en, Some(ax), None)
            } else {
                base_val
            };
            let synth_name = format!("__af_v2_{}", binding.stem);
            synthetic_env.insert(synth_name.clone(), view_val);
            inner_inputs.insert(
                0,
                NamedArgument {
                    name: binding.stem.clone(),
                    arg: Argument::AsTensor(TensorArgument { name: synth_name }),
                    kind: None,
                },
            );
        }
    }

    // Handle specialized zero-arg/fill in-place ops cleanly, or dispatch through standard lowering.
    let produced = if functional_target == "aten.zero.default" {
        let self_val = resolve_first_tensor(&inner_inputs, &synthetic_env, ctx)?;
        let sh = ctx.builder.shape(self_val, None, None);
        let dt = ctx.builder.dtype(self_val);
        vec![ctx.builder.constant_of_shape_int(sh, 0, dt)?]
    } else if matches!(functional_target, "aten.fill.Scalar" | "aten.fill.Tensor") {
        let self_val = resolve_first_tensor(&inner_inputs, &synthetic_env, ctx)?;
        let dt = ctx.builder.dtype(self_val);
        let sh = ctx.builder.shape(self_val, None, None);
        let val_arg = inner_inputs
            .iter()
            .find(|a| a.name == "value")
            .or_else(|| inner_inputs.get(1))
            .ok_or_else(|| ctx.err("auto_functionalized fill_ missing 'value' argument"))?;
        let fill_val = match &val_arg.arg {
            Argument::AsFloat(f) => ctx.builder.constant_of_shape(sh, f.0, dt)?,
            Argument::AsInt(i) => ctx.builder.constant_of_shape_int(sh, *i, dt)?,
            Argument::AsBool(b) => ctx.builder.constant_of_shape_int(sh, i64::from(*b), dt)?,
            Argument::AsTensor(t) => {
                let tv = *synthetic_env
                    .get(&t.name)
                    .ok_or_else(|| ctx.err(format!("unknown fill_ tensor '{}'", t.name)))?;
                let casted = ctx.builder.cast(tv, dt);
                ctx.builder.expand(casted, sh)
            }
            other => {
                return Err(ctx.err(format!(
                    "auto_functionalized fill_ unsupported value {other:?}"
                )));
            }
        };
        vec![fill_val]
    } else {
        let synthetic_node = FxNode {
            target: format!("torch.ops.{functional_target}"),
            inputs: inner_inputs,
            outputs: ctx.node.outputs.clone(),
            metadata: BTreeMap::new(),
            is_hop_single_tensor_return: None,
            name: ctx.node.name.clone(),
        };
        let mut inner_ctx = LoweringCtx {
            builder: ctx.builder,
            env: &mut synthetic_env,
            constant_inputs: ctx.constant_inputs,
            static_symints: ctx.static_symints,
            fx_tensor_values: ctx.fx_tensor_values,
            live_fx_values: ctx.live_fx_values,
            node: &synthetic_node,
            canonical_target: functional_target.to_string(),
            node_label: ctx.node_label.clone(),
        };
        match dispatch_node(&mut inner_ctx) {
            DispatchOutcome::Lowered(vs) => vs,
            DispatchOutcome::Error(e) => return Err(e),
            DispatchOutcome::Unsupported => {
                return Err(ctx.err(format!(
                    "auto_functionalized inner op '{raw_op_name}' (functional target '{functional_target}') \
                     is not supported in onnx-torch-importer"
                )));
            }
        }
    };

    if produced.len() != 1 {
        return Err(ctx.err(format!(
            "auto_functionalized inner op '{raw_op_name}' expected 1 tensor result, got {}",
            produced.len()
        )));
    }
    let mutated_val = produced[0];

    // Reconstruct exact output slots from the explicit mutation contract:
    // - v2: (op_return_slot_0, updated_bases...)
    // - v1: (op_return_slot_0, mutated_self_slot_1)
    if is_v2 {
        let mut updated_bases = bases;
        let binding = &base_bindings[0];
        let updated_base = if let Some((dim, start, end)) = binding.slice_info {
            scatter_slice_into_base(
                ctx,
                updated_bases[binding.base_idx],
                mutated_val,
                dim,
                start,
                end,
            )?
        } else {
            mutated_val
        };
        updated_bases[binding.base_idx] = updated_base;

        let expected_outs = 1 + updated_bases.len();
        if ctx.node.outputs.len() != expected_outs {
            return Err(ctx.err(format!(
                "auto_functionalized_v2 for '{raw_op_name}' expected {expected_outs} output slots \
                 (1 return + {} base(s)), got {}",
                updated_bases.len(),
                ctx.node.outputs.len()
            )));
        }
        let mut final_outs = Vec::with_capacity(expected_outs);
        final_outs.push(mutated_val);
        final_outs.extend(updated_bases);
        return Ok(final_outs);
    }

    if ctx.node.outputs.len() != 2 {
        return Err(ctx.err(format!(
            "auto_functionalized for '{raw_op_name}' expected 2 output slots (return, mutated '{}'), got {}",
            spec.mutated_arg,
            ctx.node.outputs.len()
        )));
    }
    let _ = spec.returns_self;
    Ok(vec![mutated_val, mutated_val])
}

fn resolve_first_tensor(
    inputs: &[NamedArgument],
    env: &HashMap<String, ValueId>,
    ctx: &LoweringCtx<'_, '_>,
) -> Result<ValueId> {
    let arg = inputs
        .iter()
        .find(|a| a.name == "self" || a.name == "input")
        .or_else(|| inputs.first())
        .ok_or_else(|| ctx.err("auto_functionalized inner op missing target tensor"))?;
    match &arg.arg {
        Argument::AsTensor(t) | Argument::AsOptionalTensor(OptionalTensorArgument::AsTensor(t)) => {
            env.get(&t.name)
                .copied()
                .ok_or_else(|| ctx.err(format!("unknown tensor '{}'", t.name)))
        }
        other => Err(ctx.err(format!(
            "auto_functionalized expected tensor target, got {other:?}"
        ))),
    }
}

fn scatter_slice_into_base(
    ctx: &mut LoweringCtx<'_, '_>,
    base: ValueId,
    src: ValueId,
    dim: i64,
    start: i64,
    end: i64,
) -> Result<ValueId> {
    let rank = ctx
        .builder
        .rank(base)
        .ok_or_else(|| ctx.err("auto_functionalized_v2 slice mutation requires known base rank"))?;
    let norm_dim = ctx.normalize_axis(dim, rank)?;
    let dt = ctx.builder.dtype(base);
    let src_cast = ctx.builder.cast(src, dt);
    let zero = ctx.builder.const_i64_vec(&[0]);
    let start_v = ctx.builder.const_i64_vec(&[start]);
    let end_v = ctx.builder.const_i64_vec(&[end]);
    let dim_len = ctx.builder.shape(base, Some(norm_dim), Some(norm_dim + 1));
    let axes = ctx.builder.const_i64_vec(&[norm_dim]);

    let prefix = ctx.builder.slice(base, zero, start_v, Some(axes), None);
    let suffix = ctx.builder.slice(base, end_v, dim_len, Some(axes), None);
    Ok(ctx.builder.concat(&[prefix, src_cast, suffix], norm_dim))
}
