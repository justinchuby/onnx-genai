//! In-memory packaging of Mobius GGUF graphs into portable `pkg.gguf`
//! model-local function calls (lowering strictly to standard ONNX opset 29).
//!
//! Mobius constructs models with canonical ONNX operators (`DequantizePacked`,
//! `Transpose`, `MatMul`, `Gather`, `GroupedMatMul`, `Cast`) and never emits
//! EP-private `pkg.nxrt._private` ops. Calling [`package_gguf_functions`]
//! rewrites packed and half-precision weight-consumer chains in-place into
//! verified `pkg.gguf` function calls backed by standard opset-29
//! `ModelFunction` bodies in `graph.model_functions`, so native EPs can claim
//! and execute them directly even with `OptimizationLevel::Disabled` and
//! without a protobuf export/reload round-trip.

use std::collections::{HashMap, HashSet};

use onnx_runtime_ir::dequantize_packed::Format;
use onnx_runtime_ir::onnx::FunctionProto;
use onnx_runtime_ir::{
    Attribute, DataType, Dim, Graph, ModelFunctionKey, Node, NodeId, ValueId, gguf_functions,
};

use crate::Result;

fn parse_dequantize_packed(node: &Node) -> Option<(ValueId, Format, Vec<i64>, DataType)> {
    if !node.domain().is_empty() || node.op_type != "DequantizePacked" {
        return None;
    }
    let w = node.inputs().first().copied().flatten()?;
    let format_bytes = match node.attributes.get("format")? {
        Attribute::String(bytes) => bytes,
        _ => return None,
    };
    let format_str = std::str::from_utf8(format_bytes).ok()?;
    let format = Format::parse(format_str)?;
    let shape = match node.attributes.get("shape")? {
        Attribute::Ints(dims) => dims.clone(),
        _ => return None,
    };
    let output_dtype = match node.attributes.get("output_dtype") {
        Some(Attribute::Int(code)) => DataType::from_onnx(i32::try_from(*code).ok()?)?,
        Some(_) => return None,
        None => DataType::Float32,
    };
    Some((w, format, shape, output_dtype))
}

fn is_2d_transpose(node: &Node) -> bool {
    if !node.domain().is_empty() || node.op_type != "Transpose" {
        return false;
    }
    match node.attributes.get("perm") {
        Some(Attribute::Ints(perm)) => perm.as_slice() == [1, 0],
        _ => false,
    }
}

fn is_axis0_gather(node: &Node) -> bool {
    if !node.domain().is_empty() || node.op_type != "Gather" {
        return false;
    }
    matches!(node.attributes.get("axis"), None | Some(Attribute::Int(0)))
}

fn is_transb_matmul_gemm(node: &Node) -> bool {
    if !node.domain().is_empty() || node.op_type != "Gemm" {
        return false;
    }
    if node.inputs().get(2).copied().flatten().is_some() {
        return false;
    }
    if !matches!(node.attributes.get("transB"), Some(Attribute::Int(1))) {
        return false;
    }
    if let Some(attr) = node.attributes.get("transA")
        && !matches!(attr, Attribute::Int(0))
    {
        return false;
    }
    if let Some(attr) = node.attributes.get("alpha")
        && !matches!(attr, Attribute::Float(v) if *v == 1.0)
    {
        return false;
    }
    true
}

fn is_transb_grouped_matmul(node: &Node) -> bool {
    if !node.domain().is_empty() || node.op_type != "GroupedMatMul" {
        return false;
    }
    matches!(node.attributes.get("transB"), Some(Attribute::Int(1)))
}

fn is_live_output(graph: &Graph, value: ValueId, graph_outputs: &HashSet<ValueId>) -> bool {
    graph_outputs.contains(&value) || !graph.value(value).consumers().is_empty()
}

fn make_call_node(
    name: String,
    func: &FunctionProto,
    inputs: Vec<Option<ValueId>>,
    output: ValueId,
) -> Node {
    let mut node = Node::new(NodeId(0), func.name.as_str(), inputs, vec![output]);
    node.name = name;
    node.set_domain(func.domain.clone());
    node.overload = func.overload.clone();
    node.version = Some(gguf_functions::VERSION);
    node
}

/// Package packed (`DequantizePacked`) and half-precision weight linear/lookup
/// chains inside `graph` into verified `pkg.gguf` model-local function calls
/// backed by canonical standard ONNX opset-29 `ModelFunction` definitions.
///
/// Returns the number of `pkg.gguf` call sites introduced. Existing nodes that
/// do not match a verified `pkg.gguf` contract are left untouched.
pub fn package_gguf_functions(graph: &mut Graph) -> Result<usize> {
    let graph_outputs: HashSet<ValueId> = graph.outputs().iter().copied().collect();
    let mut claimed_nodes: HashSet<NodeId> = HashSet::new();
    let mut replacements: Vec<(Vec<NodeId>, Node)> = Vec::new();
    let mut new_functions: HashMap<ModelFunctionKey, FunctionProto> = HashMap::new();

    let node_ids: Vec<NodeId> = graph.nodes().keys().collect();

    // Pass 1: Fuse packed and half-precision consumer chains:
    // - DequantizePacked -> Gemm(transB=1, no C) or DequantizePacked -> Transpose([1,0]) -> MatMul
    //   => pkg.gguf::MulMat (PackedMulMat)
    // - [Cast](F16/BF16 init) -> Gemm(transB=1, no C) or -> Transpose([1,0]) -> MatMul
    //   => pkg.gguf::MulMat (HalfMulMat)
    // - DequantizePacked -> Gather(axis=0) => pkg.gguf::GetRows (PackedGetRows)
    // - DequantizePacked -> GroupedMatMul(transB=1) => pkg.gguf::MulMatId (PackedRouted)
    for &nid in &node_ids {
        if claimed_nodes.contains(&nid) {
            continue;
        }
        let Some(node) = graph.try_node(nid) else {
            continue;
        };
        if !node.domain().is_empty() {
            continue;
        }
        match node.op_type.as_str() {
            "Gemm" | "MatMul" => {
                let is_gemm = node.op_type == "Gemm";
                if is_gemm && !is_transb_matmul_gemm(node) {
                    continue;
                }
                let (Some(x_id), Some(rhs_id), Some(y_id)) = (
                    node.inputs().first().copied().flatten(),
                    node.inputs().get(1).copied().flatten(),
                    node.outputs().first().copied().flatten(),
                ) else {
                    continue;
                };
                if !is_live_output(graph, y_id, &graph_outputs) {
                    continue;
                }
                let x_dtype = graph.value(x_id).dtype();
                let y_dtype = graph.value(y_id).dtype();
                if !gguf_functions::is_float_compute_dtype(x_dtype)
                    || !gguf_functions::is_float_compute_dtype(y_dtype)
                {
                    continue;
                }
                let (pre_t_id, t_nid_opt) = if is_gemm {
                    (rhs_id, None)
                } else {
                    let Some(t_nid) = graph.value(rhs_id).producer() else {
                        continue;
                    };
                    if claimed_nodes.contains(&t_nid)
                        || graph_outputs.contains(&rhs_id)
                        || graph.value(rhs_id).consumers().len() != 1
                    {
                        continue;
                    }
                    let t_node = graph.node(t_nid);
                    if !is_2d_transpose(t_node) {
                        continue;
                    }
                    let Some(src_id) = t_node.inputs().first().copied().flatten() else {
                        continue;
                    };
                    (src_id, Some(t_nid))
                };
                // Case 1a: DequantizePacked -> (Gemm(transB=1) | Transpose -> MatMul)
                if let Some(dq_nid) = graph.value(pre_t_id).producer()
                    && !claimed_nodes.contains(&dq_nid)
                    && !graph_outputs.contains(&pre_t_id)
                    && graph.value(pre_t_id).consumers().len() == 1
                    && let Some((w_id, format, shape, _dq_out_dtype)) =
                        parse_dequantize_packed(graph.node(dq_nid))
                    && shape.len() == 2
                    && graph.value(w_id).dtype() == DataType::Uint8
                {
                    let Some(func) = gguf_functions::packed_mul_mat_typed(
                        format, shape[0], shape[1], x_dtype, y_dtype,
                    ) else {
                        continue;
                    };
                    let call = make_call_node(
                        node.name.clone(),
                        &func,
                        vec![Some(x_id), Some(w_id)],
                        y_id,
                    );
                    new_functions.insert(ModelFunctionKey::from_function(&func), func);
                    let mut removed = vec![nid, dq_nid];
                    if let Some(t_nid) = t_nid_opt {
                        removed.push(t_nid);
                    }
                    claimed_nodes.extend(removed.iter().copied());
                    replacements.push((removed, call));
                    continue;
                }

                // Case 1b: F16/BF16 initializer -> [Cast] -> (Gemm(transB=1) | Transpose -> MatMul)
                let (w_id, cast_nid) = if let Some(c_nid) = graph.value(pre_t_id).producer()
                    && !claimed_nodes.contains(&c_nid)
                    && !graph_outputs.contains(&pre_t_id)
                    && graph.value(pre_t_id).consumers().len() == 1
                    && graph.node(c_nid).domain().is_empty()
                    && graph.node(c_nid).op_type == "Cast"
                {
                    let Some(src_id) = graph.node(c_nid).inputs().first().copied().flatten() else {
                        continue;
                    };
                    (src_id, Some(c_nid))
                } else {
                    (pre_t_id, None)
                };
                if graph.initializers().contains_key(&w_id) {
                    let w_val = graph.value(w_id);
                    if matches!(w_val.dtype(), DataType::Float16 | DataType::BFloat16)
                        && let [Dim::Static(width), Dim::Static(depth)] = w_val.shape()
                        && let (Ok(width), Ok(depth)) =
                            (i64::try_from(*width), i64::try_from(*depth))
                    {
                        let Some(func) = (gguf_functions::HalfMulMat {
                            weight_dtype: w_val.dtype(),
                            width,
                            depth,
                            activation_dtype: x_dtype,
                            output_dtype: y_dtype,
                        })
                        .function() else {
                            continue;
                        };
                        let call = make_call_node(
                            node.name.clone(),
                            &func,
                            vec![Some(x_id), Some(w_id)],
                            y_id,
                        );
                        new_functions.insert(ModelFunctionKey::from_function(&func), func);
                        let mut removed = vec![nid];
                        if let Some(t_nid) = t_nid_opt {
                            removed.push(t_nid);
                        }
                        if let Some(c_nid) = cast_nid {
                            removed.push(c_nid);
                        }
                        claimed_nodes.extend(removed.iter().copied());
                        replacements.push((removed, call));
                    }
                }
            }
            "Gather" if is_axis0_gather(node) => {
                let (Some(table_id), Some(ids_id), Some(y_id)) = (
                    node.inputs().first().copied().flatten(),
                    node.inputs().get(1).copied().flatten(),
                    node.outputs().first().copied().flatten(),
                ) else {
                    continue;
                };
                if !is_live_output(graph, y_id, &graph_outputs) {
                    continue;
                }
                let Some(dq_nid) = graph.value(table_id).producer() else {
                    continue;
                };
                if claimed_nodes.contains(&dq_nid)
                    || graph_outputs.contains(&table_id)
                    || graph.value(table_id).consumers().len() != 1
                {
                    continue;
                }
                let Some((w_id, format, shape, _dq_out_dtype)) =
                    parse_dequantize_packed(graph.node(dq_nid))
                else {
                    continue;
                };
                if shape.len() != 2 || graph.value(w_id).dtype() != DataType::Uint8 {
                    continue;
                }
                let output_dtype = graph.value(y_id).dtype();
                let Some(func) = (gguf_functions::PackedGetRows {
                    format,
                    shape,
                    batch_dims: 0,
                    output_dtype,
                })
                .function() else {
                    continue;
                };
                let call = make_call_node(
                    node.name.clone(),
                    &func,
                    vec![Some(w_id), Some(ids_id)],
                    y_id,
                );
                new_functions.insert(ModelFunctionKey::from_function(&func), func);
                claimed_nodes.extend([nid, dq_nid]);
                replacements.push((vec![nid, dq_nid], call));
            }
            "GroupedMatMul" if is_transb_grouped_matmul(node) => {
                let (Some(x_id), Some(bank_id), Some(ids_id), Some(y_id)) = (
                    node.inputs().first().copied().flatten(),
                    node.inputs().get(1).copied().flatten(),
                    node.inputs().get(2).copied().flatten(),
                    node.outputs().first().copied().flatten(),
                ) else {
                    continue;
                };
                if !is_live_output(graph, y_id, &graph_outputs) {
                    continue;
                }
                let Some(dq_nid) = graph.value(bank_id).producer() else {
                    continue;
                };
                if claimed_nodes.contains(&dq_nid)
                    || graph_outputs.contains(&bank_id)
                    || graph.value(bank_id).consumers().len() != 1
                {
                    continue;
                }
                let Some((w_id, format, shape, _dq_out_dtype)) =
                    parse_dequantize_packed(graph.node(dq_nid))
                else {
                    continue;
                };
                if shape.len() != 3 || graph.value(w_id).dtype() != DataType::Uint8 {
                    continue;
                }
                let x_dtype = graph.value(x_id).dtype();
                let y_dtype = graph.value(y_id).dtype();
                let Some(func) = (gguf_functions::PackedRouted {
                    gate: format,
                    up: None,
                    shape: [shape[0], shape[1], shape[2]],
                })
                .function_typed(x_dtype, y_dtype) else {
                    continue;
                };
                let call = make_call_node(
                    node.name.clone(),
                    &func,
                    vec![Some(x_id), Some(w_id), Some(ids_id)],
                    y_id,
                );
                new_functions.insert(ModelFunctionKey::from_function(&func), func);
                claimed_nodes.extend([nid, dq_nid]);
                replacements.push((vec![nid, dq_nid], call));
            }
            _ => {}
        }
    }

    // Pass 2: Package any remaining standalone `DequantizePacked` nodes into
    // `pkg.gguf::Dequantize` so no bare `DequantizePacked` opset-29 nodes remain
    // unpackaged when callers request direct `pkg.gguf` packaging.
    for &nid in &node_ids {
        if claimed_nodes.contains(&nid) {
            continue;
        }
        let Some(node) = graph.try_node(nid) else {
            continue;
        };
        let Some((w_id, format, shape, output_dtype)) = parse_dequantize_packed(node) else {
            continue;
        };
        let Some(y_id) = node.outputs().first().copied().flatten() else {
            continue;
        };
        if !is_live_output(graph, y_id, &graph_outputs)
            || graph.value(w_id).dtype() != DataType::Uint8
        {
            continue;
        }
        let Some(func) = (gguf_functions::PackedDequantize {
            format,
            shape,
            output_dtype,
        })
        .function() else {
            continue;
        };
        let call = make_call_node(node.name.clone(), &func, vec![Some(w_id)], y_id);
        new_functions.insert(ModelFunctionKey::from_function(&func), func);
        claimed_nodes.insert(nid);
        replacements.push((vec![nid], call));
    }

    if replacements.is_empty() {
        return Ok(0);
    }

    let packaged = replacements.len();
    graph.replace_node_groups(replacements, &graph_outputs);
    graph.set_opset_import(gguf_functions::DOMAIN, gguf_functions::VERSION as u64);

    let ir_version = graph.ir_version;
    let model_metadata = graph.model_metadata_props.clone();
    for (key, func) in new_functions {
        if let std::collections::hash_map::Entry::Vacant(entry) = graph.model_functions.entry(key) {
            let model_fn = onnx_runtime_loader::build_model_function(
                &func,
                ir_version,
                model_metadata.clone(),
            )?;
            entry.insert(model_fn);
        }
    }

    gguf_functions::stamp_verified_in_graph(graph);
    Ok(packaged)
}
