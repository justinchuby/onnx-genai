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
    if node.inputs().get(3).copied().flatten().is_some() {
        return false;
    }
    matches!(node.attributes.get("transB"), Some(Attribute::Int(1)))
}

fn is_cast_to_f32(node: &Node) -> bool {
    if !node.domain().is_empty() || node.op_type != "Cast" {
        return false;
    }
    node.attributes
        .get("to")
        .and_then(Attribute::as_int)
        .and_then(|code| i32::try_from(code).ok())
        .and_then(DataType::from_onnx)
        == Some(DataType::Float32)
}

fn is_live_output(graph: &Graph, value: ValueId, protected: &HashSet<ValueId>) -> bool {
    protected.contains(&value) || !graph.value(value).consumers().is_empty()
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

fn catalog_conflicts(graph: &Graph, key: &ModelFunctionKey, func: &FunctionProto) -> bool {
    let Some(existing) = graph.model_functions.get(key) else {
        return false;
    };
    let existing_tag = gguf_functions::verify_tag(&existing.declaration);
    let candidate_tag = gguf_functions::verify_tag(func);
    existing_tag.is_none() || existing_tag != candidate_tag || existing.declaration != *func
}

/// Package packed (`DequantizePacked`) and half-precision weight linear/lookup
/// chains inside `graph` into verified `pkg.gguf` model-local function calls
/// backed by canonical standard ONNX opset-29 `ModelFunction` definitions.
///
/// Returns the number of `pkg.gguf` call sites introduced. Existing nodes that
/// do not match a verified `pkg.gguf` contract are left untouched.
pub fn package_gguf_functions(graph: &mut Graph) -> Result<usize> {
    let graph_outputs: HashSet<ValueId> = graph.outputs().iter().copied().collect();
    let mut protected_intermediates: HashSet<ValueId> = graph_outputs.clone();
    for captured in graph.captured_inputs_by_node().values() {
        protected_intermediates.extend(captured.iter().copied());
    }
    let mut claimed_nodes: HashSet<NodeId> = HashSet::new();
    let mut replacements: Vec<(Vec<NodeId>, Node)> = Vec::new();
    let mut new_functions: HashMap<ModelFunctionKey, FunctionProto> = HashMap::new();

    let node_ids: Vec<NodeId> = graph.nodes().keys().collect();

    // Pass 1: Fuse packed and half-precision consumer chains:
    // - DequantizePacked -> Gemm(transB=1, no C) or DequantizePacked -> Transpose([1,0]) -> MatMul
    //   => pkg.gguf::MulMat (PackedMulMat)
    // - [Cast(to=F32)](F16/BF16 init) -> Gemm(transB=1, no C) or -> Transpose([1,0]) -> MatMul
    //   => pkg.gguf::MulMat (HalfMulMat)
    // - DequantizePacked -> Gather(axis=0) => pkg.gguf::GetRows (PackedGetRows)
    // - DequantizePacked -> GroupedMatMul(transB=1, no bias) => pkg.gguf::MulMatId (PackedRouted, strict)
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
                if !is_live_output(graph, y_id, &protected_intermediates) {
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
                        || protected_intermediates.contains(&rhs_id)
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
                // Case 1a: DequantizePacked(F32) -> (Gemm(transB=1) | Transpose -> MatMul)
                if let Some(dq_nid) = graph.value(pre_t_id).producer()
                    && !claimed_nodes.contains(&dq_nid)
                    && !protected_intermediates.contains(&pre_t_id)
                    && graph.value(pre_t_id).consumers().len() == 1
                    && let Some((w_id, format, shape, dq_out_dtype)) =
                        parse_dequantize_packed(graph.node(dq_nid))
                    && dq_out_dtype == DataType::Float32
                    && shape.len() == 2
                    && graph.value(w_id).dtype() == DataType::Uint8
                {
                    let Some(func) = gguf_functions::packed_mul_mat_typed(
                        format, shape[0], shape[1], x_dtype, y_dtype,
                    ) else {
                        continue;
                    };
                    let key = ModelFunctionKey::from_function(&func);
                    if catalog_conflicts(graph, &key, &func) {
                        continue;
                    }
                    let call = make_call_node(
                        node.name.clone(),
                        &func,
                        vec![Some(x_id), Some(w_id)],
                        y_id,
                    );
                    new_functions.insert(key, func);
                    let mut removed = vec![nid, dq_nid];
                    if let Some(t_nid) = t_nid_opt {
                        removed.push(t_nid);
                    }
                    claimed_nodes.extend(removed.iter().copied());
                    replacements.push((removed, call));
                    continue;
                }

                // Case 1b: F16/BF16 initializer -> [Cast(to=F32)] -> (Gemm(transB=1) | Transpose -> MatMul)
                let (w_id, cast_nid) = if let Some(c_nid) = graph.value(pre_t_id).producer()
                    && !claimed_nodes.contains(&c_nid)
                    && !protected_intermediates.contains(&pre_t_id)
                    && graph.value(pre_t_id).consumers().len() == 1
                    && is_cast_to_f32(graph.node(c_nid))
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
                        let key = ModelFunctionKey::from_function(&func);
                        if catalog_conflicts(graph, &key, &func) {
                            continue;
                        }
                        let call = make_call_node(
                            node.name.clone(),
                            &func,
                            vec![Some(x_id), Some(w_id)],
                            y_id,
                        );
                        new_functions.insert(key, func);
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
                if !is_live_output(graph, y_id, &protected_intermediates) {
                    continue;
                }
                let Some(dq_nid) = graph.value(table_id).producer() else {
                    continue;
                };
                if claimed_nodes.contains(&dq_nid)
                    || protected_intermediates.contains(&table_id)
                    || graph.value(table_id).consumers().len() != 1
                {
                    continue;
                }
                let Some((w_id, format, shape, dq_out_dtype)) =
                    parse_dequantize_packed(graph.node(dq_nid))
                else {
                    continue;
                };
                let output_dtype = graph.value(y_id).dtype();
                if shape.len() != 2
                    || graph.value(w_id).dtype() != DataType::Uint8
                    || dq_out_dtype != output_dtype
                {
                    continue;
                }
                let Some(func) = (gguf_functions::PackedGetRows {
                    format,
                    shape,
                    batch_dims: 0,
                    output_dtype,
                })
                .function() else {
                    continue;
                };
                let key = ModelFunctionKey::from_function(&func);
                if catalog_conflicts(graph, &key, &func) {
                    continue;
                }
                let call = make_call_node(
                    node.name.clone(),
                    &func,
                    vec![Some(w_id), Some(ids_id)],
                    y_id,
                );
                new_functions.insert(key, func);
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
                if !is_live_output(graph, y_id, &protected_intermediates) {
                    continue;
                }
                let Some(dq_nid) = graph.value(bank_id).producer() else {
                    continue;
                };
                if claimed_nodes.contains(&dq_nid)
                    || protected_intermediates.contains(&bank_id)
                    || graph.value(bank_id).consumers().len() != 1
                {
                    continue;
                }
                let Some((w_id, format, shape, dq_out_dtype)) =
                    parse_dequantize_packed(graph.node(dq_nid))
                else {
                    continue;
                };
                if shape.len() != 3
                    || dq_out_dtype != DataType::Float32
                    || graph.value(w_id).dtype() != DataType::Uint8
                {
                    continue;
                }
                let x_dtype = graph.value(x_id).dtype();
                let y_dtype = graph.value(y_id).dtype();
                let Some(func) = (gguf_functions::PackedRouted {
                    gate: format,
                    up: None,
                    shape: [shape[0], shape[1], shape[2]],
                    skip_minus_one: false,
                })
                .function_typed(x_dtype, y_dtype) else {
                    continue;
                };
                let key = ModelFunctionKey::from_function(&func);
                if catalog_conflicts(graph, &key, &func) {
                    continue;
                }
                let call = make_call_node(
                    node.name.clone(),
                    &func,
                    vec![Some(x_id), Some(w_id), Some(ids_id)],
                    y_id,
                );
                new_functions.insert(key, func);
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
        if !is_live_output(graph, y_id, &protected_intermediates)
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
        let key = ModelFunctionKey::from_function(&func);
        if catalog_conflicts(graph, &key, &func) {
            continue;
        }
        let call = make_call_node(node.name.clone(), &func, vec![Some(w_id)], y_id);
        new_functions.insert(key, func);
        claimed_nodes.insert(nid);
        replacements.push((vec![nid], call));
    }

    if replacements.is_empty() {
        return Ok(0);
    }

    // Build and validate all new ModelFunctions BEFORE mutating `graph` so any
    // loader error leaves the graph completely untouched.
    let ir_version = graph.ir_version;
    let model_metadata = graph.model_metadata_props.clone();
    let mut built_functions = Vec::new();
    for (key, func) in new_functions {
        if !graph.model_functions.contains_key(&key) {
            let model_fn = onnx_runtime_loader::build_model_function(
                &func,
                ir_version,
                model_metadata.clone(),
            )?;
            built_functions.push((key, model_fn));
        }
    }

    let packaged = replacements.len();
    graph.replace_node_groups(replacements, &graph_outputs);
    graph.set_opset_import(gguf_functions::DOMAIN, gguf_functions::VERSION as u64);
    for (key, model_fn) in built_functions {
        graph.model_functions.insert(key, model_fn);
    }

    gguf_functions::stamp_verified_in_graph(graph);
    Ok(packaged)
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{TensorData, ValueId, WeightRef};
    use std::sync::Arc;

    fn add_val(graph: &mut Graph, name: &str, dtype: DataType, shape: Vec<Dim>) -> ValueId {
        let id = graph.create_value(dtype, shape);
        graph.value_mut(id).set_name(Some(name.into()));
        id
    }

    fn add_q4_weight(graph: &mut Graph, name: &str, dims: &[usize]) -> ValueId {
        let elems: usize = dims.iter().product();
        let bytes = elems / 32 * 18;
        let id = add_val(graph, name, DataType::Uint8, vec![Dim::Static(bytes)]);
        graph.set_initializer(
            id,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::Uint8,
                vec![bytes],
                vec![0u8; bytes],
            ))),
        );
        id
    }

    fn push_node(
        graph: &mut Graph,
        op_type: &str,
        name: &str,
        inputs: Vec<Option<ValueId>>,
        outputs: Vec<Option<ValueId>>,
        attrs: Vec<(&str, Attribute)>,
    ) -> NodeId {
        let mut node = Node::new(NodeId(0), op_type, Vec::new(), Vec::new());
        node.name = name.to_string();
        for (k, v) in attrs {
            node.attributes.insert(k.to_string(), v);
        }
        let nid = graph.insert_node(node);
        graph.set_node_inputs(nid, inputs);
        graph.set_node_outputs(nid, outputs);
        nid
    }

    fn make_base_graph() -> Graph {
        let mut g = Graph::new();
        g.name = "pkg_gguf_unit".into();
        g.set_opset_import("", 29);
        g
    }

    #[test]
    fn skips_bias_bearing_grouped_matmul() {
        let mut g = make_base_graph();
        let x = add_val(
            &mut g,
            "x",
            DataType::Float32,
            vec![Dim::Static(2), Dim::Static(32)],
        );
        let ids = add_val(&mut g, "ids", DataType::Int64, vec![Dim::Static(2)]);
        let bias = add_val(
            &mut g,
            "bias",
            DataType::Float32,
            vec![Dim::Static(2), Dim::Static(32)],
        );
        let w = add_q4_weight(&mut g, "w", &[2, 32, 32]);
        let dq = add_val(
            &mut g,
            "dq",
            DataType::Float32,
            vec![Dim::Static(2), Dim::Static(32), Dim::Static(32)],
        );
        let y = add_val(
            &mut g,
            "y",
            DataType::Float32,
            vec![Dim::Static(2), Dim::Static(32)],
        );
        g.set_inputs(vec![x, ids, bias]);
        g.set_outputs(vec![y]);
        push_node(
            &mut g,
            "DequantizePacked",
            "dq_node",
            vec![Some(w)],
            vec![Some(dq)],
            vec![
                (
                    "format",
                    Attribute::String(Format::Q4_0.name().as_bytes().to_vec()),
                ),
                ("shape", Attribute::Ints(vec![2, 32, 32])),
                ("output_dtype", Attribute::Int(1)),
            ],
        );
        push_node(
            &mut g,
            "GroupedMatMul",
            "gmm_node",
            vec![Some(x), Some(dq), Some(ids), Some(bias)],
            vec![Some(y)],
            vec![("transB", Attribute::Int(1))],
        );

        package_gguf_functions(&mut g).expect("package");
        assert!(
            g.nodes()
                .values()
                .any(|n| n.domain().is_empty() && n.op_type == "GroupedMatMul"),
            "bias-bearing GroupedMatMul must NOT be packaged into MulMatId"
        );
        assert!(
            g.nodes()
                .values()
                .all(|n| !(n.domain() == gguf_functions::DOMAIN && n.op_type == "MulMatId")),
            "bias-bearing GroupedMatMul must not produce pkg.gguf::MulMatId"
        );
    }

    #[test]
    fn preserves_strict_negative_route_semantics() {
        let mut g = make_base_graph();
        let x = add_val(
            &mut g,
            "x",
            DataType::Float32,
            vec![Dim::Static(2), Dim::Static(32)],
        );
        let ids = add_val(&mut g, "ids", DataType::Int64, vec![Dim::Static(2)]);
        let w = add_q4_weight(&mut g, "w", &[2, 32, 32]);
        let dq = add_val(
            &mut g,
            "dq",
            DataType::Float32,
            vec![Dim::Static(2), Dim::Static(32), Dim::Static(32)],
        );
        let y = add_val(
            &mut g,
            "y",
            DataType::Float32,
            vec![Dim::Static(2), Dim::Static(32)],
        );
        g.set_inputs(vec![x, ids]);
        g.set_outputs(vec![y]);
        push_node(
            &mut g,
            "DequantizePacked",
            "dq_node",
            vec![Some(w)],
            vec![Some(dq)],
            vec![
                (
                    "format",
                    Attribute::String(Format::Q4_0.name().as_bytes().to_vec()),
                ),
                ("shape", Attribute::Ints(vec![2, 32, 32])),
                ("output_dtype", Attribute::Int(1)),
            ],
        );
        push_node(
            &mut g,
            "GroupedMatMul",
            "gmm_node",
            vec![Some(x), Some(dq), Some(ids)],
            vec![Some(y)],
            vec![("transB", Attribute::Int(1))],
        );

        let packaged = package_gguf_functions(&mut g).expect("package");
        assert_eq!(packaged, 1);
        let mm_id = g
            .nodes()
            .values()
            .find(|n| n.domain() == gguf_functions::DOMAIN && n.op_type == "MulMatId")
            .expect("packaged MulMatId");
        match gguf_functions::parse_verified(mm_id) {
            Some(gguf_functions::VerifiedGgufOp::PackedRouted { config, .. }) => {
                assert!(
                    !config.skip_minus_one,
                    "GroupedMatMul without skip_minus_one must preserve strict negative route semantics"
                );
            }
            other => panic!("expected PackedRouted, got {other:?}"),
        }
    }

    #[test]
    fn preserves_narrowing_bf16_to_fp16_cast_on_half_weight() {
        // BF16 initializer -> Cast(to=FP16) -> Transpose([1,0]) -> MatMul(FP16, FP16):
        // stripping the narrowing BF16 -> FP16 Cast into HalfMulMat (which lowers via
        // Cast(to=F32)) would change rounding semantics, so Cast + MatMul must stay intact.
        let mut g = make_base_graph();
        let x = add_val(
            &mut g,
            "x",
            DataType::Float16,
            vec![Dim::Static(1), Dim::Static(32)],
        );
        let w = add_val(
            &mut g,
            "w_bf16",
            DataType::BFloat16,
            vec![Dim::Static(32), Dim::Static(32)],
        );
        g.set_initializer(
            w,
            WeightRef::Inline(Arc::new(TensorData::from_raw(
                DataType::BFloat16,
                vec![32, 32],
                vec![0u8; 32 * 32 * 2],
            ))),
        );
        let w_f16 = add_val(
            &mut g,
            "w_f16",
            DataType::Float16,
            vec![Dim::Static(32), Dim::Static(32)],
        );
        let wt = add_val(
            &mut g,
            "wt",
            DataType::Float16,
            vec![Dim::Static(32), Dim::Static(32)],
        );
        let y = add_val(
            &mut g,
            "y",
            DataType::Float16,
            vec![Dim::Static(1), Dim::Static(32)],
        );
        g.set_inputs(vec![x]);
        g.set_outputs(vec![y]);
        push_node(
            &mut g,
            "Cast",
            "cast_bf16_to_f16",
            vec![Some(w)],
            vec![Some(w_f16)],
            vec![("to", Attribute::Int(DataType::Float16.to_onnx() as i64))],
        );
        push_node(
            &mut g,
            "Transpose",
            "tr_node",
            vec![Some(w_f16)],
            vec![Some(wt)],
            vec![("perm", Attribute::Ints(vec![1, 0]))],
        );
        push_node(
            &mut g,
            "MatMul",
            "mm_node",
            vec![Some(x), Some(wt)],
            vec![Some(y)],
            vec![],
        );

        let packaged = package_gguf_functions(&mut g).expect("package");
        assert_eq!(
            packaged, 0,
            "BF16 -> FP16 narrowing Cast must NOT be stripped into pkg.gguf::MulMat"
        );
        assert!(
            g.nodes()
                .values()
                .any(|n| n.domain().is_empty() && n.op_type == "Cast"),
            "BF16 -> FP16 Cast must remain in graph"
        );
        assert!(
            g.nodes()
                .values()
                .any(|n| n.domain().is_empty() && n.op_type == "MatMul"),
            "MatMul must remain unpackaged"
        );
    }

    #[test]
    fn preserves_subgraph_lexical_capture_of_dequantized_weight() {
        let mut g = make_base_graph();
        let cond = add_val(&mut g, "cond", DataType::Bool, vec![]);
        let x = add_val(
            &mut g,
            "x",
            DataType::Float32,
            vec![Dim::Static(1), Dim::Static(32)],
        );
        let w = add_q4_weight(&mut g, "w", &[32, 32]);
        let dq = add_val(
            &mut g,
            "dq",
            DataType::Float32,
            vec![Dim::Static(32), Dim::Static(32)],
        );
        let wt = add_val(
            &mut g,
            "wt",
            DataType::Float32,
            vec![Dim::Static(32), Dim::Static(32)],
        );
        let y = add_val(
            &mut g,
            "y",
            DataType::Float32,
            vec![Dim::Static(1), Dim::Static(32)],
        );
        let branch_out = add_val(
            &mut g,
            "branch_out",
            DataType::Float32,
            vec![Dim::Static(32), Dim::Static(32)],
        );
        g.set_inputs(vec![cond, x]);
        g.set_outputs(vec![y, branch_out]);
        push_node(
            &mut g,
            "DequantizePacked",
            "dq_node",
            vec![Some(w)],
            vec![Some(dq)],
            vec![
                (
                    "format",
                    Attribute::String(Format::Q4_0.name().as_bytes().to_vec()),
                ),
                ("shape", Attribute::Ints(vec![32, 32])),
                ("output_dtype", Attribute::Int(1)),
            ],
        );
        push_node(
            &mut g,
            "Transpose",
            "tr_node",
            vec![Some(dq)],
            vec![Some(wt)],
            vec![("perm", Attribute::Ints(vec![1, 0]))],
        );
        push_node(
            &mut g,
            "MatMul",
            "mm_node",
            vec![Some(x), Some(wt)],
            vec![Some(y)],
            vec![],
        );

        let make_branch = |name: &str| {
            let mut sub = Graph::new();
            sub.name = name.into();
            sub.set_opset_import("", 29);
            let cap = add_val(
                &mut sub,
                "dq",
                DataType::Float32,
                vec![Dim::Static(32), Dim::Static(32)],
            );
            let out = add_val(
                &mut sub,
                "sub_out",
                DataType::Float32,
                vec![Dim::Static(32), Dim::Static(32)],
            );
            sub.set_outputs(vec![out]);
            push_node(
                &mut sub,
                "Identity",
                "id_cap",
                vec![Some(cap)],
                vec![Some(out)],
                vec![],
            );
            sub
        };
        let if_nid = push_node(
            &mut g,
            "If",
            "if_node",
            vec![Some(cond)],
            vec![Some(branch_out)],
            vec![],
        );
        g.set_subgraph(if_nid, "then_branch", make_branch("then_b"));
        g.set_subgraph(if_nid, "else_branch", make_branch("else_b"));

        package_gguf_functions(&mut g).expect("package");
        // `dq` is lexically captured by the `If` subgraphs, so its producer must
        // stay alive (NOT swallowed by packaging `dq -> Transpose -> MatMul`).
        assert!(
            g.value(dq).producer().is_some(),
            "lexically captured value `dq` must retain a live producer"
        );
    }

    #[test]
    fn skips_conflicting_existing_model_function() {
        let mut g = make_base_graph();
        let x = add_val(
            &mut g,
            "x",
            DataType::Float32,
            vec![Dim::Static(1), Dim::Static(32)],
        );
        let w = add_q4_weight(&mut g, "w", &[32, 32]);
        let dq = add_val(
            &mut g,
            "dq",
            DataType::Float32,
            vec![Dim::Static(32), Dim::Static(32)],
        );
        let wt = add_val(
            &mut g,
            "wt",
            DataType::Float32,
            vec![Dim::Static(32), Dim::Static(32)],
        );
        let y = add_val(
            &mut g,
            "y",
            DataType::Float32,
            vec![Dim::Static(1), Dim::Static(32)],
        );
        g.set_inputs(vec![x]);
        g.set_outputs(vec![y]);
        push_node(
            &mut g,
            "DequantizePacked",
            "dq_node",
            vec![Some(w)],
            vec![Some(dq)],
            vec![
                (
                    "format",
                    Attribute::String(Format::Q4_0.name().as_bytes().to_vec()),
                ),
                ("shape", Attribute::Ints(vec![32, 32])),
                ("output_dtype", Attribute::Int(1)),
            ],
        );
        push_node(
            &mut g,
            "Transpose",
            "tr_node",
            vec![Some(dq)],
            vec![Some(wt)],
            vec![("perm", Attribute::Ints(vec![1, 0]))],
        );
        push_node(
            &mut g,
            "MatMul",
            "mm_node",
            vec![Some(x), Some(wt)],
            vec![Some(y)],
            vec![],
        );

        // Pre-populate a conflicting `ModelFunction` with the exact same key
        // (`pkg.gguf::MulMat` + overload) as the canonical `PackedMulMat`,
        // but with a different body (a bare `Identity` node).
        let canonical = gguf_functions::packed_mul_mat_typed(
            Format::Q4_0,
            32,
            32,
            DataType::Float32,
            DataType::Float32,
        )
        .expect("canonical func");
        let mut conflicting = canonical.clone();
        conflicting.node = vec![onnx_runtime_ir::onnx::NodeProto {
            op_type: "Identity".into(),
            input: vec![conflicting.input[0].clone()],
            output: vec![conflicting.output[0].clone()],
            ..Default::default()
        }];
        let key = ModelFunctionKey::from_function(&conflicting);
        let conflict_model_fn = onnx_runtime_loader::build_model_function(
            &conflicting,
            g.ir_version,
            g.model_metadata_props.clone(),
        )
        .expect("build conflicting model fn");
        g.model_functions.insert(key.clone(), conflict_model_fn);

        package_gguf_functions(&mut g).expect("package");
        // Must skip replacing the MatMul chain and preserve the existing ModelFunction body.
        assert!(
            g.nodes()
                .values()
                .any(|n| n.domain().is_empty() && n.op_type == "MatMul"),
            "conflicting ModelFunction key must skip packaging MulMat"
        );
        assert_eq!(
            g.model_functions
                .get(&key)
                .expect("existing model function preserved")
                .declaration
                .node
                .len(),
            1
        );
        assert_eq!(
            g.model_functions[&key].declaration.node[0].op_type,
            "Identity"
        );
    }
}
