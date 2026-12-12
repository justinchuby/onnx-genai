//! Read-only plan diagnostics. These reports never install an execution cut.
use super::NativeDecodeSession;
use onnx_runtime_ir::{DataType, Dim, Graph, Node, NodeId, ValueId};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

mod continuation;
mod forward;
mod resident_forward;
mod schedule;

fn uses(graph: &Graph, value: ValueId) -> Vec<(u32, u32)> {
    graph
        .value(value)
        .consumers
        .uses()
        .iter()
        .map(|(node, slot)| (node.0, *slot))
        .collect()
}

fn captures(by_node: &HashMap<NodeId, Vec<ValueId>>, value: ValueId) -> Vec<u32> {
    let mut owners: Vec<_> = by_node
        .iter()
        .filter_map(|(node, ids)| ids.contains(&value).then_some(node.0))
        .collect();
    owners.sort_unstable();
    owners
}

fn dependencies(
    graph: &Graph,
    by_node: &HashMap<NodeId, Vec<ValueId>>,
    root: ValueId,
) -> (Vec<u32>, Vec<ValueId>) {
    let (mut seen, mut nodes, mut leaves) = (HashSet::new(), HashSet::new(), Vec::new());
    let mut pending = vec![root];
    while let Some(value) = pending.pop() {
        if !seen.insert(value) {
            continue;
        }
        if let Some(id) = graph
            .value(value)
            .producer
            .filter(|_| !graph.inputs.contains(&value))
        {
            nodes.insert(id.0);
            pending.extend(graph.node(id).input_values());
            pending.extend(by_node.get(&id).into_iter().flatten().copied());
        } else {
            leaves.push(value);
        }
    }
    let mut nodes: Vec<_> = nodes.into_iter().collect();
    nodes.sort_unstable();
    leaves.sort_unstable_by_key(|id| id.0);
    (nodes, leaves)
}

fn producer<'a>(graph: &'a Graph, value: ValueId, op: &str) -> Option<&'a Node> {
    let node = graph.node(graph.value(value).producer?);
    (node.is_default_domain() && node.op_type == op && node.outputs == [Some(value)])
        .then_some(node)
}

impl NativeDecodeSession {
    /// Inspect a one-row diagnostic specialization of the exact compiled claim.
    /// The internal Q and visibility values are not executable Session ports.
    #[doc(hidden)]
    pub fn resident_outer_audit(
        &self,
        body: &Graph,
        fused: &Node,
        compile_ordinary: bool,
        first_stage_token: Option<u32>,
        eager_control_tokens: Option<(u32, Option<u32>)>,
        device_probe: Option<((u32, Option<u32>), ValueId, &std::path::Path)>,
    ) -> (Vec<Value>, Value) {
        let outer = self.compiled_graph();
        let body_captures = body.captured_inputs_by_node();
        let outer_captures = outer.captured_inputs_by_node();
        let exact_boundary = outer
            .try_node(fused.id)
            .is_some_and(|node| std::ptr::eq(node, fused))
            && fused
                .inputs
                .iter()
                .copied()
                .eq(body.inputs.iter().copied().map(Some))
            && fused
                .outputs
                .iter()
                .copied()
                .eq(body.outputs.iter().copied().map(Some));
        let history_names: HashSet<_> = self.present_to_past.values().map(String::as_str).collect();
        let mut groups = Vec::new();
        let reports = body.nodes.values().filter_map(|attention| {
            if !attention.is_default_domain() || attention.op_type != "Attention" {
                return None;
            }
            let [Some(query), Some(key), Some(value), Some(visibility)] = attention.inputs.as_slice() else {
                return None;
            };
            let writer = |operand: ValueId, attention_slot: u32| {
                let cast = producer(body, operand, "Cast")?;
                let [Some(present)] = cast.inputs.as_slice() else { return None };
                let scatter = producer(body, *present, "ScatterElements")?;
                let [Some(history), _, _] = scatter.inputs.as_slice() else { return None };
                let h = body.value(*history);
                let p = body.value(*present);
                let outer_h = outer.try_value(*history);
                let outer_p = outer.try_value(*present);
                let input_slot = body.inputs.iter().position(|id| id == history);
                let output_slot = body.outputs.iter().position(|id| id == present);
                let body_h_uses = uses(body, *history);
                let body_p_uses = uses(body, *present);
                let cast_uses = uses(body, operand);
                let outer_h_uses = outer_h.map(|_| uses(outer, *history));
                let outer_p_uses = outer_p.map(|_| uses(outer, *present));
                let body_h_caps = captures(&body_captures, *history);
                let body_p_caps = captures(&body_captures, *present);
                let cast_caps = captures(&body_captures, operand);
                let outer_h_caps = captures(&outer_captures, *history);
                let outer_p_caps = captures(&outer_captures, *present);
                let paired = p.name.as_ref().and_then(|name| self.present_to_past.get(name));
                let binding = h.name.as_deref().and_then(|name| self.state_bindings.get(name));
                let mut refusal = Vec::new();
                if body_h_uses != [(scatter.id.0, 0)] || body.outputs.contains(history) || !body_h_caps.is_empty() {
                    refusal.push("original history is not exclusive to its ScatterElements input 0");
                }
                if body_p_uses != [(cast.id.0, 0)] || !body_p_caps.is_empty() {
                    refusal.push("original present has a use other than its exact reader Cast and boundary return");
                }
                if cast_uses != [(attention.id.0, attention_slot)] || body.outputs.contains(&operand) || !cast_caps.is_empty() {
                    refusal.push("reader Cast has a use outside its exact Attention slot");
                }
                if !exact_boundary || input_slot.is_none() || output_slot.is_none()
                    || outer_h.is_none_or(|v| v.name != h.name || v.tensor_dtype() != h.tensor_dtype()
                        || v.tensor_shape() != h.tensor_shape() || v.producer.is_some())
                    || outer_p.is_none_or(|v| v.name != p.name || v.tensor_dtype() != p.tensor_dtype()
                        || v.tensor_shape() != p.tensor_shape() || v.producer != Some(fused.id))
                {
                    refusal.push("history/present lack exact original-to-fused SSA bindings and matching outer tensor facts");
                }
                if !outer.inputs.contains(history) || outer.outputs.contains(history)
                    || !input_slot.is_some_and(|slot| outer_h_uses.as_deref() == Some(&[(fused.id.0, slot as u32)]))
                    || !outer_h_caps.is_empty()
                {
                    refusal.push("outer history is not exclusive to the fused input slot");
                }
                if !outer.outputs.contains(present) || outer.inputs.contains(present)
                    || outer_p_uses.as_deref() != Some(&[]) || !outer_p_caps.is_empty()
                {
                    refusal.push("outer present is not solely a decoder graph return");
                }
                if paired != h.name.as_ref() || binding.is_none() {
                    refusal.push("resolved Native decoder bindings do not name this exact present/history pair");
                }
                let closed = refusal.is_empty();
                Some(([scatter.id, cast.id], closed, json!({
                    "scatter": scatter.id.0, "cast": cast.id.0,
                    "history": history.0, "present": present.0, "cast_value": operand.0,
                    "history_name": h.name, "present_name": p.name, "bound_history": paired,
                    "input_slot": input_slot, "output_slot": output_slot,
                    "body_history_uses": body_h_uses, "body_present_uses": body_p_uses, "body_cast_uses": cast_uses,
                    "outer_history_uses": outer_h_uses, "outer_present_uses": outer_p_uses,
                    "body_history_captures": body_h_caps, "body_present_captures": body_p_caps, "body_cast_captures": cast_caps,
                    "outer_history_captures": outer_h_caps, "outer_present_captures": outer_p_caps,
                    "binding": binding.map(|b| b.diagnostic_facts()),
                    "refusals": refusal,
                })))
            };
            let (key_nodes, key_closed, key_report) = writer(*key, 1)?;
            let (value_nodes, value_closed, value_report) = writer(*value, 2)?;
            let visibility_history = body.value(*key).tensor_shape()
                .and_then(|dims| dims.get(2))
                .and_then(|dim| if let Dim::Static(n) = dim { Some(*n) } else { None });
            let cut = |id: ValueId, attention_slot, dtype| {
                let v = body.value(id);
                let shape = v.tensor_shape().and_then(|dims| dims.iter().map(|dim| match dim {
                    Dim::Static(n) => Some(*n),
                    _ => None,
                }).collect::<Option<Vec<_>>>());
                let (body_nodes, leaves) = dependencies(body, &body_captures, id);
                let leaves: Vec<_> = leaves.into_iter().map(|leaf| {
                    let outer_value = outer.try_value(leaf);
                    let matched = exact_boundary && body.inputs.contains(&leaf) && outer_value.is_some();
                    let outer_dependency = matched.then(|| {
                        let (nodes, roots) = dependencies(outer, &outer_captures, leaf);
                        json!({"nodes": nodes, "roots": roots.iter().map(|id| id.0).collect::<Vec<_>>()})
                    });
                    let name = body.value(leaf).name.as_deref();
                    json!({
                        "value": leaf.0, "name": name, "outer": outer_dependency,
                        "decoder_history": name.is_some_and(|name| history_names.contains(name)),
                        "immutable": if matched { outer.is_constant_initializer(leaf) } else { body.is_constant_initializer(leaf) },
                    })
                }).collect();
                let geometry = shape.as_deref().is_some_and(|dims| match dims {
                    [1, heads, 1, width] if attention_slot == 0 => *heads > 0 && *width > 0,
                    [1, 1, 1, length] if attention_slot == 3 => Some(*length) == visibility_history && *length > 0,
                    _ => false,
                });
                let exact = geometry && v.tensor_dtype() == Some(dtype);
                (exact, json!({
                    "attention_slot": attention_slot, "value": id.0,
                    "producer": v.producer.map(|id| id.0),
                    "dtype": format!("{:?}", v.tensor_dtype()), "shape": shape,
                    "declared_shape": format!("{:?}", v.tensor_shape()),
                    "exact_one_row_geometry": exact,
                    "fused_input": body.inputs.contains(&id), "fused_output": body.outputs.contains(&id),
                    "producer_nodes": body_nodes, "dependency_leaves": leaves,
                }))
            };
            let (query_exact, query) = cut(*query, 0, DataType::Float32);
            let (visibility_exact, visibility) = cut(*visibility, 3, DataType::Bool);
            if key_closed && value_closed && query_exact && visibility_exact {
                groups.push(key_nodes.into_iter().chain(value_nodes).chain([attention.id]).collect());
            }
            Some(json!({
                "partition": fused.id.0, "attention": attention.id.0, "exact_fused_boundary": exact_boundary,
                "writers": [key_report, value_report], "query": query, "visibility": visibility,
                "scope": "plan_only_no_executable_cut",
            }))
        }).collect::<Vec<_>>();
        let attention_count = body
            .nodes
            .values()
            .filter(|node| node.is_default_domain() && node.op_type == "Attention")
            .count();
        let schedule = if !groups.is_empty() && groups.len() == attention_count {
            match schedule::extract_schedule(body, groups) {
                Ok(regions) => {
                    let mut compiled = 0;
                    let mut refused = 0;
                    let compile_body =
                        (compile_ordinary || first_stage_token.is_some()).then(|| {
                            schedule::with_partition_constants(
                                body,
                                outer,
                                self.inference_session().initializer_store(),
                            )
                        });
                    let reports: Vec<_> = regions
                        .iter()
                        .map(|region| {
                            let mut report = region.report();
                            if let Some(compile_body) = compile_body
                                .as_ref()
                                .filter(|_| compile_ordinary && !region.resident)
                            {
                                let result = compile_body
                                    .as_ref()
                                    .map_err(|error| format!("{error:#}"))
                                    .and_then(|compile_body| {
                                        let inputs = region.runtime_inputs(compile_body);
                                        report["runtime_inputs"] =
                                            json!(inputs.iter().map(|id| id.0).collect::<Vec<_>>());
                                        self.inference_session()
                                            .audit_compile_plugin_region(
                                                fused.id,
                                                compile_body,
                                                &region.nodes,
                                                &inputs,
                                                &region.outputs,
                                            )
                                            .map_err(|error| {
                                                format!("{:#}", anyhow::Error::from(error))
                                            })
                                    });
                                report["compile"] = match result {
                                    Ok(claims) => {
                                        compiled += 1;
                                        let claims: Vec<Vec<_>> = claims
                                            .into_iter()
                                            .map(|nodes| nodes.into_iter().map(|id| id.0).collect())
                                            .collect();
                                        json!({"status": "compiled", "claims": claims})
                                    }
                                    Err(error) => {
                                        refused += 1;
                                        json!({"status": "refused", "reason": error})
                                    }
                                };
                            }
                            report
                        })
                        .collect();
                    let mut schedule = json!({"regions": reports});
                    if compile_ordinary {
                        schedule["ordinary_compile"] =
                            json!({"compiled": compiled, "refused": refused});
                    }
                    if let Some((token, body)) = first_stage_token.zip(compile_body) {
                        schedule["ordinary_forward"] = match body.and_then(|body| {
                            forward::run_first_stage(self, &body, fused, &regions, token)
                        }) {
                            Ok(result) => json!({"status": "executed", "result": result}),
                            Err(error) => {
                                json!({"status": "refused", "reason": format!("{error:#}")})
                            }
                        };
                    }
                    if let Some(tokens) = eager_control_tokens {
                        schedule["eager_host_control"] =
                            match continuation::run_eager_control(self, fused, &regions, tokens) {
                                Ok(result) => json!({"status": "executed", "result": result}),
                                Err(error) => {
                                    json!({"status": "refused", "reason": format!("{error:#}")})
                                }
                            };
                    }
                    if let Some((tokens, position, path)) = device_probe {
                        schedule["resident_device_control"] = match resident_forward::run(
                            self, body, fused, &regions, position, tokens, path,
                        ) {
                            Ok(result) => json!({"status": "executed", "result": result}),
                            Err(error) => resident_forward::refusal(error),
                        };
                    }
                    schedule
                }
                Err(reason) => json!({"refusal": reason}),
            }
        } else {
            json!({"refusal": format!("closed resident groups cover {} of {attention_count} Attention nodes", groups.len())})
        };
        let scope = if schedule["eager_host_control"]["status"] == "executed" {
            "all_host_staged_eager_control"
        } else {
            "validated_regions_no_execution"
        };
        (
            reports,
            json!({"partition": fused.id.0, "scope": scope, "schedule": schedule}),
        )
    }
}
