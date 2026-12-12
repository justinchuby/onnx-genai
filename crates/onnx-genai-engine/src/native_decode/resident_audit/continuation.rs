use super::{
    forward,
    schedule::{self, Region},
};
use crate::native_decode::NativeDecodeSession;
use anyhow::{Context, ensure};
use onnx_runtime_ir::{Dim, Graph, NodeId, SymbolId, ValueId};
use onnx_runtime_session::Tensor;
use std::collections::{BTreeMap, BTreeSet, HashMap};

#[derive(Clone, Copy, PartialEq, Eq)]
enum HistoryOwner {
    Resident,
    EagerHost,
}

struct Stage {
    host_inputs: Vec<ValueId>,
    resident_inputs: Vec<ValueId>,
    taps: Vec<ValueId>,
    outputs: Vec<ValueId>,
}

#[allow(
    dead_code,
    reason = "The diagnostic resident join is composed by its separate owner."
)]
pub(super) struct ResidentStage<'a> {
    pub index: usize,
    pub region: &'a Region,
    pub host_inputs: &'a [(ValueId, &'a Tensor)],
    pub resident_inputs: &'a [ValueId],
    pub taps: &'a [ValueId],
    pub outputs: &'a [ValueId],
}

struct Plan<'a> {
    graph: &'a Graph,
    regions: &'a [Region],
    stages: Vec<Stage>,
    external: Vec<ValueId>,
    terminals: &'a [ValueId],
    last_use: BTreeMap<ValueId, usize>,
}

impl<'a> Plan<'a> {
    fn new(
        graph: &'a Graph,
        regions: &'a [Region],
        resident_taps: &BTreeMap<usize, Vec<ValueId>>,
        terminals: &'a [ValueId],
        history_owner: HistoryOwner,
    ) -> anyhow::Result<Self> {
        let mut producers = HashMap::new();
        let mut stages = Vec::new();
        for (index, region) in regions.iter().enumerate() {
            for &node in &region.nodes {
                ensure!(
                    producers.insert(node, index).is_none(),
                    "schedule node {node:?} belongs to more than one stage"
                );
            }
            stages.push(Stage {
                host_inputs: region.runtime_inputs(graph),
                resident_inputs: Vec::new(),
                taps: Vec::new(),
                outputs: region.outputs.clone(),
            });
        }
        let producer = |id| {
            graph.try_value(id).and_then(|value| {
                value
                    .producer
                    .and_then(|node| producers.get(&node).copied())
            })
        };
        for (&index, taps) in resident_taps {
            ensure!(
                regions.get(index).is_some_and(|region| region.resident),
                "append inputs require a resident stage; got stage {index}"
            );
            for &id in taps {
                ensure!(
                    !stages[index].taps.contains(&id),
                    "resident stage {index} repeats append input {id:?}"
                );
                stages[index].taps.push(id);
                let source = producer(id).with_context(|| {
                    format!("resident stage {index} tap {id:?} has no scheduled producer")
                })?;
                ensure!(
                    source < index && !regions[source].resident,
                    "resident stage {index} tap {id:?} requires an earlier ordinary producer, got stage {source}"
                );
                if !stages[source].outputs.contains(&id) {
                    stages[source].outputs.push(id);
                }
                if !stages[index].host_inputs.contains(&id) {
                    stages[index].host_inputs.push(id);
                }
            }
        }
        let mut last_use = BTreeMap::new();
        let mut external = BTreeSet::new();
        let mut resident_external = BTreeSet::new();
        let mut declared_outputs = HashMap::new();
        for (index, stage) in stages.iter().enumerate() {
            for &id in &stage.outputs {
                ensure!(
                    producer(id) == Some(index) && declared_outputs.insert(id, index).is_none(),
                    "stage {index} output {id:?} is duplicated or not owned by that stage"
                );
            }
            for &id in &stage.host_inputs {
                if let Some(source) = producer(id) {
                    ensure!(
                        source < index && declared_outputs.get(&id) == Some(&source),
                        "stage {index} needs {id:?}, which is not an output of a preceding stage"
                    );
                } else {
                    ensure!(
                        graph.inputs.contains(&id) && graph.value(id).producer.is_none(),
                        "stage {index} input {id:?} is neither a preceding output nor a partition input"
                    );
                    if regions[index].resident && history_owner == HistoryOwner::Resident {
                        resident_external.insert(id);
                    } else {
                        external.insert(id);
                    }
                }
                last_use.insert(id, index);
            }
        }
        let mut terminal_ids = BTreeSet::new();
        for &id in terminals {
            ensure!(
                terminal_ids.insert(id)
                    && graph.outputs.contains(&id)
                    && declared_outputs.get(&id).is_some_and(|&index| {
                        history_owner == HistoryOwner::EagerHost || !regions[index].resident
                    }),
                "schedule terminal {id:?} must be a unique partition output owned by the tensor table; resident-owned state stays private to its owner"
            );
            last_use.insert(id, regions.len());
        }
        for id in resident_external.difference(&external) {
            last_use.remove(id);
        }
        for (index, stage) in stages.iter_mut().enumerate() {
            if regions[index].resident {
                stage.host_inputs.retain(|id| {
                    if last_use.contains_key(id) {
                        true
                    } else {
                        stage.resident_inputs.push(*id);
                        false
                    }
                });
                stage.outputs.retain(|id| last_use.contains_key(id));
            }
        }
        Ok(Self {
            graph,
            regions,
            stages,
            external: external.into_iter().collect(),
            terminals,
            last_use,
        })
    }

    fn run(
        self,
        mut live: BTreeMap<ValueId, Tensor>,
        mut ordinary: impl FnMut(
            usize,
            &Region,
            &[(ValueId, &Tensor)],
            &[ValueId],
        ) -> anyhow::Result<Vec<(ValueId, Tensor)>>,
        mut resident: impl FnMut(ResidentStage<'_>) -> anyhow::Result<Vec<(ValueId, Tensor)>>,
    ) -> anyhow::Result<Vec<(ValueId, Tensor)>> {
        ensure!(
            live.keys().copied().eq(self.external.iter().copied()),
            "schedule seed IDs differ from required ordinary partition inputs {:?}",
            self.external
        );
        for (index, (region, stage)) in self.regions.iter().zip(self.stages).enumerate() {
            let mut symbols = HashMap::new();
            let inputs = stage
                .host_inputs
                .iter()
                .map(|&id| {
                    let tensor = live
                        .get(&id)
                        .with_context(|| format!("stage {index} lacks live input {id:?}"))?;
                    validate(self.graph, index, id, tensor, &mut symbols)?;
                    Ok((id, tensor))
                })
                .collect::<anyhow::Result<Vec<_>>>()?;
            let outputs = if region.resident {
                resident(ResidentStage {
                    index,
                    region,
                    host_inputs: &inputs,
                    resident_inputs: &stage.resident_inputs,
                    taps: &stage.taps,
                    outputs: &stage.outputs,
                })
            } else {
                ordinary(index, region, &inputs, &stage.outputs)
            }
            .with_context(|| format!("execute diagnostic schedule stage {index}"))?;
            let mut seen = BTreeSet::new();
            for (id, tensor) in &outputs {
                ensure!(
                    stage.outputs.contains(id) && seen.insert(*id) && !live.contains_key(id),
                    "stage {index} returned unexpected or duplicate output {id:?}; return only its declared private outputs"
                );
                validate(self.graph, index, *id, tensor, &mut symbols)?;
            }
            ensure!(
                seen.len() == stage.outputs.len(),
                "stage {index} omitted output IDs {:?}",
                stage
                    .outputs
                    .iter()
                    .filter(|id| !seen.contains(id))
                    .collect::<Vec<_>>()
            );
            live.extend(outputs);
            live.retain(|id, _| self.last_use.get(id).is_some_and(|&last| last > index));
        }
        self.terminals
            .iter()
            .map(|&id| {
                live.remove(&id)
                    .map(|tensor| (id, tensor))
                    .with_context(|| format!("schedule did not retain requested terminal {id:?}"))
            })
            .collect()
    }
}

fn validate(
    graph: &Graph,
    index: usize,
    id: ValueId,
    tensor: &Tensor,
    symbols: &mut HashMap<SymbolId, usize>,
) -> anyhow::Result<()> {
    let value = graph.value(id);
    let shape = value.tensor_shape().with_context(|| {
        format!("schedule stage {index} value {id:?} has no declared tensor shape")
    })?;
    ensure!(
        value.tensor_dtype() == Some(tensor.dtype)
            && shape.len() == tensor.shape.len()
            && shape
                .iter()
                .zip(&tensor.shape)
                .all(|(&dim, &actual)| match dim {
                    Dim::Static(expected) => expected == actual,
                    Dim::Symbolic(symbol) => *symbols.entry(symbol).or_insert(actual) == actual,
                }),
        "schedule stage {index} value {id:?} expected {:?} {shape:?}, got {:?} {:?}; preserve its original tensor geometry",
        value.tensor_dtype(),
        tensor.dtype,
        tensor.shape
    );
    tensor.try_as_host_bytes().with_context(|| {
        format!("schedule stage {index} value {id:?} must be a contiguous Host tensor")
    })?;
    Ok(())
}

#[allow(
    dead_code,
    reason = "The diagnostic resident join is composed by its separate owner."
)]
pub(super) struct ScheduleRequest<'a> {
    pub specialized: &'a Graph,
    pub partition: NodeId,
    pub regions: &'a [Region],
    pub seeds: BTreeMap<ValueId, Tensor>,
    pub resident_taps: &'a BTreeMap<usize, Vec<ValueId>>,
    pub terminals: &'a [ValueId],
}

#[allow(
    dead_code,
    reason = "The diagnostic resident join is composed by its separate owner."
)]
pub(super) fn run_schedule(
    native: &NativeDecodeSession,
    request: ScheduleRequest<'_>,
    resident: impl FnMut(ResidentStage<'_>) -> anyhow::Result<Vec<(ValueId, Tensor)>>,
) -> anyhow::Result<Vec<(ValueId, Tensor)>> {
    let ScheduleRequest {
        specialized,
        partition,
        regions,
        mut seeds,
        resident_taps,
        terminals,
    } = request;
    let session = native.inference_session();
    let outer = session.graph();
    let fused = outer
        .try_node(partition)
        .context("diagnostic schedule requires an installed Host partition")?;
    ensure!(
        onnx_runtime_session::plugin_shape_graph(fused).is_some()
            && fused
                .inputs
                .iter()
                .copied()
                .eq(specialized.inputs.iter().copied().map(Some))
            && fused
                .outputs
                .iter()
                .copied()
                .eq(specialized.outputs.iter().copied().map(Some)),
        "diagnostic schedule graph must preserve the installed partition {partition:?} input and output slots"
    );
    let graph =
        schedule::with_partition_constants(specialized, outer, session.initializer_store())?;
    let plan = Plan::new(
        &graph,
        regions,
        resident_taps,
        terminals,
        HistoryOwner::Resident,
    )?;
    seeds.retain(|id, _| plan.external.contains(id));
    plan.run(
        seeds,
        |_, region, input, outputs| {
            execute_host_stage(session, &graph, partition, region, input, outputs)
        },
        resident,
    )
}

fn execute_host_stage(
    session: &onnx_runtime_session::InferenceSession,
    graph: &Graph,
    partition: NodeId,
    region: &Region,
    inputs: &[(ValueId, &Tensor)],
    outputs: &[ValueId],
) -> anyhow::Result<Vec<(ValueId, Tensor)>> {
    let (ids, tensors): (Vec<_>, Vec<_>) = inputs.iter().copied().unzip();
    let body = forward::body_request(graph, region, &ids, outputs);
    let values = if region.resident {
        session.audit_run_host_tensor_body(partition, body, &tensors)
    } else {
        session.audit_run_independent_host_tensor_bodies(partition, body, &tensors)
    }?;
    ensure!(
        values.len() == outputs.len(),
        "pinned Host partition {partition:?} returned {} tensors for {} stage output ValueIds",
        values.len(),
        outputs.len()
    );
    Ok(outputs.iter().copied().zip(values).collect())
}

pub(super) struct EagerBarrier {
    pub taps: BTreeMap<ValueId, Tensor>,
    pub outputs: BTreeMap<ValueId, Tensor>,
}

pub(super) fn capture_eager_barriers(
    session: &onnx_runtime_session::InferenceSession,
    graph: &Graph,
    partition: NodeId,
    regions: &[Region],
    taps: &BTreeMap<usize, Vec<ValueId>>,
    seeds: BTreeMap<ValueId, Tensor>,
) -> anyhow::Result<BTreeMap<usize, EagerBarrier>> {
    let mut sample = BTreeMap::new();
    let plan = Plan::new(
        graph,
        regions,
        taps,
        &graph.outputs,
        HistoryOwner::EagerHost,
    )?;
    plan.run(
        seeds,
        |_, region, inputs, outputs| {
            execute_host_stage(session, graph, partition, region, inputs, outputs)
        },
        |stage| {
            let original_ports = stage.region.runtime_inputs(graph);
            let inputs = stage
                .host_inputs
                .iter()
                .copied()
                .filter(|(id, _)| original_ports.contains(id))
                .collect::<Vec<_>>();
            let outputs = execute_host_stage(
                session,
                graph,
                partition,
                stage.region,
                &inputs,
                stage.outputs,
            )?;
            let taps = stage
                .host_inputs
                .iter()
                .filter(|(id, _)| stage.taps.contains(id))
                .map(|(id, tensor)| Ok((*id, tensor.try_clone()?)))
                .collect::<anyhow::Result<_>>()?;
            let produced = outputs
                .iter()
                .filter(|(id, _)| !graph.outputs.contains(id))
                .map(|(id, tensor)| Ok((*id, tensor.try_clone()?)))
                .collect::<anyhow::Result<_>>()?;
            sample.insert(
                stage.index,
                EagerBarrier {
                    taps,
                    outputs: produced,
                },
            );
            Ok(outputs)
        },
    )?;
    Ok(sample)
}

pub(super) fn run_eager_control(
    native: &NativeDecodeSession,
    fused: &onnx_runtime_ir::Node,
    regions: &[Region],
    tokens: (u32, Option<u32>),
) -> anyhow::Result<serde_json::Value> {
    let session = native.inference_session();
    let outer = session.graph();
    let original = onnx_runtime_session::plugin_shape_graph(fused)
        .context("eager control requires the original installed Host partition")?;
    ensure!(
        fused
            .inputs
            .iter()
            .copied()
            .eq(original.inputs.iter().copied().map(Some))
            && fused
                .outputs
                .iter()
                .copied()
                .eq(original.outputs.iter().copied().map(Some)),
        "eager control cannot match original Host partition {:?} fused ports",
        fused.id
    );
    let graph = schedule::with_partition_constants(original, outer, session.initializer_store())?;
    let outer_feedback = outer_feedback_outputs(native, &graph, tokens.1.is_some());
    let (mut first, reference) = eager_step(
        native,
        &graph,
        fused.id,
        regions,
        (tokens.0, 0),
        None,
        &outer_feedback,
    )
    .context("all-Host eager control at position 0")?;
    if let Some(token) = tokens.1 {
        let feedback = checked_reference_feedback(native, reference)?;
        let (second, _) = eager_step(
            native,
            &graph,
            fused.id,
            regions,
            (token, 1),
            Some(feedback),
            &outer_feedback,
        )
        .context("all-Host eager control at position 1 with original position-0 state")?;
        first["next_step"] = second;
    }
    Ok(first)
}

pub(super) fn outer_feedback_outputs(
    native: &NativeDecodeSession,
    graph: &Graph,
    continuing: bool,
) -> Vec<ValueId> {
    let outer = native.compiled_graph();
    outer
        .outputs
        .iter()
        .copied()
        .filter(|id| {
            continuing
                && !graph.outputs.contains(id)
                && outer
                    .value(*id)
                    .name
                    .as_ref()
                    .is_some_and(|present| native.present_to_past.contains_key(present))
        })
        .collect()
}

pub(super) fn checked_reference_feedback(
    native: &NativeDecodeSession,
    reference: Vec<(ValueId, Tensor)>,
) -> anyhow::Result<HashMap<String, Tensor>> {
    let feedback = reference_feedback(native.compiled_graph(), &native.present_to_past, reference)?;
    for (past, tensor) in &feedback {
        native
            .state_bindings
            .get(past)
            .with_context(|| {
                format!("reference feedback input '{past}' has no Native state binding")
            })?
            .validate_shape(past, tensor.dtype, &tensor.shape, 1)?;
    }
    Ok(feedback)
}

fn reference_feedback(
    graph: &Graph,
    present_to_past: &HashMap<String, String>,
    reference: Vec<(ValueId, Tensor)>,
) -> anyhow::Result<HashMap<String, Tensor>> {
    ensure!(
        !present_to_past.is_empty(),
        "nonempty-history control requires declared present-to-past feedback"
    );
    let mut unmatched: BTreeSet<_> = present_to_past.keys().collect();
    let mut feedback = HashMap::with_capacity(present_to_past.len());
    for (id, tensor) in reference {
        if let Some(present) = graph.value(id).name.as_ref()
            && let Some(past) = present_to_past.get(present)
        {
            ensure!(
                unmatched.remove(present) && feedback.insert(past.clone(), tensor).is_none(),
                "original reference maps multiple present outputs to outer input '{past}'"
            );
        }
    }
    ensure!(
        unmatched.is_empty(),
        "original partition and pinned outer prefix did not produce feedback outputs {unmatched:?}; capture the complete original state feedback"
    );
    Ok(feedback)
}

fn eager_step(
    native: &NativeDecodeSession,
    graph: &Graph,
    partition: NodeId,
    regions: &[Region],
    (token, position): (u32, usize),
    feedback: Option<HashMap<String, Tensor>>,
    outer_feedback: &[ValueId],
) -> anyhow::Result<(serde_json::Value, Vec<(ValueId, Tensor)>)> {
    let taps = BTreeMap::new();
    let plan = Plan::new(
        graph,
        regions,
        &taps,
        &graph.outputs,
        HistoryOwner::EagerHost,
    )?;
    ensure!(
        graph.inputs.iter().copied().collect::<BTreeSet<_>>()
            == plan.external.iter().copied().collect(),
        "eager schedule and original Host partition {partition:?} disagree on external ValueIds"
    );
    let captured = capture_reference(
        native,
        graph,
        partition,
        (token, position),
        feedback,
        outer_feedback,
    )?;
    let CapturedReference {
        seeds,
        mut outer_outputs,
        expected,
        feedback_ports,
    } = captured;
    let session = native.inference_session();
    let observed = plan.run(
        seeds,
        |_, region, inputs, outputs| {
            execute_host_stage(session, graph, partition, region, inputs, outputs)
        },
        |stage| {
            execute_host_stage(
                session,
                graph,
                partition,
                stage.region,
                stage.host_inputs,
                stage.outputs,
            )
        },
    )?;
    ensure!(
        observed.len() == expected.len(),
        "staged and original Host outputs have different arity"
    );
    let comparison = observed
        .iter()
        .zip(&expected)
        .map(|((id, candidate), reference)| {
            let value = graph.value(*id);
            let name = value.name.as_deref();
            let (bit_exact, max_abs_error) = compare(candidate, reference).with_context(|| {
                format!("compare eager Host partition output {id:?} ({name:?})")
            })?;
            Ok(serde_json::json!({
                "id": id.0, "name": name, "dtype": format!("{:?}", candidate.dtype),
                "shape": candidate.shape, "bit_exact": bit_exact, "max_abs_error": max_abs_error,
            }))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    outer_outputs.extend(graph.outputs.iter().copied().zip(expected));
    Ok((
        serde_json::json!({
            "token": token, "position": position, "stage_count": regions.len(),
            "eager_barriers_run": regions.iter().filter(|region| region.resident).count(),
            "reference": "original_installed_whole_host_partition_same_captured_inputs",
            "reference_feedback_ports": feedback_ports,
            "outer_feedback_outputs": outer_feedback.iter().map(|id| id.0).collect::<Vec<_>>(),
            "runtime_inputs": graph.inputs.iter().map(|id| id.0).collect::<Vec<_>>(),
            "outputs": comparison,
        }),
        outer_outputs,
    ))
}

pub(super) struct CapturedReference {
    pub seeds: BTreeMap<ValueId, Tensor>,
    pub outer_outputs: Vec<(ValueId, Tensor)>,
    pub expected: Vec<Tensor>,
    pub feedback_ports: usize,
}

pub(super) fn capture_reference(
    native: &NativeDecodeSession,
    graph: &Graph,
    partition: NodeId,
    (token, position): (u32, usize),
    feedback: Option<HashMap<String, Tensor>>,
    outer_feedback: &[ValueId],
) -> anyhow::Result<CapturedReference> {
    let feedback_ports = feedback.as_ref().map_or(0, |state| state.len());
    ensure!(
        outer_feedback.iter().all(|id| !graph.inputs.contains(id)),
        "outer feedback overlaps partition {partition:?} inputs; capture that shared output without consuming its input binding"
    );
    let capture = graph
        .inputs
        .iter()
        .chain(outer_feedback)
        .copied()
        .collect::<Vec<_>>();
    let mut seeds =
        forward::prepare_stage_inputs_at(native, partition, &capture, token, position, feedback)?;
    let outer_outputs = outer_feedback
        .iter()
        .map(|&id| {
            seeds
                .remove(&id)
                .map(|tensor| (id, tensor))
                .with_context(|| format!("pinned outer prefix did not capture feedback {id:?}"))
        })
        .collect::<anyhow::Result<_>>()?;
    let ordered = graph
        .inputs
        .iter()
        .map(|&id| (id, &seeds[&id]))
        .collect::<Vec<_>>();
    let session = native.inference_session();
    let expected = session
        .audit_run_original_host_partition(partition, &ordered)
        .context(
            "execute original unspecialized whole Host partition on captured boundary tensors",
        )?;
    Ok(CapturedReference {
        seeds,
        outer_outputs,
        expected,
        feedback_ports,
    })
}

pub(super) fn compare(candidate: &Tensor, reference: &Tensor) -> anyhow::Result<(bool, f64)> {
    use onnx_runtime_ir::DataType;
    ensure!(
        candidate.dtype == reference.dtype && candidate.shape == reference.shape,
        "candidate {:?} {:?} differs from original {:?} {:?}",
        candidate.dtype,
        candidate.shape,
        reference.dtype,
        reference.shape
    );
    let a = candidate.try_as_host_bytes()?;
    let b = reference.try_as_host_bytes()?;
    let bit_exact = a == b;
    let (width, decode): (usize, fn(&[u8]) -> f64) = match candidate.dtype {
        DataType::Float32 => (4, |bytes| {
            f32::from_le_bytes(bytes.try_into().unwrap()) as f64
        }),
        DataType::Float16 => (2, |bytes| {
            half::f16::from_bits(u16::from_le_bytes(bytes.try_into().unwrap())).to_f64()
        }),
        DataType::BFloat16 => (2, |bytes| {
            half::bf16::from_bits(u16::from_le_bytes(bytes.try_into().unwrap())).to_f64()
        }),
        DataType::Float64 => (8, |bytes| f64::from_le_bytes(bytes.try_into().unwrap())),
        _ => {
            ensure!(
                bit_exact,
                "non-floating payload differs from original Host output"
            );
            return Ok((true, 0.));
        }
    };
    ensure!(
        a.len() == b.len() && a.len().is_multiple_of(width),
        "floating Host output byte lengths {} and {} must match and align to the {width}-byte dtype",
        a.len(),
        b.len()
    );
    let mut max_abs: f64 = 0.;
    for (index, (a, b)) in a.chunks_exact(width).zip(b.chunks_exact(width)).enumerate() {
        let (a, b) = (decode(a), decode(b));
        let delta = (a - b).abs();
        ensure!(
            a.is_finite() && b.is_finite() && delta <= 1e-5 + 1e-5 * a.abs().max(b.abs()),
            "element {index}: candidate {a}, reference {b}, absolute delta {delta}"
        );
        max_abs = max_abs.max(delta);
    }
    Ok((bit_exact, max_abs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{DataType, Node, static_shape};

    fn seed(value: f32) -> Tensor {
        Tensor::from_f32(&[1], &[value]).unwrap()
    }

    #[test]
    fn eager_feedback_moves_only_exact_reference_state_ports() {
        let mut graph = Graph::new();
        let mut value = |name| graph.create_named_value(name, DataType::Float32, static_shape([1]));
        let (logits, present_k, present_v) =
            (value("logits"), value("present_k"), value("present_v"));
        graph.set_outputs(vec![present_v, logits, present_k]);
        let mapping = HashMap::from([
            ("present_k".to_owned(), "past_k".to_owned()),
            ("present_v".to_owned(), "past_v".to_owned()),
        ]);
        let k = seed(2.);
        let k_ptr = k.try_as_host_bytes().unwrap().as_ptr();
        let feedback = reference_feedback(
            &graph,
            &mapping,
            vec![(present_v, seed(3.)), (logits, seed(9.)), (present_k, k)],
        )
        .unwrap();
        assert_eq!(feedback.len(), 2);
        assert_eq!(
            feedback["past_k"].try_as_host_bytes().unwrap().as_ptr(),
            k_ptr
        );
        assert_eq!(feedback["past_v"].try_as_slice_f32().unwrap(), [3.]);

        let error = reference_feedback(
            &graph,
            &mapping,
            vec![(present_v, seed(3.)), (logits, seed(9.))],
        )
        .unwrap_err();
        assert!(error.to_string().contains("present_k"));
    }

    #[test]
    fn continuation_routes_exact_ids_and_preserves_a_value_across_two_resident_barriers() {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 24);
        let mut value = |name| graph.create_named_value(name, DataType::Float32, static_shape([1]));
        let (x, history0, history1, tap_k, tap_v, carry, w, a, b, c, terminal, resident_state) = (
            value("x"),
            value("history0"),
            value("history1"),
            value("tap_k"),
            value("tap_v"),
            value("carry"),
            value("w"),
            value("a"),
            value("b"),
            value("c"),
            value("terminal"),
            value("resident_state"),
        );
        graph.set_inputs(vec![x, history0, history1]);
        let mut node = |op, inputs: &[ValueId], outputs: Vec<ValueId>| {
            graph.insert_node(Node::new(
                NodeId(0),
                op,
                inputs.iter().copied().map(Some).collect(),
                outputs,
            ))
        };
        let (k, v, skip, first, res0, middle, res1, last) = (
            node("Identity", &[x], vec![tap_k]),
            node("Neg", &[x], vec![tap_v]),
            node("Identity", &[x], vec![carry]),
            node("Add", &[tap_k, tap_v], vec![w]),
            node("Add", &[w, history0], vec![a]),
            node("Neg", &[a], vec![b]),
            node("Add", &[b, history1], vec![c]),
            node("Add", &[carry, c], vec![terminal]),
        );
        let effect = node("Identity", &[history0], vec![resident_state]);
        graph.set_outputs(vec![terminal, resident_state]);
        let ordinary = |nodes, inputs, outputs| Region {
            resident: false,
            nodes,
            inputs,
            outputs,
        };
        let resident = |nodes, inputs, outputs| Region {
            resident: true,
            nodes,
            inputs,
            outputs,
        };
        let regions = [
            ordinary(vec![k, v, skip, first], vec![x], vec![w, carry]),
            resident(
                vec![res0, effect],
                vec![history0, w],
                vec![a, resident_state],
            ),
            ordinary(vec![middle], vec![a], vec![b]),
            resident(vec![res1], vec![b, history1], vec![c]),
            ordinary(vec![last], vec![c, carry], vec![terminal]),
        ];
        let terminals = [terminal];
        let taps = BTreeMap::from([(1, vec![tap_k, tap_v])]);
        let plan =
            || Plan::new(&graph, &regions, &taps, &terminals, HistoryOwner::Resident).unwrap();
        let carry_tensor = seed(7.);
        let carry_ptr = carry_tensor.try_as_host_bytes().unwrap().as_ptr() as usize;
        let mut first_carry = Some(carry_tensor);
        let result = plan()
            .run(
                BTreeMap::from([(x, seed(1.))]),
                |index, _, inputs, outputs| match index {
                    0 => {
                        assert_eq!(outputs, [w, carry, tap_k, tap_v]);
                        Ok(vec![
                            (tap_v, seed(-1.)),
                            (w, seed(0.)),
                            (tap_k, seed(1.)),
                            (carry, first_carry.take().unwrap()),
                        ])
                    }
                    2 => {
                        assert_eq!(inputs[0].0, a);
                        Ok(vec![(b, seed(4.))])
                    }
                    4 => {
                        assert_eq!(
                            inputs.iter().map(|(id, _)| *id).collect::<Vec<_>>(),
                            [c, carry]
                        );
                        assert_eq!(
                            inputs[1].1.try_as_host_bytes()?.as_ptr() as usize,
                            carry_ptr
                        );
                        Ok(vec![(terminal, seed(11.))])
                    }
                    _ => panic!("unexpected ordinary stage {index}"),
                },
                |stage| {
                    assert!(stage.region.resident);
                    let expected = if stage.index == 1 {
                        assert_eq!(stage.resident_inputs, [history0]);
                        assert_eq!(stage.taps, [tap_k, tap_v]);
                        assert_eq!(
                            stage
                                .host_inputs
                                .iter()
                                .map(|(id, _)| *id)
                                .collect::<Vec<_>>(),
                            [w, tap_k, tap_v]
                        );
                        a
                    } else {
                        assert_eq!(stage.resident_inputs, [history1]);
                        assert_eq!(stage.host_inputs[0].0, b);
                        c
                    };
                    assert_eq!(stage.outputs, [expected]);
                    Ok(vec![(expected, seed(4.))])
                },
            )
            .unwrap();
        assert_eq!(result[0].0, terminal);
        assert_eq!(result[0].1.try_as_slice_f32().unwrap(), [11.]);

        assert_eq!(plan().last_use[&carry], 4);
        assert_eq!(plan().last_use[&tap_k], 1);
        let bad_taps = BTreeMap::from([(1, vec![b])]);
        assert!(
            Plan::new(
                &graph,
                &regions,
                &bad_taps,
                &terminals,
                HistoryOwner::Resident
            )
            .is_err()
        );
        assert!(
            Plan::new(
                &graph,
                &regions,
                &taps,
                &[resident_state],
                HistoryOwner::Resident
            )
            .is_err()
        );
        let error = plan()
            .run(
                BTreeMap::from([(x, seed(1.))]),
                |index, _, _, outputs| {
                    assert_eq!(
                        index, 0,
                        "an invalid resident output must stop continuation"
                    );
                    Ok(outputs.iter().map(|&id| (id, seed(0.))).collect())
                },
                |_| Ok(vec![(resident_state, seed(0.))]),
            )
            .unwrap_err();
        assert!(error.to_string().contains("unexpected or duplicate output"));

        let eager = Plan::new(
            &graph,
            &regions,
            &taps,
            &graph.outputs,
            HistoryOwner::EagerHost,
        )
        .unwrap();
        let outputs = eager
            .run(
                BTreeMap::from([(x, seed(1.)), (history0, seed(12.)), (history1, seed(13.))]),
                |_, _, _, outputs| Ok(outputs.iter().map(|&id| (id, seed(0.))).collect()),
                |stage| {
                    assert!(stage.resident_inputs.is_empty());
                    if stage.index == 1 {
                        assert_eq!(stage.host_inputs[0].0, history0);
                        assert_eq!(stage.outputs, [a, resident_state]);
                        Ok(vec![(a, seed(0.)), (resident_state, seed(12.))])
                    } else {
                        assert_eq!(stage.host_inputs[1].0, history1);
                        Ok(vec![(c, seed(0.))])
                    }
                },
            )
            .unwrap();
        assert_eq!(outputs[1].0, resident_state);
        assert_eq!(outputs[1].1.try_as_slice_f32().unwrap(), [12.]);
    }

    #[test]
    fn eager_control_compares_float_and_non_float_payloads() {
        assert_eq!(compare(&seed(1.), &seed(1.)).unwrap(), (true, 0.));
        assert!(!compare(&seed(1.), &seed(1.000_001)).unwrap().0);
        assert!(compare(&seed(1.), &seed(1.01)).is_err());
        assert!(compare(&seed(f32::NAN), &seed(f32::NAN)).is_err());
        let int = |x: i64| Tensor::from_raw(DataType::Int64, vec![1], &x.to_le_bytes()).unwrap();
        assert!(compare(&int(1), &int(2)).is_err());
    }
}
