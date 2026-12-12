use super::{
    forward,
    schedule::{self, Region},
};
use crate::native_decode::NativeDecodeSession;
use anyhow::{Context, ensure};
use onnx_runtime_ir::{Dim, Graph, NodeId, SymbolId, ValueId};
use onnx_runtime_session::Tensor;
use std::collections::{BTreeMap, BTreeSet, HashMap};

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
                    if regions[index].resident {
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
                    && declared_outputs
                        .get(&id)
                        .is_some_and(|&index| !regions[index].resident),
                "schedule terminal {id:?} must be a unique ordinary partition output; resident-owned state is not a tensor-table terminal"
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
    pub token: u32,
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
        token,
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
    let plan = Plan::new(&graph, regions, resident_taps, terminals)?;
    let seeds = forward::prepare_stage_inputs(native, partition, &plan.external, token)?;
    plan.run(
        seeds,
        |_, region, input, outputs| {
            let (ids, tensors): (Vec<_>, Vec<_>) = input.iter().copied().unzip();
            let values = session.audit_run_independent_host_tensor_bodies(
                partition,
                forward::body_request(&graph, region, &ids, outputs),
                &tensors,
            )?;
            Ok(outputs.iter().copied().zip(values).collect())
        },
        resident,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{DataType, Node, static_shape};

    fn seed(value: f32) -> Tensor {
        Tensor::from_f32(&[1], &[value]).unwrap()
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
        let plan = Plan::new(&graph, &regions, &taps, &terminals).unwrap();
        let carry_tensor = seed(7.);
        let carry_ptr = carry_tensor.try_as_host_bytes().unwrap().as_ptr() as usize;
        let mut first_carry = Some(carry_tensor);
        let result = plan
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

        assert_eq!(
            Plan::new(&graph, &regions, &taps, &terminals)
                .unwrap()
                .last_use[&carry],
            4
        );
        assert_eq!(
            Plan::new(&graph, &regions, &taps, &terminals)
                .unwrap()
                .last_use[&tap_k],
            1
        );
        let bad_taps = BTreeMap::from([(1, vec![b])]);
        assert!(Plan::new(&graph, &regions, &bad_taps, &terminals).is_err());
        assert!(Plan::new(&graph, &regions, &taps, &[resident_state]).is_err());
        let plan = Plan::new(&graph, &regions, &taps, &terminals).unwrap();
        let error = plan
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
    }
}
