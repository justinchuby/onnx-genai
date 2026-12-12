//! Producer-only proof: both graphs are built from one admitted source and one
//! set of build inputs except for the context ceiling.
use super::{admitted_source, fixture, options, seed as seed_state};
use onnx_genai_metadata::{
    ShapeRecurrence, StateKind, StatePortRole, StateUpdate, TensorDimension,
};
use onnx_genai_mobius::{
    builder::Limits,
    gguf::{self, BuildOptions},
    models::decoder::BuiltModel,
};
use onnx_runtime_ir::DataType;
use onnx_runtime_ir::graph_io::{GraphTensorInfo, ModelGraphInfo};
use onnx_runtime_loader::{AdmittedGgufGroup, KeyedWeightFile};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::{collections::BTreeMap, num::NonZeroUsize};

struct CapacityPair {
    old: BuiltModel,
    new: BuiltModel,
}

fn all_visible_fixed(model: &BuiltModel) -> bool {
    let graph = &model.graph;
    let mut attention = graph
        .nodes
        .values()
        .filter(|n| n.op_type == "Attention")
        .peekable();
    attention.peek().is_some()
        && attention.all(|node| {
            node.inputs.get(3).copied().flatten().is_some_and(|mask| {
                graph.nodes.values().any(|producer| {
                    producer.op_type == "LessOrEqual" && producer.outputs.contains(&Some(mask))
                })
            })
        })
}

impl CapacityPair {
    fn build(source: &AdmittedGgufGroup<'_>, old: usize, new: usize) -> Result<Self, String> {
        if old == 0 || old >= new {
            return Err(format!(
                "invalid growth {old} -> {new}; choose increasing fixed capacities within the source and build limits"
            ));
        }
        let build = |capacity| {
            let options = BuildOptions {
                context_limit: NonZeroUsize::new(capacity),
                cache_dtype: DataType::Float16,
                ..options()
            };
            gguf::resolve(source, options, None)
                .and_then(|resolved| {
                    resolved.build_with_qsa_profiles(
                        options.sequence_source,
                        Limits {
                            max_nodes: options.max_nodes,
                            max_inline_bytes: options.max_inline_bytes,
                        },
                        None,
                        true,
                        true,
                    )
                })
                .map_err(|error| error.to_string())
        };
        let pair = Self {
            old: build(old)?,
            new: build(new)?,
        };
        if pair.old.max_sequence_length != old || pair.new.max_sequence_length != new {
            return Err(
                "producer clamped the requested capacity; select buckets inside the source context"
                    .into(),
            );
        }
        let old_dense = all_visible_fixed(&pair.old);
        let new_dense = all_visible_fixed(&pair.new);
        if old_dense != new_dense {
            return Err(format!(
                "attention profile changes at {old} -> {new}; the all-visible graph did not produce the sparse indexer's pooled history or raw tail"
            ));
        }
        if !old_dense {
            return Err("this fixture only proves all-visible fixed attention; qualify pooled and tail state before admitting fixed sparse growth".into());
        }
        Ok(pair)
    }

    fn plan(&self) -> Result<Vec<Transfer>, String> {
        let old_io = self.old.graph_info().map_err(|e| e.to_string())?;
        let new_io = self.new.graph_info().map_err(|e| e.to_string())?;
        let old = &self.old.decoder.state_groups;
        let new = &self.new.decoder.state_groups;
        if old.len() != new.len() {
            return Err("state group coverage differs across the paired graphs".into());
        }
        let mut plan = Vec::new();
        for (src, dst) in old.iter().zip(new) {
            if src.name != dst.name
                || src.kind != dst.kind
                || src.layout != dst.layout
                || src.ports.len() != dst.ports.len()
                || src.update != Some(StateUpdate::Replace)
                || src.update != dst.update
            {
                return Err(format!(
                    "state group {} changed its update or layout contract",
                    src.name
                ));
            }
            let axis = match src.kind {
                StateKind::FullAttention
                    if src.layout == "head_major_bnsh"
                        && src.ports.len() == 2
                        && src.ports.iter().any(|p| p.role == Some(StatePortRole::Key))
                        && src
                            .ports
                            .iter()
                            .any(|p| p.role == Some(StatePortRole::Value)) =>
                {
                    Some(2)
                }
                StateKind::Recurrent if src.layout == "explicit" => None,
                _ => return Err(format!("no verified transfer for state group {}", src.name)),
            };
            for (a, b) in src.ports.iter().zip(&dst.ports) {
                if a.role != b.role
                    || a.layer != b.layer
                    || a.input != b.input
                    || a.output != b.output
                    || a.batch_axis != Some(0)
                    || a.batch_axis != b.batch_axis
                    || a.contract.dtype != b.contract.dtype
                    || a.recurrence != ShapeRecurrence::Invariant
                    || a.recurrence != b.recurrence
                {
                    return Err(format!(
                        "state port {} changed its semantic binding",
                        a.input
                    ));
                }
                let shape = |port: &onnx_genai_metadata::DecoderStatePort, io: &ModelGraphInfo| {
                    let shape = port
                        .contract
                        .shape
                        .iter()
                        .map(|d| match d {
                            TensorDimension::Fixed(n) => usize::try_from(*n).ok(),
                            _ => None,
                        })
                        .collect::<Option<Vec<_>>>()?;
                    let matches = |p: &GraphTensorInfo| {
                        p.dtype == port.contract.dtype
                            && p.dimensions
                                .iter()
                                .copied()
                                .eq(shape.iter().copied().map(Some))
                    };
                    if !io.inputs.iter().any(|p| p.name == port.input && matches(p))
                        || !io
                            .outputs
                            .iter()
                            .any(|p| p.name == port.output && matches(p))
                    {
                        return None;
                    }
                    Some(shape)
                };
                let geometry_error = || {
                    format!(
                        "state port {} changed carry geometry or disagrees with its graph",
                        a.input
                    )
                };
                let old_shape = shape(a, &old_io).ok_or_else(geometry_error)?;
                let new_shape = shape(b, &new_io).ok_or_else(geometry_error)?;
                if old_shape.len() != new_shape.len()
                    || old_shape
                        .iter()
                        .zip(&new_shape)
                        .enumerate()
                        .any(|(i, (a, b))| Some(i) != axis && a != b)
                    || axis.is_some_and(|axis| {
                        old_shape.len() != 4
                            || old_shape[axis] != self.old.max_sequence_length
                            || new_shape[axis] != self.new.max_sequence_length
                    })
                {
                    return Err(geometry_error());
                }
                plan.push(Transfer {
                    input: a.input.clone(),
                    axis,
                    old_shape,
                    new_shape,
                });
            }
        }
        if !plan.iter().any(|p| p.axis.is_some()) {
            return Err("paired graphs have no proved fixed K/V prefix ports".into());
        }
        Ok(plan)
    }
}

struct Transfer {
    input: String,
    axis: Option<usize>,
    old_shape: Vec<usize>,
    new_shape: Vec<usize>,
}

type State = BTreeMap<String, Tensor>;

fn translate(
    plan: &[Transfer],
    source: &State,
    target_seed: &State,
    history: &[i64],
    target_prefix: &[i64],
) -> Result<State, String> {
    if history != target_prefix {
        return Err(
            "target prefix differs from the committed token history at contiguous positions".into(),
        );
    }
    plan.iter()
        .map(|port| {
            let old = &source[&port.input];
            let target = &target_seed[&port.input];
            if old.shape != port.old_shape
                || target.shape != port.new_shape
                || old.dtype != target.dtype
            {
                return Err(format!(
                    "state port {} does not match the paired geometry",
                    port.input
                ));
            }
            let Some(axis) = port.axis else {
                return Ok((port.input.clone(), old.clone()));
            };
            if history.len() > old.shape[axis] {
                return Err("committed prefix exceeds the source capacity".into());
            }
            let row = old.shape[axis + 1..].iter().product::<usize>()
                * old
                    .dtype
                    .checked_storage_bytes(1)
                    .expect("fixture has byte-addressable state");
            let mut bytes = target.as_bytes().to_vec();
            let old_stride = old.shape[axis] * row;
            let new_stride = target.shape[axis] * row;
            let prefix_bytes = history.len() * row;
            for (src, dst) in old
                .as_bytes()
                .chunks_exact(old_stride)
                .zip(bytes.chunks_exact_mut(new_stride))
            {
                dst[..prefix_bytes].copy_from_slice(&src[..prefix_bytes]);
            }
            let value = Tensor::from_raw(target.dtype, target.shape.clone(), &bytes)
                .map_err(|e| e.to_string())?;
            Ok((port.input.clone(), value))
        })
        .collect()
}

fn step(
    session: &mut InferenceSession,
    model: &BuiltModel,
    state: &mut State,
    start: usize,
    ids: &[i64],
) -> Vec<u8> {
    let tokens = Tensor::from_i64(&[1, ids.len()], ids).unwrap();
    let positions = Tensor::from_i64(
        &[1, ids.len()],
        &(start..start + ids.len())
            .map(|pos| pos as i64)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let abi = &model.decoder;
    let mut inputs = vec![
        (abi.token_input.as_deref().unwrap(), &tokens),
        (abi.position_ids_input.as_deref().unwrap(), &positions),
    ];
    inputs.extend(state.iter().map(|(name, tensor)| (name.as_str(), tensor)));
    let outputs = session.run(&inputs).unwrap();
    let mut outputs = session
        .outputs()
        .iter()
        .map(|p| p.name.as_str())
        .zip(outputs)
        .collect::<BTreeMap<_, _>>();
    for p in abi.state_groups.iter().flat_map(|g| &g.ports) {
        state.insert(p.input.clone(), outputs.remove(p.output.as_str()).unwrap());
    }
    outputs[abi.logits_output.as_deref().unwrap()]
        .as_bytes()
        .to_vec()
}

#[test]
fn fixed_capacity_producer_qualification() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("fixed-capacities.gguf");
    std::fs::write(
        &path,
        fixture::SyntheticQwen4Fixture::new()
            .with_indexer_budget(2048, 4)
            .single_file(),
    )
    .unwrap();
    let source = admitted_source::open(&path);
    let group = AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let Err(profile) = CapacityPair::build(&group, 2051, 2052) else {
        panic!("dense-to-sparse switch cannot reconstruct indexer history")
    };
    assert!(profile.contains("pooled history"), "{profile}");

    let mut pair = CapacityPair::build(&group, 8, 16).unwrap();
    let plan = pair.plan().unwrap();
    let compile = |model: &BuiltModel| {
        InferenceSession::builder()
            .model_graph_with_keyed_weights(
                model.graph.clone(),
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap()
    };
    let (mut small, mut large, mut destination) =
        (compile(&pair.old), compile(&pair.new), compile(&pair.new));
    let (mut committed, mut oracle) =
        (seed_state(&pair.old.decoder), seed_state(&pair.new.decoder));
    let history = [0, 1, 3, 2, 4, 5, 6, 1];
    for (pos, token) in history.iter().enumerate() {
        let ids = std::slice::from_ref(token);
        assert_eq!(
            step(&mut small, &pair.old, &mut committed, pos, ids),
            step(&mut large, &pair.new, &mut oracle, pos, ids)
        );
    }
    let target_seed = seed_state(&pair.new.decoder);
    let mut wrong = history;
    wrong[7] = 0;
    assert!(
        translate(&plan, &committed, &target_seed, &history, &wrong)
            .unwrap_err()
            .contains("token history")
    );
    let mut migrated = translate(&plan, &committed, &target_seed, &history, &history).unwrap();
    assert_eq!(migrated.len(), oracle.len());
    for (name, tensor) in &migrated {
        assert_eq!(tensor.as_bytes(), oracle[name].as_bytes(), "{name}");
    }
    for (pos, token) in [(8, 5), (9, 6)] {
        assert_eq!(
            step(&mut large, &pair.new, &mut oracle, pos, &[token]),
            step(&mut destination, &pair.new, &mut migrated, pos, &[token]),
            "continuation at position {pos}",
        );
    }

    let carry = &mut pair
        .new
        .decoder
        .state_groups
        .iter_mut()
        .find(|g| g.kind == StateKind::Recurrent)
        .unwrap()
        .ports[0];
    carry.contract.shape[1] = TensorDimension::Fixed(99);
    assert!(pair.plan().err().unwrap().contains("carry geometry"));
}
