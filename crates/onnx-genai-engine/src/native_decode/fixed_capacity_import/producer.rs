//! Producer-only proof: both graphs are built from one admitted source and one
//! set of build inputs except for the context ceiling.
#[cfg(test)]
#[path = "../../../../onnx-genai-mobius/tests/support/admitted_gguf_source.rs"]
mod admitted_source;
#[cfg(test)]
#[allow(dead_code)]
#[path = "../../../../onnx-genai-mobius/tests/support/qwen4exp_fixture.rs"]
mod fixture;
#[path = "logical_attention_prefix.rs"]
mod logical_prefix;
#[cfg(test)]
use onnx_genai_metadata::SequenceInputKind;
use onnx_genai_metadata::{
    ShapeRecurrence, StateAliasing, StateKind, StatePortRole, StateUpdate, TensorDimension,
};
use onnx_genai_mobius::{
    builder::Limits,
    gguf::{self, BuildOptions},
    models::decoder::BuiltModel,
};
#[cfg(test)]
use onnx_runtime_ir::DataType;
use onnx_runtime_ir::graph_io::{GraphTensorInfo, ModelGraphInfo};
use onnx_runtime_loader::{AdmittedGgufGroup, AdmittedWeightSource, KeyedWeightFile};
#[cfg(test)]
use onnx_runtime_session::{DevicePreference, InferenceSession};
use std::num::NonZeroUsize;

#[cfg(test)]
pub(super) fn write_fixture(dir: &std::path::Path) -> std::path::PathBuf {
    let path = dir.join("fixed-capacities.gguf");
    std::fs::write(
        &path,
        fixture::SyntheticQwen4Fixture::new()
            .with_indexer_budget(2048, 4)
            .single_file(),
    )
    .unwrap();
    path
}

#[cfg(test)]
pub(super) fn open_fixture(dir: &std::path::Path) -> AdmittedWeightSource {
    admitted_source::open(&write_fixture(dir))
}

pub(super) struct CapacityPair {
    keyed_files: Vec<KeyedWeightFile>,
    old: BuiltModel,
    new: BuiltModel,
    max_nodes: usize,
    max_inline_bytes: usize,
}

fn all_visible_fixed(model: &BuiltModel) -> bool {
    let graph = &model.graph;
    let mut attention = graph
        .nodes()
        .values()
        .filter(|n| n.op_type == "Attention")
        .peekable();
    attention.peek().is_some()
        && attention.all(|node| {
            node.inputs().get(3).copied().flatten().is_some_and(|mask| {
                graph.nodes().values().any(|producer| {
                    producer.op_type == "LessOrEqual" && producer.outputs().contains(&Some(mask))
                })
            })
        })
}

impl CapacityPair {
    pub(super) fn with_logical_prefix(mut self) -> Result<Self, String> {
        for model in [&mut self.old, &mut self.new] {
            logical_prefix::lower(&mut model.graph, model.max_sequence_length)?;
            let inline_bytes =
                model
                    .graph
                    .initializers()
                    .values()
                    .try_fold(0usize, |total, weight| match weight {
                        onnx_runtime_ir::WeightRef::Inline(value) => {
                            total.checked_add(value.data.len())
                        }
                        _ => Some(total),
                    });
            if model.graph.nodes().len() > self.max_nodes
                || inline_bytes.is_none_or(|bytes| bytes > self.max_inline_bytes)
            {
                return Err("logical-prefix graph exceeds the prepared node or inline byte limit; increase the original graph limits or request a smaller ceiling".into());
            }
        }
        Ok(self)
    }

    #[cfg(test)]
    pub(super) fn with_qk_observers(mut self) -> Result<Self, String> {
        for model in [&mut self.old, &mut self.new] {
            let graph = &mut model.graph;
            let attention = graph
                .nodes()
                .values()
                .filter(|node| node.domain().is_empty() && node.op_type == "Attention")
                .map(|node| node.id())
                .collect::<Vec<_>>();
            if attention.is_empty() {
                return Err("QK arithmetic control requires fixed Attention nodes".into());
            }
            for id in attention {
                let mut node = graph.node(id).clone();
                if node.outputs().len() != 1 {
                    return Err(format!(
                        "QK control expected one Attention output at {id:?}"
                    ));
                }
                let shape = |index: usize| {
                    node.inputs().get(index).copied().flatten().map(|value| {
                        let value = graph.value(value);
                        (value.dtype(), value.shape().to_vec())
                    }).filter(|(dtype, shape)| *dtype == DataType::Float32 && shape.len() == 4)
                    .map(|(_, shape)| shape)
                    .ok_or_else(|| format!("QK control requires rank-four Float32 Attention input {index} at {id:?}"))
                };
                let q = shape(0)?;
                let k = shape(1)?;
                let v = shape(2)?;
                let qk = vec![q[0], q[1], q[2], k[2]];
                for (suffix, shape) in [("key", k), ("value", v), ("qk", qk)] {
                    let output = graph.create_named_value(
                        format!("capacity_control_{id:?}_{suffix}"),
                        DataType::Float32,
                        shape,
                    );
                    node.push_output(Some(output));
                    graph.add_output(output);
                }
                graph.replace_node(id, node);
            }
        }
        Ok(self)
    }

    #[cfg(test)]
    pub(super) fn build(
        source: &AdmittedWeightSource,
        old: usize,
        new: usize,
    ) -> Result<Self, String> {
        Self::build_sources(
            std::slice::from_ref(source),
            BuildOptions {
                context_limit: None,
                cache_dtype: DataType::Float16,
                sequence_source: SequenceInputKind::TokenIds,
                max_layers: 8,
                max_tensors: 1024,
                max_nodes: 16384,
                max_inline_bytes: 1024 * 1024,
            },
            old,
            new,
        )
    }

    pub(super) fn build_sources(
        sources: &[AdmittedWeightSource],
        options: BuildOptions,
        old: usize,
        new: usize,
    ) -> Result<Self, String> {
        if old == 0 || old >= new {
            return Err(format!(
                "invalid growth {old} -> {new}; choose increasing fixed capacities within the source and build limits"
            ));
        }
        let total = sources
            .iter()
            .try_fold(0usize, |total, source| {
                total.checked_add(source.bytes().len())
            })
            .ok_or("admitted GGUF source size overflows")?;
        let group = AdmittedGgufGroup::from_sources(sources, sources.len(), total, || Ok(()))
            .map_err(|error| error.to_string())?;
        let build = |capacity| {
            let options = BuildOptions {
                context_limit: NonZeroUsize::new(capacity),
                ..options
            };
            gguf::resolve(&group, options, None)
                .and_then(|resolved| {
                    if capacity > resolved.source_context() {
                        return Err(onnx_genai_mobius::MobiusError::InvalidArgument(format!(
                            "requested fixed capacity {capacity} exceeds source context {}; choose buckets within the original model context",
                            resolved.source_context(),
                        )));
                    }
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
            keyed_files: group.keyed_files(),
            old: build(old)?,
            new: build(new)?,
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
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

    pub(super) fn prepare<T>(
        &self,
        mut bind: impl FnMut(&BuiltModel, &[KeyedWeightFile]) -> Result<T, String>,
    ) -> Result<(TransferPlan, T, T), String> {
        let plan = TransferPlan(self.plan()?);
        let source = bind(&self.old, &self.keyed_files)?;
        let target = bind(&self.new, &self.keyed_files)?;
        Ok((plan, source, target))
    }

    #[cfg(test)]
    pub(super) fn oracle<T>(
        &self,
        bind: impl FnMut(&BuiltModel, InferenceSession) -> Result<T, String>,
    ) -> Result<T, String> {
        self.compile(&self.new, bind)
    }

    #[cfg(test)]
    fn compile<T>(
        &self,
        model: &BuiltModel,
        mut bind: impl FnMut(&BuiltModel, InferenceSession) -> Result<T, String>,
    ) -> Result<T, String> {
        bind(
            model,
            InferenceSession::builder()
                .model_graph_with_keyed_weights(model.graph.clone(), self.keyed_files.clone())
                .device(DevicePreference::Cpu)
                .option("optimization", "none")
                .build()
                .map_err(|error| error.to_string())?,
        )
    }

    fn plan(&self) -> Result<Vec<Transfer>, String> {
        let old_io = self.old.graph_info().map_err(|e| e.to_string())?;
        let new_io = self.new.graph_info().map_err(|e| e.to_string())?;
        if self.old.decoder.hidden_output != self.new.decoder.hidden_output
            || self.old.decoder.hidden_output.as_ref().is_some_and(|name| {
                let contract = |io: &ModelGraphInfo| {
                    io.outputs
                        .iter()
                        .find(|p| &p.name == name)
                        .map(|p| (p.dtype.clone(), p.dimensions.clone()))
                };
                contract(&old_io).is_none() || contract(&old_io) != contract(&new_io)
            })
        {
            return Err("paired graphs disagree on the last hidden output contract".into());
        }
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
                || src.aliasing == StateAliasing::Required
                || dst.aliasing == StateAliasing::Required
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
                    output: a.output.clone(),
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

#[cfg_attr(test, derive(Clone))]
pub(super) struct TransferPlan(Vec<Transfer>);

impl TransferPlan {
    pub(super) fn slots(&self) -> &[Transfer] {
        &self.0
    }
}

#[cfg_attr(test, derive(Clone))]
pub(super) struct Transfer {
    pub(super) input: String,
    pub(super) output: String,
    pub(super) axis: Option<usize>,
    pub(super) old_shape: Vec<usize>,
    pub(super) new_shape: Vec<usize>,
}

#[cfg(test)]
pub(super) fn check_profile_and_geometry(dir: &std::path::Path) {
    let source = open_fixture(dir);
    let Err(profile) =
        CapacityPair::build(&source, 2051, 2052).and_then(CapacityPair::with_logical_prefix)
    else {
        panic!("dense-to-sparse switch cannot reconstruct indexer history")
    };
    assert!(profile.contains("pooled history"), "{profile}");

    let mut pair = CapacityPair::build(&source, 8, 16).unwrap();
    assert!(!pair.plan().unwrap().is_empty());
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
