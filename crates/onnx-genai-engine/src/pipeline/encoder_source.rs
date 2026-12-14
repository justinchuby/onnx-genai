//! The hosted source coordinate is independent of decoder token history.
use super::{PipelineTensors, WorkflowRuntime, WorkflowStateValue};
use anyhow::Context;
use onnx_genai_metadata::{
    ComponentImplementation, StateKind, WorkflowNode, WorkflowStateScope,
    state_plan::ResolvedStateCell,
};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct EncoderSource {
    digest: [u8; 32],
    frames: usize,
}

pub(super) fn is_encoder_cell(cell: &ResolvedStateCell) -> bool {
    cell.service.as_ref().is_some_and(|service| {
        matches!(service.kind, StateKind::Encoder | StateKind::CrossAttention)
    })
}

fn extent(shape: &[i64], axis: usize) -> anyhow::Result<usize> {
    let dim = shape
        .get(axis)
        .context("encoder source coordinate axis is absent from the actual tensor")?;
    usize::try_from(*dim).context("encoder source frame extent must be nonnegative")
}

impl WorkflowRuntime {
    pub(super) fn encoder_producer(&self) -> anyhow::Result<Option<&WorkflowNode>> {
        let workflow = &self.plan.workflow;
        let plan = self.resolved_state_plan();
        let mut internal = Vec::new();
        for (_, group) in plan.groups().filter(|(_, group)| {
            group.members.keys().any(|name| {
                plan.cell(name).is_some_and(|cell| {
                    is_encoder_cell(cell) && cell.lifecycle.scope == WorkflowStateScope::Session
                })
            })
        }) {
            let bindings = group.members.values().map(|member| &member.seed.binding);
            let missing: Vec<_> = bindings
                .clone()
                .filter(|binding| !workflow.inputs.contains_key(*binding))
                .collect();
            anyhow::ensure!(
                missing.is_empty() || missing.len() == group.members.len(),
                "hosted encoder groups cannot mix external and internally produced source members"
            );
            internal.extend(missing);
        }
        if internal.is_empty() {
            return Ok(None);
        }
        let WorkflowNode::Sequence { nodes } = self.plan.compiled_workflow.graph() else {
            anyhow::bail!(
                "internal encoder sources require a top-level producer followed by their consumers"
            );
        };
        let Some(
            producer @ WorkflowNode::Invoke {
                component,
                inputs,
                outputs,
                ..
            },
        ) = nodes.first()
        else {
            anyhow::bail!(
                "internal encoder sources require an unconditional first component invocation"
            );
        };
        let declaration = &workflow.components[component];
        anyhow::ensure!(
            matches!(
                declaration.implementation,
                ComponentImplementation::Graph | ComponentImplementation::Onnx { .. }
            ) && declaration.contract.is_none()
                && workflow.effects.is_empty()
                && inputs
                    .values()
                    .all(|binding| workflow.inputs.contains_key(binding))
                && internal
                    .iter()
                    .all(|binding| outputs.iter().any(|(port, output)| {
                        output == *binding
                            && declaration
                                .ports
                                .outputs
                                .get(port)
                                .is_some_and(|contract| contract.padding.is_empty())
                    })),
            "internal encoder sources must be unpadded outputs of the first Native graph invocation, from workflow inputs only and without hosted contracts or effects"
        );
        Ok(Some(producer))
    }

    pub(crate) fn has_session_encoder_source(&self) -> bool {
        self.resolved_state_plan()
            .session_cells()
            .any(|(_, cell)| is_encoder_cell(cell))
    }

    pub(super) fn prepare_encoder_sources(
        &self,
        session: &str,
        values: &PipelineTensors,
        remaps_rows: bool,
        internal: bool,
    ) -> anyhow::Result<BTreeMap<String, EncoderSource>> {
        let plan = self.resolved_state_plan();
        let table = self.worker.session_state.borrow();
        let mut sources = BTreeMap::new();
        for (name, group) in plan.groups().filter(|(_, group)| {
            matches!(
                group.service.kind,
                StateKind::Encoder | StateKind::CrossAttention
            ) && group.members.keys().any(|name| {
                plan.cell(name)
                    .is_some_and(|cell| cell.lifecycle.scope == WorkflowStateScope::Session)
            })
        }) {
            if group
                .members
                .values()
                .any(|member| !self.plan.workflow.inputs.contains_key(&member.seed.binding))
                != internal
            {
                continue;
            }
            anyhow::ensure!(
                !remaps_rows && group.logical_lengths.is_none(),
                "hosted encoder group '{name}' requires an unremapped, fully materialized source; use a session without row remapping or explicit valid-length padding"
            );
            anyhow::ensure!(
                group.ports.values().flatten().all(|(_, binding)| {
                    binding.aliasing == onnx_genai_metadata::StateAliasing::Forbidden
                }),
                "hosted encoder group '{name}' requires non-aliasing source ports; use a frozen source or an explicit in-place participant"
            );
            let axis = group.coordinate.with_context(|| format!(
                "hosted encoder group '{name}' has no source frame coordinate; declare its sequence_axis"
            ))?.axis;
            let mut digest = Sha256::new();
            let mut frames = None;
            for (cell_name, member) in &group.members {
                let binding = &member.seed.binding;
                anyhow::ensure!(
                    self.plan
                        .workflow
                        .inputs
                        .get(binding)
                        .is_none_or(|input| input.contract.padding.is_empty()),
                    "hosted encoder source '{binding}' has padded frames without a supported valid-frame participant; bind the exact unpadded source"
                );
                let value = values.get(binding).with_context(|| {
                    format!(
                        "bind frozen encoder source '{binding}' for group '{name}' on each turn"
                    )
                })?;
                let raw = value.as_raw_bytes().with_context(|| format!(
                    "hosted encoder source '{binding}' has no readable Host identity; bind a Host tensor or use an explicit device-source participant"
                ))?;
                let member_frames = extent(value.shape(), axis)?;
                anyhow::ensure!(
                    frames.is_none_or(|frames| frames == member_frames),
                    "hosted encoder group '{name}' members disagree on the source frame extent"
                );
                frames = Some(member_frames);
                digest.update(cell_name.len().to_le_bytes());
                digest.update(cell_name);
                digest.update([value.dtype() as u8]);
                digest.update(value.shape().len().to_le_bytes());
                for dim in value.shape() {
                    digest.update(dim.to_le_bytes());
                }
                digest.update(raw.len().to_le_bytes());
                digest.update(raw);
            }
            let source = EncoderSource {
                digest: digest.finalize().into(),
                frames: frames.context("encoder source group has no bound members")?,
            };
            for cell in group.members.keys().filter(|cell| {
                plan.cell(cell)
                    .is_some_and(|cell| cell.lifecycle.scope == WorkflowStateScope::Session)
            }) {
                anyhow::ensure!(
                    plan.cell(cell)
                        .is_some_and(|cell| cell.transaction.required),
                    "hosted encoder cell '{cell}' is not a committed semantic participant; declare semantic session state for reusable encoder memory"
                );
                if let Some(previous) = table.get_cell(session, cell) {
                    anyhow::ensure!(
                        previous.encoder_source() == Some(source),
                        "hosted encoder source changed or lacks provenance for session '{session}', group '{name}'; bind the original source or reset the session before switching sources"
                    );
                }
                sources.insert(cell.clone(), source);
            }
        }
        Ok(sources)
    }

    pub(super) fn seal_encoder_state(
        &self,
        cell: &str,
        source: EncoderSource,
        value: &onnx_genai_model_io::Value,
        inputs: &PipelineTensors,
        producer_outputs: &PipelineTensors,
    ) -> anyhow::Result<()> {
        let group = self
            .resolved_state_plan()
            .cell(cell)
            .and_then(|cell| cell.service.as_ref())
            .and_then(|service| self.resolved_state_plan().group(&service.group))
            .context("encoder state cell lost its resolved source group")?;
        let axis = group
            .coordinate
            .context("encoder state group lost its source frame coordinate")?
            .axis;
        let frames = extent(value.shape(), axis)?;
        anyhow::ensure!(
            frames == source.frames,
            "hosted encoder cell '{cell}' changed its source frame count from {} to {}; use a source-preserving cross-attention state writer",
            source.frames,
            frames
        );
        let binding = &group.members[cell].seed.binding;
        let seed = if self.plan.workflow.inputs.contains_key(binding) {
            inputs.get(binding)
        } else {
            producer_outputs.get(binding)
        }
        .with_context(|| {
            format!("frozen encoder source '{binding}' disappeared before publication")
        })?;
        anyhow::ensure!(
            seed.dtype() == value.dtype()
                && seed.shape() == value.shape()
                && seed.as_raw_bytes()? == value.as_raw_bytes()?,
            "hosted encoder cell '{cell}' did not preserve its frozen source binding '{binding}'; expose the complete precomputed state as the source, or run the producer statelessly"
        );
        Ok(())
    }

    pub(super) fn validate_encoder_checkpoint(
        &self,
        target: &str,
        checkpoint: &[(String, WorkflowStateValue)],
    ) -> anyhow::Result<()> {
        let live = self.worker.session_state.borrow();
        for (cell, state) in self
            .resolved_state_plan()
            .session_cells()
            .filter(|(_, cell)| is_encoder_cell(cell))
        {
            let before = live.get_cell(target, cell);
            let saved = checkpoint
                .iter()
                .find(|(name, _)| name == cell)
                .map(|(_, value)| value);
            let matches = match (before, saved) {
                (Some(before), Some(saved)) => {
                    before.encoder_source().is_some()
                        && before.encoder_source() == saved.encoder_source()
                }
                (None, None) => true,
                _ => false,
            };
            anyhow::ensure!(
                matches,
                "cannot restore hosted encoder group '{}' in session '{target}': the checkpoint source identity or frame extent differs; restore a checkpoint for the same bound source",
                state.service.as_ref().expect("encoder group").group
            );
        }
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn rewind_encoder_session_decoder(
        &self,
        session: &str,
        position: usize,
    ) -> anyhow::Result<()> {
        self.require_session_idle(session)?;
        anyhow::ensure!(
            self.plan.decode_backend == crate::EngineDecodeBackend::Native,
            "hosted encoder decoder rewind requires the Native workflow runtime"
        );
        let plan = self.resolved_state_plan();
        let (history, _, _, _) = super::workflow::workflow_prompt_continuation(plan, &self.plan.workflow)
            .context("hosted decoder rewind requires a declared prompt continuation; restore a matching checkpoint instead")?;
        anyhow::ensure!(
            self.has_session_encoder_source()
                && self.plan.workflow.effects.is_empty()
                && plan
                    .session_cells()
                    .all(|(name, cell)| name == history || is_encoder_cell(cell)),
            "hosted decoder rewind supports only replayed prompt history with frozen encoder state; restore a checkpoint for other committed state participants"
        );
        if let Some(components) = &self.backend.native_components {
            anyhow::ensure!(
                !components.borrow_mut().has_semantic_execution_state()?,
                "hosted decoder rewind cannot reconstruct persistent Native component state; use an exact component checkpoint"
            );
        }
        let live = self.worker.session_state.borrow();
        let state = live.get_cell(session, history).context(
            "hosted decoder history is not materialized; commit a turn before rewinding",
        )?;
        let tokens = state.to_vec_i64()?;
        let prefix = tokens.get(..position).with_context(|| {
            format!(
                "cannot rewind hosted decoder history of {} tokens to {position}",
                tokens.len()
            )
        })?;
        let width = i64::try_from(position)?;
        let shape = match state.shape() {
            [_] => vec![width],
            [1, _] => vec![1, width],
            _ => anyhow::bail!(
                "hosted decoder history must be a single logical sequence; use an explicit row participant"
            ),
        };
        let value = onnx_genai_model_io::Value::from_slice_i64(prefix, &shape)?;
        drop(live);
        let current = self.bind_session_turn_version(session)?;
        let version = self.prepare_session_version_advance(session, &current)?;
        let scope = &self.worker.session_allocation_scope;
        let mut staged = super::session_tables::StagedSessionWrites::new(scope);
        staged.push(
            super::session_tables::PreparedSessionKey::cell(scope, session, history)?,
            WorkflowStateValue::capture(&value, scope)?,
        )?;
        self.worker
            .session_state
            .borrow_mut()
            .prepare(staged)?
            .publish();
        version.commit();
        Ok(())
    }
}
