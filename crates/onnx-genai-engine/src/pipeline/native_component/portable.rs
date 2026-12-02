//! Complete component capsule layout, governed payload I/O and publication.
use super::{NativeComponentSet, fork::NativeComponentSnapshot, state::ComponentExecutionState};
use crate::native_decode::node_state::{
    NativeNodeState, NativeNodeStateLayout, ValidatedNodeLayout,
};
use anyhow::Context;
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ComponentStateLayout {
    pub(crate) name: String,
    pub(crate) nodes: Vec<NativeNodeStateLayout>,
}

pub(crate) struct PreparedComponentReplacement {
    owner: String,
    snapshot: NativeComponentSnapshot,
}

impl NativeComponentSnapshot {
    pub(crate) fn portable_layout(&self) -> Vec<ComponentStateLayout> {
        self.0
            .entries
            .iter()
            .map(|(name, nodes)| ComponentStateLayout {
                name: name.clone(),
                nodes: nodes.iter().map(NativeNodeState::layout).collect(),
            })
            .collect()
    }

    pub(crate) fn write_portable_payload(&self, writer: &mut impl Write) -> anyhow::Result<()> {
        for (name, nodes) in &self.0.entries {
            for (index, node) in nodes.iter().enumerate() {
                writer.write_all(node.payload()).with_context(|| format!(
                    "write complete semantic payload of workflow component '{name}' participant {index}; discard the partial staged file and retry"
                ))?;
            }
        }
        Ok(())
    }
}

impl NativeComponentSet {
    pub(crate) fn portable_metadata_bound(&self) -> anyhow::Result<u64> {
        let mut bytes = 0u64;
        for (name, component) in &self.components {
            bytes = bytes
                .checked_add(512)
                .and_then(|n| n.checked_add((name.len() as u64).checked_mul(16)?))
                .context("component metadata size overflows")?;
            component
                .session
                .visit_initial_node_execution_states(|path, codec| {
                    let mut node = 512u64
                        .checked_add(
                            (codec.portable_schema().len() as u64)
                                .checked_mul(16)
                                .ok_or_else(|| {
                                    onnx_runtime_session::SessionError::Internal(
                                        "codec identity size overflows".into(),
                                    )
                                })?,
                        )
                        .ok_or_else(|| {
                            onnx_runtime_session::SessionError::Internal(
                                "node metadata size overflows".into(),
                            )
                        })?;
                    for step in path.graphs.iter() {
                        node = node
                            .checked_add(256)
                            .and_then(|n| {
                                n.checked_add((step.attribute.name.len() as u64).checked_mul(16)?)
                            })
                            .ok_or_else(|| {
                                onnx_runtime_session::SessionError::Internal(
                                    "lexical metadata size overflows".into(),
                                )
                            })?;
                    }
                    bytes = bytes.checked_add(node).ok_or_else(|| {
                        onnx_runtime_session::SessionError::Internal(
                            "component metadata size overflows".into(),
                        )
                    })?;
                    Ok(())
                })?;
        }
        Ok(bytes)
    }

    pub(crate) fn require_portable_provider(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.semantic_owners.enabled,
            "portable workflow files require admitted Native CPU component state; device/provider participants are not implemented"
        );
        for (name, component) in &self.components {
            component.session.visit_initial_node_execution_states(|_, _| Ok(()))
                .with_context(|| format!("validate complete initial semantic inventory of component '{name}' for portable files"))?;
        }
        Ok(())
    }

    pub(crate) fn capture_portable_snapshot(
        &mut self,
        owner: &str,
    ) -> anyhow::Result<NativeComponentSnapshot> {
        anyhow::ensure!(
            self.semantic_owners.enabled,
            "portable workflow files require an admitted Native CPU component participant; select the host-state profile"
        );
        self.capture_complete_snapshot(owner)
    }

    /// Check the full inventory before allocating or reading node payloads.
    /// Each lexical path is checked against the actual loaded Session registry,
    /// including branches that have never executed a concrete specialization.
    pub(crate) fn validate_portable_layout(
        &self,
        layout: &[ComponentStateLayout],
    ) -> anyhow::Result<Vec<Vec<ValidatedNodeLayout>>> {
        anyhow::ensure!(
            self.semantic_owners.enabled,
            "portable workflow files require admitted Native CPU component state; select the host-state profile or implement the device/provider participant"
        );
        let expected = super::state::component_names(&self.components)?;
        anyhow::ensure!(
            layout.len() == expected.len(),
            "workflow file contains {} components but the loaded package has {}; restore its complete original inventory",
            layout.len(),
            expected.len()
        );
        let mut validated = Vec::new();
        validated.try_reserve_exact(layout.len()).context(
            "reserve complete validated workflow component inventory before payload reads",
        )?;
        for (file, expected) in layout.iter().zip(expected) {
            anyhow::ensure!(
                file.name == expected,
                "workflow file component '{}' differs from expected '{expected}'; restore a complete canonical inventory from the original package",
                file.name
            );
            let component = self.components.get(&expected).with_context(|| format!(
                "loaded workflow component '{expected}' disappeared during manifest validation; reload this worker"
            ))?;
            let mut nodes = Vec::new();
            nodes
                .try_reserve_exact(file.nodes.len())
                .context("reserve validated workflow node inventory before payload reads")?;
            let mut index = 0;
            component.session.visit_initial_node_execution_states(|path, codec| {
                let node = file.nodes.get(index).ok_or_else(|| onnx_runtime_session::SessionError::Internal(format!(
                    "workflow file omits component '{expected}' semantic node {path}; restore a complete file"
                )))?;
                if !node.matches(path, codec.portable_schema()) {
                    return Err(onnx_runtime_session::SessionError::Internal(format!(
                        "workflow file component '{expected}' node {path} has a different lexical path or codec schema; restore the original component artifact"
                    )).into());
                }
                nodes.push(ValidatedNodeLayout::new(node, path, codec.portable_schema())
                    .map_err(|error| onnx_runtime_session::SessionError::Internal(format!("validate workflow component '{expected}' node {path}: {error:#}")))?);
                index += 1;
                Ok(())
            }).with_context(|| format!("validate semantic manifest of workflow component '{expected}' before payload reads"))?;
            anyhow::ensure!(
                index == file.nodes.len(),
                "workflow file component '{expected}' contains unrecognized semantic nodes; restore the original component artifact"
            );
            validated.push(nodes);
        }
        Ok(validated)
    }

    pub(crate) fn read_portable_snapshot(
        &mut self,
        layout: Vec<ComponentStateLayout>,
        reader: &mut impl Read,
    ) -> anyhow::Result<NativeComponentSnapshot> {
        let validated = self.validate_portable_layout(&layout)?;
        let scope = self.semantic_payload_scope()?.clone();
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(layout.len())
            .context("reserve complete workflow component capsule before reading payloads")?;
        for (component, validated_nodes) in layout.into_iter().zip(validated) {
            let mut nodes = Vec::new();
            nodes
                .try_reserve_exact(component.nodes.len())
                .context("reserve workflow component node inventory before payload reads")?;
            for layout in validated_nodes {
                nodes.push(
                    NativeNodeState::read_portable(layout, reader, &scope).with_context(|| {
                        format!(
                            "read governed semantic state of workflow component '{}'",
                            component.name
                        )
                    })?,
                );
            }
            entries.push((component.name, nodes));
        }
        let snapshot = NativeComponentSnapshot(ComponentExecutionState { entries });
        snapshot.0.validate(&mut self.components).context(
            "validate complete decoded workflow component capsule without writing live kernels",
        )?;
        Ok(snapshot)
    }

    /// Stage an owned replacement without touching physical kernels or maps.
    /// A restored capsule is dormant until its next turn materializes it.
    pub(crate) fn prepare_portable_replacement(
        &mut self,
        owner: &str,
        snapshot: NativeComponentSnapshot,
    ) -> anyhow::Result<PreparedComponentReplacement> {
        anyhow::ensure!(
            self.semantic_owners.enabled
                && !self.semantic_owners.in_turn
                && self.semantic_owners.poisoned.is_none(),
            "cannot restore workflow components during an active/poisoned turn or on an unsupported provider; finish the turn or reload an admitted Native CPU worker"
        );
        snapshot
            .0
            .validate(&mut self.components)
            .context("validate workflow replacement before publishing any authored state")?;
        let mut key = String::new();
        key.try_reserve_exact(owner.len())
            .context("reserve workflow restore owner before state publication")?;
        key.push_str(owner);
        self.semantic_owners
            .dormant
            .try_reserve(1)
            .context("reserve workflow restore owner table before state publication")?;
        Ok(PreparedComponentReplacement {
            owner: key,
            snapshot,
        })
    }

    pub(crate) fn publish_portable_replacement(&mut self, prepared: PreparedComponentReplacement) {
        // Serial worker publication has no allocations after map installation.
        // Invalidating this physical owner makes the next turn restore the new
        // complete dormant capsule. Other active owners remain untouched.
        if self.semantic_owners.active.as_deref() == Some(prepared.owner.as_str()) {
            self.semantic_owners.active = None;
        }
        self.semantic_owners
            .dormant
            .insert(prepared.owner, prepared.snapshot.0);
    }
}
