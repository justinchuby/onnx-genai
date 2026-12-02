//! One complete Native workflow component inventory. Payload ownership stays
//! with the Session's actual Host allocator; no runtime-owned Value or pointer
//! is treated as a semantic node-state snapshot.
use super::NativeComponent;
use crate::native_decode::node_state::{self, NativeNodeState};
use anyhow::Context;
use std::collections::HashMap;
use std::sync::Arc;

pub(super) struct ComponentExecutionState {
    pub(super) entries: Vec<(String, Vec<NativeNodeState>)>,
    // Descriptor backing drops before its funding.
    pub(super) _metadata: Option<Arc<crate::ProcessorExternalAdmission>>,
}

pub(super) fn component_names(
    components: &HashMap<String, NativeComponent>,
) -> anyhow::Result<Vec<String>> {
    let mut names = Vec::new();
    names
        .try_reserve_exact(components.len())
        .context("reserve complete workflow component-state inventory before capture")?;
    for name in components.keys() {
        let mut owned = String::new();
        owned
            .try_reserve_exact(name.len())
            .context("reserve workflow component-state name before capture")?;
        owned.push_str(name);
        names.push(owned);
    }
    names.sort();
    Ok(names)
}

pub(super) fn component_metadata_bound(
    components: &HashMap<String, NativeComponent>,
) -> anyhow::Result<u64> {
    let mut bytes = 1024u64;
    for (name, component) in components {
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

/// Descriptor-only bound. Payloads have separate exact scope owners; lexical
/// paths share the loaded registry. Node vectors reserve their exact inventory.
pub(super) fn snapshot_metadata_bound(
    components: &HashMap<String, NativeComponent>,
) -> anyhow::Result<u64> {
    let entry = std::mem::size_of::<(String, Vec<NativeNodeState>)>();
    let mut bytes = components
        .len()
        .checked_mul(entry)
        .and_then(|n| n.checked_add(std::mem::size_of::<ComponentExecutionState>()))
        .and_then(|n| {
            n.checked_add(
                std::mem::size_of::<crate::ProcessorExternalAdmission>()
                    + 2 * std::mem::size_of::<usize>(),
            )
        })
        .context("Native component snapshot descriptor count overflows")?;
    for (name, component) in components {
        bytes = bytes
            .checked_add(name.len())
            .context("Native component name descriptor count overflows")?;
        bytes = bytes
            .checked_add(usize::try_from(
                node_state::initial_capture_inventory(&component.session)?.descriptor_bytes()?,
            )?)
            .context("Native snapshot node descriptor bound overflows")?;
    }
    Ok(u64::try_from(bytes)?)
}

impl ComponentExecutionState {
    pub(super) fn funded(
        mut metadata: crate::ProcessorExternalAdmission,
        // Parameters drop in reverse declaration order on an audit error:
        // descriptor backing must go before its funding parameter.
        entries: Vec<(String, Vec<NativeNodeState>)>,
    ) -> anyhow::Result<Self> {
        let mut bytes = entries
            .capacity()
            .checked_mul(std::mem::size_of::<(String, Vec<NativeNodeState>)>())
            .and_then(|n| n.checked_add(std::mem::size_of::<Self>()))
            .and_then(|n| {
                n.checked_add(
                    std::mem::size_of::<crate::ProcessorExternalAdmission>()
                        + 2 * std::mem::size_of::<usize>(),
                )
            })
            .context("Native retained component descriptor size overflows")?;
        for (name, nodes) in &entries {
            bytes = bytes
                .checked_add(name.capacity())
                .and_then(|n| {
                    nodes
                        .capacity()
                        .checked_mul(std::mem::size_of::<NativeNodeState>())
                        .and_then(|v| n.checked_add(v))
                })
                .context("Native retained component entry capacity overflows")?;
            for node in nodes {
                bytes = bytes
                    .checked_add(usize::try_from(node.descriptor_bytes()?)?)
                    .context("Native retained codec schema capacity overflows")?;
            }
        }
        let bytes = u64::try_from(bytes)?;
        anyhow::ensure!(
            bytes <= metadata.bytes(),
            "Native component descriptor capacity {bytes} exceeds admitted {} bytes; capture with exact-capacity metadata backing",
            metadata.bytes()
        );
        metadata.shrink_to(bytes);
        Ok(Self {
            entries,
            _metadata: Some(Arc::new(metadata)),
        })
    }

    pub(super) fn capture(
        components: &mut HashMap<String, NativeComponent>,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        let metadata = scope.reserve_external(
            snapshot_metadata_bound(components)?, crate::ProcessorAllocationRole::SemanticState,
        ).context("admit complete Native component snapshot metadata before copying; release Host/process headroom")?;
        let _temporary = scope
            .reserve_external(
                u64::try_from(
                    components
                        .len()
                        .checked_mul(std::mem::size_of::<String>())
                        .context("Native temporary name slots overflow")?,
                )?,
                crate::ProcessorAllocationRole::Scratch,
            )
            .context("admit temporary Native component name-index backing before capture")?;
        let names = component_names(components)?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(names.len())
            .context("reserve complete workflow semantic-state capsule before capture")?;
        for name in names {
            let component = components.get_mut(&name)
                .with_context(|| format!("Native workflow component '{name}' disappeared during state capture; reload this worker"))?;
            let state = node_state::capture(&mut component.session, scope).with_context(|| {
                format!(
                    "capture actual semantic kernel state of Native workflow component '{name}'"
                )
            })?;
            entries.push((name, state));
        }
        Self::funded(metadata, entries)
    }

    pub(super) fn initial(
        components: &HashMap<String, NativeComponent>,
        scope: &crate::ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        let metadata = scope.reserve_external(
            snapshot_metadata_bound(components)?, crate::ProcessorAllocationRole::SemanticState,
        ).context("admit complete Native component snapshot metadata before copying; release Host/process headroom")?;
        let _temporary = scope
            .reserve_external(
                u64::try_from(
                    components
                        .len()
                        .checked_mul(std::mem::size_of::<String>())
                        .context("Native temporary name slots overflow")?,
                )?,
                crate::ProcessorAllocationRole::Scratch,
            )
            .context("admit temporary Native component name-index backing before capture")?;
        let names = component_names(components)?;
        let mut entries = Vec::new();
        entries
            .try_reserve_exact(names.len())
            .context("reserve complete initial workflow semantic-state capsule")?;
        for name in names {
            let component = components.get(&name)
                .with_context(|| format!("Native workflow component '{name}' disappeared during initial-state capture; reload this worker"))?;
            let state = node_state::capture_initial(&component.session, scope)
                .with_context(|| format!("capture declared initial semantic state of Native workflow component '{name}' without rewinding live kernels"))?;
            entries.push((name, state));
        }
        Self::funded(metadata, entries)
    }

    pub(super) fn has_semantic_state(&self) -> bool {
        self.entries.iter().any(|(_, states)| !states.is_empty())
    }

    /// Check the entire component and node inventory before the first restore
    /// write. Even components with zero semantic nodes remain explicit entries.
    pub(super) fn validate(
        &self,
        components: &mut HashMap<String, NativeComponent>,
    ) -> anyhow::Result<()> {
        let expected = component_names(components)?;
        anyhow::ensure!(
            self.entries.len() == expected.len(),
            "workflow state lists {} Native components but this worker has {}; restore the original package's complete component inventory",
            self.entries.len(),
            expected.len()
        );
        for ((name, states), expected_name) in self.entries.iter().zip(expected) {
            anyhow::ensure!(
                name == &expected_name,
                "workflow state component '{name}' differs from expected '{expected_name}'; restore the original package and canonical component inventory"
            );
            let component = components.get_mut(name)
                .with_context(|| format!("Native workflow state component '{name}' is missing; reload the original package"))?;
            node_state::validate(&mut component.session, states)
                .with_context(|| format!("validate complete semantic-state inventory of Native workflow component '{name}' before writes"))?;
        }
        Ok(())
    }

    /// The caller owns a complete undo boundary. Codec restore failure after
    /// validation must restore that whole boundary, or poison the worker.
    pub(super) fn restore(
        &self,
        components: &mut HashMap<String, NativeComponent>,
    ) -> anyhow::Result<()> {
        self.validate(components)?;
        for (name, states) in &self.entries {
            let component = components.get_mut(name)
                .with_context(|| format!("Native workflow state component '{name}' disappeared during restore; reload this worker"))?;
            node_state::restore(&mut component.session, states)
                .with_context(|| format!("restore semantic kernel state of Native workflow component '{name}'; restore the complete turn undo boundary on failure"))?;
        }
        Ok(())
    }
}

use super::NativeComponentSet;
use std::cell::RefCell;

#[derive(Default)]
pub(super) struct ComponentSemanticOwners {
    pub(super) enabled: bool,
    pub(super) active: Option<String>,
    pub(super) dormant: HashMap<String, ComponentExecutionState>,
    pub(super) in_turn: bool,
    pub(super) poisoned: Option<String>,
}

impl ComponentSemanticOwners {
    pub(super) fn new(enabled: bool) -> Self {
        Self {
            enabled,
            ..Self::default()
        }
    }
}

/// One pre-admitted undo boundary. Commit only at the workflow transaction's
/// actual commit point, before any later fallible transport/journal work.
pub(crate) struct ComponentTurn<'a> {
    set: &'a RefCell<NativeComponentSet>,
    original: Option<ComponentExecutionState>,
    previous: Option<String>,
    incoming: Option<String>,
}
impl<'a> ComponentTurn<'a> {
    pub(crate) fn begin(
        set: &'a RefCell<NativeComponentSet>,
        owner: Option<&str>,
    ) -> anyhow::Result<Option<Self>> {
        let mut worker = set.borrow_mut();
        // This first profile is the explicitly selected CPU execution provider.
        // Device/plugin participants retain their existing ordinary execution
        // path; they cannot advertise this Host semantic ownership capability.
        let owners = &worker.semantic_owners;
        if !owners.enabled {
            return Ok(None);
        }
        anyhow::ensure!(
            !owners.in_turn,
            "Native workflow component state is already leased by an active turn; finish that turn before starting another"
        );
        anyhow::ensure!(
            owners.poisoned.is_none(),
            "Native workflow component state is poisoned after failed rollback: {}; reload this worker before retrying",
            owners
                .poisoned
                .as_deref()
                .unwrap_or("unknown rollback failure")
        );
        let mut incoming = None;
        if let Some(owner) = owner {
            let mut name = String::new();
            name.try_reserve_exact(owner.len())
                .context("reserve Native workflow logical owner before execution")?;
            name.push_str(owner);
            incoming = Some(name);
        }
        let scope = worker.semantic_payload_scope()?.clone();
        let original = ComponentExecutionState::capture(&mut worker.components, &scope)?;
        if !original.has_semantic_state() {
            return Ok(None);
        }
        let NativeComponentSet {
            components,
            semantic_owners,
            ..
        } = &mut *worker;
        let owners = semantic_owners;
        let switching = incoming.as_deref() != owners.active.as_deref();
        if switching && owners.active.is_some() {
            owners
                .dormant
                .try_reserve(1)
                .context("reserve displaced Native workflow owner before any forward")?;
        }
        let same_named_owner = incoming.is_some() && !switching;
        let selection = if same_named_owner {
            Ok(())
        } else if let Some(saved) = incoming
            .as_deref()
            .and_then(|name| owners.dormant.get(name))
        {
            saved.restore(components)
        } else {
            ComponentExecutionState::initial(components, &scope)
                .and_then(|initial| initial.restore(components))
        };
        if let Err(error) = selection {
            if let Err(rollback) = original.restore(components) {
                owners.poisoned = Some(format!("{rollback:#}"));
                return Err(error.context(format!("prepare Native workflow owner failed and complete undo failed: {rollback:#}; reload this worker")));
            }
            return Err(error.context("prepare Native workflow logical owner before execution; prior physical owner was restored"));
        }
        let previous = owners.active.take();
        owners.in_turn = true;
        drop(worker);
        Ok(Some(Self {
            set,
            original: Some(original),
            previous,
            incoming,
        }))
    }

    pub(crate) fn commit(&mut self) {
        let Some(original) = self.original.take() else {
            return;
        };
        let mut worker = self.set.borrow_mut();
        let owners = &mut worker.semantic_owners;
        if self.previous.as_deref() != self.incoming.as_deref()
            && let Some(previous) = self.previous.take()
        {
            // Capacity and the String key were admitted before execution.
            owners.dormant.insert(previous, original);
        }
        if let Some(incoming) = self.incoming.as_deref() {
            owners.dormant.remove(incoming);
        }
        owners.active = self.incoming.take();
        owners.in_turn = false;
    }

    pub(crate) fn abort(&mut self) -> anyhow::Result<()> {
        let Some(original) = self.original.take() else {
            return Ok(());
        };
        let mut worker = self.set.borrow_mut();
        let result = original.restore(&mut worker.components);
        let owners = &mut worker.semantic_owners;
        owners.active = self.previous.take();
        owners.in_turn = false;
        if let Err(error) = result {
            owners.poisoned = Some(format!("{error:#}"));
            return Err(error.context("complete Native workflow component undo failed; this worker is poisoned and must be reloaded"));
        }
        Ok(())
    }
}
impl Drop for ComponentTurn<'_> {
    fn drop(&mut self) {
        // Explicit error paths call abort and retain its cause. Unwinding also
        // restores the boundary; an unsuccessful restore poisons the worker.
        let _ = self.abort();
    }
}

impl NativeComponentSet {
    pub(crate) fn forget_semantic_owner(&mut self, owner: &str) -> anyhow::Result<()> {
        let owners = &self.semantic_owners;
        if !owners.enabled {
            return Ok(());
        }
        anyhow::ensure!(
            !owners.in_turn,
            "cannot reset Native workflow owner '{owner}' during an active component turn; wait for commit or abort"
        );
        anyhow::ensure!(
            owners.poisoned.is_none(),
            "cannot reset Native workflow owner '{owner}' after failed component rollback; reload this worker"
        );
        if owners.active.as_deref() != Some(owner) {
            self.semantic_owners.dormant.remove(owner);
            return Ok(());
        }
        let scope = self.semantic_payload_scope()?.clone();
        let original = ComponentExecutionState::capture(&mut self.components, &scope)?;
        let initial = ComponentExecutionState::initial(&self.components, &scope)?;
        if let Err(error) = initial.restore(&mut self.components) {
            if let Err(rollback) = original.restore(&mut self.components) {
                self.semantic_owners.poisoned = Some(format!("{rollback:#}"));
                return Err(error.context(format!("reset Native workflow owner '{owner}' and undo both failed: {rollback:#}; reload this worker")));
            }
            return Err(error.context(format!("reset Native workflow owner '{owner}' failed; its complete prior component state was restored")));
        }
        self.semantic_owners.active = None;
        self.semantic_owners.dormant.remove(owner);
        Ok(())
    }
}
