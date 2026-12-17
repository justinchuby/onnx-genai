//! Fork publication owns a complete component capsule, not a replay recipe.
use super::{NativeComponentSet, state::ComponentExecutionState};
use anyhow::Context;

pub(crate) struct NativeComponentSnapshot(pub(super) ComponentExecutionState);
pub(crate) struct PreparedComponentFork {
    owner: String,
    snapshot: NativeComponentSnapshot,
}

impl NativeComponentSnapshot {
    pub(crate) fn retain_imported_metadata(
        &mut self,
        metadata: std::sync::Arc<crate::ProcessorExternalAdmission>,
    ) {
        self.0._metadata = Some(metadata);
    }
}

fn copy_state(
    saved: &ComponentExecutionState,
    components: &std::collections::HashMap<String, super::NativeComponent>,
    scope: &crate::ProcessorAllocationScope,
) -> anyhow::Result<ComponentExecutionState> {
    let metadata = scope.reserve_external(
        super::state::snapshot_metadata_bound(components)?, crate::ProcessorAllocationRole::SemanticState,
    ).context("admit new Native component fork descriptor copies before allocating; release Host/process headroom")?;
    let mut entries = Vec::new();
    entries
        .try_reserve_exact(saved.entries.len())
        .context("reserve complete Native component fork inventory before cloning")?;
    for (name, states) in &saved.entries {
        let mut owned_name = String::new();
        owned_name
            .try_reserve_exact(name.len())
            .context("reserve Native component fork name before cloning")?;
        owned_name.push_str(name);
        let mut copied = Vec::new();
        copied
            .try_reserve_exact(states.len())
            .context("reserve Native component fork state entries before cloning")?;
        for state in states {
            copied.push(state.try_clone().with_context(|| format!(
                "clone funded semantic kernel state of Native workflow component '{name}' for fork"
            ))?);
        }
        entries.push((owned_name, copied));
    }
    ComponentExecutionState::funded(metadata, entries)
}

impl NativeComponentSet {
    pub(crate) fn capture_fork_snapshot(
        &mut self,
        owner: &str,
    ) -> anyhow::Result<Option<NativeComponentSnapshot>> {
        let snapshot = self.capture_complete_snapshot(owner)?;
        Ok(snapshot.0.has_semantic_state().then_some(snapshot))
    }

    pub(super) fn capture_complete_snapshot(
        &mut self,
        owner: &str,
    ) -> anyhow::Result<NativeComponentSnapshot> {
        let scope = self.semantic_payload_scope()?.clone();
        let Self {
            components,
            semantic_owners,
            ..
        } = self;
        anyhow::ensure!(
            !semantic_owners.in_turn,
            "cannot fork Native workflow component state during an active turn; wait for commit or abort"
        );
        anyhow::ensure!(
            semantic_owners.poisoned.is_none(),
            "cannot fork Native workflow component state after failed rollback; reload this worker"
        );
        let state = if semantic_owners.active.as_deref() == Some(owner) {
            ComponentExecutionState::capture(components, &scope)?
        } else if let Some(saved) = semantic_owners.dormant.get(owner) {
            saved.validate(components)?;
            copy_state(saved, components, &scope)?
        } else {
            ComponentExecutionState::initial(components, &scope)?
        };
        Ok(NativeComponentSnapshot(state))
    }

    /// All fallible work precedes authored-map publication. This never changes
    /// the active physical owner or installs the destination prematurely.
    pub(crate) fn prepare_fork_snapshot(
        &mut self,
        target: &str,
        snapshot: NativeComponentSnapshot,
    ) -> anyhow::Result<PreparedComponentFork> {
        self.semantic_payload_scope()?;
        anyhow::ensure!(
            !self.semantic_owners.in_turn && self.semantic_owners.poisoned.is_none(),
            "cannot install Native workflow component fork during an active or poisoned turn; finish the turn or reload this worker"
        );
        anyhow::ensure!(
            self.semantic_owners.active.as_deref() != Some(target)
                && !self.semantic_owners.dormant.contains_key(target),
            "Native workflow fork destination '{target}' already owns semantic component state; use a new session"
        );
        snapshot
            .0
            .validate(&mut self.components)
            .context("validate complete Native component fork before publishing any child state")?;
        let mut owner = String::new();
        owner
            .try_reserve_exact(target.len())
            .context("reserve Native component fork destination before child publication")?;
        owner.push_str(target);
        self.semantic_owners
            .dormant
            .try_reserve(1)
            .context("reserve Native component fork table before child publication")?;
        Ok(PreparedComponentFork { owner, snapshot })
    }

    pub(crate) fn publish_fork_snapshot(&mut self, prepared: PreparedComponentFork) {
        // Worker-local construction is serial. Capacity, owner key and all
        // mutable payload copies were admitted before authored maps committed.
        self.semantic_owners
            .dormant
            .insert(prepared.owner, prepared.snapshot.0);
    }
}
