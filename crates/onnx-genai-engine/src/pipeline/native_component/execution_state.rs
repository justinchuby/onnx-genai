//! Executor-local semantic state shared by all Native proposer families.
use super::{NativeComponentSet, state::ComponentExecutionState};
use crate::native_decode::node_state;
use crate::{ProcessorAllocationRole, ProcessorExternalAdmission};
use anyhow::Context;
use std::sync::Arc;

/// Cloning shares immutable payloads and their original funding; it never
/// clones a live kernel or substitutes a token-replay recipe for state.
#[derive(Clone)]
pub(crate) struct NativeGraphExecutionState(Arc<ExecutionBoundary>);

impl std::fmt::Debug for NativeGraphExecutionState {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("NativeGraphExecutionState")
            .field("components", &self.0.state.entries.len())
            .field("descriptor_bytes", &self.0.descriptors.bytes())
            .field("retained_bytes", &self.bytes())
            .finish_non_exhaustive()
    }
}

struct ExecutionBoundary {
    origin: Arc<()>,
    state: ComponentExecutionState,
    // Last: retained descriptor backing drops before its funding is refunded.
    descriptors: ProcessorExternalAdmission,
    portable_funding: Option<Arc<GraphPortableFunding>>,
    portable_identity: Option<[u8; 32]>,
}

fn boundary_wrapper_bytes() -> anyhow::Result<u64> {
    // ComponentExecutionState's own admission covers its inline value and all
    // descriptor backing. This admission covers only the surrounding boundary.
    Ok(u64::try_from(
        std::mem::size_of::<ExecutionBoundary>() - std::mem::size_of::<ComponentExecutionState>(),
    )?)
}

fn retained_descriptor_bytes(state: &ComponentExecutionState) -> anyhow::Result<u64> {
    if state._metadata.is_some() {
        return boundary_wrapper_bytes();
    }
    let mut bytes = state
        .entries
        .capacity()
        .checked_mul(std::mem::size_of::<(
            String,
            Vec<node_state::NativeNodeState>,
        )>())
        .and_then(|bytes| bytes.checked_add(std::mem::size_of::<ExecutionBoundary>()))
        .context("Native graph snapshot retained descriptor size overflow")?;
    for (name, nodes) in &state.entries {
        bytes = bytes
            .checked_add(name.capacity())
            .and_then(|bytes| {
                nodes
                    .capacity()
                    .checked_mul(std::mem::size_of::<node_state::NativeNodeState>())
                    .and_then(|node_bytes| bytes.checked_add(node_bytes))
            })
            .context("Native graph snapshot retained component descriptor size overflow")?;
        for node in nodes {
            bytes = bytes
                .checked_add(usize::try_from(node.descriptor_bytes()?)?)
                .context("Native graph snapshot retained codec identity size overflow")?;
        }
    }
    Ok(u64::try_from(bytes)?)
}

impl NativeGraphExecutionState {
    #[cfg(test)]
    pub(crate) fn semantic_contents(&self) -> anyhow::Result<Vec<(String, Vec<u8>)>> {
        let mut contents = Vec::new();
        for (component, nodes) in &self.0.state.entries {
            for node in nodes {
                contents.push((
                    format!(
                        "{}:{}",
                        component,
                        serde_json::to_string(&node.layout()).context(
                            "serialize Native graph semantic inventory for its exact byte oracle"
                        )?
                    ),
                    node.payload().to_vec(),
                ));
            }
        }
        Ok(contents)
    }

    pub(crate) fn shares_execution_boundary(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }

    pub(crate) fn bytes(&self) -> anyhow::Result<u64> {
        self.0.state.entries.iter().try_fold(
            self.0
                .descriptors
                .bytes()
                .checked_add(
                    self.0
                        .state
                        ._metadata
                        .as_ref()
                        .map_or(0, |funding| funding.bytes()),
                )
                .context("Native graph descriptor funding size overflow")?,
            |bytes, (_, nodes)| {
                nodes.iter().try_fold(bytes, |bytes, node| {
                    bytes
                        .checked_add(u64::try_from(node.payload_len())?)
                        .context("Native graph snapshot semantic payload size overflow")
                })
            },
        )
    }
}

impl NativeComponentSet {
    /// Presence, not byte length: a zero-byte codec is still a participant.
    /// This read does not require or bind a snapshot allocation scope.
    pub(crate) fn has_semantic_execution_state(&mut self) -> anyhow::Result<bool> {
        let mut present = false;
        for (name, component) in &mut self.components {
            present |=
                node_state::has_execution_state(&mut component.session).with_context(|| {
                    format!(
                        "inventory semantic execution participants of Native component '{name}'"
                    )
                })?;
        }
        Ok(present)
    }

    pub(super) fn require_execution_boundary(&self) -> anyhow::Result<()> {
        self.semantic_payload_scope()?;
        // Semantic undo is not a substitute for failed working-storage
        // cleanup. Refuse before any node/CPU write while a ticket still owns
        // the original arena, including permanent cleanup poison.
        for (name, component) in &self.components {
            component.session.ensure_original_host_arena().with_context(|| format!(
                "Native graph component '{name}' cannot capture, validate or restore semantic state until its original Host arena is restored; complete private cleanup or reload the invalid generation"
            ))?;
        }
        anyhow::ensure!(
            !self.semantic_owners.in_turn,
            "cannot access a standalone Native graph boundary during a workflow component turn; finish commit or abort first"
        );
        anyhow::ensure!(
            self.semantic_owners.poisoned.is_none(),
            "Native graph state is poisoned after a failed rollback; reload this executor before capturing or restoring state"
        );
        Ok(())
    }

    fn own_execution_boundary(
        &self,
        mut descriptors: ProcessorExternalAdmission,
        state: ComponentExecutionState,
    ) -> anyhow::Result<NativeGraphExecutionState> {
        let bytes = retained_descriptor_bytes(&state)?;
        anyhow::ensure!(
            bytes <= descriptors.bytes(),
            "Native graph state descriptor capacity {bytes} exceeds its admitted {} bytes; retry with exact-capacity snapshot storage",
            descriptors.bytes()
        );
        descriptors.shrink_to(bytes);
        Ok(NativeGraphExecutionState(Arc::new(ExecutionBoundary {
            origin: Arc::clone(&self.execution_state_origin),
            state,
            descriptors,
            portable_funding: None,
            portable_identity: self.portable_identity,
        })))
    }

    /// Capture the actual kernels without changing the active/dormant owner.
    pub(crate) fn capture_execution_state(&mut self) -> anyhow::Result<NativeGraphExecutionState> {
        self.require_execution_boundary()?;
        let scope = self.semantic_payload_scope()?.clone();
        let descriptors = scope
            .reserve_external(
                boundary_wrapper_bytes()?,
                ProcessorAllocationRole::SemanticState,
            )
            .context(
                "admit Native graph snapshot boundary before capture; release Host headroom",
            )?;
        let state = ComponentExecutionState::capture(&mut self.components, &scope)?;
        self.own_execution_boundary(descriptors, state)
    }

    /// Factory-declared initial states, never a reset of the live executor.
    pub(crate) fn initial_execution_state(&self) -> anyhow::Result<NativeGraphExecutionState> {
        self.require_execution_boundary()?;
        let scope = self.semantic_payload_scope()?;
        let descriptors = scope
            .reserve_external(
                boundary_wrapper_bytes()?,
                ProcessorAllocationRole::SemanticState,
            )
            .context("admit initial Native graph snapshot boundary; release Host headroom")?;
        let state = ComponentExecutionState::initial(&self.components, scope)?;
        self.own_execution_boundary(descriptors, state)
    }

    pub(crate) fn validate_execution_state(
        &mut self,
        saved: &NativeGraphExecutionState,
    ) -> anyhow::Result<()> {
        self.require_execution_boundary()?;
        anyhow::ensure!(
            Arc::ptr_eq(&self.execution_state_origin, &saved.0.origin),
            "Native graph state belongs to another loaded executor/provider instance; restore it only through the original admitted graph set"
        );
        saved
            .0
            .state
            .validate(&mut self.components)
            .context("validate the complete Native graph state before any restore write")
    }

    /// Codec failures require the caller's complete turn undo, or poisoning.
    pub(crate) fn restore_execution_state(
        &mut self,
        saved: &NativeGraphExecutionState,
    ) -> anyhow::Result<()> {
        self.validate_execution_state(saved)?;
        saved.0.state.restore(&mut self.components).context(
            "restore the complete Native graph boundary; restore the outer turn undo on failure",
        )
    }
}

// The complete outer frame owns identity/header/logical history/checksum/EOF.
// These types encode only the raw complete MTP graph semantic payload.
use super::{NativeProposerGraph, portable::ComponentStateLayout};
use crate::native_decode::NativeStateFileLimits;
use onnx_runtime_memory_governor::{MemoryGovernor, MemoryLease};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};

pub(super) struct GraphPortableFunding {
    _generated_layout: Option<MemoryLease>,
    _validated_metadata: MemoryLease,
    _raw_metadata: Arc<MemoryLease>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct NativeGraphPortableLayout {
    identity: [u8; 32],
    components: Vec<ComponentStateLayout>,
    #[serde(skip)]
    descriptor_lease: Option<MemoryLease>,
}
pub(crate) struct ValidatedNativeGraphPortableLayout<'a> {
    owner: &'a NativeProposerGraph,
    layout: NativeGraphPortableLayout,
    // Retained until the validated layout backing has been dropped.
    metadata: MemoryLease,
}
fn graph_reserve(memory: &dyn MemoryGovernor, bytes: u64) -> anyhow::Result<MemoryLease> {
    memory
        .reserve(
            onnx_runtime_memory_api::Tier::Host,
            bytes,
            crate::engine::Holder::NativeSessionSnapshot.role(),
            crate::engine::Holder::NativeSessionSnapshot.id(),
        )
        .context(
            "admit Native proposer graph portable layout before allocating metadata; release Host headroom",
        )
}
impl NativeGraphPortableLayout {
    pub(crate) fn payload_bytes(&self) -> anyhow::Result<u64> {
        self.components
            .iter()
            .flat_map(|entry| &entry.nodes)
            .try_fold(0u64, |n, node| {
                n.checked_add(node.bytes)
                    .context("Native proposer graph payload length overflows; restore a smaller intact frame")
            })
    }
}
impl NativeGraphExecutionState {
    pub(super) fn portable_funding(&self) -> Option<Arc<GraphPortableFunding>> {
        self.0.portable_funding.clone()
    }
    pub(super) fn retain_portable_funding(
        &mut self,
        funding: Option<Arc<GraphPortableFunding>>,
    ) -> anyhow::Result<()> {
        Arc::get_mut(&mut self.0).context("Native proposer graph captured boundary was shared before imported funding transfer; capture a fresh boundary")?.portable_funding = funding;
        Ok(())
    }
    pub(crate) fn portable_layout(
        &self,
        head: &NativeProposerGraph,
        limits: NativeStateFileLimits,
        memory: &dyn MemoryGovernor,
    ) -> anyhow::Result<NativeGraphPortableLayout> {
        limits.validate()?;
        let identity = head.portable_identity.context("Native proposer graph portable state is disabled; reload the owning Engine with native_state_files=Required before exporting")?;
        let mut physical = head.locked_components()?;
        physical.validate_execution_state(self)?;
        physical.require_portable_provider()?;
        let bound = physical.portable_metadata_bound()?;
        anyhow::ensure!(
            bound <= limits.max_manifest_bytes,
            "Native proposer graph layout metadata bound {bound} exceeds max_manifest_bytes {}; raise the explicit bound",
            limits.max_manifest_bytes
        );
        let lease = graph_reserve(
            memory,
            bound
                .checked_mul(2)
                .context("Native proposer graph generated metadata bound overflows")?,
        )?;
        let components = self
            .0
            .state
            .entries
            .iter()
            .map(|(name, nodes)| ComponentStateLayout {
                name: name.clone(),
                nodes: nodes
                    .iter()
                    .map(node_state::NativeNodeState::layout)
                    .collect(),
            })
            .collect();
        let layout = NativeGraphPortableLayout {
            identity,
            components,
            descriptor_lease: Some(lease),
        };
        anyhow::ensure!(
            layout.payload_bytes()? <= limits.max_bytes,
            "Native proposer graph payload exceeds max_bytes {}; increase the bound or use a smaller state",
            limits.max_bytes
        );
        Ok(layout)
    }
    pub(crate) fn write_portable_payload(
        &self,
        layout: &NativeGraphPortableLayout,
        writer: &mut impl Write,
    ) -> anyhow::Result<u64> {
        anyhow::ensure!(
            self.0.portable_identity == Some(layout.identity),
            "Native proposer graph writer identity differs from captured graph artifacts; regenerate its complete layout"
        );
        anyhow::ensure!(
            layout.descriptor_lease.is_some(),
            "Native proposer graph writer requires its admitted generated layout; regenerate it from this captured boundary"
        );
        anyhow::ensure!(
            self.0.state.entries.len() == layout.components.len(),
            "Native proposer graph layout component count differs from captured backing; regenerate the complete layout"
        );
        // Check every identity/size before the first payload write.
        for ((name, nodes), entry) in self.0.state.entries.iter().zip(&layout.components) {
            anyhow::ensure!(
                name == &entry.name && nodes.len() == entry.nodes.len(),
                "Native proposer graph component '{name}' differs from its portable layout; regenerate the complete layout"
            );
            for (node, spec) in nodes.iter().zip(&entry.nodes) {
                let actual = node.layout();
                let same = actual.node == spec.node
                    && actual.schema == spec.schema
                    && actual.bytes == spec.bytes
                    && actual.graphs.len() == spec.graphs.len()
                    && actual.graphs.iter().zip(&spec.graphs).all(|(a, b)| {
                        a.owner == b.owner && a.attribute == b.attribute && a.index == b.index
                    });
                anyhow::ensure!(
                    same,
                    "Native proposer graph node layout differs from its captured path/schema/bytes; regenerate the complete layout"
                );
            }
        }
        for (name, nodes) in &self.0.state.entries {
            for node in nodes {
                writer.write_all(node.payload()).with_context(|| format!("write Native proposer graph component '{name}' payload; discard partial staged output and retry"))?;
            }
        }
        layout.payload_bytes()
    }
}
impl NativeProposerGraph {
    pub(crate) fn validate_portable_layout(
        &self,
        layout: NativeGraphPortableLayout,
        limits: NativeStateFileLimits,
        memory: &dyn MemoryGovernor,
    ) -> anyhow::Result<ValidatedNativeGraphPortableLayout<'_>> {
        limits.validate()?;
        anyhow::ensure!(
            Some(layout.identity) == self.portable_identity,
            "Native proposer graph artifact identity differs from the loaded head graph/weights; load its original proposer package with native_state_files=Required"
        );
        anyhow::ensure!(
            layout.payload_bytes()? <= limits.max_bytes,
            "Native proposer graph payload exceeds max_bytes {}; restore a smaller complete frame",
            limits.max_bytes
        );
        let physical = self.locked_components()?;
        physical.require_execution_boundary()?;
        physical.require_portable_provider()?;
        let bound = physical.portable_metadata_bound()?;
        anyhow::ensure!(
            bound <= limits.max_manifest_bytes,
            "Native proposer graph canonical metadata exceeds max_manifest_bytes {}; raise the explicit bound",
            limits.max_manifest_bytes
        );
        let metadata = graph_reserve(
            memory,
            bound
                .checked_mul(2)
                .context("Native proposer graph validation metadata bound overflows")?,
        )?;
        // Includes lexical inventories of branches which have never executed.
        physical.validate_portable_layout(&layout.components)?;
        Ok(ValidatedNativeGraphPortableLayout {
            owner: self,
            layout,
            metadata,
        })
    }
    pub(crate) fn read_portable_payload(
        &self,
        validated: ValidatedNativeGraphPortableLayout<'_>,
        reader: &mut impl Read,
        _memory: &dyn MemoryGovernor,
        raw_metadata: Arc<MemoryLease>,
        publication: crate::native_file_publication::NativeFileReadLease,
    ) -> anyhow::Result<NativeGraphExecutionState> {
        anyhow::ensure!(
            std::ptr::eq(self, validated.owner),
            "Native proposer graph payload proof belongs to another loaded head; validate its complete layout against this proposer before reading"
        );
        // Bind funding first so later layout/proof backing drops before it on
        // every early error path, as well as after successful state handoff.
        let metadata = validated.metadata;
        let layout = validated.layout;
        let mut physical = self.locked_components()?;
        physical.require_execution_boundary()?;
        // A sealed proof is consumed, and current complete inventory is checked
        // again before allocating or consuming a single payload byte.
        anyhow::ensure!(
            Some(layout.identity) == self.portable_identity,
            "Native proposer graph payload identity changed after validation; reload its original package"
        );
        let nodes = physical.validate_portable_layout(&layout.components)?;
        let scope = physical.semantic_payload_scope()?.clone();
        publication.verify_scope(&scope)?;
        let descriptor_bound = physical
            .portable_metadata_bound()?
            .checked_mul(2)
            .context("Native proposer graph decoded descriptor bound overflows")?;
        let descriptors = scope.reserve_external(descriptor_bound, ProcessorAllocationRole::SemanticState)
            .context("admit complete Native proposer graph decoded descriptors before reading payloads; release Host headroom")?;
        let mut entries = Vec::new();
        entries.try_reserve_exact(layout.components.len()).context(
            "reserve Native proposer graph decoded component inventory before payload reads",
        )?;
        for (component, validated_nodes) in layout.components.into_iter().zip(nodes) {
            let mut states = Vec::new();
            states.try_reserve_exact(validated_nodes.len()).context(
                "reserve Native proposer graph decoded node inventory before payload reads",
            )?;
            for node in validated_nodes {
                states.push(node_state::NativeNodeState::read_portable(node, reader, &scope, Some(publication.clone()))
                    .with_context(|| format!("read complete Native proposer graph semantic payload of component '{}'; restore an intact frame", component.name))?);
            }
            entries.push((component.name, states));
        }
        let state = ComponentExecutionState {
            entries,
            _metadata: None,
        };
        state
            .validate(&mut physical.components.components)
            .context(
                "validate all imported Native proposer graph payload semantics before outer frame publication",
            )?;
        let mut saved = physical.own_execution_boundary(descriptors, state)?;
        saved.retain_portable_funding(Some(Arc::new(GraphPortableFunding {
            _generated_layout: layout.descriptor_lease,
            _validated_metadata: metadata,
            _raw_metadata: raw_metadata,
        })))?;
        Ok(saved)
    }
}

// Validated graph proofs cannot outlive the actual locked Eagle graph owner.
// Drop the validation grant with the borrowed proof, keep only its sealed layout,
// then perform complete validation again under the read operation's physical lock.
impl ValidatedNativeGraphPortableLayout<'_> {
    pub(crate) fn into_layout(self) -> NativeGraphPortableLayout {
        self.layout
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ProcessorAllocationScope;
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryLimits, ProcessMemoryManager,
    };
    use std::collections::BTreeMap;
    use std::path::Path;

    fn graph(root: &Path) -> anyhow::Result<std::path::PathBuf> {
        let path = root.join("independent.onnx.textproto");
        std::fs::write(
            &path,
            r#"
ir_version: 9
opset_import { domain: "" version: 19 }
graph {
 name: "independent_component"
 node { name: "declared_random" op_type: "RandomUniform" output: "draw"
  attribute { name: "seed" type: FLOAT f: 7 }
  attribute { name: "shape" type: INTS ints: 2 }
 }
 output { name: "draw" type { tensor_type { elem_type: 1 shape { dim { dim_value: 2 } } } } }
}
"#,
        )?;
        Ok(path)
    }
    fn load(path: &Path, scope: ProcessorAllocationScope) -> anyhow::Result<NativeComponentSet> {
        let mut set = NativeComponentSet::load(
            crate::pipeline::native_component::NativeComponentSources::Files {
                models: &BTreeMap::from([
                    ("first".into(), path.to_owned()),
                    ("second".into(), path.to_owned()),
                ]),
                weights: &crate::keyed_weights::GraphWeightFiles::default(),
            },
            &crate::native_decode::NativeDecodeDevice::Cpu,
            onnx_runtime_ep_cpu::CpuMemoryResources::default(),
            None,
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )?;
        set.bind_semantic_payload_scope(scope)?;
        Ok(set)
    }
    fn draw(set: &mut NativeComponentSet) -> anyhow::Result<Vec<Vec<f32>>> {
        ["first", "second"]
            .into_iter()
            .map(|name| {
                let outputs = set.run_component(
                    name,
                    &[],
                    &BTreeMap::new(),
                    &BTreeMap::new(),
                    None,
                    crate::pipeline::native_component::NativeHostInvocationStorage::CompletedReusable,
                )?;
                outputs
                    .into_iter()
                    .find(|(name, _)| name == "draw")
                    .context("tiny graph omitted draw output")?
                    .1
                    .to_vec_f32_lossy()
                    .map_err(anyhow::Error::from)
            })
            .collect()
    }

    #[test]
    fn native_graph_boundary_refuses_active_managed_host_arena_before_capture_or_restore()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = graph(root.path())?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1024 * 1024,
            0,
        )));
        let manager = ProcessMemoryManager::new()?;
        let resources = onnx_runtime_ep_cpu::CpuMemoryResources::default().with_buffer_memory(
            onnx_runtime_ep_cpu::CpuBufferMemory::governed(&manager, books.clone())?,
        )?;
        let scope = ProcessorAllocationScope::external_host(books.clone(), &manager)?;
        let mut set = NativeComponentSet::load(
            crate::pipeline::native_component::NativeComponentSources::Files {
                models: &BTreeMap::from([("first".into(), path)]),
                weights: &crate::keyed_weights::GraphWeightFiles::default(),
            },
            &crate::native_decode::NativeDecodeDevice::Cpu,
            resources.clone(),
            None,
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )?;
        set.bind_semantic_payload_scope(scope)?;
        let saved = set.capture_execution_state()?;
        let original = saved.semantic_contents()?;
        let funding = set.components["first"]
            .private_host_funding
            .clone()
            .context("actual managed Host funding")?;
        let ticket = set
            .components
            .get_mut("first")
            .context("actual component")?
            .session
            .begin_temporary_host_arena(&funding, 1)?;
        drop(
            set.components
                .get_mut("first")
                .context("actual component")?
                .session
                .run_in_temporary_host_arena(&ticket, &[])?,
        );
        let active_charge = (books.used(Tier::Host), manager.process_used(Tier::Host));
        let error = set
            .capture_execution_state()
            .err()
            .context("capture must reject the actual active private arena")?;
        assert!(
            format!("{error:#}").contains("original Host arena"),
            "{error:#}"
        );
        let error = set.validate_execution_state(&saved).unwrap_err();
        assert!(
            format!("{error:#}").contains("original Host arena"),
            "{error:#}"
        );
        let error = set.restore_execution_state(&saved).unwrap_err();
        assert!(
            format!("{error:#}").contains("original Host arena"),
            "{error:#}"
        );
        assert_eq!(
            (books.used(Tier::Host), manager.process_used(Tier::Host)),
            active_charge,
            "refused semantic operations cannot create descriptors or refund the owning frame"
        );
        set.components
            .get_mut("first")
            .context("actual component")?
            .session
            .finish_temporary_host_arena(ticket)?;
        let advanced = set.capture_execution_state()?;
        assert_ne!(
            advanced.semantic_contents()?,
            original,
            "the real private run advanced RNG and refused restoration did not write the old state"
        );
        set.validate_execution_state(&saved)?;
        set.restore_execution_state(&saved)?;
        let restored = set.capture_execution_state()?;
        assert_eq!(restored.semantic_contents()?, original);
        drop((restored, advanced, saved, set, funding, resources));
        assert_eq!(books.used(Tier::Host), 0);
        assert_eq!(manager.process_used(Tier::Host), 0);
        Ok(())
    }

    #[test]
    fn graph_boundary_restores_actual_rng_and_initial_capture_does_not_reset_live_owner()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = graph(root.path())?;
        let scope = ProcessorAllocationScope::standalone(1024 * 1024);
        let mut set = load(&path, scope.clone())?;
        assert!(set.has_semantic_execution_state()?);
        set.semantic_owners.active = Some("physical-owner".into());
        let first = draw(&mut set)?;
        let saved = set.capture_execution_state()?;
        let runs = set.run_count;
        let initial = set.initial_execution_state()?;
        assert_eq!(set.run_count, runs, "capture is not a forward or replay");
        assert_eq!(
            set.semantic_owners.active.as_deref(),
            Some("physical-owner")
        );
        assert!(set.semantic_owners.dormant.is_empty());
        let second = draw(&mut set)?;
        assert_ne!(first, second, "fixture must observe real RNG progression");
        set.restore_execution_state(&saved)?;
        assert_eq!(draw(&mut set)?, second);
        set.restore_execution_state(&initial)?;
        assert_eq!(draw(&mut set)?, first);
        let mut foreign = load(&path, scope)?;
        let error = foreign.restore_execution_state(&saved).unwrap_err();
        assert!(format!("{error:#}").contains("another loaded executor/provider instance"));
        assert_eq!(
            draw(&mut foreign)?,
            first,
            "foreign rejection writes no kernel state"
        );
        Ok(())
    }

    #[test]
    fn graph_boundary_validates_the_last_component_before_any_restore_write() -> anyhow::Result<()>
    {
        let root = tempfile::tempdir()?;
        let path = graph(root.path())?;
        let mut set = load(&path, ProcessorAllocationScope::standalone(1024 * 1024))?;
        draw(&mut set)?;
        let mut invalid = set.capture_execution_state()?;
        let boundary = Arc::get_mut(&mut invalid.0).context("unique malformed test boundary")?;
        // Same capacity and funding: corrupt identity, not allocation ownership.
        boundary
            .state
            .entries
            .last_mut()
            .context("last component")?
            .0
            .replace_range(0..1, "x");
        draw(&mut set)?;
        let control = set.capture_execution_state()?;
        let expected = draw(&mut set)?;
        set.restore_execution_state(&control)?;
        let error = set.restore_execution_state(&invalid).unwrap_err();
        assert!(format!("{error:#}").contains("differs from expected"));
        assert_eq!(
            draw(&mut set)?,
            expected,
            "an invalid later component must not rewind the first one"
        );
        Ok(())
    }

    #[test]
    fn graph_boundary_keeps_its_real_host_process_funding_and_refunds_after_last_clone()
    -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = graph(root.path())?;
        let manager = ProcessMemoryManager::with_limits(ProcessMemoryLimits {
            host_bytes: 1024 * 1024,
            ..ProcessMemoryLimits::UNLIMITED
        })?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            1024 * 1024,
            0,
        )));
        let scope = ProcessorAllocationScope::external_host(books.clone(), &manager)?;
        let mut set = load(&path, scope.clone())?;
        draw(&mut set)?;
        let state = set.capture_execution_state()?;
        let used = manager.process_used(Tier::Host);
        assert!(used > 0);
        assert_eq!(used, books.used(Tier::Host));
        assert_eq!(state.bytes()?, used);
        let shared = state.clone();
        assert_eq!(
            manager.process_used(Tier::Host),
            used,
            "clone shares existing grants"
        );
        let expected = draw(&mut set)?;
        set.restore_execution_state(&state)?;
        manager.set_process_limit(Tier::Host, used)?;
        let error = set.capture_execution_state().unwrap_err();
        assert!(format!("{error:#}").contains(
            "admit Native graph snapshot boundary before capture; release Host headroom"
        ));
        assert_eq!(manager.process_used(Tier::Host), used);
        manager.set_process_limit(Tier::Host, 1024 * 1024)?;
        assert_eq!(
            draw(&mut set)?,
            expected,
            "pressure refusal changes no RNG continuation"
        );
        drop(state);
        drop(set);
        drop(scope);
        assert_eq!(
            manager.process_used(Tier::Host),
            used,
            "snapshot outlives its executor and caller scope"
        );
        drop(shared);
        assert_eq!(manager.process_used(Tier::Host), 0);
        assert_eq!(books.used(Tier::Host), 0);
        Ok(())
    }
    #[test]
    fn mtp_portable_complete_rng_restart_retains_funding_after_capsule_drop() -> anyhow::Result<()>
    {
        let root = tempfile::tempdir()?;
        let path = graph(root.path())?;
        let scope = ProcessorAllocationScope::standalone(16 * 1024 * 1024);
        let head = |scope: ProcessorAllocationScope| -> anyhow::Result<Arc<NativeProposerGraph>> {
            let head = NativeProposerGraph::load(crate::pipeline::NativeProposerGraphLoad {
                onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits::default(),
                component_name: "mtp_head",
                path: &path,
                package_root: root.path(),
                graph_weights: &crate::keyed_weights::GraphWeightFiles::default(),
                device: &crate::native_decode::NativeDecodeDevice::Cpu,
                resources: onnx_runtime_ep_cpu::CpuMemoryResources::default(),
                mapping_admission: None,
                portable_files: true,
            })?;
            head.bind_semantic_payload_scope(scope)?;
            Ok(head)
        };
        let source = head(scope.clone())?;
        // Use the actual admitted component session, not a dummy byte payload.
        let forward = |head: &NativeProposerGraph| -> anyhow::Result<Vec<f32>> {
            let mut physical = head.locked_components()?;
            physical.at_declared_initial = false;
            let outputs = physical.run_component(
                "mtp_head",
                &[],
                &BTreeMap::new(),
                &BTreeMap::new(),
                None,
                crate::pipeline::native_component::NativeHostInvocationStorage::CompletedReusable,
            )?;
            outputs
                .into_iter()
                .find(|(name, _)| name == "draw")
                .context("fixture draw")?
                .1
                .to_vec_f32_lossy()
                .map_err(anyhow::Error::from)
        };
        forward(&source)?;
        let saved = source.capture_execution_state()?;
        let limits = NativeStateFileLimits::default();
        let layout = saved.portable_layout(&source, limits, scope.memory_governor())?;
        let json = serde_json::to_vec(&layout)?;
        let mut bytes = Vec::new();
        assert_eq!(
            saved.write_portable_payload(&layout, &mut bytes)?,
            bytes.len() as u64
        );
        let expected = forward(&source)?;
        let destination = head(scope.clone())?;
        let layout = serde_json::from_slice(&json)?;
        let proof =
            destination.validate_portable_layout(layout, limits, scope.memory_governor())?;
        let publication = crate::native_file_publication::NativeFilePublication::new(&scope);
        let imported = destination.read_portable_payload(
            proof,
            &mut bytes.as_slice(),
            scope.memory_governor(),
            Arc::new(graph_reserve(
                scope.memory_governor(),
                json.len() as u64 * 16,
            )?),
            publication.read_lease(),
        )?;
        publication.commit();
        destination.restore_execution_state(&imported)?;
        drop(imported);
        assert!(destination.locked_components()?.portable_funding.is_some());
        let retained = destination.capture_execution_state()?;
        assert!(retained.portable_funding().is_some());
        assert_eq!(forward(&destination)?, expected);
        destination.restore_execution_state(&retained)?;
        assert_eq!(forward(&destination)?, expected);
        Ok(())
    }

    #[test]
    fn mtp_portable_foreign_proof_and_last_schema_refuse_before_payload() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = graph(root.path())?;
        let scope = ProcessorAllocationScope::standalone(16 * 1024 * 1024);
        let load_head = || -> anyhow::Result<Arc<NativeProposerGraph>> {
            let head = NativeProposerGraph::load(crate::pipeline::NativeProposerGraphLoad {
                onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits::default(),
                component_name: "mtp_head",
                path: &path,
                package_root: root.path(),
                graph_weights: &crate::keyed_weights::GraphWeightFiles::default(),
                device: &crate::native_decode::NativeDecodeDevice::Cpu,
                resources: onnx_runtime_ep_cpu::CpuMemoryResources::default(),
                mapping_admission: None,
                portable_files: true,
            })?;
            head.bind_semantic_payload_scope(scope.clone())?;
            Ok(head)
        };
        let source = load_head()?;
        let foreign = load_head()?;
        let limits = NativeStateFileLimits::default();
        let saved = source.capture_execution_state()?;
        let layout = saved.portable_layout(&source, limits, scope.memory_governor())?;
        let json = serde_json::to_vec(&layout)?;
        let proof = source.validate_portable_layout(
            serde_json::from_slice(&json)?,
            limits,
            scope.memory_governor(),
        )?;
        struct NoRead;
        impl Read for NoRead {
            fn read(&mut self, _: &mut [u8]) -> std::io::Result<usize> {
                panic!("invalid proof consumed payload")
            }
        }
        let publication = crate::native_file_publication::NativeFilePublication::new(&scope);
        let error = foreign
            .read_portable_payload(
                proof,
                &mut NoRead,
                scope.memory_governor(),
                Arc::new(graph_reserve(scope.memory_governor(), 1)?),
                publication.read_lease(),
            )
            .unwrap_err();
        assert!(format!("{error:#}").contains("another loaded head"));
        let mut malformed: NativeGraphPortableLayout = serde_json::from_slice(&json)?;
        malformed
            .components
            .last_mut()
            .context("component")?
            .nodes
            .last_mut()
            .context("node")?
            .schema
            .push_str("foreign");
        let error =
            match foreign.validate_portable_layout(malformed, limits, scope.memory_governor()) {
                Ok(_) => anyhow::bail!("foreign schema was accepted"),
                Err(error) => error,
            };
        assert!(format!("{error:#}").contains("lexical path or codec schema"));
        Ok(())
    }
    #[test]
    fn mtp_portable_disabled_load_does_not_issue_an_export_identity() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        let path = graph(root.path())?;
        let scope = ProcessorAllocationScope::standalone(16 * 1024 * 1024);
        let head = NativeProposerGraph::load(crate::pipeline::NativeProposerGraphLoad {
            onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits::default(),
            component_name: "mtp_head",
            path: &path,
            package_root: root.path(),
            graph_weights: &crate::keyed_weights::GraphWeightFiles::default(),
            device: &crate::native_decode::NativeDecodeDevice::Cpu,
            resources: onnx_runtime_ep_cpu::CpuMemoryResources::default(),
            mapping_admission: None,
            portable_files: false,
        })?;
        head.bind_semantic_payload_scope(scope.clone())?;
        assert!(head.portable_identity.is_none());
        let state = head.capture_execution_state()?;
        let error = match state.portable_layout(
            &head,
            NativeStateFileLimits::default(),
            scope.memory_governor(),
        ) {
            Ok(_) => anyhow::bail!("disabled head unexpectedly issued a portable layout"),
            Err(error) => error,
        };
        assert!(format!("{error:#}").contains("native_state_files=Required"));
        Ok(())
    }
}
