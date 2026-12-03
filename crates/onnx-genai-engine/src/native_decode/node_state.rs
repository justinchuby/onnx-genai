//! Governed semantic kernel payloads for the complete Native snapshot path.
use super::*;
use onnx_runtime_session::NodeExecutionStatePath;
use onnx_runtime_session::SessionError;
use serde::{Deserialize, Serialize};
use std::io::Read;

/// Shared wire layout for both decoder and workflow component capsules. The
/// lexical graph path is structural; sibling bodies may reuse a leaf NodeId.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct NativeNodeStateLayout {
    pub(crate) graphs: Vec<NativeNodeGraphStep>,
    pub(crate) node: u32,
    pub(crate) schema: String,
    pub(crate) bytes: u64,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct NativeNodeGraphStep {
    pub(crate) owner: u32,
    pub(crate) attribute: String,
    pub(crate) index: Option<usize>,
}

impl NativeNodeStateLayout {
    pub(crate) fn matches(&self, path: &NodeExecutionStatePath, schema: &str) -> bool {
        self.node == path.node.0
            && self.schema == schema
            && self.graphs.len() == path.graphs.len()
            && self
                .graphs
                .iter()
                .zip(path.graphs.iter())
                .all(|(file, loaded)| {
                    file.owner == loaded.owner.0
                        && file.attribute == loaded.attribute.name
                        && file.index == loaded.attribute.index
                })
    }
}

/// A wire participant proven to match the loaded registry. Its lexical path
/// shares the model's canonical immutable Arc instead of importing an
/// independently allocated path into a retained graph capsule.
pub(crate) struct ValidatedNodeLayout {
    path: NodeExecutionStatePath,
    schema: String,
    bytes: u64,
}
impl ValidatedNodeLayout {
    pub(crate) fn new(
        layout: &NativeNodeStateLayout,
        path: &NodeExecutionStatePath,
        schema: &str,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            layout.matches(path, schema),
            "Native semantic file participant {path} differs from the loaded lexical path or codec schema; restore its original complete model package"
        );
        let mut canonical_schema = String::new();
        canonical_schema.try_reserve_exact(schema.len()).context(
            "reserve the loaded semantic codec identity before payload reads; release Host headroom",
        )?;
        canonical_schema.push_str(schema);
        Ok(Self {
            path: path.clone(),
            schema: canonical_schema,
            bytes: layout.bytes,
        })
    }
}

pub(crate) struct NativeNodeState {
    pub(super) path: NodeExecutionStatePath,
    pub(super) schema: String,
    pub(super) payload:
        crate::native_file_publication::NativeFilePayload<crate::ProcessorArray<u8>>,
}
impl NativeNodeState {
    pub(crate) fn descriptor_bytes(&self) -> anyhow::Result<u64> {
        Ok(u64::try_from(self.schema.capacity())?)
    }
    pub(crate) fn payload_len(&self) -> usize {
        self.payload.len()
    }
    pub(crate) fn layout(&self) -> NativeNodeStateLayout {
        NativeNodeStateLayout {
            graphs: self
                .path
                .graphs
                .iter()
                .map(|step| NativeNodeGraphStep {
                    owner: step.owner.0,
                    attribute: step.attribute.name.clone(),
                    index: step.attribute.index,
                })
                .collect(),
            node: self.path.node.0,
            schema: self.schema.clone(),
            bytes: self.payload.as_slice().len() as u64,
        }
    }

    /// The caller verifies the complete layout inventory before invoking this
    /// reader, then validates all codec payloads before any live publication.
    pub(crate) fn read_portable(
        layout: ValidatedNodeLayout,
        reader: &mut impl Read,
        scope: &crate::ProcessorAllocationScope,
        publication: Option<crate::native_file_publication::NativeFileReadLease>,
    ) -> anyhow::Result<Self> {
        let length = usize::try_from(layout.bytes).context(
            "Native semantic-state payload exceeds address space; restore a smaller file",
        )?;
        let mut payload = crate::processor_memory::PendingProcessorArray::new(scope.allocate::<u8>(length, crate::ProcessorAllocationRole::SemanticState)
            .context("admit imported Native semantic-state payload against its Host/process owner before reading")?);
        reader
            .read_exact(payload.as_mut_slice())
            .context("read complete Native semantic-state payload; restore an intact file")?;
        Ok(Self {
            path: layout.path,
            schema: layout.schema,
            payload: crate::native_file_publication::NativeFilePayload::new(
                payload.publish(),
                publication,
            ),
        })
    }

    pub(crate) fn payload(&self) -> &[u8] {
        self.payload.as_slice()
    }

    pub(crate) fn try_clone(&self) -> anyhow::Result<Self> {
        let mut schema = String::new();
        schema
            .try_reserve_exact(self.schema.len())
            .context("reserve semantic codec identity before cloning its governed payload")?;
        schema.push_str(&self.schema);
        Ok(Self {
            path: self.path.clone(),
            schema,
            payload: crate::native_file_publication::NativeFilePayload::new(
                self.payload.try_clone()?,
                None,
            ),
        })
    }
}

/// New snapshot allocations only: graph paths share their immutable Arc, while
/// the entry vector and codec-schema strings are copied by capture.
#[derive(Default)]
pub(crate) struct NodeCaptureInventory {
    pub(crate) count: usize,
    schema_bytes: usize,
}
impl NodeCaptureInventory {
    fn add(&mut self, schema: &str) -> onnx_runtime_session::NodeStateVisitResult {
        self.count = self.count.checked_add(1).ok_or_else(|| {
            SessionError::Internal(
                "Native semantic participant count overflow; reduce graph state".into(),
            )
        })?;
        self.schema_bytes = self.schema_bytes.checked_add(schema.len()).ok_or_else(|| {
            SessionError::Internal(
                "Native semantic codec descriptor size overflow; reduce graph state".into(),
            )
        })?;
        Ok(())
    }
    pub(crate) fn descriptor_bytes(&self) -> anyhow::Result<u64> {
        let entries = self
            .count
            .checked_mul(std::mem::size_of::<NativeNodeState>())
            .context("Native semantic descriptor vector size overflow")?;
        Ok(u64::try_from(
            entries
                .checked_add(self.schema_bytes)
                .context("Native semantic descriptor size overflow")?,
        )?)
    }
}
pub(crate) fn capture_inventory(
    session: &mut InferenceSession,
) -> anyhow::Result<NodeCaptureInventory> {
    let mut inventory = NodeCaptureInventory::default();
    session
        .visit_node_execution_states(|_, state| {
            inventory.add(state.portable_schema())?;
            Ok(())
        })
        .context("inventory Native semantic snapshot descriptors before allocation")?;
    Ok(inventory)
}
pub(crate) fn initial_capture_inventory(
    session: &InferenceSession,
) -> anyhow::Result<NodeCaptureInventory> {
    let mut inventory = NodeCaptureInventory::default();
    session
        .visit_initial_node_execution_states(|_, state| {
            inventory.add(state.portable_schema())?;
            Ok(())
        })
        .context(
            "inventory initial Native semantic snapshot descriptors without changing live kernels",
        )?;
    Ok(inventory)
}

pub(crate) fn has_execution_state(session: &mut InferenceSession) -> anyhow::Result<bool> {
    let mut present = false;
    session
        .visit_node_execution_states(|_, _| {
            present = true;
            Ok(())
        })
        .context(
            "inventory complete Native semantic participants before execution-state admission",
        )?;
    Ok(present)
}
fn reserve_entries(count: usize) -> anyhow::Result<Vec<NativeNodeState>> {
    let mut entries = Vec::new();
    entries.try_reserve_exact(count).context(
        "reserve Native semantic snapshot entries before capture; release Host headroom",
    )?;
    anyhow::ensure!(
        entries.capacity() <= count,
        "Native semantic snapshot allocator returned excess entry capacity; use an exact-capacity Host allocator"
    );
    Ok(entries)
}
fn copy_schema(schema: &str) -> Result<String, Box<dyn std::error::Error + Send + Sync>> {
    let mut copied = String::new();
    copied.try_reserve_exact(schema.len()).map_err(|error| SessionError::Internal(format!(
        "cannot reserve Native semantic codec identity: {error}; release Host headroom before capture")))?;
    if copied.capacity() > schema.len() {
        return Err(SessionError::Internal("Native codec identity allocator returned excess capacity; use an exact-capacity Host allocator".into()).into());
    }
    copied.push_str(schema);
    Ok(copied)
}
pub(crate) fn payload_bytes(session: &mut InferenceSession) -> anyhow::Result<u64> {
    let mut bytes = 0_u64;
    session.visit_node_execution_states(|_, state| {
        bytes = bytes.checked_add(state.portable_len() as u64).ok_or_else(||
            SessionError::Internal("Native semantic-state byte count overflow; reduce the graph state footprint".into()))?;
        Ok(())
    }).context("inventory Native semantic kernel state before snapshot admission")?;
    Ok(bytes)
}
pub(crate) fn capture(
    session: &mut InferenceSession,
    scope: &crate::ProcessorAllocationScope,
) -> anyhow::Result<Vec<NativeNodeState>> {
    capture_with_purpose(session, scope, super::NativeSnapshotPurpose::Independent)
}
fn capture_with_purpose(
    session: &mut InferenceSession,
    scope: &crate::ProcessorAllocationScope,
    purpose: super::NativeSnapshotPurpose,
) -> anyhow::Result<Vec<NativeNodeState>> {
    let inventory = capture_inventory(session)?;
    let mut result = reserve_entries(inventory.count)?;
    session
        .visit_node_execution_states(|node, state| {
            let mut payload = scope.allocate::<u8>(
                state.portable_len(),
                crate::ProcessorAllocationRole::SemanticState,
            )?;
            if matches!(purpose, super::NativeSnapshotPurpose::InstallationUndo) {
                // This is a newly allocated private serialized copy, never the
                // old kernel/live owner. Preserve its strong retirement on success too.
                payload.require_backing_release();
            }
            state.write_portable(payload.as_mut_slice())?;
            result.push(NativeNodeState {
                path: node.clone(),
                schema: copy_schema(state.portable_schema())?,
                payload: crate::native_file_publication::NativeFilePayload::new(payload, None),
            });
            Ok(())
        })
        .context("capture admitted Native semantic kernel payloads")?;
    anyhow::ensure!(
        result.len() == inventory.count,
        "Native semantic participant inventory changed during capture; retry against the same frozen graph"
    );
    Ok(result)
}
pub(crate) fn validate(
    session: &mut InferenceSession,
    saved: &[NativeNodeState],
) -> anyhow::Result<()> {
    let mut index = 0;
    session.visit_node_execution_states(|node, state| {
        let entry = saved.get(index).ok_or_else(|| SessionError::Internal(format!(
            "Native snapshot omits semantic state for node {node}; restore a complete snapshot from this graph")))?;
        if entry.path != *node || entry.schema != state.portable_schema() {
            return Err(SessionError::Internal(format!(
                "Native semantic state node {node} schema differs from snapshot node {} ({}); restore the original graph and codec", entry.path, entry.schema)).into());
        }
        state.validate_portable(entry.payload.as_slice())?;
        index += 1;
        Ok(())
    }).context("validate complete Native semantic-state inventory before writes")?;
    anyhow::ensure!(
        index == saved.len(),
        "Native snapshot contains {} unrecognized semantic participants; restore the original graph",
        saved.len() - index
    );
    Ok(())
}
pub(crate) fn restore(
    session: &mut InferenceSession,
    saved: &[NativeNodeState],
) -> anyhow::Result<()> {
    validate(session, saved)?;
    let mut index = 0;
    session.visit_node_execution_states(|_, state| {
        state.restore_portable(saved[index].payload.as_slice())?;
        index += 1;
        Ok(())
    }).context("restore Native semantic kernel state; abort the turn and restore its complete undo boundary on failure")?;
    Ok(())
}

pub(crate) fn initial_payload_bytes(session: &InferenceSession) -> anyhow::Result<u64> {
    let mut bytes = 0_u64;
    session
        .visit_initial_node_execution_states(|_, state| {
            bytes = bytes
                .checked_add(state.portable_len() as u64)
                .ok_or_else(|| {
                    SessionError::Internal(
                        "initial Native node-state size overflows; reduce graph state".into(),
                    )
                })?;
            Ok(())
        })
        .context("inventory declared initial Native semantic state")?;
    Ok(bytes)
}
pub(crate) fn capture_initial(
    session: &InferenceSession,
    scope: &crate::ProcessorAllocationScope,
) -> anyhow::Result<Vec<NativeNodeState>> {
    let inventory = initial_capture_inventory(session)?;
    let mut states = reserve_entries(inventory.count)?;
    session
        .visit_initial_node_execution_states(|node, state| {
            let mut payload = scope.allocate::<u8>(
                state.portable_len(),
                crate::ProcessorAllocationRole::SemanticState,
            )?;
            state.write_portable(payload.as_mut_slice())?;
            states.push(NativeNodeState {
                path: node.clone(),
                schema: copy_schema(state.portable_schema())?,
                payload: crate::native_file_publication::NativeFilePayload::new(payload, None),
            });
            Ok(())
        })
        .context("capture admitted initial Native semantic state without rewinding live kernels")?;
    anyhow::ensure!(
        states.len() == inventory.count,
        "Native initial semantic inventory changed during capture; reload the original graph"
    );
    Ok(states)
}

impl NativeDecodeSession {
    pub(crate) fn bind_semantic_payload_scope(
        &mut self,
        scope: crate::ProcessorAllocationScope,
    ) -> anyhow::Result<()> {
        if let Some(bound) = &self.semantic_payload_scope {
            anyhow::ensure!(
                bound.same_scope(&scope),
                "Native state allocation scope is already bound to another Host/process owner; retain the original authority"
            );
            return Ok(());
        }
        if let Some(cpu) = &mut self.cpu_kv {
            cpu.bind_metadata_scope(&scope)?;
        }
        self.semantic_payload_scope = Some(scope);
        Ok(())
    }
    pub(crate) fn semantic_payload_scope(
        &self,
    ) -> anyhow::Result<&crate::ProcessorAllocationScope> {
        self.semantic_payload_scope.as_ref().context("Native semantic snapshots require an explicit Host/process allocation scope; bind the owning Engine governor before capturing or importing state")
    }
    /// Inventory participant identity, not payload size: a declared zero-byte
    /// codec must not be mistaken for an ordinary replay-only graph.
    pub(crate) fn has_semantic_node_state(&mut self) -> anyhow::Result<bool> {
        has_execution_state(&mut self.session)
    }

    pub(crate) fn node_state_payload_bytes(&mut self) -> anyhow::Result<u64> {
        payload_bytes(&mut self.session)
    }
    pub(crate) fn capture_node_states(
        &mut self,
        purpose: super::NativeSnapshotPurpose,
    ) -> anyhow::Result<Vec<NativeNodeState>> {
        let scope = self.semantic_payload_scope()?.clone();
        capture_with_purpose(&mut self.session, &scope, purpose)
    }
    pub(crate) fn validate_node_states(&mut self, saved: &[NativeNodeState]) -> anyhow::Result<()> {
        validate(&mut self.session, saved)
    }
    pub(crate) fn restore_node_states(&mut self, saved: &[NativeNodeState]) -> anyhow::Result<()> {
        restore(&mut self.session, saved)
    }
    pub(super) fn initial_node_state_payload_bytes(&self) -> anyhow::Result<u64> {
        initial_payload_bytes(&self.session)
    }
    pub(crate) fn capture_initial_node_states(&self) -> anyhow::Result<Vec<NativeNodeState>> {
        capture_initial(&self.session, self.semantic_payload_scope()?)
    }
}

impl NativeDecodeSession {
    /// Restore only executable node progression when changed request inputs
    /// invalidate the saved KV conditioning. Matching inputs reuse the whole
    /// boundary and therefore do not replay stochastic historical forwards.
    pub(crate) fn restore_retained_owner(
        &mut self,
        snapshot: &NativePastSnapshot,
    ) -> anyhow::Result<bool> {
        let matches = self
            .request_bindings
            .as_ref()
            .is_none_or(|bindings| bindings.identity() == snapshot.conditioning_identity);
        if matches {
            self.restore_past_snapshot(snapshot)?;
        } else {
            self.restore_node_states(&snapshot.node_states)?;
        }
        Ok(matches)
    }
    pub(crate) fn reset_semantic_owner(&mut self) -> anyhow::Result<()> {
        if !self.supports_past_snapshots() {
            return self.reset();
        }
        let initial = self.capture_initial_node_states()?;
        self.validate_node_states(&initial)?;
        self.reset()?;
        self.restore_node_states(&initial)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{Attribute, DataType, Graph, Node, NodeId, static_shape};
    use onnx_runtime_memory_api::{DeviceKey, Tier};
    use onnx_runtime_memory_governor::{
        LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
    };

    #[test]
    fn semantic_capsule_clone_retains_its_real_host_process_scope_after_session_drop()
    -> anyhow::Result<()> {
        let mut graph = Graph::new();
        graph.opset_imports.insert(String::new(), 18);
        let input = graph.create_named_value("input", DataType::Float32, static_shape([1]));
        graph.add_input(input);
        let output = graph.create_named_value("output", DataType::Float32, static_shape([1]));
        let mut random = Node::new(
            NodeId(0),
            "RandomUniformLike",
            vec![Some(input)],
            vec![output],
        );
        random
            .attributes
            .insert("seed".into(), Attribute::Float(7.0));
        graph.insert_node(random);
        graph.add_output(output);
        let mut session = InferenceSession::from_graph(graph)?;
        let manager = ProcessMemoryManager::new()?;
        let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
            DeviceKey::HOST,
            0,
            4096,
            0,
        )));
        let weak_books = Arc::downgrade(&books);
        let scope = crate::ProcessorAllocationScope::external_host(books.clone(), &manager)?;
        let states = capture(&mut session, &scope)?;
        assert_eq!(states.len(), 1);
        let bytes = states[0].payload.len() as u64;
        assert!(bytes > 0);
        assert_eq!(books.used(Tier::Host), bytes);
        let copied = states[0].try_clone()?;
        assert_eq!(copied.payload.as_slice(), states[0].payload.as_slice());
        assert_eq!(books.used(Tier::Host), 2 * bytes);
        {
            let layout = states[0].layout();
            let validated = ValidatedNodeLayout::new(&layout, &states[0].path, &states[0].schema)?;
            let imported =
                NativeNodeState::read_portable(validated, &mut states[0].payload(), &scope, None)?;
            assert!(
                Arc::ptr_eq(&imported.path.graphs, &states[0].path.graphs),
                "portable import must retain the loaded immutable lexical path Arc"
            );
            assert_eq!(imported.payload(), states[0].payload());
            assert_eq!(books.used(Tier::Host), 3 * bytes);
            let mut foreign = layout;
            foreign.node = foreign
                .node
                .checked_add(1)
                .context("fixture node overflow")?;
            assert!(
                ValidatedNodeLayout::new(&foreign, &states[0].path, &states[0].schema).is_err(),
                "foreign layout must fail before a payload reader or grant exists"
            );
            assert_eq!(books.used(Tier::Host), 3 * bytes);
        }
        assert_eq!(books.used(Tier::Host), 2 * bytes);
        drop(states);
        drop(session);
        drop(scope);
        drop(books);
        let live_books = weak_books.upgrade().context("the retained capsule must own its actual Host books after Session and caller scope drop")?;
        assert_eq!(live_books.used(Tier::Host), bytes);
        manager.set_process_limit(Tier::Host, bytes)?;
        assert!(
            copied.try_clone().is_err(),
            "clone must pay its original real process policy before allocating"
        );
        assert_eq!(
            live_books.used(Tier::Host),
            bytes,
            "failed clone must release partial admission"
        );
        manager.set_process_limit(Tier::Host, u64::MAX)?;
        drop(manager);
        let continued = copied.try_clone()?;
        assert_eq!(continued.payload.as_slice(), copied.payload.as_slice());
        assert_eq!(live_books.used(Tier::Host), 2 * bytes);
        drop(copied);
        assert_eq!(live_books.used(Tier::Host), bytes);
        drop(continued);
        assert_eq!(
            live_books.used(Tier::Host),
            0,
            "last capsule drop must release its actual Host payload funding"
        );
        Ok(())
    }
}
