//! Bounded target-state layout and payload codec; the Native-core frame owns framing.
use super::node_state::NativeNodeStateLayout;
use super::*;
use onnx_runtime_memory_api::Tier;
use onnx_runtime_memory_governor::{MemoryGovernor, MemoryLease};
use serde::{Deserialize, Serialize};
use std::io::{Read, Write};

/// Admission bounds for one state file, independent of allocator headroom.
#[derive(Debug, Clone, Copy)]
pub struct NativeStateFileLimits {
    pub max_bytes: u64,
    pub max_manifest_bytes: u64,
    pub max_tokens: usize,
}
impl Default for NativeStateFileLimits {
    fn default() -> Self {
        Self {
            max_bytes: 4 * 1024 * 1024 * 1024,
            max_manifest_bytes: 16 * 1024 * 1024,
            max_tokens: 1024 * 1024,
        }
    }
}
impl NativeStateFileLimits {
    pub(crate) fn validate(self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.max_bytes > 0 && self.max_manifest_bytes > 0 && self.max_tokens > 0,
            "invalid Native state file limits {self:?}; supply positive token/manifest bounds and a positive payload byte limit"
        );
        anyhow::ensure!(
            cfg!(target_endian = "little"),
            "Native portable tensor state requires a little-endian host; use a supported host or implement explicit tensor byte conversion"
        );
        Ok(())
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct NativePastPortableLayout {
    conditioning_identity: Option<NativeConditioningIdentity>,
    len: usize,
    past: Vec<TensorSpec>,
    cpu: Option<Vec<CpuSpec>>,
    hidden: Option<Vec<ConditioningSpec>>,
    node_states: Vec<NativeNodeStateLayout>,
    // Generated layouts retain their own descriptor admission. Deserialized
    // layouts are covered by the outer frame's retained parsed-JSON admission.
    #[serde(skip)]
    metadata_lease: Option<MemoryLease>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ConditioningSpec {
    name: String,
    width: usize,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TensorSpec {
    name: String,
    dtype: u8,
    shape: Vec<usize>,
    bytes: u64,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CpuSpec {
    pair: (String, String),
    dtype: u8,
    shape: Vec<usize>,
}

fn reserve(memory: &dyn MemoryGovernor, bytes: u64) -> anyhow::Result<MemoryLease> {
    memory.reserve(Tier::Host, bytes, crate::engine::Holder::NativeSessionSnapshot.role(),
        crate::engine::Holder::NativeSessionSnapshot.id())
        .context("reserve bounded Native state file buffers; increase the host memory budget or use a smaller state file")
}
fn add(a: u64, b: u64) -> anyhow::Result<u64> {
    a.checked_add(b)
        .context("Native state file size overflow; use a smaller cache")
}
fn times(a: u64, b: u64) -> anyhow::Result<u64> {
    a.checked_mul(b)
        .context("Native state file size overflow; use a smaller cache")
}
fn dtype(raw: u8) -> anyhow::Result<DataType> {
    DataType::from_onnx(i32::from(raw))
        .filter(|d| d.bit_size() > 0)
        .with_context(|| {
            format!(
                "invalid Native state tensor dtype {raw}; restore a file written by this runtime"
            )
        })
}
fn bytes(kind: DataType, shape: &[usize]) -> anyhow::Result<u64> {
    onnx_runtime_ir::checked_expected_bytes(kind, shape)
        .map(u64::try_from)
        .transpose()?
        .context("Native state tensor dimensions overflow; restore an intact state file")
}

impl NativePastSnapshot {
    /// Build only the target layout. Outer frame serialization/JSON scratch,
    /// logical history, identity, checksum and EOF have their own admission.
    pub(crate) fn portable_layout(
        &self,
        limits: NativeStateFileLimits,
        memory: &dyn MemoryGovernor,
    ) -> anyhow::Result<NativePastPortableLayout> {
        limits.validate()?;
        anyhow::ensure!(
            self.len <= limits.max_tokens && self.bytes <= limits.max_bytes,
            "Native target prefix/payload exceeds portable bounds {limits:?}; save a shorter target state or increase explicit bounds"
        );
        // Reserve before cloning descriptors. Six
        // bytes per UTF-8 byte bounds JSON escaping; numeric fields need <=20.
        let mut estimate = 256_u64;
        for name in self.past.keys() {
            estimate = add(estimate, add(512, times(name.len() as u64, 6)?)?)?;
        }
        for tensor in self.past.values() {
            estimate = add(estimate, times(tensor.shape.len() as u64, 22)?)?;
        }
        if let Some(cpu) = &self.cpu_kv {
            for entry in &cpu.entries {
                estimate = add(
                    estimate,
                    add(
                        512,
                        times((entry.pair.0.len() + entry.pair.1.len()) as u64, 6)?,
                    )?,
                )?;
            }
        }
        for state in &self.node_states {
            estimate = add(estimate, add(128, times(state.schema.len() as u64, 6)?)?)?;
            for step in state.path.graphs.iter() {
                estimate = add(
                    estimate,
                    add(128, times(step.attribute.name.len() as u64, 6)?)?,
                )?;
            }
        }
        if let Some(hidden) = &self.last_conditioning {
            for name in hidden.names().iter() {
                estimate = add(estimate, add(512, times(name.len() as u64, 6)?)?)?;
            }
        }
        let metadata_lease = reserve(memory, estimate)?;
        for (name, tensor) in &self.past {
            anyhow::ensure!(
                tensor.layout.is_contiguous(&tensor.shape),
                "Native state tensor '{name}' is not contiguous; implement an explicit layout-preserving codec before saving this executor"
            );
        }
        let mut names = self.past.keys().collect::<Vec<_>>();
        names.sort();
        let hidden = self
            .last_conditioning
            .as_ref()
            .map(|hidden| {
                hidden
                    .names()
                    .iter()
                    .zip(hidden.offsets().windows(2))
                    .map(|(name, ends)| {
                        Ok(ConditioningSpec {
                            name: name.clone(),
                            width: usize::try_from(ends[1] - ends[0])?,
                        })
                    })
                    .collect::<anyhow::Result<Vec<_>>>()
            })
            .transpose()?;
        let layout = NativePastPortableLayout {
            metadata_lease: Some(metadata_lease),
            conditioning_identity: self.conditioning_identity,
            len: self.len,
            past: names
                .iter()
                .map(|name| {
                    let t = &self.past[*name];
                    TensorSpec {
                        name: (*name).clone(),
                        dtype: t.dtype as u8,
                        shape: t.shape.clone(),
                        bytes: t.as_bytes().len() as u64,
                    }
                })
                .collect(),
            cpu: self.cpu_kv.as_ref().map(|cpu| {
                cpu.entries
                    .iter()
                    .map(|entry| {
                        let mut shape = entry.shape.clone();
                        shape[2] = cpu.logical_len;
                        CpuSpec {
                            pair: entry.pair.clone(),
                            dtype: entry.dtype as u8,
                            shape,
                        }
                    })
                    .collect()
            }),
            hidden,
            node_states: self
                .node_states
                .iter()
                .map(node_state::NativeNodeState::layout)
                .collect(),
        };
        anyhow::ensure!(
            layout.payload_bytes()? == self.bytes,
            "Native target payload accounting differs from its complete layout; reset the session and report its state contract"
        );
        Ok(layout)
    }

    /// Write exactly the validated target payload, without inner framing or
    /// numeric staging. Every source tensor/row already retains its owner.
    pub(crate) fn write_portable_payload(
        &self,
        layout: &NativePastPortableLayout,
        writer: &mut impl Write,
    ) -> anyhow::Result<u64> {
        layout.validate_snapshot(self)?;
        let mut written = 0;
        let mut put = |data: &[u8]| -> anyhow::Result<()> {
            writer
                .write_all(data)
                .context("write Native target payload; check storage space and permissions")?;
            written = add(written, u64::try_from(data.len())?)?;
            Ok(())
        };
        for spec in &layout.past {
            put(self.past[&spec.name].as_bytes())?;
        }
        if let Some(cpu) = &self.cpu_kv {
            for entry in &cpu.entries {
                for row in entry.rows.iter() {
                    put(row)?;
                }
            }
        }
        if let Some(hidden) = &self.last_conditioning {
            for offset in hidden.offsets() {
                put(&offset.to_le_bytes())?;
            }
            for value in hidden.values() {
                put(&value.to_le_bytes())?;
            }
        }
        for state in &self.node_states {
            put(state.payload.as_slice())?;
        }
        Ok(written)
    }
}

/// Canonical node inventory proof bound to the exact borrowed target session.
/// Moving this value consumes the validation; it cannot authorize another owner.
pub(crate) struct ValidatedNativePastPortableLayout<'a> {
    owner: &'a NativeDecodeSession,
    layout: NativePastPortableLayout,
    nodes: Vec<node_state::ValidatedNodeLayout>,
    metadata_lease: MemoryLease,
}

impl ValidatedNativePastPortableLayout<'_> {
    pub(crate) fn into_layout(self) -> NativePastPortableLayout {
        self.layout
    }
}

impl NativeDecodeSession {
    pub(crate) fn read_portable_payload(
        &self,
        validated: ValidatedNativePastPortableLayout<'_>,
        reader: &mut impl Read,
        memory: &dyn MemoryGovernor,
        raw_metadata: Arc<MemoryLease>,
        publication: crate::native_file_publication::NativeFileReadLease,
    ) -> anyhow::Result<NativePastSnapshot> {
        anyhow::ensure!(
            std::ptr::eq(self, validated.owner),
            "Native target payload proof belongs to another decoder; validate against this loaded target before reading"
        );
        anyhow::ensure!(
            self.semantic_payload_scope()?.host_authority_id()
                == memory.authority_id(onnx_runtime_memory_api::Tier::Host),
            "Native read-container quota names a different Host authority; use this decoder's owning Engine governor"
        );
        publication.verify_scope(self.semantic_payload_scope()?)?;
        let descriptor_scope = self.semantic_payload_scope()?.clone();
        // Bind the grant first: partially consumed proof backing must drop
        // before its canonical metadata admission on every read failure.
        let metadata_lease = validated.metadata_lease;
        let layout = validated.layout;
        let validated_nodes = validated.nodes;
        let payload_len = layout.payload_bytes()?;
        let allocator = self.session.host_tensor_allocator()?;
        let target_cpu = self.cpu_kv.as_ref();
        let cpu_entry_count = target_cpu.map_or(0, |cpu| cpu.state_layout().count());
        let past_map_count = if target_cpu.is_some() {
            layout.past.len()
        } else {
            layout
                .past
                .len()
                .checked_add(layout.cpu.as_ref().map_or(0, Vec::len))
                .context("Native target past tensor count overflows")?
        };
        let row_metadata = times(
            cpu_entry_count as u64,
            std::mem::size_of::<cpu::CpuKvSnapshotEntry>() as u64,
        )?;
        let semantic_bytes = layout
            .node_states
            .iter()
            .try_fold(0_u64, |sum, state| add(sum, state.bytes))?;
        let unfunded_payload = payload_len.checked_sub(semantic_bytes)
            .context("Native semantic payload accounting exceeds complete file payload; restore an intact manifest")?;
        // Preserve the existing legacy snapshot quota independently of the
        // actual allocator/scope owners. Logical-token and parsed-JSON grants
        // are outer-frame responsibilities; only new decoded containers are
        // added here, not a second charge for raw layout descriptors.
        let lease = reserve(
            memory,
            add(
                times(unfunded_payload, 2)?,
                add(
                    row_metadata,
                    add(
                        (std::mem::size_of::<NativePastSnapshot>() as u64)
                            .checked_add(std::mem::size_of::<NativeReadFunding>() as u64)
                            .and_then(|bytes| bytes.checked_add(std::mem::size_of::<NativeSnapshotFunding>() as u64))
                            .and_then(|bytes| bytes.checked_add(3 * (std::mem::size_of::<MemoryLease>() + 2 * std::mem::size_of::<usize>()) as u64))
                            .and_then(|bytes| bytes.checked_add(4 * std::mem::size_of::<usize>() as u64))
                            .context("Native read-container header size overflows; reduce the imported state")?,
                        times(
                            past_map_count as u64,
                            (std::mem::size_of::<(String, onnx_runtime_session::PendingHostTensor)>() as u64)
                                .checked_add(std::mem::size_of::<(String, Arc<super::past_state::NativePastTensor>)>() as u64)
                                .and_then(|bytes| bytes.checked_mul(4))
                                .and_then(|bytes| bytes.checked_add(std::mem::size_of::<super::past_state::NativePastTensor>() as u64 + 2 * std::mem::size_of::<usize>() as u64))
                                .context("Native target map descriptor size overflow")?,
                        )?,
                    )?,
                )?,
            )?,
        )?;
        let mut past = HashMap::with_capacity(past_map_count);
        let import_past_to_cpu = target_cpu.is_some() && layout.cpu.is_none();
        let cpu_slots: HashMap<&str, (usize, (String, String))> = if import_past_to_cpu {
            target_cpu
                .expect("checked above")
                .state_layout()
                .enumerate()
                .map(|(idx, (pair, _, _))| (pair.1.as_str(), (idx, pair.clone())))
                .collect()
        } else {
            HashMap::new()
        };
        let mut imported_cpu_entries: Vec<Option<cpu::CpuKvSnapshotEntry>> = if import_past_to_cpu
        {
            (0..cpu_entry_count).map(|_| None).collect()
        } else {
            Vec::new()
        };
        for spec in layout.past {
            if let Some(&(idx, ref pair)) = cpu_slots.get(spec.name.as_str()) {
                let kind = dtype(spec.dtype)?;
                anyhow::ensure!(
                    spec.shape.len() == 4,
                    "Native state tensor '{}' must be rank-4 to import into CPU KV storage",
                    spec.name
                );
                let blocks = spec.shape[0]
                    .checked_mul(spec.shape[1])
                    .context("Native CPU KV batch/head extent overflows")?;
                let row_size = spec.shape[2]
                    .checked_mul(spec.shape[3])
                    .and_then(|n| n.checked_mul(kind.byte_size()))
                    .context("Native CPU KV live row byte size overflows")?;
                let mut rows = cpu::CpuKvSnapshotRows::read_candidate(
                    &allocator,
                    blocks,
                    row_size,
                    publication.clone(),
                )?;
                rows.fill(|row| {
                    reader.read_exact(row).context(
                        "read complete Native CPU KV row payload; restore an intact state file",
                    )?;
                    Ok(())
                })?;
                imported_cpu_entries[idx] = Some(cpu::CpuKvSnapshotEntry {
                    pair: pair.clone(),
                    shape: spec.shape,
                    dtype: kind,
                    rows,
                });
                continue;
            }
            let mut read = Ok(());
            let tensor=onnx_runtime_session::PendingHostTensor::new(allocator.fill(dtype(spec.dtype)?,spec.shape,|bytes| {
                read=reader.read_exact(bytes);

                Ok(())
            }).with_context(||format!("admit imported Native state tensor '{}' before reading; release Host headroom or restore a smaller state",spec.name))?);
            read.with_context(|| {
                format!(
                    "read complete Native state tensor '{}'; restore an intact file",
                    spec.name
                )
            })?;
            past.insert(spec.name, tensor);
        }
        let cpu_kv = match (layout.cpu, target_cpu) {
            (Some(entries), Some(_)) => {
                let mut decoded = Vec::with_capacity(entries.len());
                for spec in entries {
                    let (blocks, row_size) = spec.rows()?;
                    let mut rows = cpu::CpuKvSnapshotRows::read_candidate(
                        &allocator,
                        blocks,
                        usize::try_from(row_size).context("Native CPU KV live row exceeds host address space; restore a smaller state")?,
                        publication.clone(),
                    )?;
                    rows.fill(|row| {
                        reader.read_exact(row).context(
                            "read complete Native CPU KV row payload; restore an intact state file",
                        )?;
                        Ok(())
                    })?;
                    decoded.push(cpu::CpuKvSnapshotEntry {
                        pair: spec.pair,
                        shape: spec.shape,
                        dtype: dtype(spec.dtype)?,
                        rows,
                    });
                }
                Some(cpu::CpuKvSnapshot {
                    logical_len: layout.len,
                    entries: decoded,
                })
            }
            (Some(entries), None) => {
                // Cross-mode restore: file saved in-place CPU KV rows, target
                // executor uses the host-copy past map. The payload bytes are
                // already contiguous `[1, H, layout.len, D]`.
                for spec in entries {
                    let mut read = Ok(());
                    let tensor = onnx_runtime_session::PendingHostTensor::new(
                        allocator
                            .fill(dtype(spec.dtype)?, spec.shape, |bytes| {
                                read = reader.read_exact(bytes);
                                Ok(())
                            })
                            .with_context(|| {
                                format!(
                                    "admit imported Native CPU KV tensor '{}' before reading; release Host headroom or restore a smaller state",
                                    spec.pair.1
                                )
                            })?,
                    );
                    read.with_context(|| {
                        format!(
                            "read complete Native CPU KV tensor '{}'; restore an intact file",
                            spec.pair.1
                        )
                    })?;
                    past.insert(spec.pair.1, tensor);
                }
                None
            }
            (None, Some(cpu)) => {
                // Cross-mode restore: file saved host-copy `past` tensors,
                // target executor uses persistent in-place CPU KV bindings.
                let mut entries = Vec::with_capacity(cpu_entry_count);
                for (slot, (pair, phys_shape, kind)) in
                    imported_cpu_entries.into_iter().zip(cpu.state_layout())
                {
                    let entry = match slot {
                        Some(entry) => entry,
                        None => {
                            anyhow::ensure!(
                                layout.len == 0,
                                "Native state file is missing CPU KV tensor '{}'; restore an intact file",
                                pair.1
                            );
                            let mut shape = phys_shape.to_vec();
                            shape[2] = 0;
                            let blocks = phys_shape[0]
                                .checked_mul(phys_shape[1])
                                .context("Native CPU KV batch/head extent overflows")?;
                            let rows = cpu::CpuKvSnapshotRows::read_candidate(
                                &allocator,
                                blocks,
                                0,
                                publication.clone(),
                            )?;
                            cpu::CpuKvSnapshotEntry {
                                pair: pair.clone(),
                                shape,
                                dtype: kind,
                                rows,
                            }
                        }
                    };
                    entries.push(entry);
                }
                Some(cpu::CpuKvSnapshot {
                    logical_len: layout.len,
                    entries,
                })
            }
            (None, None) => None,
        };
        let last_conditioning = layout.hidden.as_ref().map(|specs| -> anyhow::Result<_> {
            let len = specs.iter().try_fold(0usize, |n, spec| n.checked_add(spec.width).context("Native conditioning feature count overflows"))?;
            let mut offsets = onnx_runtime_session::PendingHostArray::new(allocator.array::<u64>(specs.len().checked_add(1).context("Native conditioning offset count overflows")?)
                .context("admit Native conditioning offsets before reading; release Host headroom")?);
            let mut expected = 0u64;
            for (index, offset) in offsets.as_mut_slice().iter_mut().enumerate() {
                let mut bytes = [0; 8]; reader.read_exact(&mut bytes).context("read complete Native conditioning offsets; restore an intact file")?;
                *offset = u64::from_le_bytes(bytes);
                anyhow::ensure!(*offset == expected, "Native conditioning offset {index} disagrees with declared output widths; restore an intact file");
                if let Some(spec) = specs.get(index) { expected = expected.checked_add(u64::try_from(spec.width)?).context("Native conditioning offset overflows")?; }
            }
            let mut values = onnx_runtime_session::PendingHostArray::new(allocator.array::<f32>(len).context("admit Native conditioning file payload before reading; release Host headroom")?);
            for value in values.as_mut_slice() {
                let mut bytes = [0; 4]; reader.read_exact(&mut bytes).context("read complete Native conditioning values; restore an intact file")?;
                *value = f32::from_le_bytes(bytes);
            }
            Ok((values, offsets))
        }).transpose()?;
        let mut node_states = Vec::with_capacity(layout.node_states.len());
        for spec in validated_nodes {
            let state = node_state::NativeNodeState::read_portable(
                spec,
                reader,
                self.semantic_payload_scope()?,
                Some(publication.clone()),
            )?;
            node_states.push(state);
        }

        let last_conditioning = last_conditioning
            .map(|(values, offsets)| {
                NativeConditioningOutputs::from_read_parts(
                    self.conditioning_outputs.clone(),
                    values,
                    offsets,
                    publication.clone(),
                    &descriptor_scope,
                )
            })
            .transpose()?;

        // There are no fallible operations after moving grants into this
        // backing-first owner. Every caller receives a fully funded snapshot.
        let read_funding = Arc::new(NativeReadFunding {
            publication,
            _container: Arc::new(lease),
            _canonical_metadata: Some(Arc::new(metadata_lease)),
            _generated_metadata: layout.metadata_lease.map(Arc::new),
            _parsed_metadata: raw_metadata,
        });
        let past = NativePastMap::from_imported(past, Arc::clone(&read_funding));
        Ok(NativePastSnapshot {
            node_states,
            past,
            len: layout.len,
            bytes: payload_len,
            last_conditioning,
            cpu_kv,
            snapshot_descriptors: NativeSnapshotDescriptors::Imported {
                _funding: Arc::clone(&read_funding),
            },
            snapshot_funding: Some(NativeSnapshotFundingOwner::imported(read_funding)),
            conditioning_identity: layout.conditioning_identity,
        })
    }

    /// The outer frame retains admission for its parsed JSON/layout. This
    /// separately admits only canonical-node proof/decoded-node containers and
    /// transient validation indexes; it does not re-charge raw JSON descriptors.
    pub(crate) fn validate_portable_layout(
        &self,
        layout: NativePastPortableLayout,
        limits: NativeStateFileLimits,
        memory: &dyn MemoryGovernor,
    ) -> anyhow::Result<ValidatedNativePastPortableLayout<'_>> {
        limits.validate()?;
        anyhow::ensure!(
            self.supports_past_snapshots(),
            "Native target payload requires host-owned state; select the original host-state executor"
        );
        anyhow::ensure!(
            layout.len <= limits.max_tokens && layout.payload_bytes()? <= limits.max_bytes,
            "Native target prefix/payload exceeds portable bounds {limits:?}; restore a smaller state or increase explicit limits"
        );
        self.ensure_full_snapshot_context(layout.conditioning_identity)
            .context("Native target conditioning differs from the active request; restore outside that scope or bind the original inputs")?;
        let mut metadata_bytes = times(
            layout.node_states.len() as u64,
            add(
                std::mem::size_of::<node_state::ValidatedNodeLayout>() as u64,
                std::mem::size_of::<node_state::NativeNodeState>() as u64,
            )?,
        )?;
        for state in &layout.node_states {
            metadata_bytes = add(metadata_bytes, times(state.schema.len() as u64, 2)?)?;
        }
        let metadata_lease = reserve(memory, metadata_bytes)?;
        let _validation_scratch = reserve(
            memory,
            add(
                256,
                times(
                    add(
                        self.present_to_past.len() as u64,
                        layout.cpu.as_ref().map_or(0, Vec::len) as u64,
                    )?,
                    128,
                )?,
            )?,
        )?;
        let mut validated = Vec::new();
        validated
            .try_reserve_exact(layout.node_states.len())
            .context("reserve validated Native semantic inventory before payload reads")?;
        let mut index = 0;
        self.session.visit_initial_node_execution_states(|node, codec| {
            let spec = layout.node_states.get(index).ok_or_else(||
                onnx_runtime_session::SessionError::Internal(format!(
                    "Native file omits semantic node {node}; restore a complete file from this graph")))?;
            if !spec.matches(node, codec.portable_schema()) {
                return Err(onnx_runtime_session::SessionError::Internal(format!(
                    "Native file semantic node/schema mismatch at {node}: file node {} graphs {:?} schema '{}'; restore the original graph and codec", spec.node, spec.graphs, spec.schema)).into());
            }
            validated.push(node_state::ValidatedNodeLayout::new(spec, node, codec.portable_schema())
                .map_err(|error| onnx_runtime_session::SessionError::Internal(format!("validate Native semantic participant {node}: {error:#}")))?);
            index += 1;
            Ok(())
        }).context("validate Native semantic manifest before reading payloads")?;
        anyhow::ensure!(
            index == layout.node_states.len(),
            "Native file contains unrecognized semantic participants; restore its original graph"
        );
        let expected_cpu = self.cpu_kv.as_ref();
        let mut expected = self
            .present_to_past
            .values()
            .map(String::as_str)
            .collect::<HashSet<_>>();
        match (&layout.cpu, expected_cpu) {
            (Some(_), Some(cpu)) => {
                for (pair, _, _) in cpu.state_layout() {
                    expected.remove(pair.1.as_str());
                }
            }
            (Some(specs), None) => {
                // Cross-mode restore: validate every in-place CPU KV binding
                // against the model's declared ports and remove it from the
                // remaining `layout.past` inventory.
                for spec in specs {
                    anyhow::ensure!(
                        self.present_to_past.get(&spec.pair.0).map(String::as_str)
                            == Some(spec.pair.1.as_str())
                            && expected.remove(spec.pair.1.as_str()),
                        "Native state CPU KV binding {:?} is unexpected or duplicated for this model; restore an intact file",
                        spec.pair
                    );
                    let kind = dtype(spec.dtype)?;
                    let meta = self
                        .session
                        .inputs()
                        .iter()
                        .find(|m| m.name == spec.pair.1)
                        .with_context(|| {
                            format!(
                                "Native state port '{}' is absent from the loaded model",
                                spec.pair.1
                            )
                        })?;
                    anyhow::ensure!(
                        meta.dtype == kind
                            && meta.shape.len() == 4
                            && spec.shape.len() == 4
                            && spec.shape[0] == 1
                            && spec.shape[2] == layout.len
                            && meta
                                .shape
                                .iter()
                                .enumerate()
                                .all(|(i, dim)| match dim {
                                    Dim::Static(n) => spec.shape[i] == *n,
                                    Dim::Symbolic(_) => matches!(i, 0 | 2),
                                }),
                        "Native state CPU KV binding {:?} has mismatched dtype/geometry/cursor for this model; load its original model",
                        spec.pair
                    );
                    spec.rows()?;
                }
            }
            (None, Some(_)) | (None, None) => {}
        }
        if layout.len == 0 {
            expected.retain(|name| {
                !self.state_bindings.get(name).is_some_and(|binding| {
                    matches!(binding.update, onnx_genai_metadata::StateUpdate::Append)
                }) || layout.past.iter().any(|tensor| tensor.name == *name)
            });
        }
        let empty = layout.len == 0 && layout.past.is_empty() && layout.hidden.is_none();
        anyhow::ensure!(
            empty || expected.len() == layout.past.len(),
            "Native state tensor count differs from the model; restore the original state file"
        );
        for spec in &layout.past {
            anyhow::ensure!(
                expected.remove(spec.name.as_str()),
                "Native state tensor '{}' is unexpected or duplicated; restore an intact file",
                spec.name
            );
            let kind = dtype(spec.dtype)?;
            anyhow::ensure!(
                bytes(kind, &spec.shape)? == spec.bytes,
                "Native state tensor '{}' byte count differs from its dtype/shape; restore an intact file",
                spec.name
            );
            let meta = self
                .session
                .inputs()
                .iter()
                .find(|m| m.name == spec.name)
                .with_context(|| {
                    format!(
                        "Native state port '{}' is absent from the loaded model",
                        spec.name
                    )
                })?;
            anyhow::ensure!(
                meta.dtype == kind && meta.shape.len() == spec.shape.len(),
                "Native state tensor '{}' dtype/rank differs from declared model port; load its original model",
                spec.name
            );
            // Cross-mode host-copy -> in-place CPU KV preflight: verify exact
            // destination binding geometry (`batch == 1`, static heads/dim,
            // exact dtype and `layout.len`) before reserving or reading bytes.
            if layout.cpu.is_none()
                && let Some(cpu) = expected_cpu
                && let Some((_, phys_shape, cpu_kind)) = cpu
                    .state_layout()
                    .find(|(pair, _, _)| pair.1 == spec.name)
            {
                anyhow::ensure!(
                    kind == cpu_kind
                        && spec.shape.len() == 4
                        && phys_shape.len() == 4
                        && spec.shape[2] == layout.len
                        && spec
                            .shape
                            .iter()
                            .zip(phys_shape)
                            .enumerate()
                            .all(|(i, (a, b))| i == 2 || a == b),
                    "Native state tensor '{}' does not match destination CPU KV binding geometry/dtype; restore a compatible state file",
                    spec.name
                );
            }
            let facts = csa::RecordTensorFacts::contiguous(kind, &spec.shape);
            if let Some(record) = self.compressed_state.record_for_past(&spec.name) {
                csa::validate_record_transition(record, facts, facts, layout.len, layout.len, 1)?;
            } else if let Some(carry) = self
                .compressed_state
                .carries()
                .find(|s| s.input == spec.name)
            {
                csa::validate_carry_transition(carry, facts, facts, 1)?;
            } else if let Some(binding) = self.state_bindings.get(&spec.name) {
                binding.validate_shape(&spec.name, kind, &spec.shape, layout.len)?;
            } else {
                let axis =
                    meta.shape.len().checked_sub(2).context(
                        "Native state tensor rank is below 2; unsupported cache geometry",
                    )?;
                for (i, dim) in meta.shape.iter().enumerate() {
                    let wanted = match dim {
                        Dim::Static(n) => *n,
                        Dim::Symbolic(_) if i == 0 => 1,
                        Dim::Symbolic(_) if i == axis => layout.len,
                        _ => bail!(
                            "Native state port '{}' axis {i} is symbolic outside batch/sequence; export an explicit state geometry",
                            spec.name
                        ),
                    };
                    anyhow::ensure!(
                        spec.shape[i] == wanted,
                        "Native state tensor '{}' axis {i} is {}, expected {wanted}; restore an intact file",
                        spec.name,
                        spec.shape[i]
                    );
                }
            }
        }
        if let (Some(specs), Some(cpu)) = (&layout.cpu, expected_cpu) {
            let layouts = cpu.state_layout().collect::<Vec<_>>();
            anyhow::ensure!(
                layouts.len() == specs.len(),
                "Native state CPU KV binding count differs from the model; restore the original file"
            );
            for (spec, (pair, shape, kind)) in specs.iter().zip(layouts) {
                anyhow::ensure!(
                    spec.pair == *pair
                        && dtype(spec.dtype)? == kind
                        && spec.shape.len() == 4
                        && shape.len() == 4
                        && spec.shape[2] == layout.len
                        && spec
                            .shape
                            .iter()
                            .zip(shape)
                            .enumerate()
                            .all(|(i, (a, b))| i == 2 || a == b),
                    "Native state CPU KV binding {:?} has mismatched ports/dtype/geometry/cursor; load its original model",
                    spec.pair
                );
                spec.rows()?;
            }
        }
        match layout.hidden.as_ref() {
            None if layout.len == 0 || self.conditioning_outputs.is_empty() => {}
            Some(specs) => {
                anyhow::ensure!(
                    specs.len() == self.conditioning_outputs.len() && !specs.is_empty(),
                    "Native state conditioning inventory differs from the model; restore an intact file for the same output bindings"
                );
                for (spec, name) in specs.iter().zip(self.conditioning_outputs.iter()) {
                    anyhow::ensure!(
                        spec.name == *name && spec.width > 0,
                        "Native state conditioning output '{}' differs from expected '{name}' or has zero width; restore its original model and bindings",
                        spec.name
                    );
                    let meta = self
                        .session
                        .outputs()
                        .iter()
                        .find(|meta| meta.name == *name)
                        .context("loaded Native conditioning port is missing; reload the model")?;
                    anyhow::ensure!(
                        meta.shape.last().is_none_or(|d| match d {
                            Dim::Static(n) => *n == spec.width,
                            _ => true,
                        }),
                        "Native state conditioning width {} differs from output '{name}'; load its original model",
                        spec.width
                    );
                }
            }
            None => bail!(
                "Native state omitted declared conditioning outputs; restore an intact state file"
            ),
        }
        Ok(ValidatedNativePastPortableLayout {
            owner: self,
            layout,
            nodes: validated,
            metadata_lease,
        })
    }
}
impl CpuSpec {
    fn rows(&self) -> anyhow::Result<(usize, u64)> {
        anyhow::ensure!(
            self.shape.len() == 4,
            "Native CPU KV file layout must have rank 4; restore an intact file"
        );
        let blocks = self.shape[0]
            .checked_mul(self.shape[1])
            .context("Native CPU KV block count overflow")?;
        let row = bytes(dtype(self.dtype)?, &[self.shape[2], self.shape[3]])?;
        Ok((blocks, row))
    }
}
impl NativePastPortableLayout {
    pub(crate) fn payload_bytes(&self) -> anyhow::Result<u64> {
        let mut result = 0;
        for state in &self.node_states {
            result = add(result, state.bytes)?;
        }
        for t in &self.past {
            result = add(result, t.bytes)?;
        }
        if let Some(cpu) = &self.cpu {
            for spec in cpu {
                let (blocks, rows) = spec.rows()?;
                result = add(result, times(blocks as u64, rows)?)?;
            }
        }
        if let Some(hidden) = &self.hidden {
            result = add(
                result,
                times(
                    u64::try_from(hidden.len())?
                        .checked_add(1)
                        .context("Native conditioning offset count overflows")?,
                    8,
                )?,
            )?;
            for spec in hidden {
                result = add(result, times(u64::try_from(spec.width)?, 4)?)?;
            }
        }
        Ok(result)
    }
}

impl NativePastPortableLayout {
    /// Declared target prefix; logical history and cross-participant counts
    /// remain outer-frame contracts. Compressed-record cursors stay in payloads.
    pub(crate) fn materialized_tokens(&self) -> usize {
        self.len
    }

    fn validate_snapshot(&self, state: &NativePastSnapshot) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.len == state.len
                && self.conditioning_identity == state.conditioning_identity
                && self.past.len() == state.past.len()
                && self.node_states.len() == state.node_states.len(),
            "Native target layout belongs to another snapshot; prepare a layout from this exact captured state"
        );
        let mut previous: Option<&str> = None;
        for spec in &self.past {
            anyhow::ensure!(
                previous.is_none_or(|name| name < spec.name.as_str()),
                "Native target tensor layout is not uniquely ordered; prepare it from the captured snapshot"
            );
            previous = Some(&spec.name);
            let tensor = state.past.get(&spec.name).with_context(|| {
                format!(
                    "Native target layout has unknown tensor '{}'; prepare it from this snapshot",
                    spec.name
                )
            })?;
            anyhow::ensure!(
                tensor.layout.is_contiguous(&tensor.shape)
                    && tensor.dtype == dtype(spec.dtype)?
                    && tensor.shape == spec.shape
                    && tensor.as_bytes().len() as u64 == spec.bytes,
                "Native target tensor '{}' differs from its payload layout; prepare a matching contiguous snapshot",
                spec.name
            );
        }
        match (&self.cpu, &state.cpu_kv) {
            (None, None) => {}
            (Some(specs), Some(cpu)) => {
                anyhow::ensure!(
                    specs.len() == cpu.entries.len() && cpu.logical_len == self.len,
                    "Native target CPU layout inventory/cursor differs from its snapshot; prepare a matching layout"
                );
                for (spec, entry) in specs.iter().zip(&cpu.entries) {
                    let (blocks, row_bytes) = spec.rows()?;
                    anyhow::ensure!(
                        spec.pair == entry.pair
                            && dtype(spec.dtype)? == entry.dtype
                            && entry.shape.len() == 4
                            && spec.shape.iter().zip(&entry.shape).enumerate().all(
                                |(axis, (a, b))| if axis == 2 {
                                    *a == cpu.logical_len
                                } else {
                                    a == b
                                }
                            )
                            && entry.rows.len() == blocks
                            && entry.rows.iter().all(|row| row.len() as u64 == row_bytes),
                        "Native target CPU ports/geometry/live rows differ from the prepared layout; capture a matching snapshot"
                    );
                }
            }
            _ => bail!(
                "Native target CPU storage mode differs from its layout; prepare a matching snapshot"
            ),
        }
        match (&self.hidden, &state.last_conditioning) {
            (None, None) => {}
            (Some(specs), Some(hidden)) => anyhow::ensure!(
                specs.len() == hidden.names().len()
                    && specs
                        .iter()
                        .zip(hidden.names().iter().zip(hidden.offsets().windows(2)))
                        .all(|(spec, (name, ends))| spec.name == *name
                            && u64::try_from(spec.width)
                                .is_ok_and(|width| width == ends[1] - ends[0])),
                "Native target conditioning layout differs from captured values; prepare a matching snapshot"
            ),
            _ => bail!(
                "Native target conditioning inventory differs from its layout; prepare a matching snapshot"
            ),
        }
        for (spec, node) in self.node_states.iter().zip(&state.node_states) {
            anyhow::ensure!(
                spec.matches(&node.path, &node.schema) && spec.bytes == node.payload_len() as u64,
                "Native target semantic payload differs from its node/schema layout; prepare a matching snapshot"
            );
        }
        anyhow::ensure!(
            self.payload_bytes()? == state.bytes,
            "Native target payload byte accounting differs from its snapshot; prepare a matching complete state"
        );
        Ok(())
    }
}

#[cfg(test)]
#[path = "state_file_tests.rs"]
mod tests;
