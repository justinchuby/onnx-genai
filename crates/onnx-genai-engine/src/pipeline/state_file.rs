//! Finite, package-bound workflow files. Decoding never publishes live state.
use super::native_component::portable::ComponentStateLayout;
use super::*;
use crate::{ProcessorAllocationRole, ProcessorAllocationScope};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};

const MAGIC: &[u8; 8] = b"NXRTWF01";
const HEADER: u64 = 56;
const CHECKSUM: u64 = 32;

pub(super) fn require_supported_platform() -> anyhow::Result<()> {
    anyhow::ensure!(
        cfg!(target_endian = "little"),
        "workflow state v1 requires little-endian numeric payloads; use a supported host or implement explicit conversion"
    );
    Ok(())
}

/// Explicit format bounds, independent of the actual Host/process quota.
#[derive(Debug, Clone, Copy)]
pub struct WorkflowStateFileLimits {
    pub max_bytes: u64,
    pub max_manifest_bytes: u64,
    pub max_entries: usize,
    pub max_logical_tokens: usize,
}
impl Default for WorkflowStateFileLimits {
    fn default() -> Self {
        Self {
            max_bytes: 4 * 1024 * 1024 * 1024,
            max_manifest_bytes: 16 * 1024 * 1024,
            max_entries: 1024 * 1024,
            max_logical_tokens: 1024 * 1024,
        }
    }
}
impl WorkflowStateFileLimits {
    fn validate(self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.max_bytes > HEADER + CHECKSUM
                && self.max_manifest_bytes > 0
                && self.max_entries > 0,
            "invalid workflow state file limits {self:?}; provide positive finite manifest/inventory bounds and room for header/checksum"
        );
        require_supported_platform()
    }
}
/// Logical accounting is not a physical KV cursor. Generic workflows do not
/// currently declare a portable materialized-cursor contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WorkflowStateFileSummary {
    pub logical_tokens: usize,
    pub materialized_tokens: Option<usize>,
    pub bytes: u64,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct TensorLayout {
    dtype: u8,
    shape: Vec<i64>,
    bytes: u64,
}
impl TensorLayout {
    fn of(value: &Value) -> anyhow::Result<Self> {
        let dtype = value.dtype().to_onnx();
        let result = Self {
            dtype: u8::try_from(dtype)?,
            shape: value.shape().to_vec(),
            bytes: u64::try_from(value.as_raw_bytes()?.len())?,
        };
        result.checked_bytes()?;
        Ok(result)
    }
    fn dtype(&self) -> anyhow::Result<DataType> {
        let kind = onnx_runtime_ir::DataType::from_onnx(i32::from(self.dtype))
            .context("workflow file has an unknown numeric dtype; use an intact supported file")?;
        super::device_ops::workflow_value_dtype(kind)
            .context("workflow file dtype is not carried by the workflow Value ABI")
    }
    fn checked_bytes(&self) -> anyhow::Result<u64> {
        let bytes = u64::try_from(
            super::session_state_tensor::SessionStateTensor::payload_bytes(
                &self.shape,
                self.dtype()?,
            )?,
        )?;
        anyhow::ensure!(
            bytes == self.bytes,
            "workflow file tensor byte count {} disagrees with dtype/shape ({bytes}); restore the original file",
            self.bytes
        );
        Ok(bytes)
    }
    fn validate_contract(
        &self,
        name: &str,
        contract: &TensorContract,
        symbols: &mut HashMap<String, i64>,
        dynamic: &HashSet<String>,
    ) -> anyhow::Result<()> {
        self.checked_bytes()?;
        // Share static symbol bindings across the complete imported boundary;
        // only metadata-declared recurrence dimensions are dynamic.
        super::workflow::validate_workflow_tensor_layout(
            name,
            self.dtype()?,
            &self.shape,
            contract,
            symbols,
            dynamic,
        )
    }
    fn read(
        &self,
        reader: &mut impl Read,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<super::WorkflowStateValue> {
        super::session_state_tensor::SessionStateTensor::read_from(
            reader,
            &self.shape,
            self.dtype()?,
            scope,
        )?
        .into_state_value()
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct CellLayout {
    name: String,
    tensor: Option<TensorLayout>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct StreamLayout {
    stream: String,
    head: u64,
    cursor: u64,
    lineage: u64,
    closed: bool,
    legacy_event_sequence: Option<u64>,
    tensor: Option<TensorLayout>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct OutputLayout {
    name: String,
    streams: Vec<StreamLayout>,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    logical_tokens: usize,
    cells: Vec<CellLayout>,
    effects: Vec<(String, u64)>,
    outputs: Vec<OutputLayout>,
    components: Vec<ComponentStateLayout>,
}
fn add(a: u64, b: u64) -> anyhow::Result<u64> {
    a.checked_add(b)
        .context("workflow state file size overflows; use a smaller state")
}
impl Manifest {
    fn payload_bytes(&self, limits: WorkflowStateFileLimits) -> anyhow::Result<u64> {
        anyhow::ensure!(
            self.logical_tokens <= limits.max_logical_tokens,
            "workflow file logical history exceeds limit {}; raise the explicit token bound or use a shorter history",
            limits.max_logical_tokens
        );
        let mut entries = self
            .cells
            .len()
            .checked_add(self.effects.len())
            .and_then(|x| x.checked_add(self.outputs.len()))
            .and_then(|x| x.checked_add(self.components.len()))
            .context("workflow file inventory size overflows")?;
        let mut bytes = 0;
        for tensor in self.cells.iter().filter_map(|c| c.tensor.as_ref()).chain(
            self.outputs
                .iter()
                .flat_map(|o| o.streams.iter().filter_map(|s| s.tensor.as_ref())),
        ) {
            anyhow::ensure!(
                tensor.shape.len() <= limits.max_entries,
                "workflow tensor rank exceeds manifest inventory limit"
            );
            bytes = add(bytes, tensor.checked_bytes()?)?;
        }
        for output in &self.outputs {
            entries = entries
                .checked_add(output.streams.len())
                .context("workflow stream inventory overflows")?;
        }
        for component in &self.components {
            entries = entries
                .checked_add(component.nodes.len())
                .context("workflow node inventory overflows")?;
            for node in &component.nodes {
                entries = entries
                    .checked_add(node.graphs.len())
                    .context("workflow lexical path inventory overflows")?;
                bytes = add(bytes, node.bytes)?;
            }
        }
        anyhow::ensure!(
            entries <= limits.max_entries,
            "workflow state has {entries} inventory entries, exceeding limit {}; raise explicit inventory bounds or save a smaller session",
            limits.max_entries
        );
        Ok(bytes)
    }
}

struct PayloadReader<'a, R> {
    input: &'a mut R,
    remaining: u64,
    hash: Sha256,
}
impl<R: Read> Read for PayloadReader<'_, R> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        let limit = buffer
            .len()
            .min(usize::try_from(self.remaining).unwrap_or(usize::MAX));
        let count = self.input.read(&mut buffer[..limit])?;
        self.hash.update(&buffer[..count]);
        self.remaining -= count as u64;
        Ok(count)
    }
}
struct DecodedFile {
    maps: CommittedWorkflowSessionState,
    components: native_component::NativeComponentSnapshot,
    summary: WorkflowStateFileSummary,
}

impl WorkflowRuntime {
    pub(crate) fn portable_identity(&self) -> anyhow::Result<[u8; 32]> {
        anyhow::ensure!(
            !self.has_session_encoder_source(),
            "portable workflow state files do not encode hosted encoder source identity; keep this state in its original runtime"
        );
        self.backend.native_components.as_ref().and_then(|set| set.borrow().portable_identity)
            .context("portable workflow state files are disabled or unsupported; reload an ordinary Native CPU package with native_state_files=Required")
    }
    /// Persisted heads are publication payloads: an append/prefix head can be
    /// a chunk, not the full output extent. Admit only the complete contract or
    /// a chunk geometry explicitly authored by an emit in this loaded workflow.
    fn validate_output_head(
        &self,
        name: &str,
        tensor: &TensorLayout,
        contract: &TensorContract,
        symbols: &mut HashMap<String, i64>,
        dynamic: &HashSet<String>,
    ) -> anyhow::Result<()> {
        let row_symbol = (self.plan.row_wise_outputs.contains(name)
            && contract.batch_layout.request_axis().is_some())
        .then_some(contract.shape.first())
        .flatten()
        .and_then(|dimension| match dimension {
            TensorDimension::Symbol(symbol) => Some(symbol),
            _ => None,
        });
        let accepted = {
            let try_contract = |candidate: &TensorContract| -> anyhow::Result<HashMap<String, i64>> {
                let mut local = symbols.clone();
                if let Some(symbol) = row_symbol { local.insert(symbol.clone(), 1); }
                tensor.validate_contract(name, candidate, &mut local, dynamic)?;
                // Per-row projection must not overwrite the complete session's
                // request binding. This matches the interpreter's row validator.
                if let Some(symbol) = row_symbol {
                    match symbols.get(symbol) { Some(value) => { local.insert(symbol.clone(), *value); }, None => { local.remove(symbol); } }
                }
                Ok(local)
            };
            let mut accepted = None;
            super::workflow::for_each_workflow_emit(self.plan.compiled_workflow.graph(), &mut |node| {
                if accepted.is_none()
                    && let WorkflowNode::Emit { output, mode, valid_length, axis, .. } = node
                    && output == name
                    && (matches!(mode, WorkflowEmitMode::Append) || valid_length.is_some())
                    && let Ok(chunk) = super::workflow::emit_chunk_contract_for_shape(contract, &tensor.shape, *axis)
                    && let Ok(local) = try_contract(&chunk)
                { accepted = Some(local); }
            });
            match accepted { Some(local) => Ok(local), None => try_contract(contract) }
        }.with_context(|| format!("validate complete or metadata-declared chunk head of workflow output '{name}' before payload reads"))?;
        *symbols = accepted;
        Ok(())
    }

    fn validate_file_manifest(&self, file: &Manifest) -> anyhow::Result<()> {
        let mut symbols = HashMap::new();
        let dynamic = super::workflow::workflow_dynamic_symbols(&self.plan.workflow);
        let expected = self
            .resolved_state_plan()
            .session_cells()
            .filter(|(_, c)| c.transaction.required)
            .collect::<Vec<_>>();
        anyhow::ensure!(
            file.cells.len() == expected.len(),
            "workflow file required-cell inventory is incomplete; restore its original package/file"
        );
        for (stored, (name, cell)) in file.cells.iter().zip(expected) {
            anyhow::ensure!(
                stored.name == name,
                "workflow file cell '{}' differs from required '{name}'; restore canonical complete inventory",
                stored.name
            );
            if let Some(tensor) = &stored.tensor {
                tensor.validate_contract(name, &cell.contract, &mut symbols, &dynamic)?;
            }
        }
        anyhow::ensure!(
            file.effects.iter().map(|(name, _)| name).eq(self
                .plan
                .compiled_workflow
                .initial_effects()
                .keys()),
            "workflow file effect inventory differs from the declared domains; restore a complete original file"
        );
        anyhow::ensure!(
            file.outputs.len() == self.plan.workflow.outputs.len(),
            "workflow file output inventory is incomplete"
        );
        for (output, (name, contract)) in file.outputs.iter().zip(self.plan.workflow.outputs.iter())
        {
            anyhow::ensure!(
                &output.name == name,
                "workflow file contains unknown/duplicate output '{}'; expected '{name}'",
                output.name
            );
            let mut previous: Option<&str> = None;
            for stream in &output.streams {
                anyhow::ensure!(
                    previous.is_none_or(|old| old < stream.stream.as_str()),
                    "workflow file output '{name}' has duplicate/unsorted streams; restore canonical inventory"
                );
                previous = Some(&stream.stream);
                super::output::OutputStreamFacts {
                    stream: &stream.stream,
                    head: OutputRevision(stream.head),
                    cursor: OutputSequence(stream.cursor),
                    lineage: OutputLineage(stream.lineage),
                    closed: stream.closed,
                    payload_present: stream.tensor.is_some(),
                    legacy_event_sequence: stream.legacy_event_sequence.map(OutputSequence),
                }
                .validate(name, contract.family_authored.then_some(&contract.family))?;
                if let Some(tensor) = &stream.tensor {
                    self.validate_output_head(
                        name,
                        tensor,
                        &contract.contract,
                        &mut symbols,
                        &dynamic,
                    )?;
                }
            }
        }
        if let Some(history) = self.session_continuation_cell() {
            let tensor = file
                .cells
                .iter()
                .find(|cell| cell.name == history)
                .and_then(|cell| cell.tensor.as_ref());
            let tokens = match tensor {
                Some(tensor) => {
                    anyhow::ensure!(
                        tensor.dtype()? == DataType::Int64,
                        "workflow continuation history must carry actual int64 token IDs"
                    );
                    usize::try_from(tensor.checked_bytes()? / 8)?
                }
                None => 0,
            };
            anyhow::ensure!(
                tokens == file.logical_tokens,
                "workflow logical token count {} differs from its declared continuation history ({tokens}); restore the complete original boundary",
                file.logical_tokens
            );
        }
        self.backend
            .native_components
            .as_ref()
            .context("portable workflow file requires Native components")?
            .borrow()
            .validate_portable_layout(&file.components)
            .map(|_| ())
    }
}

impl WorkflowRuntime {
    fn file_manifest(
        &self,
        snapshot: &WorkflowSessionSnapshot,
        logical_tokens: usize,
    ) -> anyhow::Result<Manifest> {
        let cells = self
            .resolved_state_plan()
            .session_cells()
            .filter(|(_, c)| c.transaction.required)
            .map(|(name, _)| {
                Ok(CellLayout {
                    name: name.to_string(),
                    tensor: snapshot
                        .maps
                        .semantic_state
                        .iter()
                        .find(|(n, _)| n == name)
                        .map(|(_, v)| TensorLayout::of(v))
                        .transpose()?,
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let effects = self
            .plan
            .compiled_workflow
            .initial_effects()
            .keys()
            .map(|name| {
                (
                    name.clone(),
                    snapshot
                        .maps
                        .effects
                        .iter()
                        .find(|(n, _)| n == name)
                        .map(|(_, v)| *v)
                        .unwrap_or_default(),
                )
            })
            .collect();
        let outputs = self
            .plan
            .workflow
            .outputs
            .keys()
            .map(|name| {
                let mut streams = snapshot
                    .maps
                    .outputs
                    .iter()
                    .filter(|(n, _, _)| n == name)
                    .map(|(_, stream, state)| {
                        Ok(StreamLayout {
                            stream: stream.0.clone(),
                            head: state.head,
                            cursor: state.cursor,
                            lineage: state.lineage,
                            closed: state.closed,
                            legacy_event_sequence: state
                                .legacy_event_sequence
                                .map(|sequence| sequence.0),
                            tensor: state
                                .payload
                                .as_ref()
                                .map(|value| TensorLayout::of(value))
                                .transpose()?,
                        })
                    })
                    .collect::<anyhow::Result<Vec<_>>>()?;
                streams.sort_by(|a, b| a.stream.cmp(&b.stream));
                Ok(OutputLayout {
                    name: name.clone(),
                    streams,
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        let components = snapshot
            .native_components
            .as_ref()
            .context("workflow file capture omitted its complete Native component capsule")?
            .portable_layout();
        Ok(Manifest {
            logical_tokens,
            cells,
            effects,
            outputs,
            components,
        })
    }

    fn metadata_bound(&self, session: &str) -> anyhow::Result<u64> {
        let text = |name: &str| -> anyhow::Result<u64> {
            (name.len() as u64)
                .checked_mul(16)
                .context("workflow identity string budget overflows")
        };
        let mut bytes = 1024u64;
        for (name, _) in self
            .resolved_state_plan()
            .session_cells()
            .filter(|(_, c)| c.transaction.required)
        {
            bytes = add(bytes, add(512, text(name)?)?)?;
            if let Some(value) = self.worker.session_state.borrow().get_cell(session, name) {
                bytes = add(
                    bytes,
                    (value.shape().len() as u64)
                        .checked_mul(64)
                        .context("workflow rank budget overflows")?,
                )?;
            }
        }
        for name in self.plan.compiled_workflow.initial_effects().keys() {
            bytes = add(bytes, add(128, text(name)?)?)?;
        }
        for name in self.plan.workflow.outputs.keys() {
            bytes = add(bytes, add(128, text(name)?)?)?;
        }
        for ((owner, name, stream), state) in self.worker.session_outputs.borrow().iter() {
            if owner != session {
                continue;
            }
            bytes = add(bytes, add(512, add(text(name)?, text(&stream.0)?)?)?)?;
            if let Some(value) = &state.payload {
                bytes = add(
                    bytes,
                    (value.shape().len() as u64)
                        .checked_mul(64)
                        .context("workflow output rank budget overflows")?,
                )?;
            }
        }
        bytes = add(
            bytes,
            self.backend
                .native_components
                .as_ref()
                .context("Native components disappeared")?
                .borrow()
                .portable_metadata_bound()?,
        )?;
        Ok(bytes)
    }

    pub(crate) fn write_session_file(
        &self,
        session: &str,
        logical_tokens: usize,
        writer: &mut impl Write,
        limits: WorkflowStateFileLimits,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<WorkflowStateFileSummary> {
        limits.validate()?;
        let identity = self.portable_identity()?;
        // Admit a finite upper bound before serde/layout/capture metadata is
        // constructed. Payload copies have separate exact scope owners.
        let metadata_bound = self.metadata_bound(session)?;
        let _metadata = scope.reserve_external(metadata_bound.checked_mul(16).context("workflow manifest admission overflows")?, ProcessorAllocationRole::Scratch)
            .context("admit workflow file metadata before capture; reduce the session inventory, release retained state, or increase actual Host/process headroom")?;
        let snapshot = WorkflowSessionSnapshot {
            maps: self.capture_committed_maps(session, scope)?,
            native_components: Some(
                self.backend
                    .native_components
                    .as_ref()
                    .context("Native components disappeared")?
                    .borrow_mut()
                    .capture_portable_snapshot(session)?,
            ),
        };
        let manifest = self.file_manifest(&snapshot, logical_tokens)?;
        self.validate_file_manifest(&manifest)?;
        let payload_bytes = manifest.payload_bytes(limits)?;
        let json =
            serde_json::to_vec(&manifest).context("serialize complete workflow state manifest")?;
        anyhow::ensure!(
            json.len() as u64 <= metadata_bound,
            "workflow manifest exceeded its pre-admitted construction bound; report the complete package inventory"
        );
        anyhow::ensure!(
            json.len() as u64 <= limits.max_manifest_bytes,
            "workflow state manifest exceeds configured limit; increase max_manifest_bytes within Host headroom"
        );
        let total = add(add(HEADER + CHECKSUM, json.len() as u64)?, payload_bytes)?;
        anyhow::ensure!(
            total <= limits.max_bytes,
            "workflow state file needs {total} bytes, exceeding max_bytes {}; increase the explicit bound or save a smaller session",
            limits.max_bytes
        );
        let mut hash = Sha256::new();
        {
            let mut put = |data: &[u8]| -> anyhow::Result<()> {
                writer.write_all(data).context(
                    "write staged workflow state file; discard partial output on I/O failure",
                )?;
                hash.update(data);
                Ok(())
            };
            put(MAGIC)?;
            put(&identity)?;
            put(&(json.len() as u64).to_le_bytes())?;
            put(&payload_bytes.to_le_bytes())?;
            put(&json)?;
            for cell in &manifest.cells {
                if cell.tensor.is_some() {
                    put(snapshot
                        .maps
                        .semantic_state
                        .iter()
                        .find(|(n, _)| n == &cell.name)
                        .context("captured workflow cell disappeared")?
                        .1
                        .as_raw_bytes()?)?;
                }
            }
            for output in &manifest.outputs {
                for stream in &output.streams {
                    if stream.tensor.is_some() {
                        put(snapshot
                            .maps
                            .outputs
                            .iter()
                            .find(|(n, s, _)| n == &output.name && s.0 == stream.stream)
                            .and_then(|(_, _, s)| s.payload.as_ref())
                            .context("captured workflow output payload disappeared")?
                            .as_raw_bytes()?)?;
                    }
                }
            }
            // All component payloads enter the same digest and finite length.
            struct Sink<'a, F>(&'a mut F);
            impl<F: FnMut(&[u8]) -> anyhow::Result<()>> Write for Sink<'_, F> {
                fn write(&mut self, data: &[u8]) -> std::io::Result<usize> {
                    (self.0)(data).map_err(std::io::Error::other)?;
                    Ok(data.len())
                }
                fn flush(&mut self) -> std::io::Result<()> {
                    Ok(())
                }
            }
            snapshot
                .native_components
                .as_ref()
                .context("captured component state disappeared")?
                .write_portable_payload(&mut Sink(&mut put))?;
        }
        writer
            .write_all(&hash.finalize())
            .context("write workflow file checksum; discard partial output on I/O failure")?;
        Ok(WorkflowStateFileSummary {
            logical_tokens,
            materialized_tokens: None,
            bytes: total,
        })
    }

    fn decode_session_file(
        &self,
        reader: &mut impl Read,
        limits: WorkflowStateFileLimits,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<DecodedFile> {
        limits.validate()?;
        let identity = self.portable_identity()?;
        let mut header = [0u8; HEADER as usize];
        reader
            .read_exact(&mut header[..8])
            .context("read workflow state format marker; restore an intact NXRTWF01 file")?;
        anyhow::ensure!(
            &header[..8] == MAGIC,
            "unsupported workflow state magic/version; restore a portable NXRTWF01 workflow file, not a decoder cache or runtime checkpoint"
        );
        reader
            .read_exact(&mut header[8..40])
            .context("read workflow state package identity; restore an intact NXRTWF01 file")?;
        anyhow::ensure!(
            header[8..40] == identity,
            "workflow state package identity differs from actual loaded artifacts/metadata/tokenizers/provider; restore the original package before reading payloads"
        );
        reader
            .read_exact(&mut header[40..])
            .context("read workflow state inventory lengths; restore an intact NXRTWF01 file")?;
        let manifest_len = u64::from_le_bytes(header[40..48].try_into()?);
        let payload_len = u64::from_le_bytes(header[48..56].try_into()?);
        let total = add(add(HEADER + CHECKSUM, manifest_len)?, payload_len)?;
        anyhow::ensure!(
            manifest_len > 0
                && manifest_len <= limits.max_manifest_bytes
                && total <= limits.max_bytes,
            "workflow file declares {manifest_len} manifest/{payload_len} payload bytes ({total} total), exceeding explicit limits; restore a bounded file or increase limits"
        );
        let metadata = std::sync::Arc::new(scope.reserve_external(manifest_len.checked_mul(32).context("workflow manifest metadata charge overflows")?, ProcessorAllocationRole::History)
            .context("admit imported workflow metadata before reading; release retained state or increase Host/process headroom")?);
        let mut json = scope.allocate::<u8>(
            usize::try_from(manifest_len)?,
            ProcessorAllocationRole::Scratch,
        )?;
        reader
            .read_exact(json.as_mut_slice())
            .context("read complete workflow manifest; restore an untruncated file")?;
        let manifest: Manifest = serde_json::from_slice(json.as_slice()).context(
            "parse strict workflow manifest; unknown/duplicate fields are not supported",
        )?;
        anyhow::ensure!(
            manifest.payload_bytes(limits)? == payload_len,
            "workflow payload length differs from complete manifest inventory; restore an intact file"
        );
        self.validate_file_manifest(&manifest)?;
        let cell_slots = manifest
            .cells
            .iter()
            .filter(|cell| cell.tensor.is_some())
            .count();
        let (output_slots, copied_names) =
            manifest
                .outputs
                .iter()
                .try_fold((0usize, 0u64), |(slots, names), output| {
                    let count = output.streams.len();
                    let slots = slots
                        .checked_add(count)
                        .context("expanded workflow output inventory overflows")?;
                    let copied = u64::try_from(output.name.len())?
                        .checked_mul(u64::try_from(count)?)
                        .context("expanded workflow output-name copies overflow")?;
                    Ok::<_, anyhow::Error>((
                        slots,
                        names
                            .checked_add(copied)
                            .context("expanded workflow name inventory overflows")?,
                    ))
                })?;
        // Raw JSON size does not bound streams * output-name length. Admit
        // these actual new vectors/copies before any tensor or kernel payload.
        let fresh = scope.reserve_external(
            CommittedWorkflowSessionState::metadata_bytes(cell_slots, 0, output_slots, copied_names)?,
            ProcessorAllocationRole::History,
        ).context("admit expanded workflow import descriptors before payload reads; reduce stream/name inventory or release Host headroom")?;
        let mut hash = Sha256::new();
        hash.update(header);
        hash.update(json.as_slice());
        drop(json);
        let mut payload = PayloadReader {
            input: reader,
            remaining: payload_len,
            hash,
        };
        let mut semantic_state = Vec::new();
        semantic_state.try_reserve_exact(cell_slots).context(
            "reserve imported workflow cells before payload reads; release Host memory and retry",
        )?;
        for cell in manifest.cells {
            if let Some(tensor) = cell.tensor {
                semantic_state.push((cell.name, tensor.read(&mut payload, scope)?));
            }
        }
        if let Some(history) = self.session_continuation_cell()
            && let Some((_, value)) = semantic_state.iter().find(|(name, _)| name == history)
        {
            for bytes in value.as_raw_bytes()?.chunks_exact(8) {
                let token = u32::try_from(i64::from_le_bytes(bytes.try_into()?)).context("workflow token history contains an out-of-range token ID; restore the original valid history")?;
                if let Some(tokenizer) = self.package_tokenizer() {
                    anyhow::ensure!(
                        tokenizer.inner().id_to_token(token).is_some(),
                        "workflow history token {token} is absent from the actual loaded tokenizer; restore its original file/package"
                    );
                }
            }
        }
        let mut outputs = Vec::new();
        outputs
            .try_reserve_exact(output_slots)
            .context("reserve pre-admitted complete imported output inventory")?;
        for output in manifest.outputs {
            for stream in output.streams {
                outputs.push((
                    super::session_tables::owned_string(&output.name)?,
                    OutputStreamId(stream.stream),
                    turn_transaction::CommittedOutputState {
                        head: stream.head,
                        cursor: stream.cursor,
                        lineage: stream.lineage,
                        closed: stream.closed,
                        legacy_event_sequence: stream.legacy_event_sequence.map(OutputSequence),
                        payload: stream
                            .tensor
                            .map(|t| t.read(&mut payload, scope))
                            .transpose()?,
                    },
                ));
            }
        }
        let mut components = self
            .backend
            .native_components
            .as_ref()
            .context("Native workflow components disappeared")?
            .borrow_mut()
            .read_portable_snapshot(manifest.components, &mut payload)?;
        components.retain_imported_metadata(std::sync::Arc::clone(&metadata));
        anyhow::ensure!(
            payload.remaining == 0,
            "workflow codec did not consume the complete declared payload; restore the original format"
        );
        let digest = payload.hash.finalize();
        let mut expected = [0u8; 32];
        payload
            .input
            .read_exact(&mut expected)
            .context("read workflow checksum; restore a complete file")?;
        anyhow::ensure!(
            digest.as_slice() == expected,
            "workflow state checksum mismatch; restore an uncorrupted file"
        );
        let mut extra = [0u8; 1];
        anyhow::ensure!(
            payload
                .input
                .read(&mut extra)
                .context("verify exact workflow file EOF")?
                == 0,
            "workflow state file contains trailing bytes; provide exactly one complete file"
        );
        Ok(DecodedFile {
            maps: CommittedWorkflowSessionState::fund_imported(
                fresh,
                metadata,
                semantic_state,
                manifest.effects,
                outputs,
                0,
            )?,
            components,
            summary: WorkflowStateFileSummary {
                logical_tokens: manifest.logical_tokens,
                materialized_tokens: None,
                bytes: total,
            },
        })
    }

    pub(crate) fn restore_session_file(
        &self,
        target: &str,
        reader: &mut impl Read,
        limits: WorkflowStateFileLimits,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<WorkflowStateFileSummary> {
        anyhow::ensure!(
            !self.session_has_active_turn(target),
            "cannot restore workflow session '{target}' during an active turn; finish or abort it first"
        );
        let decoded = self.decode_session_file(reader, limits, scope)?;
        let components = self
            .backend
            .native_components
            .as_ref()
            .context("Native workflow components disappeared")?;
        let prepared = components
            .borrow_mut()
            .prepare_portable_replacement(target, decoded.components)?;
        // Sole integration seam for the pre-admitted incarnation token supplied
        // by the workflow version authority. No file epoch enters this call.
        let version = self.prepare_session_replacement_version(target)?;
        decoded.maps.install(&self.worker, target, version)?;
        components
            .borrow_mut()
            .publish_portable_replacement(prepared);
        Ok(decoded.summary)
    }
}

#[cfg(test)]
mod tests;
