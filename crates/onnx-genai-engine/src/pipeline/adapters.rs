#[cfg(feature = "native-backend")]
mod discovery;
mod factor_storage;
mod gguf;
#[cfg(feature = "native-backend")]
mod header_source;
#[cfg(feature = "native-backend")]
mod json_inventory;
mod peft;
#[cfg(any(feature = "native-backend", test))]
mod source_inventory;
#[cfg(feature = "native-backend")]
pub(crate) mod startup;
#[cfg(feature = "native-backend")]
pub(crate) use discovery::{NativeAdapterPlan, NativeAdapterRuntime};
mod binding_view;
use super::row_state::{RowPlan, RowScopedState, gather_rows, prepare_table_rows};
use crate::engine::memory_plan::Holder;
use anyhow::Context;
use binding_view::AdapterBindings;
use onnx_genai_metadata::{
    AdapterArtifact, AdapterScaleEncoding, AdapterServiceContract, AdapterWeightArtifact,
    AdapterWeightFormat,
};
use onnx_genai_model_io::Value;
use onnx_runtime_memory_governor::{MemoryGovernor, MemoryLease};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::fs;
use std::path::Path;
use std::rc::Rc;
use std::sync::Arc;

/// A workflow can consume only an explicit target/SSA selection contract.
/// Native discovery intent must pass its separate physical catalogue factory.
pub(crate) struct WorkflowAdapterService(AdapterServiceContract);
impl WorkflowAdapterService {
    pub(super) fn check_declaration(service: &AdapterServiceContract) -> anyhow::Result<()> {
        anyhow::ensure!(
            service.targets.explicit_manifest().is_some()
                && service.selection.workflow_ports().is_some(),
            "workflow adapter execution requires targets.kind: explicit and selection.kind: workflow_ports; unresolved Native targets.kind: discover/selection.kind: request cannot be advertised as an executable service. Load a supported ordinary Native decoder through Engine or supply an explicitly mapped composite workflow"
        );
        Ok(())
    }
    pub(super) fn admit(service: AdapterServiceContract) -> anyhow::Result<Self> {
        Self::check_declaration(&service)?;
        Ok(Self(service))
    }
}
impl std::ops::Deref for WorkflowAdapterService {
    type Target = AdapterServiceContract;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

fn portable_source_refusal(
    artifact: &AdapterArtifact,
    weight: &AdapterWeightArtifact,
) -> Option<&'static str> {
    use factor_storage::FactorStorage;
    let Some(storage) = FactorStorage::parse(&artifact.dtype) else {
        return Some("saved factor dtype requires F32, F16 or BF16 storage");
    };
    match weight.format {
        AdapterWeightFormat::Json if matches!(storage, FactorStorage::F32) => None,
        AdapterWeightFormat::Json => Some(
            "JSON adapter normalization requires float32; declare F32 JSON or a typed saved PEFT/GGUF source",
        ),
        AdapterWeightFormat::HfPeft | AdapterWeightFormat::Gguf => None,
        _ => Some("this source format requires a different declared executor/loader capability"),
    }
}
fn validate_portable_source(
    artifact: &AdapterArtifact,
    weight: &AdapterWeightArtifact,
) -> anyhow::Result<()> {
    if let Some(reason) = portable_source_refusal(artifact, weight) {
        anyhow::bail!(
            "adapter {}@{} source {:?} ({:?}, dtype {:?}) is not implemented by this portable executor: {reason}",
            artifact.identity,
            artifact.version,
            weight.location,
            weight.format,
            artifact.dtype
        );
    }
    Ok(())
}

/// Select the first declared representation with an actual portable format and
/// dtype capability. All consumers, including advertisement, use this decision.
pub fn select_portable_adapter_source(
    artifact: &AdapterArtifact,
) -> anyhow::Result<&AdapterWeightArtifact> {
    artifact.weights.iter().find(|weight|portable_source_refusal(artifact,weight).is_none()).with_context(|| {
        let reasons=artifact.weights.iter().map(|weight|format!("{:?} {:?}: {}",weight.format,weight.location,portable_source_refusal(artifact,weight).unwrap_or("supported"))).collect::<Vec<_>>().join("; ");
        format!("adapter {}@{} has no implemented portable source for dtype {:?}: {reasons}; declare a supported F32 JSON, typed saved HF PEFT/GGUF source, or choose an executor implementing the required loader capability",artifact.identity,artifact.version,artifact.dtype)
    })
}

fn content_digest(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}
#[derive(Clone, Copy, Serialize)]
enum AdapterSourceIdentity {
    Json,
    PeftConfig([u8; 32]),
    GgufContainer(gguf::ContainerIdentity),
}

#[derive(Debug, Clone, PartialEq)]
pub struct AdapterActivation {
    pub adapter: String,
    pub scale: f32,
}

impl AdapterActivation {
    pub fn new(adapter: impl Into<String>, scale: f32) -> Self {
        Self {
            adapter: adapter.into(),
            scale,
        }
    }
}

/// Adapter composition for each row of the current batch, in row order.
///
/// Rows are positional. The runtime associates a batch row with a request
/// through its own private request table; no scheduler slot ID or request epoch
/// is serialized into metadata or carried through this type.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct AdapterSelection {
    /// Immutable composition per batch row, indexed by row position.
    pub rows: Vec<Vec<AdapterActivation>>,
}

impl AdapterSelection {
    /// Append the composition for the next batch row.
    pub fn with_row(mut self, adapters: impl IntoIterator<Item = AdapterActivation>) -> Self {
        self.rows.push(adapters.into_iter().collect());
        self
    }

    pub(super) fn bind_inputs(
        &self,
        service: &AdapterServiceContract,
        cache: &AdapterCache,
    ) -> anyhow::Result<HashMap<String, Value>> {
        anyhow::ensure!(
            !self.rows.is_empty(),
            "adapter selection needs at least one request row"
        );
        let ports = service.selection.workflow_ports().context("workflow adapter selection requires kind: workflow_ports; Native request selections must be bound by the admitted Native adapter service")?;
        let width = ports.max_adapters;
        let slots = self
            .rows
            .len()
            .checked_mul(width)
            .context("adapter selection dimensions overflow; reduce batch size")?;
        let bytes = slots
            .checked_mul(12)
            .and_then(|n| {
                self.rows
                    .len()
                    .checked_mul(9)
                    .and_then(|rows| n.checked_add(rows))
            })
            .context("adapter selection byte count overflow")?;
        let lease = Arc::new(cache.reserve(u64::try_from(bytes)?, Holder::Activations)?);
        let mut ids = vec![-1_i64; slots];
        let mut scales = vec![0_f32; slots];
        let mut counts = Vec::with_capacity(self.rows.len());
        for (row, activations) in self.rows.iter().enumerate() {
            anyhow::ensure!(
                activations.len() <= width,
                "adapter row {row} selects {} adapters, exceeding adapters.selection.max_adapters={width}",
                activations.len()
            );
            let mut seen = std::collections::HashSet::new();
            for (slot, activation) in activations.iter().enumerate() {
                anyhow::ensure!(
                    activation.scale.is_finite(),
                    "adapter '{}' scale must be finite",
                    activation.adapter
                );
                anyhow::ensure!(
                    seen.insert(&activation.adapter),
                    "adapter row {row} contains duplicate adapter '{}'",
                    activation.adapter
                );
                let artifact = service.artifacts.get(&activation.adapter).with_context(||format!("adapter row {row} selects undeclared adapter '{}'; use the package's declared adapter aliases",activation.adapter))?;
                ids[row * width + slot] =
                    i64::try_from(artifact.index).context("declared adapter ID exceeds int64")?;
                scales[row * width + slot] = activation.scale;
            }
            counts.push(i64::try_from(activations.len())?);
        }
        let batch = i64::try_from(self.rows.len())?;
        let width = i64::try_from(width)?;
        let mut result = HashMap::from([
            (
                ports.segments.clone(),
                governed_value(
                    Value::from_vec_i64(ids, &[batch, width])?,
                    Arc::clone(&lease),
                )?,
            ),
            (
                ports.adapter_counts.clone(),
                governed_value(Value::from_vec_i64(counts, &[batch])?, Arc::clone(&lease))?,
            ),
            (
                ports.scales.clone(),
                governed_value(
                    Value::from_vec_f32(scales, &[batch, width])?,
                    Arc::clone(&lease),
                )?,
            ),
        ]);
        if let Some(active) = &ports.active {
            result.insert(
                active.clone(),
                governed_value(
                    Value::from_raw_bytes(
                        vec![1; self.rows.len()],
                        &[batch],
                        onnx_genai_model_io::DataType::Bool,
                    )?,
                    Arc::clone(&lease),
                )?,
            );
        }
        Ok(result)
    }
}

pub(super) fn selection_from_inputs(
    service: &AdapterServiceContract,
    values: &HashMap<String, Value>,
    batch_rows: usize,
) -> anyhow::Result<AdapterSelection> {
    let selection = service.selection.workflow_ports().context("workflow adapter tensor parsing requires selection.kind: workflow_ports; use an admitted Native request selector for kind: request")?;
    let max_adapters = selection.max_adapters;
    let segments = values
        .get(&selection.segments)
        .with_context(|| format!("adapter segments input '{}' is absent", selection.segments))?
        .to_vec_i64()
        .with_context(|| {
            format!(
                "adapter segments input '{}' must be int64",
                selection.segments
            )
        })?;
    let adapter_counts = values
        .get(&selection.adapter_counts)
        .with_context(|| {
            format!(
                "adapter counts input '{}' is absent",
                selection.adapter_counts
            )
        })?
        .to_vec_i64()
        .with_context(|| {
            format!(
                "adapter counts input '{}' must be int64",
                selection.adapter_counts
            )
        })?;
    let scales = values
        .get(&selection.scales)
        .with_context(|| format!("adapter scales input '{}' is absent", selection.scales))?
        .to_vec_f32()
        .with_context(|| {
            format!(
                "adapter scales input '{}' must be float32",
                selection.scales
            )
        })?;
    let expected_slots = batch_rows
        .checked_mul(max_adapters)
        .context("adapter selection shape overflows usize")?;
    anyhow::ensure!(
        segments.len() == expected_slots && scales.len() == expected_slots,
        "adapter segments and scales must each contain batch * max_adapters = {expected_slots} values"
    );
    anyhow::ensure!(
        adapter_counts.len() == batch_rows,
        "adapter counts has {} rows but the batch has {batch_rows}",
        adapter_counts.len()
    );
    let aliases = service
        .artifacts
        .iter()
        .map(|(alias, artifact)| (artifact.index as i64, alias.as_str()))
        .collect::<HashMap<_, _>>();
    let mut rows = Vec::with_capacity(batch_rows);
    for (physical_row, declared_count) in adapter_counts.iter().enumerate().take(batch_rows) {
        let count = usize::try_from(*declared_count).with_context(|| {
            format!("adapter count for row {physical_row} must be non-negative")
        })?;
        anyhow::ensure!(
            count <= max_adapters,
            "adapter count {count} for row {physical_row} exceeds max_adapters {max_adapters}"
        );
        let mut activations = Vec::with_capacity(count);
        for slot in 0..max_adapters {
            let offset = physical_row * max_adapters + slot;
            if slot < count {
                let id = segments[offset];
                let alias = aliases.get(&id).with_context(|| {
                    format!("adapter ID {id} for row {physical_row} slot {slot} is undeclared")
                })?;
                activations.push(AdapterActivation::new(*alias, scales[offset]));
            } else {
                anyhow::ensure!(
                    segments[offset] == -1 && scales[offset] == 0.0,
                    "unused adapter slot {slot} for row {physical_row} must be padded with ID -1 and scale 0"
                );
            }
        }
        rows.push(activations);
    }
    Ok(AdapterSelection { rows })
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct AdapterLifecycleDiagnostic {
    pub loads: u64,
    pub cache_hits: u64,
    pub evictions: u64,
    pub reloads: u64,
    pub capture_invalidations: u64,
    pub plan_variants: usize,
    pub replayed_plans: u64,
    pub cached: Vec<String>,
    pub active_plan_key: Option<String>,
    pub capability: Option<String>,
    pub portable_fallback: bool,
}

/// Source normalization geometry. This deliberately carries no invented graph
/// node/output identity: executable topology proof belongs to its own catalogue.
#[derive(Debug, Clone)]
pub(super) struct AdapterTargetGeometry {
    pub id: Arc<str>,
    pub component: Arc<str>,
    pub initializer: Arc<str>,
    pub input_features: usize,
    pub output_features: usize,
    pub output_slice: Option<onnx_genai_metadata::LoraTargetSlice>,
}
impl From<&onnx_genai_metadata::LoraTargetDescriptor> for AdapterTargetGeometry {
    fn from(target: &onnx_genai_metadata::LoraTargetDescriptor) -> Self {
        Self {
            id: Arc::from(target.id.as_str()),
            component: Arc::from(target.component.as_str()),
            initializer: Arc::from(target.initializer.as_str()),
            input_features: target.input_features,
            output_features: target.output_features,
            output_slice: target.output_slice.clone(),
        }
    }
}

#[derive(Debug, Clone)]
pub(super) struct AdapterTargetWeights {
    pub input_features: usize,
    pub output_features: usize,
    pub output_offset: usize,
    pub output_width: usize,
    pub rank: usize,
    pub factor: f32,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
}

struct LoadedAdapter {
    targets: HashMap<Arc<str>, HashMap<Arc<str>, Vec<AdapterTargetWeights>>>,
    #[cfg(feature = "native-backend")]
    _catalogue: Option<Rc<discovery::NativeAdapterCatalogue>>,
    _lease: MemoryLease,
    source_identity: AdapterSourceIdentity,
    #[cfg(feature = "native-backend")]
    source_header_digest: Option<[u8; 32]>,
}

#[derive(Debug, Deserialize)]
struct JsonBundle {
    targets: HashMap<String, JsonTarget>,
}

#[derive(Debug, Deserialize)]
struct JsonTarget {
    a: Vec<f32>,
    b: Vec<f32>,
}

pub(crate) const DEFAULT_ADAPTER_CACHE_ENTRIES: usize = 16;

pub(super) struct AdapterCache {
    #[cfg(feature = "native-backend")]
    catalogue: Option<Rc<discovery::NativeAdapterCatalogue>>,
    entries: HashMap<String, LoadedAdapter>,
    authority: Option<Rc<dyn MemoryGovernor>>,
    max_entries: usize,
    lru: VecDeque<String>,
    previously_loaded: std::collections::HashSet<String>,
    plans: VecDeque<String>,
    diagnostic: AdapterLifecycleDiagnostic,
}

impl Default for AdapterCache {
    fn default() -> Self {
        Self {
            #[cfg(feature = "native-backend")]
            catalogue: None,
            entries: HashMap::new(),
            authority: None,
            max_entries: DEFAULT_ADAPTER_CACHE_ENTRIES,
            lru: VecDeque::new(),
            previously_loaded: std::collections::HashSet::new(),
            plans: VecDeque::new(),
            diagnostic: AdapterLifecycleDiagnostic::default(),
        }
    }
}

/// Resolved adapter composition for each batch row, in row order.
///
/// This is row-scoped native state, so it implements the mandatory
/// [`RowScopedState`] ABI: a scheduler that compacts the batch moves adapter
/// compositions with it, and a finished request releases its row.
#[derive(Debug, Clone, Default)]
pub(super) struct AdapterRunContext {
    pub rows: Vec<Vec<(String, f32)>>,
}

impl RowScopedState for AdapterRunContext {
    fn prepare_row_plan(&mut self, plan: &RowPlan) -> anyhow::Result<Box<dyn FnOnce() + '_>> {
        prepare_table_rows(&mut self.rows, plan)
    }

    fn rows(&self) -> usize {
        self.rows.len()
    }

    fn compact(&mut self, selection: &[usize]) -> anyhow::Result<()> {
        self.rows = gather_rows(&self.rows, selection).context("adapter run context compaction")?;
        Ok(())
    }

    fn release(&mut self, row: usize) -> anyhow::Result<()> {
        anyhow::ensure!(
            row < self.rows.len(),
            "cannot release adapter row {row}; only {} rows exist",
            self.rows.len()
        );
        self.rows.remove(row);
        Ok(())
    }
}

impl AdapterCache {
    pub(super) fn new(authority: Rc<dyn MemoryGovernor>) -> Self {
        Self {
            authority: Some(authority),
            ..Self::default()
        }
    }
    pub(super) fn with_max_entries(mut self, max_entries: usize) -> Self {
        self.max_entries = max_entries.max(1);
        self
    }

    pub(super) fn max_entries(&self) -> usize {
        self.max_entries
    }
    pub(super) fn reserve(&self, bytes: u64, holder: Holder) -> anyhow::Result<MemoryLease> {
        self.authority.as_deref().context("adapter execution has no host-memory authority; reload the package with its model governor")?
            .reserve(onnx_runtime_memory_api::Tier::Host,bytes,holder.role(),holder.id()).map_err(Into::into)
    }
    pub(super) fn projection_rank(
        &self,
        context: &AdapterRunContext,
        component: &str,
        parameter: &str,
    ) -> anyhow::Result<usize> {
        let mut rank = 0;
        for row in &context.rows {
            for (alias, _) in row {
                for target in self.targets(alias, component, parameter)? {
                    rank = rank.max(target.rank);
                }
            }
        }
        Ok(rank)
    }
    pub fn diagnostic(&self) -> AdapterLifecycleDiagnostic {
        let mut diagnostic = self.diagnostic.clone();
        diagnostic.cached = self.lru.iter().cloned().collect();
        diagnostic
    }

    pub fn prepare(
        &mut self,
        root: &Path,
        service: &AdapterServiceContract,
        selection: &AdapterSelection,
        active_rows: &[bool],
    ) -> anyhow::Result<AdapterRunContext> {
        if active_rows.len() != selection.rows.len() {
            anyhow::bail!(
                "adapter active mask has {} rows but the selection has {}",
                active_rows.len(),
                selection.rows.len()
            );
        }
        let requested = selection
            .rows
            .iter()
            .zip(active_rows)
            .filter(|(_, active)| **active)
            .flat_map(|(activations, _)| activations)
            .filter(|activation| activation.scale != 0.0)
            .map(|activation| activation.adapter.as_str())
            .collect::<std::collections::HashSet<_>>();
        if requested.len() > self.max_entries {
            anyhow::bail!(
                "request activates {} distinct adapters but the runtime adapter cache holds only {}; reduce simultaneous adapters or raise the runtime cache limit",
                requested.len(),
                self.max_entries
            );
        }
        let mut rows = Vec::with_capacity(selection.rows.len());
        let mut plan_parts = Vec::with_capacity(selection.rows.len());
        for (physical_row, row_selection) in selection.rows.iter().enumerate() {
            let activations = if active_rows[physical_row] {
                row_selection.clone()
            } else {
                Vec::new()
            };
            let mut resolved = Vec::with_capacity(activations.len());
            let mut row_key = Vec::with_capacity(activations.len());
            let mut row_adapters = std::collections::HashSet::new();
            for activation in activations {
                if !row_adapters.insert(activation.adapter.clone()) {
                    anyhow::bail!(
                        "adapter selection for batch row {physical_row} contains duplicate \
                         adapter '{}'",
                        activation.adapter
                    );
                }
                if !activation.scale.is_finite() {
                    anyhow::bail!(
                        "adapter '{}' scale {} for batch row {physical_row} must be finite",
                        activation.adapter,
                        activation.scale
                    );
                }
                let artifact = service
                    .artifacts
                    .get(&activation.adapter)
                    .with_context(|| {
                        format!(
                            "adapter selection for batch row {physical_row} references \
                             undeclared adapter '{}'",
                            activation.adapter
                        )
                    })?;
                if activation.scale == 0.0 {
                    continue;
                }
                self.ensure_loaded(root, service, &activation.adapter, artifact)?;
                let scale = activation.scale;
                if !scale.is_finite() {
                    anyhow::bail!(
                        "adapter '{}' effective scale {scale} for batch row {physical_row} must be finite",
                        activation.adapter
                    );
                }
                row_key.push((
                    activation.adapter.clone(),
                    scale.to_bits(),
                    self.entries
                        .get(&activation.adapter)
                        .map(|entry| entry.source_identity),
                ));
                resolved.push((activation.adapter, scale));
            }
            plan_parts.push(row_key);
            rows.push(resolved);
        }
        let plan_key = serde_json::to_string(&(&service.application_capability, plan_parts))?;
        if let Some(index) = self.plans.iter().position(|key| key == &plan_key) {
            self.diagnostic.replayed_plans += 1;
            self.plans.remove(index);
        } else if self.plans.len() >= self.max_entries {
            self.plans.pop_front();
        }
        self.plans.push_back(plan_key.clone());
        self.diagnostic.plan_variants = self.plans.len();
        self.diagnostic.active_plan_key = Some(plan_key.clone());
        self.diagnostic.capability = Some(service.application_capability.clone());
        self.diagnostic.portable_fallback = service.portable_fallback;
        Ok(AdapterRunContext { rows })
    }

    fn ensure_loaded(
        &mut self,
        root: &Path,
        service: &AdapterServiceContract,
        name: &str,
        artifact: &AdapterArtifact,
    ) -> anyhow::Result<()> {
        #[cfg(feature = "native-backend")]
        let catalogue_owner = self.catalogue.clone();
        #[cfg(feature = "native-backend")]
        let root = catalogue_owner
            .as_ref()
            .map_or(root, |catalogue| catalogue.source_root(name));
        if let Some(loaded) = self.entries.get(name) {
            #[cfg(feature = "native-backend")]
            if let Some(catalogue) = &self.catalogue {
                catalogue.verify_source(name, loaded)?;
            }
            #[cfg(feature = "native-backend")]
            let weight = match &self.catalogue {
                Some(catalogue) => catalogue.weight(name)?,
                None => select_portable_adapter_source(artifact)?,
            };
            #[cfg(not(feature = "native-backend"))]
            let weight = select_portable_adapter_source(artifact)?;
            match loaded.source_identity {
                AdapterSourceIdentity::Json => {}
                AdapterSourceIdentity::PeftConfig(expected) => {
                    let authority = self
                        .authority
                        .as_deref()
                        .context("PEFT cache requires host-memory authority")?;
                    let configuration = peft::configuration(root, weight, authority)?;
                    anyhow::ensure!(
                        content_digest(configuration.bytes()) == expected,
                        "PEFT adapter {name:?} configuration changed after loading; restore its immutable config or reload the package with a new adapter version before selecting it"
                    );
                }
                AdapterSourceIdentity::GgufContainer(expected) => {
                    gguf::verify_identity(
                        root,
                        weight,
                        expected,
                        self.authority
                            .as_deref()
                            .context("GGUF cache requires host-memory authority")?,
                    )?;
                }
            }
            self.diagnostic.cache_hits += 1;
            self.touch(name);
            return Ok(());
        }
        if self.entries.len() == self.max_entries
            && let Some(evicted) = self.lru.pop_front()
        {
            self.entries.remove(&evicted);
            self.diagnostic.evictions += 1;
            self.diagnostic.capture_invalidations += 1;
            self.plans.clear();
        }
        let authority=self.authority.as_deref().context("adapter weight cache has no host-memory authority; construct the runtime with its model governor")?;
        #[cfg(feature = "native-backend")]
        let loaded = if let Some(catalogue) = &self.catalogue {
            let mut loaded = load_adapter(
                root,
                &catalogue.geometry,
                artifact,
                AdapterBindings::Resolved(&catalogue.artifacts(name)?.bindings),
                catalogue.weight(name)?,
                authority,
            )?;
            catalogue.verify_source(name, &loaded)?;
            loaded._catalogue = Some(Rc::clone(catalogue));
            loaded
        } else {
            load_declared_adapter(root, service, artifact, authority)?
        };
        #[cfg(not(feature = "native-backend"))]
        let loaded = load_declared_adapter(root, service, artifact, authority)?;
        if !self.previously_loaded.insert(name.to_string()) {
            self.diagnostic.reloads += 1;
        }
        self.diagnostic.loads += 1;
        self.entries.insert(name.to_string(), loaded);
        self.lru.push_back(name.to_string());
        Ok(())
    }

    fn touch(&mut self, name: &str) {
        if let Some(index) = self.lru.iter().position(|candidate| candidate == name) {
            self.lru.remove(index);
        }
        self.lru.push_back(name.to_string());
    }

    pub fn targets(
        &self,
        adapter: &str,
        component: &str,
        parameter: &str,
    ) -> anyhow::Result<&[AdapterTargetWeights]> {
        let loaded = self
            .entries
            .get(adapter)
            .with_context(|| format!("adapter '{adapter}' is not loaded"))?;
        // An adapter may target only some declared projections. Missing patches
        // preserve the actual base output rather than inventing a zero result.
        Ok(loaded
            .targets
            .get(component)
            .and_then(|targets| targets.get(parameter))
            .map(Vec::as_slice)
            .unwrap_or(&[]))
    }
}

/// The tensor owns its host buffer and its credit together, including through aliases.
pub(super) fn governed_value(value: Value, lease: Arc<MemoryLease>) -> anyhow::Result<Value> {
    value.with_owner(lease).map_err(Into::into)
}

pub(super) struct ProjectionInputs<'a> {
    pub source: &'a [f32],
    pub base: &'a [f32],
    pub batch: usize,
    pub input_features: usize,
    pub output_features: usize,
}

pub(super) fn apply_parameter_overlay(
    cache: &AdapterCache,
    context: &AdapterRunContext,
    component: &str,
    parameter: &str,
    inputs: ProjectionInputs<'_>,
) -> anyhow::Result<(Vec<f32>, usize)> {
    let ProjectionInputs {
        source,
        base,
        batch,
        input_features,
        output_features,
    } = inputs;
    anyhow::ensure!(
        context.rows.len() == batch,
        "adapter selection has {} rows but projection has batch {batch}",
        context.rows.len()
    );
    anyhow::ensure!(
        batch.checked_mul(input_features) == Some(source.len()),
        "adapter activation shape does not match batch and input features"
    );
    anyhow::ensure!(
        batch.checked_mul(output_features) == Some(base.len()),
        "adapter base projection shape does not match batch and output features"
    );
    let mut result = base.to_vec();
    for (row, activations) in context.rows.iter().enumerate() {
        for (adapter, scale) in activations {
            for target in cache.targets(adapter, component, parameter)? {
                anyhow::ensure!(
                    target.input_features == input_features
                        && target.output_features == output_features,
                    "adapter '{adapter}' target '{component}.{parameter}' expects [{}, {}], got [{input_features}, {output_features}]",
                    target.input_features,
                    target.output_features
                );
                let factor = *scale * target.factor;
                anyhow::ensure!(
                    factor.is_finite(),
                    "adapter '{adapter}' scale times alpha/rank exceeds finite float32; reduce the requested scale"
                );
                let x = &source[row * input_features..(row + 1) * input_features];
                let mut low_rank = vec![0.0_f32; target.rank];
                for (rank, value) in low_rank.iter_mut().enumerate() {
                    for (feature, input) in x.iter().enumerate() {
                        *value += input * target.a[rank * input_features + feature];
                    }
                }
                for output in 0..target.output_width {
                    let mut delta = 0.0_f32;
                    for (rank, value) in low_rank.iter().enumerate() {
                        delta += target.b[output * target.rank + rank] * value;
                    }
                    result[row * output_features + target.output_offset + output] += factor * delta;
                }
            }
        }
    }
    Ok((result, output_features))
}

/// A sorted borrowed index uses exactly one admitted reference slot per graph
/// target, with no repeated source-name copies or unbounded hash-table sizing.
struct GeometryIndex<'a> {
    sorted: Vec<&'a AdapterTargetGeometry>,
    _lease: MemoryLease,
}
impl<'a> GeometryIndex<'a> {
    fn new(
        geometry: &'a [AdapterTargetGeometry],
        authority: &dyn MemoryGovernor,
    ) -> anyhow::Result<Self> {
        let bytes = geometry
            .len()
            .checked_mul(std::mem::size_of::<&AdapterTargetGeometry>())
            .context("adapter geometry index byte overflow")?;
        let lease = authority
            .reserve(
                onnx_runtime_memory_api::Tier::Host,
                u64::try_from(bytes)?,
                Holder::CpuDerivedWeights.role(),
                Holder::CpuDerivedWeights.id(),
            )
            .context("admit adapter geometry lookup index before allocation")?;
        let mut sorted = Vec::new();
        sorted
            .try_reserve_exact(geometry.len())
            .context("allocate admitted adapter geometry lookup index")?;
        sorted.extend(geometry);
        sorted.sort_unstable_by(|a, b| a.id.cmp(&b.id));
        anyhow::ensure!(
            !sorted.windows(2).any(|pair| pair[0].id == pair[1].id),
            "adapter geometry catalogue contains duplicate target identities; reload a catalogue with one proven matrix per target"
        );
        Ok(Self {
            sorted,
            _lease: lease,
        })
    }
    fn get(&self, id: &str) -> Option<&'a AdapterTargetGeometry> {
        self.sorted
            .binary_search_by(|target| target.id.as_ref().cmp(id))
            .ok()
            .map(|index| self.sorted[index])
    }
}

fn load_declared_adapter(
    root: &Path,
    service: &AdapterServiceContract,
    artifact: &AdapterArtifact,
    authority: &dyn MemoryGovernor,
) -> anyhow::Result<LoadedAdapter> {
    let descriptors = service.targets.explicit_manifest().context("workflow adapter loading requires an explicit target manifest; resolve runtime discovery through an admitted Native decoder")?;
    let bytes = descriptors
        .targets
        .iter()
        .try_fold(0usize, |n, target| {
            n.checked_add(target.id.len())
                .and_then(|n| n.checked_add(target.component.len()))
                .and_then(|n| n.checked_add(target.initializer.len()))
                .and_then(|n| {
                    n.checked_add(
                        std::mem::size_of::<AdapterTargetGeometry>()
                            + 6 * std::mem::size_of::<usize>(),
                    )
                })
        })
        .context("authored adapter geometry descriptor size overflow")?;
    let _geometry_lease = authority
        .reserve(
            onnx_runtime_memory_api::Tier::Host,
            u64::try_from(bytes)?,
            Holder::CpuDerivedWeights.role(),
            Holder::CpuDerivedWeights.id(),
        )
        .context("admit temporary authored adapter geometry before cloning its source names")?;
    let geometry = service.targets.explicit_manifest().context("workflow adapter loading requires an explicit target manifest; resolve runtime discovery through an admitted Native decoder")?.targets.iter().map(AdapterTargetGeometry::from).collect::<Vec<_>>();
    load_adapter(
        root,
        &geometry,
        artifact,
        AdapterBindings::Authored(&artifact.bindings),
        select_portable_adapter_source(artifact)?,
        authority,
    )
}

fn load_adapter(
    root: &Path,
    geometry: &[AdapterTargetGeometry],
    artifact: &AdapterArtifact,
    bindings: AdapterBindings<'_>,
    weight: &AdapterWeightArtifact,
    authority: &dyn MemoryGovernor,
) -> anyhow::Result<LoadedAdapter> {
    validate_portable_source(artifact, weight)?;
    let package_root = root
        .canonicalize()
        .with_context(|| format!("failed to resolve package root '{}'", root.display()))?;
    let path = root
        .join(&weight.location)
        .canonicalize()
        .with_context(|| {
            format!(
                "failed to resolve adapter artifact '{}'",
                root.join(&weight.location).display()
            )
        })?;
    if !path.starts_with(&package_root) {
        anyhow::bail!(
            "adapter artifact '{}' resolves outside package root '{}'",
            path.display(),
            package_root.display()
        );
    }
    let file = fs::File::open(&path)
        .with_context(|| format!("open adapter artifact '{}'", path.display()))?;
    let metadata = file
        .metadata()
        .context("inspect adapter artifact before bounded loading")?;
    anyhow::ensure!(
        metadata.is_file(),
        "adapter artifact '{}' must be a regular file",
        path.display()
    );
    let length = metadata.len();
    let transient = length
        .checked_mul(16)
        .context("adapter container staging size overflow; reduce the artifact")?;
    let _staging = authority
        .reserve(
            onnx_runtime_memory_api::Tier::Host,
            transient,
            Holder::CpuDerivedWeights.role(),
            Holder::CpuDerivedWeights.id(),
        )
        .with_context(|| {
            format!(
                "reserve adapter container parsing memory for '{}'",
                path.display()
            )
        })?;
    let geometry_index = GeometryIndex::new(geometry, authority)?;
    let mut live_bytes = 0_u64;
    for binding in bindings.iter() {
        let target = geometry_index.get(binding.target).with_context(|| {
            format!(
                "adapter binding targets undeclared projection '{}'",
                binding.target
            )
        })?;
        let rank = u64::try_from(binding.rank.unwrap_or(artifact.rank))?;
        let weights = u64::try_from(target.input_features)?
            .checked_add(u64::try_from(
                target
                    .output_slice
                    .as_ref()
                    .map_or(target.output_features, |slice| slice.width),
            )?)
            .and_then(|n| n.checked_mul(rank))
            .and_then(|n| n.checked_mul(4))
            .context("adapter target tensor byte count overflow")?;
        // Resolved names retain their already-funded catalogue owner. Authored
        // geometry owns fresh names, transferred into the loaded cache below.
        let names = if bindings.names_are_catalogue_owned() {
            512
        } else {
            u64::try_from(target.component.len())?
                .checked_add(u64::try_from(target.initializer.len())?)
                .and_then(|n| n.checked_add(512))
                .context("adapter target descriptor byte overflow")?
        };
        live_bytes = live_bytes
            .checked_add(weights)
            .and_then(|n| n.checked_add(names))
            .context("adapter weight cache size overflow")?;
    }
    let lease = authority
        .reserve(
            onnx_runtime_memory_api::Tier::Host,
            live_bytes,
            Holder::CpuDerivedWeights.role(),
            Holder::CpuDerivedWeights.id(),
        )
        .with_context(|| {
            format!(
                "reserve normalized adapter weights for {}@{}",
                artifact.identity, artifact.version
            )
        })?;
    use std::io::Read;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(
            usize::try_from(length)?
                .checked_add(1)
                .context("adapter file length overflow")?,
        )
        .context("allocate bounded adapter container input; free host memory and retry")?;
    file.take(
        length
            .checked_add(1)
            .context("adapter file length overflow")?,
    )
    .read_to_end(&mut bytes)
    .with_context(|| format!("read bounded adapter artifact '{}'", path.display()))?;
    anyhow::ensure!(
        bytes.len() as u64 == length,
        "adapter artifact '{}' changed size while loading; replace model artifacts atomically between loads",
        path.display()
    );
    let (mut bundles, source_identity) = match weight.format {
        AdapterWeightFormat::Json => {
            let bundle: JsonBundle = serde_json::from_slice(&bytes).with_context(|| {
                format!("adapter artifact '{}' is invalid JSON", path.display())
            })?;
            (bundle.targets, AdapterSourceIdentity::Json)
        }
        AdapterWeightFormat::HfPeft => {
            let (targets, identity) = peft::load(
                root,
                weight,
                artifact,
                bindings,
                &geometry_index,
                &bytes,
                authority,
            )?;
            (targets, AdapterSourceIdentity::PeftConfig(identity))
        }
        AdapterWeightFormat::Gguf => {
            let targets = gguf::load(artifact, bindings, &geometry_index, weight, &bytes)?;
            (
                targets,
                AdapterSourceIdentity::GgufContainer(gguf::ContainerIdentity {
                    digest: content_digest(&bytes),
                    bytes: bytes.len() as u64,
                }),
            )
        }
        _ => unreachable!("supported artifact format selected above"),
    };
    let mut targets = HashMap::new();
    for binding in bindings.iter() {
        let target = geometry_index.get(binding.target).with_context(|| {
            format!(
                "adapter {}@{} binding references undeclared target '{}'",
                artifact.identity, artifact.version, binding.target
            )
        })?;
        let tensors = bundles.get(binding.weight_key).with_context(|| {
            format!(
                "adapter {}@{} artifact has no target key '{}'",
                artifact.identity, artifact.version, binding.weight_key
            )
        })?;
        let rank = binding.rank.unwrap_or(artifact.rank);
        let alpha = binding.alpha.unwrap_or(artifact.alpha);
        let expected_a = rank
            .checked_mul(target.input_features)
            .context("adapter A tensor size overflow")?;
        let output_offset = target.output_slice.as_ref().map_or(0, |slice| slice.offset);
        let output_width = target
            .output_slice
            .as_ref()
            .map_or(target.output_features, |slice| slice.width);
        anyhow::ensure!(
            output_offset
                .checked_add(output_width)
                .is_some_and(|end| end <= target.output_features),
            "adapter target output slice exceeds its declared projection width"
        );
        let expected_b = output_width
            .checked_mul(rank)
            .context("adapter B tensor size overflow")?;
        if tensors.a.len() != expected_a || tensors.b.len() != expected_b {
            anyhow::bail!(
                "adapter target '{}.{}' shape mismatch: A has {} values (expected {expected_a}), B has {} values (expected {expected_b})",
                target.component,
                target.initializer,
                tensors.a.len(),
                tensors.b.len()
            );
        }
        let factor = match &weight.scale_encoding {
            AdapterScaleEncoding::AlphaOverRank => (alpha / rank as f64) as f32,
            AdapterScaleEncoding::Baked => 1.0,
        };
        anyhow::ensure!(
            factor.is_finite()
                && factor != 0.0
                && tensors.a.iter().chain(&tensors.b).all(|n| n.is_finite()),
            "adapter target '{}.{}' contains non-finite weights or alpha/rank factor (including nonzero source scaling that underflows canonical F32); normalize representable finite tensors/scaling before loading",
            target.component,
            target.initializer
        );
        // Binary normalizers prove each saved factor pair is used exactly
        // once. Move that same backing into its retained owner rather than
        // allocating a second pair. JSON retains its documented repeated-key
        // binding behavior until its separate shared-use path is implemented.
        let JsonTarget { a, b } = if weight.format == AdapterWeightFormat::Json {
            JsonTarget {
                a: tensors.a.clone(),
                b: tensors.b.clone(),
            }
        } else {
            bundles.remove(binding.weight_key).with_context(|| format!(
                "adapter {}@{} source pair {:?} was already consumed; preserve unique exact binary bindings",
                artifact.identity, artifact.version, binding.weight_key
            ))?
        };
        targets
            .entry(target.component.clone())
            .or_insert_with(HashMap::new)
            .entry(target.initializer.clone())
            .or_insert_with(Vec::new)
            .push(AdapterTargetWeights {
                input_features: target.input_features,
                output_features: target.output_features,
                output_offset,
                output_width,
                rank,
                factor,
                a,
                b,
            });
    }
    #[cfg(feature = "native-backend")]
    let source_header_digest = if weight.format == AdapterWeightFormat::HfPeft {
        let prefix: [u8; 8] = bytes
            .get(..8)
            .context("PEFT loaded source has no header length")?
            .try_into()?;
        let end = usize::try_from(u64::from_le_bytes(prefix))?
            .checked_add(8)
            .context("PEFT loaded header length overflow")?;
        Some(content_digest(
            bytes
                .get(..end)
                .context("PEFT loaded header exceeds source length")?,
        ))
    } else if weight.format == AdapterWeightFormat::Gguf {
        Some(header_source::digest(&bytes)?)
    } else if weight.format == AdapterWeightFormat::Json {
        Some(content_digest(&bytes))
    } else {
        None
    };
    Ok(LoadedAdapter {
        targets,
        _lease: lease,
        source_identity,
        #[cfg(feature = "native-backend")]
        source_header_digest,
        #[cfg(feature = "native-backend")]
        _catalogue: None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_genai_metadata::{
        AdapterProvenance, AdapterScaleEncoding, AdapterSelectionContract, AdapterTargetBinding,
        AdapterTargetRequest, AdapterWeightArtifact, AdapterWorkflowSelectionPorts,
        LoraTargetDescriptor, LoraTargetManifest,
    };

    fn test_cache() -> AdapterCache {
        AdapterCache::new(Rc::new(onnx_runtime_memory_governor::LedgerGovernor::new(
            onnx_runtime_memory_governor::LeaseLedger::new(0, 1024 * 1024 * 1024, 0),
        )))
    }
    fn artifact(name: &str, location: &str, _bytes: &[u8]) -> AdapterArtifact {
        AdapterArtifact {
            index: usize::from(name == "blue"),
            identity: name.to_string(),
            version: "1".to_string(),
            rank: 1,
            alpha: 1.0,
            dtype: "float32".to_string(),
            weights: vec![AdapterWeightArtifact {
                location: location.to_string(),
                loader_capability: "onnx-genai.adapters.json@1".to_string(),
                config_location: None,
                scale_encoding: AdapterScaleEncoding::AlphaOverRank,
                format: AdapterWeightFormat::Json,
            }],
            bindings: vec![AdapterTargetBinding {
                target: "projection".to_string(),
                weight_key: "projection".to_string(),
                factor_storage: None,
                rank: None,
                alpha: None,
            }],
            provenance: Some(AdapterProvenance {
                producer: "synthetic-test".to_string(),
                source: None,
                revision: None,
            }),
        }
    }

    fn service_contract(red: &[u8], blue: &[u8], _max_entries: usize) -> AdapterServiceContract {
        AdapterServiceContract {
            targets: AdapterTargetRequest::Explicit {
                manifest: LoraTargetManifest {
                    targets: vec![LoraTargetDescriptor {
                        id: "projection".to_string(),
                        component: "decoder".to_string(),
                        initializer: "projection".to_string(),
                        layer_index: None,
                        node_name: "projection".to_string(),
                        output_name: "projection.output".to_string(),
                        activation_dtype: "float32".to_string(),
                        input_features: 2,
                        output_features: 2,
                        rank: Some(1),
                        alpha: Some(1.0),
                        output_slice: None,
                        graph_inputs: None,
                    }],
                },
            },
            selection: AdapterSelectionContract::WorkflowPorts(AdapterWorkflowSelectionPorts {
                segments: "request.adapter_segments".to_string(),
                adapter_counts: "request.adapter_counts".to_string(),
                scales: "request.adapter_scales".to_string(),
                active: None,
                max_adapters: 2,
            }),
            application_capability: "onnx-genai.adapters@1".to_string(),
            portable_fallback: true,
            artifacts: std::collections::BTreeMap::from([
                (
                    "red".to_string(),
                    artifact("red", "adapters/red/adapter.json", red),
                ),
                (
                    "blue".to_string(),
                    artifact("blue", "adapters/blue/adapter.json", blue),
                ),
            ]),
        }
    }

    #[test]
    fn sparse_bindings_and_multiple_fused_slices_preserve_other_outputs() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        for alias in ["red", "blue"] {
            fs::create_dir_all(root.path().join("adapters").join(alias))?;
        }
        let red =
            br#"{"targets":{"head":{"a":[1.0,0.0],"b":[2.0]},"tail":{"a":[1.0,0.0],"b":[3.0]}}}"#;
        let blue = br#"{"targets":{"other":{"a":[0.0,1.0],"b":[1.0,2.0,3.0]}}}"#;
        fs::write(root.path().join("adapters/red/adapter.json"), red)?;
        fs::write(root.path().join("adapters/blue/adapter.json"), blue)?;
        let mut service = service_contract(red, blue, 2);
        let target = &mut service
            .targets
            .explicit_manifest_mut()
            .expect("explicit fixture targets")
            .targets[0];
        target.output_features = 3;
        target.output_slice = Some(onnx_genai_metadata::LoraTargetSlice {
            role: "first".into(),
            offset: 0,
            width: 1,
            rank: None,
            alpha: None,
        });
        let mut tail = target.clone();
        tail.id = "tail".into();
        tail.output_slice.as_mut().unwrap().role = "last".into();
        tail.output_slice.as_mut().unwrap().offset = 2;
        let mut other = target.clone();
        other.id = "other".into();
        other.initializer = "other".into();
        other.node_name = "other".into();
        other.output_name = "other.output".into();
        other.output_slice = None;
        service
            .targets
            .explicit_manifest_mut()
            .expect("explicit fixture targets")
            .targets
            .extend([tail, other]);
        let artifact = service.artifacts.get_mut("red").unwrap();
        artifact.bindings[0].weight_key = "head".into();
        artifact.bindings.push(AdapterTargetBinding {
            target: "tail".into(),
            weight_key: "tail".into(),
            factor_storage: None,
            rank: None,
            alpha: None,
        });
        let artifact = service.artifacts.get_mut("blue").unwrap();
        artifact.bindings[0].target = "other".into();
        artifact.bindings[0].weight_key = "other".into();
        let mut cache = test_cache();
        let context = cache.prepare(
            root.path(),
            &service,
            &AdapterSelection::default().with_row([
                AdapterActivation::new("red", 1.0),
                AdapterActivation::new("blue", 1.0),
            ]),
            &[true],
        )?;
        let inputs = || ProjectionInputs {
            source: &[1.0, 2.0],
            base: &[12.0, 15.0, 18.0],
            batch: 1,
            input_features: 2,
            output_features: 3,
        };
        assert_eq!(
            apply_parameter_overlay(&cache, &context, "decoder", "projection", inputs())?.0,
            vec![14.0, 15.0, 21.0]
        );
        assert_eq!(
            apply_parameter_overlay(&cache, &context, "decoder", "other", inputs())?.0,
            vec![14.0, 19.0, 24.0]
        );
        Ok(())
    }

    #[test]
    fn composition_history_is_bounded_and_preserves_exact_float_scale_bits() -> anyhow::Result<()> {
        let root = tempfile::tempdir()?;
        fs::create_dir_all(root.path().join("adapters/red"))?;
        let data = br#"{"targets":{"projection":{"a":[1.0,0.0],"b":[1.0,2.0]}}}"#;
        fs::write(root.path().join("adapters/red/adapter.json"), data)?;
        let service = service_contract(data, data, 2);
        let mut cache = test_cache().with_max_entries(2);
        let small = 1e-9_f32;
        for scale in [small, f32::from_bits(small.to_bits() + 1)] {
            cache.prepare(
                root.path(),
                &service,
                &AdapterSelection::default().with_row([AdapterActivation::new("red", scale)]),
                &[true],
            )?;
        }
        assert_eq!(cache.diagnostic().replayed_plans, 0);
        for step in 1..32 {
            cache.prepare(
                root.path(),
                &service,
                &AdapterSelection::default().with_row([AdapterActivation::new("red", step as f32)]),
                &[true],
            )?;
        }
        assert_eq!(cache.diagnostic().plan_variants, 2);
        let mut cold = test_cache();
        fs::remove_file(root.path().join("adapters/red/adapter.json"))?;
        let disabled = cold.prepare(
            root.path(),
            &service,
            &AdapterSelection::default().with_row([AdapterActivation::new("red", 0.0)]),
            &[true],
        )?;
        assert!(disabled.rows[0].is_empty());
        assert_eq!(cold.diagnostic().loads, 0);
        Ok(())
    }

    #[test]
    fn governed_tensor_aliases_keep_host_credit_until_last_view() -> anyhow::Result<()> {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor};
        let ledger = LeaseLedger::new(0, 64, 0);
        let governor = LedgerGovernor::new(ledger);
        let lease = Arc::new(governor.reserve(
            Tier::Host,
            8,
            Holder::Activations.role(),
            Holder::Activations.id(),
        )?);
        let value = governed_value(Value::from_vec_f32(vec![2.0, 3.0], &[2])?, lease)?;
        let alias = value
            .try_alias_clone()
            .expect("governed tensors are shared views")?;
        drop(value);
        assert_eq!(governor.used(Tier::Host), 8);
        assert_eq!(alias.to_vec_f32()?, vec![2.0, 3.0]);
        drop(alias);
        assert_eq!(governor.used(Tier::Host), 0);
        Ok(())
    }
    #[test]
    fn adapter_weight_cache_reserves_and_releases_host_memory() -> anyhow::Result<()> {
        use onnx_runtime_memory_api::{MemoryError, Tier};
        use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor};
        let root = tempfile::tempdir()?;
        fs::create_dir_all(root.path().join("adapters/red"))?;
        let data = br#"{"targets":{"projection":{"a":[1.0,0.0],"b":[1.0,2.0]}}}"#;
        fs::write(root.path().join("adapters/red/adapter.json"), data)?;
        let service = service_contract(data, data, 2);
        let selection = AdapterSelection::default().with_row([AdapterActivation::new("red", 1.0)]);
        let governor = Rc::new(LedgerGovernor::new(LeaseLedger::new(0, 64, 0)));
        let mut cache = AdapterCache::new(governor.clone());
        let error = cache
            .prepare(root.path(), &service, &selection, &[true])
            .unwrap_err();
        assert!(error.downcast_ref::<MemoryError>().is_some(), "{error:#}");
        assert_eq!(governor.used(Tier::Host), 0);
        assert_eq!(cache.diagnostic().loads, 0);
        let governor = Rc::new(LedgerGovernor::new(LeaseLedger::new(0, 1024 * 1024, 0)));
        let mut cache = AdapterCache::new(governor.clone());
        cache.prepare(root.path(), &service, &selection, &[true])?;
        assert!(governor.used(Tier::Host) >= 16);
        drop(cache);
        assert_eq!(governor.used(Tier::Host), 0);
        Ok(())
    }

    #[test]
    fn overlay_uses_actual_non_identity_non_square_base_projection() -> anyhow::Result<()> {
        let red = br#"{"targets":{"projection":{"a":[1.0,0.0],"b":[1.0,2.0,3.0]}}}"#;
        let mut service = service_contract(red, red, 2);
        service
            .targets
            .explicit_manifest_mut()
            .expect("explicit fixture targets")
            .targets[0]
            .output_features = 3;
        let directory = tempfile::tempdir()?;
        let root = directory.path().to_path_buf();
        fs::create_dir_all(root.join("adapters/red"))?;
        fs::write(root.join("adapters/red/adapter.json"), red)?;
        let mut cache = test_cache();
        let context = cache.prepare(
            &root,
            &service,
            &AdapterSelection::default().with_row([AdapterActivation::new("red", 0.5)]),
            &[true],
        )?;
        // [1,2] * [[2,3,4],[5,6,7]] = [12,15,18], independently of LoRA.
        let input = ProjectionInputs {
            source: &[1.0, 2.0],
            base: &[12.0, 15.0, 18.0],
            batch: 1,
            input_features: 2,
            output_features: 3,
        };
        assert_eq!(
            apply_parameter_overlay(&cache, &context, "decoder", "projection", input)?.0,
            vec![12.5, 16.0, 19.5]
        );
        let empty = AdapterRunContext { rows: vec![vec![]] };
        let input = ProjectionInputs {
            source: &[1.0, 2.0],
            base: &[12.0, 15.0, 18.0],
            batch: 1,
            input_features: 2,
            output_features: 3,
        };
        assert_eq!(
            apply_parameter_overlay(&cache, &empty, "decoder", "projection", input)?.0,
            vec![12.0, 15.0, 18.0]
        );
        fs::remove_dir_all(root)?;
        Ok(())
    }

    #[test]
    fn one_artifact_supports_heterogeneous_target_rank_and_alpha() {
        let root = std::env::current_dir()
            .expect("current directory")
            .join("target")
            .join(format!("adapter-heterogeneous-rank-{}", std::process::id()));
        fs::create_dir_all(root.join("adapters/red")).expect("create adapter test directory");
        let red = br#"{"targets":{"projection":{"a":[1.0,0.0],"b":[1.0,2.0]},"projection_2":{"a":[1.0,0.0,0.0,1.0],"b":[1.0,0.0,0.0,1.0]}}}"#;
        let blue = br#"{"targets":{"projection":{"a":[0.0,1.0],"b":[3.0,4.0]}}}"#;
        fs::write(root.join("adapters/red/adapter.json"), red).expect("write adapter");

        let mut service = service_contract(red, blue, 1);
        service
            .targets
            .explicit_manifest_mut()
            .expect("explicit fixture targets")
            .targets[0]
            .alpha = Some(2.0);
        service
            .targets
            .explicit_manifest_mut()
            .expect("explicit fixture targets")
            .targets
            .push(LoraTargetDescriptor {
                id: "projection_2".to_string(),
                component: "decoder".to_string(),
                initializer: "projection_2".to_string(),
                layer_index: Some(1),
                node_name: "projection_2".to_string(),
                output_name: "projection_2.output".to_string(),
                activation_dtype: "float32".to_string(),
                input_features: 2,
                output_features: 2,
                rank: Some(2),
                alpha: Some(6.0),
                output_slice: None,
                graph_inputs: None,
            });
        let artifact = service.artifacts.get_mut("red").expect("red artifact");
        artifact.bindings[0].alpha = Some(2.0);
        artifact.bindings.push(AdapterTargetBinding {
            target: "projection_2".to_string(),
            weight_key: "projection_2".to_string(),
            factor_storage: None,
            rank: Some(2),
            alpha: Some(6.0),
        });

        let selection = AdapterSelection::default().with_row([AdapterActivation::new("red", 1.0)]);
        let mut cache = test_cache();
        let context = cache
            .prepare(&root, &service, &selection, &[true])
            .expect("load heterogeneous-rank artifact under one alias");
        let (rank_one, _) = apply_parameter_overlay(
            &cache,
            &context,
            "decoder",
            "projection",
            ProjectionInputs {
                source: &[1.0, 2.0],
                base: &[1.0, 2.0],
                batch: 1,
                input_features: 2,
                output_features: 2,
            },
        )
        .expect("apply rank-one target");
        let (rank_two, _) = apply_parameter_overlay(
            &cache,
            &context,
            "decoder",
            "projection_2",
            ProjectionInputs {
                source: &[1.0, 2.0],
                base: &[1.0, 2.0],
                batch: 1,
                input_features: 2,
                output_features: 2,
            },
        )
        .expect("apply rank-two target");
        assert_eq!(rank_one, vec![3.0, 6.0]);
        assert_eq!(rank_two, vec![4.0, 8.0]);

        fs::remove_dir_all(root).expect("remove adapter test directory");
    }

    #[test]
    fn heterogeneous_composition_compaction_and_cache_lifecycle() {
        let root = std::env::current_dir()
            .expect("current directory")
            .join("target")
            .join(format!("adapter-test-{}", std::process::id()));
        fs::create_dir_all(root.join("adapters/red")).expect("create red adapter test directory");
        fs::create_dir_all(root.join("adapters/blue")).expect("create blue adapter test directory");
        let red = br#"{"targets":{"projection":{"a":[1.0,0.0],"b":[1.0,2.0]}}}"#;
        let blue = br#"{"targets":{"projection":{"a":[0.0,1.0],"b":[3.0,4.0]}}}"#;
        fs::write(root.join("adapters/red/adapter.json"), red).expect("write red adapter");
        fs::write(root.join("adapters/blue/adapter.json"), blue).expect("write blue adapter");

        let service = service_contract(red, blue, 2);
        // Rows are positional: row 0 runs red, row 1 runs the base model, and
        // row 2 composes red and blue.
        let selection = AdapterSelection::default()
            .with_row([AdapterActivation::new("red", 1.0)])
            .with_row([])
            .with_row([
                AdapterActivation::new("red", 0.5),
                AdapterActivation::new("blue", 1.0),
            ]);
        let mut cache = test_cache();
        let context = cache
            .prepare(&root, &service, &selection, &[true, true, true])
            .expect("prepare heterogeneous adapters");
        let (output, width) = apply_parameter_overlay(
            &cache,
            &context,
            "decoder",
            "projection",
            ProjectionInputs {
                source: &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                base: &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                batch: 3,
                input_features: 2,
                output_features: 2,
            },
        )
        .expect("apply heterogeneous adapters");
        assert_eq!(width, 2);
        assert_eq!(output, vec![2.0, 4.0, 3.0, 4.0, 25.5, 35.0]);
        for (row, row_input, expected) in [
            (0, [1.0, 2.0], [2.0, 4.0]),
            (1, [3.0, 4.0], [3.0, 4.0]),
            (2, [5.0, 6.0], [25.5, 35.0]),
        ] {
            let isolated =
                AdapterSelection::default().with_row(selection.rows[row].iter().cloned());
            let single = cache
                .prepare(&root, &service, &isolated, &[true])
                .expect("prepare independent row");
            let (single_output, _) = apply_parameter_overlay(
                &cache,
                &single,
                "decoder",
                "projection",
                ProjectionInputs {
                    source: &row_input,
                    base: &row_input,
                    batch: 1,
                    input_features: 2,
                    output_features: 2,
                },
            )
            .expect("apply independent row");
            assert_eq!(single_output, expected);
        }

        let dynamic = AdapterSelection::default().with_row([AdapterActivation::new("red", 0.5)]);
        let dynamic_context = cache
            .prepare(&root, &service, &dynamic, &[true])
            .expect("prepare dynamic scale");
        let (dynamic_output, _) = apply_parameter_overlay(
            &cache,
            &dynamic_context,
            "decoder",
            "projection",
            ProjectionInputs {
                source: &[1.0, 2.0],
                base: &[1.0, 2.0],
                batch: 1,
                input_features: 2,
                output_features: 2,
            },
        )
        .expect("apply dynamic scale");
        assert_eq!(dynamic_output, vec![1.5, 3.0]);

        // Compaction is a positional permutation through the mandatory
        // RowScopedState ABI: no adapter identity is ever serialized, and the
        // composition follows its row to the new position.
        let mut compacted = context.clone();
        compacted
            .compact(&[2, 0])
            .expect("compaction keeps each row's composition");
        let (compacted_output, _) = apply_parameter_overlay(
            &cache,
            &compacted,
            "decoder",
            "projection",
            ProjectionInputs {
                source: &[5.0, 6.0, 1.0, 2.0],
                base: &[5.0, 6.0, 1.0, 2.0],
                batch: 2,
                input_features: 2,
                output_features: 2,
            },
        )
        .expect("apply compacted adapters");
        assert_eq!(compacted_output, vec![25.5, 35.0, 2.0, 4.0]);

        // Releasing a finished row leaves the survivors in order.
        let mut released = context.clone();
        released.release(1).expect("release the base row");
        assert_eq!(released.rows(), 2);
        let (released_output, _) = apply_parameter_overlay(
            &cache,
            &released,
            "decoder",
            "projection",
            ProjectionInputs {
                source: &[1.0, 2.0, 5.0, 6.0],
                base: &[1.0, 2.0, 5.0, 6.0],
                batch: 2,
                input_features: 2,
                output_features: 2,
            },
        )
        .expect("apply after release");
        assert_eq!(released_output, vec![2.0, 4.0, 25.5, 35.0]);

        let mut inactive_cache = test_cache();
        let inactive_selection =
            AdapterSelection::default().with_row([AdapterActivation::new("red", 1.0)]);
        let inactive = inactive_cache
            .prepare(&root, &service, &inactive_selection, &[false])
            .expect("prepare inactive adapter row");
        let (inactive_output, _) = apply_parameter_overlay(
            &inactive_cache,
            &inactive,
            "decoder",
            "projection",
            ProjectionInputs {
                source: &[1.0, 2.0],
                base: &[1.0, 2.0],
                batch: 1,
                input_features: 2,
                output_features: 2,
            },
        )
        .expect("inactive row uses immutable base");
        assert_eq!(inactive_output, vec![1.0, 2.0]);
        assert_eq!(inactive_cache.diagnostic().loads, 0);

        let duplicate = AdapterSelection::default().with_row([
            AdapterActivation::new("red", 1.0),
            AdapterActivation::new("red", 0.5),
        ]);
        let error = cache
            .prepare(&root, &service, &duplicate, &[true])
            .expect_err("duplicate row adapter must fail");
        assert!(error.to_string().contains("duplicate adapter"));

        // A one-entry cache evicts, reloads, and invalidates captured plan variants.
        let service = service_contract(red, blue, 1);
        let mut cache = test_cache().with_max_entries(1);
        for adapter in ["red", "blue", "red"] {
            let selection =
                AdapterSelection::default().with_row([AdapterActivation::new(adapter, 1.0)]);
            cache
                .prepare(&root, &service, &selection, &[true])
                .expect("prepare adapter lifecycle request");
        }
        let diagnostic = cache.diagnostic();
        assert_eq!(diagnostic.loads, 3);
        assert_eq!(diagnostic.evictions, 2);
        assert_eq!(diagnostic.reloads, 1);
        assert_eq!(diagnostic.capture_invalidations, 2);

        fs::remove_dir_all(root).expect("remove adapter test directory");
    }

    #[test]
    fn wire_selection_is_strict_ordered_ssa() {
        let red = br#"{"targets":{"projection":{"a":[1.0,0.0],"b":[1.0,2.0]}}}"#;
        let blue = br#"{"targets":{"projection":{"a":[0.0,1.0],"b":[3.0,4.0]}}}"#;
        let service = service_contract(red, blue, 2);
        let values = HashMap::from([
            (
                "request.adapter_segments".to_string(),
                Value::from_slice_i64(&[0, -1, 1, 0], &[2, 2]).expect("adapter IDs"),
            ),
            (
                "request.adapter_counts".to_string(),
                Value::from_slice_i64(&[1, 2], &[2]).expect("adapter counts"),
            ),
            (
                "request.adapter_scales".to_string(),
                Value::from_slice_f32(&[0.5, 0.0, 1.0, -0.25], &[2, 2]).expect("adapter scales"),
            ),
        ]);
        let selection = selection_from_inputs(&service, &values, 2).expect("selection");
        assert_eq!(selection.rows[0], [AdapterActivation::new("red", 0.5)]);
        assert_eq!(
            selection.rows[1],
            [
                AdapterActivation::new("blue", 1.0),
                AdapterActivation::new("red", -0.25),
            ]
        );

        let invalid_padding = HashMap::from([
            (
                "request.adapter_segments".to_string(),
                Value::from_slice_i64(&[0, 1], &[1, 2]).expect("adapter IDs"),
            ),
            (
                "request.adapter_counts".to_string(),
                Value::from_slice_i64(&[1], &[1]).expect("adapter counts"),
            ),
            (
                "request.adapter_scales".to_string(),
                Value::from_slice_f32(&[1.0, 0.0], &[1, 2]).expect("adapter scales"),
            ),
        ]);
        let error = selection_from_inputs(&service, &invalid_padding, 1)
            .expect_err("non-canonical padding must fail");
        assert!(error.to_string().contains("must be padded with ID -1"));
    }

    #[test]
    fn artifact_replacement_is_allowed_but_shape_is_enforced() {
        let root = std::env::current_dir()
            .expect("current directory")
            .join("target")
            .join(format!("adapter-invalid-test-{}", std::process::id()));
        fs::create_dir_all(root.join("adapters/red")).expect("create red adapter test directory");
        fs::create_dir_all(root.join("adapters/blue")).expect("create blue adapter test directory");
        let valid = br#"{"targets":{"projection":{"a":[1.0,0.0],"b":[1.0,2.0]}}}"#;
        let replacement =
            br#"{ "targets": { "projection": { "a": [1.0, 0.0], "b": [1.0, 2.0] } } }"#;
        fs::write(root.join("adapters/red/adapter.json"), replacement)
            .expect("write replacement adapter");
        fs::write(root.join("adapters/blue/adapter.json"), valid).expect("write blue adapter");
        let service = service_contract(valid, valid, 2);
        let selection = AdapterSelection::default().with_row([AdapterActivation::new("red", 1.0)]);
        test_cache()
            .prepare(&root, &service, &selection, &[true])
            .expect("semantically compatible replacement bytes must load");

        let malformed = br#"{"targets":{"projection":{"a":[1.0],"b":[1.0,2.0]}}}"#;
        fs::write(root.join("adapters/red/adapter.json"), malformed)
            .expect("write malformed adapter");
        let service = service_contract(malformed, valid, 2);
        let error = test_cache()
            .prepare(&root, &service, &selection, &[true])
            .expect_err("shape mismatch must fail");
        assert!(error.to_string().contains("shape mismatch"));
        fs::remove_dir_all(root).expect("remove adapter test directory");
    }
    #[test]
    fn native_discovery_intent_cannot_be_workflow_service_authority() {
        let mut service = service_contract(b"{}", b"{}", 2);
        assert!(WorkflowAdapterService::admit(service.clone()).is_ok());
        service.targets = onnx_genai_metadata::AdapterTargetRequest::Discover {
            component: "actual.decoder".into(),
            source_identity:
                onnx_genai_metadata::AdapterSourceParameterIdentity::ExactInitializerNames,
            source_storage: onnx_genai_metadata::AdapterSourceParameterStorage::InOut,
        };
        service.selection =
            onnx_genai_metadata::AdapterSelectionContract::Request { max_adapters: 2 };
        let error = WorkflowAdapterService::admit(service)
            .err()
            .expect("unresolved intent must not mint workflow authority");
        assert!(
            error
                .to_string()
                .contains("unresolved Native targets.kind: discover"),
            "{error:#}"
        );
    }
    #[cfg(feature = "native-backend")]
    #[test]
    fn unresolved_discovery_workflow_is_rejected_before_loading_a_real_decoder() {
        mod fixture {
            include!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../../tests/fixtures/build_automatic_lora_decoder.rs"
            ));
        }
        let root = tempfile::tempdir().unwrap();
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/tiny-llm");
        let tokens = fixture::build(root.path(), &source).unwrap();
        assert_ne!(tokens.positive, tokens.negative);
        let error = crate::pipeline::WorkflowRuntime::from_dir_with_session_options(
            root.path(),
            crate::EngineConfig {
                decode_backend: crate::EngineDecodeBackend::Native,
                native_device: Some(crate::NativeDecodeDevice::Cpu),
                ..Default::default()
            },
            onnx_genai_ort::SessionOptions::default(),
        )
        .err()
        .expect("raw workflow must not advertise unresolved Native discovery intent");
        assert!(
            format!("{error:#}").contains("unresolved Native targets.kind: discover"),
            "{error:#}"
        );
    }
    #[test]
    fn canonical_adapter_scale_refuses_nonzero_f64_underflow_without_cache_credit_leak()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::Tier;
        use onnx_runtime_memory_governor::{LeaseLedger, LedgerGovernor};
        let root = tempfile::tempdir()?;
        fs::create_dir_all(root.path().join("adapters/red"))?;
        let data = br#"{"targets":{"projection":{"a":[1.0,0.0],"b":[1.0,2.0]}}}"#;
        fs::write(root.path().join("adapters/red/adapter.json"), data)?;
        let mut service = service_contract(data, data, 2);
        service.artifacts.get_mut("red").unwrap().alpha = f64::MIN_POSITIVE;
        let authority = Rc::new(LedgerGovernor::new(LeaseLedger::new(0, 1024 * 1024, 0)));
        let mut cache = AdapterCache::new(authority.clone());
        let selection = AdapterSelection::default().with_row([AdapterActivation::new("red", 1.0)]);
        let error = cache
            .prepare(root.path(), &service, &selection, &[true])
            .unwrap_err();
        assert!(
            format!("{error:#}").contains("underflows canonical F32"),
            "{error:#}"
        );
        assert_eq!(authority.used(Tier::Host), 0);
        assert_eq!(cache.diagnostic().loads, 0);
        service.artifacts.get_mut("red").unwrap().alpha = 1.0;
        cache.prepare(root.path(), &service, &selection, &[true])?;
        assert_eq!(cache.diagnostic().loads, 1);
        drop(cache);
        assert_eq!(authority.used(Tier::Host), 0);
        Ok(())
    }
}
