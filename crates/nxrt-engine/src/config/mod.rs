//! Public generation API types and configuration.

mod ngram_map;
mod ngram_mod;
pub use ngram_map::{
    NgramDraftWidth, NgramKeyWidth, NgramMapConfig, NgramMapKind, NgramMapMinHits,
};
pub use ngram_mod::{
    NgramModConfig, NgramModMatchWidth, NgramModMaximumDraft, NgramModMinimumDraft,
};

use crate::logits::{LogitBias, StopSequence, TokenId};
use anyhow::Context as _;
use nxrt_kv::{CachePriority, DEFAULT_CHUNK_SIZE, KvDType, LocalTieredConfig, SequenceId};
use nxrt_metadata::{GenerationContract, GenerationDefaults};
use nxrt_model_io::gguf_source::GgufSourceSelection;
use nxrt_ort::{Eagle3DraftKvMode, MtpDraftKvMode};
use nxrt_scheduler::{Priority, ResourceLimit, ResourceLimits, SchedulerConfig};
use serde::Deserialize;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// Error returned when a user-facing resource limit cannot be parsed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "invalid resource limit {input:?}: {reason}; use a byte count (for example 8589934592), \
     a binary/decimal byte string (for example 8GiB or 8GB), a fraction in [0, 1] \
     (for example 0.9), or \"auto\""
)]
pub struct LimitParseError {
    input: String,
    reason: String,
}

/// Parse a user-facing resource ceiling.
///
/// Integers without a suffix are bytes. Decimal values without a suffix are
/// fractions, while suffixed values may be integral or decimal byte quantities.
pub fn parse_resource_limit(input: &str) -> Result<ResourceLimit, LimitParseError> {
    let input = input.trim();
    if input.eq_ignore_ascii_case("auto") {
        return Ok(ResourceLimit::Auto);
    }
    if let Ok(bytes) = input.parse::<u64>() {
        return Ok(ResourceLimit::Bytes(bytes));
    }

    let unit_start = input
        .find(|character: char| character.is_ascii_alphabetic())
        .unwrap_or(input.len());
    let (number, unit) = input.split_at(unit_start);
    if unit.is_empty() {
        let fraction = number.parse::<f64>().map_err(|_| {
            limit_error(
                input,
                "the value is neither an integer byte count nor a numeric fraction",
            )
        })?;
        if !fraction.is_finite() || !(0.0..=1.0).contains(&fraction) {
            return Err(limit_error(
                input,
                "a unitless decimal is a fraction, but this value is outside [0, 1]",
            ));
        }
        return Ok(ResourceLimit::Fraction(fraction as f32));
    }

    let multiplier = match unit.to_ascii_uppercase().as_str() {
        "KIB" => 1_u64 << 10,
        "MIB" => 1_u64 << 20,
        "GIB" => 1_u64 << 30,
        "KB" => 1_000,
        "MB" => 1_000_000,
        "GB" => 1_000_000_000,
        _ => {
            return Err(limit_error(
                input,
                format!("the unit {unit:?} is not supported"),
            ));
        }
    };
    if number.chars().all(|character| character.is_ascii_digit()) {
        let quantity = number.parse::<u64>().map_err(|_| {
            limit_error(
                input,
                format!("the integral byte quantity {number:?} does not fit in u64"),
            )
        })?;
        let bytes = quantity.checked_mul(multiplier).ok_or_else(|| {
            limit_error(
                input,
                format!(
                    "multiplying {quantity} by the {unit} unit size ({multiplier} bytes) \
                     overflows u64; use a smaller byte quantity or a smaller unit"
                ),
            )
        })?;
        return Ok(ResourceLimit::Bytes(bytes));
    }
    let quantity = number.parse::<f64>().map_err(|_| {
        limit_error(
            input,
            format!("the numeric part {number:?} is not a valid non-negative number"),
        )
    })?;
    let bytes = quantity * multiplier as f64;
    if !quantity.is_finite() || quantity < 0.0 || !bytes.is_finite() || bytes >= u64::MAX as f64 {
        return Err(limit_error(
            input,
            "the byte quantity is negative, non-finite, or exceeds u64",
        ));
    }
    Ok(ResourceLimit::Bytes(bytes.round() as u64))
}

fn limit_error(input: impl Into<String>, reason: impl Into<String>) -> LimitParseError {
    LimitParseError {
        input: input.into(),
        reason: reason.into(),
    }
}

/// Error returned while decoding the resource-governor YAML surface.
#[non_exhaustive]
#[derive(Debug, thiserror::Error)]
pub enum EngineConfigError {
    #[error("failed to parse engine YAML resource limits: {0}; check serving.memory.limits syntax")]
    Yaml(#[from] serde_yaml::Error),
    #[error("failed to parse serving.memory.limits.{field}: {source}")]
    Limit {
        field: &'static str,
        #[source]
        source: LimitParseError,
    },
    #[error("failed to parse serving.memory.weights.device_policy: {source}")]
    DevicePolicy {
        #[source]
        source: DevicePolicyParseError,
    },
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum LimitValue {
    String(String),
    Integer(u64),
    Float(f64),
}

impl LimitValue {
    fn parse(self, field: &'static str) -> Result<ResourceLimit, EngineConfigError> {
        let parsed = match self {
            Self::String(value) => parse_resource_limit(&value),
            Self::Integer(value) => Ok(ResourceLimit::Bytes(value)),
            Self::Float(value) if value.is_finite() && (0.0..=1.0).contains(&value) => {
                Ok(ResourceLimit::Fraction(value as f32))
            }
            Self::Float(value) => Err(limit_error(
                value.to_string(),
                "a YAML floating-point limit is a fraction, but this value is outside [0, 1]",
            )),
        };
        parsed.map_err(|source| EngineConfigError::Limit { field, source })
    }
}

#[derive(Debug, Default, Deserialize)]
struct LimitsYaml {
    vram_limit: Option<LimitValue>,
    host_ram_limit: Option<LimitValue>,
    disk_spill_limit: Option<LimitValue>,
    os_memory_reserve: Option<LimitValue>,
    #[serde(default)]
    allow_runtime_override: bool,
}

#[derive(Debug, Default, Deserialize)]
struct MemoryYaml {
    #[serde(default)]
    limits: LimitsYaml,
    #[serde(default)]
    weights: WeightsYaml,
}

#[derive(Debug, Default, Deserialize)]
struct WeightsYaml {
    device_policy: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct ServingYaml {
    #[serde(default)]
    memory: MemoryYaml,
}

#[derive(Debug, Default, Deserialize)]
struct EngineConfigYaml {
    #[serde(default)]
    serving: ServingYaml,
}

mod request_response;
mod speculative;
pub use request_response::*;
pub(crate) use speculative::validate_resolved_mtp_config;
pub use speculative::*;

/// Identifier for a persistent generation session.
pub type SessionId = SequenceId;

/// Absolute logical token coordinate within a persistent session.
///
/// A position does not identify a session, its history, or a committed workflow
/// invocation. Equal positions can describe different states, and a position
/// alone does not establish that its owner can rewind to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct SessionPosition(usize);

impl SessionPosition {
    /// Construct an absolute logical token position.
    pub const fn new(position: usize) -> Self {
        Self(position)
    }

    /// Raw zero-based token boundary.
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Relative logical-token rewind distance for a persistent session.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub struct RewindTokenCount(usize);

impl RewindTokenCount {
    /// Construct a rewind distance.
    pub const fn new(tokens: usize) -> Self {
        Self(tokens)
    }

    /// Raw token count to rewind.
    pub const fn get(self) -> usize {
        self.0
    }
}

/// Distributed KV connector backend selection (DESIGN §38, K3).
///
/// Model-agnostic by construction: a backend carries only its own generic
/// settings, never per-model branches. `Null` is the default and reproduces the
/// engine's in-process-only prefix reuse exactly.
#[derive(Debug, Clone, Default)]
pub enum KvConnectorBackend {
    /// No external connector: KV lives only in the local paged cache.
    #[default]
    Null,
    /// Single-node tiered (GPU→CPU, optional disk) connector.
    LocalTiered(LocalTieredConfig),
}

/// Isolation policy for reusable connector state.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum KvConnectorIsolation {
    /// Partition connector state by engine session. This is the safe default.
    #[default]
    Session,
    /// Permit reuse across sessions in one explicitly configured tenancy or
    /// reuse domain. The value is opaque and never interpreted.
    SharedDomain(String),
}

/// Generic configuration for wiring a [`KvCacheConnector`](nxrt_kv::KvCacheConnector)
/// into the engine (DESIGN §38, K3).
///
/// Every field is a backend-neutral parameter. `model_id` only namespaces cache
/// keys (opaque; never interpreted); when `None` the engine derives a stable id
/// from the model directory.
#[derive(Debug, Clone)]
pub struct KvConnectorConfig {
    /// Which connector backend to use. Defaults to [`KvConnectorBackend::Null`].
    pub backend: KvConnectorBackend,
    /// Opaque model identity used to namespace cache keys. `None` => derived
    /// from the model directory name.
    pub model_id: Option<String>,
    /// Runtime isolation boundary for reusable state.
    pub isolation: KvConnectorIsolation,
    /// Tokens per cached chunk for keying. `0` => [`DEFAULT_CHUNK_SIZE`].
    pub chunk_size: usize,
    /// Priority applied to chunks stored to the connector.
    pub store_priority: CachePriority,
    /// Estimated prefill recompute cost per token (ms), used as the
    /// fetch-vs-recompute baseline against a location's `estimated_load_ms`.
    pub recompute_ms_per_token: f64,
}

impl Default for KvConnectorConfig {
    fn default() -> Self {
        Self {
            backend: KvConnectorBackend::Null,
            model_id: None,
            isolation: KvConnectorIsolation::Session,
            chunk_size: DEFAULT_CHUNK_SIZE,
            store_priority: CachePriority::Session,
            recompute_ms_per_token: 0.05,
        }
    }
}

/// Model-execution backend selected for decoder generation.
#[non_exhaustive]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum EngineDecodeBackend {
    /// Use the native runtime for models containing native-only operators;
    /// otherwise use ONNX Runtime.
    Auto,
    /// Explicit ONNX Runtime reference backend for tests and comparisons.
    Ort,
    /// Always use the native runtime.
    #[default]
    Native,
}

impl EngineDecodeBackend {
    /// Canonical lowercase CLI/environment spelling for this backend.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ort => "ort",
            Self::Native => "native",
        }
    }
}

impl std::str::FromStr for EngineDecodeBackend {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "ort" => Ok(Self::Ort),
            "native" => Ok(Self::Native),
            _ => Err(format!(
                "invalid decode backend {value:?}; expected one of: auto, ort, native"
            )),
        }
    }
}

/// Resolve the persistent native decode batch extent.
///
/// An explicit `configured` value (such as `EngineConfig::native_decode_batch`
/// or `--max-batch`) takes precedence over `ONNX_GENAI_NATIVE_DECODE_BATCH`.
/// When neither is set, resolves to `1`. Zero is rejected from either source.
pub fn resolve_native_decode_batch(configured: Option<usize>) -> anyhow::Result<usize> {
    if let Some(batch) = configured {
        anyhow::ensure!(batch > 0, "native decode batch must be > 0, got 0");
        return Ok(batch);
    }
    match std::env::var("ONNX_GENAI_NATIVE_DECODE_BATCH") {
        Ok(raw) if !raw.trim().is_empty() => {
            let batch: usize = raw.trim().parse().map_err(|error| {
                anyhow::anyhow!(
                    "ONNX_GENAI_NATIVE_DECODE_BATCH must be a positive integer, got '{raw}': {error}"
                )
            })?;
            anyhow::ensure!(
                batch > 0,
                "ONNX_GENAI_NATIVE_DECODE_BATCH must be > 0, got 0"
            );
            Ok(batch)
        }
        _ => Ok(1),
    }
}

/// User-selected static weight placement policy.
///
/// This is deliberately a loud parse surface. A misspelled `gpu_layers` setting
/// used to be accepted by nobody and ignored by everybody, which is the exact
/// "documented but unreachable" failure mode this configuration prevents.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DevicePolicy {
    /// Let the engine use the governor-coordinated device weight budget.
    #[default]
    Auto,
    /// Keep planned layers on the host.
    Cpu,
    /// Compatibility override matching llama.cpp's `-ngl`: translate the layer
    /// prefix to bytes, then cap it by the governor's weight budget.
    GpuLayers(usize),
    /// Request a byte ceiling for static placement, still capped by the
    /// governor's coordinated weight budget.
    DeviceBytes(u64),
}

/// Error returned when `device_policy` cannot be parsed.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "invalid device_policy {input:?}: {reason}; use auto, cpu, gpu_layers:<N>, \
     or device_bytes:<SIZE>"
)]
pub struct DevicePolicyParseError {
    input: String,
    reason: String,
}

impl std::str::FromStr for DevicePolicy {
    type Err = DevicePolicyParseError;

    fn from_str(input: &str) -> Result<Self, Self::Err> {
        parse_device_policy(input)
    }
}

/// Parse the `serving.memory.weights.device_policy` value.
pub fn parse_device_policy(input: &str) -> Result<DevicePolicy, DevicePolicyParseError> {
    let input = input.trim();
    if input.eq_ignore_ascii_case("auto") {
        return Ok(DevicePolicy::Auto);
    }
    if input.eq_ignore_ascii_case("cpu") {
        return Ok(DevicePolicy::Cpu);
    }
    if let Some(value) = input.strip_prefix("gpu_layers:") {
        let layers = value.trim().parse::<usize>().map_err(|_| {
            device_policy_error(
                input,
                "gpu_layers requires a non-negative integer layer count",
            )
        })?;
        return Ok(DevicePolicy::GpuLayers(layers));
    }
    if let Some(value) = input.strip_prefix("device_bytes:") {
        let bytes = match parse_resource_limit(value).map_err(|error| {
            device_policy_error(
                input,
                format!("device_bytes has invalid size syntax: {error}"),
            )
        })? {
            ResourceLimit::Bytes(bytes) => bytes,
            ResourceLimit::Auto => {
                return Err(device_policy_error(
                    input,
                    "device_bytes requires an explicit size, not auto",
                ));
            }
            ResourceLimit::Fraction(_) => {
                return Err(device_policy_error(
                    input,
                    "device_bytes requires a byte size, not a fraction",
                ));
            }
        };
        return Ok(DevicePolicy::DeviceBytes(bytes));
    }
    Err(device_policy_error(
        input,
        "the value does not match any supported policy",
    ))
}

fn device_policy_error(
    input: impl Into<String>,
    reason: impl Into<String>,
) -> DevicePolicyParseError {
    DevicePolicyParseError {
        input: input.into(),
        reason: reason.into(),
    }
}

/// Profile-facing summary of the static weight placement computed at load.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightPlacementReport {
    pub coordinated_weight_budget_bytes: u64,
    pub effective_budget_bytes: u64,
    pub device_bytes: u64,
    pub host_bytes: u64,
    pub explanation: String,
}

/// Load-time memory strategy selected from graph/model evidence and overrides.
#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct MemoryStrategyPlan {
    /// Effective strategy selected for the current runtime. Policy construction
    /// must consume this value rather than resolving the same inputs again.
    pub strategy: MemoryStrategy,
    /// Unconditionally inferred strategy before the current activation gate or
    /// an explicit override is applied.
    pub inferred_strategy: MemoryStrategy,
    pub weight_access_pattern: WeightAccessPattern,
    pub total_weight_bytes: u64,
    /// Resident side-buffer bytes folded into [`Self::total_weight_bytes`] when
    /// admitted: the dequantized-f32 decode cache (#971) and/or the int4
    /// `accuracy_level == 0` MLAS SQNBit packed buffer (#1027), both held for the
    /// session beside the on-disk weights. Zero on backends/models that take
    /// neither native CPU path.
    pub resident_f32_cache_bytes: u64,
    /// Whether the plan admitted the resident side buffers above. When `false`
    /// the runtime declined them (expanded footprint over budget): the f32 cache
    /// dequantizes on the fly and the MLAS int4 route falls back to the borrowed
    /// zero-copy path, so only the on-disk weights are held (#971, #1027). Always
    /// `true` when [`Self::resident_f32_cache_bytes`] is zero.
    pub f32_weight_cache_admitted: bool,
    pub kv_bytes_per_token: Option<u64>,
    pub per_layer_weight_bytes: Vec<LayerWeightBytes>,
    pub resolved_device_budget_bytes: Option<u64>,
    pub fits_resolved_device_budget: Option<bool>,
    pub application: MemoryPolicyApplication,
    /// True when the backend can report the plan but cannot safely enforce
    /// weight residency with its current provider lifecycle.
    pub advisory_only: bool,
    pub decisions: Vec<MemoryStrategyDecision>,
}

impl MemoryStrategyPlan {
    pub fn unknown(
        total_weight_bytes: u64,
        kv_bytes_per_token: Option<u64>,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            strategy: MemoryStrategy::Unknown,
            inferred_strategy: MemoryStrategy::Unknown,
            weight_access_pattern: WeightAccessPattern::Unknown,
            total_weight_bytes,
            resident_f32_cache_bytes: 0,
            f32_weight_cache_admitted: true,
            kv_bytes_per_token,
            per_layer_weight_bytes: Vec::new(),
            resolved_device_budget_bytes: None,
            fits_resolved_device_budget: None,
            application: MemoryPolicyApplication::default(),
            advisory_only: true,
            decisions: vec![MemoryStrategyDecision::new(
                "strategy",
                "Unknown",
                DecisionSource::Unknown,
                reason,
                format!(
                    "total_weight_bytes={total_weight_bytes} kv_bytes_per_token={kv_bytes_per_token:?}"
                ),
            )],
        }
    }

    /// Concrete policy the runtime applies for this plan.
    ///
    /// The effective strategy remains authoritative: changing it changes
    /// whether paging is active instead of leaving behavior hidden in a
    /// separately resolved boolean.
    pub fn runtime_application(&self) -> MemoryPolicyApplication {
        let mut application = self.application.clone();
        application.weight_offload_enabled = match self.strategy {
            MemoryStrategy::FullResident => false,
            MemoryStrategy::DynamicWeightResidency | MemoryStrategy::MoeRoutingAware => true,
            MemoryStrategy::Compatibility | MemoryStrategy::Unknown => {
                self.application.weight_offload_enabled
            }
        };
        application
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum MemoryStrategy {
    Compatibility,
    FullResident,
    DynamicWeightResidency,
    MoeRoutingAware,
    Unknown,
}

/// Concrete policy fields derived from [`MemoryStrategyPlan::strategy`].
///
/// Native CUDA provider construction consumes this object directly. Keeping it
/// in the serialized plan makes the applied behavior and its evidence the same
/// source of truth.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct MemoryPolicyApplication {
    pub weight_offload_enabled: bool,
    pub device_budget_bytes: Option<u64>,
    pub scan_resistant_dense: bool,
    pub managed_no_spill: bool,
    pub managed_limit_bytes: Option<u64>,
    pub device_budget_is_override: bool,
    pub auto_enabled_from_vram_limit: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize)]
pub enum WeightAccessPattern {
    SequentialDense,
    MoeRouted,
    Iterative,
    Unknown,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct LayerWeightBytes {
    pub layer_index: usize,
    pub bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct MemoryStrategyDecision {
    pub field: &'static str,
    pub value: String,
    pub source: DecisionSource,
    /// Inferred value retained when an override or compatibility gate changes
    /// the effective value.
    pub inferred_value: Option<String>,
    pub reason: String,
    pub evidence: String,
}

impl MemoryStrategyDecision {
    pub fn new(
        field: &'static str,
        value: impl Into<String>,
        source: DecisionSource,
        reason: impl Into<String>,
        evidence: impl Into<String>,
    ) -> Self {
        Self {
            field,
            value: value.into(),
            source,
            inferred_value: None,
            reason: reason.into(),
            evidence: evidence.into(),
        }
    }

    pub fn with_inferred_value(mut self, inferred_value: impl Into<String>) -> Self {
        self.inferred_value = Some(inferred_value.into());
        self
    }
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub enum DecisionSource {
    Inference,
    ExplicitOverride,
    CompatibilityDefault,
    Unknown,
    /// The value could not be measured on this platform (e.g. no device-capacity
    /// query is available), so no number was resolved. Distinct from `Unknown`,
    /// which marks an inference the evidence could not decide (#947).
    Unavailable,
}

/// Operator policy for portable Native state files. Optional server features
/// must not prevent unrelated workflow/reference models from loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NativeStateFilePolicy {
    #[default]
    Disabled,
    WhenSupported,
    Required,
}

/// Deterministic dependent-crate test gate after an actual queue-admitted
/// Native batch. Absent from production feature sets and never substitutes
/// token output or physical execution.
#[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
#[derive(Clone)]
#[doc(hidden)]
pub struct NativeStreamTestGate(
    std::sync::Arc<dyn Fn(usize, NativeStreamTestCancellation) + Send + Sync>,
);
#[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
impl NativeStreamTestGate {
    pub fn new(gate: impl Fn(usize, NativeStreamTestCancellation) + Send + Sync + 'static) -> Self {
        Self(std::sync::Arc::new(gate))
    }
    pub(crate) fn after_batch(&self, count: usize, control: crate::pipeline::GenerationControl) {
        (self.0)(count, NativeStreamTestCancellation(control));
    }
}
#[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
impl std::fmt::Debug for NativeStreamTestGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("NativeStreamTestGate")
    }
}

/// Test-only observation of the real request cancellation probe. This handle
/// cannot synthesize cancellation or commit a generation.
#[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
#[derive(Clone, Debug)]
#[doc(hidden)]
pub struct NativeStreamTestCancellation(crate::pipeline::GenerationControl);
#[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
impl NativeStreamTestCancellation {
    pub fn observe(&self) -> anyhow::Result<bool> {
        self.0
            .observe(crate::pipeline::GenerationBoundary::BeforeOutputPublication)
    }
}

/// Dependent-crate test observation after actual interpreted provider output
/// is available and before canonical selection. It never substitutes logits,
/// tokens, physical execution or commit. Entirely absent from production builds.
#[cfg(feature = "workflow-test-support")]
#[derive(Clone)]
#[doc(hidden)]
pub struct WorkflowSelectionTestGate(
    std::sync::Arc<dyn Fn(usize, Option<WorkflowSelectionTestCancellation>) + Send + Sync>,
);
#[cfg(feature = "workflow-test-support")]
impl WorkflowSelectionTestGate {
    pub fn new(
        gate: impl Fn(usize, Option<WorkflowSelectionTestCancellation>) + Send + Sync + 'static,
    ) -> Self {
        Self(std::sync::Arc::new(gate))
    }
    pub(crate) fn before_selection(
        &self,
        step: usize,
        control: Option<crate::pipeline::GenerationControl>,
    ) {
        (self.0)(step, control.map(WorkflowSelectionTestCancellation));
    }
}
#[cfg(feature = "workflow-test-support")]
impl std::fmt::Debug for WorkflowSelectionTestGate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WorkflowSelectionTestGate")
    }
}

/// Read-only probe of the actual provisional workflow request's cancellation.
/// Its boundary differs from the direct Native committed-batch observation.
#[cfg(feature = "workflow-test-support")]
#[derive(Clone, Debug)]
#[doc(hidden)]
pub struct WorkflowSelectionTestCancellation(crate::pipeline::GenerationControl);
#[cfg(feature = "workflow-test-support")]
impl WorkflowSelectionTestCancellation {
    pub fn observe(&self) -> anyhow::Result<bool> {
        self.0
            .observe(crate::pipeline::GenerationBoundary::BeforeWorkflowNode)
    }
}

/// Actual invocation inputs captured at a successful provider boundary. This
/// test-only observation cannot replace inputs, outputs or selection.
#[cfg(feature = "workflow-test-support")]
#[derive(Clone, Debug)]
#[doc(hidden)]
pub struct WorkflowProviderTestExecution {
    pub component: String,
    pub input_shapes: std::collections::BTreeMap<String, Vec<i64>>,
}
#[cfg(feature = "workflow-test-support")]
#[derive(Clone)]
#[doc(hidden)]
pub struct WorkflowProviderTestObserver(
    std::sync::Arc<dyn Fn(WorkflowProviderTestExecution) + Send + Sync>,
);
#[cfg(feature = "workflow-test-support")]
impl WorkflowProviderTestObserver {
    pub fn new(observer: impl Fn(WorkflowProviderTestExecution) + Send + Sync + 'static) -> Self {
        Self(std::sync::Arc::new(observer))
    }
    pub(crate) fn completed(&self, event: WorkflowProviderTestExecution) {
        (self.0)(event);
    }
}
#[cfg(feature = "workflow-test-support")]
impl std::fmt::Debug for WorkflowProviderTestObserver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("WorkflowProviderTestObserver")
    }
}

/// Opaque container for feature-gated test instrumentation hooks on [`EngineConfig`].
///
/// Inner fields are crate-private; tests configure hooks via the `#[doc(hidden)]`
/// methods on [`EngineConfig`] (`set_workflow_selection_test_gate`,
/// `set_workflow_provider_test_observer`, `set_native_stream_test_gate`).
#[cfg(any(
    feature = "workflow-test-support",
    all(feature = "native-backend", any(test, feature = "test-output-staging"))
))]
#[derive(Debug, Clone, Default)]
#[doc(hidden)]
pub struct EngineTestHooks {
    #[cfg(feature = "workflow-test-support")]
    pub(crate) workflow_selection_test_gate: Option<WorkflowSelectionTestGate>,
    #[cfg(feature = "workflow-test-support")]
    pub(crate) workflow_provider_test_observer: Option<WorkflowProviderTestObserver>,
    #[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
    pub(crate) native_stream_test_gate: Option<NativeStreamTestGate>,
}

/// Engine configuration.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// Effective context ceiling. GGUF tasks construct their state bounds at
    /// min(source context, ceiling); authored ONNX keeps its physical storage
    /// unchanged and applies this ceiling only to logical requests.
    pub context_limit: Option<std::num::NonZeroUsize>,
    /// Explicit cold ONNX ingestion limits, shared by preflight and execution.
    pub onnx_load_limits: nxrt_loader::OnnxLoadLimits,
    /// Explicit cache/scratch policy for regular-file GGUF import. Disk authority remains in limits.
    pub gguf_import: crate::GgufImportPolicy,
    /// Explicit original vision GGUF companion. No model/marker name is inferred.
    pub mmproj: Option<GgufSourceSelection>,
    /// Ordered explicit startup LoRA files; source admission precedes publication.
    pub startup_lora: Vec<crate::StartupLoraAdapter>,
    /// Register and load startup files while initially selecting only base weights.
    pub startup_lora_init_without_apply: bool,
    /// Optional runtime ceiling on resident adapter entries in the LRU adapter
    /// cache (`None` uses the runtime default of 16 entries).
    pub adapter_cache_max_entries: Option<std::num::NonZeroUsize>,

    #[cfg(any(
        feature = "workflow-test-support",
        all(feature = "native-backend", any(test, feature = "test-output-staging"))
    ))]
    #[doc(hidden)]
    pub __test_hooks: EngineTestHooks,

    /// Native is the production default; ORT and Auto are explicit reference
    /// modes for tests and comparisons.
    /// Decoder execution backend. [`EngineDecodeBackend::Auto`] preserves ORT
    /// for existing models and selects native execution only when required.
    ///
    /// When this remains `Auto`, `ONNX_GENAI_BACKEND` may select `auto`, `ort`,
    /// or `native` instead. An explicit `Ort` or `Native` value always takes
    /// precedence over the environment variable.
    pub decode_backend: EngineDecodeBackend,
    /// Explicit authored model-package variant. Flat directories reject a selector.
    pub package_variant: Option<String>,
    /// Optional mixed execution policy for an immutable Native host decoder.
    #[cfg(feature = "native-backend")]
    pub host_placement: Option<std::sync::Arc<dyn crate::native_decode::HostPlacement>>,
    /// Optional Host prefill sibling for an immutable, fixed-state plugin decoder.
    #[cfg(feature = "native-backend")]
    pub host_prefill: Option<crate::native_decode::HostPrefill>,
    /// Share forward pressure across owners that compete for the same devices.
    #[cfg(feature = "native-backend")]
    pub prefill_load: Option<std::sync::Arc<crate::native_decode::PrefillParticipant>>,
    /// Optional layer partition competing with the whole fixed decoder.
    #[cfg(feature = "native-backend")]
    pub fixed_pipeline: Option<crate::engine::FixedPipeline>,
    /// Native decoder device override. `None` follows the execution provider in
    /// [`nxrt_ort::SessionOptions`], including `ONNX_GENAI_EP`.
    pub native_device: Option<crate::native_decode_device::NativeDecodeDevice>,
    /// Varying ONNX port axes for device-owned KV on standard text generation.
    /// When set, package load requires a strict native plugin with a shared
    /// tensor allocator. Decoder port roles come from the package workflow.
    #[cfg(feature = "native-backend")]
    pub native_shared_kv_axes: Option<Vec<(String, usize, crate::NativeDecodeExtent)>>,
    /// Maximum idle compiled shape profiles retained by shared KV generation.
    /// Each profile may retain GPU memory. None releases profiles as requests advance.
    #[cfg(feature = "native-backend")]
    pub native_shared_kv_profile_cache: Option<std::num::NonZeroUsize>,
    /// Persistent native decode batch extent: how many sequences one fused
    /// forward advances (#750). `None` defers to
    /// `ONNX_GENAI_NATIVE_DECODE_BATCH`, which defaults to `1`.
    ///
    /// Setting it is what makes batch-N *requestable* rather than only
    /// environment-enabled. The server's `--max-batch` sets it, so a caller who
    /// asks for concurrent decoding either gets a session shaped for it or gets
    /// an error -- previously the request was refused because the capability was
    /// read from a session nobody had asked to build in batch shape (#1064).
    pub native_decode_batch: Option<usize>,
    /// Compute a content identity at load to admit portable Native state files.
    /// Hashes model/declared external weights once; disabled by default.
    pub native_state_files: NativeStateFilePolicy,
    /// Decoder-wide numeric precision for the native decode session
    /// (see [`nxrt_session::DecodePrecision`]). Defaults to
    /// [`DecodePrecision::Model`](nxrt_session::DecodePrecision::Model)
    /// (graph as authored); selecting
    /// [`Fp16`](nxrt_session::DecodePrecision::Fp16) opts an
    /// fp32-activation int4/block-32 GPU decoder onto the fp16-fused kernels.
    /// A strict no-op for every other model, so the default path is unchanged.
    #[cfg(feature = "native-backend")]
    pub decode_precision: nxrt_session::DecodePrecision,
    /// Tokens per KV page.
    pub page_size: usize,
    /// Scheduler config.
    pub scheduler: SchedulerConfig,
    /// Optional draft model directory used for greedy speculative decoding.
    pub draft_model: Option<PathBuf>,
    /// Number of draft tokens proposed per speculative step.
    pub num_speculative_tokens: usize,
    /// Default speculative source. For compatibility, a configured
    /// `draft_model` selects `DraftModel` when this remains `None`.
    pub speculative_mode: SpeculativeMode,
    /// Zero-reload hot-switchable speculative proposer pool (MTP, DFlash2, EAGLE-3 sidecars).
    pub speculative_pool: SpeculativePoolConfig,
    /// Allow a distribution-preserving canonical MTP contract to load its
    /// default proposer when no strategy was explicitly selected. Explicit
    /// CLI --spec-type none sets this false; the default preserves metadata policy.
    pub auto_enable_mtp: bool,
    /// Storage dtype for the host-side paged KV cache mirror.
    ///
    /// Controls how KV tensors are stored in the paged cache after being
    /// written from model outputs. The model's own I/O dtype (Float32 /
    /// Float16) is independent of this setting; the cache quantises/
    /// dequantises internally.  Defaults to `KvDType::F32` (no quantisation).
    pub kv_cache_dtype: KvDType,
    /// Optional tiered RAM+SSD block-chained prefix & recurrent-sidecar cache
    /// directory. When set (or via `ONNX_GENAI_KV_CACHE_DIR`), Native decoders
    /// persist SHA-256 chained prefix checkpoints (active-trimmed KV +
    /// exact-boundary GDN/Conv/PLE sidecars) across requests and restarts.
    pub kv_cache_dir: Option<PathBuf>,
    /// Maximum hot RAM bytes for the tiered prefix block cache (`None` reads
    /// `ONNX_GENAI_KV_CACHE_RAM_BYTES` or defaults to 2 GiB when `kv_cache_dir`
    /// is enabled).
    pub kv_cache_ram_bytes: Option<u64>,
    /// Maximum cold SSD bytes for the tiered prefix block cache (`None` reads
    /// `ONNX_GENAI_KV_CACHE_DISK_BYTES` or defaults to 16 GiB when
    /// `kv_cache_dir` is enabled).
    pub kv_cache_disk_bytes: Option<u64>,
    /// Token alignment width per chained prefix block (`None` reads
    /// `ONNX_GENAI_KV_CACHE_BLOCK_TOKENS` or defaults to 256).
    pub kv_cache_block_tokens: Option<usize>,
    /// Optional distributed KV connector (DESIGN §38). Defaults to
    /// [`KvConnectorBackend::Null`], which preserves in-process-only behavior.
    pub kv_connector: KvConnectorConfig,
    /// Vendor-neutral hot, warm, and cold resource ceilings (DESIGN §26.11).
    pub limits: ResourceLimits,
    /// Finite raw/resident PCM policy, intersected with live host headroom before audio decoding.
    pub audio_decode_limits: nxrt_preprocess::audio::AudioDecodeLimits,
    /// Permit programmatic resource-limit changes after engine initialization.
    pub allow_runtime_override: bool,
    /// Static device/host weight placement policy.
    pub device_policy: DevicePolicy,
    /// Byte budget for a pipeline's memoized prompt-phase (encoder) outputs.
    ///
    /// Re-asking about the same picture should not re-run the vision encoder,
    /// so its outputs are kept, keyed by the exact bytes that produced them.
    /// `0` disables the cache and every turn recomputes.
    pub pipeline_cache_bytes: u64,
    /// Maximum number of native session token histories to retain before the
    /// least-recently-used one is dropped. Defaults to 8. `0` disables the
    /// limit.
    ///
    /// This bounds retained *history*, not KV memory. Native sessions do not
    /// hold KV memory of their own: one KV cache exists and switching sessions
    /// resets it. Bounding KV bytes belongs to `EngineResourceGovernor` once
    /// native sessions hold real leases on the central KV manager, so that it
    /// applies to both backends rather than being a native-only knob.
    pub native_max_sessions: usize,
}

/// Typed backend and native-execution selection for [`EngineConfig::with_backend_config`].
///
/// Groups the decoder backend choice with the native-only device/batch/precision
/// settings that apply exclusively to [`EngineDecodeBackend::Native`], so callers
/// cannot accidentally pair ORT with native-only knobs.
#[non_exhaustive]
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BackendConfig {
    /// Automatic backend selection (`ONNX_GENAI_BACKEND` may override).
    Auto,
    /// Explicit ONNX Runtime reference backend.
    Ort,
    /// Native execution backend with its applicable device, batch, and precision settings.
    #[cfg(feature = "native-backend")]
    Native {
        device: Option<crate::NativeDecodeDevice>,
        decode_batch: Option<usize>,
        decode_precision: nxrt_session::DecodePrecision,
    },
}

impl EngineConfig {
    /// Apply a typed [`BackendConfig`], clearing native-only settings when
    /// selecting non-native backends.
    #[must_use]
    pub fn with_backend_config(mut self, backend: BackendConfig) -> Self {
        match backend {
            BackendConfig::Auto | BackendConfig::Ort => {
                self.decode_backend = match backend {
                    BackendConfig::Auto => EngineDecodeBackend::Auto,
                    BackendConfig::Ort => EngineDecodeBackend::Ort,
                    #[cfg(feature = "native-backend")]
                    BackendConfig::Native { .. } => unreachable!(),
                };
                self.native_device = None;
                self.native_decode_batch = None;
                #[cfg(feature = "native-backend")]
                {
                    self.native_shared_kv_axes = None;
                    self.native_shared_kv_profile_cache = None;
                    self.decode_precision = nxrt_session::DecodePrecision::Model;
                }
            }
            #[cfg(feature = "native-backend")]
            BackendConfig::Native {
                device,
                decode_batch,
                decode_precision,
            } => {
                self.decode_backend = EngineDecodeBackend::Native;
                self.native_device = device;
                self.native_decode_batch = decode_batch;
                self.decode_precision = decode_precision;
            }
        }
        self
    }

    #[cfg(feature = "workflow-test-support")]
    #[doc(hidden)]
    pub fn set_workflow_selection_test_gate(&mut self, gate: Option<WorkflowSelectionTestGate>) {
        self.__test_hooks.workflow_selection_test_gate = gate;
    }

    #[cfg(feature = "workflow-test-support")]
    #[doc(hidden)]
    pub fn with_workflow_selection_test_gate(
        mut self,
        gate: Option<WorkflowSelectionTestGate>,
    ) -> Self {
        self.__test_hooks.workflow_selection_test_gate = gate;
        self
    }

    #[cfg(feature = "workflow-test-support")]
    #[doc(hidden)]
    pub fn set_workflow_provider_test_observer(
        &mut self,
        observer: Option<WorkflowProviderTestObserver>,
    ) {
        self.__test_hooks.workflow_provider_test_observer = observer;
    }

    #[cfg(feature = "workflow-test-support")]
    #[doc(hidden)]
    pub fn with_workflow_provider_test_observer(
        mut self,
        observer: Option<WorkflowProviderTestObserver>,
    ) -> Self {
        self.__test_hooks.workflow_provider_test_observer = observer;
        self
    }

    #[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
    #[doc(hidden)]
    pub fn set_native_stream_test_gate(&mut self, gate: Option<NativeStreamTestGate>) {
        self.__test_hooks.native_stream_test_gate = gate;
    }

    #[cfg(all(feature = "native-backend", any(test, feature = "test-output-staging")))]
    #[doc(hidden)]
    pub fn with_native_stream_test_gate(mut self, gate: Option<NativeStreamTestGate>) -> Self {
        self.__test_hooks.native_stream_test_gate = gate;
        self
    }
}

impl EngineConfig {
    /// Open the configured two-tier RAM+SSD prefix block store, if enabled via
    /// explicit fields or `ONNX_GENAI_KV_CACHE_DIR` / `ONNX_GENAI_KV_CACHE_RAM_BYTES`.
    pub fn open_tiered_prefix_store(
        &self,
    ) -> anyhow::Result<Option<std::sync::Arc<nxrt_kv::TieredPrefixStore>>> {
        let cache_dir = self.kv_cache_dir.clone().or_else(|| {
            std::env::var_os("ONNX_GENAI_KV_CACHE_DIR")
                .filter(|v| !v.is_empty())
                .map(PathBuf::from)
        });
        let parse_env_bytes = |name: &str| -> anyhow::Result<Option<u64>> {
            match std::env::var(name) {
                Ok(raw) if !raw.trim().is_empty() => {
                    let parsed = crate::parse_resource_limit(&raw)
                        .map_err(|e| anyhow::anyhow!("invalid {name}={raw:?}: {e}"))?;
                    match parsed {
                        crate::ResourceLimit::Bytes(b) => Ok(Some(b)),
                        _ => anyhow::bail!(
                            "{name}={raw:?} must be an explicit byte size such as 2GiB or 16GiB"
                        ),
                    }
                }
                _ => Ok(None),
            }
        };
        let ram_bytes = match self.kv_cache_ram_bytes {
            Some(v) => Some(v),
            None => parse_env_bytes("ONNX_GENAI_KV_CACHE_RAM_BYTES")?,
        };
        let disk_bytes = match self.kv_cache_disk_bytes {
            Some(v) => Some(v),
            None => parse_env_bytes("ONNX_GENAI_KV_CACHE_DISK_BYTES")?,
        };
        let block_tokens = match self.kv_cache_block_tokens {
            Some(v) => Some(v),
            None => match std::env::var("ONNX_GENAI_KV_CACHE_BLOCK_TOKENS") {
                Ok(raw) if !raw.trim().is_empty() => Some(
                    raw.trim()
                        .parse::<usize>()
                        .map_err(|e| {
                            anyhow::anyhow!("invalid ONNX_GENAI_KV_CACHE_BLOCK_TOKENS={raw:?}: {e}")
                        })?
                        .max(1),
                ),
                _ => None,
            },
        };
        if cache_dir.is_none() && ram_bytes.unwrap_or(0) == 0 {
            return Ok(None);
        }
        let defaults = nxrt_kv::TieredPrefixConfig::default();
        let cfg = nxrt_kv::TieredPrefixConfig {
            cache_dir,
            ram_max_bytes: ram_bytes.unwrap_or(defaults.ram_max_bytes),
            ssd_max_bytes: disk_bytes.unwrap_or(defaults.ssd_max_bytes),
            block_tokens: block_tokens.unwrap_or(defaults.block_tokens).max(1),
            ..defaults
        };
        let store = nxrt_kv::TieredPrefixStore::open(cfg)?;
        Ok(Some(std::sync::Arc::new(store)))
    }
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            context_limit: None,
            onnx_load_limits: nxrt_loader::OnnxLoadLimits::default(),
            gguf_import: crate::GgufImportPolicy::default(),
            mmproj: None,
            startup_lora: Vec::new(),
            startup_lora_init_without_apply: false,
            adapter_cache_max_entries: None,
            #[cfg(any(
                feature = "workflow-test-support",
                all(feature = "native-backend", any(test, feature = "test-output-staging"))
            ))]
            __test_hooks: EngineTestHooks::default(),
            decode_backend: EngineDecodeBackend::Native,
            package_variant: None,
            #[cfg(feature = "native-backend")]
            host_placement: None,
            #[cfg(feature = "native-backend")]
            host_prefill: None,
            #[cfg(feature = "native-backend")]
            prefill_load: None,
            #[cfg(feature = "native-backend")]
            fixed_pipeline: None,
            native_device: None,
            #[cfg(feature = "native-backend")]
            native_shared_kv_axes: None,
            #[cfg(feature = "native-backend")]
            native_shared_kv_profile_cache: None,
            native_decode_batch: None,
            native_state_files: NativeStateFilePolicy::Disabled,
            #[cfg(feature = "native-backend")]
            decode_precision: nxrt_session::DecodePrecision::Model,
            page_size: 16,
            scheduler: SchedulerConfig::default(),
            draft_model: None,
            num_speculative_tokens: 4,
            speculative_mode: SpeculativeMode::None,
            speculative_pool: SpeculativePoolConfig::default(),
            auto_enable_mtp: true,
            kv_cache_dtype: KvDType::F32,
            kv_cache_dir: None,
            kv_cache_ram_bytes: None,
            kv_cache_disk_bytes: None,
            kv_cache_block_tokens: None,
            kv_connector: KvConnectorConfig::default(),
            limits: ResourceLimits::default(),
            audio_decode_limits: nxrt_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY,
            allow_runtime_override: false,
            device_policy: DevicePolicy::Auto,
            // One encoder output for a handful of attachments. Big enough that
            // a conversation about a few images keeps all of them, small enough
            // to be an unremarkable line in a process's memory profile.
            pipeline_cache_bytes: 512 * 1024 * 1024,
            native_max_sessions: 8,
        }
    }
}

impl EngineConfig {
    /// Decode the `serving.memory.limits` YAML surface documented in §26.11.4.
    ///
    /// Engine settings outside that block retain their programmatic defaults.
    pub fn from_yaml(yaml: &str) -> Result<Self, EngineConfigError> {
        let document: EngineConfigYaml = serde_yaml::from_str(yaml)?;
        let yaml_limits = document.serving.memory.limits;
        let yaml_weights = document.serving.memory.weights;
        let mut config = Self::default();
        if let Some(limit) = yaml_limits.vram_limit {
            config.limits.vram_limit = limit.parse("vram_limit")?;
        }
        if let Some(limit) = yaml_limits.host_ram_limit {
            config.limits.host_ram_limit = limit.parse("host_ram_limit")?;
        }
        if let Some(limit) = yaml_limits.disk_spill_limit {
            config.limits.disk_spill_limit = Some(limit.parse("disk_spill_limit")?);
        }
        if let Some(reserve) = yaml_limits.os_memory_reserve {
            match reserve.parse("os_memory_reserve")? {
                ResourceLimit::Bytes(bytes) => {
                    config.limits.os_memory_reserve = Some(bytes);
                }
                other => {
                    return Err(EngineConfigError::Limit {
                        field: "os_memory_reserve",
                        source: limit_error(
                            format!("{other:?}"),
                            "os_memory_reserve must be an explicit byte size (for example 8GiB or 0), not a fraction or \"auto\"",
                        ),
                    });
                }
            }
        }
        config.allow_runtime_override = yaml_limits.allow_runtime_override;
        if let Some(device_policy) = yaml_weights.device_policy {
            config.device_policy = parse_device_policy(&device_policy)
                .map_err(|source| EngineConfigError::DevicePolicy { source })?;
        }
        Ok(config)
    }
}

#[cfg(test)]
mod tests;
