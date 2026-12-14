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
use onnx_genai_kv::{CachePriority, DEFAULT_CHUNK_SIZE, KvDType, LocalTieredConfig, SequenceId};
use onnx_genai_metadata::{GenerationContract, GenerationDefaults};
use onnx_genai_ort::{Eagle3DraftKvMode, MtpDraftKvMode};
use onnx_genai_scheduler::{Priority, ResourceLimit, ResourceLimits, SchedulerConfig};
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

/// Source of a target weight shared with an MTP sidecar.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MtpWeightSource {
    /// Standalone raw little-endian f32 matrix used by legacy/manual configs.
    File(PathBuf),
    /// Exact initializer name in the target model package.
    TargetInitializer(String),
}

impl From<PathBuf> for MtpWeightSource {
    fn from(path: PathBuf) -> Self {
        Self::File(path)
    }
}

impl From<&str> for MtpWeightSource {
    fn from(path: &str) -> Self {
        Self::File(path.into())
    }
}

impl From<String> for MtpWeightSource {
    fn from(path: String) -> Self {
        Self::File(path.into())
    }
}

/// Target hidden-state layout consumed by an MTP sidecar.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpHiddenLayout {
    /// Legacy `[batch, sequence, hidden]` state.
    Bsh,
    /// Mobius `[batch, sequence, hc_mult, hidden]` Hyper-Connection state.
    Bshc,
}

impl From<onnx_genai_metadata::MtpHiddenStateLayout> for MtpHiddenLayout {
    fn from(value: onnx_genai_metadata::MtpHiddenStateLayout) -> Self {
        match value {
            onnx_genai_metadata::MtpHiddenStateLayout::Bsh => Self::Bsh,
            onnx_genai_metadata::MtpHiddenStateLayout::Bshc => Self::Bshc,
        }
    }
}

/// Lifetime of an MTP sidecar's private KV state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MtpCacheScope {
    /// Reset sidecar KV at each target verification iteration.
    ProposalLocal,
    /// Retain KV corresponding to the accepted draft prefix.
    AcceptedPrefix,
}

/// Files and target-model outputs required for MTP.
///
/// The target decoder must emit both logits and the configured last-layer
/// hidden-state output on every forward. The embedding and LM-head files must
/// contain the exact target weights as little-endian f32 matrices; mismatched
/// weights remain greedy-correct because every candidate is target-verified,
/// but will reduce acceptance.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MtpConfig {
    /// ONNX model containing the MTP head.
    pub head_model: PathBuf,
    /// Target decoder output containing `[batch, sequence, hidden]` states.
    pub target_hidden_output: String,
    /// Raw little-endian f32 target embedding weights in `[vocab, hidden]` order.
    pub embedding_weights: PathBuf,
    /// Raw little-endian f32 target LM-head weights in `[hidden, vocab]` order.
    pub lm_head_weights: PathBuf,
    /// Target vocabulary size.
    pub vocab_size: usize,
    /// Target hidden size.
    pub hidden_size: usize,
    /// MTP-head cache strategy.
    pub kv_mode: MtpDraftKvMode,
    /// Number of speculative tokens produced after the guaranteed target token.
    pub num_speculative_tokens: usize,
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ResolvedMtpConfig {
    pub(crate) recurrent_cells: Vec<ResolvedMtpCell>,
    pub(crate) public_config: MtpConfig,
    pub(crate) target_hidden_layout: MtpHiddenLayout,
    pub(crate) embedding_weights: MtpWeightSource,
    pub(crate) lm_head_weights: MtpWeightSource,
    pub(crate) hc_mult: usize,
    pub(crate) mtp_hidden_input: String,
    pub(crate) mtp_embedding_input: String,
    pub(crate) mtp_hidden_output: String,
    pub(crate) mtp_state_output: Option<String>,
    pub(crate) proposal_state: onnx_genai_metadata::MtpProposalState,
    pub(crate) kernel_state_lifetime: onnx_genai_metadata::MtpKernelStateLifetime,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub(crate) struct ResolvedMtpCell {
    pub(crate) storage: ResolvedMtpCellStorage,
    pub(crate) binding: onnx_genai_metadata::SpeculativeRecurrenceBinding,
    pub(crate) state: onnx_genai_metadata::WorkflowStateCell,
    pub(crate) initializer: onnx_genai_metadata::WorkflowInput,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub(crate) struct ResolvedMtpCellStorage {
    pub(crate) sequence_axis: Option<usize>,
    pub(crate) update: Option<onnx_genai_metadata::StateUpdate>,
    /// Complete indexed controls resolved from their actual state-service group.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) indexed: Option<ResolvedMtpIndexedStorage>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub(crate) struct ResolvedMtpIndexedStorage {
    pub(crate) group: String,
    pub(crate) logical_lengths: String,
    pub(crate) capacity_name: String,
    pub(crate) capacity: onnx_genai_metadata::WorkflowInput,
    /// Actual Invoke port bindings, never inferred from the workflow value name.
    pub(crate) capacity_ports: Vec<String>,
}

fn collect_mtp_literal_ports(
    steps: &[onnx_genai_metadata::WorkflowStep],
    proposer: &str,
    value: &str,
    ports: &mut Vec<String>,
) {
    use onnx_genai_metadata::WorkflowStep;
    for step in steps {
        match step {
            WorkflowStep::Invoke {
                component, inputs, ..
            } if component == proposer => {
                ports.extend(
                    inputs
                        .iter()
                        .filter(|(_, bound)| bound.as_str() == value)
                        .map(|(port, _)| port.clone()),
                );
            }
            WorkflowStep::Sequence { steps } => {
                collect_mtp_literal_ports(steps, proposer, value, ports)
            }
            WorkflowStep::Loop { setup, steps, .. } => {
                collect_mtp_literal_ports(setup, proposer, value, ports);
                collect_mtp_literal_ports(steps, proposer, value, ports);
            }
            WorkflowStep::Branch { cases, default, .. } => {
                for branch in cases.values() {
                    collect_mtp_literal_ports(std::slice::from_ref(branch), proposer, value, ports);
                }
                if let Some(branch) = default {
                    collect_mtp_literal_ports(
                        std::slice::from_ref(branch.as_ref()),
                        proposer,
                        value,
                        ports,
                    );
                }
            }
            _ => {}
        }
    }
}

fn validate_mtp_literal_ports(
    steps: &[onnx_genai_metadata::WorkflowStep],
    proposer: &str,
    value: &str,
    ports: &[String],
) -> anyhow::Result<()> {
    use onnx_genai_metadata::WorkflowStep;
    for step in steps {
        match step {
            WorkflowStep::Invoke {
                component, inputs, ..
            } if component == proposer => {
                for port in ports {
                    anyhow::ensure!(
                        inputs.get(port).is_some_and(|bound| bound == value),
                        "Native MTP indexed capacity port '{port}' has a conditional/different Invoke source; declare one immutable '{value}' binding or provide its actual runtime participant"
                    );
                }
            }
            WorkflowStep::Sequence { steps } => {
                validate_mtp_literal_ports(steps, proposer, value, ports)?
            }
            WorkflowStep::Loop { setup, steps, .. } => {
                validate_mtp_literal_ports(setup, proposer, value, ports)?;
                validate_mtp_literal_ports(steps, proposer, value, ports)?;
            }
            WorkflowStep::Branch { cases, default, .. } => {
                for branch in cases.values() {
                    validate_mtp_literal_ports(
                        std::slice::from_ref(branch),
                        proposer,
                        value,
                        ports,
                    )?;
                }
                if let Some(branch) = default {
                    validate_mtp_literal_ports(
                        std::slice::from_ref(branch.as_ref()),
                        proposer,
                        value,
                        ports,
                    )?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

impl ResolvedMtpConfig {
    pub(crate) fn cache_scope(&self) -> MtpCacheScope {
        match &self.proposal_state {
            onnx_genai_metadata::MtpProposalState::ProposalLocal => MtpCacheScope::ProposalLocal,
            onnx_genai_metadata::MtpProposalState::AcceptedPrefix { .. } => {
                MtpCacheScope::AcceptedPrefix
            }
        }
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn require_native_state_contract(&self) -> anyhow::Result<()> {
        for cell in &self.recurrent_cells {
            anyhow::ensure!(
                cell.storage.indexed.is_some()
                    == matches!(
                        cell.storage.update,
                        Some(onnx_genai_metadata::StateUpdate::IndexedScatter { .. })
                    ),
                "Native MTP state '{}' indexed plan differs from its declared update; reload canonical metadata",
                cell.binding.state
            );
            match (&cell.storage.update, cell.storage.sequence_axis) {
                (None | Some(onnx_genai_metadata::StateUpdate::Append), Some(axis)) => {
                    let compatible_recurrence = match &cell.state.recurrence {
                        // Runtime-owned full-attention services keep their SSA
                        // handle invariant while their loaded cache grows.
                        onnx_genai_metadata::ShapeRecurrence::Invariant => true,
                        onnx_genai_metadata::ShapeRecurrence::Growing {
                            axis: declared, ..
                        } => *declared == axis,
                        onnx_genai_metadata::ShapeRecurrence::Bounded { .. } => false,
                    };
                    anyhow::ensure!(
                        compatible_recurrence,
                        "Native MTP cache state '{}' declares a bounded or different-axis recurrence; supply its actual bounded storage participant rather than treating it as append cache axis {axis}",
                        cell.binding.state
                    );
                    anyhow::ensure!(
                        matches!(
                            cell.initializer.source,
                            onnx_genai_metadata::WorkflowInputSource::Literal
                        ),
                        "Native MTP cache state '{}' needs an owned literal cold initializer; resolve nonliteral initial storage before admitting its cache participant",
                        cell.binding.state
                    );
                }
                (Some(onnx_genai_metadata::StateUpdate::Replace), None) => {
                    anyhow::ensure!(
                        matches!(
                            cell.state.recurrence,
                            onnx_genai_metadata::ShapeRecurrence::Invariant
                        ),
                        "Native MTP state '{}' requires a dynamic replacement participant; this constructor owns invariant replacement cells only",
                        cell.binding.state
                    );
                    anyhow::ensure!(
                        matches!(
                            cell.initializer.source,
                            onnx_genai_metadata::WorkflowInputSource::Literal
                        ),
                        "Native MTP state '{}' initializer is not literal; provide an owned resolved initializer before admitting this participant",
                        cell.binding.state
                    );
                }
                (
                    Some(onnx_genai_metadata::StateUpdate::IndexedScatter {
                        write_indices, ..
                    }),
                    Some(axis),
                ) => {
                    let indexed = cell.storage.indexed.as_ref().with_context(|| format!(
                        "Native MTP indexed state '{}' lacks its resolved logical-length/capacity participant; reload canonical state-service metadata", cell.binding.state))?;
                    anyhow::ensure!(
                        matches!(
                            cell.state.recurrence,
                            onnx_genai_metadata::ShapeRecurrence::Invariant
                        ) && axis < cell.state.contract.shape.len(),
                        "Native MTP indexed state '{}' requires fixed invariant buffer geometry and a valid sequence axis; dynamic/multirow storage remains unsupported",
                        cell.binding.state
                    );
                    anyhow::ensure!(
                        matches!(
                            cell.initializer.source,
                            onnx_genai_metadata::WorkflowInputSource::Literal
                        ) && matches!(
                            indexed.capacity.source,
                            onnx_genai_metadata::WorkflowInputSource::Literal
                        ),
                        "Native MTP indexed state '{}' needs owned literal cold buffer/capacity seeds; nonliteral request/application/artifact initialization needs its actual session resolver",
                        cell.binding.state
                    );
                    anyhow::ensure!(
                        !cell.initializer.externally_suppliable
                            && !indexed.capacity.externally_suppliable,
                        "Native MTP indexed group '{}' needs immutable literal cold sources; externally supplied seeds require the actual session-input resolver",
                        indexed.group
                    );
                    for name in [write_indices, &indexed.logical_lengths] {
                        let control = self.recurrent_cells.iter().find(|other| &other.binding.state == name)
                            .with_context(|| format!("Native MTP indexed group '{}' control state '{name}' is missing from state.recurrent; retain buffer, destination and valid length together", indexed.group))?;
                        anyhow::ensure!(
                            !control.initializer.externally_suppliable
                                && control.storage.indexed.is_none()
                                && control.storage.sequence_axis.is_none()
                                && matches!(
                                    control.storage.update,
                                    Some(onnx_genai_metadata::StateUpdate::Replace)
                                )
                                && matches!(
                                    control.state.recurrence,
                                    onnx_genai_metadata::ShapeRecurrence::Invariant
                                ),
                            "Native MTP indexed group '{}' control '{name}' must be an invariant replacement participant",
                            indexed.group
                        );
                    }
                }
                _ => anyhow::bail!(
                    "Native MTP state '{}' requires an unsupported bounded/dynamic storage participant; declare the fixed single-row indexed or existing append/replacement contract",
                    cell.binding.state
                ),
            }
        }
        Ok(())
    }

    /// Indexed state is separately owned, not a name-inferred append KV pair.
    pub(crate) fn indexed_state_bindings(&self) -> Vec<(String, String)> {
        self.recurrent_cells
            .iter()
            .filter(|cell| cell.storage.indexed.is_some())
            .map(|cell| (cell.binding.input.clone(), cell.binding.output.clone()))
            .collect()
    }
    #[cfg(feature = "native-backend")]
    fn is_indexed_capacity_port(&self, name: &str) -> bool {
        self.recurrent_cells
            .iter()
            .filter_map(|cell| cell.storage.indexed.as_ref())
            .any(|indexed| indexed.capacity_ports.iter().any(|port| port == name))
    }

    /// Validate the complete loaded head inventory, rather than accepting
    /// only the declared-to-loaded half of a recurrence binding. No copies or
    /// admissions are needed to inspect the actual immutable graph contract.
    #[cfg(feature = "native-backend")]
    pub(crate) fn require_native_head_contract(
        &self,
        session: &onnx_genai_ort::MtpDecodeSession<'_>,
    ) -> anyhow::Result<()> {
        for port in session.input_metadata() {
            let bindings = self
                .recurrent_cells
                .iter()
                .filter(|cell| cell.binding.input == port.name)
                .count();
            anyhow::ensure!(
                bindings <= 1,
                "Native MTP input '{}' has {bindings} recurrent writers; declare exactly one typed owner per recurrent input",
                port.name
            );
            let cached = session
                .cache_inputs()
                .any(|(input, _, _, _)| input == port.name);
            if self.cache_scope() == MtpCacheScope::AcceptedPrefix && cached {
                anyhow::ensure!(
                    bindings == 1,
                    "Native MTP accepted-prefix cache input '{}' has no declared recurrent owner; include every loaded cache binding in state.recurrent",
                    port.name
                );
            }
            anyhow::ensure!(
                session.supplies_invocation_input(&port.name)
                    || cached
                    || bindings == 1
                    || self.is_indexed_capacity_port(&port.name),
                "Native MTP loaded input '{}' has no invocation source or typed recurrent owner; declare its state binding and initializer before enabling speculation",
                port.name
            );
        }
        for cell in &self.recurrent_cells {
            if let Some((_, dtype, shape, axis)) = session
                .cache_inputs()
                .find(|(input, _, _, _)| *input == cell.binding.input)
            {
                let declared_dtype = crate::pipeline::workflow_value_dtype(
                    &cell.binding.state,
                    &cell.state.contract.dtype,
                )?;
                anyhow::ensure!(
                    dtype == declared_dtype && shape.len() == cell.state.contract.shape.len(),
                    "Native MTP cache state '{}' declared dtype/rank differs from actual loaded input '{}'; export the actual cache contract",
                    cell.binding.state,
                    cell.binding.input
                );
                for (dimension_axis, (actual, declared)) in
                    shape.iter().zip(&cell.state.contract.shape).enumerate()
                {
                    if let onnx_genai_metadata::TensorDimension::Fixed(declared) = declared {
                        anyhow::ensure!(
                            *actual < 0 || *actual == *declared,
                            "Native MTP cache state '{}' axis {dimension_axis} declares {declared} but loaded input has {actual}; correct its explicit cache geometry",
                            cell.binding.state
                        );
                    }
                }
                anyhow::ensure!(
                    cell.storage.sequence_axis == Some(axis)
                        && matches!(
                            &cell.storage.update,
                            None | Some(onnx_genai_metadata::StateUpdate::Append)
                        )
                        && session.owns_cache_binding(
                            &cell.binding.input,
                            &cell.binding.output,
                            axis
                        ),
                    "Native MTP state '{}' attempts a second fixed/update owner for loaded cache input '{}'; use its actual append pair and sequence axis {axis}",
                    cell.binding.state,
                    cell.binding.input
                );
            }
            anyhow::ensure!(
                !session.supplies_invocation_input(&cell.binding.input)
                    || cell.binding.input == self.mtp_hidden_input,
                "Native MTP state '{}' overlaps automatically supplied invocation input '{}'; retain only explicitly declared conditioning state or a separate recurrent port",
                cell.binding.state,
                cell.binding.input
            );
            anyhow::ensure!(
                session
                    .input_metadata()
                    .iter()
                    .any(|port| port.name == cell.binding.input),
                "Native MTP state '{}' input '{}' is absent from the loaded head; correct its recurrence binding",
                cell.binding.state,
                cell.binding.input
            );
            anyhow::ensure!(
                session
                    .output_metadata()
                    .iter()
                    .any(|port| port.name == cell.binding.output),
                "Native MTP state '{}' output '{}' is absent from the loaded head; correct its recurrence binding",
                cell.binding.state,
                cell.binding.output
            );
            if let Some(axis) = cell.storage.sequence_axis
                && cell.storage.indexed.is_none()
            {
                anyhow::ensure!(
                    session.owns_cache_binding(&cell.binding.input, &cell.binding.output, axis),
                    "Native MTP state '{}' does not own loaded cache pair '{}' -> '{}' on declared axis {axis}; supply the exact cache binding instead of inferring alignment from a cursor",
                    cell.binding.state,
                    cell.binding.input,
                    cell.binding.output
                );
            }
            let writers = self
                .recurrent_cells
                .iter()
                .filter(|other| other.binding.output == cell.binding.output)
                .count();
            anyhow::ensure!(
                writers == 1,
                "Native MTP output '{}' is shared by {writers} recurrent states; give every retained state one unambiguous output owner",
                cell.binding.output
            );
        }
        Ok(())
    }

    /// Actual state semantics, independent of proposer/model identity.
    #[cfg(feature = "native-backend")]
    pub(crate) fn needs_target_history_replay(&self) -> bool {
        self.cache_scope() == MtpCacheScope::AcceptedPrefix
            || self.kernel_state_lifetime
                == onnx_genai_metadata::MtpKernelStateLifetime::AcceptedPrefix
    }

    #[cfg(feature = "native-backend")]
    pub(crate) fn require_native_target_replay(
        &self,
        target: &crate::native_decode::NativeDecodeSession,
    ) -> anyhow::Result<()> {
        let needs_replay = self.needs_target_history_replay();
        anyhow::ensure!(
            !needs_replay || target.supports_past_snapshots(),
            "Native MTP cache_scope={:?}, kernel_state_lifetime={:?} requires complete target KV/cursor/kernel undo before accepted-input replay; select a target provider with complete past snapshots",
            self.cache_scope(),
            self.kernel_state_lifetime
        );
        // Use the original target's actual Host/process authority. A matching
        // governor alone does not authorize constructing an independent owner.
        target.semantic_payload_scope()?;
        if needs_replay {
            target.validate_historical_host_arena().context("admit the actual loaded target allocator/storage capability before publishing accepted-history replay")?;
        }
        Ok(())
    }

    pub(crate) fn from_manual(config: MtpConfig) -> Self {
        Self {
            recurrent_cells: Vec::new(),
            embedding_weights: MtpWeightSource::File(config.embedding_weights.clone()),
            lm_head_weights: MtpWeightSource::File(config.lm_head_weights.clone()),
            public_config: config,
            target_hidden_layout: MtpHiddenLayout::Bsh,
            hc_mult: 1,
            mtp_hidden_input: "hidden_states".into(),
            mtp_embedding_input: "inputs_embeds".into(),
            mtp_hidden_output: "mtp_hidden".into(),
            mtp_state_output: None,
            proposal_state: onnx_genai_metadata::MtpProposalState::ProposalLocal,
            kernel_state_lifetime: onnx_genai_metadata::MtpKernelStateLifetime::ProposalLocal,
        }
    }

    /// Resolve an MTP head exclusively from the workflow-native speculative
    /// declaration. The width is runtime policy and is clamped by the
    /// declaration's rollback bound; every graph binding and shared weight
    /// remains package metadata.
    pub(crate) fn from_canonical_metadata(
        metadata: &onnx_genai_metadata::InferenceMetadata,
        package_root: &Path,
        vocab_size: usize,
        requested_drafts: usize,
    ) -> anyhow::Result<Self> {
        use onnx_genai_metadata::{
            ComponentImplementation, MtpProposalState, SpeculativeProposalExecution,
        };

        let speculative = metadata
            .speculative
            .as_ref()
            .context("MTP loading requires a workflow-native speculative declaration")?;
        let SpeculativeProposalExecution::Mtp {
            target_hidden,
            target_hidden_input,
            token_embedding_input,
            hidden_output,
            hidden_layout,
            hidden_size,
            hc_mult,
            state_output,
            weights,
            state,
            kernel_state_lifetime,
        } = &speculative.proposal_execution
        else {
            anyhow::bail!(
                "this package's canonical speculative declaration is not an MTP proposer; \
                     select its declared proposal executor rather than supplying a legacy MTP sidecar"
            );
        };
        let workflow = &metadata
            .pipeline
            .as_ref()
            .context("MTP loading requires pipeline.workflow")?
            .workflow;
        let proposer = workflow
            .components
            .get(&speculative.proposer)
            .with_context(|| {
                format!(
                    "canonical MTP proposer '{}' is not a workflow component",
                    speculative.proposer
                )
            })?;
        let ComponentImplementation::Onnx { artifact } = &proposer.implementation else {
            anyhow::bail!(
                "canonical MTP proposer '{}' must name an ONNX artifact",
                speculative.proposer
            );
        };
        let max_drafts = speculative.max_proposal_width.checked_sub(1).context(
            "canonical MTP max_proposal_width must reserve one target-guaranteed position",
        )?;
        anyhow::ensure!(
            max_drafts > 0,
            "canonical MTP max_proposal_width must be at least 2 (one guaranteed target token \
                 plus one draft)"
        );
        let num_speculative_tokens = requested_drafts.min(max_drafts).max(1);
        let (target_hidden_layout, kv_mode) = match state {
            MtpProposalState::ProposalLocal => (
                MtpHiddenLayout::from(*hidden_layout),
                MtpDraftKvMode::HiddenThreaded,
            ),
            MtpProposalState::AcceptedPrefix { .. } => (
                MtpHiddenLayout::from(*hidden_layout),
                MtpDraftKvMode::GrowCache,
            ),
        };
        let public_config = MtpConfig {
            head_model: package_root.join(artifact),
            target_hidden_output: target_hidden.output.clone(),
            embedding_weights: PathBuf::from(&weights.embedding.initializer),
            lm_head_weights: PathBuf::from(&weights.lm_head.initializer),
            vocab_size,
            hidden_size: *hidden_size,
            kv_mode,
            num_speculative_tokens,
        };
        let recurrent_cells = match state {
            MtpProposalState::ProposalLocal => Vec::new(),
            MtpProposalState::AcceptedPrefix { recurrent, .. } => recurrent
                .iter()
                .map(|binding| {
                    let cell = workflow.state.get(&binding.state).with_context(|| {
                        format!(
                            "MTP recurrent binding '{}' has no declared workflow state cell",
                            binding.state
                        )
                    })?;
                    let initializer =
                        workflow.inputs.get(&cell.initializer).with_context(|| {
                            format!(
                                "MTP state '{}' initializer '{}' is not a declared workflow input",
                                binding.state, cell.initializer
                            )
                        })?;
                    let groups = workflow.serving.as_ref().context("MTP recurrent storage requires its declared state service")?.state_service.groups.iter()
                        .filter(|(name, group)| cell.service_group.as_ref().is_none_or(|declared| *name == declared)
                            && group.ports.get(&speculative.proposer).and_then(|ports| ports.get(&binding.state)).is_some_and(|alias|
                                alias.access == onnx_genai_metadata::StatePortAccess::ReadWrite && alias.input == binding.input && alias.output.as_ref() == Some(&binding.output)))
                        .collect::<Vec<_>>();
                    anyhow::ensure!(groups.len() == 1, "MTP state '{}' must have one actual declared read/write storage owner; found {}", binding.state, groups.len());
                    let group = groups[0].1;
                    let indexed = if let Some(onnx_genai_metadata::StateUpdate::IndexedScatter {
                        write_indices, capacity, write_indices_ports, kv_length_ports,
                    }) = &group.update {
                        let logical_lengths = group.logical_lengths.clone().with_context(|| format!(
                            "MTP indexed group '{}' has no logical_lengths state", groups[0].0))?;
                        for (name, declared_port) in [(write_indices, write_indices_ports.get(&speculative.proposer)),
                            (&logical_lengths, kv_length_ports.get(&speculative.proposer))] {
                            let control = recurrent.iter().find(|control| &control.state == name)
                                .with_context(|| format!("MTP indexed group '{}' control '{name}' is not in state.recurrent", groups[0].0))?;
                            anyhow::ensure!(declared_port == Some(&control.input),
                                "MTP indexed group '{}' control '{name}' must declare the exact proposer input '{}' in its indexed port map", groups[0].0, control.input);
                        }
                        let capacity_input = workflow.inputs.get(capacity).with_context(|| format!(
                            "MTP indexed group '{}' capacity '{capacity}' must be a declared immutable input; state-valued/dynamic capacity needs a separate participant", groups[0].0))?;
                        let mut capacity_ports = Vec::new();
                        collect_mtp_literal_ports(&workflow.steps, &speculative.proposer, capacity, &mut capacity_ports);
                        capacity_ports.sort(); capacity_ports.dedup();
                        validate_mtp_literal_ports(&workflow.steps, &speculative.proposer, capacity, &capacity_ports)?;
                        Some(ResolvedMtpIndexedStorage { group: groups[0].0.clone(), logical_lengths,
                            capacity_name: capacity.clone(), capacity: capacity_input.clone(), capacity_ports })
                    } else { None };
                    let storage = ResolvedMtpCellStorage { sequence_axis: group.sequence_axis, update: group.update.clone(), indexed };
                    Ok(ResolvedMtpCell {
                        storage,
                        binding: binding.clone(),
                        state: cell.clone(),
                        initializer: initializer.clone(),
                    })
                })
                .collect::<anyhow::Result<Vec<_>>>()?,
        };
        Ok(Self {
            recurrent_cells,
            embedding_weights: MtpWeightSource::TargetInitializer(
                weights.embedding.initializer.clone(),
            ),
            lm_head_weights: MtpWeightSource::TargetInitializer(
                weights.lm_head.initializer.clone(),
            ),
            public_config,
            target_hidden_layout,
            hc_mult: *hc_mult,
            mtp_hidden_input: target_hidden_input.clone(),
            mtp_embedding_input: token_embedding_input.clone(),
            mtp_hidden_output: hidden_output.clone(),
            mtp_state_output: state_output.clone(),
            proposal_state: state.clone(),
            kernel_state_lifetime: kernel_state_lifetime
                .unwrap_or_else(|| state.default_kernel_state_lifetime()),
        })
    }
}

/// Files and target-model outputs required for EAGLE-3 speculation.
///
/// The head consumes the configured ordered target features, concatenates
/// their last-token rows to its declared fused input width, and autoregressively
/// recycles its own hidden output. The graph determines the feature count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Eagle3Config {
    /// ONNX model containing the EAGLE-3 draft head.
    pub head_model: PathBuf,
    /// Ordered distinct target feature outputs concatenated for the head input.
    pub target_hidden_outputs: Vec<String>,
    /// Raw little-endian f32 target embedding weights in `[vocab, hidden]` order.
    pub embedding_weights: PathBuf,
    /// Optional raw little-endian i64 table mapping each proposer token id to
    /// the corresponding target token id. Absent means identical vocabularies.
    pub token_map: Option<PathBuf>,
    /// Target vocabulary size used by the shared embedding table.
    pub vocab_size: usize,
    /// Width of each target hidden state and token embedding.
    pub hidden_size: usize,
    /// EAGLE-3 head cache strategy.
    pub kv_mode: Eagle3DraftKvMode,
    /// Number of speculative tokens produced after the guaranteed target token.
    pub num_speculative_tokens: usize,
}

/// Resolved pinned llama.cpp ngram-simple parameters. `min_hits` is retained
/// for inspectable CLI compatibility; the pinned simple proposer uses only N/M.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NgramSimpleConfig {
    size_n: u16,
    size_m: u16,
    min_hits: u32,
}
impl NgramSimpleConfig {
    pub fn new(size_n: u16, size_m: u16, min_hits: u32) -> anyhow::Result<Self> {
        anyhow::ensure!(
            (1..=1024).contains(&size_n),
            "--spec-ngram-simple-size-n must be between 1 and 1024; choose a positive lookup width"
        );
        anyhow::ensure!(
            (1..=1024).contains(&size_m),
            "--spec-ngram-simple-size-m must be between 1 and 1024; choose a positive draft width"
        );
        anyhow::ensure!(
            (1..=i32::MAX as u32).contains(&min_hits),
            "--spec-ngram-simple-min-hits must be positive; pinned ngram-simple retains it for CLI compatibility but does not use it in proposal selection"
        );
        Ok(Self {
            size_n,
            size_m,
            min_hits,
        })
    }
    pub fn size_n(self) -> usize {
        usize::from(self.size_n)
    }
    pub fn size_m(self) -> usize {
        usize::from(self.size_m)
    }
    pub fn min_hits(self) -> u32 {
        self.min_hits
    }
    /// Startup diagnostic for the pinned compatibility behavior.
    pub fn compatibility_diagnostic(self) -> String {
        format!(
            "ngram-simple resolved: size-n={}, size-m={}, min-hits={}; pinned llama.cpp simple proposal uses only n/m; min-hits is retained for CLI compatibility and does not change proposals",
            self.size_n(),
            self.size_m(),
            self.min_hits()
        )
    }
}
impl Default for NgramSimpleConfig {
    fn default() -> Self {
        Self {
            size_n: 12,
            size_m: 48,
            min_hits: 1,
        }
    }
}

/// Built-in speculative candidate source.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SpeculativeMode {
    /// Disable speculative decoding.
    #[default]
    None,
    /// Propose tokens with the configured draft model.
    DraftModel,
    /// Copy continuations from the most recent matching context n-gram.
    PromptLookup {
        /// Number of trailing context tokens used as the lookup key.
        ngram: usize,
        /// Maximum copied continuation length per verification step.
        max_tokens: usize,
    },
    /// Pinned llama.cpp ngram-simple self-speculation.
    NgramSimple(NgramSimpleConfig),
    /// Stateful pinned llama.cpp map-k/map-k4v self-speculation on Native.
    NgramMap(NgramMapConfig),
    /// Stateful pinned llama.cpp modulo-table self-speculation on Native.
    NgramMod(NgramModConfig),
    /// Propose from a target hidden state with an external MTP head.
    Mtp(MtpConfig),
    /// Propose autoregressively from the declared ordered target hidden features.
    Eagle3(Eagle3Config),
    /// Propose with a loaded Qwen4Exp GGUF Native MTP sidecar from the Engine's
    /// hot-switchable proposer pool (zero trunk reload).
    GgufMtp {
        /// Number of draft tokens proposed per target verification step.
        draft_max: usize,
    },
    /// Propose a parallel block with a loaded DFlash2 GGUF sidecar from the
    /// Engine's hot-switchable proposer pool.
    DFlash2 {
        /// Number of draft tokens proposed per target verification step.
        draft_max: usize,
    },
    /// Cooperative DMTP: 1 MTP draft token + residual injected into DFlash2.
    Dmtp {
        /// Total draft tokens proposed per target verification step.
        draft_max: usize,
    },
    /// Propose with a loaded GGUF EAGLE-3 sidecar from the proposer pool.
    GgufEagle3 {
        /// Number of draft tokens proposed per target verification step.
        draft_max: usize,
    },
}

/// Kind of hot-switchable speculative sidecar managed by the Engine's proposer pool.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum SpeculativeSidecarKind {
    Mtp,
    Dflash2,
    Eagle3,
}

impl SpeculativeSidecarKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mtp => "mtp",
            Self::Dflash2 => "dflash2",
            Self::Eagle3 => "eagle3",
        }
    }
}

/// Startup configuration for the Engine's zero-reload hot-switchable proposer pool.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SpeculativePoolConfig {
    /// Optional Qwen4Exp MTP sidecar GGUF path (e.g. `mtp-Qwen4-35B-A3B-Q8_0.gguf`).
    pub mtp_sidecar: Option<PathBuf>,
    /// Optional DFlash2 sidecar GGUF path (e.g. `dflash-Qwen4-35B-A3B-Q8_0.gguf`).
    pub dflash_sidecar: Option<PathBuf>,
    /// Optional EAGLE-3 sidecar GGUF path.
    pub eagle3_sidecar: Option<PathBuf>,
    /// Pre-export union hidden taps (`mtp_hidden_state`, `hidden_tap_features`,
    /// bounded `verify_*` traces) even if no sidecar is attached at startup so
    /// sidecars can be hot-attached later via `/v1/speculative` with zero reload.
    pub enable_hot_switch_taps: bool,
}

impl SpeculativePoolConfig {
    pub fn has_any_sidecar(&self) -> bool {
        self.mtp_sidecar.is_some() || self.dflash_sidecar.is_some() || self.eagle3_sidecar.is_some()
    }

    pub fn needs_mtp_hidden(&self) -> bool {
        self.enable_hot_switch_taps || self.mtp_sidecar.is_some()
    }

    pub fn needs_layer_taps(&self) -> bool {
        self.enable_hot_switch_taps
            || self.dflash_sidecar.is_some()
            || self.eagle3_sidecar.is_some()
    }

    pub fn needs_verify_traces(&self) -> bool {
        self.enable_hot_switch_taps || self.has_any_sidecar()
    }
}

/// Metadata about one currently attached sidecar in the Engine's proposer pool.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct LoadedSidecarInfo {
    pub kind: SpeculativeSidecarKind,
    pub path: String,
    pub ready: bool,
}

/// Cumulative live speculative acceptance telemetry for one strategy.
#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SpeculativeStrategyStats {
    pub requests: u64,
    pub verification_steps: u64,
    pub proposed_tokens: u64,
    pub accepted_tokens: u64,
    pub mean_accept_length: f64,
}

/// Live snapshot returned by `Engine::speculative_pool_status()` and `GET /v1/speculative`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct SpeculativePoolStatus {
    pub active_type: String,
    pub active_draft_max: usize,
    pub hot_switch_ready: bool,
    pub loaded_sidecars: Vec<LoadedSidecarInfo>,
    pub available_modes: Vec<String>,
    pub stats: std::collections::BTreeMap<String, SpeculativeStrategyStats>,
}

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

/// Generic configuration for wiring a [`KvCacheConnector`](onnx_genai_kv::KvCacheConnector)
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
    pub onnx_load_limits: onnx_runtime_loader::OnnxLoadLimits,
    /// Explicit cache/scratch policy for regular-file GGUF import. Disk authority remains in limits.
    pub gguf_import: crate::GgufImportPolicy,
    /// Explicit original vision GGUF companion. No model/marker name is inferred.
    pub mmproj: Option<crate::GgufSourceSelection>,
    /// Ordered explicit startup LoRA files; source admission precedes publication.
    pub startup_lora: Vec<crate::StartupLoraAdapter>,
    /// Register and load startup files while initially selecting only base weights.
    pub startup_lora_init_without_apply: bool,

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
    /// Native decoder device override. `None` follows the execution provider in
    /// [`onnx_genai_ort::SessionOptions`], including `ONNX_GENAI_EP`.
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
    /// (see [`onnx_runtime_session::DecodePrecision`]). Defaults to
    /// [`DecodePrecision::Model`](onnx_runtime_session::DecodePrecision::Model)
    /// (graph as authored); selecting
    /// [`Fp16`](onnx_runtime_session::DecodePrecision::Fp16) opts an
    /// fp32-activation int4/block-32 GPU decoder onto the fp16-fused kernels.
    /// A strict no-op for every other model, so the default path is unchanged.
    #[cfg(feature = "native-backend")]
    pub decode_precision: onnx_runtime_session::DecodePrecision,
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
    /// Optional distributed KV connector (DESIGN §38). Defaults to
    /// [`KvConnectorBackend::Null`], which preserves in-process-only behavior.
    pub kv_connector: KvConnectorConfig,
    /// Vendor-neutral hot, warm, and cold resource ceilings (DESIGN §26.11).
    pub limits: ResourceLimits,
    /// Finite raw/resident PCM policy, intersected with live host headroom before audio decoding.
    pub audio_decode_limits: onnx_genai_preprocess::audio::AudioDecodeLimits,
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
        decode_precision: onnx_runtime_session::DecodePrecision,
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
                    self.decode_precision = onnx_runtime_session::DecodePrecision::Model;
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

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            context_limit: None,
            onnx_load_limits: onnx_runtime_loader::OnnxLoadLimits::default(),
            gguf_import: crate::GgufImportPolicy::default(),
            mmproj: None,
            startup_lora: Vec::new(),
            startup_lora_init_without_apply: false,
            #[cfg(any(
                feature = "workflow-test-support",
                all(feature = "native-backend", any(test, feature = "test-output-staging"))
            ))]
            __test_hooks: EngineTestHooks::default(),
            decode_backend: EngineDecodeBackend::Native,
            package_variant: None,
            native_device: None,
            #[cfg(feature = "native-backend")]
            native_shared_kv_axes: None,
            #[cfg(feature = "native-backend")]
            native_shared_kv_profile_cache: None,
            native_decode_batch: None,
            native_state_files: NativeStateFilePolicy::Disabled,
            #[cfg(feature = "native-backend")]
            decode_precision: onnx_runtime_session::DecodePrecision::Model,
            page_size: 16,
            scheduler: SchedulerConfig::default(),
            draft_model: None,
            num_speculative_tokens: 4,
            speculative_mode: SpeculativeMode::None,
            speculative_pool: SpeculativePoolConfig::default(),
            auto_enable_mtp: true,
            kv_cache_dtype: KvDType::F32,
            kv_connector: KvConnectorConfig::default(),
            limits: ResourceLimits::default(),
            audio_decode_limits:
                onnx_genai_preprocess::audio::AudioDecodeLimits::APPLICATION_POLICY,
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
        config.allow_runtime_override = yaml_limits.allow_runtime_override;
        if let Some(device_policy) = yaml_weights.device_policy {
            config.device_policy = parse_device_policy(&device_policy)
                .map_err(|source| EngineConfigError::DevicePolicy { source })?;
        }
        Ok(config)
    }
}

/// Prompt input accepted by Phase 1 generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GeneratePrompt {
    /// Raw prompt text.
    Text(String),
    /// Already-tokenized prompt ids.
    TokenIds(Vec<TokenId>),
    /// Equal-length token rows for workflows with internal branches such as
    /// conditional/unconditional guidance. Native text decoders reject this form.
    TokenRows(Vec<Vec<TokenId>>),
}

impl From<String> for GeneratePrompt {
    fn from(value: String) -> Self {
        Self::Text(value)
    }
}

impl From<&str> for GeneratePrompt {
    fn from(value: &str) -> Self {
        Self::Text(value.to_string())
    }
}

#[cfg(test)]
mod resource_limit_tests {
    use super::*;

    #[test]
    fn parses_integer_bytes_and_all_supported_units() {
        let cases = [
            ("42", 42),
            ("2KiB", 2 * 1024),
            ("2MiB", 2 * 1024 * 1024),
            ("2GiB", 2 * 1024 * 1024 * 1024),
            ("2KB", 2_000),
            ("2MB", 2_000_000),
            ("2GB", 2_000_000_000),
            ("1.5KiB", 1536),
        ];
        for (input, expected) in cases {
            assert_eq!(
                parse_resource_limit(input).unwrap(),
                ResourceLimit::Bytes(expected),
                "{input}"
            );
        }
    }

    #[test]
    fn parses_fraction_and_case_insensitive_auto() {
        assert_eq!(
            parse_resource_limit("0.5").unwrap(),
            ResourceLimit::Fraction(0.5)
        );
        assert_eq!(
            parse_resource_limit("1.0").unwrap(),
            ResourceLimit::Fraction(1.0)
        );
        assert_eq!(parse_resource_limit("AuTo").unwrap(), ResourceLimit::Auto);
    }

    #[test]
    fn rejects_out_of_range_fractions_unknown_units_and_invalid_numbers() {
        for input in ["1.01", "-0.1", "NaN", "inf"] {
            let error = parse_resource_limit(input).unwrap_err().to_string();
            assert!(error.contains("invalid resource limit"), "{error}");
            assert!(error.contains("use a byte count"), "{error}");
        }
        for input in ["8TiB", "8G", "8Gi", "8XB"] {
            let error = parse_resource_limit(input).unwrap_err().to_string();
            assert!(error.contains("not supported"), "{input}: {error}");
            assert!(error.contains("8GiB"), "{input}: {error}");
        }
        for input in ["GiB", "oneGiB", "-1GiB", "1e100GiB"] {
            let error = parse_resource_limit(input).unwrap_err().to_string();
            assert!(error.contains("invalid resource limit"), "{input}: {error}");
        }
    }

    #[test]
    fn rejects_integral_unit_overflow_at_exact_boundary() {
        let error = parse_resource_limit("17179869184GiB")
            .unwrap_err()
            .to_string();
        assert!(error.contains("overflows u64"), "{error}");
        assert!(error.contains("use a smaller byte quantity"), "{error}");
    }

    #[test]
    fn engine_config_defaults_to_scheduler_resource_defaults() {
        let config = EngineConfig::default();
        assert_eq!(config.decode_backend, EngineDecodeBackend::Native);
        assert_eq!(config.limits, ResourceLimits::default());
        assert!(!config.allow_runtime_override);
    }

    #[test]
    fn yaml_limits_parse_fraction_bytes_auto_null_and_override() {
        let config = EngineConfig::from_yaml(
            r#"
    serving:
      memory:
        limits:
          vram_limit: "0.5"
          host_ram_limit: "8GiB"
          disk_spill_limit: "auto"
          allow_runtime_override: true
    "#,
        )
        .unwrap();
        assert_eq!(config.limits.vram_limit, ResourceLimit::Fraction(0.5));
        assert_eq!(
            config.limits.host_ram_limit,
            ResourceLimit::Bytes(8_u64 << 30)
        );
        assert_eq!(config.limits.disk_spill_limit, Some(ResourceLimit::Auto));
        assert!(config.allow_runtime_override);

        let disabled = EngineConfig::from_yaml(
            "serving:\n  memory:\n    limits:\n      disk_spill_limit: null\n",
        )
        .unwrap();
        assert_eq!(disabled.limits.disk_spill_limit, None);
    }

    #[test]
    fn yaml_device_policy_is_loud_and_reaches_config() {
        let config = EngineConfig::from_yaml(
            "serving:\n  memory:\n    weights:\n      device_policy: gpu_layers:2\n",
        )
        .unwrap();
        assert_eq!(config.device_policy, DevicePolicy::GpuLayers(2));

        let error = EngineConfig::from_yaml(
            "serving:\n  memory:\n    weights:\n      device_policy: gpu_layerz:2\n",
        )
        .unwrap_err()
        .to_string();
        assert!(
            error.contains("failed to parse serving.memory.weights.device_policy"),
            "{error}"
        );
    }

    #[test]
    fn yaml_accepts_numeric_fraction_and_reports_field_context() {
        for (value, expected) in [("1.0", 1.0), ("0.5", 0.5)] {
            let config = EngineConfig::from_yaml(&format!(
                "serving:\n  memory:\n    limits:\n      vram_limit: {value}\n"
            ))
            .unwrap();
            assert_eq!(config.limits.vram_limit, ResourceLimit::Fraction(expected));
        }

        let error =
            EngineConfig::from_yaml("serving:\n  memory:\n    limits:\n      vram_limit: 1.5\n")
                .unwrap_err()
                .to_string();
        assert!(error.contains("vram_limit"), "{error}");
        assert!(error.contains("outside [0, 1]"), "{error}");
    }
}

impl From<Vec<TokenId>> for GeneratePrompt {
    fn from(value: Vec<TokenId>) -> Self {
        Self::TokenIds(value)
    }
}

/// DRY (Don't Repeat Yourself) n-gram repetition controls.
#[derive(Debug, Clone, PartialEq)]
pub struct DryConfig {
    /// Penalty applied when a token would extend a repeated sequence.
    pub multiplier: f32,
    /// Exponential growth base for repetitions beyond `allowed_length`.
    pub base: f32,
    /// Repeated prefix length allowed before penalties begin.
    pub allowed_length: usize,
    /// Token sequences that stop matching across semantic boundaries.
    pub sequence_breakers: Vec<Vec<TokenId>>,
    /// Maximum recent history to inspect; None uses all prompt/generated tokens.
    pub window: Option<usize>,
}

/// Mirostat feedback algorithm version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirostatVersion {
    V1,
    V2,
}

/// Adaptive Mirostat surprise controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MirostatConfig {
    /// Target surprise, in bits.
    pub tau: f32,
    /// Feedback learning rate.
    pub eta: f32,
    /// Mirostat algorithm version.
    pub version: MirostatVersion,
}

/// XTC (eXclude Top Choices) diversity controls.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct XtcConfig {
    /// Probability of applying XTC on each sampling step.
    pub probability: f32,
    /// Minimum token probability considered a top choice.
    pub threshold: f32,
}

/// Entropy-driven temperature interval around `GenerateOptions::temperature`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DynamicTemperatureConfig {
    /// Half-width of the temperature interval; zero disables adaptation.
    pub range: f32,
    /// Power applied to normalized entropy; zero selects the upper endpoint.
    pub exponent: f32,
}

/// Target-probability selector controls. Negative targets disable adaptation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdaptivePConfig {
    pub target: f32,
    pub decay: f32,
}
impl Default for AdaptivePConfig {
    fn default() -> Self {
        Self {
            target: -1.0,
            decay: 0.9,
        }
    }
}
impl AdaptivePConfig {
    pub fn validate(self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.target.is_finite() && self.target <= 1.0,
            "adaptive_target must be finite and at most 1; use a negative value to disable adaptation"
        );
        anyhow::ensure!(
            self.decay.is_finite() && (0.0..=0.99).contains(&self.decay),
            "adaptive_decay must be finite and between 0 and 0.99"
        );
        Ok(())
    }
}

/// A stage in an explicitly ordered token-sampling pipeline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SamplerStage {
    Penalties,
    AdaptiveP,
    Infill,
    Dry,
    TopNSigma,
    TopK,
    #[serde(rename = "typ_p")]
    TypicalP,
    TopP,
    MinP,
    TopA,
    Xtc,
    Temperature,
}

impl<'de> Deserialize<'de> for SamplerStage {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = String::deserialize(deserializer)?;
        let normalized = value.to_ascii_lowercase().replace(['_', '-'], "");
        match normalized.as_str() {
            "penalties" => Ok(Self::Penalties),
            "adaptivep" => Ok(Self::AdaptiveP),
            "infill" => Ok(Self::Infill),
            "dry" => Ok(Self::Dry),
            "topnsigma" => Ok(Self::TopNSigma),
            "topk" => Ok(Self::TopK),
            "typp" | "typ" => Ok(Self::TypicalP),
            "topp" | "nucleus" => Ok(Self::TopP),
            "minp" => Ok(Self::MinP),
            "topa" => Ok(Self::TopA),
            "xtc" => Ok(Self::Xtc),
            "temperature" | "temp" => Ok(Self::Temperature),
            _ => Err(serde::de::Error::custom(format!(
                "samplers contains unsupported stage '{value}'; use penalties, adaptive_p, infill, dry, top_n_sigma, top_k, typ_p, top_p, min_p, top_a, xtc or temperature"
            ))),
        }
    }
}

/// Bounded ordered sampling stages. Empty lists intentionally apply no stages.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, Deserialize)]
#[serde(try_from = "Vec<SamplerStage>", into = "Vec<SamplerStage>")]
pub struct SamplerSequence(Vec<SamplerStage>);

impl SamplerSequence {
    pub const MAX_STAGES: usize = 64;
    pub const DEFAULT: &'static [SamplerStage] = &[
        SamplerStage::Penalties,
        SamplerStage::Dry,
        SamplerStage::TopNSigma,
        SamplerStage::TopK,
        SamplerStage::TypicalP,
        SamplerStage::TopP,
        SamplerStage::MinP,
        SamplerStage::TopA,
        SamplerStage::Xtc,
        SamplerStage::Temperature,
    ];
    pub fn new(stages: Vec<SamplerStage>) -> Result<Self, &'static str> {
        if stages.len() > Self::MAX_STAGES {
            return Err("samplers must contain at most 64 stages; shorten the requested pipeline");
        }
        Ok(Self(stages))
    }
    pub fn stages(&self) -> &[SamplerStage] {
        &self.0
    }
}
impl TryFrom<Vec<SamplerStage>> for SamplerSequence {
    type Error = &'static str;
    fn try_from(value: Vec<SamplerStage>) -> Result<Self, Self::Error> {
        Self::new(value)
    }
}
impl From<SamplerSequence> for Vec<SamplerStage> {
    fn from(value: SamplerSequence) -> Self {
        value.0
    }
}

/// Interpretation of a named bare-decoder session's supplied prompt.
/// Stateless requests already supply a complete prompt. Workflow graph inputs
/// retain their declared metadata semantics and are not concatenated by this option.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum SessionPromptMode {
    /// Append supplied tokens to the complete committed logical session history.
    #[default]
    Append,
    /// Use supplied tokens as the authoritative complete logical prompt.
    Full,
}

/// Resource and admission ceilings for contextual/regex decoder stages.
///
/// Kept separate from request-level generation intent (`max_new_tokens`,
/// sampling parameters) on [`GenerateOptions`]. When supplied, these limits
/// take precedence over the default response-derived workspace policy.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DecoderAdmissionPolicy {
    /// Optional capacity for a contextual decoder's individual retained or
    /// materialized stage, independent of the final response/constraint bound.
    /// `None` uses the eight-times-response workspace policy. Refusal is an
    /// unknown resource error, never a rejected grammar language branch.
    pub max_decoder_workspace_bytes: Option<usize>,
    /// Coarse compiled-size guard for each model regex program. `None` uses
    /// 32 MiB; shared programs are not billed again for each request/view.
    pub max_decoder_program_bytes: Option<usize>,
    /// Native regex fuel per dangerous decoder/matcher operation. `None` keeps
    /// 256 Mi units. This is not a whole-request CPU/fuel allowance; ordinary
    /// tokens and unrelated parser/template work are not converted into it.
    pub max_decoder_work_units: Option<u64>,
}

impl DecoderAdmissionPolicy {
    pub(crate) fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.max_decoder_program_bytes != Some(0),
            "max_decoder_program_bytes must be positive when supplied; provide an independent immutable-program policy or leave its 32 MiB default"
        );
        anyhow::ensure!(
            self.max_decoder_work_units != Some(0),
            "max_decoder_work_units must be positive when supplied; increase the local regex operation limit or leave the default"
        );
        anyhow::ensure!(
            self.max_decoder_workspace_bytes != Some(0),
            "max_decoder_workspace_bytes must be positive when supplied; provide a funded decoder workspace capacity or leave the default policy"
        );
        Ok(())
    }
}

/// User-controllable decoding options for Phase 1 generation.
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    /// Explicit prompt boundary for named bare-decoder sessions.
    pub session_prompt_mode: SessionPromptMode,
    /// Runtime observation identity, never serialized as model/request metadata.
    pub execution_ticket: Option<crate::execution_metrics::ExecutionTicket>,
    /// Normal stop on a newly generated newline after this wall-clock prediction
    /// budget, measured from the first selected token. None/zero disables it.
    pub max_prediction_time: Option<std::time::Duration>,
    /// Minimum space/tab characters after a generated newline; zero disables it.
    pub minimum_indent: usize,
    /// Declared adapter composition per request row. Absence uses configured
    /// startup adapter defaults, or selects the base model when no files were registered.
    /// An explicit empty row selects the base model for this request.
    pub adapter_selection: Option<crate::pipeline::AdapterSelection>,
    /// Maximum tokens to produce after the prompt (must be > 0; prefer
    /// [`Self::with_max_new_tokens`] or [`Self::try_with_max_new_tokens`]).
    pub max_new_tokens: usize,
    /// Maximum retained raw and logical content bytes during constrained decoding.
    pub max_constraint_bytes: usize,
    /// Decoder resource and admission ceilings, applied independently of
    /// request generation intent.
    pub admission: DecoderAdmissionPolicy,
    /// Declared response framing shared by grammar constraints and tool observation.
    pub response_projection: Option<crate::response_template::ResponseProjection>,
    /// Temperature at its sampling stage. Zero creates a point mass there.
    pub temperature: f32,
    /// Optional entropy-driven temperature scaling; zero range disables it.
    pub dynamic_temperature: Option<DynamicTemperatureConfig>,
    /// An explicit sequence replaces the default stage list, including omissions.
    pub sampler_order: Option<SamplerSequence>,
    /// Mask logits more than this many population standard deviations below the maximum.
    /// Non-positive values disable the mask.
    pub top_n_sigma: f32,
    /// Used only when the ordered list explicitly includes adaptive_p.
    pub adaptive_p: AdaptivePConfig,
    /// Nucleus sampling probability. Values >= 1 disable top-p filtering.
    pub top_p: f32,
    /// Keep only the top-k logits before sampling. Zero disables top-k filtering.
    pub top_k: usize,
    /// Min-p sampling threshold. Zero disables min-p filtering.
    pub min_p: f32,
    /// Top-A sampling coefficient. Zero disables Top-A filtering.
    pub top_a: f32,
    /// Locally typical cumulative probability. One disables typical filtering.
    pub typical_p: f32,
    /// Repetition penalty applied to seen tokens. One disables it; values below one reward repetition.
    pub repetition_penalty: f32,
    /// When `Some(n)`, all three penalties only consider the most recent `n`
    /// tokens of the combined prompt+generated stream. `None` uses the whole history.
    pub penalty_window: Option<usize>,
    /// Count penalty over the shared prompt/generated history window.
    pub frequency_penalty: f32,
    /// Presence penalty applied once to each token seen in the shared window.
    pub presence_penalty: f32,
    /// Explicit token biases applied before penalties, constraints and sampling.
    pub logit_bias: std::collections::BTreeMap<TokenId, LogitBias>,
    /// Optional DRY n-gram repetition penalty.
    pub dry: Option<DryConfig>,
    /// Optional adaptive Mirostat sampler.
    pub mirostat: Option<MirostatConfig>,
    /// Optional XTC top-choice exclusion.
    pub xtc: Option<XtcConfig>,
    /// If true, choose argmax after processors; otherwise sample categorically.
    pub greedy: bool,
    /// Optional seed for reproducible categorical sampling.
    pub seed: Option<u64>,
    /// Text or token sequences that terminate generation when matched as a suffix.
    pub stop_sequences: Vec<StopSequence>,
    /// A caller's optional single-id EOS override.
    ///
    /// A model may have several package-default end tokens, so callers that
    /// need a multi-id override use [`Self::eos_token_ids`].
    pub eos_token_id: Option<TokenId>,
    /// Preferred end-of-turn token for infill; must be in the effective EOS set.
    pub eot_token_id: Option<TokenId>,
    /// A caller's optional multi-id EOS override.
    ///
    /// When neither request field is set, the engine copies the package default
    /// from `package.tokenizer.special_tokens.eos_token_id`. Tokenizer assets
    /// never contribute numeric ids for v1.2 packages.
    pub eos_token_ids: Vec<TokenId>,
    /// Whether an end token terminates generation.
    pub stop_on_eos: bool,
    /// Special IDs retained in output text; stopping roles remain unchanged.
    pub preserved_tokens: BTreeSet<TokenId>,
    /// Optional maximum total context length (prompt + generated tokens).
    /// Used when model metadata does not declare `model.max_sequence_length`.
    pub max_context: Option<usize>,
    /// Optional per-request override for speculative draft width K.
    pub num_speculative_tokens: Option<usize>,
    /// Optional per-request speculative mode override.
    pub speculative_mode: Option<SpeculativeMode>,
    /// Optional constrained decoding grammar. None preserves unconstrained generation.
    pub constraint: Option<GenerateConstraint>,
    /// Resolved reasoning protocol, finite budget and optional live end signal.
    pub reasoning_budget: Option<crate::reasoning::ReasoningBudget>,
    /// Return per-token log probabilities and this many highest-probability alternatives.
    ///
    /// Values use logprob_source, defaulting to the processed sampling distribution.
    /// The chosen token is always included in `TokenLogprob::top`, in addition to the
    /// requested alternatives when it is not already among them.
    pub top_logprobs: Option<usize>,
    /// Select model-output or processed logits for probability reporting.
    pub logprob_source: LogprobSource,
    /// Force a cold start (full KV reset) even when session-persistent KV reuse
    /// is available. Default is `false`, which allows the engine to reuse cached
    /// KV state for matching prompt prefixes. Set to `true` for A/B measurement
    /// or when guaranteed-cold behaviour is required.
    pub cold_start: bool,
    /// Token length of a declared semantic prefix boundary, such as the end of a
    /// system prompt. Native hybrid decoders may snapshot loop-carried state at
    /// this boundary and reuse it for later prompts that share the prefix.
    pub semantic_prefix_len: Option<usize>,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            session_prompt_mode: SessionPromptMode::Append,
            execution_ticket: None,
            max_prediction_time: None,
            minimum_indent: 0,
            adapter_selection: None,
            max_new_tokens: 128,
            max_constraint_bytes: 4 * 1024 * 1024,
            admission: DecoderAdmissionPolicy::default(),
            response_projection: None,
            temperature: 1.0,
            dynamic_temperature: None,
            sampler_order: None,
            top_n_sigma: -1.0,
            adaptive_p: AdaptivePConfig::default(),
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            top_a: 0.0,
            typical_p: 1.0,
            repetition_penalty: 1.0,
            penalty_window: None,
            frequency_penalty: 0.0,
            presence_penalty: 0.0,
            logit_bias: Default::default(),
            dry: None,
            mirostat: None,
            xtc: None,
            greedy: true,
            seed: None,
            stop_sequences: Vec::new(),
            eos_token_id: None,
            eot_token_id: None,
            eos_token_ids: Vec::new(),
            stop_on_eos: true,
            preserved_tokens: BTreeSet::new(),
            max_context: None,
            num_speculative_tokens: None,
            speculative_mode: None,
            constraint: None,
            reasoning_budget: None,
            top_logprobs: None,
            logprob_source: LogprobSource::default(),
            cold_start: false,
            semantic_prefix_len: None,
        }
    }
}

/// Observable activity for semantic recurrent-prefix reuse.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RecurrentPrefixCacheStats {
    pub lookups: u64,
    pub hits: u64,
    pub stores: u64,
    pub restored_tokens: u64,
}

/// Sampling controls a caller explicitly requested.
///
/// Each `None` means the caller did not specify that control, so
/// [`GenerateOptions::resolve_sampling_defaults`] falls back to the model's
/// author-declared defaults and then to the runtime fallback already held in
/// [`GenerateOptions`]. This type carries the "explicit flag wins" half of the
/// precedence contract; the model-declared half lives in
/// [`GenerationDefaults`](onnx_genai_metadata::GenerationDefaults).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SamplingOverrides {
    /// Explicit greedy decision: `Some(true)` forces deterministic argmax,
    /// `Some(false)` forces stochastic sampling, `None` defers to the model's
    /// declared `do_sample` (then the runtime fallback).
    pub greedy: Option<bool>,
    /// Explicit sampling temperature.
    pub temperature: Option<f32>,
    /// Explicit nucleus (top-p) threshold.
    pub top_p: Option<f32>,
    /// Explicit top-k cutoff.
    pub top_k: Option<usize>,
}

/// A request's processor configuration failed compilation before execution.
#[derive(Debug, thiserror::Error)]
#[error("invalid generation processor configuration: {source:#}")]
pub struct ProcessorConfigurationError {
    #[source]
    source: anyhow::Error,
}
impl ProcessorConfigurationError {
    pub(crate) fn classify(source: anyhow::Error) -> anyhow::Error {
        // Preserve allocator/governor failures for serving resource policy; a
        // valid configuration does not become invalid when capacity is scarce.
        if crate::decoded_text_resource_limit(&source)
            || source.chain().any(|cause| {
                cause.is::<crate::GenerationCancelled>()
                    || cause.is::<std::collections::TryReserveError>()
                    || cause.is::<onnx_runtime_memory_api::MemoryError>()
                    || cause.is::<crate::byte_stream::ProbeError>()
                    || matches!(
                        cause.downcast_ref::<fancy_regex::Error>(),
                        Some(fancy_regex::Error::Budget(_))
                    )
            })
        {
            source
        } else {
            Self { source }.into()
        }
    }
}

/// Whether processor compilation owns retained payloads which a real serving
/// worker must admit in its actual allocation domain before stream acknowledgement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcessorAdmissionRequirement {
    RequestLocal,
    DriverOwnedProcessors,
}

impl GenerateOptions {
    /// Model metadata is authoritative; request context is only its fallback.
    /// A physical runtime capacity can narrow either source, never enlarge it.
    pub(crate) fn effective_context_limit(
        &self,
        model_max: Option<usize>,
        runtime_max: Option<usize>,
    ) -> Option<usize> {
        let configured = model_max.or(self.max_context);
        match runtime_max {
            Some(runtime) => Some(configured.map_or(runtime, |limit| limit.min(runtime))),
            None => configured,
        }
    }
    pub fn processor_admission_requirement(
        &self,
        tokenizer: &onnx_genai_model_io::Tokenizer,
    ) -> anyhow::Result<ProcessorAdmissionRequirement> {
        Ok(
            if self.response_projection.is_some()
                || self.constraint.is_some()
                || crate::byte_stream::ByteStreamContract::requests_literal_stream(tokenizer)?
            {
                ProcessorAdmissionRequirement::DriverOwnedProcessors
            } else {
                ProcessorAdmissionRequirement::RequestLocal
            },
        )
    }
    /// Resolve request-local processor capabilities before admitting generation.
    /// The decoder builds its own mutable chain when execution starts.
    pub fn validate_processors(
        &self,
        tokenizer: &onnx_genai_model_io::Tokenizer,
    ) -> anyhow::Result<()> {
        // Standalone preflight owns its allocations under an explicit finite
        // request-derived bound. Engine execution supplies its actual domain.
        let bytes=self.max_constraint_bytes.checked_add(self.max_new_tokens.checked_mul(16).context("processor validation history bound overflow; shorten max_new_tokens")?).and_then(|bytes|bytes.checked_add(tokenizer.inner().get_vocab_size(true).checked_mul(64)?)).context("processor validation payload bound overflow; shorten generation or tokenizer vocabulary")?;
        let scope = crate::ProcessorAllocationScope::standalone(
            u64::try_from(bytes)?.checked_add(crate::contextual_decoder::ContextualDecoderPlan::validation_bytes(tokenizer, self)?)
                .context("processor validation including contextual decoder exceeds addressable host budget")?);
        let mut options = self.clone();
        let execution = if matches!(
            options.constraint,
            Some(crate::GenerateConstraint::LarkCatalog { .. })
        ) {
            options.prepare_text_execution(
                Some(tokenizer),
                &scope,
                crate::text_execution::TextExecutionDemand::Required,
            )?
        } else {
            None
        };
        if let Some(execution) = &execution {
            execution.prepare_tool_catalog(&options, &crate::ToolCallPolicy::Disabled)?;
        }
        crate::processors::build_processor_chain(
            &options,
            Some(tokenizer),
            false,
            None,
            scope,
            None,
            execution,
        )
        .map(drop)
    }

    /// Validate explicit token biases against the admitted model vocabulary.
    pub fn validate_logit_bias(
        &self,
        tokenizer: &onnx_genai_model_io::Tokenizer,
    ) -> anyhow::Result<()> {
        for id in self.logit_bias.keys() {
            anyhow::ensure!(
                tokenizer.inner().id_to_token(*id).is_some(),
                "logit_bias token id {id} is absent from the model vocabulary"
            );
        }
        anyhow::ensure!(
            self.logit_bias
                .values()
                .filter(|bias| matches!(bias, LogitBias::Ban))
                .count()
                < tokenizer.inner().get_vocab_size(true),
            "logit_bias bans the entire model vocabulary; leave at least one token available"
        );
        Ok(())
    }

    /// Whether `token` ends generation.
    ///
    /// The single place that question is answered, so the fast path, the
    /// batched path and the speculative verifier cannot disagree about whether
    /// a model has finished. The engine resolves either the request override or
    /// the package default into these fields before execution.
    pub fn terminates(&self, token: TokenId) -> bool {
        self.stop_on_eos
            && (self.eos_token_ids.contains(&token) || self.eos_token_id == Some(token))
    }

    /// Whether final selection is deterministic after the processor chain.
    /// An explicit greedy policy bypasses warpers. Otherwise a temperature-zero
    /// stage creates a point mass only when that stage is present and its
    /// dynamic interval is disabled. Stage execution is a separate question:
    /// earlier penalties/filters still run before a zero-temperature stage.
    pub fn selects_greedily(&self) -> bool {
        self.greedy
            || (self.temperature == 0.0
                && (self.mirostat.is_some()
                    || self
                        .dynamic_temperature
                        .is_none_or(|dynamic| dynamic.range == 0.0))
                && (self.mirostat.is_some()
                    || self
                        .sampler_order
                        .as_ref()
                        .is_none_or(|order| order.stages().contains(&SamplerStage::Temperature))))
    }

    /// Resolve sampling controls against a model author's declared generation
    /// defaults, applying a strict precedence.
    ///
    /// Highest priority first:
    /// 1. an explicit caller override in `overrides`;
    /// 2. the author's declared default in `declared` — the `do_sample`,
    ///    `temperature`, `top_p`, and `top_k` values a model publishes in
    ///    native inference metadata;
    /// 3. the runtime fallback already stored in `self` (greedy).
    ///
    /// The runtime's hardcoded `greedy: true` is therefore used only when the
    /// caller is silent *and* the model declares nothing. It never overrides a
    /// value the model actually published — a reasoning model that ships
    /// `do_sample: true, temperature: 0.6` (precisely because greedy decoding
    /// makes it loop) now decodes stochastically by default. This keeps the
    /// runtime from baking in a decoding assumption the model contradicts
    /// (RULES.md rule 2).
    ///
    /// A zero temperature normally resolves to the global greedy policy when
    /// there is no explicit sampling override or custom stage list. An explicit
    /// sampling policy keeps the stages enabled instead: temperature zero then
    /// creates a point mass at its position. This preserves both authored model
    /// defaults and the ordered-sampling contract without discarding stages.
    pub fn resolve_sampling_defaults(
        &mut self,
        declared: Option<&GenerationDefaults>,
        overrides: &SamplingOverrides,
    ) {
        self.greedy = match overrides.greedy {
            Some(greedy) => greedy,
            None => match declared.and_then(|declared| declared.do_sample) {
                Some(do_sample) => !do_sample,
                None => self.greedy,
            },
        };
        if let Some(temperature) = overrides
            .temperature
            .or_else(|| declared.and_then(|declared| declared.temperature))
        {
            self.temperature = temperature;
        }
        if let Some(top_p) = overrides
            .top_p
            .or_else(|| declared.and_then(|declared| declared.top_p))
        {
            self.top_p = top_p;
        }
        if let Some(top_k) = overrides
            .top_k
            .or_else(|| declared.and_then(|declared| declared.top_k))
        {
            self.top_k = top_k;
        }
        // An explicit sampling override keeps ordered stage execution enabled;
        // temperature zero still determines terminal selection through the
        // shared selects_greedily() predicate.
        if self.temperature == 0.0
            && self.sampler_order.is_none()
            && overrides.greedy != Some(false)
        {
            self.greedy = true;
        }
    }

    /// Resolve sampling controls against a package's generation *contract*.
    ///
    /// The contract's defaults are authoritative. A caller may override only the
    /// fields the package structurally exposes as request-sourced workflow
    /// inputs, within the bounds those inputs declare. Every other override is
    /// rejected here rather than silently dropped: a request that asks for a
    /// temperature the package never wired to an input would otherwise decode at
    /// the package default while the caller believed their value took effect.
    ///
    /// A package with no generation contract at all has no declared override
    /// surface, so this behaves exactly like
    /// [`Self::resolve_sampling_defaults`] with no declared defaults — callers
    /// keep the runtime fallbacks, and nothing is silently discarded.
    pub fn resolve_generation_contract(
        &mut self,
        contract: Option<&GenerationContract>,
        overrides: &SamplingOverrides,
    ) -> anyhow::Result<()> {
        if let Some(contract) = contract {
            for (field, requested) in requested_overrides(overrides) {
                let Some(declared) = contract.overrides.get(field) else {
                    anyhow::bail!(
                        "generation override '{field}' is not supported by this package. \
                         Why: a package may only be overridden through fields it declares as \
                         request-sourced workflow inputs, and this one declares {}. How to fix: \
                         drop the override, or re-export the package with a workflow input for \
                         '{field}' listed under generation.overrides",
                        describe_supported(contract)
                    );
                };
                if let (Some(value), Some(constraint)) = (requested, &declared.constraint)
                    && (constraint.minimum.is_some_and(|minimum| value < minimum)
                        || constraint.maximum.is_some_and(|maximum| value > maximum))
                {
                    anyhow::bail!(
                        "generation override '{field}' = {value} is outside the range this \
                             package declares ({}..={}). Why: the request-sourced workflow input \
                             '{}' declares bounds the runtime enforces before execution. How to \
                             fix: choose a value inside the declared range",
                        constraint
                            .minimum
                            .map_or_else(|| "-inf".to_owned(), |bound| bound.to_string()),
                        constraint
                            .maximum
                            .map_or_else(|| "+inf".to_owned(), |bound| bound.to_string()),
                        declared.input,
                    );
                }
            }
        }
        self.resolve_sampling_defaults(
            contract.and_then(|contract| contract.defaults.as_ref()),
            overrides,
        );
        Ok(())
    }
}

/// The generation fields a caller actually asked to override, with the numeric
/// value when the field has one (`do_sample` is a flag, so it has none).
fn requested_overrides(overrides: &SamplingOverrides) -> Vec<(&'static str, Option<f64>)> {
    let mut requested = Vec::new();
    if overrides.greedy.is_some() {
        requested.push(("do_sample", None));
    }
    if let Some(temperature) = overrides.temperature {
        requested.push(("temperature", Some(f64::from(temperature))));
    }
    if let Some(top_p) = overrides.top_p {
        requested.push(("top_p", Some(f64::from(top_p))));
    }
    if let Some(top_k) = overrides.top_k {
        requested.push(("top_k", Some(top_k as f64)));
    }
    requested
}

fn describe_supported(contract: &GenerationContract) -> String {
    if contract.overrides.is_empty() {
        return "no overridable fields".to_owned();
    }
    format!(
        "only {}",
        contract
            .overrides
            .keys()
            .map(String::as_str)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

/// Literal-text grammars over projected response content. Unlike JSON Schema
/// policy, these preserve authored backslash/Unicode escape spellings.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum TextGrammar {
    Regex(String),
    Lark(String),
}

/// Authored raw-grammar activation conditions, resolved against the model.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GrammarTrigger {
    Token(TokenId),
    Word(String),
    Pattern(String),
    PatternFull(String),
}

/// Explicit C++ classic-locale bracket collation, independent of the host.
/// This selects bracket traits/range rules, not a different overall regex grammar.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum GrammarCollation {
    /// Preserve the existing libc++ classic-locale trigger contract.
    #[default]
    Libcxx,
    /// Match libstdc++ classic-locale element names and primary equivalence.
    Libstdcxx,
}
impl GrammarCollation {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Libcxx => "libcxx",
            Self::Libstdcxx => "libstdcxx",
        }
    }
}

/// A nonempty, bounded set of lazy activation conditions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GrammarActivation {
    triggers: Vec<GrammarTrigger>,
    collation: GrammarCollation,
}
impl GrammarActivation {
    pub fn new(triggers: Vec<GrammarTrigger>, collation: GrammarCollation) -> anyhow::Result<Self> {
        anyhow::ensure!(
            !triggers.is_empty(),
            "lazy grammar has no triggers; provide at least one token, word or pattern trigger"
        );
        anyhow::ensure!(
            triggers.len() <= 1024,
            "lazy grammar exceeds 1024 triggers; combine patterns or use fewer triggers"
        );
        Ok(Self {
            triggers,
            collation,
        })
    }
    pub fn validate_with_tokenizer(
        &self,
        tokenizer: &onnx_genai_model_io::Tokenizer,
        max_bytes: usize,
        preserved: &BTreeSet<TokenId>,
    ) -> anyhow::Result<()> {
        crate::gbnf::lazy::validate_activation(tokenizer, self, max_bytes, preserved)
    }
    /// Validate only the tokenizer-level word contract for samplers whose
    /// upstream raw-Lark path intentionally ignores lazy pattern/token effects.
    pub fn validate_words_with_tokenizer(
        &self,
        tokenizer: &onnx_genai_model_io::Tokenizer,
        preserved: &BTreeSet<TokenId>,
    ) -> anyhow::Result<()> {
        crate::gbnf::lazy::validate_words(tokenizer, self, preserved)
    }
    pub fn collation(&self) -> GrammarCollation {
        self.collation
    }
    pub fn triggers(&self) -> &[GrammarTrigger] {
        &self.triggers
    }
}

/// Logical spelling consumed by a prepared multi-root grammar view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrammarSpelling {
    Literal,
    CanonicalXml,
}

/// Built-in constrained decoding grammars. Prefix fields apply to raw text;
/// leave them empty when response_projection owns the declared assistant prefill.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum GenerateConstraint {
    /// A Lark envelope referencing independent `@parameter_N` JSON roots.
    /// This carries source, not a precompiled graph or a request authority.
    /// The Engine compiles and admits it once together with tool observation.
    LarkCatalog {
        grammar: String,
        parameters: std::collections::BTreeMap<String, serde_json::Value>,
        /// None is an unrestricted generic wire; Some requires one usable selected root.
        selected: Option<BTreeSet<String>>,
        prefix: String,
        spelling: GrammarSpelling,
    },
    /// llama.cpp GBNF over the raw newly generated stream, including channel
    /// markers and model-token references. Assistant prefill is not consumed.
    Gbnf {
        grammar: String,
        activation: Option<GrammarActivation>,
    },
    /// JSON Schema over newly generated raw bytes after a trigger. Before
    /// activation output is unconstrained; assistant prefill is not consumed.
    LazyJsonSchema {
        schema: String,
        activation: GrammarActivation,
    },
    /// Raw llguidance Lark over new model output, without assistant-prefill
    /// consumption or response-content projection. Keep the %llguidance header.
    RawLark { grammar: String },
    /// Constrain the existing prefix plus new output to prefixes of one JSON value.
    /// EOS requires a complete value; explicit stops and length limits may truncate it.
    Json {
        /// Existing assistant content consumed by the grammar, excluded from new output.
        prefix: String,
    },
    /// Constrain output to a JSON value accepted by the provided JSON Schema.
    JsonSchema {
        /// Serialized JSON Schema for the complete value.
        schema: String,
        /// Existing assistant text, excluded from newly generated output.
        prefix: String,
    },
    /// Constrain output to text matching the provided Rust regular expression.
    Regex {
        pattern: String,
        /// Existing assistant prefill consumed by the grammar, excluded from new output.
        prefix: String,
    },
    /// Constrain existing prefix plus output to the provided llguidance Lark grammar.
    Lark {
        /// Grammar over projected content, or raw text without response_projection.
        grammar: String,
        /// Existing text consumed by the grammar, excluded from newly generated output.
        prefix: String,
    },
}

impl GenerateOptions {
    pub(crate) fn prepare_text_execution(
        &mut self,
        tokenizer: Option<&onnx_genai_model_io::Tokenizer>,
        scope: &crate::ProcessorAllocationScope,
        demand: crate::text_execution::TextExecutionDemand,
    ) -> anyhow::Result<Option<std::sync::Arc<crate::text_execution::PreparedTextExecution>>> {
        if self.response_projection.is_none()
            && matches!(
                demand,
                crate::text_execution::TextExecutionDemand::IfProjected
            )
        {
            return Ok(None);
        }
        let resources = self.text_resources()?;
        let template = self
            .response_projection
            .as_ref()
            .map(|projection| projection.template().clone());
        let execution = crate::text_execution::PreparedTextExecution::prepare(
            template, tokenizer, resources, scope,
        )?;
        if let Some(projection) = &mut self.response_projection {
            projection.prepare_request(tokenizer, resources, execution.clone())?;
        }
        Ok(Some(execution))
    }

    /// The request's selections plus the resolved model framing symbols.
    pub fn effective_preserved_tokens(&self) -> BTreeSet<TokenId> {
        let mut selected = self.preserved_tokens.clone();
        if let Some(ids) = self
            .response_projection
            .as_ref()
            .and_then(|projection| projection.preserved_tokens())
        {
            selected.extend(ids);
        }
        selected
    }
    /// Validate output token selection against the actual model vocabulary.
    pub fn validate_preserved_tokens(
        &self,
        tokenizer: &onnx_genai_model_io::Tokenizer,
    ) -> anyhow::Result<()> {
        if let Some(projection) = &self.response_projection
            && projection.prepared().is_some()
        {
            projection.validate_tokenizer(tokenizer)?;
        }
        for id in self.effective_preserved_tokens() {
            anyhow::ensure!(
                tokenizer.inner().id_to_token(id).is_some(),
                "preserved_tokens contains absent token ID {id}; choose IDs from the model tokenizer vocabulary"
            );
        }
        Ok(())
    }
    /// Set a guaranteed-positive `max_new_tokens` budget.
    #[must_use]
    pub fn with_max_new_tokens(mut self, tokens: std::num::NonZeroUsize) -> Self {
        self.max_new_tokens = tokens.get();
        self
    }

    /// Validate and set `max_new_tokens`, rejecting zero immediately.
    pub fn try_with_max_new_tokens(mut self, tokens: usize) -> anyhow::Result<Self> {
        let nonzero = std::num::NonZeroUsize::new(tokens)
            .ok_or_else(|| anyhow::anyhow!("max_new_tokens must be greater than zero"))?;
        self.max_new_tokens = nonzero.get();
        Ok(self)
    }

    pub(crate) fn validate(&self) -> anyhow::Result<()> {
        if self.max_new_tokens == 0 {
            anyhow::bail!("max_new_tokens must be greater than zero");
        }
        anyhow::ensure!(
            self.max_constraint_bytes > 0,
            "max_constraint_bytes must be greater than zero; configure a positive constraint text byte budget"
        );
        self.admission.validate()?;
        anyhow::ensure!(
            !matches!(
                self.constraint,
                Some(
                    GenerateConstraint::Gbnf { .. }
                        | GenerateConstraint::RawLark { .. }
                        | GenerateConstraint::LazyJsonSchema { .. }
                )
            ) || self.stop_on_eos,
            "raw grammar requires stop_on_eos=true; allow root completion to terminate the generation"
        );
        self.adaptive_p.validate()?;
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            anyhow::bail!("temperature must be finite and non-negative");
        }
        if let Some(dynamic) = self.dynamic_temperature {
            anyhow::ensure!(
                dynamic.range.is_finite() && dynamic.range >= 0.0,
                "dynatemp_range must be finite and non-negative"
            );
            anyhow::ensure!(
                dynamic.exponent.is_finite() && dynamic.exponent >= 0.0,
                "dynatemp_exponent must be finite and non-negative"
            );
            anyhow::ensure!(
                (self.temperature + dynamic.range).is_finite(),
                "temperature + dynatemp_range must be finite; reduce the requested range"
            );
        }
        if !self.top_n_sigma.is_finite() {
            anyhow::bail!("top_n_sigma must be finite; use a non-positive value to disable it");
        }
        if !self.top_p.is_finite() || self.top_p < 0.0 {
            anyhow::bail!("top_p must be finite and non-negative");
        }
        if !self.min_p.is_finite() || !(0.0..=1.0).contains(&self.min_p) {
            anyhow::bail!("min_p must be finite and between 0 and 1");
        }
        if !self.top_a.is_finite() || !(0.0..=1.0).contains(&self.top_a) {
            anyhow::bail!("top_a must be finite and between 0 and 1");
        }
        if !self.typical_p.is_finite() || !(0.0..=1.0).contains(&self.typical_p) {
            anyhow::bail!("typical_p must be finite and between 0 and 1");
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            anyhow::bail!("repetition_penalty must be finite and greater than zero");
        }
        if !self.frequency_penalty.is_finite() {
            anyhow::bail!("frequency_penalty must be finite");
        }
        if !self.presence_penalty.is_finite() {
            anyhow::bail!("presence_penalty must be finite");
        }
        for (id, bias) in &self.logit_bias {
            if let LogitBias::Add(value) = bias
                && !value.is_finite()
            {
                anyhow::bail!(
                    "logit_bias[{id}] must be finite; use LogitBias::Ban to exclude a token"
                );
            }
        }
        if let Some(dry) = &self.dry {
            if !dry.multiplier.is_finite() || dry.multiplier < 0.0 {
                anyhow::bail!("dry multiplier must be finite and non-negative");
            }
            if !dry.base.is_finite() || dry.base < 1.0 {
                anyhow::bail!("dry base must be finite and at least 1");
            }
            anyhow::ensure!(
                dry.sequence_breakers
                    .iter()
                    .all(|breaker| !breaker.is_empty()),
                "DRY sequence breakers must contain at least one token"
            );
            if dry.allowed_length == 0 {
                anyhow::bail!("dry allowed_length must be greater than zero");
            }
        }
        if let Some(mirostat) = self.mirostat {
            if !mirostat.tau.is_finite() || mirostat.tau <= 0.0 {
                anyhow::bail!("mirostat tau must be finite and greater than zero");
            }
            if !mirostat.eta.is_finite() || mirostat.eta <= 0.0 {
                anyhow::bail!("mirostat eta must be finite and greater than zero");
            }
        }
        if let Some(xtc) = self.xtc {
            if !xtc.probability.is_finite() || !(0.0..=1.0).contains(&xtc.probability) {
                anyhow::bail!("xtc probability must be finite and between 0 and 1");
            }
            if !xtc.threshold.is_finite() || !(0.0..=1.0).contains(&xtc.threshold) {
                anyhow::bail!("xtc threshold must be finite and between 0 and 1");
            }
        }
        if self.max_context == Some(0) {
            anyhow::bail!("max_context must be greater than zero when provided");
        }
        if self.num_speculative_tokens == Some(0) {
            anyhow::bail!("num_speculative_tokens must be greater than zero when provided");
        }
        if let Some(SpeculativeMode::PromptLookup { ngram, max_tokens }) = &self.speculative_mode {
            if *ngram == 0 {
                anyhow::bail!("prompt-lookup ngram must be greater than zero");
            }
            if *max_tokens == 0 {
                anyhow::bail!("prompt-lookup max_tokens must be greater than zero");
            }
        }
        if let Some(SpeculativeMode::Mtp(config)) = &self.speculative_mode {
            validate_mtp_config(config)?;
        }
        if let Some(SpeculativeMode::Eagle3(config)) = &self.speculative_mode {
            validate_eagle3_config(config)?;
        }
        Ok(())
    }
}

pub(crate) fn validate_mtp_config(config: &MtpConfig) -> anyhow::Result<()> {
    if config.head_model.as_os_str().is_empty() {
        anyhow::bail!("MTP head_model must not be empty");
    }
    if config.target_hidden_output.is_empty() {
        anyhow::bail!("MTP target_hidden_output must not be empty");
    }
    if config.embedding_weights.as_os_str().is_empty()
        || config.lm_head_weights.as_os_str().is_empty()
    {
        anyhow::bail!("MTP embedding_weights and lm_head_weights must not be empty");
    }
    if config.vocab_size == 0 || config.hidden_size == 0 {
        anyhow::bail!("MTP vocab_size and hidden_size must be greater than zero");
    }
    if config.num_speculative_tokens == 0 {
        anyhow::bail!("MTP num_speculative_tokens must be greater than zero");
    }
    Ok(())
}

pub(crate) fn validate_resolved_mtp_config(config: &ResolvedMtpConfig) -> anyhow::Result<()> {
    validate_mtp_config(&config.public_config)?;
    if config.mtp_hidden_output.is_empty() {
        anyhow::bail!("MTP mtp_hidden_output must not be empty");
    }
    if config
        .mtp_state_output
        .as_ref()
        .is_some_and(|name| name.is_empty())
    {
        anyhow::bail!("MTP mtp_state_output must not be empty when provided");
    }
    if config.hc_mult == 0 {
        anyhow::bail!("MTP hc_mult must be greater than zero");
    }
    if config.target_hidden_layout == MtpHiddenLayout::Bsh && config.hc_mult != 1 {
        anyhow::bail!("MTP BSH target_hidden_layout requires hc_mult == 1");
    }
    if config.hc_mult > 1 && config.mtp_state_output.is_none() {
        anyhow::bail!("MTP hc_mult > 1 requires mtp_state_output");
    }
    for (field, source) in [
        ("embedding_weights", &config.embedding_weights),
        ("lm_head_weights", &config.lm_head_weights),
    ] {
        let empty = match source {
            MtpWeightSource::File(path) => path.as_os_str().is_empty(),
            MtpWeightSource::TargetInitializer(name) => name.is_empty(),
        };
        if empty {
            anyhow::bail!("MTP {field} must not be empty");
        }
    }
    Ok(())
}

pub(crate) fn validate_eagle3_config(config: &Eagle3Config) -> anyhow::Result<()> {
    anyhow::ensure!(
        !config.target_hidden_outputs.is_empty(),
        "EAGLE target_hidden_outputs must declare at least one actual feature output; match the head graph's fused input width"
    );
    for (index, name) in config.target_hidden_outputs.iter().enumerate() {
        anyhow::ensure!(
            !name.is_empty() && !config.target_hidden_outputs[..index].contains(name),
            "EAGLE target_hidden_outputs[{index}] '{name}' is empty or repeated; declare each actual feature output once in concatenation order"
        );
    }
    if config.vocab_size == 0 || config.hidden_size == 0 {
        anyhow::bail!("EAGLE-3 vocab_size and hidden_size must be greater than zero");
    }
    if config.num_speculative_tokens == 0 {
        anyhow::bail!("EAGLE-3 num_speculative_tokens must be greater than zero");
    }
    Ok(())
}

#[cfg(test)]
mod mtp_config_tests {
    use super::*;

    #[test]
    fn canonical_mtp_configuration_keeps_metadata_and_runtime_policy_separate() {
        let metadata: onnx_genai_metadata::InferenceMetadata = serde_yaml::from_str(include_str!(
            "../../../tests/fixtures/tiny-mtp-full/inference_metadata.yaml"
        ))
        .expect("canonical MTP fixture parses");
        onnx_genai_metadata::validate_metadata(&metadata)
            .expect("canonical MTP fixture is a complete portable contract");
        let config = ResolvedMtpConfig::from_canonical_metadata(
            &metadata,
            Path::new("/models/target"),
            32,
            99,
        )
        .expect("canonical MTP configuration resolves");

        assert_eq!(
            config.public_config.head_model,
            Path::new("/models/target/mtp/model.onnx.textproto")
        );
        assert_eq!(config.public_config.target_hidden_output, "hidden_states.0");
        assert_eq!(config.public_config.hidden_size, 16);
        assert_eq!(config.public_config.num_speculative_tokens, 7);
        assert_eq!(config.target_hidden_layout, MtpHiddenLayout::Bsh);
        assert_eq!(config.hc_mult, 1);
        assert_eq!(config.mtp_state_output, None);
        assert_eq!(config.cache_scope(), MtpCacheScope::ProposalLocal);
        validate_resolved_mtp_config(&config).expect("resolved config validates");
    }

    #[test]
    fn mtp_validation_enforces_hc_layout_and_state_contract() {
        let mut config = ResolvedMtpConfig {
            recurrent_cells: Vec::new(),
            public_config: MtpConfig {
                head_model: "mtp/model.onnx".into(),
                target_hidden_output: "hidden_states".into(),
                embedding_weights: "embedding.f32".into(),
                lm_head_weights: "lm_head.f32".into(),
                vocab_size: 32,
                hidden_size: 16,
                kv_mode: MtpDraftKvMode::HiddenThreaded,
                num_speculative_tokens: 4,
            },
            target_hidden_layout: MtpHiddenLayout::Bshc,
            embedding_weights: MtpWeightSource::File("embedding.f32".into()),
            lm_head_weights: MtpWeightSource::File("lm_head.f32".into()),
            hc_mult: 0,
            mtp_hidden_input: "hidden_states".into(),
            mtp_embedding_input: "inputs_embeds".into(),
            mtp_hidden_output: "mtp_hidden".into(),
            mtp_state_output: Some("mtp_state".into()),
            proposal_state: onnx_genai_metadata::MtpProposalState::ProposalLocal,
            kernel_state_lifetime: onnx_genai_metadata::MtpKernelStateLifetime::ProposalLocal,
        };
        assert!(
            validate_resolved_mtp_config(&config)
                .unwrap_err()
                .to_string()
                .contains("hc_mult")
        );

        config.hc_mult = 2;
        config.mtp_state_output = None;
        assert!(
            validate_resolved_mtp_config(&config)
                .unwrap_err()
                .to_string()
                .contains("mtp_state_output")
        );

        config.target_hidden_layout = MtpHiddenLayout::Bsh;
        config.mtp_state_output = Some("mtp_state".into());
        assert!(
            validate_resolved_mtp_config(&config)
                .unwrap_err()
                .to_string()
                .contains("requires hc_mult == 1")
        );
    }
}

/// Evaluate a prompt without committing any generated token.
#[derive(Debug, Clone)]
pub struct PrefillRequest {
    pub prompt: GeneratePrompt,
    pub max_context: Option<usize>,
    /// Re-evaluate the complete prompt instead of loading an existing prefix.
    pub cold_start: bool,
}

/// Actual prompt evaluation and the prefix reused from an earlier request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefillResult {
    /// Actual prompt work; generation counts and duration remain zero.
    pub timings: GenerationTimings,
    pub prompt_tokens: usize,
    pub prefix_cache_hit_len: usize,
    /// Materialized cache retained after commit, independent of input reuse.
    pub retained_cache_tokens: usize,
}

/// A single generation request.
#[derive(Debug, Clone)]
pub struct GenerateRequest {
    /// Prompt text or token ids.
    pub prompt: GeneratePrompt,
    /// Decoding options.
    pub options: GenerateOptions,
}

impl GenerateRequest {
    pub fn new(prompt: impl Into<GeneratePrompt>) -> Self {
        Self {
            prompt: prompt.into(),
            options: GenerateOptions::default(),
        }
    }
}

/// Transport-neutral policy for interpreting generated tool-call envelopes.
///
/// The serving layer translates its request vocabulary into this type. The
/// engine then owns parsing, policy enforcement, transaction commit, and the
/// resulting stop reason.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ToolCallPolicy {
    /// Do not interpret tool-like generated text.
    #[default]
    Disabled,
    /// Tool calls are allowed, but ordinary assistant text is also valid.
    Auto,
    /// At least one valid tool call is required.
    Required,
    /// Every generated call must name this exact function.
    Specific { function: String },
    /// An additional immutable transaction-wide count bound. The requirement
    /// remains one existing mode; nesting intersects bounds rather than
    /// creating a second policy meaning.
    Bounded {
        maximum: std::num::NonZeroUsize,
        requirement: Box<ToolCallPolicy>,
    },
    /// Immutable independently-rooted parameter schemas, compiled at cold
    /// request admission and checked before provisional/final publication.
    ParameterSchemas {
        schemas: std::sync::Arc<std::collections::BTreeMap<String, serde_json::Value>>,
        requirement: Box<ToolCallPolicy>,
    },
}

impl ToolCallPolicy {
    pub fn observes_output(&self) -> bool {
        !matches!(self.requirement(), Self::Disabled)
    }
    pub fn bounded(self, maximum: std::num::NonZeroUsize) -> Self {
        Self::Bounded {
            maximum,
            requirement: Box::new(self),
        }
    }
    pub fn requirement(&self) -> &Self {
        let mut policy = self;
        while let Self::Bounded { requirement, .. } | Self::ParameterSchemas { requirement, .. } =
            policy
        {
            policy = requirement;
        }
        policy
    }
    pub fn with_parameter_schemas(
        self,
        schemas: std::collections::BTreeMap<String, serde_json::Value>,
    ) -> Self {
        Self::ParameterSchemas {
            schemas: std::sync::Arc::new(schemas),
            requirement: Box::new(self),
        }
    }
    pub fn parameter_schemas(
        &self,
    ) -> Option<&std::collections::BTreeMap<String, serde_json::Value>> {
        let mut policy = self;
        loop {
            match policy {
                Self::ParameterSchemas { schemas, .. } => return Some(schemas),
                Self::Bounded { requirement, .. } => policy = requirement,
                _ => return None,
            }
        }
    }
    pub fn maximum_calls(&self) -> usize {
        let mut maximum = onnx_genai_metadata::MAX_TOOL_CALLS;
        let mut policy = self;
        loop {
            match policy {
                Self::Bounded {
                    maximum: bound,
                    requirement,
                } => {
                    maximum = maximum.min(bound.get());
                    policy = requirement;
                }
                Self::ParameterSchemas { requirement, .. } => policy = requirement,
                _ => break,
            }
        }
        maximum
    }
}

/// A generation request with an explicit scheduler priority.
#[derive(Debug, Clone)]
pub struct PrioritizedGenerateRequest {
    pub session_id: SessionId,
    pub request: GenerateRequest,
    pub priority: Priority,
}

/// A prioritized request that becomes visible to the engine after a decode-step count.
#[derive(Debug, Clone)]
pub struct ScheduledGenerateArrival {
    pub arrival_step: usize,
    pub request: PrioritizedGenerateRequest,
}

/// Result for one request driven through the priority scheduler.
#[derive(Debug, Clone, PartialEq)]
pub struct PrioritizedGenerateResult {
    pub session_id: SessionId,
    pub result: GenerateResult,
}

/// Why generation stopped.
#[non_exhaustive]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FinishReason {
    /// A generated line failed its requested minimum indentation.
    IndentationLimit,
    /// Prediction time elapsed and a new newline was committed.
    PredictionTimeLimit,
    /// The configured maximum number of new tokens was reached.
    MaxTokens,
    /// The configured EOS token was generated.
    EosToken,
    /// A stop sequence matched; index refers to `GenerateOptions::stop_sequences`.
    StopSequence { index: usize },
    /// The model context window was reached before another decode step could run.
    Length,
    /// Staged generated output completed a declared tool-call protocol.
    ToolCalls,
}

impl FinishReason {
    /// An external generation ceiling can stop a valid channel prefix before
    /// its outer framing closes; it does not admit an unfinished tool call.
    pub(crate) fn permits_incomplete_channel(&self) -> bool {
        matches!(self, Self::MaxTokens | Self::Length)
    }
}

/// Scheduler admission reduced the requested generation ceiling to preserve the
/// shared KV byte-budget guarantee.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerationBudgetCap {
    pub requested_max_new_tokens: usize,
    pub admitted_max_new_tokens: usize,
    pub requested_bytes: u64,
    pub admitted_bytes: u64,
    pub available_bytes: u64,
}

/// Final generation output.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateResult {
    /// Canonical declared channels, prepared inside the output transaction.
    pub channels: Option<crate::ResponseChannels>,
    /// Token-aligned declared channel deltas, read without matching again.
    pub channel_fragments: crate::ChannelTextFragments,
    /// Measured decoder work, absent when the executor has no timing contract.
    pub timings: Option<GenerationTimings>,
    /// Detokenized generated text with retained Host/process allocation ownership.
    pub text: crate::Utf8Text,
    /// Resolved output policy used when reconstructing per-token publication.
    pub preserved_tokens: BTreeSet<TokenId>,
    /// Generated token ids, excluding prompt tokens.
    pub token_ids: crate::TokenIds,
    /// Prepared token text for probability rendering or buffered publication.
    /// Empty when no consumer requested fragments; read without retokenizing.
    pub text_fragments: crate::TokenTextFragments,
    /// Termination reason.
    pub finish_reason: FinishReason,
    /// Tool calls parsed and committed by the generation transaction.
    ///
    /// Empty unless `finish_reason` is [`FinishReason::ToolCalls`].
    pub tool_calls: Vec<onnx_genai_metadata::ToolCall>,
    /// Number of prompt/context tokens whose KV state was reused from the prefix cache.
    pub prefix_cache_hit_len: usize,
    /// Materialized token state retained after this transaction. Zero when the
    /// executor exposes no retained token-cache contract; never input reuse.
    pub retained_cache_tokens: usize,
    /// Per-generated-token log probabilities, or `None` when not requested.
    pub logprobs: Option<crate::GenerationLogprobs>,
    /// Present when scheduler admission capped `max_new_tokens` below the
    /// requested value to keep the conservative KV byte reservation valid.
    pub budget_cap: Option<GenerationBudgetCap>,
}

/// Distribution used for requested token log probabilities.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum LogprobSource {
    /// Original model output, before grammar, penalties, temperature or truncation.
    Model,
    /// Logits after the processor chain, before the final token selector.
    #[default]
    Processed,
    /// Effective default sampler distribution, including a greedy point mass.
    Sampling,
}

/// Immutable numeric probability payload, allocated in its request Host domain.
/// Selected ID/score occupy slot zero; sorted alternatives occupy the remainder.
#[derive(Debug)]
struct TokenProbabilityValues {
    ids: crate::ProcessorArray<TokenId>,
    scores: crate::ProcessorArray<f32>,
    top_len: usize,
}
impl PartialEq for TokenProbabilityValues {
    fn eq(&self, other: &Self) -> bool {
        self.top_len == other.top_len
            && self.ids.as_slice()[..=self.top_len] == other.ids.as_slice()[..=other.top_len]
            && self.scores.as_slice()[..=self.top_len] == other.scores.as_slice()[..=other.top_len]
    }
}

/// Log probabilities for one generated token. Cloning shares the already-funded
/// primitive numeric payload; no mutable Vec or unaccounted deep copy escapes.
#[derive(Debug, Clone)]
pub struct TokenLogprob {
    numeric: std::sync::Arc<TokenProbabilityValues>,
    pub(crate) prepared_top: Option<crate::canonical_decode_bound::PreparedAlternativeText>,
}
impl PartialEq for TokenLogprob {
    fn eq(&self, other: &Self) -> bool {
        self.numeric == other.numeric && self.prepared_top == other.prepared_top
    }
}

/// Borrowed view over the separately owned primitive ID and score arrays.
#[derive(Debug, Clone, Copy)]
pub struct TopLogprobs<'a> {
    ids: &'a [TokenId],
    scores: &'a [f32],
}
impl<'a> TopLogprobs<'a> {
    pub fn len(self) -> usize {
        self.ids.len()
    }
    pub fn is_empty(self) -> bool {
        self.ids.is_empty()
    }
    pub fn first(self) -> Option<(TokenId, f32)> {
        self.get(0)
    }
    pub fn get(self, index: usize) -> Option<(TokenId, f32)> {
        self.ids
            .get(index)
            .zip(self.scores.get(index))
            .map(|(&id, &score)| (id, score))
    }
    pub fn iter(
        self,
    ) -> impl ExactSizeIterator<Item = (TokenId, f32)> + DoubleEndedIterator + Clone + 'a {
        self.ids.iter().copied().zip(self.scores.iter().copied())
    }
}
impl TokenLogprob {
    /// Copy caller-provided scores directly into primitive managed arrays.
    /// Admission covers both arrays before a scored result can be published.
    pub fn new(
        scope: &crate::ProcessorAllocationScope,
        token_id: TokenId,
        logprob: f32,
        top: &[(TokenId, f32)],
    ) -> anyhow::Result<Self> {
        Self::from_indexed(scope, token_id, logprob, top.len(), |index| top[index])
    }
    fn from_indexed(
        scope: &crate::ProcessorAllocationScope,
        token_id: TokenId,
        logprob: f32,
        top_len: usize,
        pair: impl Fn(usize) -> (TokenId, f32),
    ) -> anyhow::Result<Self> {
        let length = top_len.checked_add(1).ok_or_else(|| anyhow::anyhow!(
            "probability record has too many alternatives; reduce top_logprobs to fit this platform"
        ))?;
        let mut ids = crate::processor_memory::PendingProcessorArray::new(
            scope
                .allocate(length, crate::ProcessorAllocationRole::Probabilities)
                .map_err(|error| {
                    error.context(
                        "admit probability token-ID array before publishing a scored record",
                    )
                })?,
        );
        let mut scores = crate::processor_memory::PendingProcessorArray::new(
            scope.allocate(length, crate::ProcessorAllocationRole::Probabilities).map_err(|error|error.context("admit probability score array while preserving its pending token-ID candidate"))?,
        );
        ids.as_mut_slice()[0] = token_id;
        scores.as_mut_slice()[0] = logprob;
        for index in 0..top_len {
            let (id, score) = pair(index);
            ids.as_mut_slice()[index + 1] = id;
            scores.as_mut_slice()[index + 1] = score;
        }
        Self::from_arrays(ids, scores, top_len)
    }
    pub(crate) fn from_arrays(
        ids: crate::processor_memory::PendingProcessorArray<TokenId>,
        scores: crate::processor_memory::PendingProcessorArray<f32>,
        top_len: usize,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            ids.len() == scores.len() && top_len < ids.len(),
            "probability arrays contain {} IDs and {} scores for {top_len} alternatives; preserve one selected slot and matching primitive storage before publication",
            ids.len(),
            scores.len()
        );
        Ok(Self {
            numeric: std::sync::Arc::new(TokenProbabilityValues {
                ids: ids.publish(),
                scores: scores.publish(),
                top_len,
            }),
            prepared_top: None,
        })
    }
    pub fn token_id(&self) -> TokenId {
        self.numeric.ids.as_slice()[0]
    }
    pub fn logprob(&self) -> f32 {
        self.numeric.scores.as_slice()[0]
    }
    pub fn top(&self) -> TopLogprobs<'_> {
        let end = self.numeric.top_len + 1;
        TopLogprobs {
            ids: &self.numeric.ids.as_slice()[1..end],
            scores: &self.numeric.scores.as_slice()[1..end],
        }
    }
    /// Unchosen alternatives expose the incremental delta of a fork at this
    /// boundary, without imposing hypothetical EOF. A selected alternative
    /// uses the actual committed fragment, including any terminal tail.
    pub fn alternative_text(&self, index: usize) -> anyhow::Result<Option<&crate::Utf8Text>> {
        let texts = self.prepared_top.as_ref().ok_or_else(|| anyhow::anyhow!("probability alternative text was not prepared before commit; use the shared decoder publication boundary"))?;
        texts.validate_record(self)?;
        let (id, _) = self.top().get(index).ok_or_else(|| anyhow::anyhow!("probability alternative index {index} exceeds {} scored entries; preserve the scored record", self.top().len()))?;
        if id == self.token_id() {
            return Ok(None);
        }
        texts.text().get(index).map(Some).ok_or_else(|| anyhow::anyhow!("prepared probability alternative is missing its UTF8 owner; preserve the scored record"))
    }
}

/// Cumulative decoder measurements at a committed token boundary.
///
/// Prompt time ends at the first forward's logits. Generation time counts
/// token selection and subsequent forward/policy work; callback delivery and
/// scheduler suspension are excluded. The first generated token consumes no
/// additional generation forward, matching llama.cpp's rate denominator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GenerationTimings {
    /// Actual speculative verification counters at this committed boundary.
    /// Absent when no speculative verification has run.
    pub speculative: Option<crate::SpeculativeStats>,
    pub prompt_tokens: usize,
    pub cached_prompt_tokens: usize,
    pub generated_tokens: usize,
    pub prompt_elapsed: std::time::Duration,
    pub generation_elapsed: std::time::Duration,
}

/// Per-token streaming event shape for future callback/iterator APIs.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateToken {
    /// Canonical incremental declared channels; None denotes plain raw text.
    pub channels: Option<crate::ResponseChannels>,
    /// Cumulative measurements taken before external publication of this token.
    pub timings: Option<GenerationTimings>,
    /// Probability for this committed token, when requested.
    pub logprob: Option<TokenLogprob>,
    pub token_id: TokenId,
    /// Incrementally decoded text, including required decoder lookbehind.
    /// May be empty while a UTF-8 sequence is incomplete; terminal delivery
    /// includes any pending text. Staged output may defer a changing prefix.
    pub text: crate::Utf8Text,
    pub finish_reason: Option<FinishReason>,
}

/// Streaming callback shape. Returning an error aborts generation.
pub type GenerateTokenCallback<'a> = dyn FnMut(GenerateToken) -> anyhow::Result<()> + Send + 'a;

#[cfg(test)]
mod sampling_defaults_tests {
    use super::*;
    use onnx_genai_metadata::GenerationDefaults;

    fn declared(do_sample: Option<bool>, temperature: Option<f32>) -> GenerationDefaults {
        GenerationDefaults {
            do_sample,
            temperature,
            top_k: None,
            top_p: None,
            repetition_penalty: None,
            num_beams: None,
            num_return_sequences: None,
            min_length: None,
            max_length: None,
            length_penalty: None,
            no_repeat_ngram_size: None,
            diversity_penalty: None,
            early_stopping: None,
        }
    }

    // Row 1: model declares sampling, caller is silent -> the model's regime is used.
    #[test]
    fn model_sampling_used_when_no_flags() {
        let mut options = GenerateOptions::default();
        let model = GenerationDefaults {
            top_p: Some(0.95),
            top_k: Some(40),
            ..declared(Some(true), Some(0.6))
        };
        options.resolve_sampling_defaults(Some(&model), &SamplingOverrides::default());
        assert!(!options.greedy, "model do_sample=true must disable greedy");
        assert_eq!(options.temperature, 0.6);
        assert_eq!(options.top_p, 0.95);
        assert_eq!(options.top_k, 40);
    }

    // Row 2: explicit --greedy wins even when the model asks to sample.
    #[test]
    fn explicit_greedy_overrides_model_sampling() {
        let mut options = GenerateOptions::default();
        let model = declared(Some(true), Some(0.6));
        let overrides = SamplingOverrides {
            greedy: Some(true),
            ..SamplingOverrides::default()
        };
        options.resolve_sampling_defaults(Some(&model), &overrides);
        assert!(
            options.greedy,
            "explicit greedy must beat model do_sample=true"
        );
    }

    // Row 3: model declares nothing -> greedy fallback is preserved.
    #[test]
    fn greedy_fallback_when_model_declares_nothing() {
        let mut options = GenerateOptions::default();
        assert!(options.greedy);
        options.resolve_sampling_defaults(None, &SamplingOverrides::default());
        assert!(options.greedy, "no declaration and no flags stays greedy");
        // A declaration that omits do_sample is equally silent on the greedy question.
        let mut options = GenerateOptions::default();
        options
            .resolve_sampling_defaults(Some(&declared(None, None)), &SamplingOverrides::default());
        assert!(options.greedy);
    }

    // An explicit `--greedy` override is applied and the caller's explicit
    // temperature travels with it. This pins override precedence and value
    // pass-through; it does *not* exercise temperature-0 handling, because the
    // greedy result here is driven by `greedy: Some(true)`, not by the zero.
    // (The `temperature == 0 -> greedy` mapping is pinned separately below.)
    #[test]
    fn explicit_greedy_override_is_applied_and_keeps_its_temperature() {
        let mut options = GenerateOptions::default();
        let model = declared(Some(true), Some(0.6));
        let overrides = SamplingOverrides {
            greedy: Some(true),
            temperature: Some(0.0),
            ..SamplingOverrides::default()
        };
        options.resolve_sampling_defaults(Some(&model), &overrides);
        assert!(
            options.greedy,
            "explicit greedy=Some(true) must win over model do_sample=true"
        );
        assert_eq!(
            options.temperature, 0.0,
            "the caller's explicit temperature must be carried through"
        );
    }

    // The resolver itself maps a resolved `temperature == 0.0` to greedy, even
    // when the caller left `greedy` unspecified and the model asks to sample.
    // This is the property the old test name falsely claimed: here the greedy
    // result is driven purely by the zero temperature, not by an explicit
    // greedy flag. Answers "what does `temperature: Some(0.0)` without `greedy`
    // do?" — deterministic argmax, never stochastic sampling at zero.
    #[test]
    fn resolved_temperature_zero_forces_greedy_without_explicit_greedy() {
        let mut options = GenerateOptions::default();
        let model = declared(Some(true), Some(0.6));
        let overrides = SamplingOverrides {
            greedy: None,
            temperature: Some(0.0),
            ..SamplingOverrides::default()
        };
        options.resolve_sampling_defaults(Some(&model), &overrides);
        assert!(
            options.greedy,
            "temperature 0 must collapse to greedy even against model do_sample=true"
        );
        assert_eq!(options.temperature, 0.0);

        // A model that itself declares temperature 0 alongside do_sample=true is
        // likewise resolved to greedy, with no caller override at all.
        let mut options = GenerateOptions::default();
        let model = declared(Some(true), Some(0.0));
        options.resolve_sampling_defaults(Some(&model), &SamplingOverrides::default());
        assert!(
            options.greedy,
            "a model-declared temperature of 0 also collapses to greedy"
        );
    }

    // Explicit sampling flags win over a model that declares greedy, and the
    // caller's value is kept while unspecified controls fall back to the model.
    #[test]
    fn explicit_sampling_overrides_model_greedy_and_keeps_caller_values() {
        let mut options = GenerateOptions::default();
        let model = GenerationDefaults {
            top_p: Some(0.9),
            ..declared(Some(false), Some(0.3))
        };
        let overrides = SamplingOverrides {
            greedy: Some(false),
            temperature: Some(0.8),
            ..SamplingOverrides::default()
        };
        options.resolve_sampling_defaults(Some(&model), &overrides);
        assert!(
            !options.greedy,
            "explicit sampling must beat model do_sample=false"
        );
        assert_eq!(options.temperature, 0.8, "caller temperature wins");
        assert_eq!(
            options.top_p, 0.9,
            "unspecified top_p falls back to the model"
        );
    }

    // do_sample=false is honored as an explicit greedy declaration by the model.
    #[test]
    fn model_do_sample_false_selects_greedy() {
        let mut options = GenerateOptions {
            greedy: false,
            ..Default::default()
        };
        options.resolve_sampling_defaults(
            Some(&declared(Some(false), None)),
            &SamplingOverrides::default(),
        );
        assert!(options.greedy, "model do_sample=false must select greedy");
    }
}

#[cfg(test)]
mod generation_contract_tests {
    use super::*;
    use onnx_genai_metadata::{GenerationOverride, GenerationOverrideConstraint};

    fn contract() -> GenerationContract {
        GenerationContract {
            defaults: Some(GenerationDefaults {
                do_sample: Some(true),
                temperature: Some(0.6),
                ..GenerationDefaults::default()
            }),
            overrides: [(
                "temperature".to_owned(),
                GenerationOverride {
                    input: "request.temperature".to_owned(),
                    constraint: Some(GenerationOverrideConstraint {
                        minimum: Some(0.0),
                        maximum: Some(2.0),
                    }),
                },
            )]
            .into_iter()
            .collect(),
        }
    }

    #[test]
    fn a_declared_override_within_its_declared_bounds_is_applied() {
        let mut options = GenerateOptions::default();
        options
            .resolve_generation_contract(
                Some(&contract()),
                &SamplingOverrides {
                    temperature: Some(1.25),
                    ..SamplingOverrides::default()
                },
            )
            .expect("declared override");
        assert_eq!(options.temperature, 1.25);
        assert!(!options.greedy);
    }

    #[test]
    fn an_undeclared_override_fails_loudly_instead_of_being_dropped() {
        let mut options = GenerateOptions::default();
        let error = options
            .resolve_generation_contract(
                Some(&contract()),
                &SamplingOverrides {
                    top_k: Some(40),
                    ..SamplingOverrides::default()
                },
            )
            .expect_err("top_k is not wired to a request input");
        let message = error.to_string();
        assert!(message.contains("top_k"), "{message}");
        assert!(message.contains("only temperature"), "{message}");
    }

    #[test]
    fn an_override_outside_its_declared_range_fails_loudly() {
        let mut options = GenerateOptions::default();
        let error = options
            .resolve_generation_contract(
                Some(&contract()),
                &SamplingOverrides {
                    temperature: Some(9.0),
                    ..SamplingOverrides::default()
                },
            )
            .expect_err("9.0 exceeds the declared maximum");
        let message = error.to_string();
        assert!(message.contains("request.temperature"), "{message}");
        assert!(message.contains("0..=2"), "{message}");
    }

    #[test]
    fn package_defaults_are_authoritative_when_the_caller_is_silent() {
        let mut options = GenerateOptions::default();
        options
            .resolve_generation_contract(Some(&contract()), &SamplingOverrides::default())
            .expect("no override requested");
        assert_eq!(options.temperature, 0.6);
        assert!(
            !options.greedy,
            "declared do_sample: true must win over the runtime fallback"
        );
    }

    #[test]
    fn a_package_without_a_contract_keeps_the_runtime_fallbacks() {
        let mut options = GenerateOptions::default();
        options
            .resolve_generation_contract(
                None,
                &SamplingOverrides {
                    temperature: Some(0.9),
                    ..SamplingOverrides::default()
                },
            )
            .expect("no contract to violate");
        assert_eq!(options.temperature, 0.9);
    }
}

#[cfg(test)]
mod processor_error_classification_tests {
    #[test]
    fn allocation_failure_retains_its_type_instead_of_becoming_invalid_configuration() {
        let error = Vec::<u8>::new().try_reserve(usize::MAX).unwrap_err();
        let classified = super::ProcessorConfigurationError::classify(
            anyhow::Error::new(error).context("allocate valid compiled processor storage"),
        );
        assert!(
            classified
                .downcast_ref::<std::collections::TryReserveError>()
                .is_some()
        );
        assert!(
            classified
                .downcast_ref::<super::ProcessorConfigurationError>()
                .is_none()
        );
        let configuration = super::ProcessorConfigurationError::classify(anyhow::anyhow!(
            "unsupported declared pattern"
        ));
        assert!(configuration.is::<super::ProcessorConfigurationError>());
    }
}

#[cfg(test)]
mod processor_admission_tests {
    use super::*;
    #[test]
    fn constraints_require_actual_driver_scope_while_standalone_validation_still_checks_semantics()
    -> anyhow::Result<()> {
        let tokenizer = onnx_genai_model_io::Tokenizer::from_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../tests/fixtures/tiny-llm/tokenizer.json"
        ))?;
        let mut options = GenerateOptions::default();
        assert_eq!(
            options.processor_admission_requirement(&tokenizer)?,
            ProcessorAdmissionRequirement::RequestLocal
        );
        options.constraint = Some(GenerateConstraint::Regex {
            pattern: "[".into(),
            prefix: String::new(),
        });
        assert_eq!(
            options.processor_admission_requirement(&tokenizer)?,
            ProcessorAdmissionRequirement::DriverOwnedProcessors
        );
        assert!(
            options.validate_processors(&tokenizer).is_err(),
            "standalone callers retain actual grammar validation; only serving defers to its owned pre-SSE driver handshake"
        );
        Ok(())
    }
}

#[cfg(test)]
mod probability_output_ownership_tests {
    use super::*;
    #[test]
    fn probability_numeric_aliases_retain_values_after_original_drop() -> anyhow::Result<()> {
        let scope = crate::ProcessorAllocationScope::standalone(4096);
        let original = TokenLogprob::new(&scope, 7, -0.5, &[(9, -1.5)])?;
        let alias = original.clone();
        drop(original);
        assert_eq!(alias.token_id(), 7);
        assert_eq!(alias.logprob(), -0.5);
        assert_eq!(alias.top().get(0), Some((9, -1.5)));
        Ok(())
    }
    #[test]
    fn probability_major_array_refusal_allows_healthy_retry_and_preserves_old_values()
    -> anyhow::Result<()> {
        let scope = crate::ProcessorAllocationScope::standalone(64);
        let old = TokenLogprob::new(&scope, 7, -0.5, &[])?;
        let pressure = scope.reserve_external(52, crate::ProcessorAllocationRole::Probabilities)?;
        assert!(TokenLogprob::new(&scope, 9, -1.0, &[]).is_err());
        assert_eq!(old.token_id(), 7);
        assert_eq!(old.logprob(), -0.5);
        drop(pressure);
        let retry = TokenLogprob::new(&scope, 9, -1.0, &[])?;
        assert_eq!(retry.token_id(), 9);
        assert_eq!(old.token_id(), 7);
        Ok(())
    }
}

#[cfg(test)]
mod context_limit_tests {
    use super::GenerateOptions;
    #[test]
    fn effective_context_uses_model_then_request_fallback_then_runtime_capacity() {
        let options = GenerateOptions {
            max_context: Some(8),
            ..Default::default()
        };
        assert_eq!(options.effective_context_limit(Some(32), None), Some(32));
        assert_eq!(
            options.effective_context_limit(Some(32), Some(16)),
            Some(16)
        );
        assert_eq!(options.effective_context_limit(None, Some(16)), Some(8));
        assert_eq!(options.effective_context_limit(None, None), Some(8));
        let options = GenerateOptions::default();
        assert_eq!(options.effective_context_limit(None, Some(16)), Some(16));
        assert_eq!(options.effective_context_limit(None, None), None);
    }

    #[test]
    fn backend_config_and_max_new_tokens_validation() {
        let mut config = super::EngineConfig {
            native_device: Some(crate::NativeDecodeDevice::Cpu),
            native_decode_batch: Some(4),
            ..Default::default()
        };
        #[cfg(feature = "native-backend")]
        {
            config.native_shared_kv_axes = Some(vec![(
                "past_key".to_owned(),
                2,
                crate::NativeDecodeExtent::Query,
            )]);
        }
        config = config.with_backend_config(super::BackendConfig::Ort);
        assert_eq!(config.decode_backend, super::EngineDecodeBackend::Ort);
        assert_eq!(config.native_device, None);
        assert_eq!(config.native_decode_batch, None);
        #[cfg(feature = "native-backend")]
        assert!(config.native_shared_kv_axes.is_none());

        let err = GenerateOptions::default()
            .try_with_max_new_tokens(0)
            .expect_err("zero max_new_tokens must be rejected");
        assert!(err.to_string().contains("greater than zero"), "{err}");

        let ok = GenerateOptions::default()
            .with_max_new_tokens(std::num::NonZeroUsize::new(32).unwrap());
        assert_eq!(ok.max_new_tokens, 32);
    }
}
