use super::*;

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
