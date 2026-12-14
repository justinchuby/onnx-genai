//! Shared boundary-aware canonical decoder plan. Regex replacement content is
//! literal. String-list boundaries remain intact until an authored Fuse/byte
//! decoder changes them. Publication and grammar use the same plan; the exact
//! terminal path is also the oracle for optimized regular streaming nodes.
use crate::{ProcessorAllocationRole, ProcessorAllocationScope, ProcessorExternalAdmission};
use anyhow::{Context, ensure};
use fancy_regex::budget::ExecutionBudget;
use onnx_genai_model_io::Tokenizer;
use std::{
    collections::BTreeSet,
    sync::{Arc, OnceLock},
};
use tokenizers::{Decoder as _, decoders::DecoderWrapper};

/// An implementation workspace/materialization limit is an unknown result,
/// not a language rejection. The caller may prepare a larger resource grant
/// without changing its grammar or final-output constraint.
#[derive(Debug, thiserror::Error)]
#[error(
    "{stage} needs {requested} working bytes with a {limit}-byte decoder workspace limit; increase GenerateOptions::max_decoder_workspace_bytes with matching Host/process headroom and retry; no token/grammar rejection was established"
)]
pub(crate) struct DecoderResourceExceeded {
    pub(crate) stage: &'static str,
    pub(crate) requested: usize,
    pub(crate) limit: usize,
}
/// A finite funded history capacity is a resource boundary, never logical EOF.
#[derive(Debug, thiserror::Error)]
#[error(
    "contextual token history needs {requested_tokens} retained token slots with capacity {capacity_tokens}; increase max_decoder_workspace_bytes with matching Host/process headroom and retry; no generation terminal or language rejection was established"
)]
pub(crate) struct DecoderHistoryResourceExceeded {
    pub(crate) requested_tokens: usize,
    pub(crate) capacity_tokens: usize,
}

// Existing mutable-layout accounting includes the numeric token ID and its
// simultaneous string-list/clone bookkeeping. The ID portion gets its own real
// ProcessorHistory owner; the remaining envelope is charged exactly once.
const HISTORY_LAYOUT_BYTES: usize = 64;

/// The actual user-declared final output limit is a request constraint.
#[derive(Debug, thiserror::Error)]
#[error(
    "canonical output delta needs {requested} bytes with {limit} bytes remaining in the explicit response/constraint allowance; shorten final text or increase that output budget"
)]
pub(crate) struct DecoderOutputExceeded {
    pub(crate) requested: usize,
    pub(crate) limit: usize,
}
pub(crate) fn check_working_capacity(
    bytes: usize,
    limit: usize,
    stage: &'static str,
) -> anyhow::Result<()> {
    if bytes > limit {
        Err(DecoderResourceExceeded {
            stage,
            requested: bytes,
            limit,
        }
        .into())
    } else {
        Ok(())
    }
}
pub(crate) fn check_output_capacity(bytes: usize, limit: usize) -> anyhow::Result<()> {
    if bytes > limit {
        Err(DecoderOutputExceeded {
            requested: bytes,
            limit,
        }
        .into())
    } else {
        Ok(())
    }
}

const SPECIFICATION_BYTES: usize = 4 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
pub(crate) struct DecoderLimits {
    pub(crate) output_bytes: usize,
    pub(crate) history_tokens: usize,
    pub(crate) generation_tokens: usize,
    pub(crate) stage_bytes: usize,
    pub(crate) immutable_program_bytes: usize,
    pub(crate) work: u64,
}
impl DecoderLimits {
    pub(crate) fn request(
        tokenizer: &Tokenizer,
        options: &crate::GenerateOptions,
    ) -> anyhow::Result<Self> {
        ensure!(
            options.max_constraint_bytes > 0 && options.max_new_tokens > 0,
            "contextual decoding requires positive max_constraint_bytes and max_new_tokens; configure finite response and token budgets"
        );
        let resources = options.text_resources()?;
        let immutable_program_bytes = resources.program_bytes();
        let configured_stage_cap = resources.workspace_bytes()?;
        // Unlimited receives a provisional one-token layout. The actual
        // capacity is solved after the real Regex workspace is known.
        let history_tokens = if options.max_new_tokens == usize::MAX {
            1
        } else {
            options.max_new_tokens
        };
        Self::layout(
            tokenizer,
            options,
            history_tokens,
            configured_stage_cap,
            immutable_program_bytes,
        )
    }
    fn layout(
        tokenizer: &Tokenizer,
        options: &crate::GenerateOptions,
        history_tokens: usize,
        configured_stage_cap: usize,
        immutable_program_bytes: usize,
    ) -> anyhow::Result<Self> {
        let raw = tokenizer
            .maximum_stored_string_bytes()
            .saturating_mul(history_tokens)
            .min(configured_stage_cap);
        let mut bound = StageBound {
            bytes: raw,
            units: history_tokens,
            maximum: raw,
        };
        if let Some(decoder) = tokenizer.inner().get_decoder() {
            bound.apply(decoder, configured_stage_cap);
        } else {
            // The canonical tokenizer without a decoder joins visible token
            // strings with one ASCII space, including explicit empty units.
            bound.bytes = bound
                .bytes
                .saturating_add(history_tokens.saturating_sub(1))
                .min(configured_stage_cap);
            bound.maximum = bound.maximum.max(bound.bytes);
        }
        Ok(Self {
            output_bytes: options.max_constraint_bytes,
            history_tokens,
            generation_tokens: options.max_new_tokens,
            stage_bytes: bound.maximum.max(1),
            // A Unicode property can require a large compiled program even when only
            // a short response is possible. Text and matcher capacities are
            // deliberately separate authorities.
            immutable_program_bytes,
            work: options.text_resources()?.work_units(),
        })
    }
}

/// Upper bounds follow authored decoder cardinality and expansion semantics,
/// starting at the tokenizer's cached maximum stored string length. Saturation
/// selects the explicit configured stage cap; it never authorizes more text.
struct StageBound {
    bytes: usize,
    units: usize,
    maximum: usize,
}
impl StageBound {
    fn apply(&mut self, decoder: &DecoderWrapper, cap: usize) {
        match decoder {
            DecoderWrapper::Sequence(sequence) => {
                for stage in sequence.get_decoders() {
                    self.apply(stage, cap);
                }
                return;
            }
            DecoderWrapper::Replace(replace) => {
                self.bytes = self
                    .bytes
                    .saturating_add(
                        self.bytes
                            .saturating_add(self.units)
                            .saturating_mul(replace.content.len()),
                    )
                    .min(cap);
            }
            DecoderWrapper::ByteFallback(_) => self.bytes = self.bytes.saturating_mul(3).min(cap),
            DecoderWrapper::ByteLevel(_) => {
                self.bytes = self.bytes.saturating_mul(3).min(cap);
                self.units = 1;
            }
            DecoderWrapper::Fuse(_) => self.units = 1,
            DecoderWrapper::WordPiece(_) => {
                self.bytes = self.bytes.saturating_add(self.units).min(cap)
            }
            DecoderWrapper::BPE(value) if value.suffix.is_empty() => {
                self.bytes = self
                    .bytes
                    .saturating_mul(2)
                    .saturating_add(self.units)
                    .min(cap)
            }
            DecoderWrapper::CTC(value)
                if value.cleanup && value.word_delimiter_token.is_empty() =>
            {
                self.bytes = self
                    .bytes
                    .saturating_mul(2)
                    .saturating_add(self.units)
                    .min(cap)
            }
            DecoderWrapper::BPE(_)
            | DecoderWrapper::CTC(_)
            | DecoderWrapper::Metaspace(_)
            | DecoderWrapper::Strip(_) => {}
        }
        self.maximum = self.maximum.max(self.bytes);
    }
}

enum Stage {
    JoinTokens,
    Replace {
        specification: Arc<crate::regex_replace::RegexReplacement>,
    },
    Strip {
        character: char,
        start: usize,
        stop: usize,
        path: String,
    },
    Canonical {
        decoder: DecoderWrapper,
        path: String,
    },
}

pub(crate) struct ContextualDecoderPlan {
    tokenizer: Tokenizer,
    stages: Vec<Stage>,
    preserved: BTreeSet<u32>,
    limits: DecoderLimits,
    _preparation: Arc<ProcessorExternalAdmission>,
    regex_workspace_limit: u64,
    text_execution: Option<Arc<crate::text_execution::PreparedTextExecution>>,
    terminal_publication: bool,
    streaming_contract: OnceLock<Arc<crate::byte_stream::ByteStreamContract>>,
}

fn flatten<'a>(
    decoder: &'a DecoderWrapper,
    path: String,
    output: &mut Vec<(&'a DecoderWrapper, String)>,
) {
    if let DecoderWrapper::Sequence(sequence) = decoder {
        for (index, child) in sequence.get_decoders().iter().enumerate() {
            flatten(child, format!("{path}.decoders[{index}]"), output);
        }
    } else {
        output.push((decoder, path));
    }
}
impl ContextualDecoderPlan {
    pub(crate) fn required(tokenizer: &Tokenizer) -> anyhow::Result<bool> {
        fn visit(decoder: &DecoderWrapper) -> anyhow::Result<bool> {
            match decoder {
                DecoderWrapper::Sequence(sequence) => {
                    for child in sequence.get_decoders() {
                        if visit(child)? {
                            return Ok(true);
                        }
                    }
                    Ok(false)
                }
                DecoderWrapper::Replace(replace) => {
                    Ok(crate::byte_stream::replace_is_regex(replace))
                }
                _ => Ok(false),
            }
        }
        tokenizer
            .inner()
            .get_decoder()
            .map(visit)
            .transpose()
            .map(|v| v.unwrap_or(false))
    }
    pub(crate) fn prepare(
        tokenizer: &Tokenizer,
        options: &crate::GenerateOptions,
        scope: &ProcessorAllocationScope,
        execution: Option<Arc<crate::text_execution::PreparedTextExecution>>,
    ) -> anyhow::Result<Option<Arc<Self>>> {
        Self::prepare_owned(tokenizer, options, scope, execution)
            .map_err(crate::decoded_text_control::classify)
    }
    fn prepare_owned(
        tokenizer: &Tokenizer,
        options: &crate::GenerateOptions,
        scope: &ProcessorAllocationScope,
        execution: Option<Arc<crate::text_execution::PreparedTextExecution>>,
    ) -> anyhow::Result<Option<Arc<Self>>> {
        let text_execution = execution.or_else(|| {
            options
                .response_projection
                .as_ref()
                .and_then(|projection| projection.prepared())
                .cloned()
        });
        // A catalog owner does not change actual decoder/projection capabilities.
        if !Self::required(tokenizer)?
            && !options
                .response_projection
                .as_ref()
                .is_some_and(|projection| projection.template().needs_owned_prefix())
        {
            return Ok(None);
        }
        let limits = DecoderLimits::request(tokenizer, options)?;
        // Only request descriptor/workspace staging is newly allocated here.
        // Matching programs and cached layout profiles came from model load;
        // their separate import policy never reports them as newly allocated.
        let preparation_bytes = Self::preparation_bytes(tokenizer)?;
        let preparation=Arc::new(scope.reserve_external(preparation_bytes,ProcessorAllocationRole::Scratch)
            .context("admit contextual decoder descriptors before allocating them; release host/process memory or reduce tokenizer/response size")?);
        let preparation_budget = ExecutionBudget::precompiled(
            limits.work,
            u64::try_from(options.text_resources()?.workspace_bytes()?)?,
            crate::decoded_text_control::probe(),
        );
        let _budget = preparation_budget.enter();
        if let Some(decoder) = tokenizer.inner().get_decoder() {
            crate::regex_program::check_decoder(decoder, limits.immutable_program_bytes)?;
        }
        let mut source = Vec::new();
        if let Some(decoder) = tokenizer.inner().get_decoder() {
            flatten(decoder, "tokenizer.decoder".into(), &mut source);
        }
        let mut stages = Vec::new();
        if tokenizer.inner().get_decoder().is_none() {
            stages.push(Stage::JoinTokens);
        }
        let mut specification = 0usize;
        for (decoder, path) in source {
            match decoder {
                DecoderWrapper::Replace(replace) => {
                    specification = specification
                        .checked_add(crate::byte_stream::contextual_replace_specification_bytes(
                            replace,
                        )?)
                        .context("contextual Replace specification size overflows")?;
                    ensure!(
                        specification <= SPECIFICATION_BYTES,
                        "{path} contextual Replace specification exceeds {SPECIFICATION_BYTES} bytes; shorten patterns/content"
                    );
                    let specification = crate::regex_replace::RegexReplacement::prepare(
                        replace.compiled_regex().clone(),
                        replace.content.clone(),
                        path,
                        limits.stage_bytes,
                        preparation.clone(),
                        &preparation_budget,
                    )?;
                    stages.push(Stage::Replace { specification });
                }
                DecoderWrapper::Strip(strip) => stages.push(Stage::Strip {
                    character: strip.content,
                    start: strip.start,
                    stop: strip.stop,
                    path,
                }),
                _ => stages.push(Stage::Canonical {
                    decoder: decoder.clone(),
                    path,
                }),
            }
        }
        let mut plan = Self {
            tokenizer: tokenizer.clone(),
            stages,
            preserved: options.effective_preserved_tokens(),
            limits,
            _preparation: preparation,
            regex_workspace_limit: u64::try_from(options.text_resources()?.workspace_bytes()?)?,
            text_execution,
            terminal_publication: Self::required(tokenizer)?,
            streaming_contract: OnceLock::new(),
        };
        if options.max_new_tokens == usize::MAX {
            plan.resolve_unlimited_history(options)?;
        }
        Ok(Some(Arc::new(plan)))
    }
    /// Installed exactly once by the prepared catalogue that proved this shape.
    /// The contract retains this plan's descriptor grant/specs, not the plan Arc,
    /// so this authority has no plan/catalogue reference cycle.
    pub(crate) fn install_streaming_contract(
        &self,
        contract: Arc<crate::byte_stream::ByteStreamContract>,
    ) -> anyhow::Result<()> {
        ensure!(
            self.streaming_shape(),
            "only a structurally proved canonical shape may install streaming terminal authority"
        );
        self.streaming_contract.set(contract).map_err(|_|anyhow::anyhow!("contextual plan already has a streaming authority; reuse its prepared catalogue rather than mixing decoder contracts"))
    }
    fn decode_streaming(
        &self,
        contract: &crate::byte_stream::ByteStreamContract,
        ids: &[u32],
        budget: &Arc<ExecutionBudget>,
    ) -> anyhow::Result<String> {
        let mut stream = contract.new_state();
        let mut output = Vec::new();
        let mut work = crate::byte_stream::StreamWork::with_matcher_budget(
            usize::try_from(self.limits.work)?,
            budget.clone(),
        );
        for &id in ids {
            let piece = contract.pieces.get(id as usize).with_context(|| {
                format!("canonical streaming token{id} is absent from its actual vocabulary")
            })?;
            let kind = *contract
                .kinds
                .get(id as usize)
                .context("canonical streaming token lost its resolved boundary kind")?;
            let bytes = stream.step_with_work(
                piece,
                kind,
                self.limits.output_bytes.saturating_sub(output.len()),
                &mut work,
            )?;
            check_output_capacity(
                output
                    .len()
                    .checked_add(bytes.len())
                    .context("canonical streaming output length overflows")?,
                self.limits.output_bytes,
            )?;
            output.extend_from_slice(&bytes);
        }
        // This closes the authored fused unit only at a real caller terminal.
        // It does not materialize raw/intermediate history as an extra oracle.
        output.extend(stream.finish_with_work(
            self.limits.output_bytes.saturating_sub(output.len()),
            &mut work,
        )?);
        check_output_capacity(output.len(), self.limits.output_bytes)?;
        String::from_utf8(output).context("proved canonical streaming plan emitted invalid final UTF8; report decoder/source mismatch")
    }
    pub(crate) fn preparation_funding(&self) -> &Arc<ProcessorExternalAdmission> {
        &self._preparation
    }
    pub(crate) fn requires_terminal_publication(&self) -> bool {
        self.terminal_publication
    }
    pub(crate) fn streaming_shape(&self) -> bool {
        let mut boundary = false;
        let mut fused = false;
        for stage in &self.stages {
            match stage {
                Stage::Replace { .. } | Stage::Strip { .. } if !boundary => {}
                Stage::Canonical {
                    decoder: DecoderWrapper::ByteLevel(_),
                    ..
                } if !boundary => {
                    boundary = true;
                    fused = true;
                }
                Stage::Canonical {
                    decoder: DecoderWrapper::ByteFallback(_),
                    ..
                } if !boundary => {
                    boundary = true;
                }
                Stage::Canonical {
                    decoder: DecoderWrapper::Fuse(_),
                    ..
                } => {
                    boundary = true;
                    fused = true;
                }
                Stage::Replace { .. } | Stage::Strip { .. } if fused => {}
                _ => return false,
            }
        }
        fused
    }
    pub(crate) fn regex_specification(
        &self,
        path: &str,
    ) -> Option<&Arc<crate::regex_replace::RegexReplacement>> {
        self.stages.iter().find_map(|stage| match stage {
            Stage::Replace { specification } if specification.path == path => Some(specification),
            _ => None,
        })
    }
    pub(crate) fn limits(&self) -> DecoderLimits {
        self.limits
    }
    pub(crate) fn preserved(&self) -> &BTreeSet<u32> {
        &self.preserved
    }
    pub(crate) fn text_execution(
        &self,
    ) -> Option<&Arc<crate::text_execution::PreparedTextExecution>> {
        self.text_execution.as_ref()
    }
    pub(crate) fn catalogue_budget(&self) -> Arc<ExecutionBudget> {
        self.operation_budget(crate::decoded_text_control::probe())
    }
    pub(crate) fn operation_budget(
        &self,
        cancelled: Arc<dyn Fn() -> bool + Send + Sync>,
    ) -> Arc<ExecutionBudget> {
        ExecutionBudget::precompiled(self.limits.work, self.regex_workspace_limit, cancelled)
    }
    fn replacement_count(tokenizer: &Tokenizer) -> anyhow::Result<u64> {
        fn count(decoder: &DecoderWrapper) -> Option<u64> {
            match decoder {
                DecoderWrapper::Sequence(sequence) => sequence
                    .get_decoders()
                    .iter()
                    .try_fold(0u64, |n, d| n.checked_add(count(d)?)),
                DecoderWrapper::Replace(_) => Some(1),
                _ => Some(0),
            }
        }
        tokenizer
            .inner()
            .get_decoder()
            .map(count)
            .unwrap_or(Some(0))
            .context("contextual decoder replacement count overflows")
    }
    fn preparation_bytes(tokenizer: &Tokenizer) -> anyhow::Result<u64> {
        // Existing descriptor/vocabulary staging allowance. No matcher/compiler
        // is created here: model programs use an independent actual-layout
        // policy and the import index has its own real caller-owned columns.
        tokenizer
            .canonical_serialized_bytes()
            .checked_mul(8)
            .context("contextual descriptor staging allowance overflows; reduce tokenizer metadata")
    }
    fn mutable_bytes(limits: DecoderLimits) -> anyhow::Result<u64> {
        u64::try_from(limits.stage_bytes)?
            .checked_mul(8)
            .and_then(|n| {
                u64::try_from(limits.history_tokens)
                    .ok()?
                    .checked_mul(u64::try_from(HISTORY_LAYOUT_BYTES).ok()?)?
                    .checked_add(n)
            })
            .context(
                "contextual mutable decoder workspace overflows; shorten history/output budget",
            )
    }
    /// Standalone preflight must admit the same descriptor and simultaneous
    /// publication/constraint workspace as execution, rather than its previous
    /// token-local processor-only allowance. This is not a new memory domain.
    pub(crate) fn validation_bytes(
        tokenizer: &Tokenizer,
        options: &crate::GenerateOptions,
    ) -> anyhow::Result<u64> {
        if !Self::required(tokenizer)?
            && !options
                .response_projection
                .as_ref()
                .is_some_and(|projection| projection.template().needs_owned_prefix())
        {
            return Ok(0);
        }
        let limits = DecoderLimits::request(tokenizer, options)?;
        // This sizes the standalone validation domain only. Execution charges
        // the measured published NFA state/edge payload before mutable state is
        // instantiated; it does not reserve this whole allowance in Host.
        // This permissive validation-domain allowance is not a physical peak proof; transient decoder/compiler/RSS closure remains a separate acceptance.
        let spec_allowance = u64::try_from(limits.stage_bytes)?
            .checked_mul(8)
            .and_then(|n| {
                u64::try_from(limits.immutable_program_bytes)
                    .ok()?
                    .checked_mul(16)?
                    .checked_add(n)
            })
            .and_then(|n| n.checked_mul(Self::replacement_count(tokenizer).ok()?))
            .context("contextual preflight stream allowance overflows")?;
        let mutable_bound = if options.max_new_tokens == usize::MAX {
            u64::try_from(
                options.admission.max_decoder_workspace_bytes.unwrap_or(
                    options
                        .max_constraint_bytes
                        .checked_mul(8)
                        .context("default contextual validation workspace overflows")?,
                ),
            )?
        } else {
            Self::mutable_bytes(limits)?
        };
        let mutable = mutable_bound
            .checked_add(spec_allowance)
            .and_then(|n| n.checked_mul(2))
            .context("contextual preflight mutable allowance overflows")?;
        Self::preparation_bytes(tokenizer)?
            .checked_add(mutable)
            .context("contextual preflight compiler/workspace sum overflows")
    }

    fn workspace_bytes_for(&self, limits: DecoderLimits) -> anyhow::Result<u64> {
        let mut specs = 0u64;
        for stage in &self.stages {
            if let Stage::Replace { specification } = stage {
                let bytes = specification.workspace_bytes_for_limit(limits.stage_bytes)?;
                specs = if self.streaming_shape() {
                    specs
                        .checked_add(bytes)
                        .context("contextual stream state sum overflows")?
                } else {
                    specs.max(bytes)
                };
            }
        }
        // Non-fused terminal decode executes one unit/stage matcher at a time;
        // fused stream states retain all stages concurrently. Both use the
        // actual compiled NFA state/edge bound independently of text capacity.
        Self::mutable_bytes(limits)?
            .checked_add(specs)
            .context("contextual decoder text/matcher workspace sum overflows")
    }
    pub(crate) fn workspace_bytes(&self) -> anyhow::Result<u64> {
        self.workspace_bytes_for(self.limits)
    }
    fn resolve_unlimited_history(
        &mut self,
        options: &crate::GenerateOptions,
    ) -> anyhow::Result<()> {
        let allowance = options.admission.max_decoder_workspace_bytes.unwrap_or(
            options
                .max_constraint_bytes
                .checked_mul(8)
                .context("default realtime decoder workspace overflows")?,
        );
        let minimum = self.workspace_bytes_for(self.limits)?;
        if minimum > u64::try_from(allowance)? {
            return Err(DecoderResourceExceeded {
                stage: "minimum contextual history/matcher layout",
                requested: usize::try_from(minimum).unwrap_or(usize::MAX),
                limit: allowance,
            }
            .into());
        }
        // The existing per-token layout is a lower bound only. Every proposed
        // capacity is checked using the same total mutable-layout function that
        // reservation uses, including text stages and measured Regex overhead.
        let mut low = 1usize;
        let mut high = (allowance / HISTORY_LAYOUT_BYTES).max(1);
        while low < high {
            let middle = low + (high - low).div_ceil(2);
            let candidate = DecoderLimits::layout(
                &self.tokenizer,
                options,
                middle,
                allowance,
                self.limits.immutable_program_bytes,
            )?;
            if self.workspace_bytes_for(candidate)? <= u64::try_from(allowance)? {
                low = middle;
            } else {
                high = middle - 1;
            }
        }
        self.limits = DecoderLimits::layout(
            &self.tokenizer,
            options,
            low,
            allowance,
            self.limits.immutable_program_bytes,
        )?;
        let stage_bytes = self.limits.stage_bytes;
        for stage in &mut self.stages {
            if let Stage::Replace { specification } = stage {
                Arc::get_mut(specification).context("contextual Regex specification was published before resolving its resource layout; prepare a fresh plan")?
                    .bind_retained_limit(stage_bytes);
            }
        }
        ensure!(
            self.workspace_bytes()? <= u64::try_from(allowance)?,
            "resolved contextual history layout exceeds its supplied workspace; report the layout invariant failure"
        );
        Ok(())
    }
    pub(crate) fn require_history_capacity(&self, requested_tokens: usize) -> anyhow::Result<()> {
        if requested_tokens > self.limits.history_tokens {
            return Err(DecoderHistoryResourceExceeded {
                requested_tokens,
                capacity_tokens: self.limits.history_tokens,
            }
            .into());
        }
        Ok(())
    }
    pub(crate) fn reserve_without_token_history(
        &self,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorExternalAdmission> {
        // Only the concrete numeric token-array portion leaves the original
        // envelope; ProcessorHistory will charge its actual physical capacity.
        let numeric = u64::try_from(self.limits.history_tokens)?
            .checked_mul(u64::try_from(std::mem::size_of::<u32>())?)
            .context("contextual numeric history size overflows")?;
        let envelope = self
            .workspace_bytes()?
            .checked_sub(numeric)
            .context("contextual workspace omitted its numeric history portion")?;
        scope.reserve_external(envelope, ProcessorAllocationRole::Scratch)
    }
    pub(crate) fn reserve_workspace(
        &self,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<ProcessorExternalAdmission> {
        scope.reserve_external(self.workspace_bytes()?,ProcessorAllocationRole::Scratch)
            .context("admit independent contextual decoder history and stage buffers before cloning; free host/process memory or shorten output")
    }
    /// Exact terminal decode. Every stage consumes the same complete string
    /// units as tokenizers Decoder::decode_chain, with bounded errors surfaced.
    pub(crate) fn decode(
        &self,
        ids: &[u32],
        budget: &Arc<ExecutionBudget>,
    ) -> anyhow::Result<String> {
        ensure!(
            ids.len() <= self.limits.generation_tokens,
            "contextual decoder history exceeds the actual max_new_tokens={}; repair the supplied history",
            self.limits.generation_tokens
        );
        self.require_history_capacity(ids.len())?;
        let _binding = budget.enter();
        budget.check_cancelled()?;
        budget.charge_work(ids.len() as u64)?;
        if let Some(contract) = self.streaming_contract.get() {
            return self.decode_streaming(contract, ids, budget);
        }
        let specials = self.tokenizer.inner().get_added_vocabulary();
        let mut units = Vec::new();
        let mut bytes = 0usize;
        for &id in ids {
            let token = self.tokenizer.inner().id_to_token(id).with_context(|| {
                format!(
                    "contextual decoder token{id} is absent from the actual tokenizer vocabulary"
                )
            })?;
            if !self.preserved.contains(&id) && specials.is_special_token(&token) {
                continue;
            }
            bytes = bytes
                .checked_add(token.len())
                .context("contextual decoder raw history byte count overflows")?;
            check_working_capacity(
                bytes,
                self.limits.stage_bytes,
                "contextual raw token history",
            )?;
            units.push(token);
        }
        for stage in &self.stages {
            budget.check_cancelled()?;
            units=match stage {
                Stage::Replace {specification}=>{
                    let mut output=Vec::with_capacity(units.len());
                    for token in units {output.push(specification.replace(&token,self.limits.stage_bytes,budget)?);}
                    output
                }
                Stage::Strip {character,start,stop,path}=>{
                    let mut output=Vec::with_capacity(units.len());
                    for token in units {
                        let chars=token.chars().collect::<Vec<_>>();
                        let begin=chars.iter().take(*start).take_while(|&&ch|ch==*character).count();
                        let mut end=chars.len();
                        for index in 0..*stop {
                            let offset=chars.len().checked_sub(index+1).ok_or_else(||crate::strip_domain::UndefinedStripBoundary{path:Arc::from(path.as_str()),start:*start,stop:*stop,scalars:chars.len()})?;
                            if chars[offset]!=*character {break;}end=offset;
                        }
                        if begin>end {return Err(crate::strip_domain::UndefinedStripBoundary{path:Arc::from(path.as_str()),start:*start,stop:*stop,scalars:chars.len()}.into());}
                        output.push(chars[begin..end].iter().collect());
                    } output
                }
                Stage::JoinTokens => vec![units.join(" ")],
                Stage::Canonical {decoder,path}=>onnx_genai_llguidance::panic_utils::catch_unwind(std::panic::AssertUnwindSafe(||decoder.decode_chain(units).map_err(anyhow::Error::from_boxed)))
                    .with_context(||format!("execute {path} canonical string-list decoder; repair its declared input/boundary if decoding failed"))?,
            };
            bytes = units
                .iter()
                .try_fold(0usize, |n, s| n.checked_add(s.len()))
                .context("contextual intermediate string-list length overflows")?;
            check_working_capacity(
                bytes,
                self.limits.stage_bytes,
                "contextual intermediate string list",
            )?;
        }
        check_output_capacity(bytes, self.limits.output_bytes)?;
        Ok(units.concat())
    }
}

/// Request-local terminal state. A preview forks its own actual funded payload;
/// publishing nothing before the terminal boundary never licenses a grammar
/// mask to skip the exact continuation search.
pub(crate) struct ContextualTextState {
    plan: Arc<ContextualDecoderPlan>,
    ids: crate::processor_history::ProcessorHistory,
    raw_bytes: usize,
    ended: bool,
    _workspace: ProcessorExternalAdmission,
    scope: ProcessorAllocationScope,
}
impl ContextualTextState {
    pub(crate) fn new(
        plan: Arc<ContextualDecoderPlan>,
        scope: &ProcessorAllocationScope,
    ) -> anyhow::Result<Self> {
        let workspace = plan.reserve_without_token_history(scope)?;
        let ids = crate::processor_history::ProcessorHistory::new(
            scope.clone(),
            plan.limits.history_tokens,
            0,
        );
        Ok(Self {
            plan,
            ids,
            raw_bytes: 0,
            ended: false,
            _workspace: workspace,
            scope: scope.clone(),
        })
    }
    pub(crate) fn try_clone(&self) -> anyhow::Result<Self> {
        let workspace = self.plan.reserve_without_token_history(&self.scope)?;
        let mut ids = crate::processor_history::ProcessorHistory::new(
            self.scope.clone(),
            self.plan.limits.history_tokens,
            0,
        );
        ids.append_tokens(self.ids.tokens())?;
        Ok(Self {
            plan: self.plan.clone(),
            ids,
            raw_bytes: self.raw_bytes,
            ended: self.ended,
            _workspace: workspace,
            scope: self.scope.clone(),
        })
    }
    pub(crate) fn step(&mut self, id: u32) -> anyhow::Result<String> {
        ensure!(
            !self.ended,
            "contextual decoder has already reached its true terminal boundary; start a fresh decoder state"
        );
        ensure!(
            self.ids.tokens().len() < self.plan.limits.generation_tokens,
            "contextual token history exceeds actual max_new_tokens={}; start a fresh generation",
            self.plan.limits.generation_tokens
        );
        self.plan.require_history_capacity(
            self.ids
                .tokens()
                .len()
                .checked_add(1)
                .context("contextual history append size overflows")?,
        )?;
        if crate::decoded_text_control::probe()() {
            return Err(crate::GenerationCancelled {
                boundary: crate::GenerationBoundary::BeforeOutputPublication,
            }
            .into());
        }
        let token = self.plan.tokenizer.inner().id_to_token(id)
            .context("contextual token is absent from the actual tokenizer vocabulary; retain the previous decoder state")?;
        let filtered = !self.plan.preserved.contains(&id)
            && self
                .plan
                .tokenizer
                .inner()
                .get_added_vocabulary()
                .is_special_token(&token);
        let raw_bytes = self
            .raw_bytes
            .checked_add(if filtered { 0 } else { token.len() })
            .context("contextual raw history length overflows")?;
        if self.plan.streaming_contract.get().is_none() {
            check_working_capacity(
                raw_bytes,
                self.plan.limits.stage_bytes,
                "contextual raw token history",
            )?;
        }
        self.ids.append_tokens(&[id])?;
        self.raw_bytes = raw_bytes;
        Ok(String::new())
    }
    /// Replay recovery retains the same actual numeric owner, workspace grant,
    /// plan and request authority. Only its logical committed prefix restarts.
    pub(crate) fn reset(&mut self) {
        self.ids.clear();
        self.raw_bytes = 0;
        self.ended = false;
    }
    pub(crate) fn finish(&mut self) -> anyhow::Result<String> {
        if self.ended {
            return Ok(String::new());
        }
        let budget = self
            .plan
            .operation_budget(crate::decoded_text_control::probe());
        let text = self.plan.decode(self.ids.tokens(), &budget)?;
        self.ended = true;
        Ok(text)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{Value, json};

    struct Fixture {
        runtime: Tokenizer,
        original: upstream_tokenizers::Tokenizer,
    }
    impl std::ops::Deref for Fixture {
        type Target = Tokenizer;
        fn deref(&self) -> &Tokenizer {
            &self.runtime
        }
    }
    fn tokenizer(decoder: Value) -> anyhow::Result<Fixture> {
        let directory = tempfile::tempdir()?;
        let path = directory.path().join("tokenizer.json");
        std::fs::write(
            &path,
            serde_json::to_vec(&json!({
                "version":"1.0", "added_tokens":[{"id":0,"content":"<eos>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
                "decoder":decoder,
                "model":{"type":"BPE","vocab":{"<eos>":0,"a":1,"b":2,"é":3,"<0xC3>":4,"<0xA9>":5,"x":6," ":7,"\n":8},"merges":[],"byte_fallback":true}
            }))?,
        )?;
        Ok(Fixture {
            runtime: Tokenizer::from_file(&path)?,
            original: upstream_tokenizers::Tokenizer::from_file(&path)
                .map_err(anyhow::Error::from_boxed)?,
        })
    }
    fn options() -> crate::GenerateOptions {
        crate::GenerateOptions {
            max_new_tokens: 128,
            max_constraint_bytes: 4096,
            ..Default::default()
        }
    }
    fn plan(tokenizer: &Tokenizer) -> anyhow::Result<Arc<ContextualDecoderPlan>> {
        ContextualDecoderPlan::prepare(
            tokenizer,
            &options(),
            &ProcessorAllocationScope::standalone(128 * 1024 * 1024),
            None,
        )?
        .context("actual Regex decoder requires shared plan")
    }

    #[test]
    fn catalog_plan_does_not_select_contextual_search_for_no_decoder_and_plain_grammar()
    -> anyhow::Result<()> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/realtime-constrained/tokenizer.json");
        let tokenizer = Tokenizer::from_file(&path)?;
        assert!(tokenizer.inner().get_decoder().is_none());
        let scope = ProcessorAllocationScope::standalone(128 * 1024 * 1024);
        let options = crate::GenerateOptions {
            max_new_tokens: usize::MAX,
            max_constraint_bytes: 4096,
            eos_token_id: Some(3),
            constraint: Some(crate::GenerateConstraint::Regex {
                pattern: "hello".into(),
                prefix: String::new(),
            }),
            ..Default::default()
        };
        let plan = crate::text_execution::PreparedTextExecution::prepare(
            None,
            Some(&tokenizer),
            options.text_resources()?,
            &scope,
        )?;
        assert!(
            ContextualDecoderPlan::prepare(&tokenizer, &options, &scope, Some(plan.clone()))?
                .is_none()
        );
        let prepared = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            &tokenizer,
            &options,
            &scope,
            Some(plan.clone()),
        )?;
        assert!(
            prepared
                .as_ref()
                .is_none_or(|value| value.contextual().is_none())
        );
        let chain = crate::processors::build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            prepared,
            scope,
            Some(crate::pipeline::token_policy::SelectionVocabulary::fixed(
                32,
            )?),
            Some(plan),
        )?;
        let mut logits = vec![0.0; 32];
        chain.process(&mut logits, &crate::ProcessorContext::default())?;
        assert!(logits[4].is_finite());
        assert!(!logits[7].is_finite());
        assert!(!logits[3].is_finite());
        let mut ended = vec![0.0; 32];
        chain.process(
            &mut ended,
            &crate::ProcessorContext {
                prompt_tokens: &[],
                generated_tokens: &[4],
                generated_text: "hello",
                step: 1,
            },
        )?;
        assert!(ended[3].is_finite());
        let original =
            upstream_tokenizers::Tokenizer::from_file(path).map_err(anyhow::Error::from_boxed)?;
        for ids in [vec![4], vec![4, 7], vec![3, 4], vec![4, 3]] {
            assert_eq!(
                tokenizer.decode(&ids)?,
                original
                    .decode(&ids, true)
                    .map_err(anyhow::Error::from_boxed)?
            );
        }
        Ok(())
    }
    #[test]
    fn declared_nonregular_projection_keeps_its_actual_contextual_prefix_requirement()
    -> anyhow::Result<()> {
        let tokenizer = tokenizer(Value::Null)?;
        let scope = ProcessorAllocationScope::standalone(128 * 1024 * 1024);
        let template = crate::response_template::ResponseTemplate::compile(
            &json!({"start_anchor":"A","fields":{"reasoning_content":{"open":"<r>","close_pattern":r"</(tag)>\1(?=終)"},"content":{}}}),
        )?;
        let mut options = options();
        options.response_projection = Some(crate::response_template::ResponseProjection::resolve(
            template.clone(),
            "A<r>".into(),
            4096,
            Some(&tokenizer),
        )?);
        let plan = crate::text_execution::PreparedTextExecution::prepare(
            Some(template),
            Some(&tokenizer),
            options.text_resources()?,
            &scope,
        )?;
        assert!(
            ContextualDecoderPlan::prepare(&tokenizer, &options, &scope, Some(plan))?.is_some()
        );
        Ok(())
    }

    #[test]
    fn explicit_plain_fuse_regex_preserves_unit_boundaries_utf8_hex_text_and_true_eof()
    -> anyhow::Result<()> {
        let mut defined = 0usize;
        let mut undefined = 0usize;
        for pattern in [
            "ab",
            "a+",
            "^a+$",
            r"\b(?:a|é)+\b",
            "(?m)^a",
            "a(?=b)",
            "(?:)",
        ] {
            for before_fuse in [false, true] {
                for content in ["", "X", "$1é"] {
                    let replace =
                        json!({"type":"Replace","pattern":{"Regex":pattern},"content":content});
                    let mut stages = vec![json!({"type":"Strip","content":" ","start":1,"stop":0})];
                    if before_fuse {
                        stages.push(replace.clone());
                    }
                    stages.extend([json!({"type":"Fuse"}), json!({"type":"Fuse"})]);
                    if !before_fuse {
                        stages.push(replace);
                    }
                    stages.push(json!({"type":"Strip","content":" ","start":0,"stop":1}));
                    let tokenizer = tokenizer(json!({"type":"Sequence","decoders":stages}))?;
                    let scope = ProcessorAllocationScope::standalone(128 * 1024 * 1024);
                    let prepared = crate::publication_decoder::PreparedPublicationDecoder::prepare(
                        &tokenizer,
                        &options(),
                        &scope,
                        None,
                    )?
                    .context("Regex must prepare actual shared plan")?;
                    let plan = prepared
                        .contextual()
                        .context("prepared Regex plan absent")?;
                    assert!(plan.streaming_shape());
                    let contract = prepared
                        .contract()
                        .context("explicit Fuse proves single UTF8 unit without a byte decoder")?;
                    for ids in [
                        vec![],
                        vec![1],
                        vec![1, 2],
                        vec![1, 1, 2],
                        vec![3, 1, 2],
                        vec![4, 5, 1],
                        vec![7, 1, 7],
                        vec![8, 1],
                        vec![0, 1, 0],
                    ] {
                        // Invoke the unmodified oracle even for its real Strip
                        // panic cases. Undefined is distinct from quota refusal.
                        let expected =
                            match std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                                tokenizer.original.decode(&ids, true)
                            })) {
                                Ok(result) => Some(result.map_err(anyhow::Error::from_boxed)?),
                                Err(_) => None,
                            };
                        let budget = plan.operation_budget(crate::decoded_text_control::probe());
                        let terminal = plan.decode(&ids, &budget);
                        let partitioned = (|| -> anyhow::Result<String> {
                            let mut state = contract.new_state();
                            let mut output = Vec::new();
                            let mut work = crate::byte_stream::StreamWork::with_matcher_budget(
                                256 * 1024 * 1024,
                                budget,
                            );
                            for &id in &ids {
                                let delta = state.step_with_work(
                                    &contract.pieces[id as usize],
                                    contract.kinds[id as usize],
                                    options().max_constraint_bytes - output.len(),
                                    &mut work,
                                )?;
                                output.extend_from_slice(&delta);
                            }
                            output.extend(state.finish_with_work(
                                options().max_constraint_bytes - output.len(),
                                &mut work,
                            )?);
                            String::from_utf8(output).map_err(Into::into)
                        })();
                        if let Some(expected) = expected {
                            defined += 1;
                            assert_eq!(
                                terminal?, expected,
                                "terminal {pattern:?} before={before_fuse} content={content:?} ids={ids:?}"
                            );
                            assert_eq!(
                                partitioned?, expected,
                                "partitions {pattern:?} before={before_fuse} content={content:?} ids={ids:?}"
                            );
                        } else {
                            undefined += 1;
                            for result in [terminal, partitioned] {
                                let error=result.expect_err("original Strip panicked: runtime must return a canonical-boundary error, never authorize a fabricated result");
                                assert!(
                                    error.is::<crate::strip_domain::UndefinedStripBoundary>(),
                                    "{pattern:?} before={before_fuse} content={content:?} ids={ids:?}: {error:#}"
                                );
                                assert!(!crate::decoded_text_resource_limit(&error));
                            }
                        }
                    }
                }
            }
        }
        assert!(
            defined > 0 && undefined > 0,
            "both accepted original outputs and undefined Strip boundaries must execute"
        );
        Ok(())
    }

    #[test]
    fn canonical_regex_chain_preserves_token_units_fusion_and_literal_capture_content()
    -> anyhow::Result<()> {
        // Replacement strings are literal even when the matcher captures.
        for pattern in [
            "^a+",
            "a$",
            "(?m)^a",
            "(?<=a)b",
            "(?<=a+)b",
            "(?<!a+)b",
            "(?<=(a+))b",
            "(?<=(a+?))b",
            "(?<=é+)a",
            "a(?=b)",
            "(a+)\\1",
            "\\b(?:a|é)+\\b",
            "a++a",
            "(?:)",
        ] {
            for fused in [false, true] {
                for content in ["", "X", "$1é"] {
                    let replace =
                        json!({"type":"Replace","pattern":{"Regex":pattern},"content":content});
                    let decoders = if fused {
                        json!([{"type":"ByteFallback"},{"type":"Fuse"},replace])
                    } else {
                        json!([replace,{"type":"ByteFallback"},{"type":"Fuse"}])
                    };
                    let tokenizer = tokenizer(json!({"type":"Sequence","decoders":decoders}))?;
                    let plan = plan(&tokenizer).with_context(||format!("canonical matrix pattern={pattern:?}, fused={fused}, content={content:?}"))?;
                    for ids in [
                        vec![],
                        vec![1],
                        vec![1, 1],
                        vec![1, 2],
                        vec![1, 1, 2, 1, 1],
                        vec![3, 1, 2],
                        vec![4, 5, 1],
                        vec![4, 1, 5],
                        vec![0, 1, 1, 0],
                    ] {
                        let expected = tokenizer
                            .original
                            .decode(&ids, true)
                            .map_err(anyhow::Error::from_boxed)?;
                        let budget = plan.operation_budget(crate::decoded_text_control::probe());
                        assert_eq!(
                            plan.decode(&ids, &budget)?,
                            expected,
                            "{pattern:?} fused={fused} content={content:?} ids={ids:?}"
                        );
                    }
                }
            }
        }
        let before = tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"Replace","pattern":{"Regex":"aa"},"content":"X"},{"type":"Fuse"}]}),
        )?;
        let after = tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"Fuse"},{"type":"Replace","pattern":{"Regex":"aa"},"content":"X"}]}),
        )?;
        assert_eq!(
            plan(&before)?.decode(
                &[1, 1],
                &plan(&before)?.operation_budget(crate::decoded_text_control::probe())
            )?,
            "aa"
        );
        assert_eq!(
            plan(&after)?.decode(
                &[1, 1],
                &plan(&after)?.operation_budget(crate::decoded_text_control::probe())
            )?,
            "X"
        );
        Ok(())
    }

    #[test]
    fn prepared_regular_regex_publishes_greedy_constant_before_true_eof_and_forks_exactly()
    -> anyhow::Result<()> {
        let tokenizer = tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"Regex":"a+"},"content":"X"}]}),
        )?;
        let scope = ProcessorAllocationScope::standalone(128 * 1024 * 1024);
        let prepared = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            &tokenizer,
            &options(),
            &scope,
            None,
        )?
        .unwrap();
        assert!(
            prepared.contract().is_some(),
            "structural fusion proof must select regular stream"
        );
        let mut decoder =
            crate::tokenization::TokenTextDecoder::with_preserved_tokens(&BTreeSet::new(), &scope);
        decoder.bind_preparation(prepared);
        assert_eq!(
            decoder.step(&tokenizer, 1)?,
            "X",
            "ordinary text token closes its fallback run; greedy Regex end may stay open but the constant is irrevocable"
        );
        let mut alternative = decoder.try_clone()?;
        assert_eq!(decoder.step(&tokenizer, 1)?, "");
        assert_eq!(decoder.finish(&tokenizer)?, "");
        assert_eq!(alternative.step(&tokenizer, 2)?, "b");
        assert_eq!(alternative.finish(&tokenizer)?, "");
        assert_eq!(
            tokenizer
                .original
                .decode(&[1, 1], true)
                .map_err(anyhow::Error::from_boxed)?,
            "X"
        );
        assert_eq!(
            tokenizer
                .original
                .decode(&[1, 2], true)
                .map_err(anyhow::Error::from_boxed)?,
            "Xb"
        );
        Ok(())
    }

    #[test]
    fn unlimited_contextual_numeric_history_is_funded_per_entity_and_empty_tokens_do_not_bypass_capacity()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::Tier;
        let tokenizer = tokenizer(json!({"type":"Sequence","decoders":[
            {"type":"Fuse"},{"type":"Replace","pattern":{"Regex":"never"},"content":""},
            {"type":"WordPiece","prefix":"##","cleanup":false}
        ]}))?;
        // Author an actual empty token in the fixture's explicit vocabulary
        // without relying on decoded output bytes to infer its history cost.
        let mut value: Value = serde_json::from_str(&tokenizer.inner().to_string(false).unwrap())?;
        let vocab = value["model"]["vocab"].as_object_mut().unwrap();
        let empty_id = u32::try_from(vocab.len())?;
        vocab.insert("".into(), json!(empty_id));
        let scratch = tempfile::tempdir()?;
        let path = scratch.path().join("tokenizer.json");
        std::fs::write(&path, serde_json::to_vec(&value)?)?;
        let tokenizer = Tokenizer::from_file(&path)?;
        let original =
            upstream_tokenizers::Tokenizer::from_file(&path).map_err(anyhow::Error::from_boxed)?;
        assert_eq!(
            original
                .decode(&[empty_id, empty_id], true)
                .map_err(anyhow::Error::from_boxed)?,
            ""
        );
        let scope = ProcessorAllocationScope::standalone(1024 * 1024);
        let options = crate::GenerateOptions {
            max_new_tokens: usize::MAX,
            max_constraint_bytes: 4096,
            admission: crate::DecoderAdmissionPolicy {
                max_decoder_workspace_bytes: Some(64 * 1024),
                ..Default::default()
            },
            ..Default::default()
        };
        let plan = ContextualDecoderPlan::prepare(&tokenizer, &options, &scope, None)?.unwrap();
        assert!(
            !plan.streaming_shape(),
            "exercise actual retained numeric history rather than the streaming fast path"
        );
        let capacity = plan.limits().history_tokens;
        assert!(capacity > 1 && capacity < usize::MAX);
        assert_eq!(plan.limits().generation_tokens, usize::MAX);
        assert!(plan.workspace_bytes()? <= 64 * 1024);
        let mut state = ContextualTextState::new(plan.clone(), &scope)?;
        let before = scope.memory_governor().used(Tier::Host);
        state.step(empty_id)?;
        let initial_slots = 32.min(capacity);
        assert_eq!(
            scope.memory_governor().used(Tier::Host) - before,
            u64::try_from(initial_slots * std::mem::size_of::<u32>())?
        );
        assert_eq!(state.raw_bytes, 0);
        let pointer = state.ids.tokens().as_ptr();
        let available = usize::try_from(scope.memory_governor().available(Tier::Host))?;
        let pressure = scope.allocate::<u8>(available, ProcessorAllocationRole::Scratch)?;
        let charged = scope.memory_governor().used(Tier::Host);
        let error = state
            .try_clone()
            .err()
            .expect("a new concrete fork needs its own funded storage");
        assert!(
            error
                .chain()
                .any(|cause| cause.is::<onnx_runtime_memory_api::MemoryError>()),
            "{error:#}"
        );
        assert_eq!(state.ids.tokens().as_ptr(), pointer);
        assert_eq!(scope.memory_governor().used(Tier::Host), charged);
        drop(pressure);
        let before_fork = scope.memory_governor().used(Tier::Host);
        let fork = state.try_clone()?;
        assert_ne!(fork.ids.tokens().as_ptr(), pointer);
        assert_eq!(fork.ids.tokens(), state.ids.tokens());
        let numeric = u64::try_from(capacity * std::mem::size_of::<u32>())?;
        let expected = (plan.workspace_bytes()? - numeric)
            + u64::try_from(initial_slots * std::mem::size_of::<u32>())?;
        assert_eq!(
            scope.memory_governor().used(Tier::Host) - before_fork,
            expected
        );
        drop(fork);
        assert_eq!(scope.memory_governor().used(Tier::Host), before_fork);
        for _ in 1..capacity {
            state.step(empty_id)?;
        }
        let pointer = state.ids.tokens().as_ptr();
        let charged = scope.memory_governor().used(Tier::Host);
        let error = state.step(empty_id).unwrap_err();
        assert!(
            error.is::<DecoderHistoryResourceExceeded>()
                && crate::decoded_text_resource_limit(&error)
        );
        assert_eq!(state.ids.tokens().as_ptr(), pointer);
        assert_eq!(state.ids.tokens().len(), capacity);
        assert_eq!(state.raw_bytes, 0);
        assert!(!state.ended, "a resource boundary is not logical EOF");
        assert_eq!(scope.memory_governor().used(Tier::Host), charged);
        // Recovery at zero headroom retains the real existing entity and can
        // replay every prior empty token without allocating another array.
        let available = usize::try_from(scope.memory_governor().available(Tier::Host))?;
        let pressure = scope.allocate::<u8>(available, ProcessorAllocationRole::Scratch)?;
        let full_charge = scope.memory_governor().used(Tier::Host);
        state.reset();
        assert_eq!(state.ids.tokens().as_ptr(), pointer);
        assert!(state.ids.tokens().is_empty());
        assert_eq!(state.raw_bytes, 0);
        assert!(!state.ended);
        assert_eq!(scope.memory_governor().used(Tier::Host), full_charge);
        for _ in 0..capacity {
            state.step(empty_id)?;
        }
        assert_eq!(state.ids.tokens().as_ptr(), pointer);
        assert_eq!(state.ids.tokens().len(), capacity);
        assert_eq!(scope.memory_governor().used(Tier::Host), full_charge);
        let refusal = state.step(empty_id).unwrap_err();
        assert!(refusal.is::<DecoderHistoryResourceExceeded>());
        assert_eq!(state.ids.tokens().as_ptr(), pointer);
        assert_eq!(scope.memory_governor().used(Tier::Host), full_charge);
        drop(pressure);
        // Only an explicit caller finish closes the stream.
        assert_eq!(state.finish()?, "");
        Ok(())
    }

    #[test]
    fn nonregular_unmatched_prefix_publishes_before_eof_without_losing_original_lookbehind()
    -> anyhow::Result<()> {
        for pattern in [r"(a+)\1", r"(?<=x)(a+)\1"] {
            let tokenizer = tokenizer(json!({"type":"Sequence","decoders":[
                {"type":"Fuse"}, {"type":"Replace","pattern":{"Regex":pattern},"content":"7"}
            ]}))?;
            let scope = ProcessorAllocationScope::standalone(128 * 1024 * 1024);
            let mut decoder =
                crate::tokenization::TokenTextDecoder::prepared(&tokenizer, &options(), &scope)?;
            let mut output = String::new();
            for id in [6, 6] {
                let published = decoder.step(&tokenizer, id)?;
                assert_eq!(
                    published, "x",
                    "nonmatching source must not wait for request EOF: {pattern}"
                );
                output.push_str(&published);
            }
            assert_eq!(decoder.step(&tokenizer, 1)?, "");
            let mut fork = decoder.try_clone()?;
            output.push_str(&decoder.step(&tokenizer, 1)?);
            output.push_str(&decoder.finish(&tokenizer)?);
            assert_eq!(
                output,
                tokenizer
                    .original
                    .decode(&[6, 6, 1, 1], true)
                    .map_err(anyhow::Error::from_boxed)?
            );
            let mut fork_output = "xx".to_owned();
            fork_output.push_str(&fork.step(&tokenizer, 2)?);
            fork_output.push_str(&fork.finish(&tokenizer)?);
            assert_eq!(
                fork_output,
                tokenizer
                    .original
                    .decode(&[6, 6, 1, 2], true)
                    .map_err(anyhow::Error::from_boxed)?
            );
        }
        Ok(())
    }

    #[test]
    fn exact_fallback_cancelled_terminal_keeps_history_retryable() -> anyhow::Result<()> {
        let tokenizer = tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"Fuse"},{"type":"Replace","pattern":{"Regex":"(a+)\\1"},"content":"X"},{"type":"WordPiece","prefix":"##","cleanup":false}]}),
        )?;
        let plan = plan(&tokenizer)?;
        assert!(
            !plan.streaming_shape(),
            "WordPiece remains a real nonsequential canonical decoder stage"
        );
        assert_eq!(
            tokenizer
                .original
                .decode(&[1, 1], true)
                .map_err(anyhow::Error::from_boxed)?,
            "X"
        );
        let cancelled = plan.operation_budget(Arc::new(|| true));
        assert!(plan.decode(&[1, 1], &cancelled).is_err());
        let funded = plan.operation_budget(crate::decoded_text_control::probe());
        assert_eq!(plan.decode(&[1, 1], &funded)?, "X");
        Ok(())
    }
    #[test]
    fn unbounded_end_assertion_delegate_never_uses_its_minimum_size_as_stability_horizon()
    -> anyhow::Result<()> {
        let tokenizer = tokenizer(
            json!({"type":"Sequence","decoders":[{"type":"ByteFallback"},{"type":"Fuse"},{"type":"Replace","pattern":{"Regex":"a\\Z"},"content":"X"}]}),
        )?;
        let scope = ProcessorAllocationScope::standalone(128 * 1024 * 1024);
        let prepared = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            &tokenizer,
            &options(),
            &scope,
            None,
        )?
        .unwrap();
        let mut decoder =
            crate::tokenization::TokenTextDecoder::with_preserved_tokens(&BTreeSet::new(), &scope);
        decoder.bind_preparation(prepared);
        assert_eq!(decoder.step(&tokenizer, 1)?, "");
        for _ in 0..32 {
            assert_eq!(
                decoder.step(&tokenizer, 8)?,
                "",
                "\\Z may still be invalidated by an ordinary future token"
            );
        }
        let mut actual_end = decoder.try_clone()?;
        assert_eq!(
            actual_end.finish(&tokenizer)?,
            format!("X{}", "\n".repeat(32))
        );
        assert_eq!(decoder.step(&tokenizer, 2)?, "");
        let mut ids = vec![1];
        ids.extend(std::iter::repeat_n(8, 32));
        ids.push(2);
        assert_eq!(
            decoder.finish(&tokenizer)?,
            tokenizer
                .original
                .decode(&ids, true)
                .map_err(anyhow::Error::from_boxed)?
        );
        Ok(())
    }
}
