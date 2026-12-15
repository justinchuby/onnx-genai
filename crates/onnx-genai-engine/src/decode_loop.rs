//! Shared token-generation loop used by direct, session, priority, pipeline, and speculative paths.

use crate::logits_batch::{LogitsRow, WorkingLogitsRow};

use anyhow::Context as _;

use crate::config::{
    FinishReason, GenerateOptions, GenerateResult, GenerateToken, GenerateTokenCallback,
    TokenLogprob,
};
use crate::logits::{ProcessorChain, ProcessorContext, TokenId};
use crate::processors::finish_reason_after_token;
use crate::sampling::{Sampler, SamplingRng};
use onnx_genai_model_io::Tokenizer;

/// A physical prefix can come from an older request or be evaluated during
/// this request to capture a semantic boundary. Only the former is cache reuse.
#[derive(Clone, Copy)]
// Only Native constructs prepared prefixes; the shared clock also builds in
// reference-only ORT configurations.
#[cfg_attr(not(feature = "native-backend"), allow(dead_code))]
pub(crate) enum PreparedPrompt {
    Reused {
        tokens: usize,
    },
    Exact {
        tokens: usize,
    },
    Evaluated {
        tokens: usize,
        elapsed: std::time::Duration,
    },
}
impl PreparedPrompt {
    pub(crate) fn tokens(self) -> usize {
        match self {
            Self::Reused { tokens } | Self::Exact { tokens } | Self::Evaluated { tokens, .. } => {
                tokens
            }
        }
    }
    #[cfg(any(feature = "native-backend", test))]
    pub(crate) fn cached_tokens(self) -> usize {
        match self {
            Self::Reused { tokens } | Self::Exact { tokens } => tokens,
            Self::Evaluated { .. } => 0,
        }
    }
    fn elapsed(self) -> std::time::Duration {
        match self {
            Self::Reused { .. } | Self::Exact { .. } => std::time::Duration::ZERO,
            Self::Evaluated { elapsed, .. } => elapsed,
        }
    }
}

/// Carries only active decoder work across scheduler turns. Every step closes
/// before invoking the caller's callback, so delayed publication cannot inflate
/// model throughput measurements.
#[derive(Clone, Default)]
pub(crate) struct GenerationClock {
    prepared: Option<PreparedPrompt>,
    step_started: Option<std::time::Instant>,
    sample: Option<crate::config::GenerationTimings>,
    prompt_finished: bool,
}
impl GenerationClock {
    #[cfg(any(feature = "native-backend", test))]
    pub(crate) fn prepare_prompt(&mut self, prefix: PreparedPrompt) {
        self.prepared = Some(prefix);
    }
    pub(crate) fn has_finished_prompt(&self) -> bool {
        self.prompt_finished
    }
    pub(crate) fn initial_progress(
        &self,
        total: usize,
        cache: usize,
    ) -> crate::pipeline::PromptProgress {
        crate::pipeline::PromptProgress {
            total,
            cache,
            processed: self.prepared.map_or(cache, PreparedPrompt::tokens),
            elapsed: self
                .prepared
                .map_or(std::time::Duration::ZERO, PreparedPrompt::elapsed),
        }
    }

    pub(crate) fn begin_forward(&mut self, prompt_tokens: usize, cached_prompt_tokens: usize) {
        self.begin_forward_at(
            std::time::Instant::now(),
            prompt_tokens,
            cached_prompt_tokens,
        );
    }
    fn begin_forward_at(
        &mut self,
        now: std::time::Instant,
        prompt_tokens: usize,
        cached_prompt_tokens: usize,
    ) {
        self.step_started = Some(now);
        if self.sample.is_none() {
            crate::execution_metrics::cached(crate::execution_metrics::ExecutedTokens(
                cached_prompt_tokens,
            ));
        }
        self.sample.get_or_insert(crate::config::GenerationTimings {
            speculative: None,
            prompt_tokens: prompt_tokens.saturating_sub(cached_prompt_tokens),
            cached_prompt_tokens,
            generated_tokens: 0,
            prompt_elapsed: self
                .prepared
                .map_or(std::time::Duration::ZERO, PreparedPrompt::elapsed),
            generation_elapsed: std::time::Duration::ZERO,
        });
    }
    pub(crate) fn finish_forward(&mut self) {
        self.finish_forward_at(std::time::Instant::now());
    }
    fn finish_forward_at(&mut self, now: std::time::Instant) {
        if !self.prompt_finished {
            if let (Some(start), Some(sample)) = (self.step_started, self.sample.as_mut()) {
                sample.prompt_elapsed += now.duration_since(start);
                self.step_started = Some(now);
            }
            self.prompt_finished = true;
        }
    }
    fn token_selected(&mut self, generated_tokens: usize, observation: SelectionObservation) {
        self.token_selected_at(std::time::Instant::now(), generated_tokens, observation);
    }
    fn token_selected_at(
        &mut self,
        now: std::time::Instant,
        generated_tokens: usize,
        observation: SelectionObservation,
    ) {
        if observation == SelectionObservation::Immediate {
            crate::execution_metrics::predicted(generated_tokens == 1);
        }
        self.pause_work_at(now);
        if let Some(sample) = self.sample.as_mut() {
            sample.generated_tokens = generated_tokens;
        }
    }
    /// Multi-token verification shares work across accepted tokens. Pause at
    /// observer boundaries, then resume only when active execution continues.
    pub(crate) fn resume_work(&mut self) {
        self.resume_work_at(std::time::Instant::now());
    }
    fn resume_work_at(&mut self, now: std::time::Instant) {
        self.step_started.get_or_insert(now);
    }
    pub(crate) fn pause_work(&mut self) {
        self.pause_work_at(std::time::Instant::now());
    }
    fn pause_work_at(&mut self, now: std::time::Instant) {
        if let (Some(start), Some(sample)) = (self.step_started.take(), self.sample.as_mut()) {
            sample.generation_elapsed += now.duration_since(start);
        }
    }
    pub(crate) fn record_speculative(&mut self, stats: crate::SpeculativeStats) {
        if let Some(sample) = self.sample.as_mut() {
            sample.speculative = Some(stats);
        }
    }
    pub(crate) fn snapshot(&self) -> Option<crate::config::GenerationTimings> {
        self.sample
    }
}

pub(crate) struct DecodeLoopState {
    pub(crate) allocation_scope: crate::ProcessorAllocationScope,
    pub(crate) clock: GenerationClock,
    pub(crate) generated_tokens: Vec<TokenId>,
    pub(crate) generated_text: String,
    pub(crate) text_decoder: crate::tokenization::TokenTextDecoder,
    pub(crate) publication: crate::text_publication::PublicationState,
    pub(crate) step: usize,
    pub(crate) prefix_cache_hit_len: usize,
    pub(crate) logprobs: Option<Vec<TokenLogprob>>,
    pub(crate) rng: SamplingRng,
    /// Optional caller-supplied final token selector. When set it replaces the
    /// default greedy/categorical [`Sampler`] (the logit-processor chain still
    /// runs first) and disables the device greedy fast path. This is how the
    /// engine's public `generate_*_with_sampler` methods — and, through them,
    /// the C ABI — inject a foreign sampler into the shared decode loop.
    pub(crate) custom_sampler: Option<Box<dyn Sampler>>,
}

impl DecodeLoopState {
    pub(crate) fn new(
        prefix_cache_hit_len: usize,
        seed: Option<u64>,
        top_logprobs: Option<usize>,
        allocation_scope: crate::ProcessorAllocationScope,
    ) -> Self {
        Self::with_rng(
            prefix_cache_hit_len,
            SamplingRng::new(seed),
            top_logprobs,
            allocation_scope,
        )
    }

    pub(crate) fn with_rng(
        prefix_cache_hit_len: usize,
        rng: SamplingRng,
        top_logprobs: Option<usize>,
        allocation_scope: crate::ProcessorAllocationScope,
    ) -> Self {
        Self {
            allocation_scope,
            clock: GenerationClock::default(),
            generated_tokens: Vec::new(),
            generated_text: String::new(),
            text_decoder: Default::default(),
            publication: Default::default(),
            step: 0,
            prefix_cache_hit_len,
            logprobs: top_logprobs.map(|_| Vec::new()),
            rng,
            custom_sampler: None,
        }
    }
}

pub(crate) trait DecodeLoopBackend {
    /// Whether this executor needs materialized producer values at this invocation.
    fn needs_workflow_inputs(
        &self,
        _bindings: &std::collections::BTreeMap<String, String>,
        _values: &crate::pipeline::PipelineTensors,
    ) -> bool {
        false
    }
    fn workflow_context_len(
        &self,
        _bindings: &std::collections::BTreeMap<String, String>,
        _values: &crate::pipeline::PipelineTensors,
    ) -> anyhow::Result<usize> {
        Ok(self.context_len())
    }
    fn next_logits_with_workflow_inputs(
        &mut self,
        component: &str,
        _bindings: &std::collections::BTreeMap<String, String>,
        _values: &crate::pipeline::PipelineTensors,
    ) -> anyhow::Result<LogitsRow> {
        anyhow::bail!(
            "decoder executor '{component}' does not support workflow step inputs; select an executor that accepts the declared producer ports"
        )
    }
    fn context_len(&self) -> usize;
    fn processor_prompt_tokens(&self) -> &[TokenId];
    /// Produce a fresh working row, never an alias of a retained published capture.
    /// Selection owns this private scratch through every fallible boundary.
    fn next_logits(&mut self) -> anyhow::Result<LogitsRow>;
    fn commit_token(&mut self, token_id: TokenId) -> anyhow::Result<()>;
    /// Whether the backend can select the greedy (argmax) token internally,
    /// skipping host logits materialization. Only consulted for greedy
    /// decoding with no logit processors and no logprobs.
    fn greedy_fastpath_supported(&self) -> bool {
        false
    }
    /// Run one decode step and return only the argmax token id, selecting it on
    /// the device/buffer without copying the full vocabulary to the host. Only
    /// called when [`Self::greedy_fastpath_supported`] is true.
    fn next_token_greedy(&mut self) -> anyhow::Result<TokenId> {
        anyhow::bail!("greedy fast path is not supported by this decode backend")
    }
    /// Whether the backend can apply device-portable sampling without materializing
    /// host logits.
    fn sampled_fastpath_supported(&self) -> bool {
        false
    }
    /// Run one decode step and sample on the device.
    ///
    /// Returns `Ok(Some(token))` when the device sampler selected a token,
    /// `Ok(None)` when the fast path does not apply to this step (e.g. the
    /// multi-token prompt-prefill step, which has no captured graph) so the
    /// caller should fall back to host sampling *without* disabling the fast
    /// path for subsequent single-token decode steps, and `Err` on a genuine
    /// failure that should latch the fast path off.
    fn next_token_sampled(
        &mut self,
        _params: &onnx_genai_ort::DeviceSampleParams,
    ) -> anyhow::Result<Option<TokenId>> {
        anyhow::bail!("device sampled fast path is not supported by this decode backend")
    }
    /// Record that a device sampling attempt was unavailable for this backend.
    fn sampled_fastpath_failed(&mut self) {}
    /// Install or clear an active per-chunk prompt-prefill progress observer.
    fn set_prefill_progress(&mut self, _scope: Option<PrefillProgressScope>) {}
}

/// Active prompt-prefill progress observer threaded into chunked prefill loops
/// so clients with `return_progress: true` receive live per-chunk SSE updates
/// and mid-prefill cancellation checks.
#[cfg_attr(not(feature = "native-backend"), allow(dead_code))]
pub(crate) struct PrefillProgressScope {
    pub(crate) total: usize,
    pub(crate) cache: usize,
    /// Prompt tokens already processed before this chunked forward began
    /// (equals `cache` on a cold/cached start, or `prepared.tokens()` after
    /// evaluating a semantic prefix).
    pub(crate) base_processed: usize,
    pub(crate) base_elapsed: std::time::Duration,
    pub(crate) started: std::time::Instant,
    pub(crate) control: crate::GenerationControl,
}

/// What one decoder forward pass produced.
///
/// Either the backend selected the token itself on the device (the greedy-argmax
/// and device-sampling fast paths, which never materialize host logits) or it
/// returned host logits for the policy to score. Splitting the step here is what
/// lets the workflow interpreter own the token loop while
/// [`select_and_commit_step`] stays the single implementation of sampling,
/// stopping, and commit — a second copy of that policy is exactly what this
/// split exists to avoid.
pub(crate) struct ForwardOutcome {
    rate: Option<crate::execution_metrics::RateStepObservation>,
    processor_preparation: Option<crate::PreparedProcessorChain>,
    /// Token the device picked, when a fast path applied.
    pub(crate) device_token: Option<TokenId>,
    /// Host logits, when no fast path applied. Moved into the caller.
    pub(crate) logits: Option<WorkingLogitsRow>,
    /// RNG draw already consumed by an attempted device sample, reused by the
    /// host fallback so a seeded run samples identically either way.
    pub(crate) rng_value: Option<f32>,
    /// Preview draw is committed only after host processor admission succeeds.
    rng_after: Option<SamplingRng>,
}

impl ForwardOutcome {
    /// Interpreted graphs already executed their physical forward. Selection
    /// consumes its actual logits without inventing another metrics step.
    pub(crate) fn from_supplied_logits(
        logits: LogitsRow,
        processor_preparation: Option<crate::PreparedProcessorChain>,
        rate: Option<crate::execution_metrics::RateStepObservation>,
    ) -> Self {
        Self {
            rate,
            processor_preparation,
            device_token: None,
            logits: Some(WorkingLogitsRow::from_fresh_forward(logits)),
            rng_value: None,
            rng_after: None,
        }
    }
}

/// Run one decoder forward pass, taking the device fast path when it applies.
pub(crate) fn forward_step<B: DecodeLoopBackend + ?Sized>(
    backend: &mut B,
    state: &mut DecodeLoopState,
    options: &GenerateOptions,
    chain: &ProcessorChain,
) -> anyhow::Result<ForwardOutcome> {
    if let Some(ticket) = &options.execution_ticket {
        ticket.start()?;
    }
    state.clock.begin_forward(
        backend
            .context_len()
            .saturating_sub(state.generated_tokens.len()),
        state.prefix_cache_hit_len,
    );
    let _phase = crate::execution_metrics::phase(if state.clock.has_finished_prompt() {
        crate::execution_metrics::ExecutionClass::Generation
    } else {
        crate::execution_metrics::ExecutionClass::Prompt
    });
    let rate = crate::execution_metrics::rate_step();
    let binding = rate.enter();
    let mut outcome = forward_step_inner(backend, state, options, chain)?;
    drop(binding);
    outcome.rate = Some(rate);
    state.clock.finish_forward();
    Ok(outcome)
}

fn forward_step_inner<B: DecodeLoopBackend + ?Sized>(
    backend: &mut B,
    state: &mut DecodeLoopState,
    options: &GenerateOptions,
    chain: &ProcessorChain,
) -> anyhow::Result<ForwardOutcome> {
    let plan = crate::processors::device_sampling_plan(
        chain,
        options,
        state.custom_sampler.is_some(),
        backend.greedy_fastpath_supported(),
        backend.sampled_fastpath_supported(),
    );
    if matches!(plan, crate::processors::DeviceSamplingPlan::Greedy) {
        let _span = onnx_genai_ort::prof_span!("loop.next_logits");
        return Ok(ForwardOutcome {
            rate: None,
            processor_preparation: None,
            device_token: Some(backend.next_token_greedy()?),
            logits: None,
            rng_value: None,
            rng_after: None,
        });
    }
    let mut preview_rng = state.rng.clone();
    let sampled_params =
        matches!(plan, crate::processors::DeviceSamplingPlan::Sampled).then(|| {
            onnx_genai_ort::DeviceSampleParams {
                temperature: options.temperature,
                top_k: options.top_k,
                top_p: options.top_p,
                min_p: options.min_p,
                greedy: false,
                rng_value: preview_rng.value_for(options),
                temperature_last: crate::processors::device_portable_temperature_last(chain)
                    .unwrap_or(false),
            }
        });
    if let Some(params) = sampled_params.as_ref() {
        let result = {
            let _span = onnx_genai_ort::prof_span!("loop.next_logits");
            backend.next_token_sampled(params)
        };
        // Only a hard error latches the fast path off. `Ok(None)` means it did
        // not apply to this step (multi-token prefill has no captured graph) and
        // must stay armed for the single-token steps that can device-sample.
        match result {
            Ok(Some(token)) => {
                state.rng = preview_rng;
                return Ok(ForwardOutcome {
                    rate: None,
                    processor_preparation: None,
                    device_token: Some(token),
                    logits: None,
                    rng_value: Some(params.rng_value),
                    rng_after: None,
                });
            }
            Ok(None) => {}
            Err(_) => backend.sampled_fastpath_failed(),
        }
    }
    let logits = {
        let _span = onnx_genai_ort::prof_span!("loop.next_logits");
        backend.next_logits()?
    };
    Ok(ForwardOutcome {
        rate: None,
        processor_preparation: None,
        device_token: None,
        logits: Some(WorkingLogitsRow::from_fresh_forward(logits)),
        rng_value: sampled_params.as_ref().map(|params| params.rng_value),
        rng_after: sampled_params.is_some().then_some(preview_rng),
    })
}

/// Score, commit, and stop-check one step's forward outcome.
///
/// The single implementation of the next-token policy: the logit-processor
/// chain, the sampler, logprob capture, KV commit, and stop/EOS detection. Both
/// the run-to-completion canonical loop and the scheduler's per-step drive call
/// it, so there is one policy no matter who owns the iteration.
pub(crate) fn select_and_commit_step<B: DecodeLoopBackend + ?Sized>(
    backend: &mut B,
    state: &mut DecodeLoopState,
    options: &GenerateOptions,
    chain: &ProcessorChain,
    tokenizer: &Tokenizer,
    mut forward: ForwardOutcome,
    callback: Option<&mut GenerateTokenCallback<'_>>,
) -> anyhow::Result<(TokenId, Option<FinishReason>)> {
    let _rate_binding = forward.rate.as_ref().map(|rate| rate.enter());
    anyhow::ensure!(
        state.custom_sampler.is_none()
            || options.top_logprobs.is_none()
            || options.logprob_source != crate::config::LogprobSource::Sampling,
        "logprob_source=Sampling cannot inspect a caller-supplied sampler's distribution; request Model or Processed probabilities instead"
    );
    let token_id = match forward.device_token {
        Some(token_id) => token_id,
        None => {
            let context = if chain.is_empty() && state.custom_sampler.is_none() {
                ProcessorContext::default()
            } else {
                ProcessorContext {
                    prompt_tokens: backend.processor_prompt_tokens(),
                    generated_tokens: &state.generated_tokens,
                    generated_text: &state.generated_text,
                    step: state.step,
                }
            };
            let mut logits = forward
                .logits
                .context("a forward pass produced neither a device token nor host logits")?;
            let probabilities = ProbabilitySnapshot::capture(
                options,
                &logits,
                &state.allocation_scope,
                chain.defined_token_ids(),
            )?;
            let token_id = {
                let _span = onnx_genai_ort::prof_span!("loop.sampling");
                // Prepare every Host processor before committing the preview
                // draw used by a failed/non-applicable device sampling attempt.
                let mut prepared = match forward.processor_preparation.take() {
                    Some(prepared) => prepared,
                    None => chain.prepare(logits.len(), &context)?,
                };
                // Model probability snapshots may share this row. Acquire its
                // writable replacement before committing any RNG preview/draw.
                let writable_logits = logits.try_mut()?;
                if let Some(rng_after) = forward.rng_after {
                    state.rng = rng_after;
                }
                if let Some(sampler) = state.custom_sampler.as_deref_mut() {
                    crate::processors::select_next_token_prepared_with_sampler(
                        writable_logits,
                        &context,
                        chain,
                        sampler,
                        &mut prepared,
                    )?
                } else {
                    let value = forward
                        .rng_value
                        .unwrap_or_else(|| state.rng.value_for(options));
                    crate::processors::select_next_token_prepared(
                        writable_logits,
                        &context,
                        options,
                        chain,
                        value,
                        &mut prepared,
                    )?
                }
            };
            if let (Some(probabilities), Some(logprobs)) = (probabilities, state.logprobs.as_mut())
            {
                logprobs.push(probabilities.for_token(&logits, token_id)?);
            }
            token_id
        }
    };
    {
        let _span = onnx_genai_ort::prof_span!("loop.commit_token");
        backend.commit_token(token_id)?;
    }
    let _commit_span = onnx_genai_ort::prof_span!("loop.commit_selected");
    let finish = commit_selected_token(
        crate::decode_loop::SelectionObservation::Immediate,
        state,
        backend.processor_prompt_tokens(),
        token_id,
        options,
        chain,
        tokenizer,
        callback,
        None,
    )?;
    Ok((token_id, finish))
}

pub(crate) type SelectedTokenFinalizer<'a> =
    dyn FnMut(Option<&FinishReason>) -> anyhow::Result<()> + 'a;

// Physical finalization must run after stop selection and before publication;
// keep its fallible hook explicit at this shared commit boundary.
/// Selection may be prepared inside a verified block before observers are
/// allowed to see it. Deferred observations are emitted only after that
/// block's cancellation/admission boundary succeeds.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SelectionObservation {
    Immediate,
    #[cfg(feature = "native-backend")]
    Deferred,
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_selected_token(
    observation: SelectionObservation,
    state: &mut DecodeLoopState,
    prompt_tokens: &[TokenId],
    token_id: TokenId,
    options: &GenerateOptions,
    chain: &ProcessorChain,
    tokenizer: &Tokenizer,
    callback: Option<&mut GenerateTokenCallback<'_>>,
    before_publish: Option<&mut SelectedTokenFinalizer<'_>>,
) -> anyhow::Result<Option<FinishReason>> {
    if state.step == 0 {
        state.text_decoder = crate::tokenization::TokenTextDecoder::with_preserved_tokens(
            &options.effective_preserved_tokens(),
            chain.allocation_scope(),
        );
        state
            .text_decoder
            .set_byte_limit(options.max_constraint_bytes)?;
        if let Some(prepared) = chain.publication_preparation() {
            state.text_decoder.bind_preparation(prepared.clone());
        } else if let Some(contract) = chain.publication_decoder() {
            state
                .text_decoder
                .bind_literal_decoder(contract.clone(), options.max_constraint_bytes);
        }
    }
    let probability_budget = state.text_decoder.probability_budget();
    let probability_prefix = if let Some(record) =
        state.logprobs.as_ref().and_then(|records| records.last())
    {
        probability_budget.require_tokens(state.generated_tokens.len())?;
        let accepted = probability_budget.extended(tokenizer, token_id, &state.allocation_scope)?;
        let snapshot = if record.top().iter().any(|(id, _)| id != token_id) {
            // Own the candidate boundary before advancing the actual decoder.
            let admission = accepted.admit_fork(
                tokenizer,
                &state.allocation_scope,
                crate::ProcessorAllocationRole::Scratch,
            )?;
            Some((
                state
                    .text_decoder
                    .try_clone()
                    .context("snapshot live decoder for precommit probability alternatives")?,
                admission,
            ))
        } else {
            None
        };
        Some((snapshot, accepted))
    } else {
        None
    };
    state.generated_tokens.push(token_id);
    // Which token this step produced. Without it a timeline shows that a step
    // happened but not what came out of it, so a stall cannot be tied to the
    // text being generated at the time. The text is whatever the loop already
    // decoded — tracing does not run the tokenizer itself, so a traced run
    // decodes exactly as often as an untraced one.
    let mut commit_span = onnx_genai_ort::prof_span!("loop.commit_selected_token");
    commit_span.set_arg("token_id", token_id);
    let decode_text = callback.is_some()
        || state.logprobs.is_some()
        || !chain.is_empty()
        || state.custom_sampler.is_some()
        || chain.publication_decoder().is_some();
    let publication_admission = if decode_text {
        Some(if let Some((_, accepted)) = &probability_prefix {
            accepted.admit_publication(tokenizer, &state.allocation_scope)?
        } else {
            crate::canonical_decode_bound::publication_admission(
                tokenizer,
                &state.generated_tokens,
                &state.allocation_scope,
            )?
        })
    } else {
        None
    };
    let mut token_text = if decode_text {
        let _span = onnx_genai_ort::prof_span!("loop.detokenize");
        match probability_prefix.as_ref() {
            Some((_, accepted)) => state
                .text_decoder
                .step_with_probability_bound(tokenizer, token_id, accepted)?,
            None => state.text_decoder.step(tokenizer, token_id)?,
        }
    } else {
        String::new()
    };
    if !token_text.is_empty() {
        commit_span.set_arg("token", token_text.clone());
    }
    state.generated_text.push_str(&token_text);
    let context = if chain.is_empty() {
        ProcessorContext::default()
    } else {
        ProcessorContext {
            prompt_tokens,
            generated_tokens: &state.generated_tokens,
            generated_text: &state.generated_text,
            step: state.step,
        }
    };
    let mut finish_reason = finish_reason_after_token(token_id, options, chain, &context);
    if decode_text && (finish_reason.is_some() || state.step + 1 >= options.max_new_tokens) {
        let tail = state.text_decoder.finish(tokenizer)?;
        state.generated_text.push_str(&tail);
        token_text.push_str(&tail);
        if !tail.is_empty() && finish_reason.is_none() && !chain.is_empty() {
            let context = ProcessorContext {
                prompt_tokens,
                generated_tokens: &state.generated_tokens,
                generated_text: &state.generated_text,
                step: state.step,
            };
            finish_reason = finish_reason_after_token(token_id, options, chain, &context);
        }
    }
    if let Some((snapshot, accepted)) = probability_prefix {
        let prefix = snapshot
            .as_ref()
            .map_or(&state.text_decoder, |(decoder, _admission)| decoder);
        let record = state.logprobs.as_mut().and_then(|records| records.last_mut()).context("selected token has no scored probability record; prepare scores before publication")?;
        anyhow::ensure!(
            record.token_id() == token_id,
            "probability record belongs to another selected token; retain the score at its decoder boundary"
        );
        record.prepared_top = Some(crate::TokenTextFragments::prepare_alternatives(
            tokenizer,
            record,
            prefix,
            &probability_budget,
            &state.allocation_scope,
        )?);
        state.text_decoder.commit_probability_budget(accepted);
    }
    let terminal = finish_reason.is_some() || state.step + 1 >= options.max_new_tokens;
    let publication_finish = finish_reason
        .clone()
        .or_else(|| (state.step + 1 >= options.max_new_tokens).then_some(FinishReason::MaxTokens));
    let channels = match chain.channel_delivery() {
        crate::text_publication::ChannelDelivery::Live => state.publication.observe(
            options,
            &state.allocation_scope,
            &token_text,
            terminal.then_some(state.generated_text.as_str()),
            publication_finish.as_ref(),
        )?,
        // The actual Native turn stager delivers only after full semantic
        // commit. Final-result preparation supplies its immutable row table.
        crate::text_publication::ChannelDelivery::CommitOnly => None,
    };
    if let Some(finalize) = before_publish {
        finalize(finish_reason.as_ref()).with_context(|| {
            format!("finalize selected token {token_id} physical state before publication")
        })?;
    }
    state
        .clock
        .token_selected(state.generated_tokens.len(), observation);
    if let Some(callback) = callback {
        callback(GenerateToken {
            channels,
            timings: state.clock.snapshot(),
            logprob: state
                .logprobs
                .as_ref()
                .and_then(|values| values.last())
                .cloned(),
            token_id,
            text: match publication_admission {
                Some(admission) => crate::Utf8Text::from_admitted_string(token_text, admission)?,
                None => crate::Utf8Text::empty(),
            },
            finish_reason: finish_reason.clone(),
        })?;
    }
    state.step += 1;
    Ok(finish_reason)
}

pub(crate) fn finish_result(
    tokenizer: &Tokenizer,
    generated_tokens: &[TokenId],
    finish_reason: FinishReason,
    prefix_cache_hit_len: usize,
    logprobs: Option<&[TokenLogprob]>,
    options: &GenerateOptions,
    context: crate::publication_decoder::PublicationContext<'_>,
) -> anyhow::Result<GenerateResult> {
    let scope = context.scope;
    let token_ids = crate::TokenIds::copy_from(
        scope.clone(),
        generated_tokens,
        crate::ProcessorAllocationRole::Output,
    )?;
    let text_fragments = if logprobs.is_some() || options.response_projection.is_some() {
        crate::canonical_decode_bound::fragments(
            Some(tokenizer),
            token_ids.clone(),
            &options.effective_preserved_tokens(),
            context,
        )?
    } else {
        crate::TokenTextFragments::empty()
    };
    let logprobs = logprobs
        .map(|entries| {
            crate::GenerationLogprobs::prepare(
                entries.to_vec(),
                text_fragments.clone(),
                generated_tokens,
            )
        })
        .transpose()?;
    let text = crate::canonical_decode_bound::generation_text(
        tokenizer,
        generated_tokens,
        options,
        context,
    )?;
    let (channels, channel_fragments) = crate::text_publication::project_result(
        options,
        generated_tokens.len(),
        &text_fragments,
        text.as_str(),
        scope,
        &finish_reason,
    )?;
    Ok(GenerateResult {
        channels,
        channel_fragments,
        timings: None,
        retained_cache_tokens: 0,
        text_fragments,
        text,
        preserved_tokens: options.effective_preserved_tokens(),
        token_ids,
        finish_reason,
        tool_calls: Vec::new(),
        prefix_cache_hit_len,
        logprobs,
        budget_cap: None,
    })
}

/// Retain model logits only when probability reporting requests them. Sampling
/// mutates its own logits; the selected token is scored against this snapshot.
pub(crate) struct ProbabilitySnapshot {
    model: Option<LogitsRow>,
    defined_token_ids: Option<onnx_genai_model_io::TokenIdInventory>,
    workspace: ProbabilityWorkspace,
}

/// Admit every numeric output and ranking byte before processors/samplers can
/// mutate state or consume RNG. Scoring after selection performs no allocation.
struct ProbabilityWorkspace {
    ranked: Option<crate::processor_memory::PendingProcessorArray<TokenId>>,
    ids: crate::processor_memory::PendingProcessorArray<TokenId>,
    scores: crate::processor_memory::PendingProcessorArray<f32>,
    top: usize,
}
impl ProbabilityWorkspace {
    fn prepare(
        scope: &crate::ProcessorAllocationScope,
        vocab: usize,
        top: usize,
        greedy: bool,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            vocab
                .checked_sub(1)
                .is_none_or(|last| u32::try_from(last).is_ok()),
            "probability vocabulary has {vocab} entries and exceeds TokenId range; export a vocabulary addressable by u32 token IDs"
        );
        let top = top.min(vocab);
        let capacity = if greedy {
            2
        } else {
            top.checked_add(2)
                .context("probability output size overflows; reduce top_logprobs")?
        };
        let ids = crate::processor_memory::PendingProcessorArray::new(
            scope.allocate(capacity, crate::ProcessorAllocationRole::Probabilities)?,
        );
        let scores = crate::processor_memory::PendingProcessorArray::new(
            scope.allocate(capacity, crate::ProcessorAllocationRole::Probabilities)?,
        );
        let ranked = if greedy {
            None
        } else {
            Some(crate::processor_memory::PendingProcessorArray::new(
                scope.allocate(
                    vocab
                        .checked_add(1)
                        .context("probability ranking size overflows; reduce the vocabulary")?,
                    crate::ProcessorAllocationRole::Scratch,
                )?,
            ))
        };
        Ok(Self {
            ranked,
            ids,
            scores,
            top,
        })
    }
    fn score(
        mut self,
        logits: &[f32],
        token: TokenId,
        defined_token_ids: Option<&onnx_genai_model_io::TokenIdInventory>,
    ) -> anyhow::Result<TokenLogprob> {
        anyhow::ensure!(
            (token as usize) < logits.len()
                && defined_token_ids.is_none_or(|ids| ids.contains(token)),
            "probability selected token ID {token} is undefined or outside the actual {}-entry output row; retain the same admitted sampling inventory through selection",
            logits.len()
        );
        self.ids.as_mut_slice()[0] = token;
        let Some(mut ranked) = self.ranked.take() else {
            self.ids.as_mut_slice()[1] = token;
            self.scores.as_mut_slice()[0] = 0.;
            self.scores.as_mut_slice()[1] = 0.;
            return TokenLogprob::from_arrays(self.ids, self.scores, 1);
        };
        anyhow::ensure!(
            ranked.len().checked_sub(1) == Some(logits.len()),
            "probability vocabulary changed after workspace admission; retain the same logits row through processor selection"
        );
        let max_logit = logits
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .fold(f32::NEG_INFINITY, f32::max);
        let logsumexp = max_logit
            + logits
                .iter()
                .copied()
                .filter(|v| v.is_finite())
                .map(|v| (v - max_logit).exp())
                .sum::<f32>()
                .ln();
        let score = |id: TokenId| {
            logits
                .get(id as usize)
                .copied()
                .filter(|v| v.is_finite())
                .map_or(f32::NEG_INFINITY, |v| v - logsumexp)
        };
        let selected = score(token);
        self.scores.as_mut_slice()[0] = selected;
        let mut count = 0;
        for (index, value) in logits.iter().enumerate() {
            if (value.is_finite() || *value == f32::NEG_INFINITY)
                && defined_token_ids.is_none_or(|ids| ids.contains(index as TokenId))
            {
                ranked.as_mut_slice()[count] = index as TokenId;
                count += 1;
            }
        }
        ranked.as_mut_slice()[..count].sort_unstable_by(|a, b| score(*b).total_cmp(&score(*a)));
        count = count.min(self.top);
        if !ranked.as_slice()[..count].contains(&token) {
            ranked.as_mut_slice()[count] = token;
            count += 1;
            ranked.as_mut_slice()[..count].sort_unstable_by(|a, b| score(*b).total_cmp(&score(*a)));
        }
        for (index, &id) in ranked.as_slice()[..count].iter().enumerate() {
            self.ids.as_mut_slice()[index + 1] = id;
            self.scores.as_mut_slice()[index + 1] = score(id);
        }
        TokenLogprob::from_arrays(self.ids, self.scores, count)
    }
}
impl ProbabilitySnapshot {
    pub(crate) fn capture(
        options: &GenerateOptions,
        logits: &LogitsRow,
        scope: &crate::ProcessorAllocationScope,
        defined_token_ids: Option<&onnx_genai_model_io::TokenIdInventory>,
    ) -> anyhow::Result<Option<Self>> {
        let Some(top) = options.top_logprobs else {
            return Ok(None);
        };
        let greedy = options.logprob_source == crate::config::LogprobSource::Sampling
            && options.selects_greedily();
        let workspace = ProbabilityWorkspace::prepare(scope, logits.len(), top, greedy).context("admit probability ranking and output before sampling; reduce top_logprobs or release Host headroom")?;
        let model = (options.logprob_source == crate::config::LogprobSource::Model)
            .then(|| logits.try_clone())
            .transpose()?;
        Ok(Some(Self {
            model,
            workspace,
            defined_token_ids: defined_token_ids.cloned(),
        }))
    }
    pub(crate) fn for_token(
        self,
        processed: &[f32],
        token: TokenId,
    ) -> anyhow::Result<TokenLogprob> {
        self.workspace.score(
            self.model.as_deref().unwrap_or(processed),
            token,
            self.defined_token_ids.as_ref(),
        )
    }
}

#[cfg(test)]
pub(crate) fn logprob_for_token(
    scope: &crate::ProcessorAllocationScope,
    logits: &[f32],
    token: TokenId,
    top: usize,
) -> anyhow::Result<TokenLogprob> {
    ProbabilityWorkspace::prepare(scope, logits.len(), top, false)?.score(logits, token, None)
}

pub(crate) fn reached_context_limit(
    current_context_len: usize,
    max_context: Option<usize>,
) -> bool {
    max_context.is_some_and(|limit| current_context_len >= limit)
}

pub(crate) fn exceeded_context_limit(
    current_context_len: usize,
    max_context: Option<usize>,
) -> bool {
    max_context.is_some_and(|limit| current_context_len > limit)
}

#[cfg(test)]
mod tests {
    #[cfg(feature = "native-backend")]
    #[test]
    fn managed_probability_partial_admission_retires_candidates_and_preserves_old_owners()
    -> anyhow::Result<()> {
        use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
        use onnx_runtime_ir::{DataType, Graph, static_shape};
        use onnx_runtime_memory_api::{DeviceKey, Tier};
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
        };
        use std::sync::Arc;
        for available in [11, 23, 39] {
            let manager = ProcessMemoryManager::new()?;
            let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                DeviceKey::HOST,
                0,
                64,
                0,
            )));
            let memory = CpuBufferMemory::governed(&manager, books.clone())?;
            let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
                CpuMemoryResources::default().with_buffer_memory(memory.clone())?,
            )?);
            let mut graph = Graph::new();
            graph.opset_imports.insert(String::new(), 17);
            let input = graph.create_named_value("input", DataType::Uint8, static_shape([0]));
            graph.add_input(input);
            graph.add_output(input);
            let session = onnx_runtime_session::InferenceSession::from_graph_with_provider(
                graph,
                Arc::new(onnx_runtime_loader::WeightStore::new()),
                std::path::Path::new("."),
                cpu,
                None,
            )?;
            let scope = crate::ProcessorAllocationScope::host(
                books.clone(),
                &manager,
                session.host_tensor_allocator()?,
            )?;
            let mut old = scope.allocate::<u32>(1, crate::ProcessorAllocationRole::History)?;
            old.as_mut_slice()[0] = 7;
            let blocker = scope
                .allocate::<u8>(64 - 4 - available, crate::ProcessorAllocationRole::Scratch)?;
            let baseline = books.used(Tier::Host);
            let before: std::collections::HashSet<_> = manager
                .snapshot()?
                .allocations
                .into_iter()
                .map(|a| a.identity)
                .collect();
            let logits = crate::LogitsRow::from_host_row(vec![1., 2., 3.]);
            let options = crate::GenerateOptions {
                top_logprobs: Some(1),
                ..Default::default()
            };
            let error = super::ProbabilitySnapshot::capture(&options, &logits, &scope, None)
                .err()
                .expect("IDs, scores, or ranking must refuse at the actual selected boundary");
            assert!(
                format!("{error:#}").contains("before sampling"),
                "{error:#}"
            );
            assert_eq!(books.used(Tier::Host), baseline);
            assert_eq!(manager.process_used(Tier::Host), baseline);
            assert_eq!(
                memory.retained_bytes(),
                0,
                "failed local candidates never become idle"
            );
            let after: std::collections::HashSet<_> = manager
                .snapshot()?
                .allocations
                .into_iter()
                .map(|a| a.identity)
                .collect();
            assert_eq!(before, after);
            assert_eq!(old.as_slice(), &[7]);
            blocker.require_backing_release();
            drop(blocker);
            let invalid_ids =
                scope.allocate::<u32>(2, crate::ProcessorAllocationRole::Probabilities)?;
            let invalid_scores =
                scope.allocate::<f32>(1, crate::ProcessorAllocationRole::Probabilities)?;
            let error = crate::TokenLogprob::from_arrays(
                crate::processor_memory::PendingProcessorArray::new(invalid_ids),
                crate::processor_memory::PendingProcessorArray::new(invalid_scores),
                1,
            )
            .expect_err("mismatched numeric geometry must refuse");
            assert!(
                error.to_string().contains("probability arrays"),
                "{error:#}"
            );
            assert_eq!(books.used(Tier::Host), 4);
            assert_eq!(manager.process_used(Tier::Host), 4);
            assert_eq!(memory.retained_bytes(), 0);
            assert_eq!(old.as_slice(), &[7]);
            let prepared = super::ProbabilitySnapshot::capture(&options, &logits, &scope, None)?
                .expect("retry fits");
            assert_eq!(books.used(Tier::Host), 44);
            let record = prepared.for_token(&logits, 0)?;
            assert_eq!(
                books.used(Tier::Host),
                28,
                "private ranking scratch retires after scoring"
            );
            assert_eq!(manager.process_used(Tier::Host), 28);
            assert_eq!(memory.retained_bytes(), 0);
            assert_eq!(
                record.top().iter().map(|(id, _)| id).collect::<Vec<_>>(),
                [2, 0]
            );
            let alias = record.clone();
            drop(record);
            assert_eq!(books.used(Tier::Host), 28);
            assert_eq!(alias.token_id(), 0);
            drop(alias);
            assert_eq!(
                memory.retained_bytes(),
                24,
                "successful output alone follows normal reuse policy"
            );
            assert_eq!(memory.trim_idle(u64::MAX)?, 24);
            assert_eq!(books.used(Tier::Host), 4);
            assert_eq!(manager.process_used(Tier::Host), 4);
            assert_eq!(old.as_slice(), &[7]);
            drop(old);
            assert_eq!(memory.trim_idle(u64::MAX)?, 4);
            assert_eq!(books.used(Tier::Host), 0);
            assert_eq!(manager.process_used(Tier::Host), 0);
            assert!(manager.snapshot()?.allocations.is_empty());
        }
        Ok(())
    }
    #[test]
    fn numeric_probability_workspace_refunds_failed_admission_and_retains_cloned_payload()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::Tier;
        let scope = crate::ProcessorAllocationScope::standalone(64);
        let logits = LogitsRow::from_host_row(vec![1., 2., 3.]);
        let options = crate::GenerateOptions {
            top_logprobs: Some(1),
            ..Default::default()
        };
        let pressure = scope.reserve_external(32, crate::ProcessorAllocationRole::Scratch)?;
        let failure = super::ProbabilitySnapshot::capture(&options, &logits, &scope, None)
            .err()
            .expect("output arrays fit, but the real ranking allocation must refuse");
        assert!(
            format!("{failure:#}").contains("before sampling"),
            "{failure:#}"
        );
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            32,
            "partial output admission must refund on failure"
        );
        drop(pressure);
        let prepared =
            super::ProbabilitySnapshot::capture(&options, &logits, &scope, None)?.unwrap();
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            40,
            "two real three-element output arrays and a four-ID ranking allocation"
        );
        let record = prepared.for_token(&logits, 0)?;
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            24,
            "ranking is released; actual numeric output remains owned"
        );
        assert_eq!(record.token_id(), 0);
        assert_eq!(
            record.top().iter().map(|(id, _)| id).collect::<Vec<_>>(),
            [2, 0]
        );
        let retained = record.clone();
        drop(record);
        assert_eq!(
            scope.memory_governor().used(Tier::Host),
            24,
            "a result clone must retain the same payload, not duplicate numeric allocation or refund it"
        );
        assert!(
            scope
                .allocate::<u8>(64, crate::ProcessorAllocationRole::Scratch)
                .is_err()
        );
        drop(retained);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
        assert_eq!(
            scope
                .allocate::<u8>(64, crate::ProcessorAllocationRole::Scratch)?
                .len(),
            64
        );
        Ok(())
    }

    #[test]
    fn numeric_probability_values_ignore_unused_capacity_and_preserve_point_mass()
    -> anyhow::Result<()> {
        let scope = crate::ProcessorAllocationScope::standalone(4096);
        let logits = LogitsRow::from_host_row(vec![1., 2., 3.]);
        let options = crate::GenerateOptions {
            top_logprobs: Some(1),
            ..Default::default()
        };
        let prepared =
            super::ProbabilitySnapshot::capture(&options, &logits, &scope, None)?.unwrap();
        let actual = prepared.for_token(&logits, 2)?;
        let expected_score = -(1.0_f32 + (-1.0_f32).exp() + (-2.0_f32).exp()).ln();
        assert!((actual.logprob() - expected_score).abs() < 1e-6);
        let copy = crate::TokenLogprob::new(&scope, 2, actual.logprob(), &[(2, actual.logprob())])?;
        assert_eq!(
            actual, copy,
            "immutable record equality describes values, not allocation capacity"
        );
        let options = crate::GenerateOptions {
            top_logprobs: Some(0),
            logprob_source: crate::LogprobSource::Sampling,
            greedy: true,
            ..Default::default()
        };
        let point = super::ProbabilitySnapshot::capture(&options, &logits, &scope, None)?
            .unwrap()
            .for_token(&logits, 2)?;
        assert_eq!(point.logprob(), 0.);
        assert_eq!(point.top().iter().collect::<Vec<_>>(), [(2, 0.)]);
        Ok(())
    }

    #[test]
    fn sparse_high_id_probability_reports_filter_holes_preserve_model_mass_and_funded_seeded_retry()
    -> anyhow::Result<()> {
        use onnx_runtime_memory_api::Tier;
        let tokenizer = onnx_genai_model_io::Tokenizer::from_json_bytes(
            &serde_json::to_vec(&serde_json::json!({
                "version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":{"type":"Fuse"},
                "model":{"type":"WordLevel","vocab":{"<unk>":0,"one":1,"two":2,"":4,"input":12,"forty":40},"unk_token":"<unk>"}
            }))?,
            "sparse probability fixture",
        )?;
        let inventory = tokenizer.token_id_inventory().clone();
        assert_eq!(tokenizer.inner().id_to_token(39), None);
        assert_eq!(tokenizer.decode(&[40])?, "forty");
        assert_eq!(tokenizer.decode(&[4])?, "");
        let mut raw = vec![f32::NEG_INFINITY; 41];
        raw[0] = 1.;
        raw[40] = 2.;
        raw[39] = 9.;
        let model = LogitsRow::from_host_row(raw.clone());
        let options = crate::GenerateOptions {
            top_logprobs: Some(41),
            logprob_source: crate::LogprobSource::Model,
            seed: Some(71),
            ..Default::default()
        };
        let low = crate::ProcessorAllocationScope::standalone(1);
        let mut rng = crate::sampling::SamplingRng::new(options.seed);
        let mut untouched_rng = rng.clone();
        assert!(
            super::ProbabilitySnapshot::capture(&options, &model, &low, Some(&inventory)).is_err()
        );
        assert_eq!(low.memory_governor().used(Tier::Host), 0);
        assert_eq!(
            rng.value_for(&options),
            untouched_rng.value_for(&options),
            "failed capture must precede RNG consumption"
        );
        let scope = crate::ProcessorAllocationScope::standalone(64 * 1024);
        let chain = crate::ProcessorChain::new(scope.clone()).with_sampling_vocabulary(
            Some(crate::pipeline::token_policy::SelectionVocabulary::fixed(
                41,
            )?),
            Some(inventory.clone()),
        )?;
        let captured = super::ProbabilitySnapshot::capture(
            &options,
            &model,
            &scope,
            chain.defined_token_ids(),
        )?
        .unwrap();
        let mut processed = raw.clone();
        chain.process(&mut processed, &crate::ProcessorContext::default())?;
        assert_eq!(processed[39], f32::NEG_INFINITY);
        assert_eq!(processed[40], 2.);
        let report = captured.for_token(&processed, 40)?;
        let raw_lse = 9. + (1. + (-7.0_f32).exp() + (-8.0_f32).exp()).ln();
        assert!((report.logprob() - (2. - raw_lse)).abs() < 1e-6);
        let ids = report.top().iter().map(|(id, _)| id).collect::<Vec<_>>();
        assert_eq!(ids.len(), 6);
        assert!(ids.contains(&40));
        assert!(ids.iter().all(|id| inventory.contains(*id)));
        assert_eq!(ids.iter().filter(|id| **id == 40).count(), 1);
        for id in ids {
            assert!(tokenizer.inner().id_to_token(id).is_some());
            let _actual_piece = tokenizer.decode(&[id])?;
        }
        drop(report);
        let processed_options = crate::GenerateOptions {
            logprob_source: crate::LogprobSource::Processed,
            ..options.clone()
        };
        let report = super::ProbabilitySnapshot::capture(
            &processed_options,
            &model,
            &scope,
            chain.defined_token_ids(),
        )?
        .unwrap()
        .for_token(&processed, 40)?;
        let expected = -(1. + (-1.0_f32).exp()).ln();
        assert!((report.logprob() - expected).abs() < 1e-6);
        assert!(report.top().iter().all(|(id, _)| inventory.contains(id)));
        drop(report);
        let invalid = super::ProbabilitySnapshot::capture(
            &options,
            &model,
            &scope,
            chain.defined_token_ids(),
        )?
        .unwrap()
        .for_token(&processed, 39);
        assert!(invalid.is_err());
        drop(invalid);
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
        let mut first = crate::sampling::SamplingRng::new(options.seed);
        let mut retry = crate::sampling::SamplingRng::new(options.seed);
        let mut a = raw.clone();
        let mut b = raw;
        let context = crate::ProcessorContext::default();
        let selected = crate::processors::select_next_token_with_rng(
            &mut a, &context, &options, &chain, &mut first,
        )?;
        assert_eq!(
            selected,
            crate::processors::select_next_token_with_rng(
                &mut b, &context, &options, &chain, &mut retry
            )?
        );
        assert!(inventory.contains(selected));
        assert_eq!(first.value_for(&options), retry.value_for(&options));
        assert_eq!(scope.memory_governor().used(Tier::Host), 0);
        Ok(())
    }

    #[test]
    fn model_probability_snapshot_precedes_bias_and_preserves_selected_metadata() {
        let scope = crate::ProcessorAllocationScope::standalone(4096);
        let model = LogitsRow::from_host_row(vec![1.0, 2.0, 3.0]);
        let options = crate::GenerateOptions {
            top_logprobs: Some(1),
            logprob_source: crate::LogprobSource::Model,
            ..Default::default()
        };
        let snapshot = super::ProbabilitySnapshot::capture(&options, &model, &scope, None)
            .unwrap()
            .unwrap();
        let processed = vec![1000.0, f32::NEG_INFINITY, f32::NEG_INFINITY];
        let actual = snapshot.for_token(&processed, 0).unwrap();
        assert_eq!(
            actual,
            super::logprob_for_token(&scope, &model, 0, 1).unwrap()
        );
        assert_eq!(actual.top().len(), 2); // selected token remains distinct from top-1
        let zero = super::logprob_for_token(&scope, &[0.0, f32::NEG_INFINITY], 0, 2).unwrap();
        assert_eq!(
            zero.top().iter().collect::<Vec<_>>(),
            vec![(0, 0.0), (1, f32::NEG_INFINITY)]
        );
        let processed_options = crate::GenerateOptions {
            logprob_source: crate::LogprobSource::Processed,
            ..options.clone()
        };
        let snapshot =
            super::ProbabilitySnapshot::capture(&processed_options, &model, &scope, None)
                .unwrap()
                .unwrap();
        assert!(snapshot.model.is_none());
        assert_eq!(snapshot.for_token(&processed, 0).unwrap().logprob(), 0.0);
        let disabled = crate::GenerateOptions {
            top_logprobs: None,
            ..options
        };
        assert!(
            super::ProbabilitySnapshot::capture(&disabled, &model, &scope, None)
                .unwrap()
                .is_none()
        );
    }

    /// The interpreter these loop tests drive.
    ///
    /// The loop is the workflow's, so a unit test must supply one; using the
    /// same emitter a minimal real decoder goes through keeps the test on the
    /// production path instead of a bespoke shape.
    fn canonical_runtime() -> crate::pipeline::WorkflowRuntime {
        crate::pipeline::generation::test_decoder_runtime()
            .expect("a minimal decoder workflow builds a hosted interpreter")
    }

    use super::*;
    use crate::processors::build_processor_chain;
    use std::path::Path;

    #[cfg(feature = "native-backend")]
    #[test]
    fn model_snapshot_cow_refusal_preserves_working_rng_before_processor_or_sampler_mutation()
    -> anyhow::Result<()> {
        use onnx_runtime_ep_cpu::{CpuBufferMemory, CpuExecutionProvider, CpuMemoryResources};
        use onnx_runtime_ir::{DataType, Graph, static_shape};
        use onnx_runtime_memory_api::{DeviceKey, Tier};
        use onnx_runtime_memory_governor::{
            LeaseLedger, LedgerGovernor, MemoryGovernor, ProcessMemoryManager,
        };
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        struct Probe(Arc<AtomicUsize>);
        impl crate::LogitProcessor for Probe {
            fn process(
                &self,
                logits: &mut [f32],
                _: &ProcessorContext,
                _: &mut crate::ProcessorWorkspace,
            ) -> anyhow::Result<()> {
                self.0.fetch_add(1, Ordering::SeqCst);
                logits[0] += 100.0;
                Ok(())
            }
            fn name(&self) -> &str {
                "preflight_write_probe"
            }
        }
        struct SamplerProbe(Arc<AtomicUsize>);
        impl crate::Sampler for SamplerProbe {
            fn sample(
                &mut self,
                _: &[f32],
                _: &ProcessorContext,
                _: &crate::ProcessorAllocationScope,
            ) -> TokenId {
                self.0.fetch_add(1, Ordering::SeqCst);
                0
            }
            fn name(&self) -> &str {
                "preflight_sampler_probe"
            }
        }
        let tokenizer = tokenizer()?;
        for preview in [false, true] {
            for custom_sampler in [false, true] {
                for admit_numeric in [false, true] {
                    let manager = ProcessMemoryManager::new()?;
                    let books = Arc::new(LedgerGovernor::new(LeaseLedger::new_for_device(
                        DeviceKey::HOST,
                        0,
                        65536,
                        0,
                    )));
                    let domain = CpuBufferMemory::governed(&manager, books.clone())?;
                    let cpu = Arc::new(CpuExecutionProvider::initialized_with_resources(
                        CpuMemoryResources::default().with_buffer_memory(domain.clone())?,
                    )?);
                    let mut graph = Graph::new();
                    graph.opset_imports.insert(String::new(), 17);
                    let input =
                        graph.create_named_value("input", DataType::Uint8, static_shape([0]));
                    graph.add_input(input);
                    graph.add_output(input);
                    let session = onnx_runtime_session::InferenceSession::from_graph_with_provider(
                        graph,
                        Arc::new(onnx_runtime_loader::WeightStore::new()),
                        Path::new("."),
                        cpu,
                        None,
                    )?;
                    let allocator = session.host_tensor_allocator()?;
                    let scope = crate::ProcessorAllocationScope::host(
                        books.clone(),
                        &manager,
                        allocator.clone(),
                    )?;
                    let host_baseline = manager.process_used(Tier::Host);
                    let ledger_baseline = books.used(Tier::Host);
                    let mut backing = allocator.array::<f32>(3)?;
                    backing.as_mut_slice().copy_from_slice(&[0.0, 0.4, 1.0]);
                    let mut logits = crate::LogitsBatch::from_array(backing, 1, 3)?
                        .into_iter()
                        .next()
                        .unwrap();
                    let full_quota = host_baseline + 12;
                    assert_eq!(manager.process_used(Tier::Host), full_quota);
                    manager.set_process_limit(Tier::Host, full_quota)?;
                    // This row has no external aliases: unique mutation succeeds
                    // at full quota. Only Model capture inside the working step
                    // introduces the alias that requires a new 12-byte COW owner.
                    assert_eq!(logits.try_mut()?, [0.0, 0.4, 1.0]);
                    assert_eq!(manager.process_used(Tier::Host), full_quota);
                    if admit_numeric {
                        // Three primitive IDs and scores (24 bytes), plus four
                        // ranking IDs (16 bytes). Admit the real new workspace
                        // while leaving no headroom for the original 12-byte COW.
                        manager.set_process_limit(Tier::Host, full_quota + 40)?;
                    }
                    let writes = Arc::new(AtomicUsize::new(0));
                    let samples = Arc::new(AtomicUsize::new(0));
                    let mut chain = ProcessorChain::new(scope.clone());
                    chain.add(Box::new(Probe(writes.clone())));
                    let options = GenerateOptions {
                        seed: Some(41),
                        greedy: false,
                        temperature: 1.0,
                        top_logprobs: Some(1),
                        logprob_source: crate::LogprobSource::Model,
                        stop_on_eos: false,
                        ..Default::default()
                    };
                    let mut state =
                        DecodeLoopState::new(0, options.seed, options.top_logprobs, scope);
                    if custom_sampler {
                        state.custom_sampler = Some(Box::new(SamplerProbe(samples.clone())));
                    }
                    let mut expected_rng = state.rng.clone();
                    let mut preview_rng = state.rng.clone();
                    let preview_value = preview_rng.value_for(&options);
                    let forward = ForwardOutcome {
                        rate: None,
                        processor_preparation: None,
                        device_token: None,
                        logits: Some(WorkingLogitsRow::from_fresh_forward(logits)),
                        rng_value: preview.then_some(preview_value),
                        rng_after: preview.then_some(preview_rng),
                    };
                    let mut backend = MockBackend::new(false);
                    let mut publications = 0;
                    let error = select_and_commit_step(
                        &mut backend,
                        &mut state,
                        &options,
                        &chain,
                        &tokenizer,
                        forward,
                        Some(&mut |_| {
                            publications += 1;
                            Ok(())
                        }),
                    )
                    .unwrap_err();
                    let message = format!("{error:#}");
                    assert!(
                        message.contains(if admit_numeric {
                            "mutable Native logits row"
                        } else {
                            "admit probability ranking and output before sampling"
                        }),
                        "numeric_admitted={admit_numeric}, preview={preview}, custom={custom_sampler}: {message}"
                    );
                    assert!(
                        error
                            .chain()
                            .any(|cause| cause.is::<onnx_runtime_memory_api::MemoryError>()),
                        "{message}"
                    );
                    let mut actual_rng = state.rng.clone();
                    for draw in 0..16 {
                        assert_eq!(
                            actual_rng.value_for(&options).to_bits(),
                            expected_rng.value_for(&options).to_bits(),
                            "working RNG changed at draw {draw}, preview={preview}, custom={custom_sampler}"
                        );
                    }
                    assert_eq!(writes.load(Ordering::SeqCst), 0);
                    assert_eq!(samples.load(Ordering::SeqCst), 0);
                    assert_eq!(publications, 0);
                    assert!(backend.committed.is_empty());
                    assert!(state.generated_tokens.is_empty());
                    assert!(state.generated_text.is_empty());
                    assert_eq!(state.step, 0);
                    assert!(state.logprobs.as_ref().unwrap().is_empty());
                    assert_eq!(manager.process_used(Tier::Host), host_baseline);
                    assert_eq!(books.used(Tier::Host), ledger_baseline);
                    drop(state);
                    drop(chain);
                    drop(allocator);
                    drop(session);
                    assert_eq!(manager.process_used(Tier::Host), 0);
                    assert_eq!(books.used(Tier::Host), 0);
                    assert_eq!(
                        domain.retained_bytes(),
                        0,
                        "the consumed fresh forward row is private selection scratch, not a published product"
                    );
                }
            }
        }
        Ok(())
    }

    #[derive(Clone, Copy)]
    enum SampledOutcome {
        HardError,
        NotApplicable,
        #[allow(dead_code)]
        Token(TokenId),
    }

    struct MockBackend {
        logits: Vec<Vec<f32>>,
        next_logits: usize,
        sampled_attempts: usize,
        sampled_supported: bool,
        sampled_failed: bool,
        sampled_outcome: SampledOutcome,
        committed: Vec<TokenId>,
    }

    impl MockBackend {
        fn new(sampled_supported: bool) -> Self {
            Self::with_outcome(sampled_supported, SampledOutcome::HardError)
        }

        fn with_outcome(sampled_supported: bool, sampled_outcome: SampledOutcome) -> Self {
            Self::with_logits(
                sampled_supported,
                sampled_outcome,
                vec![
                    vec![0.0, 0.4, 1.0],
                    vec![0.5, 1.0, 0.0],
                    vec![1.0, 0.0, 0.5],
                ],
            )
        }

        fn with_logits(
            sampled_supported: bool,
            sampled_outcome: SampledOutcome,
            logits: Vec<Vec<f32>>,
        ) -> Self {
            Self {
                logits,
                next_logits: 0,
                sampled_attempts: 0,
                sampled_supported,
                sampled_failed: false,
                sampled_outcome,
                committed: Vec::new(),
            }
        }
    }

    impl DecodeLoopBackend for MockBackend {
        fn context_len(&self) -> usize {
            self.committed.len() + 1
        }

        fn processor_prompt_tokens(&self) -> &[TokenId] {
            &[0]
        }

        fn next_logits(&mut self) -> anyhow::Result<LogitsRow> {
            let logits = self.logits[self.next_logits].clone();
            self.next_logits += 1;
            Ok(LogitsRow::from_host_row(logits))
        }

        fn commit_token(&mut self, token_id: TokenId) -> anyhow::Result<()> {
            self.committed.push(token_id);
            Ok(())
        }

        fn sampled_fastpath_supported(&self) -> bool {
            self.sampled_supported && !self.sampled_failed
        }

        fn next_token_sampled(
            &mut self,
            _params: &onnx_genai_ort::DeviceSampleParams,
        ) -> anyhow::Result<Option<TokenId>> {
            self.sampled_attempts += 1;
            match self.sampled_outcome {
                SampledOutcome::HardError => anyhow::bail!("device sampler unavailable"),
                SampledOutcome::NotApplicable => Ok(None),
                SampledOutcome::Token(token) => Ok(Some(token)),
            }
        }

        fn sampled_fastpath_failed(&mut self) {
            self.sampled_failed = true;
        }
    }

    fn tokenizer() -> anyhow::Result<Tokenizer> {
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm/tokenizer.json")
            .canonicalize()?;
        Tokenizer::from_file(&fixture).map_err(Into::into)
    }

    fn tool_protocol_tokenizer() -> anyhow::Result<Tokenizer> {
        Tokenizer::from_file(
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../tests/fixtures/tiny-tool-call/tokenizer.json"),
        )
        .map_err(Into::into)
    }

    fn generated_tokens(tokenizer: &Tokenizer, text: &str) -> anyhow::Result<Vec<TokenId>> {
        let tokens = tokenizer.encode(text)?;
        Ok(tokens
            .into_iter()
            .filter(|token| {
                tokenizer
                    .decode(&[*token])
                    .is_ok_and(|piece| !piece.is_empty())
            })
            .collect())
    }

    #[test]
    fn terminal_token_projection_matches_committed_history_and_decoder_policy() -> anyhow::Result<()>
    {
        use crate::tokenization::{SpecialTokenHandling, TokenTextDecoder};
        use serde_json::{Value, json};
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/tiny-llm/tokenizer.json");
        let original: Value = serde_json::from_slice(&std::fs::read(source)?)?;
        for registered_special in [false, true] {
            let mut value = original.clone();
            if registered_special {
                value["added_tokens"] = json!([{
                    "id":3,"content":"<eos>","single_word":false,"lstrip":false,
                    "rstrip":false,"normalized":false,"special":true
                }]);
            }
            let scratch = tempfile::tempdir()?;
            let path = scratch.path().join("tokenizer.json");
            std::fs::write(&path, serde_json::to_vec(&value)?)?;
            let tokenizer = Tokenizer::from_file(path)?;
            for stop_on_eos in [false, true] {
                let options = GenerateOptions {
                    eos_token_id: Some(3),
                    stop_on_eos,
                    max_new_tokens: 2,
                    ..Default::default()
                };
                let mut state = DecodeLoopState::new(
                    0,
                    None,
                    None,
                    crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
                );
                let mut events = Vec::new();
                let mut callback = |token| {
                    events.push(token);
                    Ok(())
                };
                let chain = ProcessorChain::new(state.allocation_scope.clone());
                let finish = commit_selected_token(
                    crate::decode_loop::SelectionObservation::Immediate,
                    &mut state,
                    &[],
                    3,
                    &options,
                    &chain,
                    &tokenizer,
                    Some(&mut callback),
                    None,
                )?;
                assert_eq!(finish, stop_on_eos.then_some(FinishReason::EosToken));
                assert_eq!(state.generated_tokens, [3]);
                let text = if registered_special { "" } else { "<eos>" };
                assert_eq!(state.generated_text, text);
                assert_eq!(events[0].text, text);
                assert_eq!(events[0].finish_reason, finish);
                let mut projection =
                    TokenTextDecoder::new(SpecialTokenHandling::Preserve, chain.allocation_scope());
                let mut projected = projection.step(&tokenizer, 3)?;
                projected.push_str(&projection.finish(&tokenizer)?);
                assert_eq!(
                    projected,
                    tokenizer.decode_with_special_tokens(&state.generated_tokens)?
                );
                assert_eq!(projected, "<eos>");
                if let Some(finish) = finish {
                    let result = finish_result(
                        &tokenizer,
                        &state.generated_tokens,
                        finish,
                        0,
                        None,
                        &options,
                        crate::publication_decoder::PublicationContext::from_chain(&chain),
                    )?;
                    assert_eq!(result.token_ids, [3]);
                    assert_eq!(result.text, text);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn buffered_score_only_publication_bound_inspects_each_selected_spelling_once()
    -> anyhow::Result<()> {
        let tokenizer = tokenizer()?;
        let options = GenerateOptions {
            max_new_tokens: 128,
            ..Default::default()
        };
        let scope = crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024);
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            scope.clone(),
            None,
            None,
        )?;
        let mut state = DecodeLoopState::new(0, None, Some(1), scope);
        let before = crate::canonical_decode_bound::bound_lookup_count();
        for _ in 0..128 {
            state.logprobs.as_mut().unwrap().push(TokenLogprob::new(
                &state.allocation_scope,
                22,
                0.0,
                &[(22, 0.0)],
            )?);
            commit_selected_token(
                crate::decode_loop::SelectionObservation::Immediate,
                &mut state,
                &[],
                22,
                &options,
                &chain,
                &tokenizer,
                None,
                None,
            )?;
        }
        assert_eq!(state.generated_tokens.len(), 128);
        assert_eq!(
            state.generated_text,
            tokenizer.decode(&state.generated_tokens)?
        );
        assert_eq!(
            crate::canonical_decode_bound::bound_lookup_count() - before,
            128,
            "score-only bound preparation must be linear; a prefix scan adds 128*129/2 lookups"
        );
        for record in state.logprobs.as_ref().unwrap() {
            assert!(
                record.alternative_text(0)?.is_none(),
                "selected row retains its prepared decoder proof"
            );
        }
        Ok(())
    }

    #[test]
    fn text_stop_uses_incremental_sequence_text_instead_of_isolated_tokens() -> anyhow::Result<()> {
        let tokenizer = tokenizer()?;
        let options = GenerateOptions {
            max_new_tokens: 8,
            stop_sequences: vec![crate::logits::StopSequence::Text("tok22 tok22".into())],
            ..Default::default()
        };
        let chain = build_processor_chain(
            &options,
            Some(&tokenizer),
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )?;
        let mut state = DecodeLoopState::new(
            0,
            None,
            None,
            crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
        );
        let mut chunks = Vec::new();
        let mut callback = |token: GenerateToken| {
            chunks.push(token.text);
            Ok(())
        };
        assert_eq!(
            commit_selected_token(
                crate::decode_loop::SelectionObservation::Immediate,
                &mut state,
                &[],
                22,
                &options,
                &chain,
                &tokenizer,
                Some(&mut callback),
                None
            )?,
            None
        );
        assert_eq!(
            commit_selected_token(
                crate::decode_loop::SelectionObservation::Immediate,
                &mut state,
                &[],
                22,
                &options,
                &chain,
                &tokenizer,
                Some(&mut callback),
                None
            )?,
            Some(FinishReason::StopSequence { index: 0 })
        );
        assert_eq!(state.generated_text, "tok22 tok22");
        assert_eq!(
            chunks.iter().map(|text| text.as_str()).collect::<String>(),
            state.generated_text
        );
        Ok(())
    }
    #[test]
    fn sampled_fastpath_error_falls_back_to_seeded_host_sampling() -> anyhow::Result<()> {
        let canonical = canonical_runtime();
        let options = GenerateOptions {
            max_new_tokens: 3,
            greedy: false,
            temperature: 0.8,
            top_k: 2,
            top_p: 0.95,
            min_p: 0.1,
            sampler_order: Some(
                crate::SamplerSequence::new(vec![
                    crate::SamplerStage::Temperature,
                    crate::SamplerStage::TopK,
                    crate::SamplerStage::TopP,
                    crate::SamplerStage::MinP,
                ])
                .unwrap(),
            ),
            seed: Some(17),
            ..Default::default()
        };
        let chain = build_processor_chain(
            &options,
            None,
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )?;
        let tokenizer = tokenizer()?;

        let mut fallback_backend = MockBackend::new(true);
        let mut fallback_state = DecodeLoopState::new(
            0,
            options.seed,
            None,
            crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
        );
        let fallback = crate::pipeline::generation::generate_with_decode_core(
            &canonical,
            &mut fallback_backend,
            &mut fallback_state,
            &[],
            crate::pipeline::generation::GenerationRequest {
                control: None,
                options: &options,
                chain: &chain,
                tokenizer: &tokenizer,
                max_context: None,
            },
            None,
        )?;

        let mut host_backend = MockBackend::new(false);
        let mut host_state = DecodeLoopState::new(
            0,
            options.seed,
            None,
            crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
        );
        let host = crate::pipeline::generation::generate_with_decode_core(
            &canonical,
            &mut host_backend,
            &mut host_state,
            &[],
            crate::pipeline::generation::GenerationRequest {
                control: None,
                options: &options,
                chain: &chain,
                tokenizer: &tokenizer,
                max_context: None,
            },
            None,
        )?;

        assert_eq!(fallback.token_ids, host.token_ids);
        assert_eq!(fallback_backend.committed, host_backend.committed);
        assert_eq!(fallback_backend.sampled_attempts, 1);
        Ok(())
    }

    #[test]
    fn seeded_generation_reproduces_the_full_multi_token_stream() -> anyhow::Result<()> {
        let tokenizer = tokenizer()?;
        let generate = |seed| -> anyhow::Result<crate::TokenIds> {
            let options = GenerateOptions {
                max_new_tokens: 24,
                greedy: false,
                stop_on_eos: false,
                seed: Some(seed),
                ..Default::default()
            };
            let chain = build_processor_chain(
                &options,
                None,
                false,
                None,
                crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
                None,
                None,
            )?;
            let mut backend = MockBackend::with_logits(
                false,
                SampledOutcome::HardError,
                vec![vec![0.0; 8]; options.max_new_tokens],
            );
            let mut state = DecodeLoopState::new(
                0,
                options.seed,
                None,
                crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
            );
            Ok(crate::pipeline::generation::generate_with_decode_core(
                &canonical_runtime(),
                &mut backend,
                &mut state,
                &[],
                crate::pipeline::generation::GenerationRequest {
                    control: None,
                    options: &options,
                    chain: &chain,
                    tokenizer: &tokenizer,
                    max_context: None,
                },
                None,
            )?
            .token_ids)
        };

        let first = generate(42)?;
        assert_eq!(first.len(), 24);
        assert_eq!(first, generate(42)?);
        assert_ne!(first, generate(43)?);
        Ok(())
    }

    #[test]
    fn sampled_fastpath_not_applicable_does_not_latch_off() -> anyhow::Result<()> {
        let canonical = canonical_runtime();
        // `Ok(None)` (e.g. the multi-token prefill step) must fall back to host
        // sampling for that step WITHOUT disabling the device fast path, so the
        // backend keeps being asked on every subsequent step.
        let options = GenerateOptions {
            max_new_tokens: 3,
            greedy: false,
            temperature: 0.8,
            top_k: 2,
            top_p: 0.95,
            min_p: 0.1,
            sampler_order: Some(
                crate::SamplerSequence::new(vec![
                    crate::SamplerStage::Temperature,
                    crate::SamplerStage::TopK,
                    crate::SamplerStage::TopP,
                    crate::SamplerStage::MinP,
                ])
                .unwrap(),
            ),
            seed: Some(17),
            ..Default::default()
        };
        let chain = build_processor_chain(
            &options,
            None,
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )?;
        let tokenizer = tokenizer()?;

        let mut na_backend = MockBackend::with_outcome(true, SampledOutcome::NotApplicable);
        let mut na_state = DecodeLoopState::new(
            0,
            options.seed,
            None,
            crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
        );
        let na = crate::pipeline::generation::generate_with_decode_core(
            &canonical,
            &mut na_backend,
            &mut na_state,
            &[],
            crate::pipeline::generation::GenerationRequest {
                control: None,
                options: &options,
                chain: &chain,
                tokenizer: &tokenizer,
                max_context: None,
            },
            None,
        )?;

        let mut host_backend = MockBackend::new(false);
        let mut host_state = DecodeLoopState::new(
            0,
            options.seed,
            None,
            crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
        );
        let host = crate::pipeline::generation::generate_with_decode_core(
            &canonical,
            &mut host_backend,
            &mut host_state,
            &[],
            crate::pipeline::generation::GenerationRequest {
                control: None,
                options: &options,
                chain: &chain,
                tokenizer: &tokenizer,
                max_context: None,
            },
            None,
        )?;

        // Same tokens as the pure host path (device never selected a token) ...
        assert_eq!(na.token_ids, host.token_ids);
        assert_eq!(na_backend.committed, host_backend.committed);
        // ... but the fast path stayed armed and was retried every step.
        assert_eq!(na_backend.sampled_attempts, host_backend.committed.len());
        assert!(!na_backend.sampled_failed);
        Ok(())
    }

    #[test]
    fn unsupported_sampled_runner_never_runs_device_step() -> anyhow::Result<()> {
        let canonical = canonical_runtime();
        // A backend that cannot sample on the device (`sampled_fastpath_supported`
        // is false) must never have `next_token_sampled` invoked. That method runs
        // a model step which advances KV state; if it were called and then failed,
        // the host fallback would re-run the step and double-advance the KV cache,
        // corrupting the first decode token. Guard that the device step is skipped
        // entirely and the pure host path is taken.
        let options = GenerateOptions {
            max_new_tokens: 3,
            greedy: false,
            temperature: 0.8,
            top_k: 2,
            top_p: 0.95,
            min_p: 0.1,
            seed: Some(17),
            ..Default::default()
        };
        let chain = build_processor_chain(
            &options,
            None,
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )?;
        let tokenizer = tokenizer()?;

        // `HardError` outcome would panic-latch if ever reached; assert it isn't.
        let mut backend = MockBackend::with_outcome(false, SampledOutcome::HardError);
        let mut state = DecodeLoopState::new(
            0,
            options.seed,
            None,
            crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
        );
        let result = crate::pipeline::generation::generate_with_decode_core(
            &canonical,
            &mut backend,
            &mut state,
            &[],
            crate::pipeline::generation::GenerationRequest {
                control: None,
                options: &options,
                chain: &chain,
                tokenizer: &tokenizer,
                max_context: None,
            },
            None,
        )?;

        assert!(!result.token_ids.is_empty());
        assert_eq!(backend.sampled_attempts, 0);
        assert!(!backend.sampled_failed);
        Ok(())
    }

    #[test]
    fn empty_processor_chain_preserves_final_and_streamed_text() -> anyhow::Result<()> {
        let options = GenerateOptions {
            max_new_tokens: 3,
            greedy: true,
            temperature: 0.0,
            stop_on_eos: false,
            ..Default::default()
        };
        let chain = build_processor_chain(
            &options,
            None,
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )?;
        assert!(chain.is_empty());
        let tokenizer = tokenizer()?;

        let canonical = canonical_runtime();
        let mut plain_backend = MockBackend::new(false);
        let mut plain_state = DecodeLoopState::new(
            0,
            options.seed,
            None,
            crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
        );
        let plain = crate::pipeline::generation::generate_with_decode_core(
            &canonical,
            &mut plain_backend,
            &mut plain_state,
            &[],
            crate::pipeline::generation::GenerationRequest {
                control: None,
                options: &options,
                chain: &chain,
                tokenizer: &tokenizer,
                max_context: None,
            },
            None,
        )?;

        let mut streamed_ids = Vec::new();
        let mut callback = |token: GenerateToken| {
            streamed_ids.push(token.token_id);
            assert!(!token.text.is_empty());
            Ok(())
        };
        let canonical = canonical_runtime();
        let mut streamed_backend = MockBackend::new(false);
        let mut streamed_state = DecodeLoopState::new(
            0,
            options.seed,
            None,
            crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
        );
        let streamed = crate::pipeline::generation::generate_with_decode_core(
            &canonical,
            &mut streamed_backend,
            &mut streamed_state,
            &[],
            crate::pipeline::generation::GenerationRequest {
                control: None,
                options: &options,
                chain: &chain,
                tokenizer: &tokenizer,
                max_context: None,
            },
            Some(&mut callback),
        )?;

        assert_eq!(plain.token_ids, streamed.token_ids);
        assert_eq!(plain.text, streamed.text);
        assert_eq!(streamed_ids, streamed.token_ids);
        Ok(())
    }

    fn logits_for_tokens(tokens: &[TokenId]) -> Vec<Vec<f32>> {
        let width = tokens.iter().copied().max().unwrap_or_default() as usize + 1;
        tokens
            .iter()
            .map(|token| {
                let mut logits = vec![f32::NEG_INFINITY; width];
                logits[*token as usize] = 0.0;
                logits
            })
            .collect()
    }

    fn tagged_json_observer(
        policy: crate::ToolCallPolicy,
    ) -> crate::pipeline::ToolCallStagedOutputObserver {
        crate::pipeline::ToolCallStagedOutputObserver::new(
            onnx_genai_metadata::ToolProtocol::from_declaration(
                &onnx_genai_metadata::ToolProtocolDeclaration {
                    identity: "tagged-json".to_string(),
                    version: "v1".to_string(),
                },
            )
            .expect("supported protocol"),
            policy,
            Default::default(),
        )
    }

    #[test]
    fn production_generation_host_waits_for_boundary_and_commits_every_adjacent_call()
    -> anyhow::Result<()> {
        let tokenizer = tool_protocol_tokenizer()?;
        let envelope = r#"<tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>"#;
        let one_call = generated_tokens(&tokenizer, envelope)?;
        let calls = [one_call.as_slice(), one_call.as_slice()].concat();
        assert_eq!(tokenizer.decode(&calls)?, format!("{envelope} {envelope}"));
        let eos = tokenizer
            .inner()
            .token_to_id("<tool-eos>")
            .expect("fixture EOS");
        assert_eq!(eos, 26);
        for budget_limited in [false, true] {
            let mut tokens = calls.clone();
            if !budget_limited {
                tokens.push(eos);
            }
            let options = GenerateOptions {
                // EOS, not an exhausted generation ceiling, ends the positive arm.
                max_new_tokens: tokens.len() + usize::from(!budget_limited),
                greedy: true,
                temperature: 0.0,
                stop_on_eos: true,
                eos_token_id: Some(eos),
                ..Default::default()
            };
            assert!(options.terminates(eos));
            let chain = build_processor_chain(
                &options,
                None,
                false,
                None,
                crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
                None,
                None,
            )?;
            let mut backend = MockBackend::with_logits(
                false,
                SampledOutcome::HardError,
                logits_for_tokens(&tokens),
            );
            let mut state = DecodeLoopState::new(
                0,
                options.seed,
                None,
                crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
            );
            let mut observer = tagged_json_observer(crate::ToolCallPolicy::Auto);
            let mut delivered = Vec::new();
            let mut callback = |token: GenerateToken| {
                delivered.push(token.token_id);
                Ok(())
            };

            let result =
                crate::pipeline::generation::generate_with_decode_core_and_staged_observer(
                    &canonical_runtime(),
                    &mut backend,
                    &mut state,
                    &[],
                    crate::pipeline::generation::GenerationRequest {
                        control: None,
                        options: &options,
                        chain: &chain,
                        tokenizer: &tokenizer,
                        max_context: None,
                    },
                    Some(&mut observer),
                    Some(&mut callback),
                    None,
                )?;

            assert_eq!(
                result.finish_reason,
                if budget_limited {
                    FinishReason::MaxTokens
                } else {
                    FinishReason::ToolCalls
                }
            );
            assert_eq!(result.token_ids, tokens);
            assert_eq!(backend.next_logits, tokens.len());
            assert_eq!(delivered, result.token_ids);
            assert_eq!(result.tool_calls.len(), 2);
            assert_eq!(result.tool_calls[0].name, "weather");
            assert_eq!(result.tool_calls[1].name, "weather");
            assert_eq!(result.tool_calls[0].id, "call_0");
            assert_eq!(result.tool_calls[1].id, "call_1");
            assert_eq!(result.tool_calls[0].arguments, r#"{"city":"Paris"}"#);
        }
        Ok(())
    }

    #[test]
    fn production_generation_host_aborts_policy_failure_without_callback() -> anyhow::Result<()> {
        let tokenizer = tool_protocol_tokenizer()?;
        let tokens = generated_tokens(&tokenizer, "ordinary assistant text")?;
        assert_eq!(tokenizer.decode(&tokens)?, "ordinary assistant text");
        let options = GenerateOptions {
            max_new_tokens: tokens.len(),
            greedy: true,
            temperature: 0.0,
            stop_on_eos: false,
            ..Default::default()
        };
        let chain = build_processor_chain(
            &options,
            None,
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )?;
        let mut backend =
            MockBackend::with_logits(false, SampledOutcome::HardError, logits_for_tokens(&tokens));
        let mut state = DecodeLoopState::new(
            0,
            options.seed,
            None,
            crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
        );
        let mut observer = tagged_json_observer(crate::ToolCallPolicy::Required);
        let mut delivered = Vec::new();
        let mut callback = |token: GenerateToken| {
            delivered.push(token.token_id);
            Ok(())
        };

        let error = crate::pipeline::generation::generate_with_decode_core_and_staged_observer(
            &canonical_runtime(),
            &mut backend,
            &mut state,
            &[],
            crate::pipeline::generation::GenerationRequest {
                control: None,
                options: &options,
                chain: &chain,
                tokenizer: &tokenizer,
                max_context: None,
            },
            Some(&mut observer),
            Some(&mut callback),
            None,
        )
        .expect_err("required no-call output must fail before publication");
        let error = format!("{error:#}");

        assert!(error.contains("at least one was required"), "{error}");
        assert!(delivered.is_empty());
        Ok(())
    }

    #[test]
    fn tool_call_callback_failure_is_post_commit_and_not_replayed() -> anyhow::Result<()> {
        let tokenizer = tool_protocol_tokenizer()?;
        let envelope = r#"<tool_call>{"name":"weather","arguments":{"city":"Paris"}}</tool_call>"#;
        let tokens = generated_tokens(&tokenizer, envelope)?;
        let options = GenerateOptions {
            max_new_tokens: tokens.len(),
            greedy: true,
            temperature: 0.0,
            stop_on_eos: false,
            ..Default::default()
        };
        let chain = build_processor_chain(
            &options,
            None,
            false,
            None,
            crate::ProcessorAllocationScope::standalone(1024 * 1024 * 1024),
            None,
            None,
        )?;
        let mut backend =
            MockBackend::with_logits(false, SampledOutcome::HardError, logits_for_tokens(&tokens));
        let mut state = DecodeLoopState::new(
            0,
            options.seed,
            None,
            crate::ProcessorAllocationScope::standalone(64 * 1024 * 1024),
        );
        let mut observer = tagged_json_observer(crate::ToolCallPolicy::Auto);
        let mut deliveries = 0;
        let mut callback = |_token: GenerateToken| {
            deliveries += 1;
            anyhow::bail!("receiver disconnected")
        };

        let error = crate::pipeline::generation::generate_with_decode_core_and_staged_observer(
            &canonical_runtime(),
            &mut backend,
            &mut state,
            &[],
            crate::pipeline::generation::GenerationRequest {
                control: None,
                options: &options,
                chain: &chain,
                tokenizer: &tokenizer,
                max_context: None,
            },
            Some(&mut observer),
            Some(&mut callback),
            None,
        )
        .expect_err("post-commit delivery failure remains visible");

        assert!(format!("{error:#}").contains("receiver disconnected"));
        assert_eq!(deliveries, 1);
        assert_eq!(backend.committed, tokens);
        assert_eq!(observer.committed_calls().len(), 1);
        Ok(())
    }
}

#[cfg(test)]
mod generation_clock_tests {
    use super::{GenerationClock, SelectionObservation};
    use std::time::{Duration, Instant};
    #[test]
    fn generation_clock_attributes_prepared_prefix_work_to_its_actual_provenance() {
        use super::PreparedPrompt;
        for prefix in [
            PreparedPrompt::Reused { tokens: 3 },
            PreparedPrompt::Evaluated {
                tokens: 3,
                elapsed: Duration::from_millis(40),
            },
        ] {
            let mut clock = GenerationClock::default();
            clock.prepare_prompt(prefix);
            let initial = clock.initial_progress(7, prefix.cached_tokens());
            assert_eq!(initial.total, 7);
            assert_eq!(initial.processed, 3);
            assert_eq!(initial.cache, prefix.cached_tokens());
            assert_eq!(initial.elapsed, prefix.elapsed());
            let start = Instant::now();
            clock.begin_forward_at(start, 7, prefix.cached_tokens());
            clock.finish_forward_at(start + Duration::from_millis(10));
            clock.token_selected_at(
                start + Duration::from_millis(12),
                1,
                SelectionObservation::Immediate,
            );
            let sample = clock.snapshot().unwrap();
            assert_eq!(sample.prompt_tokens, 7 - prefix.cached_tokens());
            assert_eq!(sample.cached_prompt_tokens, prefix.cached_tokens());
            assert_eq!(
                sample.prompt_elapsed,
                prefix.elapsed() + Duration::from_millis(10)
            );
            assert_eq!(sample.generation_elapsed, Duration::from_millis(2));
        }
    }

    #[test]
    fn generation_clock_counts_multi_token_acceptance_and_excludes_observer_gaps() {
        let mut clock = GenerationClock::default();
        let start = Instant::now();
        clock.begin_forward_at(start, 5, 0);
        clock.finish_forward_at(start + Duration::from_millis(10));
        clock.pause_work_at(start + Duration::from_millis(12));
        // Progress notification takes arbitrary wall time before proposing.
        clock.resume_work_at(start + Duration::from_millis(200));
        clock.resume_work_at(start + Duration::from_millis(201));
        clock.token_selected_at(
            start + Duration::from_millis(208),
            1,
            SelectionObservation::Immediate,
        );
        let first = clock.snapshot().unwrap();
        assert_eq!(first.prompt_elapsed, Duration::from_millis(10));
        assert_eq!(first.generation_elapsed, Duration::from_millis(10));
        // Another token accepted by the same verify requires no new forward.
        clock.token_selected_at(
            start + Duration::from_millis(300),
            2,
            SelectionObservation::Immediate,
        );
        let second = clock.snapshot().unwrap();
        assert_eq!(second.generated_tokens, 2);
        assert_eq!(second.generation_elapsed, first.generation_elapsed);
        // Selection of the bonus resumes active work after delivery.
        clock.resume_work_at(start + Duration::from_millis(400));
        clock.token_selected_at(
            start + Duration::from_millis(403),
            3,
            SelectionObservation::Immediate,
        );
        assert_eq!(clock.snapshot().unwrap().generated_tokens, 3);
        assert_eq!(
            clock.snapshot().unwrap().generation_elapsed,
            Duration::from_millis(13)
        );
        assert_eq!(clock.snapshot().unwrap().prompt_tokens, 5);
        assert_eq!(clock.snapshot().unwrap().cached_prompt_tokens, 0);
    }

    #[test]
    fn generation_clock_excludes_delivery_and_scheduler_gaps_from_decode_work() {
        let mut clock = GenerationClock::default();
        assert_eq!(clock.snapshot(), None);
        let start = Instant::now();
        clock.begin_forward_at(start, 7, 4);
        clock.finish_forward_at(start + Duration::from_millis(10));
        clock.token_selected_at(
            start + Duration::from_millis(12),
            1,
            SelectionObservation::Immediate,
        );
        let first = clock.snapshot().unwrap();
        assert_eq!(first.prompt_tokens, 3);
        assert_eq!(first.cached_prompt_tokens, 4);
        assert_eq!(first.generated_tokens, 1);
        assert_eq!(first.prompt_elapsed, Duration::from_millis(10));
        assert_eq!(first.generation_elapsed, Duration::from_millis(2));
        // Clone exactly as the prioritized drive suspends/restores its clock.
        let mut resumed = clock.clone();
        resumed.begin_forward_at(start + Duration::from_millis(100), 7, 4);
        resumed.finish_forward_at(start + Duration::from_millis(103));
        resumed.token_selected_at(
            start + Duration::from_millis(105),
            2,
            SelectionObservation::Immediate,
        );
        let second = resumed.snapshot().unwrap();
        assert_eq!(second.prompt_elapsed, first.prompt_elapsed);
        assert_eq!(second.generation_elapsed, Duration::from_millis(7));
        assert_eq!(second.generated_tokens, 2);
        assert_eq!(
            clock.snapshot(),
            Some(first),
            "an earlier published snapshot is immutable"
        );
    }
}
