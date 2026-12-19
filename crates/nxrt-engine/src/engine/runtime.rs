//! Runtime session, generation, and prefix-connector APIs.

use super::*;

#[cfg(feature = "native-backend")]
#[derive(Clone, Copy)]
enum NativePipelineCache {
    Ordinary,
    MediaHost,
    StatelessMediaHost,
    MediaDevice(SessionId),
}

#[cfg(feature = "native-backend")]
struct NativePipelineInvocation<'a> {
    request: PipelineGenerateRequest,
    cache: NativePipelineCache,
    windowed: Option<(
        usize,
        crate::multimodal::windowed_image::WindowedTurnFeatures<'a>,
    )>,
}

#[cfg(feature = "native-backend")]
impl NativePipelineCache {
    fn is_media(self) -> bool {
        !matches!(self, Self::Ordinary)
    }

    fn invocation_owner(self) -> Option<SessionId> {
        match self {
            Self::MediaDevice(owner) => Some(owner),
            _ => None,
        }
    }
}
#[cfg(feature = "native-backend")]
use crate::PipelineGenerateRequest;

use super::session_state::{CheckedPosition, SessionLen, SessionStore};

struct OrtPrefixTensor {
    name: String,
    shape: Vec<i64>,
    dtype: DataType,
    bytes: Vec<u8>,
}

struct OrtPrefixSnapshot {
    length: usize,
    tensors: Vec<OrtPrefixTensor>,
    _lease: nxrt_memory_governor::MemoryLease,
}

fn generate_uses_scheduler(_backend: EngineDecodeBackend) -> bool {
    true
}

/// Inspect owned cache payloads, never merely a remembered token history.
fn retained_prefix_cache_tokens(cache: &mut PrefixCache, tokens: &[TokenId]) -> usize {
    let snapshot = cache
        .lookup_snapshot::<OrtPrefixSnapshot>(tokens)
        .map_or(0, |(length, _)| length);
    let (paged, _) = cache.lookup(tokens);
    snapshot.max(paged)
}

impl SessionLen for Engine {
    fn logical_len(&self, id: SessionId) -> Option<usize> {
        if !self.holds_decode_core() {
            return hosted_logical_len(self, id);
        }
        #[cfg(feature = "native-backend")]
        if self.decode_backend == EngineDecodeBackend::Native {
            return native_logical_len(self, id);
        }
        ort_logical_len(self, id)
    }
}

pub(super) fn hosted_logical_len(engine: &Engine, id: SessionId) -> Option<usize> {
    let counted_tokens = *engine.workflow_sessions.get(&id)?;
    Some(
        engine
            .workflow
            .session_conversation_len(&id.to_string())
            .unwrap_or(counted_tokens),
    )
}

fn ort_logical_len(engine: &Engine, id: SessionId) -> Option<usize> {
    engine.sessions.get(&id).map(|state| state.tokens.len())
}

#[cfg(feature = "native-backend")]
fn native_logical_len(engine: &Engine, id: SessionId) -> Option<usize> {
    engine
        .native_sessions
        .get(&id)
        .map(|state| state.tokens.len())
}

mod output_policy;
mod session_stores;
#[cfg(all(feature = "native-backend", feature = "test-output-staging"))]
use output_policy::TEST_NATIVE_OUTPUT_STAGE_LIMIT;
use output_policy::preserve_tool_protocol_markers;
#[cfg(all(test, feature = "native-backend"))]
pub(crate) use output_policy::with_native_owner_admission_hook;
#[cfg(feature = "native-backend")]
pub(crate) use output_policy::{CommitOnlyTokenStager, native_output_stage_limit};
pub(crate) use output_policy::{EndTokenPolicy, apply_eos_policy};
#[cfg(all(test, feature = "native-backend"))]
use output_policy::{TEST_NATIVE_OWNER_ADMISSION, with_native_output_stage_limit_for_test};
use session_stores::HostedSessions;
pub(super) use session_stores::OrtSessions;
#[cfg(all(test, feature = "native-backend"))]
use session_stores::apply_native_rewind;
#[cfg(feature = "native-backend")]
pub(crate) use session_stores::poison_native_generation;
#[cfg(feature = "native-backend")]
use session_stores::{NativeSessions, healthy_native_identity};

pub(crate) use super::turn_lifecycle::DecoderTurnParticipant;
#[cfg(test)]
use super::turn_lifecycle::restore_full_prompt_pages;
#[cfg(feature = "native-backend")]
pub(crate) use super::turn_lifecycle::{
    NativeBufferedExecution, NativeCommittedTurn, NativeDecoderTurnParticipant,
    NativePreparedSessionPrompt, NativeSessionTarget, NativeTurnBaseline,
    NativeTurnOutputAuthority, NativeTurnPreparation, native_semantic_prefix_key,
    native_state_boundary,
};

fn generation_budget_cap(cap: ScheduledBudgetCap) -> GenerationBudgetCap {
    GenerationBudgetCap {
        requested_max_new_tokens: cap.requested_max_tokens,
        admitted_max_new_tokens: cap.admitted_max_tokens,
        requested_bytes: cap.requested_bytes,
        admitted_bytes: cap.admitted_bytes,
        available_bytes: cap.available_bytes,
    }
}

#[cfg(feature = "native-backend")]
fn native_workspace_query_rows(
    prompt_rows: usize,
    plan: Option<&NativeSpeculationPlan>,
    effective_max_new_tokens: usize,
    max_context: Option<usize>,
) -> usize {
    let remaining_context = max_context
        .map(|limit| limit.saturating_sub(prompt_rows))
        .unwrap_or(effective_max_new_tokens);
    let verify_rows = plan.map_or(0, |plan| {
        crate::native_speculative::verification_width(
            plan.width,
            effective_max_new_tokens,
            remaining_context,
        )
    });
    prompt_rows.max(verify_rows)
}

impl Engine {
    fn admit_generate_request_with_scheduler(
        &mut self,
        session_id: SessionId,
        prompt_tokens: usize,
        max_new_tokens: usize,
        priority: Priority,
    ) -> anyhow::Result<ScheduledRequest> {
        let request_id = self.scheduler.enqueue_generate_request(
            session_id,
            prompt_tokens,
            max_new_tokens,
            priority,
        );
        let scheduled = match self.scheduler.drive_next_fcfs_result() {
            Ok(Some(scheduled)) => scheduled,
            Ok(None) => {
                self.scheduler.cancel_request(request_id);
                anyhow::bail!(
                    "scheduler had no waiting request after enqueueing request {request_id} for session {session_id}"
                );
            }
            Err(error) => {
                self.scheduler.cancel_request(request_id);
                return Err(error.into());
            }
        };
        if scheduled.request_id != request_id || scheduled.seq_id != session_id {
            self.scheduler.cancel_request(scheduled.request_id);
            if scheduled.request_id != request_id {
                self.scheduler.cancel_request(request_id);
            }
            anyhow::bail!(
                "scheduler admitted request {} for session {}, expected request {} for session {}",
                scheduled.request_id,
                scheduled.seq_id,
                request_id,
                session_id
            );
        }
        Ok(scheduled)
    }

    /// Every token id this model ends generation on.
    ///
    /// Numeric package defaults have one authority:
    /// `package.tokenizer.special_tokens`. Tokenizer assets supply spellings
    /// and chat templates, never an additional numeric stop set.
    pub(crate) fn default_end_token_policy(&self) -> anyhow::Result<EndTokenPolicy> {
        let tokens = self
            .metadata
            .package
            .as_ref()
            .and_then(|package| package.tokenizer.as_ref())
            .and_then(|tokenizer| tokenizer.special_tokens.as_ref());
        EndTokenPolicy::new(
            tokens
                .map(|tokens| tokens.eos_token_id.clone())
                .unwrap_or_default(),
            tokens.and_then(|tokens| tokens.eot_token_id),
        )
    }

    /// Apply the model's stop condition to a request.
    ///
    /// Every effective EOS id becomes a stop sequence, not just the first. A
    /// model with two end tokens is stopped by either, which a single
    /// `eos_token_id` field cannot express — and silently dropping the rest
    /// means generation runs past its end and emits control tokens as text.
    ///
    /// A caller's explicit EOS set is a request override. When absent, the
    /// package defaults come from
    /// `package.tokenizer.special_tokens.eos_token_id`.
    pub(super) fn apply_eos_defaults(&self, options: &mut GenerateOptions) -> anyhow::Result<()> {
        apply_eos_policy(options, &self.default_end_token_policy()?)
    }

    /// Effective context limit for a request, combining model metadata,
    /// per-request override, and decode-path capacity.
    /// The package's tokenizer, or an error naming why text decode is
    /// unavailable.
    ///
    /// A workflow package may ship no tokenizer at all (an image-generation
    /// pipeline, for instance). Making that an explicit error here keeps the
    /// absence a diagnosable load-time fact rather than a panic deep in the
    /// decode loop.
    pub(crate) fn require_tokenizer(&self) -> anyhow::Result<&Tokenizer> {
        self.tokenizer
            .as_deref()
            .context("this package declares no tokenizer, so it cannot tokenize or decode text")
    }

    pub(crate) fn resolve_tool_call_protocol(
        &self,
        policy: &ToolCallPolicy,
    ) -> anyhow::Result<Option<nxrt_metadata::ToolProtocol>> {
        if !policy.observes_output() {
            return Ok(None);
        }
        if let ToolCallPolicy::Specific { function } = policy.requirement() {
            anyhow::ensure!(
                !function.is_empty(),
                "specific tool-call policy requires a non-empty function name"
            );
        }
        let declaration = self
            .metadata
            .package
            .as_ref()
            .and_then(|package| package.tool_protocol.as_ref())
            .context(
                "tool-call generation was requested, but package.tool_protocol is absent; declare \
                 one exact supported identity/version pair or disable tool-call observation",
            )?;
        let protocol = nxrt_metadata::ToolProtocol::from_declaration(declaration)
            .map_err(anyhow::Error::new)?;
        Ok(Some(protocol))
    }

    pub(crate) fn tool_call_observer(
        &self,
        policy: &ToolCallPolicy,
        options: &GenerateOptions,
        execution: Option<&Arc<crate::text_execution::PreparedTextExecution>>,
    ) -> anyhow::Result<Option<crate::pipeline::ToolCallStagedOutputObserver>> {
        let Some(protocol) = self.resolve_tool_call_protocol(policy)? else {
            return Ok(None);
        };
        let observer = crate::pipeline::ToolCallStagedOutputObserver::new(
            protocol,
            policy.clone(),
            options.effective_preserved_tokens(),
        )
        .bind_parameter_catalog(execution)?;
        Ok(Some(match options.response_projection.as_ref() {
            Some(projection) => {
                observer.with_projection(projection.clone(), self.tokenizer.as_deref()).map_err(|source| crate::logits::ConstraintPrefixError {
                    source: anyhow::Error::new(source).context("validate declared assistant tool prefix before generation; repair continue_final_message content or the model chat_template"),
                })?
            }
            None => observer,
        }))
    }

    pub(crate) fn reserve_literal_decoder_workspace(
        &self,
        tokenizer: &Tokenizer,
        options: &GenerateOptions,
    ) -> anyhow::Result<Option<crate::ProcessorExternalAdmission>> {
        crate::byte_stream::reserve_workspace(
            tokenizer,
            options,
            &self.processor_allocation_scope()?,
        )
    }
    fn build_governed_processor_chain(
        &self,
        options: &mut GenerateOptions,
        custom_sampler: bool,
        demand: crate::text_execution::TextExecutionDemand,
        policy: &ToolCallPolicy,
    ) -> anyhow::Result<crate::ProcessorChain> {
        let tokenizer = self.require_tokenizer()?;
        if let Some(protocol) = self.resolve_tool_call_protocol(policy)? {
            preserve_tool_protocol_markers(tokenizer, protocol, &mut options.preserved_tokens)?;
        }
        let issued_scope = self.processor_allocation_scope()?;
        let demand = if policy.observes_output()
            || matches!(
                options.constraint,
                Some(crate::GenerateConstraint::LarkCatalog { .. })
            ) {
            crate::text_execution::TextExecutionDemand::Required
        } else {
            demand
        };
        let text_execution = options
            .prepare_text_execution(Some(tokenizer), &issued_scope, demand)
            .map_err(crate::ProcessorConfigurationError::classify)?;
        if let Some(execution) = &text_execution {
            execution
                .prepare_tool_catalog(options, policy)
                .map_err(crate::ProcessorConfigurationError::classify)?;
        }
        let scope = match &options.response_projection {
            Some(projection) => projection.prepared().context("actual Engine request response matcher was not issued before decoder preparation")?.scope().clone(),
            None => issued_scope,
        };
        let preparation = crate::publication_decoder::PreparedPublicationDecoder::prepare(
            tokenizer,
            options,
            &scope,
            text_execution.clone(),
        )
        .map_err(crate::ProcessorConfigurationError::classify)?;
        let mut chain = build_processor_chain(
            options,
            Some(tokenizer),
            custom_sampler,
            preparation.clone(),
            scope,
            Some(
                crate::pipeline::token_policy::SelectionVocabulary::for_workflow(
                    self.workflow_runtime().workflow_spec(),
                    tokenizer,
                    self.metadata
                        .model
                        .as_ref()
                        .and_then(|model| model.vocab_size)
                        .map(usize::try_from)
                        .transpose()
                        .context("declared model output vocabulary is not addressable")?,
                )?,
            ),
            text_execution.clone(),
        )
        .map_err(crate::ProcessorConfigurationError::classify)?;
        chain.bind_publication_preparation(preparation)?;
        chain.bind_text_execution(text_execution)?;
        Ok(chain)
    }

    pub(crate) fn admit_stateful_ngram_request(
        &self,
        options: &GenerateOptions,
    ) -> anyhow::Result<()> {
        admit_stateful_ngram_backend(
            options
                .speculative_mode
                .as_ref()
                .unwrap_or(&self.speculative_mode),
            self.decode_backend == EngineDecodeBackend::Native && self.holds_decode_core(),
        )
    }

    #[cfg(feature = "native-backend")]
    fn prepare_native_ngram_execution(
        &self,
        kind: NativeSpeculationKind,
        width: usize,
        identity: crate::native_decode::NativeLogicalStateIdentity,
        prompt: &[TokenId],
        scope: crate::ProcessorAllocationScope,
    ) -> anyhow::Result<crate::native_speculative::NativeSpeculativeExecution> {
        let native = self.native_session.as_ref().context(
            "n-gram setup lost its admitted Native decoder; retain the physical participant until response completion")?;
        let state = self.native_sessions.get(&identity.session_id).context(
            "n-gram setup lost its admitted logical session; retain its history owner until response completion")?;
        let prior = state
            .ngram_checkpoint
            .as_ref()
            .and_then(|checkpoint| checkpoint.matching_checkpoint(identity, native));
        let history = self.admit_native_token_history(scope.clone(), prompt, &[])?;
        match kind {
            NativeSpeculationKind::NgramMap(config) => {
                let max_keys = self
                    .max_context_for_request(&GenerateOptions::default())
                    .unwrap_or(usize::MAX)
                    .max(1);
                crate::native_speculative::NativeSpeculativeExecution::ngram_map(
                    config, width, scope, max_keys, history, prior,
                )
            }
            NativeSpeculationKind::NgramMod(config) => {
                crate::native_speculative::NativeSpeculativeExecution::ngram_mod(
                    config, width, scope, history, prior,
                )
            }
            _ => anyhow::bail!(
                "Native stateful n-gram setup received a different proposer family; resolve the matching speculation plan before preparing its table"
            ),
        }
    }

    pub fn effective_max_context(&self, options: &GenerateOptions) -> Option<usize> {
        self.max_context_for_request(options)
    }

    /// One explicit global generation ceiling, checked against actual resolved
    /// prompt positions before any prefill/forward or mutable turn admission.
    pub(super) fn apply_generation_context_limit(
        &self,
        prompt_positions: usize,
        options: &mut GenerateOptions,
    ) -> anyhow::Result<()> {
        if self.context_limit.is_none() {
            return Ok(());
        }
        let maximum = self
            .max_context_for_request(options)
            .context("configured Engine context ceiling has no effective bound")?;
        if prompt_positions >= maximum {
            return Err(crate::ContextLimitError::ExceededPrompt {
                maximum,
                prompt_tokens: prompt_positions,
            }
            .into());
        }
        // No output beyond this actual context can be reached. Bound the
        // owned request once before scheduler, processors and workflow planning;
        // do not reserve the caller's unreachable token allowance.
        options.max_context = Some(maximum);
        options.max_new_tokens = options.max_new_tokens.min(maximum - prompt_positions);
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    fn generate_native_cold_with_callback(
        &mut self,
        mut request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        control: Option<&crate::pipeline::GenerationControl>,
        admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        let bindings = self.prepare_native_adapter_bindings(&mut request.options)?;
        self.with_native_parameter_bindings(bindings, |engine| {
            engine.generate_native_cold_with_callback_with_bound_adapters(
                request,
                tool_call_policy,
                control,
                admission_callback,
                callback,
                None,
            )
        })
    }

    #[cfg(feature = "native-backend")]
    /// Run one stateless text or still-image request on an explicitly prepared
    /// Native CPU windowed-image Engine. Use the decoder's original delimiter
    /// tokens for image requests. Coordinates and continuation are derived
    /// internally; applications cannot bind or override worker inputs.
    pub fn generate_windowed_cpu(
        &mut self,
        request: GenerateRequest,
        image: Option<crate::multimodal::windowed_image::WindowedImageInput<'_>>,
        control: Option<crate::GenerationControl>,
    ) -> anyhow::Result<GenerateResult> {
        let worker = self
            ._prepared_model
            .as_ref()
            .and_then(|prepared| prepared.windowed_image_worker())
            .filter(|worker| worker.kv_tier() == nxrt_memory_api::Tier::Host)
            .context("windowed CPU generation requires a decoder prepared with windowed_image_max_peak_kv_bytes and its original mmproj")?;
        let image = image.map(|input| worker.plan_image(input)).transpose()?;
        let cache = if image.is_some() {
            NativePipelineCache::MediaHost
        } else {
            NativePipelineCache::Ordinary
        };
        self.generate_windowed_cpu_inner(request, image, cache, control, None, None)
    }

    /// Execute a model-bound chat image without reparsing its encoded header
    /// or accepting a replacement prompt or raw workflow inputs. Output
    /// callbacks fire only after the Native owner commits and the non-reusable
    /// image state is retired. A pre-commit failure preserves the previous owner.
    #[cfg(feature = "native-backend")]
    pub fn generate_prepared_windowed_cpu(
        &mut self,
        image: crate::multimodal::windowed_image::PreparedWindowedChatImage,
        options: GenerateOptions,
        control: Option<crate::GenerationControl>,
        admission: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.worker_for_prepared_windowed_image(&image)?;
        self.generate_windowed_cpu_inner(
            GenerateRequest {
                prompt: GeneratePrompt::TokenIds(image.tokens),
                options,
            },
            Some(image.input),
            NativePipelineCache::StatelessMediaHost,
            control,
            admission,
            callback,
        )
    }

    /// Execute a model-bound image on a dedicated strict eager Native CUDA
    /// decoder. The CPU produces embeddings and positions for the existing
    /// eager input bridge; the Device allocator governs KV. No reusable state
    /// from this request survives success or abort.
    #[cfg(feature = "native-cuda")]
    pub fn generate_prepared_windowed_cuda(
        &mut self,
        image: crate::multimodal::windowed_image::PreparedWindowedChatImage,
        mut options: GenerateOptions,
        control: Option<crate::GenerationControl>,
    ) -> anyhow::Result<GenerateResult> {
        self.workflow.require_execution_admitted()?;
        let worker = self.worker_for_prepared_windowed_image(&image)?;
        anyhow::ensure!(
            worker.kv_tier() == nxrt_memory_api::Tier::Device,
            "disposable windowed CUDA image generation requires windowed_cuda_image_max_peak_kv_bytes on the admitted CUDA decoder"
        );
        options.validate()?;
        self.validate_adapter_request(&options)?;
        anyhow::ensure!(
            matches!(options.speculative_mode, None | Some(SpeculativeMode::None))
                && options.num_speculative_tokens.is_none(),
            "disposable windowed CUDA image generation does not support speculation; disable speculative_mode and omit num_speculative_tokens"
        );
        let native = self
            .native_session
            .as_ref()
            .context("missing governed windowed CUDA decoder")?;
        anyhow::ensure!(
            self.native_sessions.is_empty()
                && self.native_default_session.is_none()
                && self.native_active_session.is_none()
                && native.current_len() == 0,
            "disposable windowed CUDA image generation cannot replace an existing decoder owner; close named sessions or use a dedicated empty Engine"
        );
        let hard_max = native.cuda_hard_kv_len().context(
            "governed windowed CUDA decoder has no loaded physical KV limit; reload the model on Native CUDA",
        )?;
        let maximum = options
            .max_context
            .map_or(hard_max, |requested| requested.min(hard_max));
        if image.prompt_rows() >= maximum {
            return Err(crate::ContextLimitError::ExceededPrompt {
                maximum,
                prompt_tokens: image.prompt_rows(),
            }
            .into());
        }
        // The worker clamps output to the remaining context, then the
        // existing scheduler admits it once before projection.
        options.max_context = Some(maximum);
        let bound = worker.plan(image.tokens, options, Some(image.input), 0, control)?;
        let owner = self.create_native_session_state()?;
        let result = self.generate_bound_windowed_image(
            bound,
            NativePipelineCache::MediaDevice(owner),
            None,
            None,
        );
        let retirement = self.close_session(owner).context(
            "retire disposable windowed CUDA image owner; reload the Engine if retirement fails",
        );
        match (result, retirement) {
            (result, Ok(())) => result,
            (Ok(_), Err(error)) => Err(error),
            (Err(error), Err(retirement)) => Err(error.context(format!("{retirement:#}"))),
        }
    }

    #[cfg(feature = "native-backend")]
    fn worker_for_prepared_windowed_image(
        &self,
        image: &crate::multimodal::windowed_image::PreparedWindowedChatImage,
    ) -> anyhow::Result<&crate::multimodal::windowed_image::WindowedImageWorker> {
        self._prepared_model
            .as_ref()
            .filter(|model| Arc::ptr_eq(model, &image.model))
            .and_then(|model| model.windowed_image_worker())
            .context("prepared windowed chat image belongs to a different loaded model; prepare the image with this worker's model")
    }

    #[cfg(feature = "native-backend")]
    fn generate_windowed_cpu_inner(
        &mut self,
        request: GenerateRequest,
        image: Option<(usize, nxrt_preprocess::image::PlannedEncodedImage<'_>)>,
        cache: NativePipelineCache,
        control: Option<crate::GenerationControl>,
        admission: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.workflow.require_execution_admitted()?;
        let worker = self
            ._prepared_model
            .as_ref()
            .and_then(|prepared| prepared.windowed_image_worker())
            .filter(|worker| worker.kv_tier() == nxrt_memory_api::Tier::Host)
            .context("windowed CPU generation requires a decoder prepared with windowed_image_max_peak_kv_bytes and its original mmproj")?;
        request.options.validate()?;
        self.validate_adapter_request(&request.options)?;
        reject_native_request_speculation(&request.options)?;
        anyhow::ensure!(
            image.is_none() || matches!(&request.prompt, GeneratePrompt::TokenIds(_)),
            "windowed CPU image insertion requires pretokenized text and its actual vision delimiters"
        );
        let tokens = self.tokenize_prompt(&request.prompt)?;
        let inventory = self.require_tokenizer()?.token_id_inventory();
        anyhow::ensure!(
            tokens.iter().all(|&id| inventory.contains(id)),
            "windowed CPU prompt contains an ID absent from the actual tokenizer; use the admitted tokenizer without virtual media sentinels"
        );
        anyhow::ensure!(
            self.native_active_session.is_none()
                || self.native_active_session == self.native_default_session,
            "windowed CPU worker cannot replace an active named session; use a separate stateless worker"
        );
        let native = self
            .native_session
            .as_mut()
            .context("windowed CPU worker lost its Native decoder")?;
        anyhow::ensure!(
            native.supports_past_snapshots(),
            "windowed CPU worker requires restorable Host-owned Native state"
        );
        let retained = native.past_snapshot_bytes()?;
        let bound = worker.plan(tokens, request.options, image, retained, control)?;
        self.generate_bound_windowed_image(bound, cache, admission, callback)
    }

    #[cfg(feature = "native-backend")]
    fn generate_bound_windowed_image(
        &mut self,
        bound: crate::multimodal::windowed_image::BoundWindowedTurn<'_>,
        cache: NativePipelineCache,
        admission: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        let (mut request, prompt_rows, features) = bound.into_parts();
        let control = request.generation_control.take();
        let generation = GenerateRequest {
            prompt: request.request.prompt.clone(),
            options: request.request.options.clone(),
        };
        self.generate_native_cold_with_callback_with_bound_adapters(
            generation,
            ToolCallPolicy::Disabled,
            control.as_ref(),
            admission,
            callback,
            Some(NativePipelineInvocation {
                request,
                cache,
                windowed: Some((prompt_rows, features)),
            }),
        )
    }

    #[cfg(feature = "native-backend")]
    pub(super) fn generate_native_pipeline_with_callbacks(
        &mut self,
        mut request: PipelineGenerateRequest,
        admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        let bindings = self.prepare_native_adapter_bindings(&mut request.request.options)?;
        // The outer Native participant owns the one cancellation/commit race.
        // Inner workflow nodes observe it through GenerationNodeHost only.
        let control = request.generation_control.take();
        let policy = request.tool_call_policy.clone();
        let generation = GenerateRequest {
            prompt: request.request.prompt.clone(),
            options: request.request.options.clone(),
        };
        self.with_native_parameter_bindings(bindings, |engine| {
            let media = engine
                ._prepared_model
                .as_ref()
                .and_then(|model| model.image_input_contract())
                .is_some_and(|contract| request.inputs.contains_key(contract.encoded_input));
            let cache = if !media {
                NativePipelineCache::Ordinary
            } else if engine
                .native_session
                .as_ref()
                .is_some_and(|native| native.supports_past_snapshots())
            {
                // Host can roll back the old physical media boundary, even
                // though its lexical tokens cannot prove a reusable prefix.
                NativePipelineCache::MediaHost
            } else {
                anyhow::ensure!(
                    !engine.native_active_session.is_some_and(|id| {
                        engine.native_default_session != Some(id)
                            && engine.native_session.as_ref().is_some_and(|native| {
                                native.current_len() != 0 && !native.supports_past_snapshots()
                            })
                    }),
                    "paired media generation cannot replace the active named Native device state; close the conversation or use a separate worker for stateless media"
                );
                NativePipelineCache::MediaDevice(engine.create_native_session_state()?)
            };
            let result = engine.generate_native_cold_with_callback_with_bound_adapters(
                generation,
                policy,
                control.as_ref(),
                admission_callback,
                callback,
                Some(NativePipelineInvocation {
                    request,
                    cache,
                    windowed: None,
                }),
            );
            if let Some(id) = cache.invocation_owner() {
                engine.native_sessions.remove(&id);
                if engine.native_active_session == Some(id) {
                    engine.native_active_session = None;
                }
            }
            result
        })
    }

    #[cfg(feature = "native-backend")]
    fn generate_native_cold_with_callback_with_bound_adapters(
        &mut self,
        mut request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        control: Option<&crate::pipeline::GenerationControl>,
        mut admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
        pipeline: Option<NativePipelineInvocation<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        let (mut pipeline_request, cache, windowed) = pipeline
            .map_or((None, NativePipelineCache::Ordinary, None), |pipeline| {
                (Some(pipeline.request), pipeline.cache, pipeline.windowed)
            });
        let invocation_owner = cache.invocation_owner();
        if windowed.is_none() {
            self.workflow.discard_committed_output_publications();
        }
        self.resolve_native_speculation_options(&mut request.options);
        reject_native_request_speculation(&request.options)?;
        request.options.validate()?;
        let mut options = request.options;
        if matches!(options.speculative_mode, Some(SpeculativeMode::Mtp(_)))
            && !options.selects_greedily()
        {
            self.metadata
                .speculative
                .as_ref()
                .context("native MTP mode was selected without a canonical speculative contract")?
                .admit_sampling()
                .map_err(anyhow::Error::msg)?;
        }
        self.apply_eos_defaults(&mut options)?;
        let prompt_tokens = self.tokenize_prompt(&request.prompt)?;
        if prompt_tokens.is_empty() && pipeline_request.is_none() {
            anyhow::bail!("prompt must contain at least one token");
        }
        let prompt_positions = match windowed.as_ref().map(|(rows, _)| *rows) {
            Some(rows) => rows,
            None => {
                let image_positions =
                    match (self._prepared_model.as_ref(), pipeline_request.as_ref()) {
                        (Some(model), Some(request)) => model.image_feature_positions(request)?,
                        _ => 0,
                    };
                prompt_tokens
                    .len()
                    .checked_add(image_positions)
                    .context("expanded Native prompt positions overflow")?
            }
        };
        if windowed.is_none() {
            options.max_context = self.max_context_for_request(&options);
            self.apply_generation_context_limit(prompt_positions, &mut options)?;
        }
        let chain = self
            .build_governed_processor_chain(
                &mut options,
                false,
                crate::text_execution::TextExecutionDemand::IfProjected,
                &tool_call_policy,
            )?
            .with_channel_delivery(crate::text_publication::ChannelDelivery::CommitOnly);
        let mut tool_observer =
            self.tool_call_observer(&tool_call_policy, &options, chain.text_execution())?;
        // Speculation is an optimization. Until its accepted-token callback can
        // carry a normal host stop, tool-aware requests use the ordinary
        // declared loop rather than losing transactional observation.
        let speculation_plan = tool_observer
            .is_none()
            .then(|| native_speculation_plan(&options, &chain))
            .flatten()
            .filter(|_| {
                options.selects_greedily()
                    || self.native_session.as_mut().is_some_and(|native| {
                        native.has_verify_trajectories()
                            && native.batch_verification_is_admitted().unwrap_or(false)
                    })
            });
        anyhow::ensure!(
            pipeline_request.is_none() || speculation_plan.is_none(),
            "workflow producer inputs require ordinary per-step Native decode; disable speculative token blocks for this request"
        );
        // Cold describes input reuse, not retirement of newly evaluated state.
        let retained = match invocation_owner {
            Some(owner) => owner,
            None => self.default_native_session()?,
        };
        let next_version = self.next_native_commit_version(retained)?;
        let scheduler_session_id = retained;
        // Admit isolated proposer storage before reset/workspace preparation.
        // A quota rejection must leave the prior successful physical cache intact.
        let identity = self.ensure_native_session_dispatchable(retained)?;
        let prepared_speculation = match speculation_plan
            .as_ref()
            .map(|plan| (plan.kind, plan.width))
        {
            Some((
                kind @ (NativeSpeculationKind::NgramMap(_) | NativeSpeculationKind::NgramMod(_)),
                width,
            )) => Some(self.prepare_native_ngram_execution(
                kind,
                width,
                identity,
                &prompt_tokens,
                chain.allocation_scope().clone(),
            )?),
            Some((NativeSpeculationKind::GgufMtp, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .mtp()
                    .context("GGUF MTP request has no loaded MTP sidecar in proposer pool; attach one with --mtp-model or POST /v1/speculative")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::gguf_mtp(runner, width))
            }
            Some((NativeSpeculationKind::DFlash2, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .dflash2()
                    .context("DFlash2 request has no loaded DFlash2 sidecar in proposer pool; attach one with --dflash-model or POST /v1/speculative")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::dflash2(runner, width))
            }
            Some((NativeSpeculationKind::Dmtp, width)) => {
                let pool = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?;
                let mtp = pool.mtp().context("DMTP request missing loaded MTP sidecar in proposer pool")?;
                let df = pool.dflash2().context("DMTP request missing loaded DFlash2 sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::dmtp(mtp, df, width))
            }
            Some((NativeSpeculationKind::GgufEagle3, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .eagle3()
                    .context("EAGLE-3 request has no loaded EAGLE-3 sidecar in proposer pool; attach one with --eagle3-model or POST /v1/speculative")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::gguf_eagle3(runner, width))
            }
            Some((NativeSpeculationKind::Eagle,width))=>Some(crate::native_speculative::NativeSpeculativeExecution::eagle(self.native_proposer.as_ref().and_then(NativeProposerModel::as_eagle).context("Native EAGLE request has no independently loaded actual head; configure its EAGLE graph and hidden ports before requesting speculation")?.clone(),width)),
            Some((NativeSpeculationKind::Draft, width)) => Some(crate::native_speculative::NativeSpeculativeExecution::draft(
                self.native_proposer.as_ref().and_then(NativeProposerModel::as_draft).context("Native Draft request has no independently loaded draft_model; configure its decoder package before requesting Draft speculation")?.clone(), width,
            )),
            _ => None,
        };
        let scheduled = self.admit_generate_request_with_scheduler(
            scheduler_session_id,
            prompt_positions,
            options.max_new_tokens,
            Priority::Normal,
        )?;
        let budget_cap = scheduled.budget_cap.map(generation_budget_cap);
        options.max_new_tokens = scheduled.max_tokens;
        let mut staged_output =
            CommitOnlyTokenStager::new(native_output_stage_limit(options.max_new_tokens));
        let admitted_turn = if pipeline_request.is_some() {
            // Media rows are physical positions, not tokenizer IDs. Preserve the
            // actual old physical boundary rather than attempting token-prefix undo.
            NativeDecoderTurnParticipant::admit_reset(
                self,
                NativeSessionTarget::CachedRequest(scheduler_session_id),
                &prompt_tokens,
            )
        } else {
            NativeDecoderTurnParticipant::admit(
                self,
                NativeSessionTarget::CachedRequest(scheduler_session_id),
                &prompt_tokens,
            )
        };
        let turn = match admitted_turn {
            Ok(turn) => turn,
            Err(error) => {
                self.scheduler.complete(scheduler_session_id);
                return Err(error);
            }
        };

        if let Some((_, planned)) = windowed {
            // Both the scheduler slot and the original owner's undo are held.
            // The projector uses its own session and cannot mutate the decoder.
            let project = (|| {
                if planned.has_image()
                    && let Some(control) = control
                {
                    control.check(crate::GenerationBoundary::BeforeImageProjection)?;
                }
                let request = pipeline_request
                    .as_mut()
                    .context("windowed worker lost its bound workflow request")?;
                let worker = self
                    ._prepared_model
                    .as_ref()
                    .and_then(|prepared| prepared.import())
                    .and_then(|imported| imported.windowed_image.as_ref())
                    .context("windowed CPU worker lost its prepared projector")?;
                let features = worker.project(planned, || {
                    let resources = self
                        .governor
                        .managed_cpu_memory_resources(Default::default())?;
                    Ok(Arc::new(
                        nxrt_ep_cpu::CpuExecutionProvider::initialized_with_resources(resources)?,
                    ))
                })?;
                request.inputs.insert("image.features".into(), features);
                Ok::<_, anyhow::Error>(())
            })();
            if let Err(error) = project {
                self.scheduler.complete(scheduler_session_id);
                return match turn.abort_before_execution() {
                    Ok(()) => Err(error),
                    Err(abort) => Err(error.context(format!(
                        "discard the unstarted windowed CPU turn: {abort:#}"
                    ))),
                };
            }
            self.workflow.discard_committed_output_publications();
        }

        let begin_generation = (|| {
            self.prepare_native_semantic_owner(
                NativeSessionTarget::CachedRequest(scheduler_session_id),
                identity,
            )?;
            self.native_active_session = None;
            let native = self
                .native_session
                .as_mut()
                .context("native decoder session is unavailable")?;
            // Workspace input validation reads the active conditioning frame.
            // Establish it only after admission captured the prior turn state.
            native
                .prepare_request_conditioning()
                .and_then(|()| native.reset())
                .and_then(|()| native.bind_logical_state(turn.identity))
        })();
        if let Err(error) = begin_generation {
            self.scheduler.complete(scheduler_session_id);
            return match turn.abort(self, crate::pipeline::TurnAbortReason::ExecutionFailure) {
                Ok(_) => Err(error),
                Err(rollback) => Err(error.context(format!(
                    "atomic native cold turn could not start a clean physical generation and its \
                     baseline restoration also failed: {rollback:#}"
                ))),
            };
        }
        self.last_speculative_stats = SpeculativeStats::default();
        let workspace_query_rows = native_workspace_query_rows(
            prompt_tokens.len(),
            speculation_plan.as_ref(),
            options.max_new_tokens,
            options.max_context,
        );
        let prepare_workspace = if pipeline_request.is_some() {
            // No fake token or embedding is executed for planning. The actual
            // invocation runs canonical shape/provider preparation with its producer.
            Ok(())
        } else {
            self.native_session
                .as_mut()
                .context("native decoder session is unavailable")?
                .prepare_generation_workspace_for_query_rows(&prompt_tokens, workspace_query_rows)
                .map(crate::native_decode::accept_eager_workspace_preparation)
        };
        if let Err(error) = prepare_workspace {
            self.scheduler.complete(scheduler_session_id);
            return match turn.abort(self, crate::pipeline::TurnAbortReason::ExecutionFailure) {
                Ok(_) => Err(error),
                Err(rollback) => Err(error.context(format!(
                    "atomic native cold turn failed during workspace preparation and its \
                     baseline restoration also failed: {rollback:#}"
                ))),
            };
        }
        if let Some(callback) = admission_callback.as_mut() {
            callback();
        }

        let result = {
            let mut stage_token = |token| {
                if let Some(control) = control {
                    control.check(crate::pipeline::GenerationBoundary::BeforeWorkflowNode)?;
                }
                staged_output.stage(token)
            };
            // Speculation ON (implemented greedy prompt-lookup) → the native
            // speculative driver. Every other request stays on the untouched plain
            // M=1 fast path below, preserving the 762 tok/s non-regression guarantee.
            // Borrowed before the mutable native-session borrows below.
            let tokenizer = self
                .tokenizer
                .as_ref()
                .context("this package declares no tokenizer, so it cannot decode text")?;
            let runtime = &*self.workflow;
            // The authored block body this request iterates, read from the
            // package's own declared loop. Resolved before the mutable native
            // session borrow below, which the driver holds for the whole drive.
            let block_runtime = match speculation_plan.as_ref() {
                Some(_) => Some(self.workflow.iteration_runtime(
                    nxrt_metadata::decoder_workflow::IterationPolicy::SpeculativeBlock,
                )?),
                None => None,
            };
            if let Some(plan) = speculation_plan {
                let block_runtime =
                    block_runtime.expect("a speculation plan resolves a block body");
                let mut stats = SpeculativeStats::default();
                let result = (|| {
                    let native_session = self
                        .native_session
                        .as_mut()
                        .context("native decoder session is unavailable")?;
                    let driver = match plan.kind {
                        NativeSpeculationKind::PromptLookup { ngram, max_tokens } => {
                            crate::native_speculative::NativeSpeculativeDriver::new_prompt_lookup(
                                native_session,
                                ngram,
                                max_tokens,
                                plan.width,
                            )?
                        }
                        NativeSpeculationKind::NgramSimple(config) => {
                            crate::native_speculative::NativeSpeculativeDriver::new_ngram_simple(
                                native_session,
                                config,
                                plan.width,
                            )
                        }
                        NativeSpeculationKind::NgramMap(_) | NativeSpeculationKind::NgramMod(_) => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native_session,
                                prepared_speculation
                                    .context("Native n-gram plan lost its prepared proposer")?,
                            )
                        }
                        NativeSpeculationKind::GgufMtp => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native_session,
                                prepared_speculation.context(
                                    "Native GGUF MTP cold request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::DFlash2 => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native_session,
                                prepared_speculation.context(
                                    "Native DFlash2 cold request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::Dmtp => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native_session,
                                prepared_speculation.context(
                                    "Native DMTP cold request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::GgufEagle3 => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native_session,
                                prepared_speculation.context(
                                    "Native GGUF EAGLE-3 cold request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::Eagle => crate::native_speculative::NativeSpeculativeDriver::from_execution(native_session,prepared_speculation.context("Native EAGLE cold request lost its pre-admitted actual proposer")?),
                        NativeSpeculationKind::Draft => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native_session,
                                prepared_speculation.context(
                                    "Native Draft request lost its pre-admitted actual proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::Mtp => {
                            let mtp = self
                                .native_proposer
                                .as_ref()
                                .and_then(NativeProposerModel::as_mtp)
                                .context(
                                    "native MTP speculation requested without a loaded MTP head",
                                )?;
                            // The head uses the selected Native graph executor;
                            // shared proposal/verification state stays backend-neutral.
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native_session,
                                mtp.native_execution(plan.width)?,
                            )
                        }
                    };
                    driver.generate(
                        &prompt_tokens,
                        &options,
                        &chain,
                        tokenizer,
                        block_runtime.clone(),
                        &self.workflow,
                        &turn.output_authority,
                        &mut stats,
                        control,
                        Some(&mut stage_token),
                    )
                })();
                self.last_speculative_stats = stats;
                if let Ok(mut pool) = self.proposer_pool.lock() {
                    let strategy = match plan.kind {
                        NativeSpeculationKind::GgufMtp => "mtp",
                        NativeSpeculationKind::DFlash2 => "dflash2",
                        NativeSpeculationKind::Dmtp => "dmtp",
                        NativeSpeculationKind::GgufEagle3 => "eagle3",
                        NativeSpeculationKind::NgramSimple(_) => "ngram-simple",
                        NativeSpeculationKind::PromptLookup { .. } => "prompt-lookup",
                        NativeSpeculationKind::NgramMap(cfg) => cfg.kind().as_str(),
                        NativeSpeculationKind::NgramMod(_) => "ngram-mod",
                        NativeSpeculationKind::Draft => "draft-simple",
                        NativeSpeculationKind::Eagle => "eagle3",
                        NativeSpeculationKind::Mtp => "draft-mtp",
                    };
                    pool.record_request(
                        strategy,
                        stats.verification_steps,
                        stats.proposed_tokens,
                        stats.accepted_tokens,
                    );
                }
                result.map(|prepared| NativeBufferedExecution::Speculative(Box::new(prepared)))
            } else {
                let native_session = self
                    .native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?;
                native_session
                    .generate_bound_with_callback_and_staged_observer(
                        &prompt_tokens,
                        &options,
                        &chain,
                        tokenizer,
                        runtime,
                        control,
                        tool_observer.as_mut(),
                        Some(&mut stage_token),
                        pipeline_request.take().map(|mut request| {
                            request.request.prompt =
                                GeneratePrompt::TokenIds(prompt_tokens.clone());
                            request.request.options = options.clone();
                            request
                        }),
                    )
                    .map(|result| NativeBufferedExecution::Direct(Box::new(result)))
            }
        };
        // Backend compatibility advice belongs at model-load boundaries.
        // Runtime quota/publication errors retain their actionable cause.
        let result = result.and_then(|mut result| {
            result.budget_cap = budget_cap;
            staged_output.prepare_channels(&result)?;
            if let Some(control) = control {
                control.require_commit()?;
            }
            let history = if cache.is_media() {
                TokenIds::default()
            } else {
                self.admit_native_token_history(
                    chain.allocation_scope().clone(),
                    &prompt_tokens,
                    &result.token_ids,
                )?
            };
            result.prepare_history(history)
        });
        super::turn_lifecycle::resolve_turn(
            "native cold",
            self,
            turn,
            control,
            result,
            |engine, turn, prepared| {
                let committed = turn.commit()?;
                if invocation_owner.is_none() {
                    engine
                        .native_sessions
                        .get_mut(&retained)
                        .expect("exclusive Native commit retains its logical owner")
                        .commit_version = next_version;
                }
                let (mut result, history, map) = prepared.complete(committed)?;
                if invocation_owner.is_some() {
                    // This decoder boundary contains media rows, not a
                    // token-only prefix. Never publish it to the request cache.
                    result.retained_cache_tokens = 0;
                    return Ok((result, ()));
                }
                let stamp = engine.touch_native_session();
                let state = engine
                    .native_sessions
                    .get_mut(&retained)
                    .expect("admitted default cache remains until commit");
                state.tokens = history;
                state.retained_execution = None;
                if cache.is_media() {
                    state.ngram_checkpoint = None;
                } else if let Some(map) = map {
                    state.ngram_checkpoint = Some(map);
                }
                state.last_access = stamp;
                engine.native_active_session = Some(retained);
                engine.evict_native_sessions(retained);
                result.retained_cache_tokens = if cache.is_media() {
                    0
                } else {
                    engine
                        .native_session
                        .as_ref()
                        .context("committed Native cache is absent")?
                        .current_len()
                };
                Ok((result, ()))
            },
            |engine, _| {
                if matches!(cache, NativePipelineCache::StatelessMediaHost) {
                    engine.reset_session(retained).context(
                        "stateless image generation committed but its non-reusable Native state could not be retired; reload the worker",
                    )?;
                }
                Ok(())
            },
            |engine, turn, reason| turn.abort(engine, reason).map(|_| ()),
            |engine| {
                engine.scheduler.complete(scheduler_session_id);
            },
            |(), _| staged_output.flush(callback),
        )
    }

    #[cfg(not(feature = "native-backend"))]
    fn generate_native_cold_with_callback(
        &mut self,
        _request: GenerateRequest,
        _tool_call_policy: ToolCallPolicy,
        _control: Option<&crate::pipeline::GenerationControl>,
        _admission_callback: Option<&mut dyn FnMut()>,
        _callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        anyhow::bail!(
            "native decoder backend requires building nxrt-engine with the 'native-backend' feature"
        )
    }

    #[cfg(feature = "native-backend")]
    pub(super) fn next_native_session_id(&mut self) -> SessionId {
        self.native_session_ids.mint()
    }

    #[cfg(feature = "native-backend")]
    pub(super) fn next_native_commit_version(
        &self,
        id: SessionId,
    ) -> anyhow::Result<super::model::NativeSessionCommitVersion> {
        self.native_sessions.get(&id).with_context(||format!("cannot admit Native semantic commit for missing session {id}; create the session first"))?.commit_version.next().with_context(||format!("admit Native semantic commit version for session {id} before physical publication"))
    }

    /// Stamp a session as most-recently-used and return the new stamp.
    #[cfg(feature = "native-backend")]
    pub(super) fn touch_native_session(&mut self) -> u64 {
        self.native_access_counter = self.native_access_counter.saturating_add(1);
        self.native_access_counter
    }

    #[cfg(feature = "native-backend")]
    pub(super) fn native_turn_identity(
        &self,
        id: SessionId,
    ) -> anyhow::Result<crate::native_decode::NativeLogicalStateIdentity> {
        match self.native_sessions.get(&id) {
            Some(state) => healthy_native_identity(id, state),
            // Cold generation requests use a freshly minted, non-retained id.
            None => Ok(crate::native_decode::NativeLogicalStateIdentity {
                session_id: id,
                generation: 1,
            }),
        }
    }

    #[cfg(feature = "native-backend")]
    fn ensure_native_session_dispatchable(
        &self,
        id: SessionId,
    ) -> anyhow::Result<crate::native_decode::NativeLogicalStateIdentity> {
        let state = self
            .native_sessions
            .get(&id)
            .with_context(|| format!("session {id} not found"))?;
        healthy_native_identity(id, state)
    }

    #[cfg(feature = "native-backend")]
    fn create_native_session_state(&mut self) -> anyhow::Result<SessionId> {
        if self.decode_backend != EngineDecodeBackend::Native {
            anyhow::bail!("native session state requires the native decode backend");
        }
        let id = self.next_native_session_id();
        let last_access = self.touch_native_session();
        self.native_sessions.insert(
            id,
            NativeSessionState {
                commit_version: super::model::NativeSessionCommitVersion::initial(),
                retained_execution: None,
                #[cfg(feature = "native-cuda")]
                parked_cuda_owner: None,
                tokens: TokenIds::default(),
                ngram_checkpoint: None,
                last_access,
                generation: 1,
                poison: None,
            },
        );
        Ok(id)
    }

    /// Drop least-recently-used sessions until the retention limit is met.
    ///
    /// `keep` is the session the caller is currently working with and is
    /// structurally excluded: there is a `filter` and deliberately **no**
    /// fallback scan. An earlier version had one, and under a byte budget it
    /// let a session pick itself as the victim and be deleted while the caller
    /// was writing to it -- generation returned `Ok`, and the failure surfaced
    /// later as a bare "session not found".
    ///
    /// With only a count limit that path is unreachable, because every caller
    /// touches `keep` immediately before evicting, making it the *most*
    /// recently used. So this is defensive and no test claims to cover it. It
    /// is written this way because adding any limit that `keep` alone can
    /// exceed would make a fallback reachable again instantly.
    ///
    /// The count limit bounds logical histories. Graphs with semantic kernels
    /// additionally retain admitted dormant execution boundaries; removing a
    /// victim releases both its Host tensor owners and snapshot lease. Their
    /// payload budget is enforced by the central resource governor, independent
    /// of this logical-session count limit.
    #[cfg(feature = "native-backend")]
    pub(super) fn evict_native_sessions(&mut self, keep: SessionId) {
        while self.native_max_sessions != 0 && self.native_sessions.len() > self.native_max_sessions
        {
            let Some(victim) = self
                .native_sessions
                .iter()
                .filter(|(id, _)| {
                    **id != keep
                        && !(self.native_active_session == Some(**id)
                            && self
                                .native_session
                                .as_ref()
                                .is_some_and(|native| native.has_resident_plan()))
                })
                .min_by_key(|(_, state)| state.last_access)
                .map(|(&id, _)| id)
            else {
                break;
            };
            self.native_sessions.remove(&victim);
            if self.native_active_session == Some(victim) {
                self.native_active_session = None;
            }
            if self.native_default_session == Some(victim) {
                self.native_default_session = None;
            }
        }
    }

    #[cfg(feature = "native-backend")]
    pub(super) fn default_native_session(&mut self) -> anyhow::Result<SessionId> {
        if let Some(id) = self.native_default_session
            && self.native_sessions.contains_key(&id)
        {
            return Ok(id);
        }
        // The private owner is provisional until publication. Evicting here
        // could remove the physical owner before the turn can retain it.
        let id = self.create_native_session_state()?;
        self.native_default_session = Some(id);
        Ok(id)
    }

    fn require_ort_backend(&self, feature: &str) -> anyhow::Result<()> {
        if self.decode_backend == EngineDecodeBackend::Native {
            anyhow::bail!(
                "the native single-session backend does not support {feature}; use independent serialized requests"
            );
        }
        Ok(())
    }

    /// Evaluate the complete prompt without sampling or publishing an output token.
    pub fn prefill(&mut self, request: PrefillRequest) -> anyhow::Result<PrefillResult> {
        self.prefill_with_callbacks(request, None, None)
    }

    /// Prompt-only evaluation with ordinary admission and atomic cancellation.
    pub fn prefill_with_callbacks(
        &mut self,
        request: PrefillRequest,
        control: Option<crate::pipeline::GenerationControl>,
        mut admitted: Option<&mut dyn FnMut()>,
    ) -> anyhow::Result<PrefillResult> {
        #[cfg(feature = "native-backend")]
        self.require_nonresident_decoder("standalone prefill")?;
        let _phase =
            crate::execution_metrics::phase(crate::execution_metrics::ExecutionClass::Prompt);
        self.require_workflow_execution_admitted()?;
        let unavailable = |reason: String| PackageExecutionError::PrefillUnavailable { reason };
        if !self.holds_decode_core() {
            return Err(
                unavailable("the package has no runtime-owned decode executor".into()).into(),
            );
        }
        let workflow = self.workflow.workflow_spec();
        crate::pipeline::generation::validate_generation_workflow(workflow).map_err(|error| {
            unavailable(format!(
                "the generation contract cannot be isolated: {error:#}"
            ))
        })?;
        // Only a decoder/policy/emit loop with no authored setup can have its
        // decoder evaluated alone. Component identities and model names carry
        // no authority; the declared contracts and effects decide this.
        let [nxrt_metadata::WorkflowStep::Loop { setup, steps, .. }] = workflow.steps.as_slice()
        else {
            return Err(unavailable(
                "the workflow includes steps outside its generation loop".into(),
            )
            .into());
        };
        let [
            nxrt_metadata::WorkflowStep::Invoke {
                component: decoder, ..
            },
            nxrt_metadata::WorkflowStep::Invoke {
                component: policy, ..
            },
            nxrt_metadata::WorkflowStep::Emit { .. },
        ] = steps.as_slice()
        else {
            return Err(unavailable(
                "the loop includes authored work beyond decoder, token policy and emission".into(),
            )
            .into());
        };
        let implements = |name: &str, expected: &str| {
            workflow.components.get(name).is_some_and(|component| {
                component.effects.is_empty()
                    && component
                        .contract
                        .as_ref()
                        .is_some_and(|contract| contract.id == expected)
            })
        };
        if !setup.is_empty()
            || !implements(
                decoder,
                nxrt_metadata::decoder_workflow::AUTOREGRESSIVE_DECODE_CONTRACT,
            )
            || !implements(
                policy,
                nxrt_metadata::decoder_workflow::TOKEN_POLICY_CONTRACT,
            )
        {
            return Err(unavailable(
                "the loop has setup, external effects, or non-runtime decoder/policy contracts"
                    .into(),
            )
            .into());
        }
        let tokens = self.tokenize_prompt(&request.prompt)?;
        anyhow::ensure!(
            !tokens.is_empty(),
            "prefill prompt must contain at least one token"
        );
        let tokenizer = self.require_tokenizer()?;
        for (index, &id) in tokens.iter().enumerate() {
            anyhow::ensure!(
                tokenizer.token_id_inventory().contains(id),
                "prefill prompt[{index}] token id {id} is absent from the package vocabulary; tokenize with this package"
            );
        }
        anyhow::ensure!(
            request.max_context != Some(0),
            "prefill max_context must be greater than zero"
        );
        let max_context = self.max_context_for_request(&GenerateOptions::default());
        let max_context = match (max_context, request.max_context) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        anyhow::ensure!(
            max_context.is_none_or(|limit| tokens.len() <= limit),
            "prefill prompt contains {} tokens, exceeding max_context {:?}; shorten the prompt",
            tokens.len(),
            max_context
        );
        if let Some(control) = &control {
            control.check(crate::pipeline::GenerationBoundary::BeforeWorkflowNode)?;
        }
        #[cfg(feature = "native-backend")]
        if self.decode_backend == EngineDecodeBackend::Native {
            return self.prefill_native(&tokens, request.cold_start, control.as_ref(), admitted);
        }
        let session = self.create_session()?;
        let result = (|| -> anyhow::Result<PrefillResult> {
            self.admit_generate_request_with_scheduler(session, tokens.len(), 0, Priority::Normal)?;
            let result = (|| -> anyhow::Result<PrefillResult> {
                let mut state = self
                    .sessions
                    .remove(&session)
                    .context("prefill session disappeared before admission")?;
                (|| -> anyhow::Result<PrefillResult> {
                    let turn = DecoderTurnParticipant::admit(
                        self.workflow.next_turn_transaction_id(),
                        &mut state,
                        self.last_speculative_stats,
                        self.connector.stats().clone(),
                    )?;
                    let result = (|| -> anyhow::Result<PrefillResult> {
                        if let Some(callback) = admitted.as_mut() {
                            callback();
                        }
                        let prefix_cache_hit_len = if request.cold_start {
                            if self.connector.is_active() {
                                self.connector.reset_stats();
                            }
                            state.tokens.extend_from_slice(&tokens);
                            0
                        } else {
                            self.prepare_session_prefix(session, &mut state, &tokens)?
                        };
                        if let Some(control) = &control {
                            control.report_prompt_progress(crate::pipeline::PromptProgress {
                                total: tokens.len(),
                                cache: prefix_cache_hit_len,
                                processed: prefix_cache_hit_len,
                                elapsed: std::time::Duration::ZERO,
                            })?;
                        }
                        crate::execution_metrics::cached(crate::execution_metrics::ExecutedTokens(
                            prefix_cache_hit_len,
                        ));
                        let started = std::time::Instant::now();
                        // This also runs a no-KV decoder: ensure_session_kv_current
                        // alone would skip its entire forward pass.
                        let _ = next_session_token_logits(
                            self.session.as_deref().context(MISSING_ORT_SESSION)?,
                            self.kv_model.as_ref(),
                            &mut self.kv_cache,
                            session,
                            &mut state,
                        )?;
                        self.ensure_session_kv_current(session, &mut state)?;
                        let elapsed = started.elapsed();
                        if let Some(control) = &control {
                            control
                                .check(crate::pipeline::GenerationBoundary::AfterDecoderForward)?;
                            control.report_prompt_progress(crate::pipeline::PromptProgress {
                                total: tokens.len(),
                                cache: prefix_cache_hit_len,
                                processed: tokens.len(),
                                elapsed,
                            })?;
                            control.require_commit()?;
                        }
                        Ok(PrefillResult {
                            timings: crate::GenerationTimings {
                                speculative: None,
                                prompt_tokens: tokens.len() - prefix_cache_hit_len,
                                cached_prompt_tokens: prefix_cache_hit_len,
                                generated_tokens: 0,
                                prompt_elapsed: elapsed,
                                generation_elapsed: std::time::Duration::ZERO,
                            },
                            prompt_tokens: tokens.len(),
                            prefix_cache_hit_len,
                            retained_cache_tokens: 0,
                        })
                    })();
                    let mut ctx = (&mut *self, Some(state));
                    super::turn_lifecycle::resolve_turn_without_publication(
                        "prompt-only decoder",
                        &mut ctx,
                        turn,
                        control.as_ref(),
                        result,
                        |(engine, _), turn, result| {
                            turn.commit(engine)?;
                            Ok(result)
                        },
                        |(engine, state), result| {
                            let state = state.as_ref().expect("admitted prefill session state");
                            if let Err(error) =
                                engine.insert_cached_prefixes(session, state, tokens.len())
                            {
                                tracing::debug!(
                                    %error,
                                    "prefill committed but optional prefix publication failed"
                                );
                            }
                            result.retained_cache_tokens =
                                retained_prefix_cache_tokens(&mut engine.prefix_cache, &tokens);
                            Ok(())
                        },
                        |(engine, state), turn, reason| {
                            let state = state.as_mut().expect("admitted prefill session state");
                            turn.abort(engine, session, state, reason).map(|_| ())
                        },
                        |(engine, state)| {
                            if let Some(state) = state.take() {
                                engine.sessions.insert(session, state);
                            }
                        },
                    )
                })()
            })();
            self.scheduler.complete(session);
            result
        })();
        let closed = self.close_session(session);
        match (result, closed) {
            (Ok(result), Ok(())) => Ok(result),
            (Err(error), _) | (Ok(_), Err(error)) => Err(error),
        }
    }

    #[cfg(feature = "native-backend")]
    fn prefill_native(
        &mut self,
        tokens: &[TokenId],
        cold_start: bool,
        control: Option<&crate::pipeline::GenerationControl>,
        mut admitted: Option<&mut dyn FnMut()>,
    ) -> anyhow::Result<PrefillResult> {
        let session = self.default_native_session()?;
        let identity = self.ensure_native_session_dispatchable(session)?;
        let next_version = self.next_native_commit_version(session)?;
        self.admit_generate_request_with_scheduler(session, tokens.len(), 0, Priority::Normal)?;
        let result = (|| -> anyhow::Result<PrefillResult> {
            let preparation = if cold_start || !self.prefix_reuse_permitted() {
                NativeTurnPreparation::ResetPhysicalState
            } else {
                NativeTurnPreparation::AppendPrefill
            };
            let turn = NativeDecoderTurnParticipant::admit_preparing(
                self,
                NativeSessionTarget::CachedRequest(session),
                tokens,
                preparation,
            )?;
            let result = (|| -> anyhow::Result<PrefillResult> {
                let active_matches = self.native_active_session == Some(session);
                self.prepare_native_semantic_owner(
                    NativeSessionTarget::CachedRequest(session),
                    identity,
                )?;
                self.establish_native_request_conditioning()?;
                if let Some(callback) = admitted.as_mut() {
                    callback();
                }
                let prefix_reusable = self.prefix_reuse_permitted();
                let prefix = self
                    .native_sessions
                    .get(&session)
                    .context("native prefill logical history disappeared before evaluation")?
                    .tokens
                    .as_slice();
                let matched = common_prefix_len(prefix, tokens);
                let native = self
                    .native_session
                    .as_mut()
                    .context("native prefill executor is unavailable")?;
                let mut reused = if active_matches && !cold_start && prefix_reusable {
                    native.ensure_logical_state(identity)?;
                    matched.min(native.current_len())
                } else {
                    0
                };
                // A complete carried prefix may be appended to. State without
                // sliceable history cannot reconstruct a shorter prefix, so it
                // must recompute instead of advertising a token-only cache hit.
                if reused < native.current_len() && native.has_recurrent_state() {
                    reused = 0;
                }
                if reused == 0 {
                    native.reset()?;
                    native.bind_logical_state(identity)?;
                    self.native_active_session = Some(session);
                } else if reused < native.current_len() {
                    native.rewind(reused)?;
                }
                crate::execution_metrics::cached(crate::execution_metrics::ExecutedTokens(reused));
                let pending = &tokens[reused..];
                if let Some(control) = control {
                    control.report_prompt_progress(crate::pipeline::PromptProgress {
                        total: tokens.len(),
                        cache: reused,
                        processed: reused,
                        elapsed: std::time::Duration::ZERO,
                    })?;
                }
                let elapsed = if !pending.is_empty() {
                    let workspace =
                        native.prepare_generation_workspace_preserving_state(pending)?;
                    crate::native_decode::accept_eager_workspace_preparation(workspace);
                    let started = std::time::Instant::now();
                    let progress_scope =
                        control.map(|control| crate::decode_loop::PrefillProgressScope {
                            total: tokens.len(),
                            cache: reused,
                            base_processed: reused,
                            base_elapsed: std::time::Duration::ZERO,
                            started,
                            control: control.clone(),
                        });
                    native.with_prefill_progress(progress_scope, |native| {
                        native.prefill_prefix(pending)
                    })?;
                    started.elapsed()
                } else {
                    std::time::Duration::ZERO
                };
                if let Some(control) = control {
                    control.check(crate::pipeline::GenerationBoundary::AfterDecoderForward)?;
                    control.report_prompt_progress(crate::pipeline::PromptProgress {
                        total: tokens.len(),
                        cache: reused,
                        processed: tokens.len(),
                        elapsed,
                    })?;
                    control.require_commit()?;
                }
                Ok(PrefillResult {
                    timings: crate::GenerationTimings {
                        speculative: None,
                        prompt_tokens: tokens.len() - reused,
                        cached_prompt_tokens: reused,
                        generated_tokens: 0,
                        prompt_elapsed: elapsed,
                        generation_elapsed: std::time::Duration::ZERO,
                    },
                    prompt_tokens: tokens.len(),
                    prefix_cache_hit_len: reused,
                    retained_cache_tokens: native.current_len(),
                })
            })();
            let result = result.and_then(|result| {
                Ok((
                    result,
                    self.admit_native_token_history(
                        self.processor_allocation_scope()?,
                        tokens,
                        &[],
                    )?,
                ))
            });
            super::turn_lifecycle::resolve_turn_without_publication(
                "native prompt-only",
                self,
                turn,
                control,
                result,
                |engine, turn, (result, history)| {
                    turn.commit()?;
                    let last_access = engine.touch_native_session();
                    let state = engine
                        .native_sessions
                        .get_mut(&session)
                        .context("admitted native prefill session disappeared")?;
                    state.tokens = history;
                    state.retained_execution = None;
                    state.last_access = last_access;
                    state.commit_version = next_version;
                    Ok(result)
                },
                |engine, _| {
                    engine.evict_native_sessions(session);
                    Ok(())
                },
                |engine, turn, reason| turn.abort(engine, reason).map(|_| ()),
                |_| {},
            )
        })();
        self.scheduler.complete(session);
        result
    }

    /// Generate text for a request.
    ///
    pub fn generate(&mut self, request: GenerateRequest) -> anyhow::Result<GenerateResult> {
        self.generate_with_callback(request, None)
    }

    /// Run a single text generation request through the package workflow with
    /// caller-owned device KV. Supply a fresh decoder for the same package and
    /// allocator compatible with its plugin device. The request owns the decoder
    /// until completion, including when generation returns an error.
    #[cfg(feature = "native-backend")]
    pub fn generate_with_external_kv<B: crate::interop::ExternalDeviceAllocation>(
        &mut self,
        request: GenerateRequest,
        decoder: crate::NativeExternalKvDecoder<B>,
        allocate: impl FnMut(DataType, &[usize]) -> anyhow::Result<B>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.validate_external_kv_model(decoder.model_path())?;
        self.run_external_kv_request(request, decoder, allocate, None, None, callback)
    }

    /// Enable caller-owned device KV for ordinary text requests on this Engine.
    /// Requests share the admitted ONNX source and immutable weights, while each
    /// gets a fresh prefix and its own execution state.
    #[cfg(feature = "native-backend")]
    pub fn configure_external_kv<B: crate::interop::ExternalDeviceAllocation + 'static>(
        &mut self,
        decoder: crate::NativeExternalKvDecoder<B>,
        allocate: impl Fn(DataType, &[usize]) -> anyhow::Result<B> + Send + Sync + 'static,
    ) -> anyhow::Result<()> {
        self.validate_external_kv_model(decoder.model_path())?;
        anyhow::ensure!(
            decoder.prefix_len() == 0,
            "configure external KV with a fresh decoder"
        );
        let factory = decoder.request_factory();
        self.external_kv_request = Some(Arc::new(
            move |engine, request, control, admission, callback| {
                engine.run_external_kv_request(
                    request,
                    factory(),
                    &allocate,
                    control,
                    admission,
                    callback,
                )
            },
        ));
        Ok(())
    }

    /// Enable shared KV by discovering an allocator on the selected native plugin.
    /// The decoder ABI and varying axes describe the package's ONNX ports.
    #[cfg(feature = "native-backend")]
    pub fn configure_plugin_shared_kv(
        &mut self,
        device: crate::NativeDecodeDevice,
        abi: nxrt_metadata::DecoderAbi,
        axes: Vec<(String, usize, crate::NativeDecodeExtent)>,
        profile_cache: Option<std::num::NonZeroUsize>,
    ) -> anyhow::Result<()> {
        let model = self.external_kv_model_path()?;
        let decoder = crate::NativeExternalKvDecoder::with_host_resources(
            model,
            device,
            abi,
            axes,
            self.governor.cpu_memory_resources(Default::default()),
        )?;
        let allocator = decoder.shared_tensor_allocator()?;
        let decoder = match profile_cache {
            Some(capacity) => decoder.with_profile_cache(capacity),
            None => decoder,
        };
        self.configure_external_kv(decoder, move |dtype, shape| {
            Ok(allocator.allocate(dtype, shape)?)
        })
    }

    #[cfg(feature = "native-backend")]
    fn external_kv_model_path(&self) -> anyhow::Result<std::path::PathBuf> {
        self.require_nonresident_decoder("external KV")?;
        self.require_workflow_execution_admitted()?;
        anyhow::ensure!(
            self.decode_backend == EngineDecodeBackend::Native,
            "shared KV requires a Native Engine"
        );
        let Some(crate::native_model_source::NativeModelSource::File(path)) = self
            ._prepared_model
            .as_ref()
            .map(|model| model.native_source())
        else {
            anyhow::bail!(
                "external KV generation requires a package with a file-backed ONNX decoder"
            );
        };
        Ok(path)
    }

    #[cfg(feature = "native-backend")]
    fn validate_external_kv_model(&self, decoder_path: &std::path::Path) -> anyhow::Result<()> {
        let path = self.external_kv_model_path()?;
        let model_path = path
            .canonicalize()
            .with_context(|| format!("resolve the Engine decoder '{}'", path.display()))?;
        anyhow::ensure!(
            self.decode_backend == EngineDecodeBackend::Native && model_path == decoder_path,
            "external KV decoder '{}' must match the Engine's native ONNX decoder '{}'",
            decoder_path.display(),
            model_path.display()
        );
        Ok(())
    }

    #[cfg(feature = "native-backend")]
    fn run_external_kv_request<B: crate::interop::ExternalDeviceAllocation>(
        &mut self,
        request: GenerateRequest,
        mut decoder: crate::NativeExternalKvDecoder<B>,
        allocate: impl FnMut(DataType, &[usize]) -> anyhow::Result<B>,
        control: Option<&crate::pipeline::GenerationControl>,
        admission: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        anyhow::ensure!(
            request.options.adapter_selection.is_none() && self.native_adapters.is_none(),
            "external KV generation does not bind adapter weights; use an unadapted package and request"
        );
        self.validate_adapter_request(&request.options)?;
        anyhow::ensure!(
            request.options.speculative_mode.is_none() && decoder.prefix_len() == 0,
            "external KV generation requires a fresh decoder and ordinary token steps; clear the prefix and disable speculative generation"
        );
        let mut options = request.options;
        options.validate()?;
        self.apply_eos_defaults(&mut options)?;
        let prompt = self.tokenize_prompt(&request.prompt)?;
        anyhow::ensure!(
            !prompt.is_empty(),
            "external KV generation requires a nonempty token prompt"
        );
        options.max_context = self.max_context_for_request(&options);
        self.apply_generation_context_limit(prompt.len(), &mut options)?;
        let chain = self.build_governed_processor_chain(
            &mut options,
            false,
            crate::text_execution::TextExecutionDemand::IfProjected,
            &ToolCallPolicy::Disabled,
        )?;
        let tokenizer = self
            .tokenizer
            .clone()
            .context("external KV generation requires the package tokenizer")?;
        let session = self.next_native_session_id();
        let scheduled = self.admit_generate_request_with_scheduler(
            session,
            prompt.len(),
            options.max_new_tokens,
            Priority::Normal,
        )?;
        options.max_new_tokens = scheduled.max_tokens;
        if let Some(admission) = admission {
            admission();
        }
        let mut state = crate::decode_loop::DecodeLoopState::new(
            0,
            options.seed,
            options.top_logprobs,
            chain.allocation_scope().clone(),
        );
        let mut backend = crate::native_decode::ExternalKvLoop {
            decoder: &mut decoder,
            prompt: &prompt,
            pending: prompt.clone(),
            allocate,
        };
        let result = crate::pipeline::generation::generate_with_decode_core_and_staged_observer(
            &self.workflow,
            &mut backend,
            &mut state,
            &prompt,
            crate::pipeline::generation::GenerationRequest {
                control,
                options: &options,
                chain: &chain,
                tokenizer: &tokenizer,
                max_context: options.max_context,
            },
            None,
            callback,
            None,
        );
        self.scheduler.complete(session);
        result.map(|mut result| {
            result.budget_cap = scheduled.budget_cap.map(generation_budget_cap);
            result
        })
    }

    /// Generate text using a caller-supplied [`Sampler`] for final token
    /// selection.
    ///
    /// The logit-processor chain (temperature, top-k, top-p, min-p, penalties,
    /// constraints, …) still runs; only the terminal greedy/categorical pick is
    /// replaced by `sampler`. This is the public extension seam that the C ABI
    /// ([`crate::capi`]) exposes to foreign samplers. Not supported on the
    /// native single-session backend.
    pub fn generate_with_sampler(
        &mut self,
        request: GenerateRequest,
        sampler: Box<dyn Sampler>,
    ) -> anyhow::Result<GenerateResult> {
        if self.decode_backend == EngineDecodeBackend::Native {
            anyhow::bail!("custom samplers are not supported on the native single-session backend");
        }
        let session_id = self.create_session()?;
        let mut result = self.generate_in_session_with_sampler(session_id, request, sampler);
        if let (Ok(result), Some(state)) = (&mut result, self.sessions.get(&session_id)) {
            result.retained_cache_tokens =
                retained_prefix_cache_tokens(&mut self.prefix_cache, &state.tokens);
        }
        let close_result = self.close_session(session_id);
        match (result, close_result) {
            (Ok(result), Ok(())) => Ok(result),
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err(error),
        }
    }

    /// The proposer configuration resolved from explicit runtime policy and
    /// canonical metadata. Per-request eligibility and actual execution are
    /// reported separately by generation timings and verification statistics.
    pub fn resolved_speculative_mode(&self) -> &SpeculativeMode {
        &self.speculative_mode
    }

    #[cfg(all(test, feature = "native-backend"))]
    pub(crate) fn admit_native_cursor_test_turn(
        &mut self,
    ) -> anyhow::Result<NativeDecoderTurnParticipant> {
        let id = self.default_native_session()?;
        NativeDecoderTurnParticipant::admit(self, NativeSessionTarget::CachedRequest(id), &[])
    }

    /// Speculative verification diagnostics from the most recent generation.
    pub fn last_speculative_stats(&self) -> SpeculativeStats {
        self.last_speculative_stats
    }

    /// Native CUDA decode diagnostics from the engine-owned session.
    #[cfg(feature = "native-backend")]
    pub fn native_cuda_debug_stats(&self) -> Option<crate::native_decode::CudaKvDebugStats> {
        self.native_session
            .as_ref()
            .and_then(crate::native_decode::NativeDecodeSession::cuda_kv_debug_stats)
    }

    /// Mutable access to the engine-owned native decode session, if any.
    ///
    /// Exposed so measurement harnesses can drive the batch-N decode entry
    /// points (`decode_greedy_batch`) against the *fully governed* session —
    /// the one whose weight-offload policy carries the managed no-spill
    /// stable-VA authority. A bare `load_with_resolved_io` session takes the
    /// conservative pointer-unstable default and would decline capture by
    /// construction, so a harness that wants to observe the real
    /// capture-plus-streaming behaviour must go through the engine.
    /// Trusted resident decoders are only accessible through named turns.
    #[cfg(feature = "native-backend")]
    pub fn native_decode_session_mut(
        &mut self,
    ) -> Option<&mut crate::native_decode::NativeDecodeSession> {
        self.native_session
            .as_mut()
            .filter(|decoder| !decoder.has_resident_plan())
    }

    /// Teacher-forced native generation over an exact token prefix.
    ///
    /// Divergence and decode-lock audits feed a fixed prefix and read the top
    /// log-probabilities of the single next token, which the ordinary text
    /// entry points cannot express: they tokenize a prompt, and the whole point
    /// is to pin the *exact* ids an oracle agreed on. Exposed here rather than
    /// on the native session so a caller never needs the interpreter type.
    #[cfg(feature = "native-backend")]
    pub fn generate_native_from_token_ids(
        &mut self,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        chain: &crate::logits::ProcessorChain,
        tokenizer: &Tokenizer,
    ) -> anyhow::Result<GenerateResult> {
        self.require_nonresident_decoder("teacher-forced generation")?;
        // The public audit API borrows its options; consume the Native
        // selection in one local options snapshot, without copying the prefix.
        let mut options = options.clone();
        let bindings = self.prepare_native_adapter_bindings(&mut options)?;
        self.with_native_parameter_bindings(bindings, |engine| {
            engine.generate_native_from_token_ids_with_bound_adapters(
                prompt_tokens,
                &options,
                chain,
                tokenizer,
            )
        })
    }

    #[cfg(feature = "native-backend")]
    fn generate_native_from_token_ids_with_bound_adapters(
        &mut self,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        chain: &crate::logits::ProcessorChain,
        tokenizer: &Tokenizer,
    ) -> anyhow::Result<GenerateResult> {
        let mut effective_options = options.clone();
        self.apply_generation_context_limit(prompt_tokens.len(), &mut effective_options)?;
        let options = &effective_options;
        let runtime = &*self.workflow;
        let session = self
            .native_session
            .as_mut()
            .context("native decoder session is unavailable")?;
        // This audit API is already destructive; install the scoped frame
        // before its own fresh-generation reset and workspace preparation.
        session.prepare_request_conditioning()?;
        session.generate(prompt_tokens, options, chain, tokenizer, runtime)
    }

    /// Whether this runtime can execute ordered sampling stages itself.
    pub fn supports_runtime_sampling(&self) -> bool {
        self.holds_decode_core()
            || crate::pipeline::token_policy::supports_runtime_sampling(&self.workflow)
    }

    /// Whether this runtime holds the fused decode session that implements the
    /// declared `onnx-genai.autoregressive-decode` step.
    ///
    /// A question about which executor exists, not about what kind of package
    /// was loaded: a package whose decode step this runtime has no fused
    /// session for still runs the same declared loop, with the interpreter
    /// invoking the component from its own artifact.
    pub(crate) fn holds_decode_core(&self) -> bool {
        #[cfg(feature = "native-backend")]
        if self.native_session.is_some() {
            return true;
        }
        self.session.is_some()
    }

    /// Continue a conversation the interpreter keeps in session-scoped state.
    ///
    /// The session id is bound into the request rather than looked up in a
    /// decode core: a workflow's `scope: session` cells are keyed by it, and
    /// that is where this package's conversation lives.
    pub(crate) fn generate_in_workflow_session(
        &mut self,
        session_id: SessionId,
        request: crate::pipeline::PipelineGenerateRequest,
        on_admitted: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        anyhow::ensure!(
            self.workflow_sessions.contains_key(&session_id),
            "session {session_id} not found"
        );
        let result = self.generate_with_pipeline_callbacks(
            request.with_session_id(session_id.to_string()),
            on_admitted,
            callback,
        );
        let delivery_commit = result
            .as_ref()
            .err()
            .and_then(|error| {
                error.downcast_ref::<crate::pipeline::generation::CommittedOutputDeliveryError>()
            })
            .map(|error| error.committed_tokens);
        let result = match result {
            Ok(result) => result,
            Err(error) => {
                if let Some(committed) = delivery_commit
                    && let Some(count) = self.workflow_sessions.get_mut(&session_id)
                {
                    *count = self
                        .workflow
                        .session_conversation_len(&session_id.to_string())
                        .unwrap_or_else(|| count.saturating_add(committed));
                }
                return Err(error);
            }
        };
        // A package that declares its conversation knows how long it is; asking
        // it is what keeps `session_token_count` the same number a decode-core
        // session reports — prompt and generated tokens both — rather than the
        // generated ones alone.
        //
        // The cost of that conversation is stated rather than hidden: a package
        // whose lease is a prompt prefix re-prefills every earlier turn on each
        // new one, because its invocation-scoped cache is released when the
        // invocation ends. Over a conversation of N tokens that is O(N²) prefill
        // work, against O(N) for a decode core whose paged KV survives the turn.
        // It is the cost of continuing a conversation a package can express
        // rather than one it cannot, and a package that wants the linear cost
        // declares its cache session-scoped and is executed by a core that keeps
        // it.
        let declared = self
            .workflow
            .session_conversation_len(&session_id.to_string());
        if let Some(count) = self.workflow_sessions.get_mut(&session_id) {
            match declared {
                Some(length) => *count = length,
                None => *count += result.token_ids.len(),
            }
        }
        Ok(result)
    }

    /// Admit a workflow-driven request through the scheduler.
    ///
    /// A workflow-driven request still shares this runtime's scheduler, and —
    /// when the process configured one — its KV byte budget: components own
    /// their own caches, but the byte accounting a shared budget protects is
    /// shared regardless of which executor a step names. Called from
    /// [`crate::engine::workflow_api::Engine::generate_with_pipeline_callbacks`]'s
    /// workflow branch — the one place every request that runs the declared
    /// workflow passes through, whether it arrived cold
    /// ([`Self::generate_with_tool_policy_callbacks`]), through a continuing workflow session
    /// ([`Self::generate_in_workflow_session`]), or carrying tensors no prompt
    /// can express — this gives the path
    /// the same "reject at the door" guarantee
    /// [`Self::generate_native_cold_with_callback`] already has instead of
    /// letting the request fail deep inside node execution once a value the
    /// loop needed never arrives.
    pub(crate) fn admit_interpreted_generate_request(
        &mut self,
        session_id: SessionId,
        prompt: &GeneratePrompt,
        max_new_tokens: usize,
    ) -> anyhow::Result<(Option<GenerationBudgetCap>, usize)> {
        // What this request costs is its prompt plus whatever the runtime will
        // put in front of it, which for a package continuing its conversation by
        // prepending is every earlier turn. Admitting on the request alone
        // under-reserves for exactly the turns that need the most.
        //
        // Read unconditionally, from the map that holds the value. #2251: this
        // was gated on `workflow_sessions` -- engine-side, keyed by `SessionId`
        // -- while the value comes from `workflow.worker.session_state`, which
        // is pipeline-side and keyed by `(String, cell)`. Since
        // `session_prepended_prompt_len` is total and answers 0 for a session it
        // does not know, the gate was redundant whenever the two maps agreed and
        // discarded a real prefix whenever they did not. Its only reachable
        // effect was to under-reserve, which is the failure this comment warns
        // about. The sole caller is the workflow path, so nothing on a
        // non-workflow hot path pays for the removal.
        let carried = self
            .workflow
            .session_prepended_prompt_len(&session_id.to_string());
        let prompt_tokens = self.interpreted_prompt_token_count(prompt)?.checked_add(carried)
            .context("interpreted prompt plus carried conversation exceeds addressable token extent; shorten or reset the conversation")?;
        let scheduled = self.admit_generate_request_with_scheduler(
            session_id,
            prompt_tokens,
            max_new_tokens,
            Priority::Normal,
        )?;
        Ok((
            scheduled.budget_cap.map(generation_budget_cap),
            scheduled.max_tokens,
        ))
    }

    /// Prompt length for scheduler admission before a workflow-driven
    /// request has bound any input.
    ///
    /// The interpreter tokenizes a text prompt itself once the workflow runs
    /// (from the package's own tokenizer, since this engine owns none for a
    /// workflow package); admission needs that count earlier, to gate the run
    /// rather than join it, so it is derived the same way here rather than
    /// waiting for the loop to do it.
    fn interpreted_prompt_token_count(&self, prompt: &GeneratePrompt) -> anyhow::Result<usize> {
        match prompt {
            GeneratePrompt::TokenIds(tokens) => Ok(tokens.len()),
            // Equal-length rows bind into one `[rows, columns]` tensor and run
            // as a single batched step (see
            // `workflow.rs::workflow_request_value`'s `PromptTokens` binding),
            // so the KV byte budget a batch of `rows` sequences needs scales
            // with the whole rectangle, not just its widest row.
            GeneratePrompt::TokenRows(rows) => {
                Ok(rows.iter().map(Vec::len).max().unwrap_or(0) * rows.len())
            }
            // The package's tokenizer and no other, because it is the one
            // `run_declared_workflow_generation` will encode with: a count
            // taken from a different vocabulary would gate the run on a length
            // the run never produces. It is also why a package that ships none
            // is refused here rather than admitted and failed at encode two
            // frames later -- the two sites agree on when a text prompt is
            // encodable, so the gate is the first thing to say so.
            GeneratePrompt::Text(text) => {
                let tokenizer = self.workflow.package_tokenizer().context(
                    "this package declares a prompt_tokens input but ships no tokenizer, so a \
                     text prompt cannot be encoded for it; supply token ids instead",
                )?;
                tokenizer
                    .encode(text)
                    .map(|ids| ids.len())
                    .map_err(|e| anyhow::anyhow!("Failed to tokenize prompt: {e}"))
            }
        }
    }

    /// Access the engine-owned Resource Governor handle.
    pub fn governor(&self) -> &EngineResourceGovernor {
        &self.governor
    }

    /// Convenience snapshot of configured and live resource state.
    pub fn resource_snapshot(&self) -> GovernorSnapshot {
        self.governor().snapshot()
    }

    /// Bytes by which the device memory ledger exceeds its live ceiling.
    pub fn device_oversubscribed_bytes(&self) -> u64 {
        self.governor().device_oversubscribed_bytes()
    }

    /// Static weight placement computed from `device_policy` at model load.
    pub fn weight_placement_report(&self) -> Option<&WeightPlacementReport> {
        #[cfg(feature = "native-backend")]
        {
            self.weight_placement.as_ref()
        }
        #[cfg(not(feature = "native-backend"))]
        {
            None
        }
    }

    pub fn memory_strategy_plan(&self) -> &MemoryStrategyPlan {
        &self.memory_strategy_plan
    }

    /// Change the live VRAM ceiling when runtime overrides are enabled.
    pub fn set_vram_limit(
        &self,
        limit: ResourceLimit,
    ) -> Result<GovernorReconfigureOutcome, EngineGovernorError> {
        self.governor().set_vram_limit(limit)
    }

    /// Cumulative KV page activity: allocations, frees, and evictions.
    ///
    /// Evictions or allocation failures mean the KV pool is under pressure,
    /// which no per-token latency figure explains on its own.
    /// What the KV page pool is holding right now.
    pub fn page_usage(&self) -> nxrt_kv::PageUsage {
        self.kv_cache.page_table.usage()
    }

    pub fn page_stats(&self) -> nxrt_kv::PageStats {
        self.kv_cache.page_table.stats()
    }

    /// Attach a lock-free mirror of the KV pool's aggregate state.
    ///
    /// [`page_usage`](Self::page_usage) cannot serve a live monitor: it is
    /// `O(pages)` and allocates, and reaching it requires `&self` on an engine
    /// that is mutably borrowed for the whole of a generation. The mirror is
    /// updated incrementally at the pool's mutation sites and read from any
    /// thread, so a reader can observe the pool *during* generation, which is
    /// the only time paged-KV behaviour is worth watching.
    ///
    /// Returns `false` when this engine's KV cannot page, so a caller can
    /// report the numbers as not-applicable rather than presenting a pool that
    /// will never move as one that is merely idle. The pool is attached either
    /// way: its capacity is a real number, and a client that knows the
    /// mechanism is inactive can still show it truthfully.
    ///
    /// A caller must not infer this from the *absence* of some other
    /// capability. See [`pages_kv`](Self::pages_kv).
    pub fn attach_kv_telemetry(&mut self, telemetry: std::sync::Arc<nxrt_kv::KvTelemetry>) -> bool {
        self.kv_cache.page_table.attach_telemetry(telemetry);
        self.pages_kv()
    }

    /// Whether this engine's KV cache can actually hold paged tensors.
    ///
    /// Both halves are required and neither implies the other: an engine can
    /// own a KV model while its page table carries no tensor storage, in which
    /// case the page table is bookkeeping the decoder never consults.
    ///
    /// Do not derive this from the absence of another capability. A pool that
    /// reports a non-zero capacity is not thereby in use, which is exactly the
    /// reading that makes an inactive mechanism look active.
    pub fn pages_kv(&self) -> bool {
        self.kv_model.is_some() && self.kv_cache.page_table.tensor_config.is_some()
    }

    /// External KV connector activity from the most recent generation.
    ///
    /// Reflects lookups, would-be prefix extensions, tokens actually fetched and
    /// injected (K4 materialization), and chunk stores. Returns
    /// [`ConnectorStats::default`] when no connector is configured.
    pub fn last_connector_stats(&self) -> ConnectorStats {
        self.connector.stats().clone()
    }

    #[cfg(feature = "native-backend")]
    pub fn recurrent_prefix_cache_stats(&self) -> RecurrentPrefixCacheStats {
        self.native_recurrent_prefix_stats
    }

    /// Generate the middle text for a fill-in-the-middle request.
    pub fn generate_fim(
        &mut self,
        prefix: impl AsRef<str>,
        suffix: impl AsRef<str>,
        options: GenerateOptions,
    ) -> anyhow::Result<GenerateResult> {
        let fim_config = self
            .fim_config
            .clone()
            .context("model tokenizer_config.json does not declare recognized FIM tokens")?;
        self.generate_fim_with_config(prefix, suffix, options, &fim_config)
    }

    /// Generate the middle text using an explicit fill-in-the-middle configuration.
    pub fn generate_fim_with_config(
        &mut self,
        prefix: impl AsRef<str>,
        suffix: impl AsRef<str>,
        options: GenerateOptions,
        fim_config: &FimConfig,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_fim_with_config_and_callbacks(
            prefix, suffix, options, fim_config, None, None, None,
        )
    }

    /// Generate FIM text and notify the caller immediately after scheduler admission.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_fim_with_config_and_callbacks(
        &mut self,
        prefix: impl AsRef<str>,
        suffix: impl AsRef<str>,
        options: GenerateOptions,
        fim_config: &FimConfig,
        control: Option<crate::pipeline::GenerationControl>,
        admission_callback: Option<&mut dyn FnMut()>,
        token_callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        let prompt = fim_config.format_prompt(prefix.as_ref(), suffix.as_ref());
        let mut request = GenerateRequest::new(prompt);
        request.options = options;
        self.generate_fim_request_with_config_and_callbacks(
            request,
            fim_config,
            control,
            admission_callback,
            token_callback,
        )
    }

    /// Execute a completely prepared FIM prompt, preserving its exact token IDs
    /// for native HTTP prompt accounting and actual execution.
    pub fn generate_fim_request_with_config_and_callbacks(
        &mut self,
        mut request: GenerateRequest,
        fim_config: &FimConfig,
        control: Option<crate::pipeline::GenerationControl>,
        admission_callback: Option<&mut dyn FnMut()>,
        token_callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        request.options = self.fim_options(fim_config, request.options)?;
        self.generate_with_tool_policy_callbacks(
            request,
            ToolCallPolicy::Disabled,
            control,
            admission_callback,
            token_callback,
        )
    }

    /// Generate text and optionally stream each generated token to `callback`.
    pub fn generate_with_callback(
        &mut self,
        request: GenerateRequest,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_with_callbacks(request, None, callback)
    }

    /// Generate text, notifying `admission_callback` after scheduler admission
    /// and before backend execution, then streaming tokens to `token_callback`.
    /// This notification is scheduler acceptance, not proof that every deferred
    /// workspace demand has been admitted; execution failures still abort the turn.
    pub fn generate_with_callbacks(
        &mut self,
        request: GenerateRequest,
        admission_callback: Option<&mut dyn FnMut()>,
        token_callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_with_tool_policy_callbacks(
            request,
            ToolCallPolicy::Disabled,
            None,
            admission_callback,
            token_callback,
        )
    }

    /// Generate with a transport-neutral tool-call policy.
    ///
    /// When enabled, token callbacks are commit-only: protocol parsing and
    /// request-policy validation complete inside the semantic transaction
    /// before any generated output is delivered.
    /// An optional control aborts provisional execution at workflow boundaries
    /// and races semantic commit through the decoder's existing transaction.
    pub fn generate_with_tool_policy_callbacks(
        &mut self,
        request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        control: Option<crate::pipeline::GenerationControl>,
        admission_callback: Option<&mut dyn FnMut()>,
        token_callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        #[cfg(feature = "native-backend")]
        self.require_nonresident_decoder("stateless generation")?;
        let _decoded_text_control = crate::decoded_text_control::bind(control.as_ref());
        self.require_workflow_execution_admitted()?;
        #[cfg(feature = "native-backend")]
        if let Some(generate) = self.external_kv_request.clone() {
            anyhow::ensure!(
                !tool_call_policy.observes_output(),
                "external KV generation requires tool-call interpretation to be disabled"
            );
            return generate(
                self,
                request,
                control.as_ref(),
                admission_callback,
                token_callback,
            );
        }
        self.validate_adapter_request(&request.options)?;
        self.admit_stateful_ngram_request(&request.options)?;
        // Resolve the exact protocol and request policy before a cold path can
        // allocate its short-lived session or admit scheduler state.
        let _ = self.resolve_tool_call_protocol(&tool_call_policy)?;
        // One entry point, one interpreter, one declared loop. What varies is
        // whether this runtime holds the fused decode session that implements
        // the package's declared `autoregressive-decode` step. Without one, the
        // interpreter invokes every declared component from the artifact the
        // package names — the same loop, the same emits, the same stop.
        if !self.holds_decode_core() {
            let mut request = crate::pipeline::PipelineGenerateRequest::new(request)
                .with_tool_call_policy(tool_call_policy);
            request.generation_control = control;
            return self.generate_with_pipeline_callbacks(
                request,
                admission_callback,
                token_callback,
            );
        }
        #[cfg(feature = "native-backend")]
        if self.decode_backend == EngineDecodeBackend::Native {
            // Every supported Native proposer participates in the prepared
            // session transaction. Merely specifying a mode (including None)
            // must not discard its owned target prefix; only an explicit cold
            // request chooses the full-prompt cold execution path.
            if request.options.cold_start {
                return self.generate_native_cold_with_callback(
                    request,
                    tool_call_policy,
                    control.as_ref(),
                    admission_callback,
                    token_callback,
                );
            }
            let session_id = self.default_native_session()?;
            return self.generate_native_in_session_with_callbacks(
                NativeSessionTarget::CachedRequest(session_id),
                request,
                tool_call_policy,
                control.as_ref(),
                admission_callback,
                token_callback,
            );
        }
        if !generate_uses_scheduler(self.decode_backend) {
            #[cfg(not(feature = "native-backend"))]
            {
                return self.generate_native_cold_with_callback(
                    request,
                    tool_call_policy,
                    control.as_ref(),
                    admission_callback,
                    token_callback,
                );
            }
        }

        let session_id = self.create_session()?;
        let mut result = self.generate_in_session_with_priority_and_callback(
            session_id,
            request,
            Priority::Normal,
            None,
            tool_call_policy,
            control,
            admission_callback,
            token_callback,
        );
        if let (Ok(result), Some(state)) = (&mut result, self.sessions.get(&session_id)) {
            result.retained_cache_tokens =
                retained_prefix_cache_tokens(&mut self.prefix_cache, &state.tokens);
        }
        let close_result = self.close_session(session_id);
        match (result, close_result) {
            (Ok(result), Ok(())) => Ok(result),
            (Err(error), _) => Err(error),
            (Ok(_), Err(error)) => Err(error),
        }
    }

    /// Generate through the ordinary Engine surface with a request-scoped
    /// cancellation authority and transaction checkpoints.
    pub fn generate_with_control_callbacks(
        &mut self,
        request: GenerateRequest,
        control: crate::pipeline::GenerationControl,
        admission_callback: Option<&mut dyn FnMut()>,
        token_callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_with_tool_policy_callbacks(
            request,
            ToolCallPolicy::Disabled,
            Some(control),
            admission_callback,
            token_callback,
        )
    }

    /// Generate text in a persistent session, reusing the session's accumulated KV state.
    pub fn generate_in_session(
        &mut self,
        session_id: SessionId,
        request: GenerateRequest,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_in_session_with_callback(session_id, request, None)
    }

    /// Generate text in a persistent session with an explicit scheduler priority.
    pub fn generate_in_session_with_priority(
        &mut self,
        session_id: SessionId,
        request: GenerateRequest,
        priority: Priority,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_in_session_with_priority_and_callback(
            session_id,
            request,
            priority,
            None,
            ToolCallPolicy::Disabled,
            None,
            None,
            None,
        )
    }

    /// Generate text in a persistent session and optionally stream generated tokens.
    pub fn generate_in_session_with_callback(
        &mut self,
        session_id: SessionId,
        request: GenerateRequest,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_in_session_with_priority_and_callback(
            session_id,
            request,
            Priority::Normal,
            None,
            ToolCallPolicy::Disabled,
            None,
            None,
            callback,
        )
    }

    /// Generate in a persistent session with an explicit admission notification.
    pub fn generate_in_session_with_callbacks(
        &mut self,
        session_id: SessionId,
        request: GenerateRequest,
        admission_callback: Option<&mut dyn FnMut()>,
        token_callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_in_session_with_tool_policy_callbacks(
            session_id,
            request,
            ToolCallPolicy::Disabled,
            None,
            admission_callback,
            token_callback,
        )
    }

    /// Continue a session with transport-neutral tool-call observation.
    pub fn generate_in_session_with_tool_policy_callbacks(
        &mut self,
        session_id: SessionId,
        request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        control: Option<crate::pipeline::GenerationControl>,
        admission_callback: Option<&mut dyn FnMut()>,
        token_callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_in_session_with_priority_and_callback(
            session_id,
            request,
            Priority::Normal,
            None,
            tool_call_policy,
            control,
            admission_callback,
            token_callback,
        )
    }

    /// Continue a session with request-scoped
    /// cancellation and transaction checkpoints.
    pub fn generate_in_session_with_control_callbacks(
        &mut self,
        session_id: SessionId,
        request: GenerateRequest,
        control: crate::pipeline::GenerationControl,
        admission_callback: Option<&mut dyn FnMut()>,
        token_callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_in_session_with_tool_policy_callbacks(
            session_id,
            request,
            ToolCallPolicy::Disabled,
            Some(control),
            admission_callback,
            token_callback,
        )
    }

    /// Generate text in a persistent session using a caller-supplied [`Sampler`].
    ///
    /// The custom sampler replaces the built-in greedy/categorical token
    /// selection while the full logit-processor chain (temperature, top-k,
    /// top-p, penalties, constraints, …) still runs first. This is the Rust
    /// extension seam that the C ABI ([`crate::capi`]) plugs foreign samplers
    /// into. The device greedy fast path is bypassed so the sampler always sees
    /// the processed logits.
    pub fn generate_in_session_with_sampler(
        &mut self,
        session_id: SessionId,
        request: GenerateRequest,
        sampler: Box<dyn Sampler>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_in_session_with_priority_and_callback(
            session_id,
            request,
            Priority::Normal,
            Some(sampler),
            ToolCallPolicy::Disabled,
            None,
            None,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_in_session_with_priority_and_callback(
        &mut self,
        session_id: SessionId,
        request: GenerateRequest,
        priority: Priority,
        mut custom_sampler: Option<Box<dyn Sampler>>,
        tool_call_policy: ToolCallPolicy,
        control: Option<crate::pipeline::GenerationControl>,
        mut admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        let _decoded_text_control = crate::decoded_text_control::bind(control.as_ref());
        self.require_workflow_execution_admitted()?;
        self.validate_adapter_request(&request.options)?;
        self.admit_stateful_ngram_request(&request.options)?;
        anyhow::ensure!(
            self.supports_adapter_sessions(),
            "adapter requests cannot reuse session-scoped tensors beyond replayed token history; send the full conversation as a stateless request"
        );
        // A package with no decode core keeps its conversation in the
        // session-scoped cells its workflow declares. Routing here rather than
        // in one of the wrappers above is what makes every `generate_in_session`
        // variant reach it — a caller that picked the priority form should not
        // get a different answer about whether sessions exist.
        if !self.holds_decode_core() {
            anyhow::ensure!(
                custom_sampler.is_none(),
                "a package whose components the interpreter invokes declares its sampler; a \
                 caller-supplied one would replace a step the package states in its own graph"
            );
            let mut request = crate::pipeline::PipelineGenerateRequest::new(request)
                .with_tool_call_policy(tool_call_policy);
            request.generation_control = control;
            return self.generate_in_workflow_session(
                session_id,
                request,
                admission_callback,
                callback,
            );
        }
        #[cfg(feature = "native-backend")]
        if self.decode_backend == EngineDecodeBackend::Native {
            if priority != Priority::Normal {
                anyhow::bail!("native backend does not support prioritized session generation");
            }
            if custom_sampler.is_some() {
                anyhow::bail!("custom samplers are not supported on the native backend");
            }
            return self.generate_native_in_session_with_callbacks(
                NativeSessionTarget::Conversation(session_id),
                request,
                tool_call_policy,
                control.as_ref(),
                admission_callback,
                callback,
            );
        }

        request.options.validate()?;
        let mut options = request.options.clone();
        self.apply_eos_defaults(&mut options)?;
        let prompt_tokens = self.tokenize_prompt(&request.prompt)?;
        if prompt_tokens.is_empty() {
            anyhow::bail!("prompt must contain at least one token");
        }
        if !self.sessions.contains_key(&session_id) {
            anyhow::bail!("session {session_id} not found");
        }

        let prompt_positions = match options.session_prompt_mode {
            crate::SessionPromptMode::Full => prompt_tokens.len(),
            crate::SessionPromptMode::Append => self.sessions[&session_id]
                .tokens
                .len()
                .checked_add(prompt_tokens.len())
                .context("Append session prompt token count overflows")?,
        };
        self.apply_generation_context_limit(prompt_positions, &mut options)?;
        let max_context = self.max_context_for_request(&options);
        let chain = self
            .build_governed_processor_chain(
                &mut options,
                custom_sampler.is_some(),
                crate::text_execution::TextExecutionDemand::IfProjected,
                &tool_call_policy,
            )?
            .with_channel_delivery(crate::text_publication::ChannelDelivery::CommitOnly);
        let mut tool_observer =
            self.tool_call_observer(&tool_call_policy, &options, chain.text_execution())?;

        let scheduled = self.admit_generate_request_with_scheduler(
            session_id,
            match options.session_prompt_mode {
                crate::SessionPromptMode::Full => prompt_tokens.len(),
                crate::SessionPromptMode::Append => self.sessions[&session_id]
                    .tokens
                    .len()
                    .checked_add(prompt_tokens.len())
                    .context("Append session prompt token count overflows")?,
            },
            options.max_new_tokens,
            priority,
        )?;
        let budget_cap = scheduled.budget_cap.map(generation_budget_cap);
        options.max_new_tokens = scheduled.max_tokens;
        if let Some(callback) = admission_callback.as_mut() {
            callback();
        }

        let Some(mut state) = self.sessions.remove(&session_id) else {
            self.scheduler.complete(session_id);
            anyhow::bail!("session {session_id} not found");
        };
        let mut turn = match DecoderTurnParticipant::admit(
            self.workflow.next_turn_transaction_id(),
            &mut state,
            self.last_speculative_stats,
            self.connector.stats().clone(),
        ) {
            Ok(turn) => turn,
            Err(error) => {
                self.sessions.insert(session_id, state);
                self.scheduler.complete(session_id);
                return Err(error);
            }
        };
        self.last_speculative_stats = SpeculativeStats::default();

        let record_timings = callback.is_some();
        let mut token_timings = Vec::new();
        let mut record_token = |token: crate::config::GenerateToken| -> anyhow::Result<()> {
            token_timings
                .try_reserve(1)
                .context("failed to reserve a committed token timing entry")?;
            token_timings.push((token.token_id, token.timings));
            Ok(())
        };
        let result = (|| -> anyhow::Result<GenerateResult> {
            if let Some(control) = &control {
                control.check(crate::pipeline::GenerationBoundary::BeforeWorkflowNode)?;
            }
            let prefix_cache_hit_len = if options.session_prompt_mode == crate::SessionPromptMode::Full {
                turn.protect_full_prompt(self, session_id, &mut state, &prompt_tokens)?;
                self.prepare_full_session_prompt(session_id, &mut state, &prompt_tokens)?
            } else if options.cold_start && state.tokens.is_empty() {
                if self.connector.is_active() {
                    self.connector.reset_stats();
                }
                state.tokens.extend_from_slice(&prompt_tokens);
                0
            } else {
                self.prepare_session_prefix(session_id, &mut state, &prompt_tokens)?
            };
            let mut loop_state =
                DecodeLoopState::new(prefix_cache_hit_len, options.seed, options.top_logprobs,chain.allocation_scope().clone());
            let has_custom_sampler = custom_sampler.is_some();
            loop_state.custom_sampler = custom_sampler.take();

            if tool_observer.is_none()
                && self.should_use_speculative(&options)
                && !has_custom_sampler
            {
                return self.generate_speculative_loop(crate::speculative::SpeculativeLoopState {
                    control: control.as_ref(),
                    session_id,
                    state: &mut state,
                    options: &options,
                    chain: &chain,
                    max_context,
                    prefix_cache_hit_len,
                    generated_tokens: &mut loop_state.generated_tokens,
                    generated_text: &mut loop_state.generated_text,
                    text_decoder: &mut loop_state.text_decoder,
                    publication: &mut loop_state.publication,
                    generated_logprobs: &mut loop_state.logprobs,
                    rng: &mut loop_state.rng,
                    callback: None,
                });
            }

            // Borrow the tokenizer and the canonical workflow before the
            // disjoint mutable borrows below: the decode backend takes
            // `&mut self.kv_cache` / `&mut self.scheduler`, so a later `&self`
            // accessor call would overlap.
            let tokenizer = self
                .tokenizer
                .as_ref()
                .context("this package declares no tokenizer, so it cannot decode text")?;
            let runtime = &*self.workflow;
            let mut backend = SessionDecodeLoopBackend {
                session: self
                    .session
                    .as_deref()
                    .ok_or_else(|| anyhow::anyhow!(MISSING_ORT_SESSION))?,
                kv_model: self.kv_model.as_ref(),
                kv_cache: &mut self.kv_cache,
                scheduler: &mut self.scheduler,
                session_id,
                state: &mut state,
            };
            // Every generated token comes out of the interpreter walking the
            // package's declared loop. The backend below is the executor the
            // interpreter routes the declared `autoregressive-decode` step to
            // -- one forward pass, KV stays its business -- and the token
            // policy beside it is the single sampling/stopping implementation,
            // shared with every other package.
            crate::pipeline::generation::generate_with_decode_core_and_staged_observer(
                runtime,
                &mut backend,
                &mut loop_state,
                &prompt_tokens,
                crate::pipeline::generation::GenerationRequest {
                    control: control.as_ref(),
                    options: &options,
                    chain: &chain,
                    tokenizer,
                    max_context,
                },
                tool_observer.as_mut(),
                if record_timings { Some(&mut record_token) } else { None },

                None,
            )
        })()
        .and_then(|mut result| {
            if record_timings && result.timings.is_some() {
                anyhow::ensure!(token_timings.len() == result.token_ids.len()
                    && token_timings.iter().zip(&result.token_ids).all(|((id,_),expected)| id == expected),
                    "decoder timing journal does not match the generated token stream; refusing to commit divergent measurements");
            }
            if !exceeded_context_limit(state.tokens.len(), max_context) {
                self.ensure_generated_kv_current(session_id, &mut state, result.token_ids.len())?;
            }
            result.budget_cap = budget_cap;
            result.retained_cache_tokens = if self.kv_model.is_some() {
                state.kv_token_count
            } else {
                0
            };
            if let Some(control) = &control {
                control.require_commit()?;
            }
            Ok(result)
        });
        let result = result.and_then(|result| {
            // This public path delivers only after the outer decoder turn
            // commits, including requests with a timing-only inner callback.
            crate::text_publication::validate_channel_fragments(&result)?;
            let fragments = callback
                .as_ref()
                .map(|_| {
                    crate::canonical_decode_bound::fragments(
                        Some(self.require_tokenizer()?),
                        result.token_ids.clone(),
                        &result.preserved_tokens,
                        crate::publication_decoder::PublicationContext::scoped(
                            &self.processor_allocation_scope()?,
                        ),
                    )
                })
                .transpose()?;
            Ok((result, fragments))
        });
        let mut ctx = (self, Some(state));
        super::turn_lifecycle::resolve_turn(
            "decoder",
            &mut ctx,
            turn,
            control.as_ref(),
            result,
            |(engine, _), turn, (result, fragments)| {
                let _outcome = turn.commit(engine)?;
                Ok((result, fragments))
            },
            |(engine, state), _| {
                let state = state.as_ref().expect("admitted decoder session state");
                if !exceeded_context_limit(state.tokens.len(), max_context)
                    && let Err(error) =
                        engine.insert_cached_prefixes(session_id, state, prompt_tokens.len())
                {
                    tracing::debug!(
                        %error,
                        "committed decoder turn could not publish optional prefix-cache state"
                    );
                }
                Ok(())
            },
            |(engine, state), turn, reason| {
                let state = state.as_mut().expect("admitted decoder session state");
                turn.abort(engine, session_id, state, reason).map(|_| ())
            },
            |(engine, state)| {
                if let Some(state) = state.take() {
                    engine.sessions.insert(session_id, state);
                }
                engine.scheduler.complete(session_id);
            },
            |fragments, result| {
                DecoderTurnParticipant::publish_committed_tokens(
                    fragments.as_ref(),
                    result,
                    &token_timings,
                    callback,
                )
            },
        )
    }

    /// Drive a set of already-arrived prioritized requests to completion.
    ///
    /// This is the Phase 3 engine-facing scheduler drive API. It runs one
    /// sequence at a time for now, but honors priority ordering and scheduler
    /// preemption decisions while preserving session decode state and KV in place.
    pub fn drive_prioritized_requests(
        &mut self,
        requests: Vec<PrioritizedGenerateRequest>,
    ) -> anyhow::Result<Vec<PrioritizedGenerateResult>> {
        let arrivals = requests
            .into_iter()
            .map(|request| ScheduledGenerateArrival {
                arrival_step: 0,
                request,
            })
            .collect();
        self.drive_prioritized_arrivals(arrivals)
    }

    /// Drive prioritized requests that arrive after specific generated-token steps.
    ///
    /// This lets async server code drain newly-arrived requests between scheduler
    /// iterations. Preemption is swap-style: active `EngineSession` state, ORT past
    /// tensors, and mirrored paged KV stay owned by the engine and are resumed
    /// without recomputation.
    pub fn drive_prioritized_arrivals(
        &mut self,
        mut arrivals: Vec<ScheduledGenerateArrival>,
    ) -> anyhow::Result<Vec<PrioritizedGenerateResult>> {
        self.require_ort_backend("prioritized request scheduling")?;
        arrivals.sort_by_key(|arrival| arrival.arrival_step);
        let total_requests = arrivals.len();
        let mut next_arrival = 0;
        let mut generated_steps = 0;
        let mut active: HashMap<SessionId, Box<ActiveGenerate>> = HashMap::new();
        let mut results = Vec::with_capacity(total_requests);

        while results.len() < total_requests {
            while next_arrival < arrivals.len()
                && arrivals[next_arrival].arrival_step <= generated_steps
            {
                let arrival = arrivals[next_arrival].clone();
                next_arrival += 1;
                let active_request = match self.prepare_active_generate(arrival.request.clone()) {
                    Ok(active) => active,
                    Err(error)
                        if error
                            .downcast_ref::<crate::pipeline::PerTokenCursorIneligible>()
                            .is_some() =>
                    {
                        let result = self
                            .generate_in_session_with_priority_and_callback(
                                arrival.request.session_id,
                                arrival.request.request,
                                arrival.request.priority,
                                None,
                                ToolCallPolicy::Disabled,
                                None,
                                None,
                                None,
                            )
                            .context(
                                "the prioritized cursor declined a valid topology and generic \
                                 workflow execution failed",
                            )?;
                        generated_steps += result.token_ids.len();
                        results.push(PrioritizedGenerateResult {
                            session_id: arrival.request.session_id,
                            result,
                        });
                        continue;
                    }
                    Err(error) => return Err(error),
                };
                if active
                    .insert(active_request.session_id, active_request)
                    .is_some()
                {
                    anyhow::bail!("session already has an active generation request");
                }
            }

            if results.len() == total_requests {
                break;
            }

            let decision = self.scheduler.schedule();
            self.execute_kv_movement(&decision)?;
            let mut runnable = Vec::new();
            for seq in decision
                .prefill
                .iter()
                .chain(decision.swap_in.iter())
                .chain(decision.decode.iter())
            {
                if !decision.preempt.contains(seq) && !runnable.contains(seq) {
                    runnable.push(*seq);
                }
            }

            if runnable.is_empty() {
                if next_arrival < arrivals.len() {
                    generated_steps = arrivals[next_arrival].arrival_step;
                    continue;
                }
                anyhow::bail!("scheduler made no runnable decision with active requests remaining");
            }

            for session_id in runnable {
                let mut active_request = active.remove(&session_id).with_context(|| {
                    format!("active request for session {session_id} not found")
                })?;
                if let Some(max_tokens) = self.scheduler.running_max_tokens(session_id) {
                    active_request.budget_cap = self
                        .scheduler
                        .running_budget_cap(session_id)
                        .map(generation_budget_cap);
                    active_request.options.max_new_tokens = max_tokens;
                }
                let step_result = match self.step_active_generate(&mut active_request) {
                    Ok(result) => result,
                    Err(error) => {
                        let rollback = active_request.turn.abort(
                            self,
                            session_id,
                            &mut active_request.state,
                            crate::pipeline::TurnAbortReason::ExecutionFailure,
                        );
                        self.sessions.insert(session_id, active_request.state);
                        self.scheduler.complete(session_id);
                        return match rollback {
                            Ok(_) => Err(error),
                            Err(rollback) => Err(error.context(format!(
                                "atomic prioritized turn failed and its baseline restoration \
                                 also failed: {rollback:#}"
                            ))),
                        };
                    }
                };
                generated_steps += 1;
                if let Some(mut result) = step_result {
                    let session_id = active_request.session_id;
                    result.retained_cache_tokens = self.finish_active_generate(active_request)?;
                    results.push(PrioritizedGenerateResult { session_id, result });
                } else {
                    active.insert(session_id, active_request);
                }
            }
        }

        Ok(results)
    }

    /// Execute the KV-cache movement a scheduler decision calls for.
    ///
    /// This is the engine-side counterpart to the scheduler's preemption
    /// bookkeeping: a `ScheduleDecision::preempt` entry evicts that sequence's
    /// paged KV off the hot tier (freeing residency for higher-priority work),
    /// and a `ScheduleDecision::swap_in` entry restores it before the sequence
    /// runs again. Each sequence movement stages destination stores before
    /// publication and preserves page identity and bytes (see
    /// [`PagedKvCache::preempt_sequence`]).
    ///
    /// When the scheduler emits neither preemption nor swap-in (the common
    /// single-sequence / no-pressure path) this is a no-op, keeping normal
    /// decoding behavior-identical.
    fn execute_kv_movement(&mut self, decision: &ScheduleDecision) -> anyhow::Result<()> {
        for seq in &decision.preempt {
            self.kv_cache
                .preempt_sequence(*seq)
                .map_err(|e| anyhow::anyhow!("failed to preempt KV for sequence {seq}: {e}"))?;
        }
        for seq in &decision.swap_in {
            self.kv_cache
                .restore_sequence(*seq)
                .map_err(|e| anyhow::anyhow!("failed to restore KV for sequence {seq}: {e}"))?;
        }
        Ok(())
    }
}

mod sessions;
use sessions::SessionDecodeLoopBackend;
#[cfg(any(feature = "native-backend", test))]
use sessions::normalize_session_prompt;

// ─── Native session shims and implementation ────────────────────────────────

#[cfg(feature = "native-backend")]
mod native_request;
#[cfg(feature = "native-backend")]
mod native_stream;

#[cfg(feature = "native-backend")]
mod native_entry;

#[cfg(test)]
mod policy_tests;
#[cfg(test)]
mod tests;
