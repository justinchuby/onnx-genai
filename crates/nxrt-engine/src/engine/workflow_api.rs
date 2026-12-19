//! The one runtime's workflow surface.
//!
//! [`Engine`] is the single generation runtime. When the loaded package declares
//! `pipeline.workflow`, its interpreter state lives in `Engine::workflow` and
//! every operation below is served from there; when the package declares a bare
//! decoder, the same operations are served by the decode core.
//!
//! This is what removes the caller-side split. A server, CLI, C ABI, or
//! benchmark used to have to know *which* of two runtime types it held and
//! branch on it — `handle.pipeline`, `EngineBackend::{Single,Pipeline}`,
//! `EngineDriver::start` vs `start_pipeline`. Now there is one type, one
//! constructor family, and one method per operation that resolves the package's
//! own declaration internally.

use anyhow::Context as _;
use nxrt_ort::PipelineModels;

use crate::config::{GenerateResult, GenerateTokenCallback};
use crate::engine::Engine;
use crate::pipeline::{
    PipelineGenerateRequest, PipelineOutputs, PipelineTensors, WorkflowExecutionPlan,
    WorkflowPerformanceDiagnostic, WorkflowRuntime,
};

impl Engine {
    #[cfg(feature = "native-backend")]
    fn take_native_pipeline_request_inputs(
        &self,
        request: &mut PipelineGenerateRequest,
    ) -> anyhow::Result<Option<crate::native_decode::NativeRequestInputValues>> {
        if !self.has_native_decode_session()
            || request.inputs.is_empty()
            || !request.component_overrides.is_empty()
        {
            return Ok(None);
        }
        let Some(ports) = native_request_input_ports(
            self.workflow.workflow_spec(),
            &request
                .inputs
                .keys()
                .map(String::as_str)
                .collect::<Vec<_>>(),
        )?
        else {
            return Ok(None);
        };
        let mut inputs = std::collections::HashMap::new();
        for (source, destinations) in ports {
            let value = request.inputs.remove(&source).with_context(|| {
                format!(
                    "request tensor '{source}' disappeared while binding declared decoder ports"
                )
            })?;
            if destinations.len() == 1 {
                inputs.insert(
                    destinations.into_iter().next().expect("one declared port"),
                    value,
                );
                continue;
            }
            // Value's existing no-copy alias API requires Arc ownership. These
            // aliases stay on this physical owner thread; Arc does not assert
            // Send/Sync or permit an implicit cross-thread transfer.
            #[allow(clippy::arc_with_non_send_sync)]
            let owner = std::sync::Arc::new(value);
            let shape = owner.shape().to_vec();
            for port in destinations {
                let alias = nxrt_model_io::Value::alias_from_shared_owner(
                    std::sync::Arc::clone(&owner),
                    &shape,
                )
                .with_context(|| {
                    format!("retain request tensor '{source}' for decoder port '{port}'")
                })?;
                inputs.insert(port, alias);
            }
        }
        anyhow::ensure!(
            request.inputs.is_empty(),
            "not all supplied workflow request tensors were resolved to decoder ports; keep all public input edges explicit"
        );
        Ok(Some(
            crate::native_decode::NativeRequestInputValues::from_pipeline_values(inputs)?,
        ))
    }
    /// Resolve tensor-bearing streaming requests through the same declared
    /// decoder edges as buffered requests. Native output uses the reserved
    /// batch sink; interpreted workflows retain whole-turn publication.
    #[cfg(feature = "native-backend")]
    pub fn generate_with_pipeline_stream_callbacks(
        &mut self,
        mut request: PipelineGenerateRequest,
        on_admitted: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
        sink: &mut dyn crate::TokenBatchSink,
    ) -> anyhow::Result<GenerateResult> {
        self.require_nonresident_decoder("pipeline streaming")?;
        let values = self.take_native_pipeline_request_inputs(&mut request)?;
        let native = self.has_native_decode_session()
            && request.inputs.is_empty()
            && request.component_overrides.is_empty();
        if !native {
            return self.generate_with_pipeline_tool_policy_callbacks(
                request,
                on_admitted,
                callback,
            );
        }
        let authority = request
            .generation_control
            .take()
            .unwrap_or_default()
            .into_streaming()?;
        let session = request.session_id.as_deref().and_then(|id| id.parse().ok());
        let run = |engine: &mut Engine| {
            engine.generate_committed_batches_with_tool_policy_sink(
                session,
                request.request,
                request.tool_call_policy,
                authority,
                on_admitted,
                sink,
            )
        };
        match values {
            Some(values) => self.with_native_request_inputs(&values, run),
            None => run(self),
        }
    }
    /// Defense-in-depth for public entries on an already-built runtime.
    ///
    /// Runtime construction is the canonical admission boundary. This reads
    /// the same stored typed decision; it never reclassifies metadata.
    pub(crate) fn require_workflow_execution_admitted(&self) -> anyhow::Result<()> {
        self.reject_unbound_windowed_image()?;
        self.workflow.require_execution_admitted()
    }

    fn reject_unbound_windowed_image(&self) -> anyhow::Result<()> {
        #[cfg(feature = "native-backend")]
        anyhow::ensure!(
            self._prepared_model
                .as_ref()
                .and_then(|model| model.import())
                .is_none_or(|imported| imported.windowed_image.is_none()),
            "windowed CPU worker does not accept application workflow inputs or ordinary generation; use generate_windowed_cpu for an Engine-bound request"
        );
        Ok(())
    }

    fn reject_candidate_tree_raw_workflow_api(&self, operation: &str) -> anyhow::Result<()> {
        self.reject_unbound_windowed_image()?;
        self.workflow.reject_candidate_tree_raw_execution(operation)
    }

    fn reject_dflash_raw_workflow_api(&self, operation: &str) -> anyhow::Result<()> {
        self.workflow.reject_dflash_raw_execution(operation)
    }

    /// How many device→host materializations this runtime has performed.
    ///
    /// A proposal chain's per-token work is supposed to stay on the device that
    /// produced it. That is not something a throughput number diagnoses — a
    /// reintroduced copy surfaces months later as "it got slower", attributed
    /// to anything but the line responsible — so it is counted and a test holds
    /// it to zero.
    pub fn host_staging_count(&self) -> u64 {
        self.workflow.host_staging_count()
    }

    /// How many bytes this runtime has deliberately read back off a device.
    ///
    /// The companion to [`Engine::host_staging_count`]: that counts whole
    /// tensors brought down, this counts the bytes of the one path that is
    /// allowed to bring anything down — the token id a device argmax produces.
    /// Together they account for every device→host byte the interpreter can
    /// produce, so a test asserting "only token ids came back" can say so as a
    /// number rather than as a hope.
    pub fn device_readback_bytes(&self) -> u64 {
        self.workflow.device_readback_bytes()
    }

    /// How many nodes this runtime executed through each declared contract.
    ///
    /// Which algorithmic executor ran is decided by the contract a component
    /// declares, and this is the count that proves it: a package whose loop
    /// body names the autoregressive-decode step routes its nodes there, and a
    /// package whose body names none routes nothing there and runs its
    /// components from their own artifacts instead.
    pub fn contract_executions(&self) -> std::collections::BTreeMap<String, u64> {
        self.workflow.contract_executions()
    }

    /// How many times each declared component was invoked.
    ///
    /// The other half of the same question: a body that authors its sampler as
    /// an ONNX component shows that component's invocations here and no
    /// contract executions at all.
    pub fn component_invocations(&self) -> std::collections::BTreeMap<String, u64> {
        let recorded = self
            .workflow
            .workflow_performance_diagnostic()
            .last_stage_runs
            .into_iter()
            .filter_map(|(stage, runs)| {
                stage
                    .strip_prefix("component:")
                    .map(|component| (component.to_string(), runs))
            })
            .collect::<std::collections::BTreeMap<_, _>>();
        let Some(diagnostic) = self.candidate_tree_diagnostic() else {
            return recorded;
        };
        let blocks = self.workflow.last_candidate_tree_block_trace_count();
        if blocks == 0 {
            return recorded;
        }
        let runs = u64::try_from(blocks).unwrap_or(u64::MAX).saturating_mul(2);
        let mut recorded = recorded;
        recorded.insert(diagnostic.proposer, runs);
        recorded.insert(diagnostic.target, runs);
        recorded
    }

    /// How many components the package's declared workflow names.
    ///
    /// A fact about the serialized document, for diagnostics. Nothing branches
    /// on it: a caller has the same operations available whatever it says.
    pub fn workflow_component_count(&self) -> usize {
        self.workflow.workflow_spec().components.len()
    }

    /// How many of those components name an ONNX graph.
    pub fn workflow_graph_component_count(&self) -> usize {
        nxrt_metadata::classify_workflow(self.workflow.workflow_spec()).graph_component_count()
    }

    /// Whether the declared workflow contains a generation loop.
    pub fn workflow_declares_generation_loop(&self) -> bool {
        self.workflow
            .workflow_spec()
            .steps
            .iter()
            .any(|step| matches!(step, nxrt_metadata::WorkflowStep::Loop { .. }))
    }

    /// The workflow this package declares, exactly as authored.
    ///
    /// There is one workflow and it comes from the package. Nothing is
    /// synthesized, so a diagnostic that prints this is printing what the
    /// package on disk says, not a runtime reconstruction of it.
    pub fn package_workflow(&self) -> Option<&nxrt_metadata::WorkflowSpec> {
        Some(self.workflow.workflow_spec())
    }

    /// The package's workflow rendered as the document it was read from.
    pub fn package_workflow_document(&self) -> anyhow::Result<String> {
        let workflow = self
            .package_workflow()
            .context("this package declares no pipeline.workflow")?;
        serde_yaml::to_string(workflow).map_err(Into::into)
    }

    pub(crate) fn workflow_runtime(&self) -> &WorkflowRuntime {
        &self.workflow
    }

    pub(crate) fn workflow_runtime_mut(&mut self) -> &mut WorkflowRuntime {
        &mut self.workflow
    }

    /// Run this package's workflow and return its declared outputs.
    pub fn run_pipeline(
        &mut self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineTensors> {
        self.reject_candidate_tree_raw_workflow_api("Engine::run_pipeline")?;
        self.reject_dflash_raw_workflow_api("Engine::run_pipeline")?;
        let request = self.apply_pipeline_request_defaults(request)?;
        self.workflow_runtime_mut().run_pipeline(request)
    }

    /// Bind a workflow request once and execute its immutable canonical inputs
    /// repeatedly. Per-execution row selection and intermediate values remain
    /// private to [`WorkflowExecutionPlan::execute`].
    pub fn prepare_pipeline(
        &mut self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<WorkflowExecutionPlan<'_>> {
        self.reject_candidate_tree_raw_workflow_api("Engine::prepare_pipeline")?;
        self.reject_dflash_raw_workflow_api("Engine::prepare_pipeline")?;
        let request = self.apply_pipeline_request_defaults(request)?;
        WorkflowExecutionPlan::new(self.workflow_runtime(), request)
    }

    pub fn run_pipeline_outputs(
        &mut self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineOutputs> {
        self.reject_candidate_tree_raw_workflow_api("Engine::run_pipeline_outputs")?;
        self.reject_dflash_raw_workflow_api("Engine::run_pipeline_outputs")?;
        let request = self.apply_pipeline_request_defaults(request)?;
        crate::execution_metrics::uncovered_operation();
        self.workflow_runtime_mut().run_pipeline_outputs(request)
    }

    /// Execute either the root workflow (`None`) or a named sibling program
    /// declared in `pipeline.additional_workflows` (`Some(name)`), sharing the
    /// loaded component weights while preserving independent per-program state.
    pub fn run_named_pipeline_outputs(
        &mut self,
        workflow_name: Option<&str>,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineOutputs> {
        match workflow_name {
            None => self.run_pipeline_outputs(request),
            Some(name) => {
                self.reject_candidate_tree_raw_workflow_api("Engine::run_named_pipeline_outputs")?;
                self.reject_dflash_raw_workflow_api("Engine::run_named_pipeline_outputs")?;
                let request = self.apply_pipeline_request_defaults(request)?;
                crate::execution_metrics::uncovered_operation();
                self.workflow_runtime()
                    .run_named_program_outputs(name, request)
            }
        }
    }

    /// Execute an authored generation workflow and preserve its structured
    /// outputs (for example codec PCM), using the canonical request-local host.
    /// Independent policy streams require an explicit per-policy contract.
    pub fn run_generation_outputs(
        &mut self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineOutputs> {
        self.reject_candidate_tree_raw_workflow_api("Engine::run_generation_outputs")?;
        self.reject_dflash_raw_workflow_api("Engine::run_generation_outputs")?;
        let request = self.apply_pipeline_request_defaults(request)?;
        let request = self.apply_interpreted_context_limit(request)?;
        let scope = self.processor_allocation_scope()?;
        crate::pipeline::token_policy::run_structured_generation(
            self.workflow_runtime(),
            request,
            scope,
        )
    }

    /// Take the ordered workflow publications produced by the most recently
    /// committed generation on this engine worker.
    ///
    /// Publications are installed only after semantic commit. Transport
    /// delivery can therefore fail without rolling back the committed turn.
    pub fn take_committed_workflow_publications(
        &mut self,
    ) -> Vec<crate::pipeline::WorkflowOutputPublication> {
        self.workflow_runtime_mut()
            .take_committed_output_publications()
    }

    /// Consume the last committed publications once, even if encoding fails.
    /// Borrowing them during delivery lets the next Native response reuse
    /// the empty journal without retaining any payloads.
    pub fn consume_committed_workflow_publications<R>(
        &mut self,
        consume: impl FnOnce(&[crate::pipeline::WorkflowOutputPublication]) -> R,
    ) -> R {
        self.workflow_runtime_mut()
            .consume_committed_output_publications(consume)
    }

    pub fn run_pipeline_retained(
        &mut self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineTensors> {
        self.reject_candidate_tree_raw_workflow_api("Engine::run_pipeline_retained")?;
        self.reject_dflash_raw_workflow_api("Engine::run_pipeline_retained")?;
        let request = self.apply_pipeline_request_defaults(request)?;
        crate::execution_metrics::uncovered_operation();
        self.workflow_runtime_mut().run_pipeline_retained(request)
    }

    /// Generate from an explicit workflow request (application-supplied tensors).
    ///
    /// The same drive `generate` uses. A caller reaches for this when it has
    /// tensors to bind that no prompt can express — an image, an audio window,
    /// a caller-built mask — not because the package is a different kind.
    /// Generation reads one token stream from one physical lane. Use
    /// [`Self::run_pipeline_outputs`] to consume multiple lanes or named streams.
    pub fn generate_with_pipeline_request(
        &mut self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_with_pipeline_callbacks(request, None, None)
    }

    pub fn generate_with_pipeline_callbacks(
        &mut self,
        request: PipelineGenerateRequest,
        on_admitted: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.generate_with_pipeline_tool_policy_callbacks(request, on_admitted, callback)
    }

    pub fn generate_with_pipeline_tool_policy_callbacks(
        &mut self,
        request: PipelineGenerateRequest,
        mut on_admitted: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        #[cfg(feature = "native-backend")]
        self.require_nonresident_decoder("pipeline generation")?;
        #[cfg(feature = "native-backend")]
        let mut request = request;
        #[cfg(feature = "native-backend")]
        if let Some(prepared) = &self._prepared_model {
            prepared.admit_image_request(&mut request)?;
        }
        self.require_workflow_execution_admitted()?;
        self.validate_adapter_request(&request.request.options)?;
        self.admit_stateful_ngram_request(&request.request.options)?;
        anyhow::ensure!(
            request.session_id.is_none()
                || self.adapter_service().is_none()
                || self.supports_adapter_sessions(),
            "adapter requests cannot reuse session-scoped tensors beyond replayed token history; send the full conversation as a stateless request"
        );
        // Fail closed on the exact declared protocol before scheduler
        // admission, workflow session binding, or specialized driver state.
        let _ = self.resolve_tool_call_protocol(&request.tool_call_policy)?;
        // A request that binds no tensors is a prompt, and a prompt is served
        // by the ordinary entry point — which admits through the scheduler,
        // reuses a cached prefix, and routes the declared decode step to the
        // fused executor when this runtime has one. Sending it down the
        // tensor-binding path instead would quietly give up all three for a
        // request that asked for none of it.
        #[cfg(feature = "native-backend")]
        let mut request = request;
        #[cfg(feature = "native-backend")]
        if let Some(values) = self.take_native_pipeline_request_inputs(&mut request)? {
            return self.with_native_request_inputs(&values, |engine| {
                engine.generate_with_pipeline_tool_policy_callbacks(request, on_admitted, callback)
            });
        }
        #[cfg(feature = "native-backend")]
        if self.native_session.is_some()
            && self
                ._prepared_model
                .as_ref()
                .and_then(|model| model.import())
                .is_some_and(|imported| imported.paired_workflow.is_some())
        {
            return self.generate_native_pipeline_with_callbacks(request, on_admitted, callback);
        }
        let prompt_only = request.inputs.is_empty() && request.component_overrides.is_empty();
        if prompt_only && self.holds_decode_core() {
            let tool_call_policy = request.tool_call_policy.clone();
            return match request.session_id.as_deref().and_then(|id| id.parse().ok()) {
                Some(session) if self.sessions.contains_key(&session) => self
                    .generate_in_session_with_tool_policy_callbacks(
                        session,
                        request.request,
                        tool_call_policy,
                        request.generation_control,
                        on_admitted,
                        callback,
                    ),
                _ => self.generate_with_tool_policy_callbacks(
                    request.request,
                    tool_call_policy,
                    request.generation_control,
                    on_admitted,
                    callback,
                ),
            };
        }
        super::admit_stateful_ngram_backend(
            request
                .request
                .options
                .speculative_mode
                .as_ref()
                .unwrap_or(&self.speculative_mode),
            false,
        )?;
        // Everything that reaches here runs the declared workflow: a
        // no-decode-core prompt, and any request carrying tensors or component
        // overrides. All of it still shares this runtime's scheduler, and —
        // when the process configured one — its KV byte budget: components own
        // their own caches, but the byte accounting a shared budget protects is
        // shared regardless of which executor a step names. Admitting here,
        // under whichever id already names this request's conversation (a
        // continuing workflow session) or a fresh one minted for a cold call,
        // gives this branch the same "reject at the door" guarantee the
        // decode-core branch above already has instead of letting the request
        // fail deep inside node execution once a value the loop needed never
        // arrives.
        //
        // Binding a tensor used to skip all of it: the `!prompt_only` case
        // returned above this block, so the budget was enforced for
        // `generate("hello")` and not for the same prompt plus an image, and
        // `on_admitted()` fired on a path that had made no admission decision
        // to report. That callback is a promise to whoever holds the other end
        // — in the server driver it is a oneshot telling a waiting client it is
        // in — so it must be sent by a request that was admitted, not by one
        // that was never asked about.
        let scheduler_session_id = match request
            .session_id
            .as_deref()
            .and_then(|id| id.parse::<crate::config::SessionId>().ok())
        {
            Some(session_id) if self.workflow_sessions.contains_key(&session_id) => session_id,
            _ => self.workflow_session_ids.mint(),
        };
        let request = self.apply_interpreted_context_limit(request)?;
        let (budget_cap, max_new_tokens) = self.admit_interpreted_generate_request(
            scheduler_session_id,
            &request.request.prompt,
            request.request.options.max_new_tokens,
        )?;
        let mut request = request;
        request.request.options.max_new_tokens = max_new_tokens;
        let result = (|| {
            self.apply_eos_defaults(&mut request.request.options)?;
            let prepared = self.prepare_declared_workflow_generation(request)?;
            if let Some(on_admitted) = on_admitted.as_mut() {
                on_admitted();
            }
            self.run_declared_workflow_generation(prepared, callback)
        })();
        self.scheduler.complete(scheduler_session_id);
        let mut result = result?;
        result.budget_cap = budget_cap;
        Ok(result)
    }

    fn apply_interpreted_context_limit(
        &self,
        mut request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineGenerateRequest> {
        if self.context_limit.is_none() {
            return Ok(request);
        }
        // Preserve existing per-request fallback semantics unless the Engine has
        // an explicit global ceiling, then pass the resolved bound to the host.
        let prompt =
            crate::pipeline::token_policy::context_cap_prompt_len(&self.workflow, &request)?;
        self.apply_generation_context_limit(prompt, &mut request.request.options)?;
        Ok(request)
    }

    /// Tokenize a text prompt with the package's own tokenizer and run its
    /// declared workflow.
    ///
    /// A prompt is text; a workflow input declaring the `prompt_tokens` role
    /// wants ids. Encoding it here is what lets `generate("hello")` work on a
    /// package whose components the interpreter invokes — the alternative was
    /// refusing the request and telling the caller to tokenize, which is the
    /// runtime declining to do the one thing it has the tokenizer for.
    fn prepare_declared_workflow_generation(
        &self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<crate::pipeline::token_policy::PreparedWorkflowGeneration> {
        let allocation_scope = self.processor_allocation_scope()?;
        let runtime = &*self.workflow;
        let mut request = request;
        if let crate::config::GeneratePrompt::Text(text) = &request.request.prompt {
            let tokenizer = runtime.package_tokenizer().context(
                "this package declares a prompt_tokens input but ships no tokenizer, so a text                  prompt cannot be encoded for it; supply token ids instead",
            )?;
            let encoded = tokenizer
                .encode(text)
                .map_err(|error| anyhow::anyhow!("failed to encode the prompt: {error}"))?;
            request.request.prompt = crate::config::GeneratePrompt::TokenIds(encoded);
        }
        let _decoded_text_control =
            crate::decoded_text_control::bind(request.generation_control.as_ref());
        let text_execution = request
            .request
            .options
            .prepare_text_execution(
                runtime.package_tokenizer(),
                &allocation_scope,
                if request.tool_call_policy.observes_output()
                    || matches!(
                        request.request.options.constraint,
                        Some(crate::GenerateConstraint::LarkCatalog { .. })
                    )
                {
                    crate::text_execution::TextExecutionDemand::Required
                } else {
                    crate::text_execution::TextExecutionDemand::IfProjected
                },
            )
            .map_err(crate::ProcessorConfigurationError::classify)?;
        if let Some(execution) = &text_execution {
            execution
                .prepare_tool_catalog(&request.request.options, &request.tool_call_policy)
                .map_err(crate::ProcessorConfigurationError::classify)?;
        }
        let options = request.request.options.clone();
        let tokenizer = runtime.package_tokenizer();
        if !options.effective_preserved_tokens().is_empty() || options.response_projection.is_some()
        {
            options.validate_preserved_tokens(
                tokenizer.context("preserved_tokens requires a declared package tokenizer")?,
            )?;
        }

        let observer = self.tool_call_observer(
            &request.tool_call_policy,
            &request.request.options,
            text_execution.as_ref(),
        )?;
        let prepared = crate::pipeline::token_policy::prepare_workflow_generation(
            runtime,
            tokenizer,
            request,
            observer,
            allocation_scope,
            text_execution,
        )?;
        #[cfg(feature = "workflow-test-support")]
        let prepared = {
            let mut prepared = prepared;
            prepared.install_test_gate(self.workflow_selection_test_gate.clone());
            prepared
        };
        Ok(prepared)
    }

    fn run_declared_workflow_generation(
        &mut self,
        prepared: crate::pipeline::token_policy::PreparedWorkflowGeneration,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        crate::pipeline::token_policy::run_prepared_workflow_generation(
            &self.workflow,
            self.workflow.package_tokenizer(),
            prepared,
            callback,
        )
    }

    /// Encode a workflow's declared buffered-PCM16 audio output for serving.
    pub fn encode_audio_output(
        &self,
        outputs: &PipelineOutputs,
        output_name: &str,
        format: crate::pipeline::AudioOutputFormat,
    ) -> anyhow::Result<crate::pipeline::EncodedAudio> {
        self.workflow_runtime()
            .encode_audio_output(outputs, output_name, format)
    }

    pub fn models(&self) -> anyhow::Result<&PipelineModels> {
        self.reject_candidate_tree_raw_workflow_api("Engine::models")?;
        self.reject_dflash_raw_workflow_api("Engine::models")?;
        Ok(self.workflow_runtime().models())
    }

    pub fn output_for_role<'a>(
        &self,
        outputs: &'a PipelineTensors,
        role: nxrt_metadata::WorkflowOutputRole,
    ) -> Option<&'a nxrt_model_io::Value> {
        self.workflow.output_for_role(outputs, role)
    }

    pub fn structured_output_for_role<'a>(
        &self,
        outputs: &'a PipelineOutputs,
        role: nxrt_metadata::WorkflowOutputRole,
    ) -> Option<&'a nxrt_model_io::Value> {
        self.workflow.structured_output_for_role(outputs, role)
    }

    /// Return the aggregate output or first row-wise output for an exact
    /// declared workflow output name.
    pub fn structured_output_for_name<'a>(
        &self,
        outputs: &'a PipelineOutputs,
        name: &str,
    ) -> Option<&'a nxrt_model_io::Value> {
        self.workflow.structured_output_for_name(outputs, name)
    }

    pub fn output_rows_for_role<'a>(
        &self,
        outputs: &'a PipelineOutputs,
        role: nxrt_metadata::WorkflowOutputRole,
    ) -> Vec<(usize, &'a nxrt_model_io::Value)> {
        self.workflow.output_rows_for_role(outputs, role)
    }

    pub fn prepare_workflow_execution(
        &self,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<crate::pipeline::WorkflowExecutionPlan<'_>> {
        self.reject_candidate_tree_raw_workflow_api("Engine::prepare_workflow_execution")?;
        self.reject_dflash_raw_workflow_api("Engine::prepare_workflow_execution")?;
        let request = self.apply_pipeline_request_defaults(request)?;
        self.workflow_runtime().prepare_workflow_execution(request)
    }

    fn apply_pipeline_request_defaults(
        &self,
        mut request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineGenerateRequest> {
        #[cfg(feature = "native-backend")]
        if let Some(prepared) = &self._prepared_model {
            prepared.admit_image_request(&mut request)?;
        }
        self.apply_eos_defaults(&mut request.request.options)?;
        Ok(request)
    }

    /// Group request-local component inputs under the package's symbol-keyed
    /// capacity contract.
    ///
    /// Input maps are keyed by component port name. This performs ownership,
    /// uniformity, padding-aware footprint, and budget admission only; a backend
    /// packer still owns materializing the grouped payload allocation.
    pub fn group_workflow_component_inputs(
        &self,
        component: &str,
        requests: &[(crate::config::SessionId, &PipelineTensors)],
    ) -> anyhow::Result<Vec<nxrt_scheduler::AdmittedBatch>> {
        self.workflow_runtime()
            .group_component_batch_inputs(component, requests)
    }

    pub fn workflow_performance_diagnostic(&self) -> WorkflowPerformanceDiagnostic {
        WorkflowRuntime::workflow_performance_diagnostic(&self.workflow)
    }

    /// Committed cursor for one workflow effect domain in a session.
    pub fn workflow_session_effect_cursor(&self, session_id: &str, effect: &str) -> Option<u64> {
        self.workflow_runtime()
            .session_effect_cursor(session_id, effect)
    }

    pub fn adapter_lifecycle_diagnostic(&self) -> crate::pipeline::AdapterLifecycleDiagnostic {
        #[cfg(feature = "native-backend")]
        if let Some(adapters) = &self.native_adapters {
            return adapters.diagnostic();
        }
        WorkflowRuntime::adapter_lifecycle_diagnostic(&self.workflow)
    }

    /// Effective runtime ceiling on simultaneously resident adapters in the LRU cache.
    pub fn adapter_cache_max_entries(&self) -> usize {
        #[cfg(feature = "native-backend")]
        if let Some(adapters) = &self.native_adapters {
            return adapters.max_entries();
        }
        WorkflowRuntime::adapter_cache_max_entries(&self.workflow)
    }

    /// Execution-island diagnostics for a workflow package, empty otherwise.
    pub fn execution_island_diagnostics(&self) -> Vec<crate::pipeline::ExecutionIslandDiagnostic> {
        WorkflowRuntime::execution_island_diagnostics(&self.workflow)
    }

    /// Restore a workflow session checkpoint.
    pub fn restore_workflow_session_checkpoint(
        &mut self,
        session_id: &str,
        checkpoint: &crate::pipeline::WorkflowSessionCheckpoint,
    ) -> anyhow::Result<()> {
        self.workflow_runtime_mut()
            .restore_session_checkpoint(session_id, checkpoint)
    }

    /// Capture a workflow session checkpoint.
    pub fn checkpoint_workflow_session(
        &self,
        session_id: &str,
    ) -> anyhow::Result<crate::pipeline::WorkflowSessionCheckpoint> {
        self.workflow_runtime().checkpoint_session(session_id)
    }

    /// Rewind a Native workflow's replayed decoder history while retaining
    /// its committed encoder source and frames.
    #[cfg(feature = "native-backend")]
    pub fn rewind_workflow_session_decoder(
        &mut self,
        session_id: &str,
        position: crate::SessionPosition,
    ) -> anyhow::Result<()> {
        self.workflow_runtime()
            .rewind_encoder_session_decoder(session_id, position.get())
    }

    /// The package's speculative compatibility contract, when it declares one.
    pub fn speculative_contract(&self) -> Option<&nxrt_metadata::SpeculativeContract> {
        Some(&*self.workflow).and_then(WorkflowRuntime::speculative_contract)
    }

    pub fn dflash_diagnostic(&self) -> Option<crate::pipeline::speculative::DFlashDiagnostic> {
        self.workflow_runtime().dflash_diagnostic()
    }

    pub fn candidate_tree_diagnostic(
        &self,
    ) -> Option<crate::pipeline::speculative::CandidateTreeDiagnostic> {
        self.workflow_runtime().candidate_tree_diagnostic()
    }

    pub fn take_candidate_tree_block_traces(
        &mut self,
    ) -> Vec<crate::pipeline::speculative::CandidateTreeBlockTrace> {
        self.workflow_runtime_mut()
            .take_candidate_tree_block_traces()
    }

    /// Take execution evidence from the last committed DFlash turn.
    ///
    /// Aborted turns publish no traces, matching state, output, and contract
    /// execution visibility.
    pub fn take_dflash_block_traces(
        &mut self,
    ) -> Vec<crate::pipeline::speculative::DFlashBlockTrace> {
        self.workflow_runtime_mut().take_dflash_block_traces()
    }

    pub fn propose_chained(
        &self,
        run: &PipelineTensors,
        options: crate::pipeline::speculative::ChainedProposalOptions,
    ) -> anyhow::Result<crate::pipeline::speculative::ChainedProposal> {
        self.workflow_runtime().propose_chained(run, options)
    }

    pub fn accept_chained_proposal(
        &self,
        proposal: &crate::pipeline::speculative::ChainedProposal,
        target_tokens: &[i64],
    ) -> anyhow::Result<crate::pipeline::speculative::ProposalAcceptance> {
        self.workflow_runtime()
            .accept_chained_proposal(proposal, target_tokens)
    }

    pub fn speculative_rollback_state(
        &self,
        run: &PipelineTensors,
    ) -> anyhow::Result<PipelineTensors> {
        self.workflow_runtime().speculative_rollback_state(run)
    }

    pub fn rollback_speculative_state(
        &self,
        state: &mut PipelineTensors,
        length: usize,
    ) -> anyhow::Result<()> {
        self.workflow_runtime()
            .rollback_speculative_state(state, length)
    }

    /// The declared token-embedding table, as the proposer consumes it.
    ///
    /// Takes the whole [`nxrt_metadata::TokenEmbeddingSource`] rather
    /// than a name pair because the declared normalizer is part of what the
    /// table *is*: a caller holding only `(component, table)` cannot say
    /// whether the rows it gets are the ones a proposer must be fed.
    pub fn embedding_table(
        &self,
        source: &nxrt_metadata::TokenEmbeddingSource,
    ) -> anyhow::Result<crate::pipeline::speculative::EmbeddingTable> {
        self.workflow_runtime().embedding_table(source)
    }

    /// How many times this runtime read an embedding table out of an artifact.
    ///
    /// A declared `[vocab, hidden]` table is loaded — and, on a device,
    /// uploaded — once for the runtime's life. Re-reading it per proposal is
    /// correct and, at a real vocabulary, costs more than the proposal it
    /// feeds, so the cache is a contract rather than an optimization and this
    /// is what holds it.
    pub fn embedding_table_loads(&self) -> u64 {
        self.workflow.embedding_table_loads()
    }

    /// Native component invocations performed by this package's workflow, or
    /// `None` when it is not running the native backend.
    #[cfg(feature = "native-backend")]
    pub fn native_component_run_count(&self) -> Option<u64> {
        Some(&*self.workflow).and_then(WorkflowRuntime::native_component_run_count)
    }

    #[cfg(feature = "native-backend")]
    pub fn native_device_residency_counts(&self) -> Option<(u64, u64)> {
        Some(&*self.workflow).and_then(WorkflowRuntime::native_device_residency_counts)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::WorkflowExecutionAdmission;
    use nxrt_scheduler::{ModelKvConfig, ResourceLimits};

    fn refused_engine() -> anyhow::Result<Engine> {
        let mut runtime = crate::pipeline::generation::test_decoder_runtime()?;
        runtime.set_execution_admission_for_test(WorkflowExecutionAdmission::DFlashUnavailable {
            version: "1".to_string(),
        });
        let governor = crate::engine::EngineResourceGovernor::new(
            ResourceLimits::default(),
            false,
            ModelKvConfig::known(1, 1),
            0,
        )?;
        Engine::from_workflow(runtime, governor, None).map(|engine| *engine)
    }

    fn request() -> PipelineGenerateRequest {
        PipelineGenerateRequest::new(crate::GenerateRequest::new(
            crate::GeneratePrompt::TokenIds(vec![1]),
        ))
    }

    fn assert_dflash_refusal(error: anyhow::Error) {
        let capability =
            crate::engine::package_execution_error(&error).expect("refusal stays typed");
        assert!(matches!(
            capability,
            crate::engine::PackageExecutionError::DFlashExecutionUnavailable {
                ref version,
            } if version == "1"
        ));
    }

    #[test]
    fn every_engine_execution_family_consumes_the_canonical_admission() -> anyhow::Result<()> {
        let mut engine = refused_engine()?;
        let before_runs = engine.workflow_performance_diagnostic().runs;
        let before_sessions = engine.sessions.len();
        let before_outputs = engine.workflow.output_publication_state_for_test();
        let mut admitted = false;
        let mut published = false;
        let mut on_admitted = || admitted = true;
        let mut on_token = |_| {
            published = true;
            Ok(())
        };

        assert_dflash_refusal(
            engine
                .generate_with_callbacks(
                    crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(vec![1])),
                    Some(&mut on_admitted),
                    Some(&mut on_token),
                )
                .expect_err("plain generation must refuse"),
        );
        assert_dflash_refusal(
            engine
                .generate_in_session_with_callback(
                    1,
                    crate::GenerateRequest::new(crate::GeneratePrompt::TokenIds(vec![1])),
                    Some(&mut on_token),
                )
                .expect_err("session generation must refuse"),
        );
        assert_dflash_refusal(
            engine
                .generate_with_pipeline_callbacks(
                    request(),
                    Some(&mut on_admitted),
                    Some(&mut on_token),
                )
                .expect_err("pipeline generation must refuse"),
        );
        assert_dflash_refusal(
            engine
                .run_pipeline(request())
                .err()
                .expect("run_pipeline must refuse"),
        );
        assert_dflash_refusal(
            engine
                .run_pipeline_outputs(request())
                .err()
                .expect("run_pipeline_outputs must refuse"),
        );
        assert_dflash_refusal(
            engine
                .run_pipeline_retained(request())
                .err()
                .expect("retained execution must refuse"),
        );
        let prepared = engine.prepare_pipeline(request());
        assert_dflash_refusal(prepared.err().expect("prepare_pipeline must refuse"));
        let prepared = engine.prepare_workflow_execution(request());
        assert_dflash_refusal(
            prepared
                .err()
                .expect("prepare_workflow_execution must refuse"),
        );
        assert!(
            !admitted,
            "refusal must precede scheduler admission callback"
        );
        assert!(!published, "refusal must precede output callback");
        assert_eq!(engine.sessions.len(), before_sessions);
        assert_eq!(engine.workflow_performance_diagnostic().runs, before_runs);
        assert_eq!(
            engine.workflow.output_publication_state_for_test(),
            before_outputs,
            "DFlash refusal must precede S4 output stream/transaction creation"
        );
        Ok(())
    }
}

#[cfg(feature = "native-backend")]
/// Resolve direct public SSA edges to decoder ports. A workflow requiring
/// preprocessing keeps its interpreter; no public input is silently dropped.
fn native_request_input_ports(
    workflow: &nxrt_metadata::WorkflowSpec,
    supplied: &[&str],
) -> anyhow::Result<Option<std::collections::BTreeMap<String, Vec<String>>>> {
    use nxrt_metadata::{WorkflowInputSource, WorkflowStep};
    use std::collections::{BTreeMap, BTreeSet};
    let classification = nxrt_metadata::classify_workflow(workflow);
    let Some(decoder) = classification.contracted_single_decoder() else {
        return Ok(None);
    };
    fn collect<'a>(
        steps: &'a [WorkflowStep],
        decoder: &str,
        out: &mut Vec<&'a BTreeMap<String, String>>,
    ) {
        for step in steps {
            match step {
                WorkflowStep::Invoke {
                    component, inputs, ..
                } if component == decoder => out.push(inputs),
                WorkflowStep::Sequence { steps } => collect(steps, decoder, out),
                WorkflowStep::Loop { setup, steps, .. } => {
                    collect(setup, decoder, out);
                    collect(steps, decoder, out);
                }
                WorkflowStep::Branch { cases, default, .. } => {
                    for case in cases.values().chain(default.as_deref()) {
                        collect(std::slice::from_ref(case), decoder, out);
                    }
                }
                _ => {}
            }
        }
    }
    fn observed_outside_decoder(steps: &[WorkflowStep], decoder: &str, endpoint: &str) -> bool {
        steps.iter().any(|step| match step {
            WorkflowStep::Invoke {
                component, inputs, ..
            } => component != decoder && inputs.values().any(|source| source == endpoint),
            WorkflowStep::Sequence { steps } => observed_outside_decoder(steps, decoder, endpoint),
            WorkflowStep::Loop {
                setup,
                steps,
                continue_when,
                max_iterations,
                carried,
                ..
            } => {
                continue_when == endpoint
                    || max_iterations == endpoint
                    || carried.iter().any(|carry| {
                        carry.initial.as_deref() == Some(endpoint) || carry.next == endpoint
                    })
                    || observed_outside_decoder(setup, decoder, endpoint)
                    || observed_outside_decoder(steps, decoder, endpoint)
            }
            WorkflowStep::Branch {
                predicate,
                cases,
                default,
                ..
            } => {
                predicate == endpoint
                    || cases.values().chain(default.as_deref()).any(|case| {
                        observed_outside_decoder(std::slice::from_ref(case), decoder, endpoint)
                    })
            }
            WorkflowStep::Emit {
                value,
                when,
                valid_length,
                ..
            } => {
                value == endpoint
                    || when.as_deref() == Some(endpoint)
                    || valid_length.as_deref() == Some(endpoint)
            }
        })
    }
    let mut invokes = Vec::new();
    collect(&workflow.steps, decoder, &mut invokes);
    anyhow::ensure!(
        !invokes.is_empty(),
        "contracted decoder '{decoder}' has no explicit invocation; declare its workflow input edges before binding request tensors"
    );
    let mut result = BTreeMap::new();
    let mut occupied = BTreeSet::new();
    for &key in supplied {
        let candidates = workflow.inputs.iter().filter(|(name, input)| {
            matches!(input.source, WorkflowInputSource::Request | WorkflowInputSource::Application { .. })
                && (name.as_str() == key || matches!(&input.source, WorkflowInputSource::Application { name } if name == key))
        }).collect::<Vec<_>>();
        anyhow::ensure!(
            candidates.len() == 1,
            "request tensor '{key}' resolves to {} public workflow inputs for decoder '{decoder}'; use one unambiguous declared request endpoint or application source name",
            candidates.len()
        );
        let (endpoint, _) = candidates[0];
        if observed_outside_decoder(&workflow.steps, decoder, endpoint) {
            return Ok(None); // The interpreter still owns other consumers.
        }
        let mut expected: Option<Vec<String>> = None;
        for invoke in &invokes {
            let ports = invoke
                .iter()
                .filter(|(_, source)| *source == endpoint)
                .map(|(port, _)| port.clone())
                .collect::<Vec<_>>();
            if ports.is_empty() {
                return Ok(None); // A declared intermediate must be computed.
            }
            if let Some(previous) = &expected {
                if previous != &ports {
                    return Ok(None); // Step-varying bindings require interpretation.
                }
            } else {
                expected = Some(ports);
            }
        }
        let ports = expected.expect("nonempty invocation set checked above");
        for port in &ports {
            anyhow::ensure!(
                occupied.insert(port.clone()),
                "multiple supplied request tensors bind decoder '{decoder}' port '{port}'; supply exactly one name for its public workflow endpoint"
            );
        }
        result.insert(key.to_owned(), ports);
    }
    Ok(Some(result))
}

#[cfg(all(test, feature = "native-backend"))]
mod native_request_mapping_tests {
    use super::native_request_input_ports;
    use nxrt_metadata::{WorkflowInputSource, WorkflowSpec, WorkflowStep};
    fn workflow() -> WorkflowSpec {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
        nxrt_model_io::PipelineModelDirectory::load_if_declared(
            path,
            &nxrt_loader::OnnxLoadLimits::default(),
        )
        .unwrap()
        .unwrap()
        .spec
        .workflow
    }
    fn invoke(workflow: &mut WorkflowSpec) -> &mut std::collections::BTreeMap<String, String> {
        let WorkflowStep::Loop { steps, .. } = &mut workflow.steps[0] else {
            panic!("fixture loop")
        };
        let step = steps.iter_mut().find(|step| matches!(step, WorkflowStep::Invoke { component, .. } if component == "decoder")).unwrap();
        let WorkflowStep::Invoke { inputs, .. } = step else {
            unreachable!()
        };
        inputs
    }
    #[test]
    fn explicit_media_edge_resolves_port_and_application_alias_without_name_guessing() {
        let mut workflow = workflow();
        let map = native_request_input_ports(&workflow, &["request.audio_features"])
            .unwrap()
            .unwrap();
        assert_eq!(map["request.audio_features"], ["audio_features"]);
        let input = workflow.inputs.remove("request.audio_features").unwrap();
        workflow.inputs.insert("declared.endpoint".into(), input);
        workflow.inputs.get_mut("declared.endpoint").unwrap().source =
            WorkflowInputSource::Application {
                name: "external.waveform".into(),
            };
        invoke(&mut workflow).insert("audio_features".into(), "declared.endpoint".into());
        let map = native_request_input_ports(&workflow, &["external.waveform"])
            .unwrap()
            .unwrap();
        assert_eq!(map["external.waveform"], ["audio_features"]);
        assert!(
            native_request_input_ports(&workflow, &["audio_features"])
                .unwrap_err()
                .to_string()
                .contains("unambiguous declared request endpoint")
        );
    }
    #[test]
    fn alias_duplicates_refuse_and_computed_media_keeps_workflow_execution() {
        let mut workflow = workflow();
        workflow
            .inputs
            .get_mut("request.audio_features")
            .unwrap()
            .source = WorkflowInputSource::Application {
            name: "waveform".into(),
        };
        let error = native_request_input_ports(&workflow, &["request.audio_features", "waveform"])
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("multiple supplied") && error.contains("audio_features"),
            "{error}"
        );
        invoke(&mut workflow).insert("audio_features".into(), "computed.features".into());
        assert!(
            native_request_input_ports(&workflow, &["waveform"])
                .unwrap()
                .is_none()
        );
    }
}
#[cfg(all(test, feature = "native-backend"))]
mod audio_kv_detector_tests {
    #[test]
    fn actual_native_audio_fixture_detects_wrong_conditioned_past_and_reset_matches_fresh() {
        use crate::NativeDecodeDevice;
        use crate::native_decode::NativeDecodeSession;
        use nxrt_session::Tensor;
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../tests/fixtures/onnx_genai_workflows/audio_reasoning_decoder");
        let metadata: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("inference_metadata.yaml")).unwrap())
                .unwrap();
        let shape: Vec<usize> = metadata["pipeline"]["workflow"]["inputs"]["request.audio_features"]["contract"]["shape"].as_array().unwrap().iter().map(|v|usize::try_from(v.as_u64().unwrap()).unwrap()).collect();
        let tokenizer: serde_json::Value =
            serde_json::from_slice(&std::fs::read(root.join("tokenizer.json")).unwrap()).unwrap();
        let id = |word: &str| {
            u32::try_from(tokenizer["model"]["vocab"][word].as_u64().unwrap()).unwrap()
        };
        let prompt = [id("hello"), id("tok22")];
        let values = |level| {
            vec![(
                "audio_features".to_owned(),
                Tensor::from_f32(&shape, &vec![level; shape.iter().product()]).unwrap(),
            )]
        };
        let choose = |mut logits: crate::logits_batch::LogitsBatch| {
            let row = logits.row_mut(0).unwrap();
            u32::try_from(
                row.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0,
            )
            .unwrap()
        };
        let mut native = NativeDecodeSession::load_with_resolved_io(
            root.join("model.onnx.textproto"),
            NativeDecodeDevice::Cpu,
        )
        .unwrap();
        assert_eq!(
            choose(
                native
                    .decode_with_step_inputs(&prompt, 0, &values(-20.0))
                    .unwrap()
            ),
            id("world")
        );
        // Per-step inputs intentionally retain the prior KV, unlike a fresh
        // request-static scope. This is the detector's actual Native control.
        assert_eq!(
            choose(
                native
                    .decode_with_step_inputs(&[id("hello")], prompt.len(), &values(0.0))
                    .unwrap()
            ),
            id("tok21")
        );
        native.reset().unwrap();
        let reset = native
            .decode_with_step_inputs(&prompt, 0, &values(0.0))
            .unwrap();
        assert_eq!(choose(reset), id("hello"));
        let mut fresh = NativeDecodeSession::load_with_resolved_io(
            root.join("model.onnx.textproto"),
            NativeDecodeDevice::Cpu,
        )
        .unwrap();
        assert_eq!(
            choose(
                fresh
                    .decode_with_step_inputs(&prompt, 0, &values(0.0))
                    .unwrap()
            ),
            id("hello")
        );
    }
}

impl Engine {
    pub(crate) fn run_decision_program_outputs(
        &mut self,
        contract: &nxrt_metadata::decision::DecisionContract,
        request: PipelineGenerateRequest,
    ) -> anyhow::Result<PipelineOutputs> {
        let Some(name) = contract.workflow() else {
            return self.run_pipeline_outputs(request);
        };
        self.reject_candidate_tree_raw_workflow_api("decision named workflow")?;
        self.reject_dflash_raw_workflow_api("decision named workflow")?;
        let request = self.apply_pipeline_request_defaults(request)?;
        crate::execution_metrics::uncovered_operation();
        self.workflow.run_named_program_outputs(name, request)
    }
}
