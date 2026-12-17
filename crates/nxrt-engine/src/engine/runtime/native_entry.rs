//! Native backend session ownership and generation entrypoints.

use super::*;

impl Engine {
    /// Override the native turn's staged-output bound for a dependent-crate
    /// regression test. The `test-output-staging` feature is never enabled by
    /// production feature sets.
    #[cfg(feature = "test-output-staging")]
    #[doc(hidden)]
    pub fn set_native_output_staging_limit_for_test(&mut self, limit: Option<usize>) {
        TEST_NATIVE_OUTPUT_STAGE_LIMIT.with(|stage_limit| stage_limit.set(limit));
    }

    /// Retain the actual closed physical owner before a cold rollback guard
    /// could detach it. Immutable retained capsules share their original lease.
    pub(crate) fn retain_active_native_owner(&mut self) -> anyhow::Result<()> {
        let Some(previous) = self.native_active_session else {
            return Ok(());
        };
        let identity = self.native_turn_identity(previous)?;
        let native = self
            .native_session
            .as_mut()
            .context("Native owner retention requires its physical decoder; reload the model")?;
        native.ensure_logical_state(identity)?;
        if let Some(retained) = self
            .native_sessions
            .get(&previous)
            .context("previous Native owner is missing; reset or reload the decoder")?
            .retained_execution
            .as_ref()
        {
            retained.ensure_origin(native.physical_output_origin())?;
            retained
                .proposer()
                .validate(self.native_proposer.as_ref())?;
            return Ok(());
        }
        let bytes = native.snapshot_reservation_bytes()?;
        let required = native.has_semantic_node_state()?
            || super::native_proposer_state::NativeProposerState::requires_owner_retention(
                self.native_proposer.as_ref(),
            )?;
        #[cfg(test)]
        if let Some(hook) = TEST_NATIVE_OWNER_ADMISSION.with(|slot| slot.borrow_mut().take()) {
            hook(bytes)?;
        }
        let lease = match nxrt_memory_governor::MemoryGovernor::reserve(
            self.governor.memory(), nxrt_memory_api::Tier::Host, bytes,
            Holder::NativeSessionSnapshot.role(), Holder::NativeSessionSnapshot.id(),
        ) {
            Ok(lease) => Some(lease),
            Err(nxrt_memory_api::MemoryError::TierExhausted { .. }) if !required => {
                // Ordinary replay already reconstructs this graph's KV. Its
                // retained boundary is advisory; refusing that cache must
                // not turn an otherwise admissible owner switch into an
                // error. Fork preparation still requires an actual capsule.
                None
            }
            Err(error) => return Err(error).context("admit dormant Native owner state before switching conversations; release Host headroom or close an inactive conversation"),
        };
        let retained = if let Some(lease) = lease {
            let snapshot = native.snapshot_past().context(
                "capture the previous Native owner's executable boundary before switching",
            )?;
            let proposer = super::native_proposer_state::NativeProposerState::capture(
                self.native_proposer.as_ref(),
            )?;
            Some(super::model::NativeRetainedExecution::new(
                snapshot,
                proposer,
                Some(lease),
                native.physical_output_origin().clone(),
            ))
        } else {
            None
        };
        self.native_sessions
            .get_mut(&previous)
            .context("previous Native owner is missing; reset or reload the decoder")?
            .retained_execution = retained;
        Ok(())
    }

    /// Resolve retained physical/logical prompt state once, shared by atomic
    /// and streaming generation. This performs no new-token sampling/publication.
    /// Install the destination after turn admission has retained the outgoing
    /// boundary. Do not retry retention here: workspace preparation may have
    /// already changed the physical request conditioning.
    pub(super) fn prepare_native_semantic_owner(
        &mut self,
        target: NativeSessionTarget,
        identity: crate::native_decode::NativeLogicalStateIdentity,
    ) -> anyhow::Result<Option<bool>> {
        if self.native_active_session == Some(target.id()) {
            return Ok(None);
        }
        if !self
            .native_session
            .as_ref()
            .context("Native owner transfer requires its decoder; reload the model")?
            .supports_past_snapshots()
        {
            return Ok(None);
        }
        let native = self
            .native_session
            .as_mut()
            .context("Native owner transfer requires its decoder; reload the model")?;
        let retained = self
            .native_sessions
            .get(&target.id())
            .context("destination Native owner is missing; create the session before switching")?
            .retained_execution
            .as_ref();
        let initial = if retained.is_none() {
            Some((
                native.capture_initial_node_states()?,
                super::native_proposer_state::NativeProposerState::initial(
                    self.native_proposer.as_ref(),
                )?,
            ))
        } else {
            None
        };
        if let Some((initial, proposer)) = &initial {
            native.validate_node_states(initial)?;
            proposer.validate(self.native_proposer.as_ref())?;
        }
        if let Some(retained) = retained {
            retained.ensure_origin(native.physical_output_origin())?;
            retained
                .proposer()
                .validate(self.native_proposer.as_ref())?;
        }
        native.reset()?;
        native.bind_logical_state(identity)?;
        let reused = if let Some(retained) = retained {
            let reused = native.restore_retained_owner(retained.snapshot())?;
            retained.proposer().restore(self.native_proposer.as_ref())?;
            reused
        } else {
            let (initial, proposer) = initial
                .as_ref()
                .expect("complete initial participant admission precedes writes");
            native.restore_node_states(initial)?;
            proposer.restore(self.native_proposer.as_ref())?;
            false
        };
        self.native_active_session = Some(target.id());
        Ok(Some(reused))
    }

    /// Whether tiered RAM/SSD prefix checkpoint reuse is permitted by this
    /// package's policy and state-group declarations. Shared between the
    /// single-request native path and multi-slot continuous batching.
    pub(crate) fn tiered_prefix_reuse_permitted(&self) -> bool {
        self.prefix_reuse_permitted()
            || self.metadata.decoder_io().is_some_and(|io| {
                let has_position_history =
                    io.state_groups.iter().any(|g| g.name == "position_history");
                !has_position_history
                    && io.state_groups.iter().any(|g| {
                        matches!(
                            g.kind,
                            nxrt_metadata::StateKind::Recurrent
                                | nxrt_metadata::StateKind::CompressedAttention
                        )
                    })
            })
    }

    pub(super) fn prepare_native_session_prompt(
        &mut self,
        target: NativeSessionTarget,
        identity: crate::native_decode::NativeLogicalStateIdentity,
        prompt_tokens: &[TokenId],
        options: &GenerateOptions,
        control: Option<&crate::pipeline::GenerationControl>,
    ) -> anyhow::Result<NativePreparedSessionPrompt> {
        let retained_owner = self.prepare_native_semantic_owner(target, identity)?;
        self.establish_native_request_conditioning()?;
        let session_id = target.id();
        let cached_request = matches!(target, NativeSessionTarget::CachedRequest(_));
        let mut pending_semantic_snapshot = None;
        let active_matches =
            retained_owner.unwrap_or(self.native_active_session == Some(session_id));
        let semantic_prefix_len = options
            .semantic_prefix_len
            .filter(|&len| len > 0 && len < prompt_tokens.len());
        if !active_matches {
            let native = self
                .native_session
                .as_mut()
                .context("native decoder session is unavailable")?;
            if retained_owner.is_none() {
                native.reset()?;
                native.bind_logical_state(identity)?;
            }
            self.native_active_session = Some(session_id);
        } else {
            self.native_session
                .as_ref()
                .context("native decoder session is unavailable")?
                .ensure_logical_state(identity)?;
        }

        let prefix_len = {
            let state = self
                .native_sessions
                .get(&session_id)
                .with_context(|| format!("session {session_id} not found"))?;
            common_prefix_len(&state.tokens, prompt_tokens)
        };

        // Semantic-prefix caching targets recurrent history. Complete
        // turn snapshots also admit dense host KV, without changing this
        // cache's scope or its recurrent-prefix telemetry.
        let prefix_reuse_permitted = self.prefix_reuse_permitted();
        let supports_past_snapshots = prefix_reuse_permitted
            && self.native_session.as_ref().is_some_and(|native| {
                native.has_recurrent_state() && native.supports_past_snapshots()
            });
        let mut restored_prefix_len = None;
        let mut evaluated_semantic_prefix = None;
        let mut semantic_key = None;
        if !active_matches
            && supports_past_snapshots
            && let Some(boundary) = semantic_prefix_len
        {
            let native = self
                .native_session
                .as_ref()
                .context("Native prefix identity requires the loaded decoder")?;
            let key = native_semantic_prefix_key(native, &prompt_tokens[..boundary]);
            self.native_recurrent_prefix_stats.lookups += 1;
            if let Some((_, snapshot)) = self
                .prefix_cache
                .lookup_snapshot::<NativePrefixSnapshot>(&key)
                .filter(|(matched, _)| *matched == key.len())
            {
                let native = self
                    .native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?;
                anyhow::ensure!(
                    snapshot.loaded_identity == native.state_identity
                        && snapshot.snapshot.conditioning_identity()
                            == native.conditioning_identity(),
                    "Native semantic prefix snapshot belongs to another loaded artifact or conditioning source; discard the cache before retrying"
                );
                native.restore_affine_host_snapshot(&snapshot.snapshot, &snapshot.origin)
                    .context("restore an already funded Native semantic prefix; discard the cache if its origin or state is invalid")?;
                self.native_recurrent_prefix_stats.hits += 1;
                self.native_recurrent_prefix_stats.restored_tokens += boundary as u64;
                restored_prefix_len = Some(boundary);
            } else {
                semantic_key = Some((boundary, key));
            }
        }

        if let Some((boundary, key)) = semantic_key {
            if let Some(control) = control {
                control.report_prompt_progress(crate::pipeline::PromptProgress {
                    total: prompt_tokens.len(),
                    cache: 0,
                    processed: 0,
                    elapsed: std::time::Duration::ZERO,
                })?;
            }
            let preparation_started = std::time::Instant::now();
            let snapshot = {
                let native = self
                    .native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?;
                let progress_scope =
                    control.map(|control| crate::decode_loop::PrefillProgressScope {
                        total: prompt_tokens.len(),
                        cache: 0,
                        base_processed: 0,
                        base_elapsed: std::time::Duration::ZERO,
                        started: preparation_started,
                        control: control.clone(),
                    });
                native.with_prefill_progress(progress_scope, |native| {
                    native.prefill_prefix(&prompt_tokens[..boundary])
                })?;
                native.snapshot_past()
            };
            match snapshot {
                Ok(snapshot) => {
                    let reservation_bytes = snapshot.reservation_bytes()?;
                    // Borrow the governor field directly, not through
                    // `governor()`: the closure below runs while
                    // `self.prefix_cache` is mutably borrowed, and a
                    // whole-`self` accessor borrow would conflict.
                    let governor_memory = self.governor.memory();
                    let reserve_snapshot = || {
                        nxrt_memory_governor::MemoryGovernor::reserve(
                            governor_memory,
                            nxrt_memory_api::Tier::Host,
                            reservation_bytes,
                            Holder::RecurrentPrefixSnapshot.role(),
                            Holder::RecurrentPrefixSnapshot.id(),
                        )
                    };
                    let lease = match reserve_snapshot() {
                        Ok(lease) => Some(lease),
                        Err(first_error) if self.prefix_cache.evict_lru_snapshot() => {
                            match reserve_snapshot() {
                                Ok(lease) => Some(lease),
                                Err(error) => {
                                    tracing::debug!(
                                        "skipping native recurrent prefix snapshot store; cannot \
                                     reserve {} bytes after evicting an older snapshot: \
                                     {first_error}; retry: {error}",
                                        snapshot.bytes()
                                    );
                                    None
                                }
                            }
                        }
                        Err(error) => {
                            tracing::debug!(
                                "skipping native recurrent prefix snapshot store; cannot reserve \
                             {} bytes: {error}",
                                snapshot.bytes()
                            );
                            None
                        }
                    };
                    if let Some(lease) = lease {
                        let native = self
                            .native_session
                            .as_ref()
                            .context("publish Native prefix only for its loaded decoder")?;
                        pending_semantic_snapshot = Some((
                            key,
                            Arc::new(NativePrefixSnapshot {
                                snapshot,
                                loaded_identity: native.state_identity,
                                origin: Arc::clone(native.physical_output_origin()),
                                _lease: lease,
                            }),
                        ));
                    }
                    restored_prefix_len = Some(boundary);
                    evaluated_semantic_prefix = Some((boundary, preparation_started.elapsed()));
                }
                Err(error) => {
                    tracing::debug!(
                        "skipping native recurrent prefix snapshot store after snapshot failure: \
                     {error:#}"
                    );
                }
            }
        }

        let native = self
            .native_session
            .as_ref()
            .context("native decoder session is unavailable")?;
        let mut resume_from = if let Some(restored) = restored_prefix_len {
            restored
        } else if active_matches {
            prefix_len.min(native.current_len())
        } else {
            0
        };
        if resume_from >= prompt_tokens.len() {
            resume_from = prompt_tokens.len().saturating_sub(1);
        }
        // Reusing an implementation cache obeys the package's prefix
        // policy. A recurrent/record state cannot be reconstructed by
        // slicing an earlier token boundary; re-evaluate the complete
        // prompt instead, under the already admitted turn checkpoint.
        if (cached_request && !prefix_reuse_permitted)
            || (native.has_recurrent_state() && resume_from < native.current_len())
        {
            resume_from = 0;
        }

        // Two-tier RAM+SSD SHA-256 block-chained full-state prefix & recurrent-sidecar
        // cache. Respect package reuse policy for packages that forbid prefix
        // reuse across non-recurrent attention state (e.g., coordinate position
        // history), while allowing exact-boundary full-state checkpoints on
        // standard and hybrid recurrent (GDN/Conv/QSA) decoders.
        let tiered_reuse_permitted = self.tiered_prefix_reuse_permitted();
        if let Some(store) = self.tiered_prefix_store.clone()
            && tiered_reuse_permitted
            && !options.cold_start
            && restored_prefix_len.is_none()
            && prompt_tokens.len() > store.block_tokens()
            && self
                .native_session
                .as_mut()
                .is_some_and(|n| n.supports_tiered_prefix_blocks())
        {
            let (chain, sidecar_sig) = {
                let native = self
                    .native_session
                    .as_ref()
                    .context("native decoder session is unavailable")?;
                native.tiered_prefix_block_chain(
                    &self.tiered_prefix_model_hint,
                    prompt_tokens,
                    store.block_tokens(),
                )
            };
            if let Some((matched, block, tier)) =
                store.find_longest_prefix(&chain, resume_from, sidecar_sig.as_deref())
            {
                let native = self
                    .native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?;
                match native.import_tiered_prefix_block(&block) {
                    Ok(()) => {
                        native.bind_logical_state(identity)?;
                        resume_from = matched;
                        store.record_restored_tokens(matched);
                        tracing::info!(
                            matched_tokens = matched,
                            prompt_tokens = prompt_tokens.len(),
                            ?tier,
                            "restored tiered RAM/SSD prefix checkpoint"
                        );
                    }
                    Err(err) => {
                        tracing::warn!(
                            matched_tokens = matched,
                            error = %err,
                            "tiered prefix block import failed; falling back to prefill"
                        );
                    }
                }
            }
            if let Some(&(deepest_boundary, deepest_hash)) = chain.last()
                && deepest_boundary > resume_from
                && deepest_boundary < prompt_tokens.len()
            {
                let capture_started = std::time::Instant::now();
                {
                    let native = self
                        .native_session
                        .as_mut()
                        .context("native decoder session is unavailable")?;
                    // Align physical cursor strictly to `resume_from` before
                    // appending so edited dense-KV prompts never preserve stale
                    // rows beyond `resume_from`.
                    if resume_from == 0 && native.current_len() > 0 {
                        native.reset()?;
                        native.bind_logical_state(identity)?;
                    } else if resume_from < native.current_len() {
                        native.rewind(resume_from)?;
                    }
                    let progress_scope =
                        control.map(|control| crate::decode_loop::PrefillProgressScope {
                            total: prompt_tokens.len(),
                            cache: resume_from,
                            base_processed: 0,
                            base_elapsed: std::time::Duration::ZERO,
                            started: capture_started,
                            control: control.clone(),
                        });
                    // Propagate real prefill errors so turn rollback stays authoritative.
                    native.with_prefill_progress(progress_scope, |native| {
                        native.prefill_prefix(&prompt_tokens[resume_from..deepest_boundary])
                    })?;
                }
                // Prefill succeeded: advance `resume_from` unconditionally even
                // if exporting the advisory checkpoint subsequently fails.
                resume_from = deepest_boundary;
                evaluated_semantic_prefix = Some((deepest_boundary, capture_started.elapsed()));
                let export_res = self
                    .native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?
                    .export_tiered_prefix_block(sidecar_sig.as_deref());
                match export_res {
                    Ok(block) => {
                        let block_bytes = block.total_bytes();
                        store.put(deepest_hash, block);
                        tracing::info!(
                            boundary_tokens = deepest_boundary,
                            block_bytes,
                            has_recurrent_sidecar = sidecar_sig.is_some(),
                            "captured tiered RAM+SSD prefix checkpoint"
                        );
                    }
                    Err(err) => {
                        tracing::warn!(
                            boundary_tokens = deepest_boundary,
                            error = %err,
                            "tiered prefix checkpoint export failed after prefill; continuing without caching"
                        );
                    }
                }
            }
        }

        Ok(NativePreparedSessionPrompt {
            prefix: match evaluated_semantic_prefix {
                Some((boundary, elapsed)) if boundary == resume_from => {
                    crate::decode_loop::PreparedPrompt::Evaluated {
                        tokens: resume_from,
                        elapsed,
                    }
                }
                _ => crate::decode_loop::PreparedPrompt::Reused {
                    tokens: resume_from,
                },
            },
            semantic_snapshot: pending_semantic_snapshot,
        })
    }

    pub(super) fn generate_native_in_session_with_callbacks(
        &mut self,
        target: NativeSessionTarget,
        mut request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        control: Option<&crate::pipeline::GenerationControl>,
        admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        let bindings = self.prepare_native_adapter_bindings(&mut request.options)?;
        self.with_native_parameter_bindings(bindings, |engine| {
            engine.generate_native_in_session_with_callbacks_with_bound_adapters(
                target,
                request,
                tool_call_policy,
                control,
                admission_callback,
                callback,
            )
        })
    }

    fn generate_native_in_session_with_callbacks_with_bound_adapters(
        &mut self,
        target: NativeSessionTarget,
        request: GenerateRequest,
        tool_call_policy: ToolCallPolicy,
        control: Option<&crate::pipeline::GenerationControl>,
        mut admission_callback: Option<&mut dyn FnMut()>,
        callback: Option<&mut GenerateTokenCallback<'_>>,
    ) -> anyhow::Result<GenerateResult> {
        self.workflow.discard_committed_output_publications();
        let session_id = target.id();
        request.options.validate()?;
        let mut options = request.options;
        self.resolve_native_speculation_options(&mut options);
        reject_native_request_speculation(&options)?;
        self.apply_eos_defaults(&mut options)?;
        let supplied = self.tokenize_prompt(&request.prompt)?;
        let prompt_tokens = match target {
            NativeSessionTarget::Conversation(id) => normalize_session_prompt(
                &self
                    .native_sessions
                    .get(&id)
                    .with_context(|| format!("session {id} not found"))?
                    .tokens,
                supplied,
                options.session_prompt_mode,
            )?,
            NativeSessionTarget::CachedRequest(_) => supplied,
        };
        if prompt_tokens.is_empty() {
            anyhow::bail!("prompt must contain at least one token");
        }
        options.max_context = self.max_context_for_request(&options);
        self.apply_generation_context_limit(prompt_tokens.len(), &mut options)?;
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
        let speculation = tool_observer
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
        let resident_dispatch = self
            .native_session
            .as_ref()
            .is_some_and(|native| native.has_resident_plan());
        let transient_resident = matches!(target, NativeSessionTarget::CachedRequest(_))
            && self
                .native_session
                .as_ref()
                .is_some_and(|native| native.supports_resident_stateless());
        anyhow::ensure!(
            !resident_dispatch
                || (speculation.is_none()
                    && options.semantic_prefix_len.is_none()
                    && (!options.cold_start || transient_resident)),
            "trusted Device decoder does not support speculation, cold starts or semantic prefix snapshots; remove those request options"
        );
        let block_runtime = speculation
            .as_ref()
            .map(|_| {
                self.workflow.iteration_runtime(
                    nxrt_metadata::decoder_workflow::IterationPolicy::SpeculativeBlock,
                )
            })
            .transpose()?;
        if !self.native_sessions.contains_key(&session_id) {
            anyhow::bail!("session {session_id} not found");
        }
        let identity = self.ensure_native_session_dispatchable(session_id)?;
        // Proposer admission is read-only with respect to committed session/KV state.
        // Complete it before admitting any participant that can reset that state.
        let prepared_speculation = match speculation.as_ref().map(|plan| (plan.kind, plan.width)) {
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
            Some((NativeSpeculationKind::Qwen4Mtp, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .mtp()
                    .context("named Qwen4 MTP request has no loaded MTP sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::qwen4_mtp(runner, width))
            }
            Some((NativeSpeculationKind::DFlash2, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .dflash2()
                    .context("named DFlash2 request has no loaded DFlash2 sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::dflash2(runner, width))
            }
            Some((NativeSpeculationKind::Dmtp, width)) => {
                let pool = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?;
                let mtp = pool.mtp().context("named DMTP request missing loaded MTP sidecar in proposer pool")?;
                let df = pool.dflash2().context("named DMTP request missing loaded DFlash2 sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::dmtp(mtp, df, width))
            }
            Some((NativeSpeculationKind::GgufEagle3, width)) => {
                let runner = self
                    .proposer_pool
                    .lock()
                    .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                    .eagle3()
                    .context("named GGUF EAGLE-3 request has no loaded EAGLE-3 sidecar in proposer pool")?;
                Some(crate::native_speculative::NativeSpeculativeExecution::gguf_eagle3(runner, width))
            }
            Some((NativeSpeculationKind::Eagle,width))=>Some(crate::native_speculative::NativeSpeculativeExecution::eagle(self.native_proposer.as_ref().and_then(NativeProposerModel::as_eagle).context("Native EAGLE request has no independently loaded actual head; configure its EAGLE graph and hidden ports before requesting speculation")?.clone(),width)),
            Some((NativeSpeculationKind::Draft, width)) => Some(crate::native_speculative::NativeSpeculativeExecution::draft(
                self.native_proposer.as_ref().and_then(NativeProposerModel::as_draft).context("Native Draft request has no independently loaded draft_model; configure its actual decoder package before requesting Draft speculation")?.clone(), width,
            )),
            Some((NativeSpeculationKind::Mtp, width)) => Some(self.native_proposer.as_ref().and_then(NativeProposerModel::as_mtp)
                .context("named Native MTP request has no loaded head; enable the package's declared proposer")?
                .native_execution(width)?),
            _ => None,
        };
        if let Some(explicit_mode) = options.speculative_mode.as_ref() {
            let trunk_supports_mtp = self.trunk_supports_qwen4_mtp();
            let trunk_supports_dflash2 = self.trunk_supports_dflash2();
            self.proposer_pool
                .lock()
                .map_err(|_| anyhow::anyhow!("proposer pool lock poisoned"))?
                .validate_mode(explicit_mode, trunk_supports_mtp, trunk_supports_dflash2)?;
        }
        let next_version = self.next_native_commit_version(session_id)?;
        let scheduled = self.admit_generate_request_with_scheduler(
            session_id,
            prompt_tokens.len(),
            options.max_new_tokens,
            Priority::Normal,
        )?;
        let budget_cap = scheduled.budget_cap.map(generation_budget_cap);
        options.max_new_tokens = scheduled.max_tokens;
        let mut staged_output =
            CommitOnlyTokenStager::new(native_output_stage_limit(options.max_new_tokens));
        let force_fresh_prefill = matches!(
            speculation.as_ref().map(|p| p.kind),
            Some(
                NativeSpeculationKind::Qwen4Mtp
                    | NativeSpeculationKind::DFlash2
                    | NativeSpeculationKind::Dmtp
                    | NativeSpeculationKind::GgufEagle3
            )
        );
        let admit_needs_reset = options.cold_start
            || (force_fresh_prefill && matches!(target, NativeSessionTarget::Conversation(_)));
        let admitted_turn = if admit_needs_reset {
            NativeDecoderTurnParticipant::admit_reset(self, target, &prompt_tokens)
        } else {
            NativeDecoderTurnParticipant::admit(self, target, &prompt_tokens)
        };
        let mut turn = match admitted_turn {
            Ok(turn) => turn,
            Err(error) => {
                self.scheduler.complete(session_id);
                return Err(error);
            }
        };

        self.last_speculative_stats = SpeculativeStats::default();
        let workspace = if resident_dispatch {
            Ok(())
        } else {
            let native = self
                .native_session
                .as_mut()
                .context("native decoder session is unavailable")?;
            native.prepare_request_conditioning().and_then(|()| {
                native
                    .prepare_generation_workspace_preserving_state(&prompt_tokens)
                    .map(crate::native_decode::accept_eager_workspace_preparation)
            })
        };
        if let Err(error) = workspace {
            self.scheduler.complete(session_id);
            return match turn.abort(self, crate::pipeline::TurnAbortReason::ExecutionFailure) {
                Ok(_) => Err(error),
                Err(rollback) => Err(error.context(format!(
                    "atomic native decoder turn failed during workspace preparation and its \
                     baseline restoration also failed: {rollback:#}"
                ))),
            };
        }
        if let Some(callback) = admission_callback.as_mut() {
            callback();
        }

        let mut pending_semantic_snapshot = None;
        let result = (|| -> anyhow::Result<NativeBufferedExecution> {
            if turn.baseline.resident_restore_cursor().is_some() {
                self.native_session
                    .as_mut()
                    .context("admitted Device decoder was removed before execution")?
                    .current_len = 0;
            }
            let mut prepared = if force_fresh_prefill {
                self.prepare_native_semantic_owner(target, identity)?;
                let native = self
                    .native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?;
                native.prepare_request_conditioning()?;
                native.reset()?;
                native.bind_logical_state(identity)?;
                self.native_active_session = Some(session_id);
                NativePreparedSessionPrompt {
                    prefix: crate::decode_loop::PreparedPrompt::Reused { tokens: 0 },
                    semantic_snapshot: None,
                }
            } else if let NativeTurnBaseline::Resident { length, .. } = &turn.baseline {
                NativePreparedSessionPrompt {
                    prefix: crate::decode_loop::PreparedPrompt::Exact { tokens: *length },
                    semantic_snapshot: None,
                }
            } else {
                self.prepare_native_session_prompt(
                    target,
                    identity,
                    &prompt_tokens,
                    &options,
                    control,
                )?
            };
            if matches!(target, NativeSessionTarget::Conversation(_)) && speculation.is_none() {
                turn.retain_exact_cpu_baseline(self, &prompt_tokens, &mut prepared.prefix)?;
            }
            pending_semantic_snapshot = prepared.semantic_snapshot;

            let mut result = {
                let mut stage_token = |token| {
                    if let Some(control) = control {
                        control.check(crate::pipeline::GenerationBoundary::BeforeWorkflowNode)?;
                    }
                    staged_output.stage(token)
                };
                // Borrowed before the mutable native-session borrow below.
                let tokenizer = self
                    .tokenizer
                    .as_ref()
                    .context("this package declares no tokenizer, so it cannot decode text")?;
                let runtime = &*self.workflow;
                let native = self
                    .native_session
                    .as_mut()
                    .context("native decoder session is unavailable")?;

                if let Some(plan) = speculation {
                    let driver = match plan.kind {
                        NativeSpeculationKind::NgramSimple(config) => {
                            crate::native_speculative::NativeSpeculativeDriver::new_ngram_simple(
                                native, config, plan.width,
                            )
                        }
                        NativeSpeculationKind::PromptLookup { ngram, max_tokens } => {
                            crate::native_speculative::NativeSpeculativeDriver::new_prompt_lookup(
                                native, ngram, max_tokens, plan.width,
                            )?
                        }
                        NativeSpeculationKind::NgramMap(_) | NativeSpeculationKind::NgramMod(_) => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation
                                    .context("Native n-gram plan lost its prepared proposer")?,
                            )
                        }
                        NativeSpeculationKind::Qwen4Mtp => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation.context(
                                    "Native Qwen4 MTP named request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::DFlash2 => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation.context(
                                    "Native DFlash2 named request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::Dmtp => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation.context(
                                    "Native DMTP named request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::GgufEagle3 => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation.context(
                                    "Native GGUF EAGLE-3 named request lost its prepared proposer",
                                )?,
                            )
                        }
                        NativeSpeculationKind::Eagle => crate::native_speculative::NativeSpeculativeDriver::from_execution(native,prepared_speculation.context("Native EAGLE named request lost its pre-admitted actual proposer")?),
                        NativeSpeculationKind::Draft => crate::native_speculative::NativeSpeculativeDriver::from_execution(
                            native,
                            prepared_speculation.context("named Native Draft request lost its pre-admitted actual proposer")?,
                        ),
                        NativeSpeculationKind::Mtp => {
                            crate::native_speculative::NativeSpeculativeDriver::from_execution(
                                native,
                                prepared_speculation.context(
                                    "named Native MTP plan lost its pre-admitted proposer",
                                )?,
                            )
                        }
                    };
                    let out = driver
                        .generate_prepared(
                            &prompt_tokens,
                            prepared.prefix,
                            &options,
                            &chain,
                            tokenizer,
                            block_runtime
                                .as_ref()
                                .context(
                                    "named speculative request lost its authored block runtime",
                                )?
                                .clone(),
                            &self.workflow,
                            &turn.output_authority,
                            &mut self.last_speculative_stats,
                            control,
                            Some(&mut stage_token),
                        )
                        .map(|prepared| NativeBufferedExecution::Speculative(Box::new(prepared)))?;
                    if let Ok(mut pool) = self.proposer_pool.lock() {
                        let strategy = match plan.kind {
                            NativeSpeculationKind::Qwen4Mtp => "mtp",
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
                            self.last_speculative_stats.verification_steps,
                            self.last_speculative_stats.proposed_tokens,
                            self.last_speculative_stats.accepted_tokens,
                        );
                    }
                    out
                } else {
                    native
                        .generate_incremental_with_callback_and_staged_observer(
                            &prompt_tokens,
                            prepared.prefix,
                            &options,
                            &chain,
                            tokenizer,
                            runtime,
                            control,
                            tool_observer.as_mut(),
                            Some(&mut stage_token),
                            match &mut turn.baseline {
                                NativeTurnBaseline::Resident { candidate, .. } => Some(candidate),
                                _ => None,
                            },
                        )
                        .map(|result| NativeBufferedExecution::Direct(Box::new(result)))?
                }
            };
            result.budget_cap = budget_cap;
            Ok(result)
        })();
        let result = result.and_then(|result| {
            staged_output.prepare_channels(&result)?;
            if let Some(control) = control {
                control.require_commit()?;
            }
            let history = self.admit_native_token_history(
                chain.allocation_scope().clone(),
                &prompt_tokens,
                &result.token_ids,
            )?;
            result.prepare_history(history)
        });
        super::turn_lifecycle::resolve_turn(
            "native decoder",
            self,
            turn,
            control,
            result,
            |engine, turn, prepared| {
                let restore_cursor = turn.baseline.resident_restore_cursor();
                let committed = turn.commit()?;
                if let Some(cursor) = restore_cursor {
                    engine
                        .native_session
                        .as_mut()
                        .expect("admitted resident decoder")
                        .current_len = cursor;
                } else if resident_dispatch {
                    engine.native_active_session = Some(session_id);
                }
                engine
                    .native_sessions
                    .get_mut(&session_id)
                    .expect("exclusive Native commit retains its logical owner")
                    .commit_version = next_version;
                let (result, history, map) = prepared.complete(committed)?;
                // Staging validation and cancellation must finish before any
                // durable history or retention policy changes. The exclusive
                // engine borrow keeps this admitted session present until here.
                let last_access = engine.touch_native_session();
                let state = engine
                    .native_sessions
                    .get_mut(&session_id)
                    .expect("admitted native session remains until turn resolution");
                state.tokens = history;
                state.retained_execution = None;
                if let Some(map) = map {
                    state.ngram_checkpoint = Some(map);
                }
                state.last_access = last_access;
                if let Some((key, snapshot)) = pending_semantic_snapshot.take() {
                    engine.prefix_cache.insert_snapshot(&key, snapshot);
                    engine.native_recurrent_prefix_stats.stores += 1;
                }
                Ok((result, ()))
            },
            |engine, result| {
                engine.evict_native_sessions(session_id);
                result.retained_cache_tokens = if transient_resident {
                    0
                } else {
                    engine
                        .native_session
                        .as_ref()
                        .context("committed Native cache is absent")?
                        .current_len()
                };
                Ok(())
            },
            |engine, turn, reason| turn.abort(engine, reason).map(|_| ()),
            |engine| {
                engine.scheduler.complete(session_id);
            },
            |(), _| staged_output.flush(callback),
        )
    }
}
