use super::*;

#[cfg(test)]
pub(super) fn stage_host_prefix_rewind(
    past: &HashMap<String, Tensor>,
    skip_names: &HashSet<String>,
    target_len: usize,
    allocator: &nxrt_session::HostTensorAllocator,
) -> anyhow::Result<Vec<(String, Tensor)>> {
    let mut rewound = Vec::new();
    for (name, tensor) in past {
        if skip_names.contains(name) {
            continue;
        }
        let axis = tensor
            .shape
            .len()
            .checked_sub(2)
            .with_context(|| format!("native KV tensor '{name}' rank is below 2"))?;
        rewound.push((
            name.clone(),
            nxrt_session::PendingHostTensor::new(
                prefix_slice(allocator, tensor, axis, target_len)
                    .with_context(|| format!("rewind native KV tensor '{name}'"))?,
            ),
        ));
    }
    let mut published = Vec::new();
    published
        .try_reserve_exact(rewound.len())
        .context("reserve test prefix result descriptors before publishing")?;
    for (name, tensor) in rewound {
        published.push((name, tensor.publish()));
    }
    Ok(published)
}

impl DecodeBackend for NativeDecodeSession {
    fn decode(&mut self, token_ids: &[TokenId], past_len: usize) -> anyhow::Result<LogitsBatch> {
        self.decode_with_step_inputs(token_ids, past_len, &[])
    }

    fn decode_argmax(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
    ) -> anyhow::Result<Option<u32>> {
        anyhow::ensure!(
            !self.has_resident_plan(),
            "trusted Device decoder requires the named Engine resident turn; use append-only conversation generation"
        );
        if let Some(cuda) = &self.cuda {
            cuda.ensure_state_restore_healthy()?;
        }
        if token_ids.is_empty() {
            bail!("native decode requires at least one token");
        }
        if past_len != self.current_len {
            bail!(
                "native decode past length mismatch: caller supplied {past_len}, adapter holds {}",
                self.current_len
            );
        }
        self.check_fixed_attention_context(past_len, token_ids.len())?;
        if self.route_prefill(token_ids.len()) {
            return self.run_prefill(token_ids.len(), split_prefill::Output::Greedy, |worker| {
                worker.decode_argmax(token_ids, 0)
            });
        }
        let Some(chunks) = prefill_chunk_plan_with_interactive_cap(
            self.prefill_chunk_size,
            self.interactive_prefill_chunk_cap,
            self.has_plugin_fused,
            self.has_sparse_indexed_attention,
            self.supports_padded_prefill_buckets(),
            false,
            self.fixed_attention_context,
            past_len,
            token_ids.len(),
        ) else {
            return self.decode_argmax_forward(token_ids, past_len);
        };
        // Only the last chunk's token is the prompt's continuation; the earlier
        // forwards exist to populate KV. They are still run through the same
        // entry point, so nothing about a chunk differs from a short prompt.
        let mut token = None;
        let mut offset = 0usize;
        for chunk_len in chunks {
            let slice = &token_ids[offset..offset + chunk_len];
            let past_len = self.current_len;
            token = self.decode_argmax_forward(slice, past_len)?;
            offset += chunk_len;
            if offset < token_ids.len()
                && let Some(scope) = self.prefill_progress.as_ref()
            {
                scope
                    .control
                    .check(crate::GenerationBoundary::AfterDecoderForward)?;
                scope
                    .control
                    .report_prompt_progress(crate::pipeline::PromptProgress {
                        total: scope.total,
                        cache: scope.cache,
                        processed: (scope.base_processed + offset).min(scope.total),
                        elapsed: scope.base_elapsed + scope.started.elapsed(),
                    })?;
            }
        }
        Ok(token)
    }

    fn supports_argmax(&self) -> bool {
        true
    }
}

impl NativeDecodeSession {
    /// Greedy sibling of [`Self::decode_with_step_inputs`] for a decoder whose
    /// graph declares per-step ports (an embedding input, and any other declared
    /// `Routed` port) that [`DecodeBackend::decode_argmax`] cannot carry.
    ///
    /// Returns `Ok(None)` whenever the step is not the captured single-token
    /// shape the device-argmax epilogue applies to — a multi-token prefill, a
    /// decoder whose step inputs are not capture-eligible, a non-CUDA session.
    /// The caller then falls back to logits, so this is a fast path and never a
    /// behaviour switch.
    pub(crate) fn decode_argmax_with_step_inputs(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        step_inputs: &[(String, Tensor)],
    ) -> anyhow::Result<Option<TokenId>> {
        if token_ids.len() != 1 || !self.captured_step_input_greedy_supported() {
            return Ok(None);
        }
        let rows = self.invocation_sequence_rows(token_ids, step_inputs)?;
        if !self.cuda_routed_step_capture_eligible(rows, step_inputs) {
            return Ok(None);
        }
        if past_len != self.current_len {
            bail!(
                "native decode past length mismatch: caller supplied {past_len}, adapter holds {}",
                self.current_len
            );
        }
        let total_len = past_len
            .checked_add(1)
            .context("native decode context length overflow")?;
        self.maybe_enable_decode_inline(token_ids);
        self.decode_cuda_captured_step_inputs_greedy(token_ids, past_len, total_len, step_inputs)
            .map(Some)
    }

    /// One prefill or decode forward over `token_ids`, with no chunking.
    fn decode_argmax_forward(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
    ) -> anyhow::Result<Option<u32>> {
        self.maybe_enable_decode_inline(token_ids);
        if self.cuda.is_some() {
            if token_ids.len() == 1 {
                // A decoder that declares per-step `inputs_embeds`/routed ports
                // cannot take the token-id-only greedy step below: that step
                // writes only the token id, so those persistent bindings would
                // replay whatever bytes they last held. Offer the captured
                // step-input epilogue first; it returns `None` whenever the step
                // is not that shape, and otherwise fails naming the port that
                // was not supplied instead of decoding without it.
                if let Some(token) =
                    self.decode_argmax_with_step_inputs(token_ids, past_len, &[])?
                {
                    return Ok(Some(token));
                }
                if self.has_eager_step_inputs() {
                    bail!(
                        "native CUDA decoder declares per-step inputs_embeds/routed ports, which \
                         the greedy argmax fast path cannot supply; drive this decoder through \
                         the workflow bindings that route those ports, or read logits and sample \
                         on the host"
                    );
                }
                return self.decode_cuda_greedy(token_ids[0], past_len).map(Some);
            }
            let token = self
                .decode_cuda(token_ids, past_len, &[], true)?
                .pop()
                .map(|logits| sample_greedy(&logits))
                .context("native CUDA decoder produced no logits")?;
            return Ok(Some(token));
        }
        if self.cpu_kv.is_some() {
            return match self.decode_cpu_inplace(
                token_ids,
                past_len,
                true,
                &[],
                cpu::NativeCpuForwardPurpose::Generation,
            )? {
                NativeCpuDecodeResult::Token(token) => Ok(Some(token)),
                NativeCpuDecodeResult::Logits(_) => unreachable!("greedy token decode requested"),
            };
        }
        match self.decode_cpu(
            token_ids,
            past_len,
            true,
            &[],
            cpu::NativeCpuForwardPurpose::Generation,
        )? {
            NativeCpuDecodeResult::Token(token) => Ok(Some(token)),
            NativeCpuDecodeResult::Logits(_) => unreachable!("greedy token decode requested"),
        }
    }

    /// Single-token sampled decode using the device/zero-copy sampler.
    pub(crate) fn decode_single_sampled(
        &mut self,
        token: TokenId,
        past_len: usize,
        params: &nxrt_ort::DeviceSampleParams,
    ) -> anyhow::Result<TokenId> {
        self.check_fixed_attention_context(past_len, 1)?;
        self.maybe_enable_decode_inline(&[token]);
        if self.cuda.is_some() {
            let logits = self
                .decode_cuda(&[token], past_len, &[], true)?
                .pop()
                .context("native CUDA decoder produced no logits")?;
            return Ok(tensor::sample_slice_f32(&logits, params));
        }
        let res = if self.cpu_kv.is_some() {
            self.decode_cpu_inplace_with_selection(
                &[token],
                past_len,
                cpu::NativeCpuSelection::Sampled(params),
                &[],
                cpu::NativeCpuForwardPurpose::Generation,
            )?
        } else {
            self.decode_cpu_with_selection(
                &[token],
                past_len,
                cpu::NativeCpuSelection::Sampled(params),
                &[],
                cpu::NativeCpuForwardPurpose::Generation,
            )?
        };
        match res {
            NativeCpuDecodeResult::Token(token) => Ok(token),
            NativeCpuDecodeResult::Logits(_) => unreachable!("sampled token decode requested"),
        }
    }

    pub(crate) fn set_prefill_progress(
        &mut self,
        scope: Option<crate::decode_loop::PrefillProgressScope>,
    ) {
        self.prefill_progress = scope;
    }

    /// Run `f` with an unwind-safe per-chunk prompt-progress scope installed;
    /// `Drop` guarantees `self.prefill_progress` is cleared even on panic.
    pub(crate) fn with_prefill_progress<T>(
        &mut self,
        scope: Option<crate::decode_loop::PrefillProgressScope>,
        f: impl FnOnce(&mut Self) -> T,
    ) -> T {
        struct Guard<'a>(&'a mut NativeDecodeSession);
        impl Drop for Guard<'_> {
            fn drop(&mut self) {
                self.0.prefill_progress = None;
            }
        }
        self.prefill_progress = scope;
        let guard = Guard(self);
        f(guard.0)
    }

    /// Bound the tokens per prefill forward.
    ///
    /// Set from `model.runtime_configurable.chunked_prefill.chunk_size` at load,
    /// which is the same metadata the flat ORT pipeline reads. Zero and `None`
    /// both mean "one forward for the whole prompt".
    pub(crate) fn has_plugin_fused(&self) -> bool {
        self.has_plugin_fused
    }

    pub(crate) fn has_valid_tokens_input(&self) -> bool {
        self.step_inputs
            .iter()
            .any(|binding| binding.source == NativeStepInputSource::ValidTokens)
    }

    /// Right-padded prefill buckets require `valid_tokens` (to freeze recurrent/conv/indexer
    /// state at the real prefix) and `logits_indices` (to select row `valid_rows - 1` rather
    /// than the padding tail); any declared conditioning outputs extract row `valid_rows - 1`.
    pub(crate) fn supports_padded_prefill_buckets(&self) -> bool {
        self.has_valid_tokens_input()
            && self
                .step_input_name(NativeStepInputSource::LogitsIndices)
                .is_some()
    }

    pub(crate) fn set_prefill_chunk_size(&mut self, chunk_size: Option<usize>) {
        self.prefill_chunk_size = chunk_size.and_then(NonZeroUsize::new);
        tracing::debug!(
            prefill_chunk_size = ?self.prefill_chunk_size.map(NonZeroUsize::get),
            "native decode prefill chunking configured from model metadata"
        );
    }

    /// Configure an optional interactive plugin/Metal prefill chunk cap without
    /// overriding explicit model metadata (`prefill_chunk_size`) or bypassing
    /// long-context scratch caps.
    pub(crate) fn set_interactive_prefill_chunk_cap(&mut self, cap: Option<usize>) {
        self.interactive_prefill_chunk_cap = cap.and_then(NonZeroUsize::new);
    }
}

impl NativeDecodeSession {
    pub fn activation_memory_plan_stats(&self) -> Option<crate::ActivationMemoryPlanSummary> {
        self.session.activation_memory_plan_stats().map(Into::into)
    }

    pub(super) fn rewind_inner(&mut self, target_len: usize) -> anyhow::Result<()> {
        #[cfg(test)]
        self.check_rewind_failure_for_test()?;
        if let Some(cuda) = &self.cuda {
            cuda.ensure_state_restore_healthy()?;
        }
        if target_len > self.current_len {
            bail!(
                "cannot rewind native KV from {} forward to {target_len}",
                self.current_len
            );
        }
        if target_len == self.current_len {
            return Ok(());
        }
        anyhow::ensure!(
            (self.compact_gqa.is_empty() && self.prefix_window.is_none()) || target_len == 0,
            "cannot rewind compact Native CPU GQA from {} to {target_len} by cursor: evicted window rows are not recoverable; restore a retained checkpoint or reset and replay",
            self.current_len
        );
        if let Some(state) = &mut self.cuda {
            // Option (b) default: invalidate the captured decode graph before the
            // KV roll-back (the eager verify path captures nothing, and the plain
            // M=1 path re-warms cleanly). Two dormant seams (both OFF by default)
            // would retain the graph across a contents-only rewind instead — the
            // rewind only zeros the mask tail + truncates the KV logical length,
            // leaving every binding's physical_shape/device_ptr fixed, so the
            // captured M=1 graph's replay signature stays valid: `retain_graph_on_rewind`
            // (option (c) padded verify capture) and `retain_decode_graph_across_spec`
            // (spec-decode retention). Retention on rewind alone is capture-safe,
            // but NOT sufficient for a speedup: the eager M>1 verify forward tears
            // the graph down every step regardless, and retaining across BOTH
            // sites is capture-unsafe until the verify workspace is pinned (see
            // the verify site + decision note). A full reset to `target_len == 0`
            // (between generations) always invalidates so a stale graph never
            // leaks into the next generation.
            let retain = state.retain_graph_on_rewind
                || (state.retain_decode_graph_across_spec && target_len != 0);
            if !retain {
                state.invalidate_graph(&mut self.session)?;
            }
            state.rewind(target_len)?;
            if target_len == 0 {
                // Generation-reset boundary: `rewind(0)` just re-zeroed the
                // recurrent/conv rolling caches, so a verify graph captured in the
                // previous generation would replay against reset state (and, on a
                // reused session across prompts, potentially stale bindings). Reset
                // the verify-dedicated sibling's captured graph and re-arm its
                // phase so the next generation re-warms + recaptures cleanly. This
                // is the ONLY place the verify sibling is reset — within a
                // generation it survives the per-step Primary teardowns because it
                // binds only fixed-capacity, non-moving external buffers plus its
                // own private interior arena (see `invalidate_graph`).
                self.session.reset_verify_sibling_device_graph()?;
                state.reset_verify_graph_phase();
            }
            self.current_len = target_len;
            return Ok(());
        }
        if self.cpu_kv.is_some() && target_len == 0 {
            // Stage the replacement host map before shrinking `cpu_kv` so a
            // failed allocation leaves both stores at their prior cursor.
            let initial = self.initial_replacement_map()?;
            if let Some(state) = &mut self.cpu_kv {
                state.set_logical_len(0)?;
            }
            self.past = initial;
            self.last_conditioning = None;
            self.current_len = 0;
            return Ok(());
        }
        if let Some(state) = &mut self.cpu_kv {
            if self.past.is_empty() {
                state.set_logical_len(target_len)?;
                self.current_len = target_len;
                return Ok(());
            }
            // Hybrid `cpu_kv` + `self.past`: validate `cpu_kv` rewind first,
            // fall through to stage `self.past` prefix slicing below, and
            // commit `cpu_kv.set_logical_len(target_len)` only after `self.past`
            // succeeds.
            state.validate_logical_len(target_len)?;
        }
        if target_len == 0 {
            if self.try_reset_shared_past_in_place()? {
                self.current_len = 0;
                self.kv_dirty_rows = 0;
                self.last_conditioning = None;
                return Ok(());
            }
            let initial = self.initial_replacement_map()?;
            self.past = initial;
            self.current_len = 0;
            self.kv_dirty_rows = 0;
            self.last_conditioning = None;
            return Ok(());
        }
        let mut skip_names = self.recurrent_past_names();
        // Every typed CSA/HCA state tensor is restored atomically. Record
        // buffers advance on a compression cursor rather than token count, and
        // fixed carries have no sequence axis at all; neither may enter generic
        // penultimate-axis prefix slicing.
        if !self.compressed_state.is_empty() {
            skip_names.extend(self.compressed_state.state_past_names().cloned());
        }
        let mut rewound = PendingPastMap::new(
            self.semantic_payload_scope.as_ref(),
            self.past.iter().map(|(name, value)| {
                Ok((name.as_str(), value.shape.len(), !skip_names.contains(name)))
            }),
        )?;
        let allocator = tensor::host_tensors_for_session(&self.session)?;
        for (name, value) in &self.past {
            if skip_names.contains(name) {
                rewound.insert_shared(name, Arc::clone(value));
            } else {
                let axis = self
                    .state_bindings
                    .get(name)
                    .and_then(|binding| binding.sequence_axis)
                    .or_else(|| value.shape.len().checked_sub(2))
                    .with_context(|| {
                        format!("native append state '{name}' has no declared sequence axis")
                    })?;
                let sliced = prefix_slice(&allocator, value, axis, target_len)
                    .with_context(|| format!("rewind native KV tensor '{name}'"))?;
                rewound.insert_owned(name, sliced, value.shape.len())?;
            }
        }
        let finished = rewound.finish()?;
        if let Some(state) = &mut self.cpu_kv {
            state.set_logical_len(target_len)?;
        }
        self.past = finished;
        self.current_len = target_len;
        Ok(())
    }
}

impl Drop for NativeDecodeSession {
    fn drop(&mut self) {
        if let Some(state) = &mut self.cuda {
            let _ = state.invalidate_graph(&mut self.session);
        }
    }
}

/// Owned I/O continuation of a Native decoder loop, independent of a temporary
/// borrow of the physical session. Sampling/decoder history remains in the
/// shared DecodeLoopState and ProcessorChain; reborrowing this adapter does not
/// reconstruct any of those response-scoped owners.
pub(crate) struct NativeLoopState {
    pub(crate) prompt_tokens: Vec<TokenId>,
    pub(crate) pending_tokens: Vec<TokenId>,
    /// Device-token-loop chain depth (`0` = disabled). When `>= 2`, a greedy
    /// step runs a device-resident chained replay that returns several tokens at
    /// once; `lookahead` buffers the tokens beyond the one returned to the loop
    /// so the shared loop keeps its per-token EOS / stop / callback semantics.
    pub(crate) device_loop_k: usize,
    pub(crate) lookahead: std::collections::VecDeque<TokenId>,
}

pub(crate) struct NativeLoopAdapter<'a> {
    pub(crate) session: &'a mut NativeDecodeSession,
    pub(crate) state: &'a mut NativeLoopState,
    pub(crate) resident: Option<&'a mut super::resident::ResidentCandidate>,
}

impl DecodeLoopBackend for NativeLoopAdapter<'_> {
    fn needs_workflow_inputs(
        &self,
        bindings: &std::collections::BTreeMap<String, String>,
        values: &crate::pipeline::PipelineTensors,
    ) -> bool {
        self.session.step_inputs.iter().any(|binding| {
            if binding.source == NativeStepInputSource::InputsEmbeds {
                return true;
            }
            if self
                .session
                .request_bindings
                .as_ref()
                .is_some_and(|frame| frame.contains_input(&binding.name))
            {
                return false;
            }
            let supplied = || {
                bindings
                    .get(&binding.name)
                    .is_some_and(|name| values.contains_key(name))
            };
            match binding.source {
                NativeStepInputSource::Routed => !binding.has_default || supplied(),
                NativeStepInputSource::PositionIds => supplied(),
                _ => false,
            }
        })
    }

    fn workflow_context_len(
        &self,
        bindings: &std::collections::BTreeMap<String, String>,
        values: &crate::pipeline::PipelineTensors,
    ) -> anyhow::Result<usize> {
        let rows = if let Some(name) = self
            .session
            .step_input_name(NativeStepInputSource::InputsEmbeds)
        {
            let tensor = bindings.get(name).and_then(|key| values.get(key)).with_context(|| format!("Native embedding port '{name}' needs the actual current producer value before forward"))?;
            match tensor.shape() {
                [1, rows, _] if *rows > 0 => usize::try_from(*rows)
                    .context("Native embedding sequence length exceeds this platform")?,
                shape => anyhow::bail!(
                    "Native embedding port '{name}' requires nonempty [1,S,H], got {shape:?}; bind a single actual sequence"
                ),
            }
        } else {
            self.state.pending_tokens.len()
        };
        self.session
            .current_len()
            .checked_add(rows)
            .context("Native workflow physical context length overflows")
    }

    fn next_logits_with_workflow_inputs(
        &mut self,
        component: &str,
        bindings: &std::collections::BTreeMap<String, String>,
        values: &crate::pipeline::PipelineTensors,
    ) -> anyhow::Result<LogitsRow> {
        anyhow::ensure!(
            self.state.lookahead.is_empty(),
            "Native workflow decoder '{component}' cannot use buffered device tokens with newly evaluated step inputs; disable token-loop lookahead for this invocation"
        );
        let allocator = tensor::host_tensors_for_session(&self.session.session)?;
        struct InvocationInputs(Vec<(String, Tensor)>);
        impl Drop for InvocationInputs {
            fn drop(&mut self) {
                for (_, tensor) in self.0.drain(..) {
                    drop(nxrt_session::PendingHostTensor::new(tensor));
                }
            }
        }
        let mut tensors = InvocationInputs(Vec::new());
        for binding in &self.session.step_inputs {
            if !matches!(
                binding.source,
                NativeStepInputSource::InputsEmbeds
                    | NativeStepInputSource::PositionIds
                    | NativeStepInputSource::Routed
            ) || self
                .session
                .request_bindings
                .as_ref()
                .is_some_and(|frame| frame.contains_input(&binding.name))
            {
                continue;
            }
            let source = bindings
                .get(&binding.name)
                .and_then(|name| values.get(name));
            let Some(source) = source else {
                // Ordinary text may leave the optional workflow coordinates
                // unbound; the decoder then generates its usual positions.
                anyhow::ensure!(
                    binding.has_default || binding.source == NativeStepInputSource::PositionIds,
                    "Native workflow decoder '{component}' step input '{}' has no materialized producer value; bind its required invocation port",
                    binding.name
                );
                continue;
            };
            tensors.0.push((
                binding.name.clone(),
                crate::pipeline::value_to_native_tensor(
                    component,
                    &binding.name,
                    source,
                    &allocator,
                )?,
            ));
        }
        // These new conversion owners remain private across every shape/forward error.
        self.session
            .decode_next_logits_with_step_inputs(
                &self.state.pending_tokens,
                self.session.current_len(),
                &tensors.0,
            )?
            .pop()
            .context("Native workflow decoder produced no logits")
    }
    fn context_len(&self) -> usize {
        self.session.current_len() + self.state.pending_tokens.len()
    }

    fn processor_prompt_tokens(&self) -> &[TokenId] {
        &self.state.prompt_tokens
    }

    fn next_logits(&mut self) -> anyhow::Result<LogitsRow> {
        if let Some(candidate) = &mut self.resident {
            return self
                .session
                .resident_next_logits(candidate, &self.state.pending_tokens);
        }
        let past_len = self.session.current_len();
        self.session
            .decode_next_logits_with_step_inputs(&self.state.pending_tokens, past_len, &[])?
            .pop()
            .context("native decoder produced no logits")
    }

    fn greedy_fastpath_supported(&self) -> bool {
        self.resident.is_none()
            && (self.session.cuda.is_none()
                || self
                    .session
                    .cuda
                    .as_ref()
                    .is_some_and(DecodeCudaState::greedy_fastpath_supported))
    }

    fn next_token_greedy(&mut self) -> anyhow::Result<TokenId> {
        if self.state.pending_tokens.len() != 1 {
            let past_len = self.session.current_len();
            return self
                .session
                .decode_argmax(&self.state.pending_tokens, past_len)?
                .context("native decoder did not return an argmax token");
        }
        // Serve buffered tokens from a prior device-token-loop chain first; the
        // device already advanced past them, so no forward is run here.
        if let Some(token) = self.state.lookahead.pop_front() {
            return Ok(token);
        }
        if self.state.device_loop_k >= 2 {
            let past_len = self.session.current_len();
            let seed = self.state.pending_tokens[0];
            let mut tokens =
                self.session
                    .decode_cuda_greedy_loop(seed, past_len, self.state.device_loop_k)?;
            if tokens.is_empty() {
                bail!("native device token loop returned no tokens");
            }
            let first = tokens.remove(0);
            self.state.lookahead.extend(tokens);
            return Ok(first);
        }
        let past_len = self.session.current_len();
        self.session
            .decode_argmax(&self.state.pending_tokens, past_len)?
            .context("native decoder did not return an argmax token")
    }

    fn commit_token(&mut self, token_id: TokenId) -> anyhow::Result<()> {
        self.state.pending_tokens.clear();
        self.state.pending_tokens.push(token_id);
        Ok(())
    }

    fn sampled_fastpath_supported(&self) -> bool {
        self.resident.is_none() && self.session.cuda.is_none()
    }

    fn next_token_sampled(
        &mut self,
        params: &nxrt_ort::DeviceSampleParams,
    ) -> anyhow::Result<Option<TokenId>> {
        if self.state.pending_tokens.len() != 1 || !tensor::supports_fast_sample(params) {
            return Ok(None);
        }
        let past_len = self.session.current_len();
        self.session.check_fixed_attention_context(past_len, 1)?;
        self.session
            .maybe_enable_decode_inline(&self.state.pending_tokens);
        let res = if self.session.cpu_kv.is_some() {
            self.session.decode_cpu_inplace_with_selection(
                &self.state.pending_tokens,
                past_len,
                cpu::NativeCpuSelection::Sampled(params),
                &[],
                cpu::NativeCpuForwardPurpose::Generation,
            )?
        } else {
            self.session.decode_cpu_with_selection(
                &self.state.pending_tokens,
                past_len,
                cpu::NativeCpuSelection::Sampled(params),
                &[],
                cpu::NativeCpuForwardPurpose::Generation,
            )?
        };
        match res {
            NativeCpuDecodeResult::Token(token) => Ok(Some(token)),
            NativeCpuDecodeResult::Logits(_) => unreachable!("sampled token decode requested"),
        }
    }

    fn set_prefill_progress(&mut self, scope: Option<crate::decode_loop::PrefillProgressScope>) {
        self.session.set_prefill_progress(scope);
    }
}
