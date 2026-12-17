//! Speculative M>1 verify graph capture and Lever-B capture probes on `NativeDecodeSession`.

use super::*;

impl NativeDecodeSession {
    /// Option-c native MTP verify capture (WP4). Allocate the persistent padded
    /// `[1, M]` token / position, `[1, M, vocab]` logits and `[1, M, ...]`
    /// auxiliary device bindings the captured fixed-M verify forward needs, pin
    /// the main executor's StepScoped workspace at the M=K peak (capture-safe),
    /// and route the main executor's CUDA-graph slot to `Verify` so the captured
    /// verify graph never touches the M=1 decode graph (`Primary`, driven by the
    /// decode-inline sibling on a hybrid recurrent model).
    ///
    /// `M = width` is derived from the caller's `num_speculative_tokens + 1`; no
    /// hardcoded dims — every padded shape is widened from the live decode
    /// binding's own physical shape. A no-op (`verify_width` stays `None`, eager
    /// verify path in force) when: not a CUDA graph-enabled session, already
    /// configured, `width < 2`, the decoder needs eager per-step inputs
    /// (inputs_embeds / routed ports), the token input is not int64, a
    /// multi-axis (mrope) position binding is present, the model carries no
    /// recurrent state (so decode is NOT routed to the inline sibling and the
    /// main-exec Primary slot is still the decode graph — retargeting it would
    /// break greedy), or any logits/aux output does not collapse query-seq to a
    /// unit `len-2` axis.
    pub(crate) fn configure_verify_capture(&mut self, width: usize) -> anyhow::Result<()> {
        if width < 2 || self.has_eager_step_inputs() || !self.has_recurrent_state() {
            return Ok(());
        }
        // Capturing the M=K verify into the `Verify` graph slot runs on a
        // verify-DEDICATED sibling executor (built below) whose interior
        // device-buffer arena is private. This is what finally makes the verify
        // graph capturable AND replayable: the interleaved M=1 base decode /
        // commit re-advance run on the SEPARATE main executor, so they can no
        // longer resize the shared interior scratch the M=K verify graph baked
        // (the `Slice [1,2] vs [1,1]` decline). The sibling shares only the
        // immutable weights + EP with the main executor, binds the identical
        // persistent external KV/recurrent-state buffers through `state.bindings`,
        // and drives the EP's independent `Verify` slot — so the M=1 `Primary`
        // decode graph and the M=K `Verify` graph coexist and each replays by
        // shape key. This is available for ANY model with recurrent state (the
        // sibling is a plain structural clone, no decode-inline requirement).
        // Gather the padded binding plan from the live decode bindings (immutable
        // borrow), then allocate (session borrow), then store (state borrow).
        struct VerifyBindingPlan {
            token_name: String,
            token_dtype: DataType,
            token_shape: Vec<usize>,
            position: Option<(String, DataType, Vec<usize>)>,
            logits_name: String,
            logits_dtype: DataType,
            logits_shape: Vec<usize>,
            aux: Vec<(String, DataType, Vec<usize>)>,
        }
        let plan = {
            let Some(state) = self.cuda.as_ref() else {
                return Ok(());
            };
            if !state.graph_enabled || state.verify_width.is_some() {
                return Ok(());
            }
            if state.logits_indices_binding.is_some() {
                return Ok(());
            }
            if state.position_ids_binding.is_some() && state.position_rank != 1 {
                return Ok(());
            }
            let token = &state.bindings[state.input_ids_binding];
            if token.dtype != DataType::Int64 {
                return Ok(());
            }
            let token_name = token.input_name().to_string();
            let token_dtype = token.dtype;
            let Some(token_shape) = widen_query_last(token.physical_shape(), width) else {
                return Ok(());
            };
            let position = match state.position_ids_binding {
                Some(idx) => {
                    let binding = &state.bindings[idx];
                    let Some(shape) = widen_query_last(binding.physical_shape(), width) else {
                        return Ok(());
                    };
                    Some((binding.input_name().to_string(), binding.dtype, shape))
                }
                None => None,
            };
            let logits = &state.bindings[state.logits_binding];
            let logits_name = logits
                .output_name()
                .context("verify capture: logits binding has no output name")?
                .to_string();
            let Some(logits_shape) = widen_query_seq(logits.physical_shape(), width) else {
                return Ok(());
            };
            let mut aux = Vec::new();
            for idx in state.auxiliary_binding_range.clone() {
                let binding = &state.bindings[idx];
                let name = binding
                    .output_name()
                    .context("verify capture: auxiliary binding has no output name")?
                    .to_string();
                let Some(shape) = widen_query_seq(binding.physical_shape(), width) else {
                    return Ok(());
                };
                aux.push((name, binding.dtype, shape));
            }
            VerifyBindingPlan {
                token_name,
                token_dtype,
                token_shape,
                position,
                logits_name,
                logits_dtype: state.logits_dtype,
                logits_shape,
                aux,
            }
        };

        let token_binding = self.session.allocate_device_binding(
            plan.token_name,
            None::<String>,
            plan.token_dtype,
            plan.token_shape.clone(),
            plan.token_shape,
        )?;
        let position_binding = match plan.position {
            Some((name, dtype, shape)) => Some(self.session.allocate_device_binding(
                name,
                None::<String>,
                dtype,
                shape.clone(),
                shape,
            )?),
            None => None,
        };
        let logits_binding = self.session.allocate_device_output_binding(
            plan.logits_name,
            plan.logits_dtype,
            plan.logits_shape.clone(),
            plan.logits_shape,
        )?;
        let mut aux_bindings = Vec::with_capacity(plan.aux.len());
        for (name, dtype, shape) in plan.aux {
            aux_bindings.push(self.session.allocate_device_output_binding(
                name,
                dtype,
                shape.clone(),
                shape,
            )?);
        }

        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        state.verify_token_binding = Some(token_binding);
        state.verify_position_binding = position_binding;
        state.verify_logits_binding = Some(logits_binding);
        state.verify_aux_bindings = aux_bindings;
        state.verify_width = Some(width);
        state.verify_graph_phase = DecodeCudaGraphPhase::NeedsWarmup;

        // Build the verify-dedicated sibling executor: a structural clone of the
        // main graph with its OWN interior device-buffer arena, driving the
        // `Verify` graph slot. The fixed M=k+1 verify forward runs here so its
        // JIT-sized interior scratch (e.g. the `[1,M]` `Slice` output) is never
        // resized by the interleaved M=1 base decode on the main executor — the
        // shared-arena clobber that previously made the verify capture decline.
        // The sibling shares the main executor's weights + EP, so it binds the
        // identical persistent external KV/recurrent-state buffers supplied
        // through `state.bindings`; only interior scratch is private. It always
        // runs at the constant M=k+1 shape, and its StepScoped workspace is pinned
        // (in `build_verify_sibling`) so its captured graph's scratch pointer is
        // stable across replays; the main executor's M=1 decode keeps its natural
        // (unpinned) workspace on the `Primary` slot.
        self.session.enable_verify_sibling()?;

        // Blocker B: with the verify running on its own sibling, the ONLY thing
        // still tearing down the M=1 `Primary` decode graph every spec step is the
        // contents-only KV roll-back in `commit_recurrent_state_to_accepted`
        // (`rewind_inner` at a non-zero `target_len`). That rewind leaves every
        // binding's physical_shape/device_ptr fixed (it only zeros the mask tail +
        // truncates the KV logical length), so the captured M=1 graph's replay
        // signature stays valid across it — exactly the contents-only case the
        // `retain_decode_graph_across_spec` seam was built for. Its historical
        // caveat ("the eager M>1 verify tears the graph down every step
        // regardless, and retaining is capture-unsafe until the verify workspace
        // is pinned") is now resolved: the verify is a separate, workspace-pinned
        // sibling and never touches the Primary slot. Enabling retention here lets
        // the Primary graph replay across the spec rewind while the per-token
        // (M=1) re-advance replays it too. Scoped to verify-capture (recurrent
        // MTP): greedy has no `verify_width`, never hits a non-zero rewind, and is
        // left byte-identical. A generation reset (`target_len == 0`) still
        // invalidates, so no stale graph leaks across prompts.
        if let Some(state) = self.cuda.as_mut() {
            state.retain_decode_graph_across_spec = true;
        }
        Ok(())
    }

    /// True once [`Self::configure_verify_capture`] has installed the fixed-M
    /// verify capture (the padded bindings + Verify graph slot are live).
    #[allow(dead_code)] // diagnostics accessor; also exercised by verify_capture_helper_tests
    pub(crate) fn verify_capture_active(&self) -> bool {
        self.cuda
            .as_ref()
            .is_some_and(|state| state.verify_width.is_some())
    }

    /// The configured fixed verify width M (= k+1), or `None` when verify capture
    /// is not active.
    pub(crate) fn verify_capture_width(&self) -> Option<usize> {
        self.cuda.as_ref().and_then(|state| state.verify_width)
    }

    /// Run the fixed-M verify forward through the captured `Verify` graph slot
    /// (option-c): swap the persistent padded bindings into the device binding
    /// vector, drive the warm-up → arm(capture) → replay state machine on the
    /// main executor's Verify slot, read the `[1, M, vocab]` logits into `M`
    /// host rows, then swap the M=1 decode bindings back. Only called when
    /// `token_ids.len()` equals the configured `M` (the caller falls back to the
    /// eager path otherwise). Advances the KV logical length to `total_len`; the
    /// destructive recurrent/conv advance it performs is discarded by the
    /// driver's snapshot→restore→re-advance commit.
    pub(super) fn run_verify_captured(
        &mut self,
        token_ids: &[TokenId],
        past_len: usize,
        total_len: usize,
    ) -> anyhow::Result<Vec<Vec<f32>>> {
        let m = token_ids.len();
        let _verify_span = self
            .trace
            .span("native_decode_verify_captured", "spec")
            .with_args(Args::new().with("rows", m as u64));
        // Write the padded token ids + positions into their persistent device
        // bindings (stable pointers, so the captured graph replays against them).
        {
            let state = self
                .cuda
                .as_mut()
                .context("CUDA decode state is not initialized")?;
            let mut token_bytes = Vec::with_capacity(m * 8);
            for &id in token_ids {
                token_bytes.extend_from_slice(&i64::from(id).to_ne_bytes());
            }
            state
                .verify_token_binding
                .as_mut()
                .context("verify capture: missing padded token binding")?
                .write_bytes(0, &token_bytes)?;
            if let Some(position) = state.verify_position_binding.as_mut() {
                let mut position_bytes = Vec::with_capacity(m * 8);
                for pos in past_len..total_len {
                    position_bytes.extend_from_slice(&(pos as i64).to_ne_bytes());
                }
                position.write_bytes(0, &position_bytes)?;
            }
        }

        // Swap the padded bindings into the persistent vector, run the verify
        // graph phase on the verify-DEDICATED sibling executor (which drives the
        // `Verify` slot and owns its private interior arena), then swap the M=1
        // decode bindings back — unconditionally, even on error. The main
        // executor stays on `Primary` throughout: the M=1 decode graph is never
        // touched by the verify, and the sibling's `Verify` graph coexists with
        // it (both replay independently by shape key).
        self.cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?
            .swap_verify_bindings();
        let outcome = self.run_verify_graph_phase(m);
        self.cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?
            .swap_verify_bindings();
        let logits = outcome?;

        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        state.set_logical_len(total_len)?;
        self.current_len = total_len;
        Ok(logits)
    }

    /// Drive the Verify-slot capture state machine for one fixed-M verify forward
    /// (assumes the padded bindings are already swapped into `state.bindings`),
    /// then read the `[1, M, vocab]` logits into `m` host rows. Mirrors
    /// [`DecodeCudaState::run_one_token`] but on the Verify slot with its own
    /// `verify_graph_phase` and counters.
    /// Decide the verify-graph phase after a captured verify graph is retired by
    /// a host-signature clobber. The first couple of clobbers re-warm (in case
    /// the churn was a one-off KV-bucket growth that self-stabilizes), but a
    /// persistent clobber latches to `Unsupported` so the verify runs plain eager
    /// with no recapture overhead (never worse than the pre-option-c path). With
    /// the verify-dedicated sibling executor (private interior arena, own `Verify`
    /// slot), the M=1 decode no longer clobbers this graph, so at steady state
    /// invalidations should stop and the graph replays every step.
    pub(super) fn verify_phase_after_invalidation(invalidations: u64) -> DecodeCudaGraphPhase {
        const MAX_VERIFY_RECAPTURES: u64 = 2;
        if invalidations >= MAX_VERIFY_RECAPTURES {
            DecodeCudaGraphPhase::Unsupported
        } else {
            DecodeCudaGraphPhase::NeedsWarmup
        }
    }

    pub(super) fn run_verify_graph_phase(&mut self, m: usize) -> anyhow::Result<Vec<Vec<f32>>> {
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        if !state.graph_enabled {
            self.session
                .run_verify_sibling_with_device_bindings(&[], &mut state.bindings[..])?;
        } else {
            match state.verify_graph_phase {
                DecodeCudaGraphPhase::NeedsWarmup => {
                    // Warm the M=K shape on the verify sibling so it JIT-sizes its
                    // private interior arena to the M=K peak once; the capture
                    // below then performs no device alloc/free inside the region.
                    self.session
                        .run_verify_sibling_with_device_bindings(&[], &mut state.bindings[..])?;
                    state.verify_graph_phase = DecodeCudaGraphPhase::Armed;
                }
                DecodeCudaGraphPhase::Armed => {
                    match self
                        .session
                        .try_capture_verify_sibling_with_device_bindings(
                            &[],
                            &mut state.bindings[..],
                        )? {
                        DeviceGraphCaptureResult::Captured(outputs) => {
                            if outputs.iter().any(Option::is_some) {
                                bail!(
                                    "captured CUDA verify forward unexpectedly materialized a host output"
                                );
                            }
                            state.verify_graph_captures += 1;
                            state.verify_graph_phase = DecodeCudaGraphPhase::Ready;
                            tracing::debug!(
                                rows = m,
                                captures = state.verify_graph_captures,
                                "native CUDA verify graph captured"
                            );
                        }
                        DeviceGraphCaptureResult::NotCapturable(report) => {
                            state.verify_graph_fallbacks += 1;
                            state.verify_graph_phase = DecodeCudaGraphPhase::Unsupported;
                            trace_capture_declines(&self.trace, &report);
                            let reason = report.to_string();
                            state.graph_decline_reason = Some(reason.clone());
                            tracing::warn!(
                                "native CUDA verify graph capture disabled for this generation: {reason}"
                            );
                            self.session.run_verify_sibling_with_device_bindings(
                                &[],
                                &mut state.bindings[..],
                            )?;
                        }
                    }
                }
                DecodeCudaGraphPhase::Ready => {
                    // The verify runs on a DEDICATED sibling executor with its own
                    // interior device-buffer arena and its own `Verify` graph slot,
                    // so the interleaved M=1 base decode / commit re-advance on the
                    // main executor (Primary slot) can no longer resize the interior
                    // scratch this M=K graph baked. A replay can still legitimately
                    // retire the graph (a control-flow branch flip, or a first-time
                    // KV-bucket growth), so keep the graceful path: count the
                    // invalidation, run eagerly to still produce this step's logits,
                    // re-warm once (self-stabilizing), and only latch to
                    // permanent-eager if churn persists.
                    match self
                        .session
                        .replay_verify_sibling_device_graph(&mut state.bindings[..])
                    {
                        Ok(true) => {
                            state.verify_graph_replays += 1;
                        }
                        Ok(false) => {
                            state.verify_graph_replays += 1;
                            state.verify_graph_invalidations += 1;
                            state.verify_graph_phase = Self::verify_phase_after_invalidation(
                                state.verify_graph_invalidations,
                            );
                            self.session.run_verify_sibling_with_device_bindings(
                                &[],
                                &mut state.bindings[..],
                            )?;
                        }
                        Err(_) => {
                            state.verify_graph_invalidations += 1;
                            state.verify_graph_phase = Self::verify_phase_after_invalidation(
                                state.verify_graph_invalidations,
                            );
                            self.session.run_verify_sibling_with_device_bindings(
                                &[],
                                &mut state.bindings[..],
                            )?;
                        }
                    }
                }
                DecodeCudaGraphPhase::Unsupported => {
                    self.session
                        .run_verify_sibling_with_device_bindings(&[], &mut state.bindings[..])?;
                }
            }
        }

        // Read the padded [1, M, vocab] logits (swapped into the logits slot).
        let vocab = *state
            .logits_shape
            .last()
            .context("CUDA logits shape has no vocabulary dimension")?;
        let bytes = state.bindings[state.logits_binding].read_bytes()?;
        let tensor = Tensor::from_raw(state.logits_dtype, vec![1, m, vocab], &bytes)?;
        let logits = extract_logits(&tensor)?;
        if logits.iter().flatten().any(|value| !value.is_finite()) {
            bail!("native CUDA verify forward produced non-finite logits");
        }
        Ok(logits)
    }

    /// THROWAWAY Lever-B Phase-0 capture-stability probe (leverb-phase0).
    ///
    /// NOT wired into any decode path — invoked only by the `#[ignore]`d
    /// `leverb_phase0_probe` test. It attempts to CUDA-graph capture a single
    /// fixed-shape `[1, m]` (padded M=K) forward against the existing persistent
    /// KV/mask/logits bindings and, if the capture instantiates, replays it
    /// `replays` times, timing each replay wall (the replay is synchronized by a
    /// D2H read of the logits binding, mirroring the real per-step logits sync).
    ///
    /// This measures Phase-0 pass criteria (a) "instantiates capture-safe" and
    /// (c) "per-verify replay wall" on the REAL batched GQA/GEMM (`MatMulNBits`)
    /// kernels — it does not hand-roll a toy graph. It deliberately does NOT
    /// commit KV or advance the logical length: the captured/replayed forward
    /// dirties device KV, and KV-commit correctness is explicitly out of Phase-0
    /// scope, so the caller MUST discard the session afterwards.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn leverb_phase0_capture_attempt(
        &mut self,
        m: usize,
        replays: usize,
    ) -> anyhow::Result<LeverBPhase0CaptureAttempt> {
        let past_len = self.current_len;
        let total_len = past_len
            .checked_add(m)
            .context("leverb phase0 probe length overflow")?;
        let token_input = self
            .step_input_name(NativeStepInputSource::TokenIds)
            .context("native CUDA decoder has no token input binding")?
            .to_owned();
        let position_input = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .map(str::to_owned);

        // Build the fixed padded `[1, m]` token/position inputs. Token *values*
        // are irrelevant to Phase-0 (acceptance/KV correctness is out of scope);
        // a constant id keeps the shape fixed so a captured graph can replay
        // without re-instantiation.
        let ids = vec![1_i64; m];
        let input_ids = Tensor::from_i64(&[1, m], &ids)?;
        let mut owned: Vec<(String, Tensor)> = Vec::with_capacity(2);
        owned.push((token_input, input_ids));
        if let Some(position_ids_name) = position_input {
            owned.push((
                position_ids_name,
                self.build_step_positions(past_len, total_len)?,
            ));
        }

        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        if total_len > state.capacity.max_len {
            bail!("{}", state.capacity_exceeded_error(total_len));
        }
        // Keep the whole probe inside one physical bucket: growth is a capture
        // boundary and is exercised separately by the M=1 stability loop.
        let grew = state.ensure_capacity(&mut self.session, total_len)?;
        state.extend_mask(if grew { 0 } else { past_len }, total_len, total_len)?;
        // Start from a clean graph slot so the capture attempt is unambiguous.
        state.invalidate_graph(&mut self.session)?;

        let borrowed = owned
            .iter()
            .map(|(name, tensor)| (name.as_str(), tensor))
            .collect::<Vec<_>>();
        let base = state.base_binding_count;

        let alloc_before = self.session.device_allocation_counts();
        let capture = self
            .session
            .try_capture_with_device_bindings(&borrowed, &mut state.bindings[..base])?;
        let alloc_after = self.session.device_allocation_counts();
        let alloc_delta = match (alloc_before, alloc_after) {
            (Some(before), Some(after)) => Some((
                after.allocations.saturating_sub(before.allocations),
                after.frees.saturating_sub(before.frees),
            )),
            _ => None,
        };
        let segments = self.session.captured_graph_segment_count();

        let mut attempt = LeverBPhase0CaptureAttempt {
            rows: m,
            past_len,
            bucket: state.max_len,
            captured: false,
            segments,
            decline: None,
            alloc_delta,
            warm_alloc_delta: None,
            replay_walls_ns: Vec::new(),
            seam_summary: None,
            warm_argmax: Vec::new(),
            replay_argmax: Vec::new(),
            logits_byte_identical: None,
        };

        match capture {
            DeviceGraphCaptureResult::Captured(outputs) => {
                attempt.captured = true;
                if outputs.iter().any(Option::is_some) {
                    // A materialized (host-returned) output means the padded M=K
                    // logits do not fit the single-token logits binding; still a
                    // capture, but record it as a decline note for the findings.
                    attempt.decline = Some(
                        "captured, but the forward materialized a host output (padded logits do not fit the single-token logits binding)".to_string(),
                    );
                }
                for _ in 0..replays {
                    let start = std::time::Instant::now();
                    let still_valid = self
                        .session
                        .replay_device_graph(&mut state.bindings[..base])?;
                    // Force stream completion with a D2H read of the logits
                    // binding (the real hot path syncs on the per-step logits
                    // read); this makes the wall the GPU-inclusive replay time.
                    let _ = state.bindings[state.logits_binding].read_bytes()?;
                    attempt
                        .replay_walls_ns
                        .push(start.elapsed().as_nanos() as u64);
                    if !still_valid {
                        break;
                    }
                }
            }
            DeviceGraphCaptureResult::NotCapturable(report) => {
                attempt.decline = Some(report.to_string());
            }
        }
        // Leave the graph slot clean; state is intentionally left dirty.
        state.invalidate_graph(&mut self.session)?;
        Ok(attempt)
    }

    /// THROWAWAY Lever-B **Increment-0** capture attempt (leverb-increment0):
    /// the same real M=K forward as [`Self::leverb_phase0_capture_attempt`], but
    /// with the three capture-enablement fixes the Phase-0 (a)-FAIL identified,
    /// applied as a test-only overlay (NOT wired into the decode path):
    ///
    ///   1. **Persistent padded `[1, m, vocab]` logits binding.** The production
    ///      logits binding is single-token `[1, 1, vocab]`, so an M=K forward's
    ///      `[1, m, vocab]` logits do not fit and materialize to the host — which
    ///      makes capture reject ("every graph output must use a persistent
    ///      device binding"). A fresh padded output binding for the same logits
    ///      output name lands them in device memory instead.
    ///   2. **Alloc-free captured region via a pre-capture warm forward at the
    ///      M=K shape.** The capture-safe scratch arena is grown by a normal
    ///      `run_with_device_bindings` at `[1, m]` *before* `BeginCapture`, so the
    ///      captured region itself performs no device alloc/free (#854/#867).
    ///   3. **KV-symbol pin** — inherited: the constructor already pins the
    ///      fixed-capacity KV seq symbols for a graph-enabled session, so the
    ///      batched GQA attention nodes admit capture at any query width `m`.
    ///
    /// Like the Phase-0 probe this dirties device KV (KV-commit correctness is
    /// out of scope) and does NOT advance the logical length, so the caller MUST
    /// discard the session afterwards. It drives the real batched GQA/GEMM M=K
    /// kernels through the real persistent KV/mask bindings — it does not
    /// hand-roll a toy graph. The padded token/position/logits bindings are
    /// swapped into the persistent binding vector for the duration of the
    /// attempt and restored before returning.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn leverb_increment0_capture_attempt(
        &mut self,
        m: usize,
        replays: usize,
    ) -> anyhow::Result<LeverBPhase0CaptureAttempt> {
        self.leverb_increment0_capture_attempt_inner(m, replays, None, false)
    }

    /// Captured-vs-eager token-parity variant of the Increment-0 probe: writes
    /// the supplied `tokens` (cycled to fill the M rows) instead of a constant,
    /// records the EAGER warm-forward per-row argmax and the CAPTURED replay
    /// per-row argmax, and compares the raw logits bytes. This fills the
    /// "captured M=K == eager M=K, same Marlin config, no tiled oracle" cell.
    #[cfg(all(test, feature = "native-cuda"))]
    pub(crate) fn leverb_increment0_token_parity_attempt(
        &mut self,
        m: usize,
        tokens: &[i64],
    ) -> anyhow::Result<LeverBPhase0CaptureAttempt> {
        self.leverb_increment0_capture_attempt_inner(m, 1, Some(tokens), true)
    }

    #[cfg(all(test, feature = "native-cuda"))]
    pub(super) fn leverb_increment0_capture_attempt_inner(
        &mut self,
        m: usize,
        replays: usize,
        tokens: Option<&[i64]>,
        collect_parity: bool,
    ) -> anyhow::Result<LeverBPhase0CaptureAttempt> {
        let past_len = self.current_len;
        let total_len = past_len
            .checked_add(m)
            .context("leverb increment0 probe length overflow")?;
        let token_input = self
            .step_input_name(NativeStepInputSource::TokenIds)
            .context("native CUDA decoder has no token input binding")?
            .to_owned();
        let position_input = self
            .step_input_name(NativeStepInputSource::PositionIds)
            .map(str::to_owned);

        // Resolve the immutable facts we need from state before allocating the
        // padded bindings (which borrows `self.session`); the two live on
        // disjoint fields so both borrows coexist.
        let state = self
            .cuda
            .as_mut()
            .context("CUDA decode state is not initialized")?;
        if total_len > state.capacity.max_len {
            bail!("{}", state.capacity_exceeded_error(total_len));
        }
        let grew = state.ensure_capacity(&mut self.session, total_len)?;
        state.extend_mask(if grew { 0 } else { past_len }, total_len, total_len)?;
        state.invalidate_graph(&mut self.session)?;

        let bucket = state.max_len;
        let vocab = *state
            .logits_shape
            .last()
            .context("CUDA logits shape has no vocabulary dimension")?;
        let logits_dtype = state.logits_dtype;
        let logits_index = state.logits_binding;
        let input_ids_index = state.input_ids_binding;
        let position_ids_index = state.position_ids_binding;
        let logits_name = state.bindings[logits_index]
            .output_name()
            .context("logits binding has no output name")?
            .to_owned();

        // ---- FIX 1: persistent padded [1, m, vocab] logits device binding ----
        let padded_logits = self.session.allocate_device_output_binding(
            logits_name,
            logits_dtype,
            vec![1, m, vocab],
            vec![1, m, vocab],
        )?;
        // ---- padded [1, m] token binding (device-resident, like run_one_token,
        // so the capture takes no owned host inputs) ----
        let mut padded_ids = self.session.allocate_device_binding(
            token_input,
            None::<String>,
            DataType::Int64,
            vec![1, m],
            vec![1, m],
        )?;
        let mut token_bytes = Vec::with_capacity(m * 8);
        for i in 0..m {
            // For a timing/segments attempt the token value is irrelevant to
            // capture/timing (KV correctness is out of scope); a constant keeps
            // the device buffer fixed for replay. For a parity attempt we cycle
            // real prompt tokens so the argmax is non-degenerate (avoids a
            // constant-token near-tie).
            let tok = match tokens {
                Some(t) if !t.is_empty() => t[i % t.len()],
                _ => 1_i64,
            };
            token_bytes.extend_from_slice(&tok.to_ne_bytes());
        }
        padded_ids.write_bytes(0, &token_bytes)?;

        let padded_positions = if let Some(position_input) = position_input.as_deref() {
            let mut binding = self.session.allocate_device_binding(
                position_input,
                None::<String>,
                DataType::Int64,
                vec![1, m],
                vec![1, m],
            )?;
            let mut pos_bytes = Vec::with_capacity(m * 8);
            for pos in past_len..total_len {
                pos_bytes.extend_from_slice(&(pos as i64).to_ne_bytes());
            }
            binding.write_bytes(0, &pos_bytes)?;
            Some(binding)
        } else {
            None
        };

        // Swap the padded bindings into the persistent vector. The originals are
        // parked and restored before returning.
        let orig_ids = std::mem::replace(&mut state.bindings[input_ids_index], padded_ids);
        let orig_logits = std::mem::replace(&mut state.bindings[logits_index], padded_logits);
        let orig_positions = position_ids_index
            .zip(padded_positions)
            .map(|(index, binding)| {
                (
                    index,
                    std::mem::replace(&mut state.bindings[index], binding),
                )
            });

        // ---- FIX 2: warm the capture-safe scratch arena at the M=K shape so the
        // captured region below performs no device alloc/free ----
        let warm_before = self.session.device_allocation_counts();
        let warm = self
            .session
            .run_with_device_bindings(&[], &mut state.bindings[..]);
        let warm_after = self.session.device_allocation_counts();
        if let Err(error) = warm {
            // Restore before surfacing the error.
            let restored_ids = std::mem::replace(&mut state.bindings[input_ids_index], orig_ids);
            let restored_logits = std::mem::replace(&mut state.bindings[logits_index], orig_logits);
            drop(restored_ids);
            drop(restored_logits);
            if let Some((index, binding)) = orig_positions {
                drop(std::mem::replace(&mut state.bindings[index], binding));
            }
            state.invalidate_graph(&mut self.session)?;
            return Err(error).context("leverb increment0 warm forward at M=K");
        }
        let warm_alloc_delta = match (warm_before, warm_after) {
            (Some(before), Some(after)) => Some((
                after.allocations.saturating_sub(before.allocations),
                after.frees.saturating_sub(before.frees),
            )),
            _ => None,
        };

        // Snapshot the EAGER warm-forward logits before capture overwrites the
        // padded binding on replay. This is the "eager M=K" side of the
        // captured-vs-eager token-parity cell.
        let warm_logits_bytes = if collect_parity {
            Some(state.bindings[logits_index].read_bytes()?)
        } else {
            None
        };

        // ---- Capture the real M=K forward against the full device binding set
        // (KV + mask + token + position + padded logits), no owned host inputs. ----
        let alloc_before = self.session.device_allocation_counts();
        let capture = self
            .session
            .try_capture_with_device_bindings(&[], &mut state.bindings[..]);
        let alloc_after = self.session.device_allocation_counts();
        let alloc_delta = match (alloc_before, alloc_after) {
            (Some(before), Some(after)) => Some((
                after.allocations.saturating_sub(before.allocations),
                after.frees.saturating_sub(before.frees),
            )),
            _ => None,
        };

        let segments = self.session.captured_graph_segment_count();
        // Summarize the eager seam nodes that split a segmented capture: the
        // root cause of a >1-segment M=K graph that never reaches the whole-
        // subgraph replay fast path. Fold to `op_type[seam] × count`.
        let seam_summary = {
            let mut counts: std::collections::BTreeMap<String, usize> =
                std::collections::BTreeMap::new();
            for decline in self.session.capture_segmentation() {
                let seam = decline
                    .seam_reason
                    .map(|reason| format!("{reason:?}"))
                    .unwrap_or_else(|| "graph".to_string());
                *counts
                    .entry(format!("{}[{}]", decline.op_type, seam))
                    .or_default() += 1;
            }
            if counts.is_empty() {
                None
            } else {
                Some(
                    counts
                        .into_iter()
                        .map(|(key, count)| format!("{key}×{count}"))
                        .collect::<Vec<_>>()
                        .join(", "),
                )
            }
        };

        let mut attempt = LeverBPhase0CaptureAttempt {
            rows: m,
            past_len,
            bucket,
            captured: false,
            segments,
            decline: None,
            alloc_delta,
            warm_alloc_delta,
            replay_walls_ns: Vec::new(),
            seam_summary,
            warm_argmax: Vec::new(),
            replay_argmax: Vec::new(),
            logits_byte_identical: None,
        };

        let mut last_replay_bytes: Option<Vec<u8>> = None;
        match capture {
            Ok(DeviceGraphCaptureResult::Captured(outputs)) => {
                attempt.captured = true;
                if outputs.iter().any(Option::is_some) {
                    attempt.decline = Some(
                        "captured, but still materialized a host output (padded logits binding did not absorb every output)".to_string(),
                    );
                }
                for _ in 0..replays {
                    let start = std::time::Instant::now();
                    let still_valid = self.session.replay_device_graph(&mut state.bindings[..])?;
                    // Sync on the padded logits D2H read (the real hot path syncs
                    // on the per-step logits read), making the wall GPU-inclusive.
                    let replay_bytes = state.bindings[logits_index].read_bytes()?;
                    if collect_parity {
                        last_replay_bytes = Some(replay_bytes);
                    }
                    attempt
                        .replay_walls_ns
                        .push(start.elapsed().as_nanos() as u64);
                    if !still_valid {
                        break;
                    }
                }
            }
            Ok(DeviceGraphCaptureResult::NotCapturable(report)) => {
                attempt.decline = Some(report.to_string());
            }
            Err(error) => {
                attempt.decline = Some(format!("capture attempt errored: {error}"));
            }
        }

        // Captured-vs-eager token parity: compare the eager warm-forward logits
        // against the captured replay logits over the identical device bindings.
        if let (Some(warm_bytes), Some(replay_bytes)) =
            (warm_logits_bytes.as_ref(), last_replay_bytes.as_ref())
        {
            attempt.warm_argmax = logits_rows_argmax(warm_bytes, logits_dtype, m, vocab);
            attempt.replay_argmax = logits_rows_argmax(replay_bytes, logits_dtype, m, vocab);
            attempt.logits_byte_identical = Some(warm_bytes == replay_bytes);
        }

        // Restore the persistent bindings and leave the graph slot clean; the KV
        // state is intentionally left dirty (caller discards the session).
        let restored_ids = std::mem::replace(&mut state.bindings[input_ids_index], orig_ids);
        let restored_logits = std::mem::replace(&mut state.bindings[logits_index], orig_logits);
        drop(restored_ids);
        drop(restored_logits);
        if let Some((index, binding)) = orig_positions {
            drop(std::mem::replace(&mut state.bindings[index], binding));
        }
        state.invalidate_graph(&mut self.session)?;
        Ok(attempt)
    }
}
