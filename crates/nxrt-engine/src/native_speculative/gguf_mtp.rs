//! Native Multi-Token Prediction (MTP) sidecar runner.
//!
//! Loads a GGUF draft onto the same native device as the target and shares
//! the hidden-state protocol across admitted draft architectures:
//!   - `prefill(prompt, H_tgt[0..n])`: feeds `(prompt, [0, H_0, ..., H_{n-2}])`
//!     at positions `0..n-1` and retains `pending_h = H_{n-1}`.
//!   - `draft(anchor, base_pos, k)`: runs `k` single-token `S=1` forwards
//!     chaining `(anchor, pending_h) -> (d_1, h_0) -> ... -> (d_k, h_{k-1})`.
//!   - `accept(base_pos, accepted_draft, H_verify[0..=accepted])`: rewinds MTP
//!     KV in place to `base_pos + 1` (since `base_pos` was already computed with
//!     exact `pending_h`), refreshes `base_pos + 1 .. base_pos + 1 + accepted`
//!     with exact target `H_verify[0..accepted]` in one batched 1-layer forward,
//!     and updates `pending_h = H_verify[accepted]`.

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, bail};
use nxrt_ir::DataType;
use nxrt_mobius::gguf as mobius_gguf;
use nxrt_session::Tensor;

use crate::TokenId;
use crate::engine::{EngineResourceGovernor, GgufImportPolicy, ImportedKvStorage};
use crate::native_decode::{NativeDecodeLoadOptions, NativeDecodeSession, RecurrentStateSnapshot};
use crate::native_model_source::NativeModelSource;

pub(crate) struct GgufMtpRunner {
    path: PathBuf,
    hidden_width: usize,
    session: NativeDecodeSession,
    pending_h: Vec<f32>,
    /// Deferred exact-hidden KV catch-up tokens from the previous `accept()`,
    /// fused with the next step's `draft[0]` (`anchor`) into ONE `(m + 1)`-token
    /// forward that computes only the final row's logits.
    pending_refresh_tokens: Vec<TokenId>,
    pending_refresh_hidden: Vec<f32>,
    /// Pre-draft snapshot for sparse QSA (`ctx > 8192`) when `pooled`/`tail`
    /// exist alongside fixed KV; unused for dense fixed QSA (`ctx <= 8192`).
    sparse_snapshot: Option<RecurrentStateSnapshot>,
    /// Keep admitted GGUF source mmap alive for the lifetime of `session`.
    _sources: Vec<nxrt_loader::AdmittedWeightSource>,
}

impl GgufMtpRunner {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_from_gguf(
        path: &Path,
        target_sources: &[nxrt_loader::AdmittedWeightSource],
        device: crate::NativeDecodeDevice,
        context_limit: Option<NonZeroUsize>,
        kv_storage: ImportedKvStorage,
        policy: &GgufImportPolicy,
        onnx_load_limits: &nxrt_loader::OnnxLoadLimits,
        governor: &Arc<EngineResourceGovernor>,
    ) -> anyhow::Result<Self> {
        let selection =
            nxrt_model_io::gguf_source::GgufSourceSelection::Discover(path.to_path_buf());
        let mapping = governor.mapping_admission();
        let control = crate::ModelLoadControl::uncancelled();
        let sources = crate::engine::gguf_sources::admit(
            &selection,
            &mapping,
            policy,
            &control,
            "mtp-sidecar.gguf",
        )
        .with_context(|| format!("admit MTP sidecar GGUF '{}'", path.display()))?;
        let group = nxrt_loader::AdmittedGgufGroup::from_sources(
            &sources,
            policy.max_shards.get(),
            policy.header_bytes.get(),
            || Ok(()),
        )
        .with_context(|| format!("index MTP sidecar GGUF '{}'", path.display()))?;

        let cache_dtype = match kv_storage {
            ImportedKvStorage::Float32 => DataType::Float32,
            ImportedKvStorage::Float16 => DataType::Float16,
            ImportedKvStorage::Bfloat16 => DataType::BFloat16,
            ImportedKvStorage::Float8E4M3Fn => DataType::Float8E4M3FN,
        };
        let options = mobius_gguf::BuildOptions {
            sequence_source: nxrt_metadata::SequenceInputKind::TokenIds,
            context_limit,
            cache_dtype,
            max_layers: onnx_load_limits.expanded_nodes.get(),
            max_tensors: policy.max_fact_values.get(),
            max_nodes: onnx_load_limits.expanded_nodes.get(),
            max_inline_bytes: policy.graph_bytes.get(),
        };
        use nxrt_loader::GgufMetadataValue::String as GgufString;
        let draft_index = &group.index().index;
        let draft_is_nemo = matches!(
            draft_index.metadata.get("general.architecture"),
            Some(GgufString("nemochonk"))
        );
        let target_index = target_sources
            .first()
            .map(|source| source.gguf_index())
            .transpose()
            .context("read target GGUF metadata to pair the MTP sidecar")?;
        let target_is_nemo = target_index.as_ref().is_some_and(|index| {
            matches!(
                index.metadata.get("general.architecture"),
                Some(GgufString("nemochonk"))
            )
        });
        let product = if draft_is_nemo || target_is_nemo {
            let target = nxrt_loader::AdmittedGgufGroup::from_sources(
                target_sources,
                policy.max_shards.get(),
                policy.header_bytes.get(),
                || Ok(()),
            )
            .context(
                "NemoChonk MTP requires its complete target GGUF group alongside the sidecar",
            )?;
            mobius_gguf::validate_nemochonk_mtp_pair(&target.index().index, draft_index)
                .with_context(|| format!("pair NemoChonk MTP sidecar '{}'", path.display()))?;
            mobius_gguf::build_nemochonk_mtp_sidecar(&group, options, Some("logits_indices"))
        } else {
            let fixed_qsa = matches!(&device, crate::NativeDecodeDevice::Plugin { .. });
            mobius_gguf::build_qwen4_mtp_sidecar(
                &group,
                options,
                Some("logits_indices"),
                fixed_qsa,
                fixed_qsa,
            )
        }
        .with_context(|| format!("build MTP sidecar graph from '{}'", path.display()))?;

        // Infer `hidden_width` (`streams * hidden`, 8192 for Qwen4-35B-A3B)
        // directly from the graph's `hidden_states` input shape `[1, S, W]`.
        let hidden_width = product
            .graph
            .inputs()
            .iter()
            .find_map(|&vid| {
                let v = product.graph.value(vid);
                (v.name.as_deref() == Some("hidden_states"))
                    .then(|| v.shape().get(2).and_then(|d| d.as_static()))
                    .flatten()
            })
            .context("MTP sidecar graph missing static hidden_states width")?;

        let keyed_files = group.keyed_files();
        let ordered_sources = group
            .index()
            .source_order
            .iter()
            .map(|&ordinal| sources[ordinal].clone())
            .collect();
        drop(group);

        let max_len = product.max_sequence_length;
        let decoder_abi = product.decoder_abi().clone();
        let cpu_resources = governor.cpu_memory_resources(Default::default());
        let state_scope = crate::ProcessorAllocationScope::external_host(
            Arc::new(governor.memory().clone()),
            &governor.process_memory_manager(),
        )?;
        let session = NativeDecodeSession::load_with_resources(
            NativeModelSource::KeyedGraph(Box::new(product.graph)),
            device,
            NativeDecodeLoadOptions {
                onnx_load_limits,
                state_scope,
                parameter_overlay_sources: &[],
                external_mapping_admission: Some(mapping),
                keyed_weight_files: &keyed_files,
                cpu_resources,
                #[cfg(feature = "native-cuda")]
                cuda_offload_policy: None,
                #[cfg(feature = "native-cuda")]
                cuda_memory_governor: Arc::new(governor.memory().clone()),
                #[cfg(feature = "native-cuda")]
                process_memory_manager: governor.process_memory_manager(),
                io: Some(&decoder_abi),
                metadata_max_len: Some(max_len),
                key_sequence_lengths_policy: crate::decode::KeySequenceLengthsPolicy::Canonical,
                decode_precision: nxrt_session::DecodePrecision::Model,
                decode_batch: None,
            },
        )
        .with_context(|| format!("load MTP sidecar session from '{}'", path.display()))?;

        tracing::info!(
            path = %path.display(),
            hidden_width,
            max_len,
            "loaded Native MTP sidecar into proposer pool"
        );

        Ok(Self {
            path: path.to_path_buf(),
            hidden_width,
            session,
            pending_h: vec![0.0; hidden_width],
            pending_refresh_tokens: Vec::new(),
            pending_refresh_hidden: Vec::new(),
            sparse_snapshot: None,
            _sources: ordered_sources,
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    #[allow(dead_code)]
    pub(crate) fn hidden_width(&self) -> usize {
        self.hidden_width
    }

    pub(crate) fn reset(&mut self) -> anyhow::Result<()> {
        self.session.reset()?;
        self.pending_h.fill(0.0);
        self.pending_refresh_tokens.clear();
        self.pending_refresh_hidden.clear();
        self.sparse_snapshot = None;
        Ok(())
    }

    /// Prefill MTP KV cache on `[p_0..p_{n-1}]` using right-shifted trunk hidden
    /// states `[0, H_0, ..., H_{n-2}]` and retain `pending_h = H_{n-1}`.
    pub(crate) fn prefill(
        &mut self,
        prompt_tokens: &[TokenId],
        trunk_hidden_rows: &[f32],
    ) -> anyhow::Result<()> {
        let n = prompt_tokens.len();
        let w = self.hidden_width;
        if n == 0 {
            return Ok(());
        }
        if trunk_hidden_rows.len() != n * w {
            bail!(
                "GGUF MTP prefill hidden size mismatch: got {} floats for {n} tokens * {w}",
                trunk_hidden_rows.len()
            );
        }
        self.reset()?;

        // Build shifted hidden input `[1, n, w]`: row 0 = zeros, row k = H[k - 1].
        let mut shifted = vec![0.0f32; n * w];
        if n > 1 {
            shifted[w..].copy_from_slice(&trunk_hidden_rows[..(n - 1) * w]);
        }
        // Chunk MTP prefill along canonical power-of-two widths on plugin/Metal
        // sessions so arbitrary prompt lengths (e.g. n=28, 37, 51) reuse cached
        // Metal specializations instead of triggering a ~1.4 s JIT compile per
        // unseen prompt length.
        let mut offset = 0usize;
        if self.session.has_plugin_fused() && n > 1 {
            const MTP_PREFILL_LADDER: &[usize] = &[256, 128, 64, 32, 16, 8, 4, 2, 1];
            while offset < n {
                let remaining = n - offset;
                let chunk = MTP_PREFILL_LADDER
                    .iter()
                    .copied()
                    .find(|&width| width <= remaining)
                    .unwrap_or(1);
                let h_tensor =
                    Tensor::from_f32(&[1, chunk, w], &shifted[offset * w..(offset + chunk) * w])?;
                let _ = self.session.decode_greedy_with_step_inputs(
                    &prompt_tokens[offset..offset + chunk],
                    offset,
                    &[("hidden_states".to_owned(), h_tensor)],
                )?;
                offset += chunk;
            }
        } else {
            let h_tensor = Tensor::from_f32(&[1, n, w], &shifted)?;
            let _ = self.session.decode_greedy_with_step_inputs(
                prompt_tokens,
                0,
                &[("hidden_states".to_owned(), h_tensor)],
            )?;
        }
        self.pending_h
            .copy_from_slice(&trunk_hidden_rows[(n - 1) * w..n * w]);
        Ok(())
    }

    /// Pre-compile plugin/Metal pipelines for common MTP prefill and fused
    /// `accept + draft` shapes (`1..=1+draft_max`, plus small power-of-two
    /// prefill chunks) within `vocab_bound` and `max_ctx` so the first
    /// interactive request avoids runtime `MTLCompilerService` JIT stalls,
    /// then unconditionally reset state cleanly.
    pub(crate) fn warmup_pipelines(
        &mut self,
        draft_max: usize,
        vocab_bound: usize,
        max_ctx: usize,
    ) -> anyhow::Result<()> {
        if !self.session.has_plugin_fused() || max_ctx == 0 {
            return Ok(());
        }
        let w = self.hidden_width;
        let vocab = vocab_bound.max(1);
        let max_s = (1 + draft_max).min(8).min(max_ctx);
        let mut shapes: Vec<usize> = (1..=max_s).collect();
        for &bucket in &[8usize, 16, 32, 64] {
            if bucket <= max_ctx && !shapes.contains(&bucket) {
                shapes.push(bucket);
            }
        }
        for s in shapes {
            self.reset()?;
            let tokens: Vec<TokenId> = (0..s)
                .map(|i| ((i.wrapping_mul(997).wrapping_add(17)) % vocab) as TokenId)
                .collect();
            let zeros = vec![0.0f32; s * w];
            let h_tensor = Tensor::from_f32(&[1, s, w], &zeros)?;
            if let Err(err) = self.session.decode_greedy_with_step_inputs(
                &tokens,
                0,
                &[("hidden_states".to_owned(), h_tensor)],
            ) {
                tracing::warn!(shape = s, error = %err, "startup MTP warmup shape failed");
                continue;
            }
            // Also warm `S=1` at `past_len > 0` so post-prefill in-place KV
            // aliasing (`aliased_outputs`) matches the live draft signature.
            if s == 1 && max_ctx >= 2 {
                let h1 = Tensor::from_f32(&[1, 1, w], &vec![0.0f32; w])?;
                if let Err(err) = self.session.decode_greedy_with_step_inputs(
                    &[(1 % vocab) as TokenId],
                    1,
                    &[("hidden_states".to_owned(), h1)],
                ) {
                    tracing::warn!(error = %err, "startup MTP S=1 post-prefill warmup failed");
                }
            }
        }
        self.reset()?;
        Ok(())
    }

    /// Defer a plain `S=1` step's `(anchor, pending_h)` into the MTP KV
    /// catch-up buffer without running a Metal forward (used during dynamic-`k`
    /// cooldowns so MTP's KV stays synchronized when probing resumes).
    pub(crate) fn observe_plain_step(
        &mut self,
        anchor: TokenId,
        trunk_hidden_row: &[f32],
    ) -> anyhow::Result<()> {
        let w = self.hidden_width;
        if trunk_hidden_row.len() != w {
            bail!(
                "GGUF MTP observe_plain_step hidden width {} != expected {w}",
                trunk_hidden_row.len()
            );
        }
        self.pending_refresh_tokens.push(anchor);
        self.pending_refresh_hidden
            .extend_from_slice(&self.pending_h);
        self.pending_h.copy_from_slice(trunk_hidden_row);
        Ok(())
    }

    /// Propose `k` speculative tokens starting from `(anchor, pending_h)` at
    /// `base_pos`. Returns `(draft_tokens, first_step_mtp_hidden)` where
    /// `first_step_mtp_hidden` is the post-block 4-stream residual after step 0
    /// (also consumed by Phase 5 cooperative DMTP).
    pub(crate) fn draft(
        &mut self,
        anchor: TokenId,
        base_pos: usize,
        k: usize,
    ) -> anyhow::Result<(Vec<TokenId>, Vec<f32>)> {
        if k == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let w = self.hidden_width;
        let refresh_len = self.pending_refresh_tokens.len();
        let expected_cursor = base_pos.checked_sub(refresh_len).with_context(|| {
            format!("GGUF MTP refresh_len ({refresh_len}) exceeds target base_pos ({base_pos})")
        })?;
        if self.session.current_len() != expected_cursor {
            bail!(
                "GGUF MTP KV cursor {} diverged from expected cursor {expected_cursor} (base_pos={base_pos}, refresh_len={refresh_len})",
                self.session.current_len()
            );
        }
        let mut draft_tokens = Vec::with_capacity(k);
        self.sparse_snapshot = None;
        let needs_sparse_snapshot = self.session.has_non_kv_recurrent_state();

        // Step 0: fuse any deferred exact-hidden catch-up tokens from the prior
        // `accept()` with `(anchor, pending_h)` into ONE `(refresh_len + 1)`-token
        // forward. Causal attention at `base_pos` sees the exact refreshed KV,
        // `logits_indices` evaluates only row `refresh_len`, and `last_mtp_hidden`
        // returns row `refresh_len` (`first_step_mtp_hidden`).
        let mut step0_tokens = Vec::with_capacity(refresh_len + 1);
        step0_tokens.extend_from_slice(&self.pending_refresh_tokens);
        step0_tokens.push(anchor);
        let mut step0_hidden = Vec::with_capacity((refresh_len + 1) * w);
        step0_hidden.extend_from_slice(&self.pending_refresh_hidden);
        step0_hidden.extend_from_slice(&self.pending_h);
        self.pending_refresh_tokens.clear();
        self.pending_refresh_hidden.clear();

        let h0_tensor = Tensor::from_f32(&[1, refresh_len + 1, w], &step0_hidden)?;
        let first_tok = self.session.decode_greedy_with_step_inputs(
            &step0_tokens,
            expected_cursor,
            &[("hidden_states".to_owned(), h0_tensor)],
        )?;
        let first_h = self
            .session
            .last_mtp_hidden()
            .context("GGUF MTP draft step 0 omitted mtp_hidden_state output")?
            .to_vec();
        let first_hidden = first_h.clone();
        draft_tokens.push(first_tok);

        let mut cur_tok = first_tok;
        let mut cur_h = first_h;
        for step in 1..k {
            // Step 0 committed exact `(..., anchor)` through `base_pos`; only
            // snapshot sparse `pooled`/`tail` when non-KV recurrent state exists.
            if step == 1 && needs_sparse_snapshot {
                let snap = self
                    .session
                    .snapshot_recurrent_state()
                    .context("snapshot GGUF MTP sparse QSA state before speculative draft")?;
                self.sparse_snapshot = Some(snap);
            }
            let h_tensor = Tensor::from_f32(&[1, 1, w], &cur_h)?;
            let next_tok = self.session.decode_greedy_with_step_inputs(
                &[cur_tok],
                base_pos + step,
                &[("hidden_states".to_owned(), h_tensor)],
            )?;
            let next_h = self
                .session
                .last_mtp_hidden()
                .context("GGUF MTP draft step omitted mtp_hidden_state output")?
                .to_vec();
            draft_tokens.push(next_tok);
            cur_tok = next_tok;
            cur_h = next_h;
        }
        Ok((draft_tokens, first_hidden))
    }

    /// Synchronize MTP KV cache after target verification accepts
    /// `accepted_draft` (`0..=k`) tokens from `verify_batch = [anchor, d_1..d_k]`,
    /// where `verify_hidden_rows` holds the target's `1 + accepted` committed
    /// `mtp_hidden_state` rows `[H_0, ..., H_accepted]`.
    pub(crate) fn accept(
        &mut self,
        base_pos: usize,
        accepted_draft: &[TokenId],
        verify_hidden_rows: &[f32],
    ) -> anyhow::Result<()> {
        let w = self.hidden_width;
        let expected_rows = 1 + accepted_draft.len();
        if verify_hidden_rows.len() != expected_rows * w {
            bail!(
                "GGUF MTP accept hidden rows mismatch: got {} floats for {expected_rows} * {w}",
                verify_hidden_rows.len()
            );
        }
        // Step 0 (`pos = base_pos`) already ran with exact target `pending_h`,
        // so rewind only the speculative draft positions `base_pos + 1 ..`
        // in O(1) without touching Metal shared KV handles.
        let committed_anchor_len = base_pos + 1;
        if let Some(snap) = self.sparse_snapshot.take() {
            if self.session.current_len() > committed_anchor_len {
                self.session
                    .restore_state_snapshot_at(&snap, committed_anchor_len)?;
            }
        } else if self.session.current_len() > committed_anchor_len {
            self.session
                .rewind_in_place_fixed_kv(committed_anchor_len)?;
        }

        // Defer exact-hidden KV refresh of `accepted_draft` to the next
        // `draft()` step 0 so both execute in ONE `(m + 1)`-token forward.
        let m = accepted_draft.len();
        self.pending_refresh_tokens.clear();
        self.pending_refresh_tokens
            .extend_from_slice(accepted_draft);
        self.pending_refresh_hidden.clear();
        self.pending_refresh_hidden
            .extend_from_slice(&verify_hidden_rows[..m * w]);

        // Retain `H_accepted` for the next step's bonus anchor token.
        self.pending_h
            .copy_from_slice(&verify_hidden_rows[m * w..expected_rows * w]);
        Ok(())
    }
}
