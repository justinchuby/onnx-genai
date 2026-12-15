//! GGUF EAGLE-3 speculative proposer (`general.architecture = "eagle3"`).
//!
//! Runs the two stateless ONNX graphs compiled by `onnx-genai-mobius`:
//! 1. `encoder_session`: projects 3 trunk hidden tap layers (`[1, M, 3 * H_tgt]`)
//!    into fused `g_embeddings` (`[1, M, H_dft]`).
//! 2. `decoder_session`: 1-layer EAGLE-3 decoder with `2 * H_dft` concatenated
//!    `(embd_norm, g_norm)` Q/K/V, maintaining a bounded power-of-two bucketed
//!    1-layer KV cache and optional `d2t` draft-to-target token remapping.

use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, bail};
use onnx_genai_mobius::gguf as mobius_gguf;
use onnx_runtime_ir::{DataType, Graph};
use onnx_runtime_loader::AdmittedWeightSource;
use onnx_runtime_session::{DevicePreference, InferenceSession, KeyedWeightFile, Tensor};

use crate::TokenId;
use crate::engine::{EngineResourceGovernor, GgufImportPolicy, ImportedKvStorage};

const MASK_NEG_INF: f32 = -1.0e9;
const MAX_EAGLE3_KV_BYTES: usize = 256 * 1024 * 1024;
const MAX_EAGLE3_MASK_BYTES: usize = 64 * 1024 * 1024;
const MAX_EAGLE3_PREFILL_CHUNK: usize = 256;
const DEFAULT_EAGLE3_MAX_LEN: usize = 4096;

fn build_eagle3_session(
    graph: Graph,
    keyed_files: &[KeyedWeightFile],
    device: &crate::NativeDecodeDevice,
    mapping: Arc<dyn onnx_runtime_memory_api::source_mapping::ExternalMappingAdmission>,
    governor: &Arc<EngineResourceGovernor>,
    onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits,
) -> anyhow::Result<InferenceSession> {
    let cpu_resources = governor.cpu_memory_resources(Default::default());
    let state_scope = crate::ProcessorAllocationScope::external_host(
        Arc::new(governor.memory().clone()),
        &governor.process_memory_manager(),
    )?;
    let preference = match device {
        crate::NativeDecodeDevice::Cpu => DevicePreference::Cpu,
        crate::NativeDecodeDevice::Cuda { index } => DevicePreference::Gpu { index: *index },
        crate::NativeDecodeDevice::Plugin { .. }
        | crate::NativeDecodeDevice::TrustedDevicePlugin(_)
        | crate::NativeDecodeDevice::HybridExperts { .. } => DevicePreference::Cpu,
    };
    let mut builder = InferenceSession::builder()
        .model_graph_with_keyed_weights(graph, keyed_files.to_vec())
        .device(preference)
        .load_limits(*onnx_load_limits)
        .option("optimization", "basic")
        .external_weight_mapping_admission(mapping);
    let header_funding = state_scope
        .host_resource_funding()
        .context("prepare Host funding for EAGLE-3 sidecar session")?;
    builder =
        builder.sibling_executor_storage(onnx_runtime_session::SiblingStoragePolicy::HostFunding(
            onnx_runtime_session::HostExecutorFunding::new(header_funding)
                .context("validate Host funding for EAGLE-3 sidecar session")?,
        ));
    let host = Arc::new(
        onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(cpu_resources)
            .context("initialize CPU execution provider for EAGLE-3 sidecar")?,
    );
    let cpu_ep: Arc<dyn onnx_runtime_ep_api::ExecutionProvider> = Arc::clone(&host) as _;
    builder = builder.cpu_fallback_provider(Arc::clone(&cpu_ep));
    match device {
        crate::NativeDecodeDevice::Cpu => {
            if let Some(domain) = cpu_ep.resource_domain() {
                builder = builder.execution_resources(Arc::new(
                    onnx_runtime_ep_api::resources::ExecutionResources::new(
                        domain.clone(),
                        vec![],
                    )?,
                ));
            }
            builder = builder.execution_provider(Arc::clone(&cpu_ep));
        }
        crate::NativeDecodeDevice::Plugin {
            library,
            registration_name,
            session_options,
            provider_name,
            require_full_graph,
            dimension_overrides,
            plugin_host_resources,
        } => {
            if let Some(resources) = crate::native_decode_device::prepare_plugin_host_resources(
                host.as_ref(),
                library,
                *plugin_host_resources,
            )? {
                builder = builder.execution_resources(Arc::new(resources));
            }
            let ep = crate::native_decode_device::plugin_execution_provider(
                library.clone(),
                registration_name.clone(),
                provider_name.clone(),
                *require_full_graph,
                Arc::clone(&cpu_ep),
                session_options.clone(),
            )
            .context("initialize plugin EP for EAGLE-3 sidecar")?
            .with_fusion_min_net_score(i64::MIN);
            for (port, axis, extent) in dimension_overrides {
                builder = builder.dimension_override(port.clone(), *axis, *extent);
            }
            builder = builder.execution_provider(Arc::new(ep));
        }
        crate::NativeDecodeDevice::TrustedDevicePlugin(config) => {
            let ep = Arc::new(
                onnx_runtime_session::PluginExecutionProvider::new(
                    config.clone(),
                    Arc::clone(&cpu_ep),
                )?
                .with_fusion_min_net_score(i64::MIN),
            );
            builder = builder.execution_provider(ep);
        }
        _ => {
            builder = builder.execution_provider(cpu_ep);
        }
    }
    builder = builder.runtime_policy(crate::native_decode_device::session_runtime_policy());
    builder.build().context("build EAGLE-3 sidecar session")
}

fn read_d2t_table(
    group: &onnx_runtime_loader::AdmittedGgufGroup<'_>,
    draft_vocab: usize,
    target_vocab: usize,
) -> anyhow::Result<Vec<TokenId>> {
    let view = group
        .tensor_view("d2t")
        .context("borrow EAGLE-3 d2t vocabulary mapping table")?;
    let mut out = Vec::with_capacity(draft_vocab);
    match view.dtype {
        DataType::Int64 => {
            anyhow::ensure!(view.data.len() >= draft_vocab * 8);
            for (idx, chunk) in view.data[..draft_vocab * 8].chunks_exact(8).enumerate() {
                let raw = i64::from_le_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                let mapped = usize::try_from(raw)
                    .ok()
                    .filter(|&v| v < target_vocab)
                    .with_context(|| {
                        format!(
                            "EAGLE-3 d2t[{idx}] = {raw} out of range for target vocab {target_vocab}"
                        )
                    })?;
                out.push(mapped as TokenId);
            }
        }
        DataType::Int32 => {
            anyhow::ensure!(view.data.len() >= draft_vocab * 4);
            for (idx, chunk) in view.data[..draft_vocab * 4].chunks_exact(4).enumerate() {
                let raw = i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                let mapped = usize::try_from(raw)
                    .ok()
                    .filter(|&v| v < target_vocab)
                    .with_context(|| {
                        format!(
                            "EAGLE-3 d2t[{idx}] = {raw} out of range for target vocab {target_vocab}"
                        )
                    })?;
                out.push(mapped as TokenId);
            }
        }
        other => bail!("unsupported EAGLE-3 d2t dtype {other:?}"),
    }
    Ok(out)
}

pub(crate) struct GgufEagle3Runner {
    path: PathBuf,
    metadata: mobius_gguf::eagle3::Eagle3Metadata,
    cache_dtype: DataType,
    max_len: usize,
    /// Indices into the trunk's exported `hidden_tap_features` matching this
    /// EAGLE-3 sidecar's 3 `target_layers` in order.
    trunk_tap_slots: [usize; 3],
    trunk_tap_count: usize,
    encoder_session: InferenceSession,
    decoder_session: InferenceSession,
    /// 1-layer KV cache `[1, num_kv_heads, max_len, head_dim]`.
    kv_k: Tensor,
    kv_v: Tensor,
    kv_len: usize,
    /// Last committed `g_embedding` (`[hidden_size]`) awaiting the next anchor.
    pending_g: Vec<f32>,
    /// Deferred exact target `g_embeddings` + tokens from `accept()`, fused
    /// into the next `draft()` step 0.
    pending_refresh_tokens: Vec<TokenId>,
    pending_refresh_g: Vec<f32>,
    d2t: Option<Vec<TokenId>>,
    _sources: Vec<AdmittedWeightSource>,
}

impl GgufEagle3Runner {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_from_gguf(
        path: &Path,
        trunk_sources: &[AdmittedWeightSource],
        trunk_tap_layers: &[usize],
        device: crate::NativeDecodeDevice,
        context_limit: Option<std::num::NonZeroUsize>,
        kv_storage: ImportedKvStorage,
        policy: &GgufImportPolicy,
        onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits,
        governor: &Arc<EngineResourceGovernor>,
    ) -> anyhow::Result<Self> {
        let mapping = governor.mapping_admission();
        let control = crate::ModelLoadControl::uncancelled();

        let sel = crate::GgufSourceSelection::Discover(path.to_path_buf());
        let eagle_sources = crate::engine::gguf_sources::admit(
            &sel,
            &mapping,
            policy,
            &control,
            "eagle3-sidecar.gguf",
        )
        .with_context(|| format!("admit EAGLE-3 sidecar GGUF '{}'", path.display()))?;
        let eagle_group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
            &eagle_sources,
            policy.max_shards.get(),
            policy.header_bytes.get(),
            || Ok(()),
        )
        .with_context(|| format!("index EAGLE-3 sidecar GGUF '{}'", path.display()))?;

        let needs_trunk = !eagle_group
            .index()
            .index
            .tensors
            .contains_key("token_embd.weight")
            || !eagle_group
                .index()
                .index
                .tensors
                .contains_key("output.weight");
        let trunk_group = if needs_trunk {
            anyhow::ensure!(
                !trunk_sources.is_empty(),
                "EAGLE-3 sidecar '{}' omits token_embd.weight/output.weight and requires an admitted GGUF trunk companion",
                path.display()
            );
            Some(
                onnx_runtime_loader::AdmittedGgufGroup::from_sources(
                    trunk_sources,
                    policy.max_shards.get(),
                    policy.header_bytes.get(),
                    || Ok(()),
                )
                .context("index trunk GGUF for EAGLE-3 shared weights")?,
            )
        } else {
            None
        };

        let cache_dtype = match kv_storage {
            ImportedKvStorage::Float32 => DataType::Float32,
            ImportedKvStorage::Float16
            | ImportedKvStorage::Bfloat16
            | ImportedKvStorage::Float8E4M3Fn => DataType::Float16,
        };
        let options = mobius_gguf::BuildOptions {
            sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
            context_limit,
            cache_dtype,
            max_layers: onnx_load_limits.expanded_nodes.get(),
            max_tensors: policy.max_fact_values.get(),
            max_nodes: onnx_load_limits.expanded_nodes.get(),
            max_inline_bytes: policy.graph_bytes.get(),
        };
        let built = mobius_gguf::build_eagle3_sidecar(&eagle_group, trunk_group.as_ref(), options)
            .with_context(|| format!("build EAGLE-3 graphs from '{}'", path.display()))?;

        // Map this EAGLE-3 sidecar's 3 required target layers onto slots of
        // the trunk's exported `hidden_tap_features`.
        let mut trunk_tap_slots = [0usize; 3];
        for (i, &req_layer) in built.metadata.target_layers.iter().enumerate() {
            let slot = trunk_tap_layers
                .iter()
                .position(|&l| l == req_layer)
                .with_context(|| {
                    format!(
                        "EAGLE-3 sidecar '{}' requires target layer {req_layer} (from {:?}), which is not in trunk's exported tap layers {trunk_tap_layers:?}",
                        path.display(),
                        built.metadata.target_layers
                    )
                })?;
            trunk_tap_slots[i] = slot;
        }

        let max_len = context_limit.map_or(DEFAULT_EAGLE3_MAX_LEN, |n| n.get());
        let m = &built.metadata;
        let per_kv_bytes = [1, m.num_kv_heads, max_len, m.head_dim]
            .iter()
            .try_fold(built.cache_dtype.byte_size(), |acc, &d| acc.checked_mul(d))
            .context("EAGLE-3 KV cache byte size overflow")?;
        let total_kv_bytes = per_kv_bytes
            .checked_mul(2)
            .context("EAGLE-3 total KV byte size overflow")?;
        anyhow::ensure!(
            total_kv_bytes <= MAX_EAGLE3_KV_BYTES,
            "EAGLE-3 KV footprint ({total_kv_bytes} bytes for max_len={max_len}) exceeds limit ({MAX_EAGLE3_KV_BYTES} bytes)"
        );

        let d2t = if built.metadata.has_d2t {
            Some(read_d2t_table(
                &eagle_group,
                built.metadata.draft_vocab_size,
                built.metadata.target_vocab_size,
            )?)
        } else {
            None
        };

        let enc_keyed = eagle_group.keyed_files();
        let dec_binding_names: HashSet<&str> = built
            .decoder_bindings
            .iter()
            .map(|b| b.name.as_str())
            .collect();
        let mut dec_keyed = Vec::new();
        for (pos, mut kf) in eagle_group.keyed_files().into_iter().enumerate() {
            let member_ordinal = eagle_group.index().source_order[pos];
            for (name, &ord) in &eagle_group.index().tensor_sources {
                if ord == member_ordinal && dec_binding_names.contains(name.as_str()) {
                    kf = kf.rename(name.clone(), name.clone());
                }
            }
            dec_keyed.push(kf);
        }
        if let Some(tg) = &trunk_group {
            let tied_ord = if built.metadata.shared_tied_output_head {
                tg.index().tensor_sources.get("token_embd.weight").copied()
            } else {
                None
            };
            for (pos, mut kf) in tg.keyed_files().into_iter().enumerate() {
                let member_ordinal = tg.index().source_order[pos];
                if tied_ord == Some(member_ordinal) {
                    kf = kf.rename("token_embd.weight", "trunk.tied_output.weight");
                }
                dec_keyed.push(kf);
            }
        }

        let mut keep_sources: Vec<AdmittedWeightSource> = eagle_group
            .index()
            .source_order
            .iter()
            .map(|&ord| eagle_sources[ord].clone())
            .collect();
        if let Some(tg) = &trunk_group {
            for &ord in &tg.index().source_order {
                keep_sources.push(trunk_sources[ord].clone());
            }
        }
        drop(eagle_group);
        drop(trunk_group);

        let encoder_session = build_eagle3_session(
            built.encoder_graph,
            &enc_keyed,
            &device,
            Arc::clone(&mapping),
            governor,
            onnx_load_limits,
        )
        .with_context(|| format!("load EAGLE-3 encoder session from '{}'", path.display()))?;
        let decoder_session = build_eagle3_session(
            built.decoder_graph,
            &dec_keyed,
            &device,
            mapping,
            governor,
            onnx_load_limits,
        )
        .with_context(|| format!("load EAGLE-3 decoder session from '{}'", path.display()))?;

        let mut zeros = Vec::new();
        zeros
            .try_reserve_exact(per_kv_bytes)
            .with_context(|| format!("fallibly reserve {per_kv_bytes} bytes for EAGLE-3 KV"))?;
        zeros.resize(per_kv_bytes, 0u8);
        let kv_shape = vec![1, m.num_kv_heads, max_len, m.head_dim];
        let kv_k = Tensor::from_raw(built.cache_dtype, kv_shape.clone(), &zeros)?;
        let kv_v = Tensor::from_raw(built.cache_dtype, kv_shape, &zeros)?;

        tracing::info!(
            path = %path.display(),
            hidden = m.hidden_size,
            target_layers = ?m.target_layers,
            has_d2t = m.has_d2t,
            max_len,
            "loaded GGUF EAGLE-3 sidecar into proposer pool"
        );

        let hidden_size = m.hidden_size;
        Ok(Self {
            path: path.to_path_buf(),
            metadata: built.metadata,
            cache_dtype: built.cache_dtype,
            max_len,
            trunk_tap_slots,
            trunk_tap_count: trunk_tap_layers.len(),
            encoder_session,
            decoder_session,
            kv_k,
            kv_v,
            kv_len: 0,
            pending_g: vec![0.0; hidden_size],
            pending_refresh_tokens: Vec::new(),
            pending_refresh_g: Vec::new(),
            d2t,
            _sources: keep_sources,
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn reset(&mut self) {
        self.kv_len = 0;
        self.pending_g.fill(0.0);
        self.pending_refresh_tokens.clear();
        self.pending_refresh_g.clear();
    }

    fn encode_taps(&mut self, trunk_tap_features: &[f32], rows: usize) -> anyhow::Result<Vec<f32>> {
        let h_tgt = self.metadata.target_hidden_size;
        let trunk_width = self.trunk_tap_count * h_tgt;
        anyhow::ensure!(
            trunk_tap_features.len() == rows * trunk_width,
            "EAGLE-3 tap feature size mismatch: got {} floats for {rows} rows * {trunk_width}",
            trunk_tap_features.len()
        );
        let mut selected = vec![0.0f32; rows * 3 * h_tgt];
        for r in 0..rows {
            let src_row = &trunk_tap_features[r * trunk_width..(r + 1) * trunk_width];
            let dst_row = &mut selected[r * 3 * h_tgt..(r + 1) * 3 * h_tgt];
            for (k, &slot) in self.trunk_tap_slots.iter().enumerate() {
                dst_row[k * h_tgt..(k + 1) * h_tgt]
                    .copy_from_slice(&src_row[slot * h_tgt..(slot + 1) * h_tgt]);
            }
        }
        let feat_tensor = Tensor::from_f32(&[1, rows, 3 * h_tgt], &selected)?;
        let outputs = self
            .encoder_session
            .run(&[("target_features", &feat_tensor)])
            .context("run EAGLE-3 encoder session")?;
        let g = outputs
            .first()
            .context("EAGLE-3 encoder returned no output")?
            .try_as_slice_f32()
            .context("EAGLE-3 g_embeddings must be contiguous F32")?;
        anyhow::ensure!(g.len() == rows * self.metadata.hidden_size);
        Ok(g.to_vec())
    }

    fn run_decoder(
        &mut self,
        tokens: &[TokenId],
        g_rows: &[f32],
        start_pos: usize,
    ) -> anyhow::Result<(TokenId, Vec<f32>)> {
        let s = tokens.len();
        let h = self.metadata.hidden_size;
        anyhow::ensure!(s > 0 && g_rows.len() == s * h);
        anyhow::ensure!(
            start_pos + s <= self.max_len,
            "EAGLE-3 KV capacity {} exceeded (start_pos={start_pos}, seq={s})",
            self.max_len
        );
        let active_ctx = start_pos.max(1).next_power_of_two().min(self.max_len);
        let kv_len = active_ctx + s;
        let mask_elems = s
            .checked_mul(kv_len)
            .context("EAGLE-3 attention mask element count overflow")?;
        let mask_bytes = mask_elems
            .checked_mul(std::mem::size_of::<f32>())
            .context("EAGLE-3 attention mask byte size overflow")?;
        anyhow::ensure!(
            mask_bytes <= MAX_EAGLE3_MASK_BYTES,
            "EAGLE-3 attention mask ({mask_bytes} bytes for seq={s}, kv_len={kv_len}) exceeds bound ({MAX_EAGLE3_MASK_BYTES} bytes)"
        );
        let mut mask = Vec::new();
        mask.try_reserve_exact(mask_elems)
            .with_context(|| format!("fallibly reserve {mask_bytes} bytes for EAGLE-3 mask"))?;
        mask.resize(mask_elems, MASK_NEG_INF);
        for i in 0..s {
            let row = &mut mask[i * kv_len..(i + 1) * kv_len];
            for dst in &mut row[..start_pos] {
                *dst = 0.0;
            }
            for dst in &mut row[active_ctx..=active_ctx + i] {
                *dst = 0.0;
            }
        }
        let ids: Vec<i64> = tokens.iter().map(|&t| i64::from(t)).collect();
        let pos: Vec<i64> = (0..s).map(|i| (start_pos + i) as i64).collect();
        let elem_bytes = self.cache_dtype.byte_size();
        let row_bytes = self.metadata.head_dim * elem_bytes;
        let kv_heads = self.metadata.num_kv_heads;
        let mut k_buf = vec![0u8; kv_heads * active_ctx * row_bytes];
        let mut v_buf = vec![0u8; kv_heads * active_ctx * row_bytes];
        let k_src = self.kv_k.as_bytes();
        let v_src = self.kv_v.as_bytes();
        for hd in 0..kv_heads {
            let src_off = hd * self.max_len * row_bytes;
            let dst_off = hd * active_ctx * row_bytes;
            let copy_len = start_pos * row_bytes;
            k_buf[dst_off..dst_off + copy_len].copy_from_slice(&k_src[src_off..src_off + copy_len]);
            v_buf[dst_off..dst_off + copy_len].copy_from_slice(&v_src[src_off..src_off + copy_len]);
        }
        let ctx_shape = vec![1, kv_heads, active_ctx, self.metadata.head_dim];
        let ctx_k = Tensor::from_raw(self.cache_dtype, ctx_shape.clone(), &k_buf)?;
        let ctx_v = Tensor::from_raw(self.cache_dtype, ctx_shape, &v_buf)?;
        let ids_t = Tensor::from_i64(&[1, s], &ids)?;
        let g_t = Tensor::from_f32(&[1, s, h], g_rows)?;
        let pos_t = Tensor::from_i64(&[1, s], &pos)?;
        let mask_t = Tensor::from_f32(&[1, 1, s, kv_len], &mask)?;

        let outputs = self
            .decoder_session
            .run(&[
                ("input_ids", &ids_t),
                ("g_embeddings", &g_t),
                ("position_ids", &pos_t),
                ("attention_mask", &mask_t),
                ("ctx_k", &ctx_k),
                ("ctx_v", &ctx_v),
            ])
            .context("run EAGLE-3 decoder session")?;
        anyhow::ensure!(outputs.len() == 4);

        let prenorm = outputs[0]
            .try_as_slice_f32()
            .context("EAGLE-3 prenorm must be F32")?;
        let pk = outputs[1].as_bytes();
        let pv = outputs[2].as_bytes();
        let k_dst = self.kv_k.unique_host_bytes_mut()?;
        let v_dst = self.kv_v.unique_host_bytes_mut()?;
        for hd in 0..kv_heads {
            let src_off = hd * s * row_bytes;
            let dst_off = (hd * self.max_len + start_pos) * row_bytes;
            let len = s * row_bytes;
            k_dst[dst_off..dst_off + len].copy_from_slice(&pk[src_off..src_off + len]);
            v_dst[dst_off..dst_off + len].copy_from_slice(&pv[src_off..src_off + len]);
        }
        self.kv_len = start_pos + s;

        let raw_id = i64::from_le_bytes(
            outputs[3].as_bytes()[..8]
                .try_into()
                .context("EAGLE-3 top1_id missing 8 bytes")?,
        );
        let draft_idx = usize::try_from(raw_id)
            .ok()
            .filter(|&v| v < self.metadata.draft_vocab_size)
            .with_context(|| format!("EAGLE-3 top1_id {raw_id} out of draft vocab range"))?;
        let next_tok = match &self.d2t {
            Some(map) => map[draft_idx],
            None => draft_idx as TokenId,
        };
        let last_prenorm = prenorm[(s - 1) * h..s * h].to_vec();
        Ok((next_tok, last_prenorm))
    }

    pub(crate) fn prefill(
        &mut self,
        prompt_tokens: &[TokenId],
        trunk_tap_features: &[f32],
    ) -> anyhow::Result<()> {
        let n = prompt_tokens.len();
        if n == 0 {
            return Ok(());
        }
        anyhow::ensure!(
            n <= self.max_len,
            "EAGLE-3 prefill length ({n}) exceeds sidecar KV capacity ({}); pass a larger --ctx-size or switch to plain/dflash2",
            self.max_len
        );
        self.reset();
        let h = self.metadata.hidden_size;
        let g_all = self.encode_taps(trunk_tap_features, n)?;
        if n > 1 {
            // Pair prompt tokens `p[1..n]` with `g[0..n-1]` at positions `0..n-1`
            // in bounded chunks so attention mask memory stays O(256 * max_len).
            let shifted_len = n - 1;
            let mut offset = 0;
            while offset < shifted_len {
                let chunk = (shifted_len - offset).min(MAX_EAGLE3_PREFILL_CHUNK);
                let _ = self.run_decoder(
                    &prompt_tokens[1 + offset..1 + offset + chunk],
                    &g_all[offset * h..(offset + chunk) * h],
                    offset,
                )?;
                offset += chunk;
            }
        }
        self.pending_g.copy_from_slice(&g_all[(n - 1) * h..n * h]);
        Ok(())
    }

    pub(crate) fn draft(
        &mut self,
        anchor: TokenId,
        base_pos: usize,
        k: usize,
    ) -> anyhow::Result<Vec<TokenId>> {
        if k == 0 {
            return Ok(Vec::new());
        }
        let h = self.metadata.hidden_size;
        let refresh_len = self.pending_refresh_tokens.len();
        // EAGLE-3 KV positions trail target positions by 1 (`pos = base_pos - 1`).
        let target_eagle_pos = base_pos.saturating_sub(1);
        let available = self.max_len.saturating_sub(target_eagle_pos);
        let effective_k = k.min(available);
        if effective_k == 0 {
            return Ok(Vec::new());
        }
        let start_pos = target_eagle_pos.saturating_sub(refresh_len);
        anyhow::ensure!(
            self.kv_len == start_pos,
            "EAGLE-3 KV cursor ({}) != expected start_pos ({start_pos})",
            self.kv_len
        );

        let mut step0_toks = Vec::with_capacity(refresh_len + 1);
        step0_toks.extend_from_slice(&self.pending_refresh_tokens);
        step0_toks.push(anchor);
        let mut step0_g = Vec::with_capacity((refresh_len + 1) * h);
        step0_g.extend_from_slice(&self.pending_refresh_g);
        step0_g.extend_from_slice(&self.pending_g);
        self.pending_refresh_tokens.clear();
        self.pending_refresh_g.clear();

        let (mut cur_tok, mut cur_g) = self.run_decoder(&step0_toks, &step0_g, start_pos)?;
        let mut drafted = Vec::with_capacity(effective_k);
        drafted.push(cur_tok);
        for step in 1..effective_k {
            let (next_tok, next_g) =
                self.run_decoder(&[cur_tok], &cur_g, target_eagle_pos + step)?;
            drafted.push(next_tok);
            cur_tok = next_tok;
            cur_g = next_g;
        }
        Ok(drafted)
    }

    pub(crate) fn accept(
        &mut self,
        base_pos: usize,
        accepted_draft: &[TokenId],
        verify_tap_features: &[f32],
    ) -> anyhow::Result<()> {
        let m = accepted_draft.len();
        let h = self.metadata.hidden_size;
        let g_rows = self.encode_taps(verify_tap_features, 1 + m)?;
        // Step 0 (`anchor` at `base_pos - 1`) stays committed in EAGLE-3 KV.
        self.kv_len = base_pos;
        self.pending_refresh_tokens.clear();
        self.pending_refresh_tokens
            .extend_from_slice(accepted_draft);
        self.pending_refresh_g.clear();
        self.pending_refresh_g.extend_from_slice(&g_rows[..m * h]);
        self.pending_g.copy_from_slice(&g_rows[m * h..(m + 1) * h]);
        Ok(())
    }
}
