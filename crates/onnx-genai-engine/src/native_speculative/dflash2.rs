//! DFlash2 parallel block-diffusion speculative proposer (`dflash-Qwen4-*-Q8_0.gguf`).
//!
//! Runs two stateless Drift/Native `InferenceSession`s compiled from the sidecar
//! GGUF (sharing the trunk's `token_embd.weight` and `output.weight` zero-copy):
//!
//! 1. `inject_session`: projects committed trunk `hidden_tap_features`
//!    (`[1, M, n_taps * hidden]`) into per-layer `(K, V)` and writes them into
//!    5 pre-allocated fixed-capacity SWA ring KV buffers (`[1, 2, swa, 128]`,
//!    ~10 MiB total in F16, UMA shared-allocated when the plugin supports it).
//! 2. `draft_session`: fixed static shape `(B = block_size, C = swa)` running
//!    the 5-layer dense DFlash2 Transformer + dynamic local causal conv +
//!    cache-aware non-causal GQA attention + shared LM head + native `TopK(16)`
//!    + `selector_hidden`, returning only ~9 KiB (`cand_vals`, `cand_ids`,
//!      `gate`) for the exact 5 us CPU greedy bilinear lattice walk.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, bail};
use half::f16;
use onnx_genai_mobius::gguf as mobius_gguf;
use onnx_runtime_ir::{DataType, Graph};
use onnx_runtime_loader::AdmittedWeightSource;
use onnx_runtime_session::{DevicePreference, InferenceSession, KeyedWeightFile, Tensor};

use crate::TokenId;
use crate::engine::{EngineResourceGovernor, GgufImportPolicy, ImportedKvStorage};

const MASK_NEG_INF: f32 = -1.0e9;
const MAX_INJECT_CHUNK: usize = 512;
/// Hard ceiling on total DFlash2 SWA ring KV footprint (all layers K + V) so
/// hostile/malformed GGUF `sliding_window` metadata cannot trigger OOM aborts.
const MAX_DFLASH2_KV_RING_BYTES: usize = 512 * 1024 * 1024;

/// Zero-copy mmap-backed row reader for `selector_predecessor.weight` and
/// `selector_successor.weight` (`[vocab, rank]` in `Q8_0`, `F16`, or `F32`).
struct SelectorTable {
    source: AdmittedWeightSource,
    offset: usize,
    vocab_size: usize,
    rank: usize,
    storage: SelectorStorage,
}

#[derive(Clone, Copy, Debug)]
enum SelectorStorage {
    Q8_0 { blocks_per_row: usize },
    F16,
    F32,
}

impl SelectorTable {
    fn from_group(
        group: &onnx_runtime_loader::AdmittedGgufGroup<'_>,
        tensor_name: &str,
        vocab_size: usize,
        rank: usize,
    ) -> anyhow::Result<Self> {
        let ordinal = *group
            .index()
            .tensor_sources
            .get(tensor_name)
            .with_context(|| {
                format!(
                    "DFlash2 GGUF group missing source ordinal for selector table '{tensor_name}'"
                )
            })?;
        let source = group
            .sources()
            .get(ordinal)
            .with_context(|| {
                format!("DFlash2 GGUF source ordinal {ordinal} out of range for '{tensor_name}'")
            })?
            .clone();
        let view = group
            .tensor_view(tensor_name)
            .with_context(|| format!("borrow DFlash2 selector table '{tensor_name}' from group"))?;
        let base_ptr = source.bytes().as_ptr() as usize;
        let data_ptr = view.data.as_ptr() as usize;
        let offset = data_ptr
            .checked_sub(base_ptr)
            .context("selector table view lies outside admitted GGUF source")?;

        let (storage, expected_bytes) = match (view.packed_format, view.dtype) {
            (Some("gguf:q8_0") | Some("gguf.q8_0") | Some("q8_0"), _) => {
                anyhow::ensure!(
                    rank.is_multiple_of(32),
                    "Q8_0 selector table '{tensor_name}' rank ({rank}) must be a multiple of 32"
                );
                let blocks_per_row = rank / 32;
                let row_bytes = blocks_per_row
                    .checked_mul(34)
                    .and_then(|r| r.checked_mul(vocab_size))
                    .context("Q8_0 selector table byte size overflow")?;
                (SelectorStorage::Q8_0 { blocks_per_row }, row_bytes)
            }
            (None, DataType::Float16) => {
                let bytes = vocab_size
                    .checked_mul(rank)
                    .and_then(|n| n.checked_mul(2))
                    .context("F16 selector table byte size overflow")?;
                (SelectorStorage::F16, bytes)
            }
            (None, DataType::Float32) => {
                let bytes = vocab_size
                    .checked_mul(rank)
                    .and_then(|n| n.checked_mul(4))
                    .context("F32 selector table byte size overflow")?;
                (SelectorStorage::F32, bytes)
            }
            (packed, dtype) => {
                bail!(
                    "unsupported DFlash2 selector table '{tensor_name}' storage: packed={packed:?}, dtype={dtype:?}"
                );
            }
        };
        anyhow::ensure!(
            view.data.len() >= expected_bytes,
            "selector table '{tensor_name}' byte size ({}) < expected ({expected_bytes})",
            view.data.len()
        );
        Ok(Self {
            source,
            offset,
            vocab_size,
            rank,
            storage,
        })
    }

    fn read_row(&self, token_id: usize, out: &mut [f32]) -> anyhow::Result<()> {
        anyhow::ensure!(
            token_id < self.vocab_size,
            "DFlash2 selector token id {token_id} out of range for vocab {}",
            self.vocab_size
        );
        anyhow::ensure!(out.len() == self.rank);
        let bytes = &self.source.bytes()[self.offset..];
        match self.storage {
            SelectorStorage::Q8_0 { blocks_per_row } => {
                let row_bytes = blocks_per_row * 34;
                let row = &bytes[token_id * row_bytes..(token_id + 1) * row_bytes];
                dequantize_q8_0_row(row, blocks_per_row, out);
            }
            SelectorStorage::F16 => {
                let row_bytes = self.rank * 2;
                let row = &bytes[token_id * row_bytes..(token_id + 1) * row_bytes];
                for (dst, chunk) in out.iter_mut().zip(row.chunks_exact(2)) {
                    let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
                    *dst = f16::from_bits(bits).to_f32();
                }
            }
            SelectorStorage::F32 => {
                let row_bytes = self.rank * 4;
                let row = &bytes[token_id * row_bytes..(token_id + 1) * row_bytes];
                for (dst, chunk) in out.iter_mut().zip(row.chunks_exact(4)) {
                    *dst = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
        }
        Ok(())
    }
}

/// Dequantize one GGML `Q8_0` row (`blocks_per_row * 34` bytes) into `out` (`blocks_per_row * 32` f32s).
#[inline]
fn dequantize_q8_0_row(row_bytes: &[u8], blocks_per_row: usize, out: &mut [f32]) {
    for b in 0..blocks_per_row {
        let blk = &row_bytes[b * 34..(b + 1) * 34];
        let scale = f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])).to_f32();
        let dst = &mut out[b * 32..(b + 1) * 32];
        for (d, &q) in dst.iter_mut().zip(&blk[2..34]) {
            *d = scale * f32::from(q as i8);
        }
    }
}

fn build_sidecar_session(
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
        .context("prepare Host funding for DFlash2 sidecar session")?;
    builder =
        builder.sibling_executor_storage(onnx_runtime_session::SiblingStoragePolicy::HostFunding(
            onnx_runtime_session::HostExecutorFunding::new(header_funding)
                .context("validate Host funding for DFlash2 sidecar session")?,
        ));
    let host = Arc::new(
        onnx_runtime_ep_cpu::CpuExecutionProvider::initialized_with_resources(cpu_resources)
            .context("initialize CPU execution provider for DFlash2 sidecar")?,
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
            .context("initialize plugin EP for DFlash2 sidecar")?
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
                .with_fusion_min_net_score(
                    onnx_genai_runtime_config::runtime_config().plugin_fusion_min_net_score,
                ),
            );
            builder = builder.execution_provider(ep);
        }
        _ => {
            builder = builder.execution_provider(cpu_ep);
        }
    }
    builder = builder.runtime_policy(crate::native_decode_device::session_runtime_policy());
    builder.build().context("build DFlash2 sidecar session")
}

fn allocate_ctx_kv_tensor(dtype: DataType, shape: &[usize]) -> anyhow::Result<Tensor> {
    let elem_bytes = dtype.byte_size();
    let total_bytes = shape
        .iter()
        .try_fold(elem_bytes, |acc, &d| acc.checked_mul(d))
        .context("DFlash2 context KV byte size overflow")?;
    let mut zeros = Vec::new();
    zeros
        .try_reserve_exact(total_bytes)
        .with_context(|| format!("fallibly reserve {total_bytes} bytes for DFlash2 context KV"))?;
    zeros.resize(total_bytes, 0u8);
    Tensor::from_raw(dtype, shape.to_vec(), &zeros)
        .context("allocate host DFlash2 context KV buffer")
}

pub(crate) struct DFlash2Runner {
    path: PathBuf,
    metadata: mobius_gguf::dflash::DFlash2Metadata,
    cache_dtype: DataType,
    inject_session: InferenceSession,
    draft_session: InferenceSession,
    /// Pre-allocated SWA ring KV buffers `[1, num_kv_heads, sliding_window, head_dim]`
    /// per layer, shared-allocated in Metal UMA when available for zero-copy reads.
    ctx_k: Vec<Tensor>,
    ctx_v: Vec<Tensor>,
    /// Number of committed context tokens injected so far (`0 ..= 1M`).
    ctx_len: usize,
    selector_predecessor: SelectorTable,
    selector_successor: SelectorTable,
    /// Keep admitted GGUF mmaps alive for the lifetime of both sessions.
    _sources: Vec<AdmittedWeightSource>,
}

impl DFlash2Runner {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn load_from_gguf(
        path: &Path,
        trunk_sources: &[AdmittedWeightSource],
        device: crate::NativeDecodeDevice,
        kv_storage: ImportedKvStorage,
        policy: &GgufImportPolicy,
        onnx_load_limits: &onnx_runtime_loader::OnnxLoadLimits,
        governor: &Arc<EngineResourceGovernor>,
    ) -> anyhow::Result<Self> {
        let mapping = governor.mapping_admission();
        let control = crate::ModelLoadControl::uncancelled();

        let dflash_selection = crate::GgufSourceSelection::Discover(path.to_path_buf());
        let dflash_sources = crate::engine::gguf_sources::admit(
            &dflash_selection,
            &mapping,
            policy,
            &control,
            "dflash2-sidecar.gguf",
        )
        .with_context(|| format!("admit DFlash2 sidecar GGUF '{}'", path.display()))?;
        let dflash_group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
            &dflash_sources,
            policy.max_shards.get(),
            policy.header_bytes.get(),
            || Ok(()),
        )
        .with_context(|| format!("index DFlash2 sidecar GGUF '{}'", path.display()))?;

        let needs_trunk = !dflash_group
            .index()
            .index
            .tensors
            .contains_key("token_embd.weight")
            || !dflash_group
                .index()
                .index
                .tensors
                .contains_key("output.weight");
        let trunk_group = if needs_trunk {
            anyhow::ensure!(
                !trunk_sources.is_empty(),
                "DFlash2 sidecar '{}' omits token_embd.weight/output.weight and requires an admitted GGUF trunk companion",
                path.display()
            );
            Some(
                onnx_runtime_loader::AdmittedGgufGroup::from_sources(
                    trunk_sources,
                    policy.max_shards.get(),
                    policy.header_bytes.get(),
                    || Ok(()),
                )
                .context("index admitted trunk GGUF sources for DFlash2 shared weights")?,
            )
        } else {
            None
        };

        // DFlash2 SWA KV cache uses F16 (10 MiB total) or F32 (20 MiB total).
        let cache_dtype = match kv_storage {
            ImportedKvStorage::Float32 => DataType::Float32,
            ImportedKvStorage::Float16
            | ImportedKvStorage::Bfloat16
            | ImportedKvStorage::Float8E4M3Fn => DataType::Float16,
        };
        let options = mobius_gguf::BuildOptions {
            sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
            context_limit: None,
            cache_dtype,
            max_layers: onnx_load_limits.expanded_nodes.get(),
            max_tensors: policy.max_fact_values.get(),
            max_nodes: onnx_load_limits.expanded_nodes.get(),
            max_inline_bytes: policy.graph_bytes.get(),
        };
        let built =
            mobius_gguf::build_dflash2_sidecar(&dflash_group, trunk_group.as_ref(), options)
                .with_context(|| format!("build DFlash2 graphs from '{}'", path.display()))?;

        // Validate total SWA KV ring footprint against a strict hard bound
        // before building sessions or allocating buffers.
        let m = &built.metadata;
        let per_tensor_bytes = [1, m.num_kv_heads, m.sliding_window, m.head_dim]
            .iter()
            .try_fold(built.cache_dtype.byte_size(), |acc, &d| acc.checked_mul(d))
            .context("DFlash2 KV ring per-tensor byte size overflow")?;
        let total_ring_bytes = per_tensor_bytes
            .checked_mul(m.num_layers)
            .and_then(|n| n.checked_mul(2))
            .context("DFlash2 total KV ring byte size overflow")?;
        anyhow::ensure!(
            total_ring_bytes <= MAX_DFLASH2_KV_RING_BYTES,
            "DFlash2 SWA KV ring footprint ({total_ring_bytes} bytes for sliding_window={}, layers={}) exceeds hard admission limit ({MAX_DFLASH2_KV_RING_BYTES} bytes)",
            m.sliding_window,
            m.num_layers,
        );

        // Build keyed files using the canonical group `tensor_sources` map so
        // split multi-shard GGUFs work without reparsing individual shards.
        // Sidecar draft bindings get explicit identity renames so they always
        // take precedence over trunk `blk.*` tensors while shared trunk weights
        // resolve zero-copy from the admitted trunk shards.
        let draft_binding_names: std::collections::HashSet<&str> = built
            .draft_bindings
            .iter()
            .map(|b| b.name.as_str())
            .collect();
        let inject_keyed = dflash_group.keyed_files();
        let mut draft_keyed = Vec::new();
        for (pos, mut kf) in dflash_group.keyed_files().into_iter().enumerate() {
            let member_ordinal = dflash_group.index().source_order[pos];
            for (name, &ord) in &dflash_group.index().tensor_sources {
                if ord == member_ordinal && draft_binding_names.contains(name.as_str()) {
                    kf = kf.rename(name.clone(), name.clone());
                }
            }
            draft_keyed.push(kf);
        }
        if let Some(tg) = &trunk_group {
            let tied_head_ordinal = if built.metadata.shared_tied_output_head {
                tg.index().tensor_sources.get("token_embd.weight").copied()
            } else {
                None
            };
            for (pos, mut kf) in tg.keyed_files().into_iter().enumerate() {
                let member_ordinal = tg.index().source_order[pos];
                if tied_head_ordinal == Some(member_ordinal) {
                    kf = kf.rename("token_embd.weight", "trunk.tied_output.weight");
                }
                draft_keyed.push(kf);
            }
        }

        // Open mmap-backed CPU row readers independently from each table's
        // canonical owning shard in the admitted GGUF group.
        let selector_predecessor = SelectorTable::from_group(
            &dflash_group,
            "selector_predecessor.weight",
            built.metadata.vocab_size,
            built.metadata.selector_rank,
        )?;
        let selector_successor = SelectorTable::from_group(
            &dflash_group,
            "selector_successor.weight",
            built.metadata.vocab_size,
            built.metadata.selector_rank,
        )?;

        let mut keep_sources: Vec<AdmittedWeightSource> = dflash_group
            .index()
            .source_order
            .iter()
            .map(|&ord| dflash_sources[ord].clone())
            .collect();
        if let Some(tg) = &trunk_group {
            for &ord in &tg.index().source_order {
                keep_sources.push(trunk_sources[ord].clone());
            }
        }
        drop(dflash_group);
        drop(trunk_group);

        let inject_session = build_sidecar_session(
            built.inject_graph,
            &inject_keyed,
            &device,
            Arc::clone(&mapping),
            governor,
            onnx_load_limits,
        )
        .with_context(|| format!("load DFlash2 inject session from '{}'", path.display()))?;
        let draft_session = build_sidecar_session(
            built.draft_graph,
            &draft_keyed,
            &device,
            mapping,
            governor,
            onnx_load_limits,
        )
        .with_context(|| format!("load DFlash2 draft session from '{}'", path.display()))?;

        let m = &built.metadata;
        let kv_shape = [1, m.num_kv_heads, m.sliding_window, m.head_dim];
        let mut ctx_k = Vec::with_capacity(m.num_layers);
        let mut ctx_v = Vec::with_capacity(m.num_layers);
        for _ in 0..m.num_layers {
            ctx_k.push(allocate_ctx_kv_tensor(built.cache_dtype, &kv_shape)?);
            ctx_v.push(allocate_ctx_kv_tensor(built.cache_dtype, &kv_shape)?);
        }

        tracing::info!(
            path = %path.display(),
            layers = m.num_layers,
            block_size = m.block_size,
            swa = m.sliding_window,
            target_layers = ?m.target_layers,
            shared_embd = m.shared_token_embd,
            shared_head = m.shared_output_head,
            "loaded DFlash2 parallel block-diffusion sidecar into proposer pool"
        );

        Ok(Self {
            path: path.to_path_buf(),
            metadata: built.metadata,
            cache_dtype: built.cache_dtype,
            inject_session,
            draft_session,
            ctx_k,
            ctx_v,
            ctx_len: 0,
            selector_predecessor,
            selector_successor,
            _sources: keep_sources,
        })
    }

    pub(crate) fn path(&self) -> &Path {
        &self.path
    }

    pub(crate) fn metadata(&self) -> &mobius_gguf::dflash::DFlash2Metadata {
        &self.metadata
    }

    pub(crate) fn reset(&mut self) {
        self.ctx_len = 0;
    }

    /// Maximum power-of-two chunk width shared by both `inject` and
    /// `warmup_pipelines` so long prompts decompose exclusively into pre-warmed
    /// Metal shapes (`1, 2, 4, 8, 16, 32, 64, 128`).
    fn max_inject_pow2_chunk(&self) -> usize {
        let cap = MAX_INJECT_CHUNK
            .min(self.metadata.sliding_window)
            .clamp(1, 128);
        1usize << cap.ilog2()
    }

    /// Pre-compile plugin/Metal pipelines for DFlash2 `inject` (all power-of-two
    /// chunk widths up to `max_inject_pow2_chunk()`) and `draft` (initial
    /// `active_ctx = 128` and `256` buckets) at startup so speculative requests
    /// avoid `MTLCompilerService` JIT stalls, then unconditionally reset state.
    pub(crate) fn warmup_pipelines(&mut self, vocab_bound: usize) -> anyhow::Result<()> {
        let swa = self.metadata.sliding_window;
        let max_chunk = self.max_inject_pow2_chunk();
        let tap_width = self.metadata.target_layers.len() * self.metadata.hidden_size;
        let mut width = 1usize;
        while width <= max_chunk {
            let dummy = vec![0.0f32; width * tap_width];
            self.reset();
            if let Err(err) = self.inject(&dummy, 0, width) {
                tracing::warn!(
                    width,
                    error = %err,
                    "startup plugin warmup DFlash2 inject width failed"
                );
            }
            width <<= 1;
        }
        // Seed committed rows across initial context buckets (`128` and `256`
        // when `swa >= 256`) so `draft` compiles both plans at startup instead
        // of stalling mid-generation when a response crosses 128 tokens.
        let anchor = (17 % vocab_bound.max(1)) as TokenId;
        let k = self.metadata.block_size.saturating_sub(1).max(1);
        for &target_pos in &[1usize, 129] {
            if target_pos > swa {
                continue;
            }
            self.reset();
            let seed = vec![0.0f32; target_pos * tap_width];
            if self.inject(&seed, 0, target_pos).is_ok()
                && let Err(err) = self.draft(anchor, target_pos, k)
            {
                tracing::warn!(
                    target_pos,
                    error = %err,
                    "startup plugin warmup DFlash2 draft failed"
                );
            }
        }
        self.reset();
        Ok(())
    }

    /// Inject `rows` committed trunk `hidden_tap_features` rows starting at
    /// `start_pos` into the 5-layer SWA ring KV cache.
    pub(crate) fn inject(
        &mut self,
        target_features: &[f32],
        start_pos: usize,
        rows: usize,
    ) -> anyhow::Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let tap_width = self.metadata.target_layers.len() * self.metadata.hidden_size;
        anyhow::ensure!(
            target_features.len() == rows * tap_width,
            "DFlash2 inject tap feature size mismatch: got {} floats for {rows} rows * {tap_width}",
            target_features.len()
        );
        let swa = self.metadata.sliding_window;
        let kv_heads = self.metadata.num_kv_heads;
        let head_dim = self.metadata.head_dim;
        let elem_bytes = self.cache_dtype.byte_size();
        let row_bytes = head_dim * elem_bytes;

        // The inject graph is stateless: when `rows > swa` (e.g. long prefill),
        // older rows would immediately be overwritten in the SWA ring, so only
        // inject the final `swa` rows. Decompose along power-of-two chunk widths
        // (`<= min(MAX_INJECT_CHUNK, swa)`) so plugin/Metal backends compile only
        // a small bounded set of shapes (`1, 2, 4, 8, ...`) instead of JIT-compiling
        // a fresh shader for every unseen prompt or accepted-token count.
        let max_chunk = self.max_inject_pow2_chunk();
        let mut offset = rows.saturating_sub(swa);
        while offset < rows {
            let remaining = (rows - offset).min(max_chunk);
            let chunk = 1usize << remaining.ilog2();
            let pos0 = start_pos + offset;
            let feat_slice = &target_features[offset * tap_width..(offset + chunk) * tap_width];
            let feat_tensor = Tensor::from_f32(&[1, chunk, tap_width], feat_slice)?;
            let pos_vec: Vec<i64> = (0..chunk).map(|i| (pos0 + i) as i64).collect();
            let pos_tensor = Tensor::from_i64(&[1, chunk], &pos_vec)?;

            let outputs = self
                .inject_session
                .run(&[
                    ("target_features", &feat_tensor),
                    ("position_ids", &pos_tensor),
                ])
                .context("run DFlash2 inject session")?;
            anyhow::ensure!(
                outputs.len() == self.metadata.num_layers * 2,
                "DFlash2 inject expected {} outputs, got {}",
                self.metadata.num_layers * 2,
                outputs.len()
            );

            // Scatter `[1, kv_heads, chunk, head_dim]` into ring slots `(pos0 + r) % swa`.
            for l in 0..self.metadata.num_layers {
                let k_out = &outputs[l * 2];
                let v_out = &outputs[l * 2 + 1];
                let k_src = k_out.as_bytes();
                let v_src = v_out.as_bytes();
                let k_dst = self.ctx_k[l]
                    .unique_host_bytes_mut()
                    .context("DFlash2 ctx_k buffer not host-writable")?;
                let v_dst = self.ctx_v[l]
                    .unique_host_bytes_mut()
                    .context("DFlash2 ctx_v buffer not host-writable")?;
                for h in 0..kv_heads {
                    let src_head_base = h * chunk * row_bytes;
                    let dst_head_base = h * swa * row_bytes;
                    // Copy in at most 2 contiguous runs across ring wrap.
                    let start_slot = pos0 % swa;
                    let first_run = chunk.min(swa - start_slot);
                    let first_bytes = first_run * row_bytes;
                    k_dst[dst_head_base + start_slot * row_bytes
                        ..dst_head_base + start_slot * row_bytes + first_bytes]
                        .copy_from_slice(&k_src[src_head_base..src_head_base + first_bytes]);
                    v_dst[dst_head_base + start_slot * row_bytes
                        ..dst_head_base + start_slot * row_bytes + first_bytes]
                        .copy_from_slice(&v_src[src_head_base..src_head_base + first_bytes]);
                    if first_run < chunk {
                        let rem_bytes = (chunk - first_run) * row_bytes;
                        k_dst[dst_head_base..dst_head_base + rem_bytes].copy_from_slice(
                            &k_src[src_head_base + first_bytes
                                ..src_head_base + first_bytes + rem_bytes],
                        );
                        v_dst[dst_head_base..dst_head_base + rem_bytes].copy_from_slice(
                            &v_src[src_head_base + first_bytes
                                ..src_head_base + first_bytes + rem_bytes],
                        );
                    }
                }
            }
            offset += chunk;
        }
        self.ctx_len = start_pos + rows;
        Ok(())
    }

    /// Propose up to `k` (`<= block_size - 1`) speculative draft tokens in ONE
    /// parallel DFlash2 block-diffusion forward + greedy bilinear path walk.
    pub(crate) fn draft(
        &mut self,
        anchor: TokenId,
        base_pos: usize,
        k: usize,
    ) -> anyhow::Result<Vec<TokenId>> {
        self.draft_with_seed(anchor, None, base_pos, k)
    }

    /// Cooperative DMTP draft: when `seeded_first_token` (`Some(d_1)`) is
    /// provided by Qwen4 Native MTP, fills slot 1 of the noise block with `d_1`
    /// (`[anchor, d_1, MASK, ...]`) so causal DFlash2 attention and the greedy
    /// bilinear selector condition positions `2..=k` on MTP's exact first token.
    pub(crate) fn draft_with_seed(
        &mut self,
        anchor: TokenId,
        seeded_first_token: Option<TokenId>,
        base_pos: usize,
        k: usize,
    ) -> anyhow::Result<Vec<TokenId>> {
        let max_k = self.metadata.block_size.saturating_sub(1);
        let n_draft = k.min(max_k);
        if n_draft == 0 {
            return Ok(Vec::new());
        }
        if let Some(d1) = seeded_first_token
            && n_draft == 1
        {
            return Ok(vec![d1]);
        }
        anyhow::ensure!(
            self.ctx_len == base_pos,
            "DFlash2 context cursor ({}) diverged from target base_pos ({base_pos})",
            self.ctx_len
        );

        let b = self.metadata.block_size;
        let swa = self.metadata.sliding_window;
        let mask_id = i64::from(self.metadata.mask_token_id);

        // Bucket active context length to power-of-two tiers (`128..=swa`) so
        // short/medium contexts avoid reading 2048 empty KV slots while Drift
        // Metal compiles at most 5 fixed-shape plans over the server lifetime.
        let active_ctx = if base_pos >= swa {
            swa
        } else {
            base_pos.max(1).next_power_of_two().clamp(128.min(swa), swa)
        };

        // Keep DFlash2's noise block strictly in-distribution (`[anchor, MASK, ...]`)
        // so its dynamic local conv weights see their trained input distribution;
        // in cooperative DMTP, MTP's `d_1` seeds token #1 and the bilinear
        // selector's predecessor for positions `2..=k`.
        let mut ids = vec![mask_id; b];
        ids[0] = i64::from(anchor);
        let pos_vec: Vec<i64> = (0..b).map(|i| (base_pos + i) as i64).collect();

        // Build additive SWA attention mask `[1, 1, B, active_ctx + B]`.
        let kv_len = active_ctx + b;
        let mut mask = vec![MASK_NEG_INF; b * kv_len];
        for i in 0..b {
            let row = &mut mask[i * kv_len..(i + 1) * kv_len];
            let q_pos = base_pos + i;
            if base_pos < swa {
                // Linear prefix [0 .. base_pos) lives in slots 0..base_pos <= active_ctx.
                let min_valid = q_pos.saturating_sub(swa.saturating_sub(1));
                if min_valid < base_pos {
                    row[min_valid..base_pos].fill(0.0);
                }
            } else {
                // Full ring buffer (`active_ctx == swa`).
                for (slot, dst) in row[..swa].iter_mut().enumerate() {
                    let dist_from_last = (base_pos - 1 + swa - slot) % swa;
                    let p = (base_pos - 1) - dist_from_last;
                    if q_pos - p < swa {
                        *dst = 0.0;
                    }
                }
            }
            // Within the B-token noise block, apply both the SWA distance
            // bound (`|i - j| < swa`) and `dflash.attention.causal`.
            for j in 0..b {
                if (!self.metadata.causal_attn || j <= i) && i.abs_diff(j) < swa {
                    row[active_ctx + j] = 0.0;
                }
            }
        }

        let ids_tensor = Tensor::from_i64(&[1, b], &ids)?;
        let pos_tensor = Tensor::from_i64(&[1, b], &pos_vec)?;
        let mask_tensor = Tensor::from_f32(&[1, 1, b, kv_len], &mask)?;
        let kv_names: Vec<(String, String)> = (0..self.metadata.num_layers)
            .map(|l| (format!("ctx_k.{l}"), format!("ctx_v.{l}")))
            .collect();

        // Slice leading `active_ctx` rows per head when `active_ctx < swa`.
        let elem_bytes = self.cache_dtype.byte_size();
        let row_bytes = self.metadata.head_dim * elem_bytes;
        let kv_heads = self.metadata.num_kv_heads;
        let sliced_kv: Vec<(Tensor, Tensor)> = if active_ctx < swa {
            let mut out = Vec::with_capacity(self.metadata.num_layers);
            let mut k_buf = vec![0u8; kv_heads * active_ctx * row_bytes];
            let mut v_buf = vec![0u8; kv_heads * active_ctx * row_bytes];
            for l in 0..self.metadata.num_layers {
                let k_src = self.ctx_k[l].as_bytes();
                let v_src = self.ctx_v[l].as_bytes();
                for h in 0..kv_heads {
                    let src_off = h * swa * row_bytes;
                    let dst_off = h * active_ctx * row_bytes;
                    let len = active_ctx * row_bytes;
                    k_buf[dst_off..dst_off + len].copy_from_slice(&k_src[src_off..src_off + len]);
                    v_buf[dst_off..dst_off + len].copy_from_slice(&v_src[src_off..src_off + len]);
                }
                let shape = vec![1, kv_heads, active_ctx, self.metadata.head_dim];
                out.push((
                    Tensor::from_raw(self.cache_dtype, shape.clone(), &k_buf)?,
                    Tensor::from_raw(self.cache_dtype, shape, &v_buf)?,
                ));
            }
            out
        } else {
            Vec::new()
        };

        let mut inputs: Vec<(&str, &Tensor)> = Vec::with_capacity(3 + self.metadata.num_layers * 2);
        inputs.push(("input_ids", &ids_tensor));
        inputs.push(("position_ids", &pos_tensor));
        inputs.push(("attention_mask", &mask_tensor));
        for (l, (kn, vn)) in kv_names.iter().enumerate() {
            if active_ctx < swa {
                inputs.push((kn.as_str(), &sliced_kv[l].0));
                inputs.push((vn.as_str(), &sliced_kv[l].1));
            } else {
                inputs.push((kn.as_str(), &self.ctx_k[l]));
                inputs.push((vn.as_str(), &self.ctx_v[l]));
            }
        }

        let outputs = self
            .draft_session
            .run(&inputs)
            .context("run DFlash2 parallel block-diffusion draft session")?;
        anyhow::ensure!(
            outputs.len() == 3,
            "DFlash2 draft expected 3 outputs (cand_vals, cand_ids, gate), got {}",
            outputs.len()
        );

        let cand_vals = outputs[0]
            .try_as_slice_f32()
            .context("DFlash2 cand_vals must be contiguous F32")?;
        anyhow::ensure!(
            outputs[1].dtype == DataType::Int64,
            "DFlash2 cand_ids must be Int64, got {:?}",
            outputs[1].dtype
        );
        let cand_ids: Vec<i64> = outputs[1]
            .as_bytes()
            .chunks_exact(8)
            .map(|c| i64::from_le_bytes([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7]]))
            .collect();
        let gate = outputs[2]
            .try_as_slice_f32()
            .context("DFlash2 gate must be contiguous F32")?;

        let pred_rows = b - 1;
        let top_k = self.metadata.selector_top_k;
        let rank = self.metadata.selector_rank;
        anyhow::ensure!(
            cand_vals.len() == pred_rows * top_k && cand_ids.len() == pred_rows * top_k
        );
        anyhow::ensure!(gate.len() == pred_rows * rank);

        let mut pred_vec = vec![0.0f32; rank];
        let mut cond_vec = vec![0.0f32; rank];
        let mut succ_vec = vec![0.0f32; rank];
        let mut drafted = Vec::with_capacity(n_draft);
        let (start_idx, mut prev_tok) = match seeded_first_token {
            Some(d1) => {
                drafted.push(d1);
                (1usize, d1 as usize)
            }
            None => (0usize, anchor as usize),
        };

        for pos_idx in start_idx..n_draft {
            self.selector_predecessor
                .read_row(prev_tok, &mut pred_vec)?;
            let g_row = &gate[pos_idx * rank..(pos_idx + 1) * rank];
            for r in 0..rank {
                cond_vec[r] = pred_vec[r] * g_row[r];
            }
            let vals_row = &cand_vals[pos_idx * top_k..(pos_idx + 1) * top_k];
            let ids_row = &cand_ids[pos_idx * top_k..(pos_idx + 1) * top_k];
            let mut best_score = f32::NEG_INFINITY;
            let mut best_tok = ids_row[0];
            for j in 0..top_k {
                let c_id = ids_row[j];
                if c_id < 0 || (c_id as usize) >= self.metadata.vocab_size {
                    continue;
                }
                self.selector_successor
                    .read_row(c_id as usize, &mut succ_vec)?;
                let mut dot = 0.0f32;
                for r in 0..rank {
                    dot += cond_vec[r] * succ_vec[r];
                }
                let score = vals_row[j] + dot;
                if score > best_score {
                    best_score = score;
                    best_tok = c_id;
                }
            }
            let tok = u32::try_from(best_tok).context("DFlash2 selected negative token id")?;
            drafted.push(tok);
            prev_tok = tok as usize;
        }
        Ok(drafted)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q8_0_row_dequantization_matches_ggml_layout() {
        let mut blk = vec![0u8; 34];
        let scale = f16::from_f32(0.5);
        blk[0..2].copy_from_slice(&scale.to_bits().to_le_bytes());
        for j in 0..32 {
            blk[2 + j] = (j as i8 - 16) as u8;
        }
        let mut out = vec![0.0f32; 32];
        dequantize_q8_0_row(&blk, 1, &mut out);
        assert_eq!(out[0], -8.0);
        assert_eq!(out[16], 0.0);
        assert_eq!(out[31], 7.5);
    }
}
