//! Static-KV dual-graph decoder (`Prefill AR-N` + `Decode AR-1`).
//!
//! Fixed-shape accelerators (Hexagon NPU, Apple ANE, OpenVINO NPU, static-shape
//! GPU/CPU compilers) require static input shapes at compile time, yet running
//! prompt prefill one token at a time (`AR-1`) leaves 20–50× compute throughput
//! unused. This module compiles a single static-KV model graph into two
//! shape-specialized [`InferenceSession`]s:
//!
//! - **`prefill_session` (`AR-N`)**: processes full `N`-token prompt chunks in
//!   one accelerator invocation.
//! - **`decode_session` (`AR-1`)**: processes any `< N` prompt tail tokens
//!   without KV padding pollution, then runs autoregressive token generation.
//!
//! Both sessions share the same fixed-capacity KV state tensors and can share
//! one [`SessionBuilder::ep_context_cache_dir`] directory, where each shape
//! specialization receives its own deterministic SHA-256 `EPContext` cache key.

use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{Context, bail};
use half::f16;
use onnx_runtime_ep_api::ExecutionProvider;
use onnx_runtime_ir::{DataType, Dim, Graph};
use onnx_runtime_loader::WeightStore;
use onnx_runtime_session::{InferenceSession, SessionBuilder, Tensor};

/// Port names and fixed-capacity geometry for a static-KV dual-graph decoder.
#[derive(Clone, Debug)]
pub struct StaticKvDualGraphConfig {
    /// Fixed chunk size `N` compiled for the prefill graph (`AR-N`).
    /// Setting `prefill_chunk = 1` disables dual-graph specialization and uses
    /// only the `AR-1` session.
    pub prefill_chunk: usize,
    /// Fixed KV cache capacity (`max_kv_len`).
    pub max_kv_len: usize,
    /// Input token ID port name (shape `[1, seq_len]`).
    pub input_ids_port: String,
    /// Optional position ID port name (shape `[1, seq_len]`).
    pub position_ids_port: Option<String>,
    /// Optional additive causal attention mask port name
    /// (shape `[1, 1, seq_len, max_kv_len]` or `[1, seq_len, max_kv_len]`).
    pub attention_mask_port: Option<String>,
    /// Output logits port name (shape `[1, seq_len, vocab]`).
    pub logits_port: String,
    /// Explicit `(past_input_port, present_output_port)` pairs. When empty,
    /// discovered automatically from graph I/O names (`past_*` <-> `present*`).
    pub kv_pairs: Vec<(String, String)>,
    /// Value written to masked positions of the additive attention mask.
    /// Defaults to `-1e4` so it remains finite in both `Float16` and `Float32`.
    pub masked_attention_value: f32,
    /// Optional host-side `EPContext` disk cache directory shared by the
    /// `AR-N` prefill and `AR-1` decode sessions.
    pub ep_context_cache_dir: Option<PathBuf>,
}

impl StaticKvDualGraphConfig {
    /// Default configuration for standard ONNX static-KV decoder graphs.
    pub fn new(prefill_chunk: usize, max_kv_len: usize) -> Self {
        Self {
            prefill_chunk,
            max_kv_len,
            input_ids_port: "input_ids".to_owned(),
            position_ids_port: Some("position_ids".to_owned()),
            attention_mask_port: Some("attention_mask".to_owned()),
            logits_port: "logits".to_owned(),
            kv_pairs: Vec::new(),
            masked_attention_value: -1.0e4,
            ep_context_cache_dir: None,
        }
    }

    /// Enable optional host-side `EPContext` disk caching for both graphs.
    #[must_use]
    pub fn with_ep_context_cache_dir(mut self, dir: impl Into<PathBuf>) -> Self {
        self.ep_context_cache_dir = Some(dir.into());
        self
    }
}

/// Source model used to build the paired `AR-N` prefill and `AR-1` decode
/// sessions.
pub enum StaticKvModelSource<'a> {
    Path(&'a Path),
    BoundGraph {
        graph: &'a Graph,
        weights: Arc<WeightStore>,
    },
}

#[derive(Clone, Debug)]
struct ResolvedKvSlot {
    past_port: String,
    present_output_idx: usize,
    dtype: DataType,
    shape: Vec<usize>,
}

#[derive(Clone, Debug)]
struct MaskPortMeta {
    name: String,
    dtype: DataType,
    rank: usize,
}

#[derive(Clone, Debug)]
struct PortDtypeMeta {
    name: String,
    dtype: DataType,
}

/// Execution telemetry proving how many `AR-N` prefill chunks and `AR-1`
/// decode steps were dispatched.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct StaticKvDualStats {
    pub prefill_chunk_runs: u64,
    pub decode_step_runs: u64,
}

/// EP-agnostic static-KV dual-graph decoder (`Prefill AR-N` + `Decode AR-1`).
pub struct StaticKvDualGraphDecoder {
    prefill_session: Option<InferenceSession>,
    decode_session: InferenceSession,
    prefill_chunk: usize,
    max_kv_len: usize,
    masked_attention_value: f32,
    input_ids: PortDtypeMeta,
    position_ids: Option<PortDtypeMeta>,
    attention_mask: Option<MaskPortMeta>,
    logits_output_idx: usize,
    kv_slots: Vec<ResolvedKvSlot>,
    kv_state: Vec<Tensor>,
    current_len: usize,
    stats: StaticKvDualStats,
}

impl StaticKvDualGraphDecoder {
    /// Compile the `AR-1` decode session and (when `config.prefill_chunk > 1`)
    /// the `AR-N` prefill session from `source` on `provider`.
    pub fn build(
        source: StaticKvModelSource<'_>,
        provider: Arc<dyn ExecutionProvider>,
        config: StaticKvDualGraphConfig,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            config.prefill_chunk >= 1,
            "StaticKvDualGraphConfig.prefill_chunk must be >= 1, got 0"
        );
        anyhow::ensure!(
            config.max_kv_len >= 1,
            "StaticKvDualGraphConfig.max_kv_len must be >= 1, got 0"
        );
        anyhow::ensure!(
            config.prefill_chunk <= config.max_kv_len,
            "StaticKvDualGraphConfig.prefill_chunk ({}) exceeds max_kv_len ({}); lower prefill_chunk or increase max_kv_len",
            config.prefill_chunk,
            config.max_kv_len
        );

        // Load/inspect one prepared snapshot first so path-based and graph-based
        // builds derive optional-port overrides and attention-mask ranks from
        // the exact same model inputs.
        let prepared = match source {
            StaticKvModelSource::Path(path) => SessionBuilder::new()
                .model(path)
                .execution_provider(Arc::clone(&provider))
                .prepare_model()
                .with_context(|| format!("prepare static-KV model '{}'", path.display()))?,
            StaticKvModelSource::BoundGraph { graph, weights } => SessionBuilder::new()
                .model_graph(graph.clone(), Arc::clone(&weights))
                .execution_provider(Arc::clone(&provider))
                .prepare_model()
                .context("prepare static-KV bound graph")?,
        };

        let decode_session =
            build_specialized_session(&prepared, Arc::clone(&provider), &config, 1)
                .context("build AR-1 static-KV decode session")?;

        let prefill_session = if config.prefill_chunk > 1 {
            Some(
                build_specialized_session(&prepared, provider, &config, config.prefill_chunk)
                    .with_context(|| {
                        format!(
                            "build AR-{} static-KV prefill session",
                            config.prefill_chunk
                        )
                    })?,
            )
        } else {
            None
        };

        let input_ids = resolve_required_port(&decode_session, &config.input_ids_port)?;
        let position_ids = match config.position_ids_port.as_deref() {
            Some(name) if has_input(&decode_session, name) => {
                Some(resolve_required_port(&decode_session, name)?)
            }
            _ => None,
        };
        let attention_mask = match config.attention_mask_port.as_deref() {
            Some(name) if has_input(&decode_session, name) => {
                let info = decode_session
                    .inputs()
                    .iter()
                    .find(|i| i.name == name)
                    .expect("checked by has_input");
                let rank = info.shape.len();
                anyhow::ensure!(
                    rank == 3 || rank == 4,
                    "attention mask port '{name}' must have rank 3 [1, seq, kv] or rank 4 [1, 1, seq, kv], got rank {rank}"
                );
                Some(MaskPortMeta {
                    name: name.to_owned(),
                    dtype: info.dtype,
                    rank,
                })
            }
            _ => None,
        };

        let logits_output_idx = decode_session
            .outputs()
            .iter()
            .position(|o| o.name == config.logits_port)
            .with_context(|| {
                format!(
                    "static-KV graph is missing logits output port '{}'",
                    config.logits_port
                )
            })?;
        let logits_dtype = decode_session.outputs()[logits_output_idx].dtype;
        anyhow::ensure!(
            matches!(logits_dtype, DataType::Float32 | DataType::Float16),
            "static-KV logits port '{}' has unsupported dtype {logits_dtype:?}; expected Float32 or Float16",
            config.logits_port
        );
        if let Some(ref prefill) = prefill_session {
            anyhow::ensure!(
                prefill
                    .outputs()
                    .get(logits_output_idx)
                    .is_some_and(|o| o.name == config.logits_port && o.dtype == logits_dtype),
                "prefill session logits output ordering or dtype mismatch for '{}'",
                config.logits_port
            );
        }

        let kv_pairs = if config.kv_pairs.is_empty() {
            discover_kv_pairs(&decode_session)
        } else {
            config.kv_pairs.clone()
        };
        let mut seen_present_indices = std::collections::HashSet::new();
        seen_present_indices.insert(logits_output_idx);
        let mut kv_slots = Vec::with_capacity(kv_pairs.len());
        for (past_port, present_port) in kv_pairs {
            let past_info = decode_session
                .inputs()
                .iter()
                .find(|i| i.name == past_port)
                .with_context(|| {
                    format!("static-KV graph is missing past KV input '{past_port}'")
                })?;
            let present_output_idx = decode_session
                .outputs()
                .iter()
                .position(|o| o.name == present_port)
                .with_context(|| {
                    format!("static-KV graph is missing present KV output '{present_port}'")
                })?;
            anyhow::ensure!(
                seen_present_indices.insert(present_output_idx),
                "static-KV output port '{present_port}' (index {present_output_idx}) is mapped more than once or aliases logits"
            );
            if let Some(ref prefill) = prefill_session {
                anyhow::ensure!(
                    prefill
                        .outputs()
                        .get(present_output_idx)
                        .is_some_and(|o| o.name == present_port),
                    "prefill session output ordering mismatch for '{present_port}'"
                );
            }
            let shape = static_shape_of(&past_info.shape, &past_port)?;
            kv_slots.push(ResolvedKvSlot {
                past_port,
                present_output_idx,
                dtype: past_info.dtype,
                shape,
            });
        }

        let kv_state = allocate_zero_kv(&kv_slots)?;
        Ok(Self {
            prefill_session,
            decode_session,
            prefill_chunk: config.prefill_chunk,
            max_kv_len: config.max_kv_len,
            masked_attention_value: config.masked_attention_value,
            input_ids,
            position_ids,
            attention_mask,
            logits_output_idx,
            kv_slots,
            kv_state,
            current_len: 0,
            stats: StaticKvDualStats::default(),
        })
    }

    pub fn prefill_chunk_size(&self) -> usize {
        self.prefill_chunk
    }

    pub fn max_kv_len(&self) -> usize {
        self.max_kv_len
    }

    pub fn current_len(&self) -> usize {
        self.current_len
    }

    pub fn stats(&self) -> StaticKvDualStats {
        self.stats
    }

    /// Zero all persistent KV state tensors and reset the sequence cursor to 0.
    pub fn reset(&mut self) -> anyhow::Result<()> {
        self.kv_state = allocate_zero_kv(&self.kv_slots)?;
        self.current_len = 0;
        Ok(())
    }

    /// Prefill `tokens` using `AR-N` for full chunks and `AR-1` for any `< N`
    /// remainder tail (zero KV padding pollution). Returns the final token's
    /// `[vocab]` logits as `f32`.
    pub fn prefill(&mut self, tokens: &[i64]) -> anyhow::Result<Vec<f32>> {
        anyhow::ensure!(
            !tokens.is_empty(),
            "StaticKvDualGraphDecoder::prefill requires at least 1 token"
        );
        anyhow::ensure!(
            self.current_len + tokens.len() <= self.max_kv_len,
            "prefill of {} tokens at cursor {} exceeds static max_kv_len ({}); reset or increase max_kv_len",
            tokens.len(),
            self.current_len,
            self.max_kv_len
        );

        let mut last_logits = Vec::new();
        let mut offset = 0usize;

        if self.prefill_session.is_some() && self.prefill_chunk > 1 {
            while offset + self.prefill_chunk <= tokens.len() {
                let chunk = &tokens[offset..offset + self.prefill_chunk];
                last_logits = self.run_step(true, chunk)?;
                self.stats.prefill_chunk_runs += 1;
                offset += self.prefill_chunk;
            }
        }

        while offset < tokens.len() {
            last_logits = self.run_step(false, &tokens[offset..offset + 1])?;
            self.stats.decode_step_runs += 1;
            offset += 1;
        }

        Ok(last_logits)
    }

    /// Run a single `AR-1` autoregressive decode step and return `[vocab]`
    /// logits as `f32`.
    pub fn decode_step(&mut self, token: i64) -> anyhow::Result<Vec<f32>> {
        anyhow::ensure!(
            self.current_len < self.max_kv_len,
            "decode_step at cursor {} reached static max_kv_len ({}); reset or increase max_kv_len",
            self.current_len,
            self.max_kv_len
        );
        let logits = self.run_step(false, &[token])?;
        self.stats.decode_step_runs += 1;
        Ok(logits)
    }

    fn run_step(&mut self, use_prefill: bool, tokens: &[i64]) -> anyhow::Result<Vec<f32>> {
        let seq_len = tokens.len();
        let start_pos = self.current_len;

        let ids_tensor = make_int_tensor(self.input_ids.dtype, &[1, seq_len], tokens)?;
        let pos_tensor = if let Some(ref pos_meta) = self.position_ids {
            let positions: Vec<i64> = (0..seq_len).map(|i| (start_pos + i) as i64).collect();
            Some((
                pos_meta.name.as_str(),
                make_int_tensor(pos_meta.dtype, &[1, seq_len], &positions)?,
            ))
        } else {
            None
        };
        let mask_tensor = if let Some(ref mask_meta) = self.attention_mask {
            Some((
                mask_meta.name.as_str(),
                make_causal_mask_tensor(
                    mask_meta,
                    start_pos,
                    seq_len,
                    self.max_kv_len,
                    self.masked_attention_value,
                )?,
            ))
        } else {
            None
        };

        let mut feeds: Vec<(&str, &Tensor)> = Vec::with_capacity(3 + self.kv_slots.len());
        feeds.push((self.input_ids.name.as_str(), &ids_tensor));
        if let Some((name, ref tensor)) = pos_tensor {
            feeds.push((name, tensor));
        }
        if let Some((name, ref tensor)) = mask_tensor {
            feeds.push((name, tensor));
        }
        for (slot, state) in self.kv_slots.iter().zip(self.kv_state.iter()) {
            feeds.push((slot.past_port.as_str(), state));
        }

        let session = if use_prefill {
            self.prefill_session
                .as_mut()
                .expect("use_prefill requires prefill_session")
        } else {
            &mut self.decode_session
        };
        let outputs = session.run(&feeds).with_context(|| {
            format!(
                "static-KV {} session run failed (start_pos={start_pos}, seq_len={seq_len})",
                if use_prefill { "prefill" } else { "decode" }
            )
        })?;
        let mut slots: Vec<Option<Tensor>> = outputs.into_iter().map(Some).collect();

        // Stage all present KV tensors and validate/extract logits BEFORE
        // committing KV state or advancing `current_len`, so a failed step
        // leaves decoder state completely untouched.
        let mut next_kv = Vec::with_capacity(self.kv_slots.len());
        for slot in &self.kv_slots {
            let present = slots
                .get_mut(slot.present_output_idx)
                .and_then(Option::take)
                .with_context(|| {
                    format!(
                        "static-KV session output missing present KV at output index {}",
                        slot.present_output_idx
                    )
                })?;
            next_kv.push(present);
        }
        let logits_tensor = slots
            .get_mut(self.logits_output_idx)
            .and_then(Option::take)
            .with_context(|| {
                format!(
                    "static-KV session output missing logits at output index {}",
                    self.logits_output_idx
                )
            })?;
        let logits = extract_last_token_logits_f32(&logits_tensor, seq_len)?;

        self.kv_state = next_kv;
        self.current_len += seq_len;
        Ok(logits)
    }
}

fn build_specialized_session(
    prepared: &onnx_runtime_session::PreparedSessionModel,
    provider: Arc<dyn ExecutionProvider>,
    config: &StaticKvDualGraphConfig,
    seq_len: usize,
) -> anyhow::Result<InferenceSession> {
    let find_input_rank = |name: &str| -> Option<usize> {
        let graph = prepared.graph();
        graph.inputs().iter().copied().find_map(|vid| {
            let val = graph.value(vid);
            (val.name.as_deref() == Some(name)).then(|| val.shape().len())
        })
    };
    let mut builder = SessionBuilder::new()
        .prepared_model(prepared.clone())
        .execution_provider(provider)
        .dimension_override(&config.input_ids_port, 1, seq_len);
    if let Some(ref pos) = config.position_ids_port
        && find_input_rank(pos).is_some()
    {
        builder = builder.dimension_override(pos, 1, seq_len);
    }
    if let Some(ref mask) = config.attention_mask_port
        && let Some(rank) = find_input_rank(mask)
    {
        if rank == 4 {
            builder = builder
                .dimension_override(mask, 2, seq_len)
                .dimension_override(mask, 3, config.max_kv_len);
        } else if rank == 3 {
            builder = builder
                .dimension_override(mask, 1, seq_len)
                .dimension_override(mask, 2, config.max_kv_len);
        }
    }
    if let Some(ref cache_dir) = config.ep_context_cache_dir {
        builder = builder.ep_context_cache_dir(cache_dir);
    }
    Ok(builder.build()?)
}

fn has_input(session: &InferenceSession, name: &str) -> bool {
    session.inputs().iter().any(|i| i.name == name)
}

fn resolve_required_port(session: &InferenceSession, name: &str) -> anyhow::Result<PortDtypeMeta> {
    let info = session
        .inputs()
        .iter()
        .find(|i| i.name == name)
        .with_context(|| format!("static-KV graph is missing required input port '{name}'"))?;
    Ok(PortDtypeMeta {
        name: info.name.clone(),
        dtype: info.dtype,
    })
}

fn discover_kv_pairs(session: &InferenceSession) -> Vec<(String, String)> {
    let output_names: std::collections::HashSet<&str> =
        session.outputs().iter().map(|o| o.name.as_str()).collect();
    let mut pairs = Vec::new();
    for inp in session.inputs() {
        let candidate = if let Some(rest) = inp.name.strip_prefix("past_key_values.") {
            format!("present.{rest}")
        } else if let Some(rest) = inp.name.strip_prefix("past_") {
            format!("present_{rest}")
        } else {
            continue;
        };
        if output_names.contains(candidate.as_str()) {
            pairs.push((inp.name.clone(), candidate));
        }
    }
    pairs
}

fn static_shape_of(dims: &[Dim], port: &str) -> anyhow::Result<Vec<usize>> {
    dims.iter()
        .map(|d| match d {
            Dim::Static(n) => Ok(*n),
            Dim::Symbolic(_) => bail!(
                "static-KV port '{port}' still has a symbolic dimension after specialization; supply static KV shapes or dimension overrides"
            ),
        })
        .collect()
}

fn allocate_zero_kv(slots: &[ResolvedKvSlot]) -> anyhow::Result<Vec<Tensor>> {
    slots
        .iter()
        .map(|slot| {
            let elems: usize = slot.shape.iter().product();
            let bytes = slot
                .dtype
                .checked_storage_bytes(elems)
                .with_context(|| format!("KV slot '{}' byte size overflow", slot.past_port))?;
            let zeros = vec![0u8; bytes];
            Ok(Tensor::from_raw(slot.dtype, slot.shape.clone(), &zeros)?)
        })
        .collect()
}

fn make_int_tensor(dtype: DataType, shape: &[usize], values: &[i64]) -> anyhow::Result<Tensor> {
    match dtype {
        DataType::Int64 => Ok(Tensor::from_i64(shape, values)?),
        DataType::Int32 => {
            let mut bytes = Vec::with_capacity(values.len() * 4);
            for &v in values {
                let v32 = i32::try_from(v).with_context(|| format!("int32 overflow for {v}"))?;
                bytes.extend_from_slice(&v32.to_le_bytes());
            }
            Ok(Tensor::from_raw(DataType::Int32, shape.to_vec(), &bytes)?)
        }
        other => bail!(
            "unsupported integer input dtype {other:?} for static-KV token/position port; expected Int64 or Int32"
        ),
    }
}

fn make_causal_mask_tensor(
    meta: &MaskPortMeta,
    start_pos: usize,
    seq_len: usize,
    max_kv_len: usize,
    masked_value: f32,
) -> anyhow::Result<Tensor> {
    let shape = if meta.rank == 4 {
        vec![1, 1, seq_len, max_kv_len]
    } else {
        vec![1, seq_len, max_kv_len]
    };
    let mut vals = vec![masked_value; seq_len * max_kv_len];
    for row in 0..seq_len {
        let valid_end = (start_pos + row + 1).min(max_kv_len);
        for col in 0..valid_end {
            vals[row * max_kv_len + col] = 0.0;
        }
    }
    match meta.dtype {
        DataType::Float32 => Ok(Tensor::from_f32(&shape, &vals)?),
        DataType::Float16 => {
            let mut bytes = Vec::with_capacity(vals.len() * 2);
            for v in vals {
                bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
            }
            Ok(Tensor::from_raw(DataType::Float16, shape, &bytes)?)
        }
        other => bail!(
            "unsupported attention mask dtype {other:?} on '{}'; expected Float32 or Float16",
            meta.name
        ),
    }
}

fn extract_last_token_logits_f32(tensor: &Tensor, seq_len: usize) -> anyhow::Result<Vec<f32>> {
    anyhow::ensure!(
        tensor.shape.len() == 3 && tensor.shape[0] == 1 && tensor.shape[1] == seq_len,
        "expected logits shape [1, {seq_len}, vocab], got {:?}",
        tensor.shape
    );
    let vocab = tensor.shape[2];
    let row_offset = (seq_len - 1) * vocab;
    let raw = tensor.as_bytes();
    match tensor.dtype {
        DataType::Float32 => {
            let start = row_offset * 4;
            let mut out = Vec::with_capacity(vocab);
            for chunk in raw[start..start + vocab * 4].chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok(out)
        }
        DataType::Float16 => {
            let start = row_offset * 2;
            let mut out = Vec::with_capacity(vocab);
            for chunk in raw[start..start + vocab * 2].chunks_exact(2) {
                out.push(f16::from_le_bytes([chunk[0], chunk[1]]).to_f32());
            }
            Ok(out)
        }
        other => bail!("unsupported logits dtype {other:?}; expected Float32 or Float16"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_runtime_ir::{Attribute, Node, NodeId, SymbolId, TensorData, WeightRef, static_shape};

    fn with_attr(mut node: Node, key: &str, value: Attribute) -> Node {
        node.attributes.insert(key.to_owned(), value);
        node
    }

    /// Build a real causal static-KV attention graph with symbolic `seq_len`:
    ///   input_ids:      [1, S]      (Int64)
    ///   position_ids:   [1, S]      (Int64)
    ///   attention_mask: [1, 1, S, K] (Float32)
    ///   past_key_0:     [1, 1, K, D] (Float32)
    ///   past_value_0:   [1, 1, K, D] (Float32)
    ///   -> logits:      [1, S, V]    (Float32)
    ///   -> present_key_0, present_value_0: [1, 1, K, D]
    ///
    /// Updates the static KV cache at `position_ids` via standard ONNX
    /// `ScatterElements(axis=2)`, computes causal scaled dot-product attention
    /// over all `K` slots using `attention_mask`, and projects to vocab `V`.
    fn build_static_kv_attention_graph(max_kv: usize, dim: usize, vocab: usize) -> Graph {
        let mut g = Graph::new();
        g.set_opset_import("", 21);
        let sym_s = SymbolId(1);
        let s_dim = Dim::Symbolic(sym_s);
        let mut next_nid = 0u32;
        let mut nid = || {
            let id = NodeId(next_nid);
            next_nid += 1;
            id
        };

        let input_ids =
            g.create_named_value("input_ids", DataType::Int64, vec![Dim::Static(1), s_dim]);
        let position_ids =
            g.create_named_value("position_ids", DataType::Int64, vec![Dim::Static(1), s_dim]);
        let attention_mask = g.create_named_value(
            "attention_mask",
            DataType::Float32,
            vec![Dim::Static(1), Dim::Static(1), s_dim, Dim::Static(max_kv)],
        );
        let past_k = g.create_named_value(
            "past_key_0",
            DataType::Float32,
            static_shape([1, 1, max_kv, dim]),
        );
        let past_v = g.create_named_value(
            "past_value_0",
            DataType::Float32,
            static_shape([1, 1, max_kv, dim]),
        );
        for v in [input_ids, position_ids, attention_mask, past_k, past_v] {
            g.add_input(v);
        }

        let add_f32_init = |g: &mut Graph, name: &str, dims: Vec<usize>, vals: Vec<f32>| {
            let bytes: Vec<u8> = vals.iter().flat_map(|f| f.to_le_bytes()).collect();
            let v = g.create_named_value(name, DataType::Float32, static_shape(dims.clone()));
            g.set_initializer(
                v,
                WeightRef::Inline(Arc::new(TensorData::from_raw(
                    DataType::Float32,
                    dims,
                    bytes,
                ))),
            );
            v
        };
        let add_i64_init = |g: &mut Graph, name: &str, dims: Vec<usize>, vals: Vec<i64>| {
            let bytes: Vec<u8> = vals.iter().flat_map(|x| x.to_le_bytes()).collect();
            let v = g.create_named_value(name, DataType::Int64, static_shape(dims.clone()));
            g.set_initializer(
                v,
                WeightRef::Inline(Arc::new(TensorData::from_raw(DataType::Int64, dims, bytes))),
            );
            v
        };

        // Deterministic non-trivial weights.
        let emb_vals: Vec<f32> = (0..vocab * dim)
            .map(|i| (((i * 7 + 3) % 19) as f32 - 9.0) * 0.1)
            .collect();
        let w_emb = add_f32_init(&mut g, "w_emb", vec![vocab, dim], emb_vals);
        let wq = add_f32_init(
            &mut g,
            "wq",
            vec![dim, dim],
            (0..dim * dim)
                .map(|i| (((i * 5 + 1) % 11) as f32 - 5.0) * 0.15)
                .collect(),
        );
        let wk = add_f32_init(
            &mut g,
            "wk",
            vec![dim, dim],
            (0..dim * dim)
                .map(|i| (((i * 3 + 2) % 13) as f32 - 6.0) * 0.12)
                .collect(),
        );
        let wv = add_f32_init(
            &mut g,
            "wv",
            vec![dim, dim],
            (0..dim * dim)
                .map(|i| (((i * 9 + 4) % 17) as f32 - 8.0) * 0.1)
                .collect(),
        );
        let w_lm = add_f32_init(
            &mut g,
            "w_lm",
            vec![dim, vocab],
            (0..dim * vocab)
                .map(|i| (((i * 11 + 5) % 15) as f32 - 7.0) * 0.14)
                .collect(),
        );

        // x = Gather(w_emb, input_ids, axis=0) -> [1, S, D]
        let x = g.create_named_value(
            "x",
            DataType::Float32,
            vec![Dim::Static(1), s_dim, Dim::Static(dim)],
        );
        g.insert_node(with_attr(
            Node::new(nid(), "Gather", vec![Some(w_emb), Some(input_ids)], vec![x]),
            "axis",
            Attribute::Int(0),
        ));

        // Q, K, V: [1, S, D] -> Unsqueeze(axis=1) -> [1, 1, S, D]
        let unsq_axis1 = add_i64_init(&mut g, "unsq_axis1", vec![1], vec![1]);
        let mut proj = |name: &str, w| {
            let p3 = g.create_named_value(
                format!("{name}_3d"),
                DataType::Float32,
                vec![Dim::Static(1), s_dim, Dim::Static(dim)],
            );
            g.insert_node(Node::new(nid(), "MatMul", vec![Some(x), Some(w)], vec![p3]));
            let p4 = g.create_named_value(
                format!("{name}_4d"),
                DataType::Float32,
                vec![Dim::Static(1), Dim::Static(1), s_dim, Dim::Static(dim)],
            );
            g.insert_node(Node::new(
                nid(),
                "Unsqueeze",
                vec![Some(p3), Some(unsq_axis1)],
                vec![p4],
            ));
            p4
        };
        let q4 = proj("q", wq);
        let k4 = proj("k", wk);
        let v4 = proj("v", wv);

        // Build ScatterElements indices [1, 1, S, D] from position_ids [1, S].
        let pos_axes = add_i64_init(&mut g, "pos_axes", vec![2], vec![1, 3]);
        let pos_4d = g.create_named_value(
            "pos_4d",
            DataType::Int64,
            vec![Dim::Static(1), Dim::Static(1), s_dim, Dim::Static(1)],
        );
        g.insert_node(Node::new(
            nid(),
            "Unsqueeze",
            vec![Some(position_ids), Some(pos_axes)],
            vec![pos_4d],
        ));
        let tile_repeats = add_i64_init(&mut g, "tile_repeats", vec![4], vec![1, 1, 1, dim as i64]);
        let scatter_idx = g.create_named_value(
            "scatter_idx",
            DataType::Int64,
            vec![Dim::Static(1), Dim::Static(1), s_dim, Dim::Static(dim)],
        );
        g.insert_node(Node::new(
            nid(),
            "Tile",
            vec![Some(pos_4d), Some(tile_repeats)],
            vec![scatter_idx],
        ));

        let present_k = g.create_named_value(
            "present_key_0",
            DataType::Float32,
            static_shape([1, 1, max_kv, dim]),
        );
        g.insert_node(with_attr(
            Node::new(
                nid(),
                "ScatterElements",
                vec![Some(past_k), Some(scatter_idx), Some(k4)],
                vec![present_k],
            ),
            "axis",
            Attribute::Int(2),
        ));
        let present_v = g.create_named_value(
            "present_value_0",
            DataType::Float32,
            static_shape([1, 1, max_kv, dim]),
        );
        g.insert_node(with_attr(
            Node::new(
                nid(),
                "ScatterElements",
                vec![Some(past_v), Some(scatter_idx), Some(v4)],
                vec![present_v],
            ),
            "axis",
            Attribute::Int(2),
        ));

        // Causal attention: Softmax(Q @ K^T + mask, axis=-1) @ V
        let kt = g.create_named_value("kt", DataType::Float32, static_shape([1, 1, dim, max_kv]));
        g.insert_node(with_attr(
            Node::new(nid(), "Transpose", vec![Some(present_k)], vec![kt]),
            "perm",
            Attribute::Ints(vec![0, 1, 3, 2]),
        ));
        let scores = g.create_named_value(
            "scores",
            DataType::Float32,
            vec![Dim::Static(1), Dim::Static(1), s_dim, Dim::Static(max_kv)],
        );
        g.insert_node(Node::new(
            nid(),
            "MatMul",
            vec![Some(q4), Some(kt)],
            vec![scores],
        ));
        let masked = g.create_named_value(
            "masked_scores",
            DataType::Float32,
            vec![Dim::Static(1), Dim::Static(1), s_dim, Dim::Static(max_kv)],
        );
        g.insert_node(Node::new(
            nid(),
            "Add",
            vec![Some(scores), Some(attention_mask)],
            vec![masked],
        ));
        let probs = g.create_named_value(
            "probs",
            DataType::Float32,
            vec![Dim::Static(1), Dim::Static(1), s_dim, Dim::Static(max_kv)],
        );
        g.insert_node(with_attr(
            Node::new(nid(), "Softmax", vec![Some(masked)], vec![probs]),
            "axis",
            Attribute::Int(-1),
        ));
        let ctx4 = g.create_named_value(
            "ctx4",
            DataType::Float32,
            vec![Dim::Static(1), Dim::Static(1), s_dim, Dim::Static(dim)],
        );
        g.insert_node(Node::new(
            nid(),
            "MatMul",
            vec![Some(probs), Some(present_v)],
            vec![ctx4],
        ));
        let ctx3 = g.create_named_value(
            "ctx3",
            DataType::Float32,
            vec![Dim::Static(1), s_dim, Dim::Static(dim)],
        );
        g.insert_node(Node::new(
            nid(),
            "Squeeze",
            vec![Some(ctx4), Some(unsq_axis1)],
            vec![ctx3],
        ));
        let logits = g.create_named_value(
            "logits",
            DataType::Float32,
            vec![Dim::Static(1), s_dim, Dim::Static(vocab)],
        );
        g.insert_node(Node::new(
            nid(),
            "MatMul",
            vec![Some(ctx3), Some(w_lm)],
            vec![logits],
        ));

        g.add_output(logits);
        g.add_output(present_k);
        g.add_output(present_v);
        g
    }

    fn assert_close(a: &[f32], b: &[f32], tol: f32) {
        assert_eq!(a.len(), b.len());
        for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert!(
                (x - y).abs() <= tol,
                "logit mismatch at index {i}: dual={x} vs ref={y} (diff={})",
                (x - y).abs()
            );
        }
    }

    #[test]
    fn dual_graph_prefill_and_decode_match_pure_ar1_across_chunk_and_tail_lengths() {
        let max_kv = 16;
        let dim = 4;
        let vocab = 12;
        let graph = build_static_kv_attention_graph(max_kv, dim, vocab);
        let weights = Arc::new(WeightStore::new());
        let cpu: Arc<dyn ExecutionProvider> =
            Arc::new(onnx_runtime_ep_cpu::CpuExecutionProvider::new().unwrap());

        let mut dual = StaticKvDualGraphDecoder::build(
            StaticKvModelSource::BoundGraph {
                graph: &graph,
                weights: Arc::clone(&weights),
            },
            Arc::clone(&cpu),
            StaticKvDualGraphConfig::new(4, max_kv),
        )
        .unwrap();

        let mut ref_ar1 = StaticKvDualGraphDecoder::build(
            StaticKvModelSource::BoundGraph {
                graph: &graph,
                weights,
            },
            cpu,
            StaticKvDualGraphConfig::new(1, max_kv),
        )
        .unwrap();

        // Cover < N (3), == N (4), == 2*N (8), and 2*N + remainder (11).
        for prompt in [
            vec![1i64, 5, 2],
            vec![3i64, 0, 7, 4],
            vec![2i64, 9, 1, 6, 4, 8, 3, 0],
            vec![5i64, 2, 11, 0, 4, 7, 1, 8, 3, 9, 6],
        ] {
            dual.reset().unwrap();
            ref_ar1.reset().unwrap();
            let before = dual.stats();

            let dual_logits = dual.prefill(&prompt).unwrap();
            let ref_logits = ref_ar1.prefill(&prompt).unwrap();
            assert_close(&dual_logits, &ref_logits, 1e-5);
            assert_eq!(dual.current_len(), prompt.len());

            let expected_chunks = (prompt.len() / 4) as u64;
            let expected_tail = (prompt.len() % 4) as u64;
            assert_eq!(
                dual.stats().prefill_chunk_runs - before.prefill_chunk_runs,
                expected_chunks
            );
            assert_eq!(
                dual.stats().decode_step_runs - before.decode_step_runs,
                expected_tail
            );

            // Follow with 3 autoregressive decode steps and verify exact parity.
            let mut next_tok = 4i64;
            for _ in 0..3 {
                let d = dual.decode_step(next_tok).unwrap();
                let r = ref_ar1.decode_step(next_tok).unwrap();
                assert_close(&d, &r, 1e-5);
                next_tok = (next_tok + 3) % vocab as i64;
            }
        }

        // Capacity overflow produces an actionable error.
        dual.reset().unwrap();
        let err = dual.prefill(&vec![0i64; max_kv + 1]).unwrap_err();
        assert!(err.to_string().contains("max_kv_len"));
    }
}
