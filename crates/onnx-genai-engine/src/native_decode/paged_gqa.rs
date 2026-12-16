//! Runtime-managed (paged) GroupQueryAttention decode — **Tier B**.
//!
//! The CPU `GroupQueryAttention` kernel's copy path allocates a fresh, fully
//! populated `present_k`/`present_v` (`[B, N_kv, total, D]`) every decode step,
//! copies the whole past prefix into it, and round-trips it back out as graph
//! outputs — O(S) traffic per step that compounds to O(S²) over a generation
//! (see `docs/memory/GQA_KV_MATERIALIZATION_DESIGN.md` §3). Tier A removed the
//! redundant per-element copies but kept the fresh-present allocation and the
//! output round-trip, which are "part of the SSA contract". Tier B eliminates
//! them by making the runtime own a **persistent, append-only KV buffer** the
//! attention reads directly.
//!
//! This module implements that append-only buffer on top of the existing paged
//! KV abstraction ([`onnx_genai_kv::PagedKvCache`]) rather than duplicating it:
//!
//! * **Append is O(1).** Each decode step writes only the current token's `D`
//!   f32 per KV head into the persistent pages
//!   ([`PagedKvCache::append_token_kv`]). A new page is allocated only when the
//!   previous one fills (once per `page_size` tokens), so the steady decode
//!   step performs **zero** fresh present allocations — proven by
//!   [`GQA_PRESENT_ALLOCATIONS`].
//! * **Attention reads pages in place.** For each query row the SDPA core reads
//!   each attended token's K/V row straight from its owning page
//!   ([`PagedKvCache::head_token_row`]) via
//!   [`sdpa_decode_row_accessor`], with **no** per-step concat into a fresh
//!   present buffer and **no** output copy. Because that accessor runs the exact
//!   same `dot`/`scale`/`softcap`/f64-softmax/`axpy` sequence as the contiguous
//!   [`onnx_runtime_ep_cpu::kernels::sdpa::sdpa_decode_row`], the output is
//!   **bit-for-bit identical** to the Tier A fresh-present path for identical
//!   inputs.
//!
//! Separately, the Native CPU binder lowers explicitly declared independent
//! sliding-attention layers with batch-one FP32 geometry to an internal graph
//! operator. That binder retains a bounded, contiguous Host suffix rather than
//! a dense absolute-length present tensor. The saved cursor and row count
//! identify its absolute positions; pinned sinks and CUDA are not admitted.

use anyhow::{Context, Result};
use onnx_genai_kv::{KvCacheOps, KvKind, LayerKv, PagedKvCache, SequenceId};
use onnx_runtime_ep_cpu::kernels::sdpa::{SoftmaxExp, sdpa_decode_row, sdpa_decode_row_accessor};
use onnx_runtime_ir::{Graph, NodeId, ValueId};
use std::sync::atomic::{AtomicU64, Ordering};

pub(super) struct CompactGqaBinding {
    pub past: [String; 2],
    pub positions: String,
    pub query: String,
    pub max_rows: usize,
}

impl CompactGqaBinding {
    pub fn resolve(graph: &Graph) -> Result<Vec<Self>> {
        let mut ports = std::collections::HashSet::new();
        graph.nodes().values().filter(|node| {
            node.domain() == "nxrt.internal" && node.op_type == "CompactGroupQueryAttention"
        }).map(|node| {
        let port = |index: usize| {
            node.inputs()
                .get(index)
                .copied()
                .flatten()
                .filter(|value| graph.inputs().contains(value))
                .and_then(|value| graph.value(value).name.clone())
                .with_context(|| {
                    format!("compact GQA input slot {index} must be a named Host graph port")
                })
        };
        let window = node
            .attr("local_window_size")
            .and_then(|attr| attr.as_int())
            .and_then(|window| usize::try_from(window).ok())
            .filter(|window| *window > 0)
            .context("compact GQA requires a positive local_window_size")?;
        let binding = Self {
            past: [port(3)?, port(4)?],
            positions: port(5)?,
            query: port(6)?,
            max_rows: window - 1,
        };
        for port in binding.past.iter().chain([&binding.positions, &binding.query]) {
            anyhow::ensure!(
                ports.insert(port.clone()),
                "compact Native CPU GQA port '{port}' is shared across private bindings; keep state and positions exclusive"
            );
        }
        Ok(binding)
        }).collect()
    }

    /// Compact every declared sliding group or leave the source unchanged.
    /// Explicit full-attention groups retain their original graph and dense state.
    pub(super) fn lower_admitted_compact_gqa(
        source: &Graph,
        abi: &onnx_genai_metadata::DecoderAbi,
    ) -> Result<Option<Graph>> {
        use onnx_genai_metadata::{
            KvOwnership, SequenceInputKind, StateAliasing, StateKind, StateUpdate,
        };
        let (Some(past_names), Some(present_names)) = (&abi.kv_inputs, &abi.kv_outputs) else {
            return Ok(None);
        };
        let sequence_input = match abi.sequence_source.unwrap_or(SequenceInputKind::TokenIds) {
            SequenceInputKind::TokenIds => abi.token_input.as_deref(),
            SequenceInputKind::InputsEmbeds => abi.inputs_embeds_input.as_deref(),
        };
        let Some(forward_rows) = source.inputs().iter().find_map(|&input| {
            let input = source.value(input);
            (sequence_input.is_some() && input.name.as_deref() == sequence_input)
                .then(|| input.shape().get(1).copied())
                .flatten()
        }) else {
            return Ok(None);
        };
        let pairs: std::collections::HashMap<_, _> = present_names
            .iter()
            .cloned()
            .zip(past_names.iter().cloned())
            .collect();
        let mut group_ports = std::collections::HashSet::new();
        if abi.kv_ownership != Some(KvOwnership::Owned)
            || abi.state_groups.is_empty()
            || past_names.len() != present_names.len()
            || past_names
                .iter()
                .collect::<std::collections::HashSet<_>>()
                .len()
                != past_names.len()
            || pairs.len() != present_names.len()
            || !abi.state_groups.iter().all(|group| {
                matches!(
                    group.kind,
                    StateKind::SlidingAttention | StateKind::FullAttention
                ) && group.aliasing == StateAliasing::Forbidden
                    && group.update == Some(StateUpdate::Append)
                    && group.sequence_axis == Some(2)
                    && group.ports.len() == 2
                    && group.ports.iter().all(|port| {
                        pairs.get(&port.output) == Some(&port.input)
                            && group_ports.insert(port.output.as_str())
                    })
            })
            || group_ports.len() != pairs.len()
        {
            return Ok(None);
        }
        let sliding = abi
            .state_groups
            .iter()
            .filter(|group| group.kind == StateKind::SlidingAttention);
        let sliding_count = sliding.clone().count();
        let sliding_outputs: std::collections::HashSet<_> = sliding
            .flat_map(|group| group.ports.iter().map(|port| port.output.as_str()))
            .collect();
        let nodes = source
            .nodes()
            .values()
            .filter(|node| {
                node.domain() == "com.microsoft" && node.op_type == "GroupQueryAttention"
            })
            .filter(|node| {
                node.outputs().iter().flatten().any(|&id| {
                    source
                        .value(id)
                        .name
                        .as_deref()
                        .is_some_and(|name| sliding_outputs.contains(name))
                })
            })
            .collect::<Vec<_>>();
        if sliding_count == 0 || nodes.len() != sliding_count {
            return Ok(None);
        }
        let mut graph = source.clone();
        for (index, node) in nodes.into_iter().enumerate() {
            if !Self::lower_layer(&mut graph, node, abi, &pairs, index, forward_rows)? {
                return Ok(None);
            }
        }
        graph.validate().map_err(|errors| anyhow::anyhow!(
            "internal compact GQA graph failed validation after binding layered state ports: {errors:?}"
        ))?;
        Ok(Some(graph))
    }

    fn lower_layer(
        graph: &mut Graph,
        node: &onnx_runtime_ir::Node,
        abi: &onnx_genai_metadata::DecoderAbi,
        pairs: &std::collections::HashMap<String, String>,
        index: usize,
        forward_rows: onnx_runtime_ir::Dim,
    ) -> Result<bool> {
        use onnx_runtime_ir::{DataType, Dim};
        if node.has_runtime_artifact()
            || !node.overload.is_empty()
            || node.inputs().iter().skip(7).any(Option::is_some)
            || node.outputs().iter().skip(3).any(Option::is_some)
            || node
                .attr("local_window_size")
                .and_then(|attr| attr.as_int())
                .unwrap_or(0)
                <= 0
            || node.attributes.keys().any(|name| {
                !matches!(
                    name.as_str(),
                    "num_heads" | "kv_num_heads" | "local_window_size" | "scale" | "softcap"
                )
            })
        {
            return Ok(false);
        }
        let [Some(q), Some(k), Some(v), Some(pk), Some(pv), ..] = node.inputs() else {
            return Ok(false);
        };
        let [Some(_), Some(ck), Some(cv), ..] = node.outputs() else {
            return Ok(false);
        };
        if !abi.state_groups.iter().any(|group| {
            group.kind == onnx_genai_metadata::StateKind::SlidingAttention
                && [*ck, *cv].iter().all(|output| {
                    graph
                        .value(*output)
                        .name
                        .as_ref()
                        .is_some_and(|name| group.ports.iter().any(|port| &port.output == name))
                })
        }) {
            return Ok(false);
        }
        let heads = |name| {
            node.attr(name)
                .and_then(|attr| attr.as_int())
                .and_then(|count| usize::try_from(count).ok())
                .filter(|count| *count > 0)
        };
        let (Some(q_heads), Some(kv_heads)) = (heads("num_heads"), heads("kv_num_heads")) else {
            return Ok(false);
        };
        let [_, query_rows, Dim::Static(q_hidden)] = graph.value(*q).shape() else {
            return Ok(false);
        };
        if *q_hidden == 0
            || *query_rows == Dim::Static(0)
            || *query_rows != forward_rows
            || !q_hidden.is_multiple_of(q_heads)
            || !q_heads.is_multiple_of(kv_heads)
        {
            return Ok(false);
        }
        let width = q_hidden / q_heads;
        if [k, v]
            .iter()
            .any(|&&id| graph.value(id).shape().get(2) != Some(&Dim::Static(width * kv_heads)))
            || [pk, pv].iter().any(|&&id| {
                let shape = &graph.value(id).shape();
                shape.get(1) != Some(&Dim::Static(kv_heads))
                    || shape.get(3) != Some(&Dim::Static(width))
            })
        {
            return Ok(false);
        }
        if [q, k, v].iter().any(|&&id| {
            let value = graph.value(id);
            value.dtype() != DataType::Float32
                || !matches!(value.shape(), [Dim::Static(1), rows, Dim::Static(n)] if rows == query_rows && *n > 0)
        }) || [pk, pv].iter().any(|&&id| {
            let value = graph.value(id);
            value.tensor_dtype() != Some(DataType::Float32)
                || !matches!(
                    value.tensor_shape().map(Vec::as_slice),
                    Some([Dim::Static(1), Dim::Static(_), Dim::Symbolic(_), Dim::Static(_)])
                )
        }) {
            return Ok(false);
        }
        if let Err(reason) =
            prove_exclusive_state_ports(graph, node.id(), [*pk, *pv], [*ck, *cv], pairs)
        {
            tracing::debug!(%reason, "retaining dense Native CPU GQA state ports");
            return Ok(false);
        }
        let retained = Dim::Symbolic(graph.create_symbol(None));
        graph.value_mut(*pk).set_dim(2, retained);
        graph.value_mut(*pv).set_dim(2, retained);
        let positions = graph.create_value(DataType::Int64, vec![retained]);
        let query = graph.create_value(DataType::Int64, vec![]);
        let suffix = if index == 0 {
            String::new()
        } else {
            format!("_{index}")
        };
        for (id, name) in [
            (positions, format!("__nxrt_compact_positions{suffix}")),
            (query, format!("__nxrt_compact_query{suffix}")),
        ] {
            if graph
                .values()
                .values()
                .any(|value| value.name.as_deref() == Some(name.as_str()))
            {
                return Ok(false);
            }
            graph.value_mut(id).set_name(Some(name));
        }
        lower_exclusive_state_ports(graph, node.id(), [*pk, *pv], [*ck, *cv], [positions, query])?;
        Ok(true)
    }

    pub fn validate_cut(&self, past: &super::NativePastMap, cursor: usize) -> Result<()> {
        let expected = RetainedRows::at(cursor, 0, self.max_rows).len();
        for port in &self.past {
            anyhow::ensure!(
                past.get(port)
                    .map_or(cursor == 0, |tensor| tensor.shape.get(2) == Some(&expected)),
                "compact GQA state '{port}' is missing required rows at absolute cursor {cursor}; restore the matching retained window before forwarding"
            );
        }
        Ok(())
    }
}

#[derive(Clone, Copy)]
pub(super) struct RetainedRows {
    prefix_end: usize,
    tail_start: usize,
    end: usize,
}

impl RetainedRows {
    pub(super) fn at(end: usize, prefix: usize, tail: usize) -> Self {
        let prefix_end = prefix.min(end);
        Self {
            prefix_end,
            tail_start: end.saturating_sub(tail).max(prefix_end),
            end,
        }
    }

    pub(super) fn len(self) -> usize {
        self.prefix_end + (self.end - self.tail_start)
    }

    pub(super) fn position(self, slot: usize) -> usize {
        if slot < self.prefix_end {
            slot
        } else {
            self.tail_start + (slot - self.prefix_end)
        }
    }

    pub(super) fn slot(self, position: usize) -> Option<usize> {
        if position < self.prefix_end {
            Some(position)
        } else if (self.tail_start..self.end).contains(&position) {
            Some(self.prefix_end + (position - self.tail_start))
        } else {
            None
        }
    }
}

pub(super) fn stage_compact_host_rows(
    allocator: &onnx_runtime_session::HostTensorAllocator,
    previous: &onnx_runtime_session::Tensor,
    candidate: &onnx_runtime_session::Tensor,
    max_rows: usize,
) -> Result<onnx_runtime_session::Tensor> {
    let rows = previous.shape.get(2).copied().unwrap_or(0);
    stage_retained_host_rows(allocator, previous, candidate, rows, 0, max_rows)
}

fn stage_retained_host_rows(
    allocator: &onnx_runtime_session::HostTensorAllocator,
    previous: &onnx_runtime_session::Tensor,
    candidate: &onnx_runtime_session::Tensor,
    cursor: usize,
    prefix: usize,
    tail: usize,
) -> Result<onnx_runtime_session::Tensor> {
    use onnx_runtime_ir::DataType;
    let &[1, heads, rows, width] = previous.shape.as_slice() else {
        anyhow::bail!(
            "compact GQA retained K/V must have shape [1, heads, rows, width]; restore a matching Host checkpoint"
        );
    };
    let &[1, candidate_heads, candidate_rows, candidate_width] = candidate.shape.as_slice() else {
        anyhow::bail!(
            "compact GQA candidate K/V must have shape [1, heads, rows, width]; bind the private candidate outputs"
        );
    };
    let before = RetainedRows::at(cursor, prefix, tail);
    anyhow::ensure!(
        previous.dtype == DataType::Float32
            && candidate.dtype == DataType::Float32
            && candidate_heads == heads
            && candidate_width == width
            && candidate_rows > 0
            && rows == before.len(),
        "compact GQA retained/candidate geometry or dtype does not match; use matching f32 Host state and a bounded retained cut"
    );
    let previous = previous
        .try_as_slice_f32()
        .context("compact GQA retained K/V requires contiguous Host f32 backing")?;
    let candidate = candidate
        .try_as_slice_f32()
        .context("compact GQA candidate K/V requires contiguous Host f32 backing")?;
    let end = cursor
        .checked_add(candidate_rows)
        .context("compact GQA candidate window length overflows")?;
    let after = RetainedRows::at(end, prefix, tail);
    let next_rows = after.len();
    Ok(allocator.fill(
        DataType::Float32,
        vec![1, heads, next_rows, width],
        |bytes| {
            for (index, word) in bytes.chunks_exact_mut(4).enumerate() {
                let head = index / (next_rows * width);
                let position = after.position(index / width % next_rows);
                let dim = index % width;
                let value = if position >= cursor {
                    candidate[(head * candidate_rows + position - cursor) * width + dim]
                } else {
                    let row = before.slot(position).context("compact GQA append requires an evicted row; restore the matching prefix/window cut")?;
                    previous[(head * rows + row) * width + dim]
                };
                word.copy_from_slice(&value.to_le_bytes());
            }
            Ok(())
        },
    )?)
}

pub(super) fn prove_exclusive_state_ports(
    graph: &Graph,
    attention: NodeId,
    past: [ValueId; 2],
    present: [ValueId; 2],
    state_outputs: &std::collections::HashMap<String, String>,
) -> Result<()> {
    let node = graph.node(attention);
    let captures = graph.captured_inputs_by_node();
    for (index, (input, output)) in past.into_iter().zip(present).enumerate() {
        let input_name = graph
            .value(input)
            .name
            .as_deref()
            .context("compact GQA past port must have a declared name")?;
        let output_name = graph
            .value(output)
            .name
            .as_deref()
            .context("compact GQA present port must have a declared name")?;
        anyhow::ensure!(
            state_outputs.get(output_name).map(String::as_str) == Some(input_name)
                && state_outputs
                    .values()
                    .filter(|name| name.as_str() == input_name)
                    .count()
                    == 1,
            "compact GQA requires an exclusive state pairing for '{output_name}' -> '{input_name}'; retain the dense graph for shared or undeclared state"
        );
        anyhow::ensure!(
            graph.inputs().contains(&input)
                && !graph.outputs().contains(&input)
                && !graph.initializers().contains_key(&input)
                && !graph.sparse_initializers().contains_key(&input)
                && graph.uses(input) == [(attention, 3 + index as u32)],
            "compact GQA past port '{input_name}' must be an unshared input consumed only by its GQA state slot; retain the dense graph"
        );
        anyhow::ensure!(
            graph.outputs().contains(&output)
                && !graph.inputs().contains(&output)
                && node.outputs().get(1 + index) == Some(&Some(output))
                && !graph.has_uses(output)
                && !captures
                    .values()
                    .any(|values| values.contains(&input) || values.contains(&output)),
            "compact GQA state pair '{input_name}' -> '{output_name}' must have no graph consumers or lexical captures beyond its GQA slot; retain the dense graph"
        );
    }
    Ok(())
}

pub(super) fn lower_exclusive_state_ports(
    graph: &mut Graph,
    attention: NodeId,
    past: [ValueId; 2],
    present: [ValueId; 2],
    positions: [ValueId; 2],
) -> Result<()> {
    let mut node = graph.node(attention).clone();
    let [Some(q), Some(k), Some(v), ..] = node.inputs() else {
        anyhow::bail!(
            "compact GQA requires separate Q, K and V inputs; keep the packed form dense"
        );
    };
    let (q, k, v) = (*q, *k, *v);
    let output = node.outputs()[0].context("compact GQA must have a live attention output")?;
    let q_shape = graph.value(q).shape().to_vec();
    graph.value_mut(output).set_shape(q_shape);
    for (candidate, retained) in present.into_iter().zip(past) {
        let mut shape = graph.value(retained).shape().to_vec();
        anyhow::ensure!(shape.len() == 4, "compact GQA state must be rank four");
        shape[2] = *graph
            .value(q)
            .shape()
            .get(1)
            .context("compact GQA query must declare its sequence axis")?;
        graph.value_mut(candidate).set_shape(shape);
    }
    node.set_domain("nxrt.internal");
    node.op_type = "CompactGroupQueryAttention".into();
    node.version = Some(1);
    node.set_inputs(
        [q, k, v, past[0], past[1], positions[0], positions[1]]
            .into_iter()
            .map(Some)
            .collect(),
    );
    let trimmed_outputs = node.outputs()[..node.outputs().len().min(3)].to_vec();
    node.set_outputs(trimmed_outputs);
    graph.set_opset_import(node.domain(), 1);
    graph.replace_node(attention, node);
    for position in positions {
        if !graph.inputs().contains(&position) {
            graph.add_input(position);
        }
    }
    Ok(())
}

/// Count of full `present` K/V buffer allocations performed by GQA decode.
///
/// The runtime-managed (paged) path never allocates a present buffer — it
/// appends into persistent pages and attends in place — so this counter stays
/// flat across steady decode steps. The flat (fresh-present) reference
/// [`flat_gqa_decode_step`] increments it once per step. A test asserts the
/// paged path leaves it unchanged while the flat path grows it, making the
/// "no per-step allocation" optimization falsifiable (mirrors the paged-cache
/// eviction-counter style added in #286).
pub static GQA_PRESENT_ALLOCATIONS: AtomicU64 = AtomicU64::new(0);

/// Read [`GQA_PRESENT_ALLOCATIONS`].
pub fn gqa_present_allocations() -> u64 {
    GQA_PRESENT_ALLOCATIONS.load(Ordering::Relaxed)
}

/// Fixed GQA geometry / policy for one attention layer.
#[derive(Clone, Copy, Debug)]
pub struct PagedGqaConfig {
    /// Number of query heads `N`.
    pub num_heads: usize,
    /// Number of KV heads `N_kv` (`N_kv <= N`; query head `qh` reads kv head
    /// `qh / (N / N_kv)`).
    pub num_kv_heads: usize,
    /// Per-head dimension `D` (K, V, and Q share it here).
    pub head_dim: usize,
    /// Score scale; `1/sqrt(D)` when the model does not override it.
    pub scale: f32,
    /// Optional `softcap * tanh(score / softcap)` logit clamp.
    pub softcap: Option<f32>,
    /// Sliding-window size (`> 0`), or `0` for full causal attention.
    pub local_window: usize,
}

impl PagedGqaConfig {
    fn group(&self) -> usize {
        self.num_heads / self.num_kv_heads
    }

    /// Causal / sliding-window read range `[lo, hi)` for a query at absolute
    /// position `query_pos`, matching the CPU GQA kernel exactly.
    fn window(&self, query_pos: usize) -> (usize, usize) {
        let hi = query_pos + 1;
        let lo = if self.local_window > 0 {
            hi.saturating_sub(self.local_window)
        } else {
            0
        };
        (lo, hi)
    }
}

/// Append one decode step's K/V for a single-layer paged cache and compute the
/// step's GQA attention output, reading K/V **directly from the pages**.
///
/// Layout (batch 1, BNSH):
/// * `q`  — `[num_heads,    q_seq, head_dim]`
/// * `k`, `v` — `[num_kv_heads, q_seq, head_dim]` (this step's new tokens)
/// * `out` — `[num_heads,    q_seq, head_dim]` (attention output, filled here)
///
/// `past_len` is the absolute cursor of `seq` before this step, not the
/// number of retained rows. The cache must be configured with exactly one layer whose
/// geometry matches `cfg` (`num_kv_heads`/`head_dim`) and F32 precision.
///
/// This performs **no** fresh present allocation and leaves
/// [`GQA_PRESENT_ALLOCATIONS`] untouched. Pages are allocated only when a page
/// fills, so steady decode (`q_seq == 1`) is allocation-free on the fast path.
#[allow(clippy::too_many_arguments)]
pub fn paged_gqa_decode_step(
    cache: &mut PagedKvCache,
    seq: SequenceId,
    cfg: &PagedGqaConfig,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_seq: usize,
    past_len: usize,
    out: &mut [f32],
) -> Result<()> {
    paged_gqa_decode_step_with_sinks(cache, seq, cfg, q, k, v, q_seq, past_len, 0, out)
}

pub(super) fn validate_paged_gqa_cut(
    cache: &PagedKvCache,
    seq: SequenceId,
    cfg: &PagedGqaConfig,
    q_seq: usize,
    past_len: usize,
    sink_tokens: usize,
) -> Result<()> {
    anyhow::ensure!(
        cache.len(seq)? == past_len,
        "paged GQA cannot append at {past_len}: restore the matching cache cursor first"
    );
    if q_seq > 0 {
        past_len
            .checked_add(q_seq)
            .context("paged GQA context length overflow")?;
        let (lo, _) = cfg.window(past_len);
        cache
            .validate_attention_cut(seq, past_len, sink_tokens.min(lo), lo)
            .context("paged GQA cannot continue: restore the required sink and window rows before appending")?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn paged_gqa_decode_step_with_sinks(
    cache: &mut PagedKvCache,
    seq: SequenceId,
    cfg: &PagedGqaConfig,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    q_seq: usize,
    past_len: usize,
    sink_tokens: usize,
    out: &mut [f32],
) -> Result<()> {
    validate_paged_gqa_cut(cache, seq, cfg, q_seq, past_len, sink_tokens)?;
    let d = cfg.head_dim;
    let nkv = cfg.num_kv_heads;
    debug_assert_eq!(q.len(), cfg.num_heads * q_seq * d);
    debug_assert_eq!(k.len(), nkv * q_seq * d);
    debug_assert_eq!(v.len(), nkv * q_seq * d);
    debug_assert_eq!(out.len(), cfg.num_heads * q_seq * d);

    // Append each new token's K/V into the persistent pages. `k`/`v` are BNSH
    // (`[head, token, dim]`), so a single token's KV heads are strided; gather
    // them into a small reused `[num_kv_heads, head_dim]` staging row — this is
    // O(D) per KV head, never the O(N_kv * total * D) present buffer.
    let mut key_row = vec![0.0f32; nkv * d];
    let mut value_row = vec![0.0f32; nkv * d];
    for t in 0..q_seq {
        for h in 0..nkv {
            let src = (h * q_seq + t) * d;
            key_row[h * d..h * d + d].copy_from_slice(&k[src..src + d]);
            value_row[h * d..h * d + d].copy_from_slice(&v[src..src + d]);
        }
        let appended = cache
            .append_token_kv(
                seq,
                &[LayerKv {
                    key: &key_row,
                    value: &value_row,
                }],
            )
            .context("appending token KV into paged cache")?;
        debug_assert_eq!(appended, past_len + t);
    }

    // Attend: each query row reads its KV window straight from the pages.
    let group = cfg.group();
    for qh in 0..cfg.num_heads {
        let kvh = qh / group;
        for qs in 0..q_seq {
            let query_pos = past_len + qs;
            let (lo, hi) = cfg.window(query_pos);
            let sinks = sink_tokens.min(lo);
            let absolute = |slot| {
                if slot < sinks {
                    slot
                } else {
                    lo + (slot - sinks)
                }
            };
            let q_base = (qh * q_seq + qs) * d;
            let q_row = &q[q_base..q_base + d];
            let out_base = (qh * q_seq + qs) * d;
            let out_row = &mut out[out_base..out_base + d];
            sdpa_decode_row_accessor(
                q_row,
                |s| {
                    cache
                        .head_token_row(seq, 0, KvKind::Key, kvh, absolute(s))
                        .expect("paged key row in range")
                        .expect("paged key row is f32")
                },
                |s| {
                    cache
                        .head_token_row(seq, 0, KvKind::Value, kvh, absolute(s))
                        .expect("paged value row in range")
                        .expect("paged value row is f32")
                },
                0,
                sinks + (hi - lo),
                cfg.scale,
                cfg.softcap,
                SoftmaxExp::F64Intermediate,
                // No head sink: this reference path models plain GQA, and
                // `PagedGqaConfig` carries no sink term to forward. Keeping it
                // `None` is what the call did before `head_sink` was threaded
                // through, so the paged and fresh-present oracles stay in
                // agreement.
                None,
                out_row,
            );
        }
    }
    Ok(())
}

/// Fresh-present (Tier A) reference GQA decode step, used as the parity oracle.
///
/// Allocates a full `present_k`/`present_v` for `[num_kv_heads, total, head_dim]`
/// (incrementing [`GQA_PRESENT_ALLOCATIONS`]), concatenates the past history and
/// the current step's K/V into it, then attends with the contiguous
/// [`sdpa_decode_row`]. `past_k`/`past_v` are the full history so far, laid out
/// `[num_kv_heads, past_len, head_dim]`. Returns the grown present buffers so a
/// caller can carry them as the next step's past.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn flat_gqa_decode_step(
    cfg: &PagedGqaConfig,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    past_k: &[f32],
    past_v: &[f32],
    q_seq: usize,
    past_len: usize,
    out: &mut [f32],
) -> (Vec<f32>, Vec<f32>) {
    let d = cfg.head_dim;
    let nkv = cfg.num_kv_heads;
    let total = past_len + q_seq;
    let present_len = nkv * total * d;

    // The defect Tier B removes: a fresh full present allocation every step.
    GQA_PRESENT_ALLOCATIONS.fetch_add(1, Ordering::Relaxed);
    let mut present_k = vec![0.0f32; present_len];
    let mut present_v = vec![0.0f32; present_len];
    for h in 0..nkv {
        let dst_base = h * total * d;
        if past_len > 0 {
            let src = h * past_len * d;
            present_k[dst_base..dst_base + past_len * d]
                .copy_from_slice(&past_k[src..src + past_len * d]);
            present_v[dst_base..dst_base + past_len * d]
                .copy_from_slice(&past_v[src..src + past_len * d]);
        }
        let dst_cur = dst_base + past_len * d;
        let src_cur = h * q_seq * d;
        present_k[dst_cur..dst_cur + q_seq * d].copy_from_slice(&k[src_cur..src_cur + q_seq * d]);
        present_v[dst_cur..dst_cur + q_seq * d].copy_from_slice(&v[src_cur..src_cur + q_seq * d]);
    }

    let group = cfg.group();
    for qh in 0..cfg.num_heads {
        let kvh = qh / group;
        let head_base = kvh * total * d;
        let k_head = &present_k[head_base..head_base + total * d];
        let v_head = &present_v[head_base..head_base + total * d];
        for qs in 0..q_seq {
            let query_pos = past_len + qs;
            let (lo, hi) = cfg.window(query_pos);
            let q_base = (qh * q_seq + qs) * d;
            let q_row = &q[q_base..q_base + d];
            let out_base = (qh * q_seq + qs) * d;
            let out_row = &mut out[out_base..out_base + d];
            sdpa_decode_row(
                q_row,
                k_head,
                v_head,
                total,
                lo,
                hi,
                cfg.scale,
                cfg.softcap,
                SoftmaxExp::F64Intermediate,
                // No head sink: this reference path models plain GQA, and
                // `PagedGqaConfig` carries no sink term to forward.
                None,
                out_row,
            );
        }
    }
    (present_k, present_v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use onnx_genai_kv::{KvDType, PageTensorConfig, PagedKvCache};

    /// Serializes tests in this module: they share the process-global
    /// [`GQA_PRESENT_ALLOCATIONS`] counter, so the no-alloc assertions would race
    /// against the parity tests' flat-path increments without this.
    static SERIAL: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn serial() -> std::sync::MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|poison| poison.into_inner())
    }

    /// Small deterministic PRNG so the parity tests exercise real, non-trivial
    /// values without pulling in an rng dependency.
    struct Lcg(u64);
    impl Lcg {
        fn next_f32(&mut self) -> f32 {
            self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1);
            // Map the top 24 bits into roughly [-1, 1).
            let bits = (self.0 >> 40) as u32;
            (bits as f32 / (1u32 << 23) as f32) - 1.0
        }
        fn fill(&mut self, len: usize) -> Vec<f32> {
            (0..len).map(|_| self.next_f32()).collect()
        }
    }

    fn make_cache(cfg: &PagedGqaConfig, page_size: usize, capacity_tokens: usize) -> PagedKvCache {
        // One page per `page_size` tokens, plus slack, so appends never fail.
        let pages = capacity_tokens / page_size + 4;
        PagedKvCache::new_with_tensor_config(
            PageTensorConfig {
                num_layers: 1,
                num_kv_heads: cfg.num_kv_heads,
                head_dim: cfg.head_dim,
                page_size,
                dtype: KvDType::F32,
            },
            pages,
        )
    }

    /// Drive `steps` decode steps through both the paged and the flat
    /// fresh-present paths and assert the attention output is bit-for-bit
    /// identical at every step. `prefill` tokens are consumed in the first step
    /// (`q_seq = prefill`), then one token per step.
    fn assert_parity(cfg: &PagedGqaConfig, page_size: usize, prefill: usize, steps: usize) {
        let mut rng = Lcg(0x9E3779B97F4A7C15 ^ (cfg.num_heads as u64) << 8);
        let d = cfg.head_dim;
        let nkv = cfg.num_kv_heads;

        let total_tokens = prefill + steps.saturating_sub(1);
        let mut cache = make_cache(cfg, page_size, total_tokens + prefill);
        let seq = cache.create_sequence();

        let mut past_k: Vec<f32> = Vec::new();
        let mut past_v: Vec<f32> = Vec::new();
        let mut past_len = 0usize;

        for step in 0..steps {
            let q_seq = if step == 0 { prefill } else { 1 };
            let q = rng.fill(cfg.num_heads * q_seq * d);
            let k = rng.fill(nkv * q_seq * d);
            let v = rng.fill(nkv * q_seq * d);

            let mut out_flat = vec![0.0f32; cfg.num_heads * q_seq * d];
            let (present_k, present_v) = flat_gqa_decode_step(
                cfg,
                &q,
                &k,
                &v,
                &past_k,
                &past_v,
                q_seq,
                past_len,
                &mut out_flat,
            );

            let mut out_paged = vec![0.0f32; cfg.num_heads * q_seq * d];
            paged_gqa_decode_step(
                &mut cache,
                seq,
                cfg,
                &q,
                &k,
                &v,
                q_seq,
                past_len,
                &mut out_paged,
            )
            .expect("paged decode step");

            for (i, (a, b)) in out_flat.iter().zip(&out_paged).enumerate() {
                assert_eq!(
                    a.to_bits(),
                    b.to_bits(),
                    "step {step} elem {i}: flat {a} != paged {b} (bit mismatch)"
                );
            }

            past_k = present_k;
            past_v = present_v;
            past_len += q_seq;
        }
    }

    fn cfg(num_heads: usize, num_kv_heads: usize, head_dim: usize) -> PagedGqaConfig {
        PagedGqaConfig {
            num_heads,
            num_kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
            softcap: None,
            local_window: 0,
        }
    }

    #[test]
    fn paged_matches_flat_mha_multistep() {
        let _serial = serial();
        // num_kv_heads == num_heads (plain MHA), several decode steps growing
        // the past, page boundaries crossed (page_size 4, ~12 tokens).
        assert_parity(&cfg(2, 2, 8), 4, 1, 12);
    }

    #[test]
    fn paged_matches_flat_group_broadcast() {
        let _serial = serial();
        // num_kv_heads < num_heads: query heads share kv heads. A wrong head map
        // would diverge immediately.
        assert_parity(&cfg(8, 2, 16), 4, 1, 10);
    }

    #[test]
    fn paged_matches_flat_mqa() {
        let _serial = serial();
        // Multi-query attention: a single kv head shared by all query heads.
        assert_parity(&cfg(4, 1, 8), 3, 1, 9);
    }

    #[test]
    fn paged_matches_flat_prefill_then_decode() {
        let _serial = serial();
        // First step is a multi-token prefill (q_seq = 5), then decode grows it
        // across page boundaries.
        assert_parity(&cfg(4, 2, 8), 4, 5, 8);
    }

    #[test]
    fn paged_matches_flat_page_boundary_exact() {
        let _serial = serial();
        // page_size 1 forces a fresh page every token — stresses the per-token
        // page mapping in `head_token_row`.
        assert_parity(&cfg(2, 2, 8), 1, 1, 7);
    }

    #[test]
    fn paged_matches_flat_with_softcap() {
        let _serial = serial();
        let mut c = cfg(4, 2, 8);
        c.softcap = Some(20.0);
        assert_parity(&c, 4, 1, 10);
    }

    #[test]
    fn paged_matches_flat_sliding_window() {
        let _serial = serial();
        // Local (sliding-window) attention: only the last `local_window` tokens
        // are attended. Parity must hold once the window starts sliding.
        let mut c = cfg(4, 2, 8);
        c.local_window = 3;
        assert_parity(&c, 4, 1, 12);
    }

    #[test]
    fn compact_paged_gqa_continues_with_pinned_sinks_after_eviction() -> Result<()> {
        let _serial = serial();
        let mut cfg = cfg(1, 1, 1);
        cfg.local_window = 3;
        let mut cache = make_cache(&cfg, 2, 16);
        let seq = cache.create_sequence();
        let values = [0., 4., 8., 12., 16., 20., 24., 28., 32., 36.];
        paged_gqa_decode_step(
            &mut cache,
            seq,
            &cfg,
            &[0.; 10],
            &[0.; 10],
            &values,
            10,
            0,
            &mut [0.; 10],
        )?;
        cache.apply_sliding_window_with_sinks(seq, 3, 2)?;
        assert!(cache.retained_buffer_len(seq)? < values.len());
        let mut output = [77.];
        cfg.local_window = 6;
        let error = paged_gqa_decode_step_with_sinks(
            &mut cache,
            seq,
            &cfg,
            &[0.],
            &[0.],
            &[40.],
            1,
            10,
            2,
            &mut output,
        )
        .unwrap_err();
        assert!(error.to_string().contains("required sink and window rows"));
        assert_eq!(cache.len(seq)?, 10);
        assert_eq!(output, [77.]);

        cfg.local_window = 3;
        paged_gqa_decode_step_with_sinks(
            &mut cache,
            seq,
            &cfg,
            &[0.],
            &[0.],
            &[40.],
            1,
            10,
            2,
            &mut output,
        )?;
        let expected = [values[0], values[1], values[8], values[9], 40.]
            .iter()
            .sum::<f32>()
            / 5.;
        assert!((output[0] - expected).abs() < 1e-5);
        Ok(())
    }

    #[test]
    fn compact_gqa_ports_must_be_exclusively_owned_by_the_state_binder() -> Result<()> {
        use onnx_runtime_ir::{DataType, Node};

        let mut graph = Graph::new();
        let [q, k, v, pk, pv, nk, nv, y, extra] = std::array::from_fn(|_| {
            graph.create_value(DataType::Float32, vec![onnx_runtime_ir::Dim::Static(1); 4])
        });
        let positions = [
            graph.create_value(DataType::Int64, vec![]),
            graph.create_value(DataType::Int64, vec![]),
        ];
        for input in [q, k, v] {
            graph.add_input(input);
        }
        graph.add_output(y);
        let mut pairs = std::collections::HashMap::new();
        for (past, present, past_name, present_name) in [
            (pk, nk, "past_key", "present_key"),
            (pv, nv, "past_value", "present_value"),
        ] {
            graph.value_mut(past).set_name(Some(past_name.into()));
            graph.value_mut(present).set_name(Some(present_name.into()));
            graph.add_input(past);
            graph.add_output(present);
            pairs.insert(present_name.into(), past_name.into());
        }
        let attention = graph.insert_node(Node::new(
            NodeId(0),
            "GroupQueryAttention",
            vec![Some(q), Some(k), Some(v), Some(pk), Some(pv)],
            vec![y, nk, nv],
        ));
        let prove = |graph: &Graph| {
            prove_exclusive_state_ports(graph, attention, [pk, pv], [nk, nv], &pairs)
        };
        prove(&graph)?;
        let mut lowered = graph.clone();
        lower_exclusive_state_ports(&mut lowered, attention, [pk, pv], [nk, nv], positions)?;
        assert!(lowered.validate().is_ok());
        assert_eq!(
            lowered.inputs(),
            [q, k, v, pk, pv, positions[0], positions[1]]
        );
        assert_eq!(lowered.outputs(), [y, nk, nv]);
        assert_eq!(graph.inputs(), [q, k, v, pk, pv]);
        assert_eq!(graph.outputs(), [y, nk, nv]);
        for (port, name) in [(pk, "past_key"), (nv, "present_value")] {
            let mut shared = graph.clone();
            shared.insert_node(Node::new(
                NodeId(0),
                "Identity",
                vec![Some(port)],
                vec![extra],
            ));
            assert!(prove(&shared).unwrap_err().to_string().contains(name));
        }
        Ok(())
    }

    fn compact_gqa_fixture() -> (
        Graph,
        onnx_genai_metadata::DecoderAbi,
        NodeId,
        [ValueId; 10],
    ) {
        use onnx_runtime_ir::{Attribute, DataType, Dim, Node};

        let mut graph = Graph::new();
        let io = [
            ("q", DataType::Float32, vec![1, 1, 2]),
            ("k", DataType::Float32, vec![1, 1, 1]),
            ("v", DataType::Float32, vec![1, 1, 1]),
            ("pk", DataType::Float32, vec![1, 1, 2, 1]),
            ("pv", DataType::Float32, vec![1, 1, 2, 1]),
            ("positions", DataType::Int64, vec![2]),
            ("query", DataType::Int64, vec![]),
            ("y", DataType::Float32, vec![1, 1, 2]),
            ("ck", DataType::Float32, vec![1, 1, 1, 1]),
            ("cv", DataType::Float32, vec![1, 1, 1, 1]),
        ];
        let values = io.map(|(name, dtype, shape)| {
            let id = graph.create_value(dtype, shape.into_iter().map(Dim::Static).collect());
            graph.value_mut(id).set_name(Some(name.into()));
            id
        });
        let rows = Dim::Symbolic(graph.create_symbol(Some("retained_rows".into())));
        let query_rows = Dim::Symbolic(graph.create_symbol(Some("forward_rows".into())));
        for id in [values[0], values[1], values[2], values[7]] {
            graph.value_mut(id).set_dim(1, query_rows);
        }
        graph.value_mut(values[3]).set_dim(2, rows);
        graph.value_mut(values[4]).set_dim(2, rows);
        graph.value_mut(values[5]).set_dim(0, rows);
        graph.set_inputs(values[..5].to_vec());
        graph.set_outputs(values[7..].to_vec());
        let mut node = Node::new(
            NodeId(0),
            "GroupQueryAttention",
            values[..5].iter().copied().map(Some).collect(),
            values[7..].to_vec(),
        );
        node.set_domain("com.microsoft");
        node.version = Some(1);
        for (name, value) in [
            ("num_heads", 2),
            ("kv_num_heads", 1),
            ("local_window_size", 3),
        ] {
            node.attributes.insert(name.into(), Attribute::Int(value));
        }
        let attention = graph.insert_node(node);
        use onnx_genai_metadata::{
            BatchLayout, DecoderAbi, DecoderStateGroup, DecoderStateInitializer,
            DecoderStateInitializerOrigin, DecoderStatePort, KvOwnership, LiteralValue,
            ScalarValue, SequenceInputKind, ShapeRecurrence, StateAliasing, StateKind, StateUpdate,
            TensorContract, TensorDimension,
        };
        let contract = |rows| TensorContract {
            dtype: "float32".into(),
            shape: vec![
                TensorDimension::Fixed(1),
                TensorDimension::Fixed(1),
                rows,
                TensorDimension::Fixed(1),
            ],
            optional: false,
            batch_layout: BatchLayout::RequestAligned { axis: 0 },
            padding: vec![],
        };
        let abi = DecoderAbi {
            sequence_source: Some(SequenceInputKind::InputsEmbeds),
            inputs_embeds_input: Some("q".into()),
            logits_output: Some("y".into()),
            kv_inputs: Some(vec!["pk".into(), "pv".into()]),
            kv_outputs: Some(vec!["ck".into(), "cv".into()]),
            kv_ownership: Some(KvOwnership::Owned),
            state_groups: vec![DecoderStateGroup {
                name: "sliding_kv".into(),
                kind: StateKind::SlidingAttention,
                properties: None,
                sequence_axis: Some(2),
                layout: "head_major_bnsh".into(),
                aliasing: StateAliasing::Forbidden,
                update: Some(StateUpdate::Append),
                reuse: Default::default(),
                capabilities: Default::default(),
                quantization: None,
                ports: [("pk", "ck"), ("pv", "cv")]
                    .into_iter()
                    .map(|(input, output)| DecoderStatePort {
                        contract: contract(TensorDimension::Any),
                        recurrence: ShapeRecurrence::Invariant,
                        maximum_extent: None,
                        initializer: Some(DecoderStateInitializer {
                            origin: DecoderStateInitializerOrigin::Literal,
                            contract: contract(TensorDimension::Fixed(0)),
                            value: LiteralValue::Scalar(ScalarValue::Float(0.)),
                        }),
                        role: None,
                        layer: Some(0),
                        batch_axis: Some(0),
                        input: input.into(),
                        output: output.into(),
                    })
                    .collect(),
            }],
            ..Default::default()
        };
        (graph, abi, attention, values)
    }

    #[test]
    fn compact_gqa_executes_absolute_window_and_rejects_missing_rows() -> Result<()> {
        use onnx_runtime_ir::{DataType, Dim};
        use onnx_runtime_session::{InferenceSession, Tensor};
        let (graph, abi, attention, values) = compact_gqa_fixture();
        let mut dense_abi = abi.clone();
        dense_abi.state_groups.clear();
        assert!(CompactGqaBinding::lower_admitted_compact_gqa(&graph, &dense_abi)?.is_none());
        let mut dense = graph.clone();
        dense.set_opset_import("com.microsoft", 1);
        dense.value_mut(values[5]).set_shape(vec![Dim::Static(1)]);
        dense.value_mut(values[5]).set_dtype(DataType::Int32);
        dense.value_mut(values[6]).set_dtype(DataType::Int32);
        dense.add_input(values[5]);
        dense.add_input(values[6]);
        dense.push_input(attention, Some(values[5]));
        dense.push_input(attention, Some(values[6]));
        let present_rows = Dim::Symbolic(dense.create_symbol(Some("present_rows".into())));
        for id in [values[8], values[9]] {
            dense.value_mut(id).set_dim(2, present_rows);
        }
        let mut dense_session = InferenceSession::from_graph(dense)?;
        let graph = CompactGqaBinding::lower_admitted_compact_gqa(&graph, &abi)?
            .context("canonical sliding state fixture was not admitted")?;
        let mut session = InferenceSession::from_graph(graph.clone())?;
        let allocator = session.host_tensor_allocator()?;
        let run_inputs = |positions: [i64; 2]| -> Result<[Tensor; 7]> {
            Ok([
                Tensor::from_f32(&[1, 1, 2], &[0., 0.])?,
                Tensor::from_f32(&[1, 1, 1], &[1.])?,
                Tensor::from_f32(&[1, 1, 1], &[9.])?,
                Tensor::from_f32(&[1, 1, 2, 1], &[1., 1.])?,
                Tensor::from_f32(&[1, 1, 2, 1], &[3., 6.])?,
                Tensor::from_i64(&[2], &positions)?,
                Tensor::from_i64(&[], &[12])?,
            ])
        };
        let names = [
            "q",
            "k",
            "v",
            "pk",
            "pv",
            "__nxrt_compact_positions",
            "__nxrt_compact_query",
        ];
        let mut run = |positions| -> Result<_> {
            let inputs = run_inputs(positions)?;
            let bindings = std::array::from_fn::<_, 7, _>(|i| (names[i], &inputs[i]));
            Ok(session.run(&bindings)?)
        };
        let error = run([9, 11]).unwrap_err();
        assert!(format!("{error:#}").contains("required absolute window positions"));
        let outputs = run([10, 11])?;
        assert_eq!(outputs[0].try_as_slice_f32(), Some([6., 6.].as_slice()));
        assert_eq!(outputs[1].try_as_slice_f32(), Some([1.].as_slice()));
        assert_eq!(outputs[2].try_as_slice_f32(), Some([9.].as_slice()));
        let prior = run_inputs([10, 11])?;
        let mut dense_values = [99.; 12];
        dense_values[10..].copy_from_slice(&[3., 6.]);
        let dense_inputs = [
            Tensor::from_f32(&[1, 1, 12, 1], &[1.; 12])?,
            Tensor::from_f32(&[1, 1, 12, 1], &dense_values)?,
            Tensor::from_raw(DataType::Int32, vec![1], &12i32.to_le_bytes())?,
            Tensor::from_raw(DataType::Int32, vec![], &13i32.to_le_bytes())?,
        ];
        let dense_outputs = dense_session.run(&[
            ("q", &prior[0]),
            ("k", &prior[1]),
            ("v", &prior[2]),
            ("pk", &dense_inputs[0]),
            ("pv", &dense_inputs[1]),
            ("positions", &dense_inputs[2]),
            ("query", &dense_inputs[3]),
        ])?;
        assert_eq!(
            outputs[0].try_as_slice_f32(),
            dense_outputs[0].try_as_slice_f32()
        );
        let q = Tensor::from_f32(&[1, 3, 2], &[0.; 6])?;
        let k = Tensor::from_f32(&[1, 3, 1], &[1.; 3])?;
        let v = Tensor::from_f32(&[1, 3, 1], &[9., 12., 15.])?;
        let compact_chunk = session.run(&[
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("pk", &prior[3]),
            ("pv", &prior[4]),
            ("__nxrt_compact_positions", &prior[5]),
            ("__nxrt_compact_query", &prior[6]),
        ])?;
        let seq = Tensor::from_raw(DataType::Int32, vec![1], &14i32.to_le_bytes())?;
        let total = Tensor::from_raw(DataType::Int32, vec![], &15i32.to_le_bytes())?;
        let dense_chunk = dense_session.run(&[
            ("q", &q),
            ("k", &k),
            ("v", &v),
            ("pk", &dense_inputs[0]),
            ("pv", &dense_inputs[1]),
            ("positions", &seq),
            ("query", &total),
        ])?;
        assert_eq!(
            compact_chunk[0].try_as_slice_f32(),
            dense_chunk[0].try_as_slice_f32()
        );
        assert_eq!(
            compact_chunk[0].try_as_slice_f32(),
            Some([6., 6., 9., 9., 12., 12.].as_slice())
        );
        let rolled = stage_compact_host_rows(&allocator, &prior[4], &outputs[2], 2)?;
        assert_eq!(rolled.shape, [1, 1, 2, 1]);
        assert_eq!(rolled.try_as_slice_f32(), Some([6., 9.].as_slice()));
        assert_eq!(prior[4].try_as_slice_f32(), Some([3., 6.].as_slice()));

        use super::super::{
            NativeDecodeSession,
            sequence_state::{MaterializedPosition, SequenceState},
        };
        let mut decoder =
            NativeDecodeSession::from_session_with_io(InferenceSession::from_graph(graph)?, &abi)?;
        let step = |decoder: &mut NativeDecodeSession, cursor, values: &[f32]| -> Result<_> {
            let rows = values.len();
            decoder.decode_next_logits_with_step_inputs(
                &[],
                cursor,
                &[
                    (
                        "q".into(),
                        Tensor::from_f32(&[1, rows, 2], &vec![0.; rows * 2])?,
                    ),
                    (
                        "k".into(),
                        Tensor::from_f32(&[1, rows, 1], &vec![1.; rows])?,
                    ),
                    ("v".into(), Tensor::from_f32(&[1, rows, 1], values)?),
                ],
            )
        };
        let prefill = step(&mut decoder, 0, &[3., 6., 9.])?;
        assert_eq!(prefill.last(), Some([6., 6.].as_slice()));
        assert_eq!(
            decoder.past["pv"].try_as_slice_f32(),
            Some([6., 9.].as_slice())
        );
        let history = crate::TokenIds::copy_from(
            crate::ProcessorAllocationScope::standalone(64),
            &[0, 0, 0],
            crate::ProcessorAllocationRole::History,
        )?;
        let checkpoint = SequenceState::capture(&mut decoder, history)?;
        let continuation = step(&mut decoder, 3, &[12., 15.])?;
        assert_eq!(
            decoder.past["pv"].try_as_slice_f32(),
            Some([12., 15.].as_slice())
        );
        assert!(
            decoder
                .rewind(3)
                .unwrap_err()
                .to_string()
                .contains("evicted window rows")
        );
        assert_eq!(decoder.current_len(), 5);
        checkpoint.restore_for_continuation(
            &mut decoder,
            MaterializedPosition(3),
            &[0, 0, 0, 0],
        )?;
        assert_eq!(
            decoder.past["pv"].try_as_slice_f32(),
            Some([6., 9.].as_slice())
        );
        let retained = std::mem::replace(&mut decoder.past, super::super::NativePastMap::empty());
        let error = step(&mut decoder, 3, &[12., 15.])
            .err()
            .context("missing compact state was accepted")?;
        assert!(format!("{error:#}").contains("missing required rows"));
        assert_eq!(decoder.current_len(), 3);
        assert!(decoder.past.is_empty());
        decoder.past = retained;
        let resumed = step(&mut decoder, 3, &[12., 15.])?;
        assert_eq!(resumed.last(), Some([12., 12.].as_slice()));
        assert_eq!(resumed.last(), continuation.last());
        assert_eq!(
            decoder.past["pv"].try_as_slice_f32(),
            Some([12., 15.].as_slice())
        );
        Ok(())
    }

    fn two_layer_fixture() -> (
        Graph,
        onnx_genai_metadata::DecoderAbi,
        [onnx_runtime_ir::NodeId; 2],
        [onnx_runtime_ir::ValueId; 4],
    ) {
        use onnx_runtime_ir::Attribute;

        let (mut graph, mut abi, first_node, [_, k, v, pk, pv, lengths, total, y, ck, cv]) =
            compact_gqa_fixture();
        let [pk2, pv2, y2, ck2, cv2] = [
            (pk, "pk2"),
            (pv, "pv2"),
            (y, "y2"),
            (ck, "ck2"),
            (cv, "cv2"),
        ]
        .map(|(old, name)| {
            let value = graph.value(old);
            graph.create_named_value(name, value.dtype(), value.shape().to_vec())
        });
        graph.add_input(pk2);
        graph.add_input(pv2);
        graph.set_outputs(vec![y2, ck, cv, ck2, cv2]);
        let mut second = graph.node(first_node).clone();
        second.set_inputs([y, k, v, pk2, pv2].into_iter().map(Some).collect());
        second.set_outputs(vec![Some(y2), Some(ck2), Some(cv2)]);
        second
            .attributes
            .insert("local_window_size".into(), Attribute::Int(2));
        let second_node = graph.insert_node(second);
        abi.logits_output = Some("y2".into());
        abi.kv_inputs
            .as_mut()
            .unwrap()
            .extend(["pk2".into(), "pv2".into()]);
        abi.kv_outputs
            .as_mut()
            .unwrap()
            .extend(["ck2".into(), "cv2".into()]);
        let mut second_group = abi.state_groups[0].clone();
        second_group.name = "sliding_kv_2".into();
        for (port, (input, output)) in second_group
            .ports
            .iter_mut()
            .zip([("pk2", "ck2"), ("pv2", "cv2")])
        {
            port.input = input.into();
            port.output = output.into();
            port.layer = Some(1);
        }
        abi.state_groups.push(second_group);
        (
            graph,
            abi,
            [first_node, second_node],
            [pk, pk2, lengths, total],
        )
    }

    #[test]
    fn compact_gqa_layers_keep_independent_windows_and_restore_jointly() -> Result<()> {
        use super::super::{
            NativeDecodeSession, PendingPastMap,
            sequence_state::{MaterializedPosition, SequenceState},
        };
        use onnx_runtime_session::{InferenceSession, Tensor};

        let (graph, abi, _, [pk, pk2, _, _]) = two_layer_fixture();
        let mut crossed_abi = abi.clone();
        let (first, second) = crossed_abi.state_groups.split_at_mut(1);
        std::mem::swap(&mut first[0].ports[1], &mut second[0].ports[1]);
        assert!(CompactGqaBinding::lower_admitted_compact_gqa(&graph, &crossed_abi)?.is_none());
        let graph = CompactGqaBinding::lower_admitted_compact_gqa(&graph, &abi)?
            .context("independent sliding GQA layers were not admitted")?;
        assert_ne!(graph.value(pk).shape()[2], graph.value(pk2).shape()[2]);
        let mut decoder =
            NativeDecodeSession::from_session_with_io(InferenceSession::from_graph(graph)?, &abi)?;
        assert_eq!(decoder.compact_gqa.len(), 2);
        let step = |decoder: &mut NativeDecodeSession, cursor, values: &[f32]| -> Result<_> {
            let rows = values.len();
            decoder.decode_next_logits_with_step_inputs(
                &[],
                cursor,
                &[
                    (
                        "q".into(),
                        Tensor::from_f32(&[1, rows, 2], &vec![0.; rows * 2])?,
                    ),
                    (
                        "k".into(),
                        Tensor::from_f32(&[1, rows, 1], &vec![1.; rows])?,
                    ),
                    ("v".into(), Tensor::from_f32(&[1, rows, 1], values)?),
                ],
            )
        };
        assert_eq!(
            step(&mut decoder, 0, &[3., 6., 9.])?.last(),
            Some([7.5, 7.5].as_slice())
        );
        assert_eq!(
            decoder.past["pv"].try_as_slice_f32(),
            Some([6., 9.].as_slice())
        );
        assert_eq!(
            decoder.past["pv2"].try_as_slice_f32(),
            Some([9.].as_slice())
        );
        let history = crate::TokenIds::copy_from(
            crate::ProcessorAllocationScope::standalone(64),
            &[0, 0, 0],
            crate::ProcessorAllocationRole::History,
        )?;
        let checkpoint = SequenceState::capture(&mut decoder, history)?;
        assert_eq!(
            step(&mut decoder, 3, &[12., 15.])?.last(),
            Some([13.5, 13.5].as_slice())
        );
        checkpoint.restore_for_continuation(
            &mut decoder,
            MaterializedPosition(3),
            &[0, 0, 0, 0],
        )?;
        let saved = decoder.past.clone();
        let surviving = saved.iter().filter(|(name, _)| name.as_str() != "pv2");
        let mut incompatible = PendingPastMap::new(
            None,
            surviving
                .clone()
                .map(|(name, _)| Ok((name.as_str(), 4, false))),
        )?;
        for (name, tensor) in surviving {
            incompatible.insert_shared(name, std::sync::Arc::clone(tensor));
        }
        decoder.past = incompatible.finish()?;
        let error = step(&mut decoder, 3, &[12., 15.])
            .err()
            .context("missing layer-two state was accepted")?;
        assert!(format!("{error:#}").contains("'pv2' is missing required rows"));
        assert_eq!(decoder.current_len(), 3);
        assert!(std::sync::Arc::ptr_eq(&decoder.past["pv"], &saved["pv"]));
        assert!(!decoder.past.contains_key("pv2"));
        checkpoint.restore_for_continuation(
            &mut decoder,
            MaterializedPosition(3),
            &[0, 0, 0, 0],
        )?;
        assert_eq!(
            step(&mut decoder, 3, &[12., 15.])?.last(),
            Some([13.5, 13.5].as_slice())
        );
        assert_eq!(
            decoder.past["pv"].try_as_slice_f32(),
            Some([12., 15.].as_slice())
        );
        assert_eq!(
            decoder.past["pv2"].try_as_slice_f32(),
            Some([15.].as_slice())
        );
        Ok(())
    }

    #[test]
    fn compact_gqa_and_dense_global_state_restore_together() -> Result<()> {
        use super::super::{
            NativeDecodeSession,
            sequence_state::{MaterializedPosition, SequenceState},
        };
        use onnx_genai_metadata::StateKind;
        use onnx_runtime_ir::{DataType, Dim};
        use onnx_runtime_session::{InferenceSession, Tensor};

        let (mut graph, mut abi, [local, global], [pk, pk2, lengths, total]) = two_layer_fixture();
        abi.state_groups[1].kind = StateKind::FullAttention;
        graph
            .node_mut(global)
            .attributes_mut()
            .remove("local_window_size");
        graph.set_opset_import("com.microsoft", 1);
        graph.value_mut(lengths).set_shape(vec![Dim::Static(1)]);
        graph.value_mut(lengths).set_dtype(DataType::Int32);
        graph.value_mut(total).set_dtype(DataType::Int32);
        graph.add_input(lengths);
        graph.add_input(total);
        let present = Dim::Symbolic(graph.create_symbol(None));
        for node in [local, global] {
            graph.push_input(node, Some(lengths));
            graph.push_input(node, Some(total));
            let &[Some(_), Some(key), Some(value)] = graph.node(node).outputs() else {
                anyhow::bail!("GQA fixture must produce logits and both present KV outputs");
            };
            for id in [key, value] {
                graph.value_mut(id).set_dim(2, present);
            }
        }
        let hybrid = CompactGqaBinding::lower_admitted_compact_gqa(&graph, &abi)?
            .context("explicit local/global groups were not admitted")?;
        assert_ne!(hybrid.value(pk).shape()[2], hybrid.value(pk2).shape()[2]);
        assert_eq!(hybrid.node(global).inputs(), graph.node(global).inputs());
        assert_eq!(hybrid.node(global).domain(), "com.microsoft");
        let mut dense =
            NativeDecodeSession::from_session_with_io(InferenceSession::from_graph(graph)?, &abi)?;
        let mut hybrid =
            NativeDecodeSession::from_session_with_io(InferenceSession::from_graph(hybrid)?, &abi)?;
        assert_eq!(hybrid.compact_gqa.len(), 1);
        let step =
            |decoder: &mut NativeDecodeSession, cursor: usize, values: &[f32]| -> Result<_> {
                let rows = values.len();
                let end = i32::try_from(cursor + rows)?;
                decoder.decode_next_logits_with_step_inputs(
                    &[],
                    cursor,
                    &[
                        (
                            "q".into(),
                            Tensor::from_f32(&[1, rows, 2], &vec![0.; rows * 2])?,
                        ),
                        (
                            "k".into(),
                            Tensor::from_f32(&[1, rows, 1], &vec![1.; rows])?,
                        ),
                        ("v".into(), Tensor::from_f32(&[1, rows, 1], values)?),
                        (
                            "positions".into(),
                            Tensor::from_raw(DataType::Int32, vec![1], &(end - 1).to_ne_bytes())?,
                        ),
                        (
                            "query".into(),
                            Tensor::from_raw(DataType::Int32, vec![], &end.to_ne_bytes())?,
                        ),
                    ],
                )
            };
        assert_eq!(
            step(&mut hybrid, 0, &[3., 6., 9.])?.last(),
            step(&mut dense, 0, &[3., 6., 9.])?.last()
        );
        assert_eq!(
            hybrid.past["pv"].try_as_slice_f32(),
            Some([6., 9.].as_slice())
        );
        assert_eq!(
            hybrid.past["pv2"].try_as_slice_f32(),
            Some([3., 6., 9.].as_slice())
        );
        let history = crate::TokenIds::copy_from(
            crate::ProcessorAllocationScope::standalone(64),
            &[0, 0, 0],
            crate::ProcessorAllocationRole::History,
        )?;
        let checkpoint = SequenceState::capture(&mut hybrid, history)?;
        let expected = step(&mut dense, 3, &[12., 15.])?;
        assert_eq!(step(&mut hybrid, 3, &[12., 15.])?.last(), expected.last());
        checkpoint.restore_for_continuation(&mut hybrid, MaterializedPosition(3), &[0, 0, 0, 0])?;
        assert_eq!(
            hybrid.past["pv"].try_as_slice_f32(),
            Some([6., 9.].as_slice())
        );
        assert_eq!(
            hybrid.past["pv2"].try_as_slice_f32(),
            Some([3., 6., 9.].as_slice())
        );
        assert_eq!(step(&mut hybrid, 3, &[12., 15.])?.last(), expected.last());
        assert_eq!(
            hybrid.past["pv2"].try_as_slice_f32(),
            Some([3., 6., 9., 12., 15.].as_slice())
        );
        Ok(())
    }

    #[test]
    fn prefix_window_native_restore_matches_dense_and_refuses_exposed_history() -> Result<()> {
        use onnx_genai_mobius::builder::{GraphBuilder, Input, Limits};
        use onnx_runtime_ir::{Attribute, DataType};
        let (_, mut abi, _, _) = compact_gqa_fixture();
        abi.position_ids_input = Some("positions".into());
        abi.state_pairs = Some(vec![onnx_genai_metadata::LoopStatePair {
            input: "history".into(),
            output: "next_history".into(),
        }]);
        use onnx_genai_metadata::{
            LiteralValue, ShapeRecurrence, StateKind, StateUpdate, TensorDimension,
        };
        let mut history_group = abi.state_groups[0].clone();
        history_group.name = "history".into();
        history_group.kind = StateKind::Recurrent;
        history_group.sequence_axis = None;
        history_group.layout = "explicit".into();
        history_group.update = Some(StateUpdate::Replace);
        history_group.ports.truncate(1);
        let port = &mut history_group.ports[0];
        port.input = "history".into();
        port.output = "next_history".into();
        port.layer = None;
        port.contract.dtype = "int32".into();
        port.contract.shape = vec![TensorDimension::Fixed(1), TensorDimension::Any];
        port.maximum_extent = Some(64);
        port.recurrence = ShapeRecurrence::Bounded {
            axis: 1,
            max: String::new(),
        };
        let seed = port.initializer.as_mut().unwrap();
        seed.contract = port.contract.clone();
        seed.contract.shape[1] = TensorDimension::Fixed(0);
        seed.value = LiteralValue::Elements(vec![]);
        abi.state_groups.push(history_group);
        let mut builder = GraphBuilder::new(Limits {
            max_nodes: 100,
            max_inline_bytes: 4096,
        });
        let past = builder.symbol("past")?;
        let q = builder.input("q", DataType::Float32, vec![1.into(), 2.into(), 1.into()])?;
        let k = builder.input("k", DataType::Float32, vec![1.into(), 2.into(), 1.into()])?;
        let v = builder.input("v", DataType::Float32, vec![1.into(), 2.into(), 1.into()])?;
        let pk = builder.input(
            "pk",
            DataType::Float32,
            vec![1.into(), 1.into(), past, 1.into()],
        )?;
        let pv = builder.input(
            "pv",
            DataType::Float32,
            vec![1.into(), 1.into(), past, 1.into()],
        )?;
        let positions = builder.input("positions", DataType::Int32, vec![1.into(), 2.into()])?;
        let history = builder.input("history", DataType::Int32, vec![1.into(), past])?;
        let mut ops = builder.ops();
        let history = ops.onnx(
            "Concat",
            &[(&history).into(), (&positions).into()],
            &[("axis", Attribute::Int(1))],
        )?;
        let query = ops.cast(&positions, DataType::Int64)?;
        let keys = ops.cast(&history, DataType::Int64)?;
        let query = ops.onnx("Unsqueeze", &[(&query).into(), Input::Ints(&[1, 3])], &[])?;
        let keys = ops.onnx("Unsqueeze", &[(&keys).into(), Input::Ints(&[1, 2])], &[])?;
        let lower = ops.onnx("Sub", &[(&query).into(), Input::I64(3)], &[])?;
        let local = ops.onnx("Greater", &[(&keys).into(), (&lower).into()], &[])?;
        let prefix = ops.onnx("Less", &[(&keys).into(), Input::I64(2)], &[])?;
        let union = ops.onnx("Or", &[(&prefix).into(), (&local).into()], &[])?;
        let causal = ops.onnx("LessOrEqual", &[(&keys).into(), (&query).into()], &[])?;
        let mask = ops.onnx("And", &[(&union).into(), (&causal).into()], &[])?;
        let outputs = ops.onnx_multi(
            "Attention",
            3,
            &[
                (&q).into(),
                (&k).into(),
                (&v).into(),
                (&mask).into(),
                (&pk).into(),
                (&pv).into(),
            ],
            &[
                ("is_causal", Attribute::Int(0)),
                ("q_num_heads", Attribute::Int(1)),
                ("kv_num_heads", Attribute::Int(1)),
            ],
        )?;
        for (name, value) in ["y", "ck", "cv"].into_iter().zip(&outputs) {
            builder.output(name, value)?;
        }
        builder.output("next_history", &history)?;
        let mut graph = builder.finish()?;
        let attention = graph
            .nodes()
            .values()
            .find(|node| node.op_type == "Attention")
            .unwrap()
            .id();
        let proof = super::super::prefix_window::prove(&graph, &abi, graph.node(attention))?;
        assert_eq!((proof.prefix, proof.window), (2, 3));
        use super::super::{
            NativeDecodeSession,
            sequence_state::{MaterializedPosition, SequenceState},
        };
        use onnx_runtime_session::{InferenceSession, Tensor};
        let session = |g| {
            InferenceSession::builder()
                .model_graph_with_keyed_weights(g, vec![])
                .option("optimization", "basic")
                .build()
                .context("build the prefix-window parity fixture")
        };
        let mut compact = NativeDecodeSession::from_session_with_io(session(graph.clone())?, &abi)?;
        assert!(compact.prefix_window.is_some());
        let mut dense_abi = abi.clone();
        dense_abi.kv_ownership = None;
        let mut dense =
            NativeDecodeSession::from_session_with_io(session(graph.clone())?, &dense_abi)?;
        assert!(dense.prefix_window.is_none());
        let step =
            |decoder: &mut NativeDecodeSession, cursor: usize, positions: [i32; 2]| -> Result<_> {
                let values = [cursor as f32 + 1., cursor as f32 + 2.];
                decoder.decode_next_logits_with_step_inputs(
                    &[],
                    cursor,
                    &[
                        ("q".into(), Tensor::from_f32(&[1, 2, 1], &[0.; 2])?),
                        ("k".into(), Tensor::from_f32(&[1, 2, 1], &[0.; 2])?),
                        ("v".into(), Tensor::from_f32(&[1, 2, 1], &values)?),
                        (
                            "positions".into(),
                            Tensor::from_raw(
                                DataType::Int32,
                                vec![1, 2],
                                &positions
                                    .into_iter()
                                    .flat_map(i32::to_le_bytes)
                                    .collect::<Vec<_>>(),
                            )?,
                        ),
                    ],
                )
            };
        for cursor in [0, 2, 4] {
            let p = [cursor as i32, cursor as i32 + 1];
            assert_eq!(
                step(&mut compact, cursor, p)?.last(),
                step(&mut dense, cursor, p)?.last()
            );
        }
        assert_eq!(
            compact.past["pv"].try_as_slice_f32(),
            Some([1., 2., 5., 6.].as_slice())
        );
        let checkpoint = SequenceState::capture(
            &mut compact,
            crate::TokenIds::copy_from(
                crate::ProcessorAllocationScope::standalone(64),
                &[0; 6],
                crate::ProcessorAllocationRole::History,
            )?,
        )?;
        let expected = step(&mut dense, 6, [6, 7])?;
        assert_eq!(step(&mut compact, 6, [6, 7])?.last(), expected.last());
        checkpoint.restore_for_continuation(&mut compact, MaterializedPosition(6), &[0; 7])?;
        assert_eq!(
            compact.past["history"].try_as_host_bytes()?,
            [0i32, 1, 4, 5]
                .into_iter()
                .flat_map(i32::to_le_bytes)
                .collect::<Vec<_>>(),
        );
        assert!(step(&mut compact, 6, [7, 8]).is_err());
        assert_eq!(compact.current_len(), 6);
        assert_eq!(
            compact.past["pv"].try_as_slice_f32(),
            Some([1., 2., 5., 6.].as_slice())
        );
        assert_eq!(step(&mut compact, 6, [6, 7])?.last(), expected.last());
        let causal = graph
            .nodes()
            .values()
            .find(|node| node.op_type == "LessOrEqual")
            .unwrap();
        graph.add_output(causal.inputs()[0].unwrap());
        let error = super::super::prefix_window::prove(&graph, &abi, graph.node(attention))
            .err()
            .context("exposed history view was accepted")?;
        assert!(error.to_string().contains("shared, exposed or captured"));
        assert!(super::super::prefix_window::Binding::resolve(&graph, &abi).is_none());
        Ok(())
    }

    #[test]
    fn pinned_host_rollover_replays_exact_cut_across_overlap_and_eviction() -> Result<()> {
        use onnx_runtime_session::{InferenceSession, Tensor};
        let (graph, abi, _, _) = compact_gqa_fixture();
        let graph = CompactGqaBinding::lower_admitted_compact_gqa(&graph, &abi)?
            .context("allocator fixture was not admitted")?;
        let session = InferenceSession::from_graph(graph)?;
        let allocator = session.host_tensor_allocator()?;
        let tensor = |values: &[f32]| {
            Tensor::from_f32(&[1, 1, values.len(), 1], values)
                .context("build the pinned Host rollover fixture input")
        };
        let empty = tensor(&[])?;
        let first = tensor(&[0., 1., 2.])?;
        let checkpoint = stage_retained_host_rows(&allocator, &empty, &first, 0, 2, 2)?;
        assert_eq!(checkpoint.try_as_slice_f32(), Some([0., 1., 2.].as_slice()));
        let chunk = tensor(&[3., 4., 5.])?;
        let advanced = stage_retained_host_rows(&allocator, &checkpoint, &chunk, 3, 2, 2)?;
        assert_eq!(
            advanced.try_as_slice_f32(),
            Some([0., 1., 4., 5.].as_slice())
        );
        let next = tensor(&[6.])?;
        assert!(stage_retained_host_rows(&allocator, &checkpoint, &next, 6, 2, 2).is_err());
        assert_eq!(checkpoint.try_as_slice_f32(), Some([0., 1., 2.].as_slice()));
        let replay = stage_retained_host_rows(&allocator, &checkpoint, &chunk, 3, 2, 2)?;
        let result = stage_retained_host_rows(&allocator, &replay, &next, 6, 2, 2)?;
        assert_eq!(result.try_as_slice_f32(), Some([0., 1., 5., 6.].as_slice()));
        Ok(())
    }

    #[test]
    fn steady_decode_allocates_zero_present_buffers() {
        let _serial = serial();
        // The decisive Tier-B invariant: the paged decode step performs no fresh
        // present K/V allocation, while the flat path performs exactly one per
        // step. Asserted via the shared `GQA_PRESENT_ALLOCATIONS` counter.
        let c = cfg(4, 2, 8);
        let d = c.head_dim;
        let nkv = c.num_kv_heads;
        let steps = 16;
        let page_size = 4;

        let mut rng = Lcg(0xDEADBEEF);
        let mut cache = make_cache(&c, page_size, steps + 1);
        let seq = cache.create_sequence();

        let before = gqa_present_allocations();
        for step in 0..steps {
            let q = rng.fill(c.num_heads * d);
            let k = rng.fill(nkv * d);
            let v = rng.fill(nkv * d);
            let mut out = vec![0.0f32; c.num_heads * d];
            paged_gqa_decode_step(&mut cache, seq, &c, &q, &k, &v, 1, step, &mut out)
                .expect("paged decode step");
        }
        assert_eq!(
            gqa_present_allocations(),
            before,
            "paged decode must not allocate any present buffer across {steps} steps"
        );

        // The flat reference, by contrast, allocates exactly one present buffer
        // per step — proving the counter actually observes present allocations.
        let mut past_k: Vec<f32> = Vec::new();
        let mut past_v: Vec<f32> = Vec::new();
        let before_flat = gqa_present_allocations();
        for step in 0..steps {
            let q = rng.fill(c.num_heads * d);
            let k = rng.fill(nkv * d);
            let v = rng.fill(nkv * d);
            let mut out = vec![0.0f32; c.num_heads * d];
            let (pk, pv) =
                flat_gqa_decode_step(&c, &q, &k, &v, &past_k, &past_v, 1, step, &mut out);
            past_k = pk;
            past_v = pv;
        }
        assert_eq!(
            gqa_present_allocations() - before_flat,
            steps as u64,
            "flat reference must allocate one present buffer per step"
        );
    }
}
