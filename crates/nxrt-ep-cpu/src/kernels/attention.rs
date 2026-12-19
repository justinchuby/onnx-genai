//! Standard `ai.onnx::Attention` (opset 23–26): scaled dot-product attention
//! (SDPA) with multi-head / grouped-query head sharing, an optional additive or
//! boolean attention mask, causal masking, and an in-op KV cache
//! (`past_key`/`past_value` → `present_key`/`present_value`).
//!
//! This is the *standard* ONNX operator, distinct from the private
//! `com.microsoft::FusedAttention` fusion node (see [`super::fused_attention`]),
//! which only reproduces the plain `MatMul → scale → [+mask] → Softmax →
//! MatMul` core the optimizer fuses. Standard `Attention` is a richer op: it
//! reshapes 3D `(batch, seq, hidden)` inputs into heads, supports GQA/MQA head
//! sharing, concatenates a past KV cache, offset-aware causal masking, softcap,
//! and emits up to four outputs (`Y`, `present_key`, `present_value`,
//! `qk_matmul_output`).
//!
//! ## Semantics (per the spec's applied pattern)
//!
//! ```text
//! scores = (Q·√scale) · (K·√scale)ᵀ      # √scale folded into each operand so
//!                                        # extreme magnitudes don't overflow;
//!                                        # scale defaults to 1/sqrt(head_size)
//! scores = softcap · tanh(scores/softcap)  # only when softcap != 0
//! scores = scores + attn_bias            # attn_mask (add/-inf) and causal mask
//! probs  = softmax(scores, axis=-1)      # numerically stable; fully-masked → 0
//! Y      = probs · V
//! ```
//!
//! ## Versioning
//!
//! `Attention` was added at opset 23 and revised at opsets 24 and 25:
//!
//! * `nonpad_kv_seqlen` (7th input) — an external-cache per-batch valid-token
//!   count — is honored for v24+ and rejected for v23 (it did not exist there).
//! * Inclusive left/right sliding windows are supported from v25.
//!
//! `qk_matmul_output_mode` has the same meaning in each revision: `0` = raw QK, `1` = after
//! softcap (before mask), `2` = after mask+softcap, `3` = after softmax.
//!
//! ## Supported vs. unimplemented
//!
//! * Arithmetic/softmax use f32. The private storage-aware lowering retains
//!   Float32 Q/Y and independently typed Float32/Float16/BFloat16 K/V without
//!   changing the standard operator's type contract.
//! * `qk_matmul_output_mode`: modes **0, 1, 2, 3** implemented per spec; any
//!   other value errors.

use nxrt_ep_api::{
    EpError, Kernel, KernelFactory, OutputMetadata, Result, TensorMetadata, TensorMut, TensorView,
    WorkspacePreparation, WorkspaceRequirement, WorkspaceView,
    attention_window::{AttentionWindow, validate_attention_head_attributes},
};
use nxrt_ir::storage_attention::Metadata as StorageMetadata;
use nxrt_ir::{DataType, Node};
use std::borrow::Cow;

use super::check_arity;
use super::sdpa::{
    AttnBias, DenseOutput, NoBias, NoMask, QkCapture, QkCaptureStage, ScaleMode, SdpaConfig,
    SdpaTensors, StoragePlan, StorageTensors, can_use_f16_direct_bshd_avx512,
    can_use_f16_gqa_outer_avx512, sdpa_f32_into, sdpa_f32_windowed, sdpa_storage_uninit,
};
use crate::dtype::{to_dense_f32_widen, write_dense_f32_narrow};

pub(super) mod storage;
#[cfg(test)]
mod storage_tests;

/// f32 standard-`Attention` kernel carrying the resolved attributes.
pub struct AttentionKernel {
    /// Explicit score scale; `None` → default `1/sqrt(head_size)`.
    scale: Option<f32>,
    is_causal: bool,
    window: AttentionWindow,
    q_num_heads: Option<usize>,
    kv_num_heads: Option<usize>,
    qk_matmul_output_mode: i64,
    /// Softcap value; `0.0` disables it.
    softcap: f32,
    /// The registered schema revision this kernel serves (23, 24 or 25).
    /// Controls `nonpad_kv_seqlen` acceptance (opset 24+ only).
    since_version: u32,
    storage: Option<StorageMetadata>,
}

/// Factory for [`AttentionKernel`], reading the standard-`Attention` attributes.
/// `since_version` selects the opset semantics.
pub struct AttentionFactory {
    pub since_version: u32,
}

/// Why this kernel cannot run a given `ai.onnx::Attention` node, if it cannot.
///
/// Answered at *claim* time: a rejection raised in the factory instead arrives
/// after ORT has compiled the node onto this EP and is a hard session failure
/// that no fallback recovers from. Implemented by running the factory's own
/// attribute parse, so the two cannot disagree.
fn unsupported_reason(node: &Node, opset: u64, q_rank: Option<usize>) -> Option<String> {
    attributes_from_node(node, opset as u32, q_rank)
        .err()
        .map(|e| e.to_string())
}

fn attributes_from_node(
    node: &Node,
    since_version: u32,
    q_rank: Option<usize>,
) -> Result<AttentionKernel> {
    validate_attention_head_attributes(
        u64::from(since_version),
        q_rank,
        node.attr("q_num_heads").is_some(),
        node.attr("kv_num_heads").is_some(),
    )?;
    // Defensive, not load-bearing: ORT does not stamp this attribute (a
    // real session was instrumented to confirm it arrives absent). But both
    // ORT's kernels and ours read an explicit `scale = 0` as "use
    // 1/sqrt(head_size)" rather than literally, so a zero taken at face
    // value would zero every score silently. `> 0` is deliberately broader
    // than ORT's `== 0`, since a negative scale is meaningless.
    let scale = node
        .attr("scale")
        .and_then(|a| a.as_float())
        .filter(|s| *s > 0.0);
    let is_causal = node.attr("is_causal").and_then(|a| a.as_int()).unwrap_or(0) != 0;
    let q_num_heads = node
        .attr("q_num_heads")
        .and_then(|a| a.as_int())
        .map(|v| v as usize);
    let kv_num_heads = node
        .attr("kv_num_heads")
        .and_then(|a| a.as_int())
        .map(|v| v as usize);
    let qk_matmul_output_mode = node
        .attr("qk_matmul_output_mode")
        .and_then(|a| a.as_int())
        .unwrap_or(0);
    let softcap = node
        .attr("softcap")
        .and_then(|a| a.as_float())
        .unwrap_or(0.0);
    if !(0..=3).contains(&qk_matmul_output_mode) {
        return Err(EpError::KernelFailed(format!(
            "Attention: qk_matmul_output_mode {qk_matmul_output_mode} is not supported \
                 (only 0, 1, 2, 3 are implemented)"
        )));
    }
    Ok(AttentionKernel {
        scale,
        is_causal,
        window: AttentionWindow::from_node(node, u64::from(since_version))?,
        q_num_heads,
        kv_num_heads,
        qk_matmul_output_mode,
        softcap,
        since_version,
        storage: None,
    })
}

pub struct StorageAttentionFactory;

impl KernelFactory for StorageAttentionFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        shapes: &[nxrt_ir::Shape],
        input_dtypes: &[DataType],
    ) -> Option<String> {
        let metadata = match StorageMetadata::from_node(node) {
            Ok(metadata) => metadata,
            Err(reason) => return Some(reason),
        };
        if let Some(reason) = unsupported_reason(
            node,
            u64::from(metadata.source_opset),
            shapes.first().map(Vec::len),
        ) {
            return Some(reason);
        }
        nxrt_ir::storage_attention::validate_input_types(node, |index| {
            input_dtypes.get(index).copied()
        })
        .err()
    }

    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        let metadata = StorageMetadata::from_node(node).map_err(EpError::KernelFailed)?;
        let mut kernel = attributes_from_node(
            node,
            metadata.source_opset,
            input_shapes.first().map(Vec::len),
        )?;
        kernel.storage = Some(metadata);
        Ok(Box::new(kernel))
    }
}

impl KernelFactory for AttentionFactory {
    fn unsupported_reason(
        &self,
        node: &Node,
        _opset: u64,
        shapes: &[nxrt_ir::Shape],
        _input_dtypes: &[nxrt_ir::DataType],
    ) -> Option<String> {
        unsupported_reason(
            node,
            u64::from(self.since_version),
            shapes.first().map(Vec::len),
        )
    }

    fn create(&self, node: &Node, input_shapes: &[Vec<usize>]) -> Result<Box<dyn Kernel>> {
        Ok(Box::new(attributes_from_node(
            node,
            self.since_version,
            input_shapes.first().map(Vec::len),
        )?))
    }
}

#[cfg(test)]
#[test]
fn attention25_rejects_head_attributes_for_rank_four() {
    let mut node = Node::new(nxrt_ir::NodeId(0), "Attention", vec![], vec![]);
    let shapes = [vec![1, 1, 1, 1]];
    for attr in ["q_num_heads", "kv_num_heads"] {
        node.attributes
            .insert(attr.into(), nxrt_ir::Attribute::Int(1));
        assert!(
            AttentionFactory { since_version: 24 }
                .create(&node, &shapes)
                .is_ok()
        );
        assert!(
            AttentionFactory { since_version: 25 }
                .create(&node, &shapes)
                .is_err()
        );
        assert!(
            unsupported_reason(&node, 25, Some(4))
                .unwrap()
                .contains("not valid for 4D Q")
        );
        assert!(unsupported_reason(&node, 25, Some(3)).is_none());
        node.attributes.clear();
    }
}

/// `[batch, heads, seq, dim]` dense f32 buffer with its resolved dims.
struct Bhsd<'a> {
    data: Cow<'a, [f32]>,
    batch: usize,
    heads: usize,
    seq: usize,
    dim: usize,
}

#[allow(
    clippy::large_enum_variant,
    reason = "Keep borrowed KV views on the stack, avoiding a decode-path allocation"
)]
enum AttentionKv<'a> {
    Dense {
        key: Bhsd<'a>,
        value: Bhsd<'a>,
    },
    Storage {
        key: storage::Cache<'a>,
        value: storage::Cache<'a>,
        compute: nxrt_ir::storage_attention::KvComputePrecision,
    },
}

impl<'a> AttentionKv<'a> {
    fn new(
        key: &'a TensorView<'_>,
        value: &'a TensorView<'_>,
        past: Option<(&'a TensorView<'_>, &'a TensorView<'_>)>,
        heads: Option<usize>,
        metadata: Option<StorageMetadata>,
    ) -> Result<(Self, usize)> {
        if let Some(metadata) = metadata {
            let key = storage::Cache::new(key, past.map(|pair| pair.0), "K", heads)?;
            let value = storage::Cache::new(value, past.map(|pair| pair.1), "V", heads)?;
            let past_seq = key.past_seq();
            if past_seq != value.past_seq() {
                return Err(EpError::KernelFailed(
                    "StorageAttention: past K/V sequence lengths differ; bind paired histories from the same conversation step".into(),
                ));
            }
            return Ok((
                Self::Storage {
                    key,
                    value,
                    compute: metadata.compute,
                },
                past_seq,
            ));
        }
        let key = to_bhsd(key, "K", heads)?;
        let value = to_bhsd(value, "V", heads)?;
        let past_key = past
            .map(|pair| to_bhsd(pair.0, "past_key", heads))
            .transpose()?;
        let past_value = past
            .map(|pair| to_bhsd(pair.1, "past_value", heads))
            .transpose()?;
        let past_seq = past_key.as_ref().map_or(0, |past| past.seq);
        Ok((
            Self::Dense {
                key: concat_cache(past_key.as_ref(), key, "key")?,
                value: concat_cache(past_value.as_ref(), value, "value")?,
            },
            past_seq,
        ))
    }

    fn shapes(&self) -> ([usize; 4], [usize; 4]) {
        match self {
            Self::Dense { key, value } => (
                [key.batch, key.heads, key.seq, key.dim],
                [value.batch, value.heads, value.seq, value.dim],
            ),
            Self::Storage { key, value, .. } => (key.shape(), value.shape()),
        }
    }

    fn write_present(self, outputs: &mut [TensorMut<'_>]) -> Result<()> {
        match self {
            Self::Dense { key, value } => {
                if outputs.len() >= 2 {
                    // A present output may overlap either input. Snapshot both
                    // live sources before the first write. Joined buffers move.
                    let key = key.data.into_owned();
                    let value = (outputs.len() >= 3).then(|| value.data.into_owned());
                    write_dense_f32_narrow("Attention", &mut outputs[1], &key)?;
                    if let Some(value) = value {
                        write_dense_f32_narrow("Attention", &mut outputs[2], &value)?;
                    }
                }
            }
            Self::Storage { key, value, .. } => {
                if outputs.len() >= 2 {
                    key.write_present(&mut outputs[1])?;
                }
                if outputs.len() >= 3 {
                    value.write_present(&mut outputs[2])?;
                }
            }
        }
        Ok(())
    }
}

struct QView<'a> {
    data: std::borrow::Cow<'a, [f32]>,
    /// True when `data` is still in rank-3 BSHD `[batch, seq, heads, dim]`
    /// layout (only possible for rank-3 inputs with `seq > 1`).
    bshd: bool,
    batch: usize,
    heads: usize,
    seq: usize,
    dim: usize,
}

/// Zero-copy borrowed (for contiguous rank-4 or rank-3 Host Float32) view for Q.
/// For rank-3 `seq == 1`, `[batch, 1, heads * dim]` is already layout-identical
/// to `[batch, heads, 1, dim]`; for rank-3 `seq > 1`, `bshd` is set to `true`
/// so callers that natively consume BSHD avoid a 4 MB per-layer allocation and
/// transpose, while BHSD-only callers transpose lazily via [`transpose_bshd_to_bhsd`].
fn q_to_view<'a>(view: &'a TensorView<'_>, num_heads: Option<usize>) -> Result<QView<'a>> {
    let shape = view.shape;
    match shape.len() {
        4 => {
            let (batch, heads, seq, dim) = (shape[0], shape[1], shape[2], shape[3]);
            let data = to_dense_f32_widen("Attention", view)?;
            Ok(QView {
                data,
                bshd: false,
                batch,
                heads,
                seq,
                dim,
            })
        }
        3 => {
            let heads = num_heads.ok_or_else(|| {
                EpError::KernelFailed(
                    "Attention: 3D Q input requires the corresponding q_num_heads attribute".into(),
                )
            })?;
            if heads == 0 {
                return Err(EpError::KernelFailed(
                    "Attention: Q num_heads must be > 0".into(),
                ));
            }
            let (batch, seq, hidden) = (shape[0], shape[1], shape[2]);
            if hidden % heads != 0 {
                return Err(EpError::KernelFailed(format!(
                    "Attention: 3D Q hidden size {hidden} is not divisible by num_heads {heads}"
                )));
            }
            let dim = hidden / heads;
            let data = to_dense_f32_widen("Attention", view)?;
            Ok(QView {
                data,
                bshd: seq > 1 && heads > 1,
                batch,
                heads,
                seq,
                dim,
            })
        }
        other => Err(EpError::KernelFailed(format!(
            "Attention: Q must be rank 3 or 4, got rank {other}"
        ))),
    }
}

fn transpose_bshd_to_bhsd(
    src: &[f32],
    batch: usize,
    heads: usize,
    seq: usize,
    dim: usize,
) -> Vec<f32> {
    let mut data = vec![0.0f32; batch * heads * seq * dim];
    for b in 0..batch {
        for s in 0..seq {
            let src_row = (b * seq + s) * heads * dim;
            for h in 0..heads {
                let dst_off = ((b * heads + h) * seq + s) * dim;
                data[dst_off..dst_off + dim]
                    .copy_from_slice(&src[src_row + h * dim..src_row + (h + 1) * dim]);
            }
        }
    }
    data
}

/// Borrow or materialize a K/V input as a dense `[batch, heads, seq, dim]` f32 buffer.
///
/// A 4D input `(batch, heads, seq, dim)` is read as-is. A 3D input
/// `(batch, seq, heads·dim)` is reshaped to `(batch, seq, heads, dim)` and
/// transposed to `(batch, heads, seq, dim)`; `num_heads` (from the
/// `q_num_heads`/`kv_num_heads` attributes) is required and must divide the
/// hidden size.
fn to_bhsd<'a>(view: &'a TensorView, name: &str, num_heads: Option<usize>) -> Result<Bhsd<'a>> {
    let shape = view.shape;
    match shape.len() {
        4 => {
            let (batch, heads, seq, dim) = (shape[0], shape[1], shape[2], shape[3]);
            let data = to_dense_f32_widen("Attention", view)?;
            Ok(Bhsd {
                data,
                batch,
                heads,
                seq,
                dim,
            })
        }
        3 => {
            let heads = num_heads.ok_or_else(|| {
                EpError::KernelFailed(format!(
                    "Attention: 3D {name} input requires the corresponding \
                     q_num_heads/kv_num_heads attribute"
                ))
            })?;
            if heads == 0 {
                return Err(EpError::KernelFailed(format!(
                    "Attention: {name} num_heads must be > 0"
                )));
            }
            let (batch, seq, hidden) = (shape[0], shape[1], shape[2]);
            if hidden % heads != 0 {
                return Err(EpError::KernelFailed(format!(
                    "Attention: 3D {name} hidden size {hidden} is not divisible by num_heads \
                     {heads}"
                )));
            }
            let dim = hidden / heads;
            let src = to_dense_f32_widen("Attention", view)?;
            let data = if seq > 1 && heads > 1 {
                Cow::Owned(transpose_bshd_to_bhsd(&src, batch, heads, seq, dim))
            } else {
                src
            };
            Ok(Bhsd {
                data,
                batch,
                heads,
                seq,
                dim,
            })
        }
        other => Err(EpError::KernelFailed(format!(
            "Attention: {name} must be rank 3 or 4, got rank {other}"
        ))),
    }
}

/// Concatenate an optional past cache `[batch, heads, past_seq, dim]` in front
/// of `cur` `[batch, heads, cur_seq, dim]` along the sequence axis, returning
/// the present cache `[batch, heads, past_seq+cur_seq, dim]`.
fn concat_cache<'a>(past: Option<&Bhsd<'_>>, cur: Bhsd<'a>, name: &str) -> Result<Bhsd<'a>> {
    let Some(past) = past else {
        return Ok(cur);
    };
    if past.batch != cur.batch || past.heads != cur.heads || past.dim != cur.dim {
        return Err(EpError::KernelFailed(format!(
            "Attention: past_{name} dims (b={},h={},d={}) incompatible with current \
             (b={},h={},d={})",
            past.batch, past.heads, past.dim, cur.batch, cur.heads, cur.dim
        )));
    }
    let (batch, heads, dim) = (cur.batch, cur.heads, cur.dim);
    let total = past.seq + cur.seq;
    let mut data = vec![0.0f32; batch * heads * total * dim];
    let plane = total * dim;
    if plane == 0 || batch == 0 || heads == 0 {
        return Ok(Bhsd {
            data: Cow::Owned(data),
            batch,
            heads,
            seq: total,
            dim,
        });
    }

    // `at()` is `((b * heads + h) * seq + s) * dim + d`, so for a fixed
    // `bh = b * heads + h` the past and current sources are each one contiguous
    // run, and they land back to back in the destination plane. The concat is
    // therefore two memcpys per plane, not the element-at-a-time scatter this
    // used to do -- that walked `d` outermost and wrote with stride `dim`,
    // touching a fresh cache line per store on decode shapes.
    let past_plane = past.seq * dim;
    let cur_plane = cur.seq * dim;
    for (bh, out) in data.chunks_mut(plane).enumerate() {
        let (head, tail) = out.split_at_mut(past_plane);
        head.copy_from_slice(&past.data[bh * past_plane..bh * past_plane + past_plane]);
        tail.copy_from_slice(&cur.data[bh * cur_plane..bh * cur_plane + cur_plane]);
    }

    Ok(Bhsd {
        data: Cow::Owned(data),
        batch,
        heads,
        seq: total,
        dim,
    })
}

/// A resolved attention mask, materialized to a broadcastable
/// `[batch, q_heads, q_seq, total_seq]` bias generator.
enum Mask<'a> {
    None,
    /// Float mask (added to scores). Stored dense over its own shape with the
    /// leading dims to broadcast.
    Float {
        data: Cow<'a, [f32]>,
        shape: &'a [usize],
    },
    /// Boolean mask (`true` = keep). `false` positions contribute `-inf`.
    Bool {
        data: Cow<'a, [u8]>,
        shape: &'a [usize],
    },
}

impl Mask<'_> {
    /// The additive bias for logical index `(b, h, i, j)`; masked-out positions
    /// (bool `false`, or `j` past a short mask's last dim) yield `-inf`. A
    /// rank-0 (scalar) mask broadcasts to every score position.
    fn bias(&self, b: usize, h: usize, i: usize, j: usize, total_seq: usize) -> f32 {
        match self {
            Mask::None => 0.0,
            Mask::Float { data, shape } => Self::lookup_f32(data, shape, b, h, i, j, total_seq),
            Mask::Bool { data, shape } => {
                // A last dim shorter than total_seq is padded with -inf; a
                // rank-0 scalar mask has no last dim and applies everywhere.
                if !shape.is_empty() {
                    let last = shape[shape.len() - 1];
                    if j >= last && last < total_seq {
                        return f32::NEG_INFINITY;
                    }
                }
                if Self::lookup_bool(data, shape, b, h, i, j) {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            }
        }
    }

    fn lookup_f32(
        data: &[f32],
        shape: &[usize],
        b: usize,
        h: usize,
        i: usize,
        j: usize,
        total_seq: usize,
    ) -> f32 {
        if !shape.is_empty() {
            let last = shape[shape.len() - 1];
            if j >= last && last < total_seq {
                return f32::NEG_INFINITY;
            }
        }
        data[Self::offset(shape, b, h, i, j)]
    }

    fn lookup_bool(data: &[u8], shape: &[usize], b: usize, h: usize, i: usize, j: usize) -> bool {
        data[Self::offset(shape, b, h, i, j)] != 0
    }

    /// Row-major offset into a mask broadcastable to `[b, h, i, j]`. The mask
    /// may have rank 1..=4; missing leading dims broadcast, and any size-1 dim
    /// broadcasts.
    fn offset(shape: &[usize], b: usize, h: usize, i: usize, j: usize) -> usize {
        let full = [b, h, i, j];
        let rank = shape.len();
        let mut off = 0usize;
        for (k, &dim) in shape.iter().enumerate() {
            // Align the mask's trailing axes with [b, h, i, j].
            let logical = full[4 - rank + k];
            let idx = if dim == 1 { 0 } else { logical };
            off = off * dim + idx;
        }
        off
    }
}

/// Combines `ai.onnx::Attention`'s stage-3 masking — per-batch padding
/// frontier, offset-aware causal frontier, and the additive/boolean
/// `attn_mask` — into the shared core's [`AttnBias`] hook. Its `at` mirrors the
/// original kernel's per-`(b, qh, i, j)` branch exactly: a padded or
/// causally-masked position returns `-inf` (added to the finite scaled score,
/// which is equivalent to overwriting it), otherwise it returns the resolved
/// `attn_mask` bias. This lets the core apply masking additively with
/// `cfg.causal = false`, reproducing the standalone loop bit-for-bit.
struct AttnMaskBias<'a> {
    mask: &'a Mask<'a>,
    is_causal: bool,
    total_seq: usize,
    /// Per-batch causal offset: query `i` attends key `j` iff `j <= i + offset`.
    offsets: &'a [i64],
    /// Per-batch padding frontier: keys at `j >= limit` are masked regardless
    /// of causality. `None` when there is no external-cache padding.
    pad_limits: &'a [Option<i64>],
}

impl AttnBias for AttnMaskBias<'_> {
    #[inline]
    fn at(&self, b: usize, head: usize, i: usize, j: usize) -> f32 {
        if let Some(limit) = self.pad_limits[b]
            && (j as i64) >= limit
        {
            return f32::NEG_INFINITY;
        }
        if self.is_causal && (j as i64) > i as i64 + self.offsets[b] {
            return f32::NEG_INFINITY;
        }
        self.mask.bias(b, head, i, j, self.total_seq)
    }

    fn key_prefix(&self, capacity: usize, queries: std::ops::Range<usize>) -> usize {
        let Mask::Bool { data, shape } = self.mask else {
            return capacity;
        };
        let Some(&width) = shape.last() else {
            return capacity;
        };
        if width == 0 {
            return 0;
        }
        // Broadcast repeats entire rows. Scan each stored row just once
        // and retain holes for the regular bias epilogue. A causal mask
        // usually has the widest visible prefix in the final row.
        let limit = width.min(capacity);
        let mut end = 0;
        let height = shape.iter().rev().nth(1).copied().unwrap_or(1);
        if height == 0 || (height != 1 && queries.end > height) {
            return capacity;
        }
        let range = if height == 1 { 0..1 } else { queries };
        for row in data.chunks_exact(height * width).flat_map(|plane| {
            plane[range.start * width..range.end * width]
                .chunks_exact(width)
                .rev()
        }) {
            // Compare 64 bytes at a time over long stretches of padding.
            let mut suffix = &row[end..limit];
            while let Some((rest, chunk)) = suffix.split_last_chunk::<64>()
                && *chunk == [0; 64]
            {
                suffix = rest;
            }
            if let Some(last) = suffix.iter().rposition(|&x| x != 0) {
                end += last + 1;
                if end == limit {
                    break;
                }
            }
        }
        end
    }

    #[cfg(any(target_os = "macos", target_os = "ios", test))]
    fn add_row(&self, b: usize, head: usize, i: usize, row: &mut [f32]) {
        debug_assert!(row.len() <= self.total_seq);
        let mut end = row.len();
        if let Some(limit) = self.pad_limits[b] {
            end = end.min(limit.max(0) as usize);
        }
        if self.is_causal {
            let frontier = self.offsets[b].saturating_add(i as i64).saturating_add(1);
            end = end.min(frontier.max(0) as usize);
        }
        let shape = match self.mask {
            Mask::None => &[][..],
            Mask::Float { shape, .. } | Mask::Bool { shape, .. } => *shape,
        };
        // Only rank zero broadcasts across all keys. A short final axis
        // pads the rest with negative infinity, including a length of one.
        if let Some(&len) = shape.last() {
            end = end.min(len);
        }
        let (active, padded) = row.split_at_mut(end);
        for score in padded {
            *score += f32::NEG_INFINITY;
        }
        if active.is_empty() {
            return;
        }
        let base = Mask::offset(shape, b, head, i, 0);
        match self.mask {
            Mask::None => {
                for score in active {
                    *score += 0.0;
                }
            }
            _ if shape.is_empty() => {
                let offset = self.mask.bias(b, head, i, 0, self.total_seq);
                for score in active {
                    *score += offset;
                }
            }
            Mask::Float { data, .. } => {
                for (score, &offset) in active.iter_mut().zip(&data[base..base + end]) {
                    *score += offset;
                }
            }
            Mask::Bool { data, .. } => {
                for (score, &keep) in active.iter_mut().zip(&data[base..base + end]) {
                    *score += if keep != 0 { 0.0 } else { f32::NEG_INFINITY };
                }
            }
        }
    }
}

struct WindowMaskBias<'a> {
    mask: &'a Mask<'a>,
    total_seq: usize,
    q_seq: usize,
    bounds: &'a [(usize, usize)],
}

impl AttnBias for WindowMaskBias<'_> {
    #[inline]
    fn at(&self, b: usize, head: usize, i: usize, j: usize) -> f32 {
        let (start, end) = self.bounds[b * self.q_seq + i];
        if j >= start && j < end {
            self.mask.bias(b, head, i, j, self.total_seq)
        } else {
            f32::NEG_INFINITY
        }
    }
}

impl AttentionKernel {
    fn storage_plan(&self, inputs: &[TensorMetadata<'_>], capture: bool) -> Result<StoragePlan> {
        if inputs.len() < 3 || inputs[..3].iter().any(|input| !input.present) {
            return Err(EpError::KernelFailed(
                "StorageAttention: workspace preparation requires present Q, K and V metadata; bind all three operands before preparing the operation".into()
            ));
        }
        validate_attention_head_attributes(
            u64::from(self.since_version),
            Some(inputs[0].shape.len()),
            self.q_num_heads.is_some(),
            self.kv_num_heads.is_some(),
        )?;
        let q = storage::tensor_shape(inputs[0].shape, "Q", self.q_num_heads)?.0;
        let has_key = inputs.get(4).is_some_and(|input| input.present);
        let has_value = inputs.get(5).is_some_and(|input| input.present);
        if has_key != has_value {
            return Err(EpError::KernelFailed(
                "StorageAttention: past_key/past_value metadata must be paired; bind both caches or omit both before workspace preparation".into()
            ));
        }
        let cache_shape = |slot: usize, past: usize, name: &str| {
            let current = storage::tensor_shape(inputs[slot].shape, name, self.kv_num_heads)?.0;
            let previous = if has_key {
                if inputs[slot].dtype != inputs[past].dtype {
                    return Err(EpError::KernelFailed(format!(
                        "StorageAttention: {name} and past cache dtypes {:?}/{:?} differ; retain the configured history dtype before workspace preparation",
                        inputs[slot].dtype, inputs[past].dtype
                    )));
                }
                Some(storage::tensor_shape(inputs[past].shape, name, self.kv_num_heads)?.0)
            } else {
                None
            };
            storage::joined_shape(current, previous, name)
        };
        StoragePlan::new(q, cache_shape(1, 4, "K")?, cache_shape(2, 5, "V")?, capture)
    }

    fn run(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        workspace: Option<WorkspaceView>,
    ) -> Result<()> {
        check_arity("Attention", inputs, outputs, 3, 7, 1)?;
        if self.storage.is_some()
            && (inputs[0].dtype != DataType::Float32 || outputs[0].dtype != DataType::Float32)
        {
            return Err(EpError::KernelFailed(format!(
                "StorageAttention: Q/Y must remain Float32, got {:?}/{:?}; narrow K/V storage without narrowing query arithmetic",
                inputs[0].dtype, outputs[0].dtype
            )));
        }

        let q_rank = inputs[0].shape.len();
        validate_attention_head_attributes(
            u64::from(self.since_version),
            Some(q_rank),
            self.q_num_heads.is_some(),
            self.kv_num_heads.is_some(),
        )?;
        let QView {
            data: mut q_data,
            bshd: mut q_is_bshd,
            batch: q_batch,
            heads: q_heads,
            seq: q_seq,
            dim: head_size,
        } = q_to_view(&inputs[0], self.q_num_heads)?;

        // Optional past KV cache (inputs 4 and 5). They must be used together.
        // Presence is decided by input-slot binding (a null "absent" view for an
        // omitted optional input), NOT by an empty shape — a genuinely present
        // rank-0 tensor also has an empty shape but must not be treated as
        // absent.
        let has_past_key = inputs.len() > 4 && !inputs[4].is_absent();
        let has_past_value = inputs.len() > 5 && !inputs[5].is_absent();
        if has_past_key != has_past_value {
            return Err(EpError::KernelFailed(
                "Attention: past_key and past_value must be provided together".into(),
            ));
        }

        // `nonpad_kv_seqlen` (7th input, opset 24+): per-batch count of valid
        // (non-padding) KV tokens, used when the KV cache lives outside the op.
        // It shifts the causal frontier by `nonpad_kv_seqlen[b] - q_seq` and is
        // mutually exclusive with an in-op past cache.
        let has_nonpad = inputs.len() > 6 && !inputs[6].is_absent();
        if has_nonpad && self.since_version < 24 {
            return Err(EpError::KernelFailed(
                "Attention: the optional `nonpad_kv_seqlen` input was added in opset 24 and is \
                 not valid for opset 23"
                    .into(),
            ));
        }
        if has_nonpad && (has_past_key || has_past_value) {
            return Err(EpError::KernelFailed(
                "Attention: `nonpad_kv_seqlen` must not be used together with past_key/past_value \
                 (external vs. in-op KV cache)"
                    .into(),
            ));
        }
        let nonpad_kv_seqlen: Option<Vec<i64>> = if has_nonpad {
            let seqlen = super::to_dense_i64(&inputs[6])?;
            if seqlen.len() != q_batch {
                return Err(EpError::KernelFailed(format!(
                    "Attention: nonpad_kv_seqlen length {} must equal batch_size {}",
                    seqlen.len(),
                    q_batch
                )));
            }
            Some(seqlen)
        } else {
            None
        };

        // Standard `ai.onnx::Attention` on host Float32 with a persistent
        // fixed-stride / in-place BHSD KV cache binding can run directly on the
        // zero-copy storage path instead of allocating and copying the entire
        // growing KV history into `AttentionKv::Dense` on every decode token.
        // Guard both present outputs' BHSD stride layout and disjointness from
        // current K/V so exotic strided outputs or current-aliasing outputs
        // stay on the general `AttentionKv::Dense` path.
        let is_bhsd_kv_out = |out: &TensorMut<'_>| {
            out.dtype == DataType::Float32
                && out.device.is_host_accessible()
                && out.shape.len() == 4
                && out.strides.len() == 4
                && out.strides[3] == 1
                && out.strides[2] == out.shape[3] as i64
        };
        let host_byte_span =
            |shape: &[usize], strides: &[i64], ptr: *const u8| -> Option<(usize, usize)> {
                if shape.contains(&0) {
                    return Some((ptr as usize, ptr as usize));
                }
                if shape.len() != strides.len() {
                    return None;
                }
                let mut last_elem = 0usize;
                for (&dim, &stride) in shape.iter().zip(strides) {
                    let s = usize::try_from(stride).ok()?;
                    last_elem = last_elem.checked_add((dim - 1).checked_mul(s)?)?;
                }
                let bytes = last_elem.checked_add(1)?.checked_mul(size_of::<f32>())?;
                let start = ptr as usize;
                Some((start, start.checked_add(bytes)?))
            };
        let disjoint_from_cur = |out: &mut TensorMut<'_>, cur: &TensorView<'_>| {
            let (Some((os, oe)), Some((cs, ce))) = (
                host_byte_span(
                    out.shape,
                    out.strides,
                    out.data_ptr_mut::<u8>().cast_const(),
                ),
                host_byte_span(cur.shape, cur.strides, cur.data_ptr::<u8>()),
            ) else {
                return false;
            };
            oe <= cs || ce <= os
        };
        let in_place_f32_kv = self.storage.is_none()
            && has_past_key
            && inputs[0].dtype == DataType::Float32
            && inputs[1].dtype == DataType::Float32
            && inputs[2].dtype == DataType::Float32
            && inputs[4].dtype == DataType::Float32
            && inputs[5].dtype == DataType::Float32
            && outputs[0].dtype == DataType::Float32
            && outputs.len() >= 3
            && inputs[4].device.is_host_accessible()
            && inputs[5].device.is_host_accessible()
            && is_bhsd_kv_out(&outputs[1])
            && is_bhsd_kv_out(&outputs[2])
            && disjoint_from_cur(&mut outputs[1], &inputs[1])
            && disjoint_from_cur(&mut outputs[1], &inputs[2])
            && disjoint_from_cur(&mut outputs[2], &inputs[1])
            && disjoint_from_cur(&mut outputs[2], &inputs[2])
            && (!inputs[4].is_contiguous()
                || !outputs[1].is_contiguous()
                || std::ptr::eq(outputs[1].data_ptr_mut::<u8>(), inputs[4].data_ptr::<u8>()));
        let effective_storage = self.storage.or_else(|| {
            in_place_f32_kv.then_some(StorageMetadata {
                source_opset: self.since_version,
                compute: nxrt_ir::storage_attention::KvComputePrecision::Storage,
            })
        });
        let (operands, past_seq) = AttentionKv::new(
            &inputs[1],
            &inputs[2],
            has_past_key.then(|| (&inputs[4], &inputs[5])),
            self.kv_num_heads,
            effective_storage,
        )?;
        let (
            [key_batch, kv_heads, total_seq, key_dim],
            [value_batch, value_heads, value_seq, v_head_size],
        ) = operands.shapes();

        let batch = q_batch;

        if key_dim != head_size {
            return Err(EpError::KernelFailed(format!(
                "Attention: Q head_size {head_size} != K head_size {key_dim}"
            )));
        }
        if value_seq != total_seq {
            return Err(EpError::KernelFailed(format!(
                "Attention: present_key seq {total_seq} != present_value seq {value_seq}"
            )));
        }
        if key_batch != batch || value_batch != batch {
            return Err(EpError::KernelFailed(
                "Attention: Q, K, V must share the batch dimension".into(),
            ));
        }
        if value_heads != kv_heads {
            return Err(EpError::KernelFailed(format!(
                "Attention: K/V head counts differ ({kv_heads}/{value_heads}); bind the same KV-head geometry for both operands"
            )));
        }
        if kv_heads == 0 || q_heads % kv_heads != 0 {
            return Err(EpError::KernelFailed(format!(
                "Attention: q_num_heads {q_heads} must be a positive multiple of kv_num_heads \
                 {kv_heads} (MHA/GQA/MQA)"
            )));
        }
        crate::trace::record_kernel_metrics(inputs, outputs, || {
            // Dominant SDPA work: QKᵀ and probability·V MACs (two FLOPs each),
            // plus the standalone softmax estimate over every score.
            let score_elements = (batch as u64)
                .saturating_mul(q_heads as u64)
                .saturating_mul(q_seq as u64)
                .saturating_mul(total_seq as u64);
            let qk_flops = score_elements
                .saturating_mul(head_size as u64)
                .saturating_mul(2);
            let pv_flops = score_elements
                .saturating_mul(v_head_size as u64)
                .saturating_mul(2);
            let softmax_flops = score_elements.saturating_mul(4).saturating_add(
                (batch as u64)
                    .saturating_mul(q_heads as u64)
                    .saturating_mul(q_seq as u64),
            );
            qk_flops
                .saturating_add(pv_flops)
                .saturating_add(softmax_flops)
        });

        let scale = self
            .scale
            .unwrap_or_else(|| 1.0 / (head_size as f32).sqrt());

        // Resolve the attention mask (input 3), if present. Presence is decided
        // by input-slot binding, so a rank-0 (scalar) mask is honored rather
        // than mistaken for an omitted input.
        let mask = if inputs.len() > 3 && !inputs[3].is_absent() {
            let m = &inputs[3];
            match m.dtype {
                DataType::Bool => Mask::Bool {
                    data: crate::dtype::borrow_dense_bool("Attention", m)?,
                    shape: m.shape,
                },
                DataType::Float32 | DataType::Float16 | DataType::BFloat16 | DataType::Float64 => {
                    Mask::Float {
                        data: to_dense_f32_widen("Attention", m)?,
                        shape: m.shape,
                    }
                }
                other => {
                    return Err(EpError::KernelFailed(format!(
                        "Attention: attn_mask dtype {other:?} not supported (expected bool or floating-point)"
                    )));
                }
            }
        } else {
            Mask::None
        };

        // Normalize the op-specific inputs onto the shared SDPA core. Q/K/V are
        // already dense `BNSH` (`[batch, heads, seq, dim]`) after `to_bhsd` and
        // the cache concat, which is exactly the [`SdpaTensors`] contract, so no
        // repacking is needed. All op-specific masking (per-batch padding and
        // causal frontiers + `attn_mask`) folds into a single [`AttnBias`], and
        // `ai.onnx::Attention`'s overflow-safe √scale maps to
        // [`ScaleMode::SplitSqrt`]. The core reproduces the exact
        // `scale → [softcap] → +mask → softmax → ·V` sequence this kernel used
        // to inline, so outputs are bit-for-bit identical.
        //
        // Per-batch causal offset: query in-block index `i` attends key `j` iff
        // `j <= i + offset`. With an external cache the offset is
        // `nonpad_kv_seqlen[b] - q_seq`; with an in-op past cache it is
        // `past_seq`; otherwise 0. The per-batch padding frontier masks keys at
        // `j >= nonpad_kv_seqlen[b]` regardless of causal mode.
        let mut offsets = vec![0i64; batch];
        let mut pad_limits: Vec<Option<i64>> = vec![None; batch];
        for b in 0..batch {
            offsets[b] = match &nonpad_kv_seqlen {
                Some(seqlen) => seqlen[b] - q_seq as i64,
                None => past_seq as i64,
            };
            pad_limits[b] = nonpad_kv_seqlen.as_ref().map(|seqlen| seqlen[b]);
        }
        let bias = AttnMaskBias {
            mask: &mask,
            is_causal: self.is_causal,
            total_seq,
            offsets: &offsets,
            pad_limits: &pad_limits,
        };
        let mut bounds = Vec::new();
        let mut storage_bounds_exact = false;
        if self.window.is_active() {
            bounds.reserve(batch * q_seq);
            for b in 0..batch {
                let valid = pad_limits[b].map_or(total_seq, |limit| {
                    (limit.max(0) as u64).min(total_seq as u64) as usize
                });
                for i in 0..q_seq {
                    bounds.push(self.window.key_range(
                        offsets[b].saturating_add(i as i64),
                        valid,
                        self.is_causal,
                    ));
                }
            }
        } else if matches!(operands, AttentionKv::Storage { .. })
            && (self.is_causal
                || pad_limits.iter().any(Option::is_some)
                || matches!(mask, Mask::Bool { .. }))
        {
            // Bound `sdpa_storage` to the active `[lo, hi)` key range per `(b, i)`.
            bounds.reserve(batch * q_seq);
            for b in 0..batch {
                let valid = pad_limits[b].map_or(total_seq, |limit| {
                    (limit.max(0) as u64).min(total_seq as u64) as usize
                });
                for i in 0..q_seq {
                    let end = if self.is_causal {
                        (offsets[b].saturating_add(i as i64).saturating_add(1).max(0) as usize)
                            .min(valid)
                    } else {
                        valid
                    };
                    bounds.push((0, end));
                }
            }
        }
        if matches!(operands, AttentionKv::Storage { .. }) && !bounds.is_empty() {
            storage_bounds_exact = match &mask {
                Mask::None => true,
                Mask::Bool { data, shape } if shape.len() < 3 || shape[shape.len() - 3] == 1 => {
                    // Tighten each `(b, i)` range against a head-broadcast boolean mask
                    // (e.g. causal or sliding-window mask). When every row's active
                    // region is a single contiguous `true` run, `bounds` completely
                    // captures all masking so `sdpa_storage` can skip `bias.at()`.
                    let mut all_contiguous = true;
                    let mut tightened = bounds.clone();
                    let last_dim = shape.last().copied().unwrap_or(total_seq);
                    let row_limit = if !shape.is_empty() && last_dim < total_seq {
                        last_dim
                    } else {
                        total_seq
                    };
                    for b in 0..batch {
                        for i in 0..q_seq {
                            let (lo, hi) = tightened[b * q_seq + i];
                            let hi = hi.min(row_limit);
                            if lo >= hi {
                                tightened[b * q_seq + i] = (0, 0);
                                continue;
                            }
                            let mut first_true = None;
                            let mut last_true = 0usize;
                            let mut seen_false_after_true = false;
                            let mut hole = false;
                            for j in lo..hi {
                                if Mask::lookup_bool(data, shape, b, 0, i, j) {
                                    if seen_false_after_true {
                                        hole = true;
                                        break;
                                    }
                                    if first_true.is_none() {
                                        first_true = Some(j);
                                    }
                                    last_true = j;
                                } else if first_true.is_some() {
                                    seen_false_after_true = true;
                                }
                            }
                            if hole {
                                all_contiguous = false;
                                break;
                            }
                            tightened[b * q_seq + i] = match first_true {
                                Some(start) => (start, last_true + 1),
                                None => (0, 0),
                            };
                        }
                        if !all_contiguous {
                            break;
                        }
                    }
                    if all_contiguous {
                        bounds = tightened;
                    }
                    all_contiguous
                }
                _ => false,
            };
        }
        let window_bias = WindowMaskBias {
            mask: &mask,
            total_seq,
            q_seq,
            bounds: &bounds,
        };

        let cfg = SdpaConfig {
            // √scale folded into each operand (overflow-safe), matching the
            // spec's `Q*sqrt(scale)`, `K*sqrt(scale)` pattern.
            scale: ScaleMode::SplitSqrt(scale),
            softcap: (self.softcap != 0.0).then_some(self.softcap),
            // Causal + padding masking is expressed through `bias` above, so the
            // core's own causal path stays off.
            causal: false,
            past_seq: 0,
            causal_fill: f32::NEG_INFINITY,
        };
        let y_len = batch * q_heads * q_seq * v_head_size;
        let want_qk = outputs.len() >= 4;
        let storage_native_bshd = matches!(
            &operands,
            AttentionKv::Storage { key, value, compute }
                if can_use_f16_gqa_outer_avx512(q_seq, q_heads, key, value, *compute, want_qk)
                    || can_use_f16_direct_bshd_avx512(key, value, *compute, want_qk)
        );
        if q_is_bshd && !storage_native_bshd {
            q_data = std::borrow::Cow::Owned(transpose_bshd_to_bhsd(
                &q_data, batch, q_heads, q_seq, head_size,
            ));
            q_is_bshd = false;
        }
        outputs[0].validate()?;
        let direct_layout_ok =
            q_rank == 4 || (q_rank == 3 && (q_seq == 1 || q_heads == 1 || storage_native_bshd));
        let contiguous = outputs[0].is_contiguous();
        let token_major = cfg!(all(any(target_os = "macos", target_os = "ios"), not(miri)))
            && q_seq > 1
            && q_heads > 1
            && !want_qk
            && !self.window.is_active()
            && matches!(operands, AttentionKv::Dense { .. })
            && match q_rank {
                3 => contiguous,
                4 => {
                    let hidden = q_heads * v_head_size;
                    outputs[0].shape == [batch, q_heads, q_seq, v_head_size]
                        && outputs[0].strides
                            == [
                                (q_seq * hidden) as i64,
                                v_head_size as i64,
                                hidden as i64,
                                1,
                            ]
                }
                _ => false,
            };
        let writable = ((direct_layout_ok && contiguous) || token_major)
            && outputs[0].dtype == DataType::Float32
            && outputs[0].device.is_host_accessible()
            && outputs[0].numel() == y_len
            && (y_len == 0
                || (!outputs[0].data_ptr_mut::<f32>().is_null()
                    && outputs[0].data_ptr_mut::<f32>().is_aligned()))
            && {
                let out_start = outputs[0].data_ptr_mut::<u8>() as usize;
                let out_end = y_len
                    .checked_mul(size_of::<f32>())
                    .and_then(|bytes| out_start.checked_add(bytes));
                let disjoint_range = |start: usize, bytes: usize| {
                    let (Some(out_end), Some(end)) = (out_end, start.checked_add(bytes)) else {
                        return false;
                    };
                    out_end <= start || end <= out_start
                };
                let input_disjoint = |v: &TensorView<'_>| {
                    if v.is_absent() || v.numel() == 0 || !v.device.is_host_accessible() {
                        return true;
                    }
                    if v.shape.len() != v.strides.len() {
                        return false;
                    }
                    let mut last_elem = 0usize;
                    for (&dim, &stride) in v.shape.iter().zip(v.strides.iter()) {
                        let Ok(s) = usize::try_from(stride) else {
                            return false;
                        };
                        let Some(term) = (dim - 1).checked_mul(s) else {
                            return false;
                        };
                        let Some(next) = last_elem.checked_add(term) else {
                            return false;
                        };
                        last_elem = next;
                    }
                    let Some(span_bytes) = last_elem
                        .checked_add(1)
                        .and_then(|n| n.checked_mul(v.dtype.byte_size()))
                    else {
                        return false;
                    };
                    disjoint_range(v.data_ptr::<u8>() as usize, span_bytes)
                };
                disjoint_range(
                    q_data.as_ptr() as usize,
                    q_data.len().saturating_mul(size_of::<f32>()),
                ) && inputs.iter().skip(1).all(input_disjoint)
            };
        let dense_tensors = |k, v| SdpaTensors {
            q: &q_data,
            k,
            v,
            batch,
            num_heads: q_heads,
            num_kv_heads: kv_heads,
            q_seq,
            kv_seq: total_seq,
            head_size,
            v_head_size,
        };
        #[cfg(all(any(target_os = "macos", target_os = "ios"), not(miri)))]
        if writable
            && token_major
            && y_len > 0
            && let AttentionKv::Dense { key, value } = &operands
        {
            let tensors = dense_tensors(key.data.as_ref(), value.data.as_ref());
            // SAFETY: writable proves aligned, disjoint host storage. Both
            // accepted layouts cover exactly y_len densely packed BSHD slots.
            let dst = unsafe {
                std::slice::from_raw_parts_mut(
                    outputs[0].data_ptr_mut::<std::mem::MaybeUninit<f32>>(),
                    y_len,
                )
            };
            if super::sdpa::try_sdpa_bshd(&tensors, &cfg, &bias, dst) {
                return operands.write_present(outputs);
            }
        }
        let direct_out = writable && contiguous && direct_layout_ok;
        let y_is_bshd = direct_out && q_rank == 3 && q_seq > 1 && q_heads > 1;
        let mut y_owned = if direct_out {
            Vec::new()
        } else {
            vec![0.0f32; y_len]
        };
        // qk_matmul_output buffer, produced only when a 4th output is present.
        // `qk_matmul_output_mode` has the same meaning across opsets 23–26: 0 =
        // raw (scaled) QK, 1 = after softcap (before mask), 2 = after
        // mask+softcap, 3 = post-softmax probabilities.
        let mut qk_out = if want_qk {
            vec![0.0f32; batch * q_heads * q_seq * total_seq]
        } else {
            Vec::new()
        };
        let qk_cap = want_qk.then(|| {
            let stage = match self.qk_matmul_output_mode {
                0 => QkCaptureStage::PostScale,
                1 => QkCaptureStage::PostSoftcap,
                2 => QkCaptureStage::PreSoftmax,
                _ => QkCaptureStage::PostSoftmax,
            };
            QkCapture {
                scores: &mut qk_out,
                stage,
            }
        });

        {
            let y_uninit: &mut [std::mem::MaybeUninit<f32>] = if direct_out {
                if y_len == 0 {
                    &mut []
                } else {
                    // SAFETY: validated aligned, non-null, contiguous, Host Float32
                    // output buffer disjoint from `q_data` and all inputs.
                    unsafe {
                        std::slice::from_raw_parts_mut(
                            outputs[0].data_ptr_mut::<std::mem::MaybeUninit<f32>>(),
                            y_len,
                        )
                    }
                }
            } else {
                // SAFETY: `MaybeUninit<f32>` is `repr(transparent)` over `f32`.
                let len = y_owned.len();
                unsafe {
                    std::slice::from_raw_parts_mut(
                        y_owned.as_mut_ptr().cast::<std::mem::MaybeUninit<f32>>(),
                        len,
                    )
                }
            };
            match &operands {
                AttentionKv::Dense { key, value } => {
                    let y = if direct_out {
                        DenseOutput::Fresh(y_uninit)
                    } else {
                        DenseOutput::Initialized(&mut y_owned)
                    };
                    let tensors = dense_tensors(key.data.as_ref(), value.data.as_ref());
                    if self.window.is_active() {
                        sdpa_f32_windowed(
                            &tensors,
                            &cfg,
                            &window_bias,
                            y.initialized(),
                            qk_cap,
                            &bounds,
                        );
                    } else {
                        sdpa_f32_into(&tensors, &cfg, &bias, &NoMask, y, qk_cap);
                    }
                }
                AttentionKv::Storage {
                    key,
                    value,
                    compute,
                } => {
                    let tensors = StorageTensors {
                        q: &q_data,
                        q_bshd: q_is_bshd,
                        y_bshd: y_is_bshd,
                        num_heads: q_heads,
                        q_seq,
                        k: key,
                        v: value,
                        compute_precision: *compute,
                    };
                    let bias: &dyn AttnBias = if storage_bounds_exact && !want_qk {
                        &NoBias
                    } else if self.window.is_active() {
                        &window_bias
                    } else {
                        &bias
                    };
                    let mut local_ws_buf: Vec<u64>;
                    let effective_ws = if workspace.is_some() || self.storage.is_some() {
                        workspace
                    } else {
                        let plan = StoragePlan::new(
                            [batch, q_heads, q_seq, head_size],
                            key.shape(),
                            value.shape(),
                            want_qk,
                        )?;
                        let req = plan.requirement();
                        let need = req.capacity.minimum() as usize;
                        if need == 0 {
                            None
                        } else {
                            let align = req.alignment.max(8);
                            local_ws_buf = vec![0u64; (need + align).div_ceil(8)];
                            let raw = local_ws_buf.as_mut_ptr().cast::<u8>();
                            let offset = raw.align_offset(align);
                            // SAFETY: `local_ws_buf` allocates at least `need + align` bytes and
                            // `offset < align`, preserving pointer provenance over `need` bytes.
                            let aligned = unsafe { raw.add(offset) };
                            Some(WorkspaceView::new(
                                nxrt_ep_api::DevicePtrMut(aligned.cast()),
                                need,
                            ))
                        }
                    };
                    sdpa_storage_uninit(
                        &tensors,
                        &cfg,
                        bias,
                        y_uninit,
                        qk_cap,
                        &bounds,
                        effective_ws,
                    )?;
                }
            }
        }

        // Publish present KV before writing staged `y_owned` into `outputs[0]`:
        // Both paths can retain borrowed references into `past_key`/
        // `past_value`/`k`/`v`, which could alias `outputs[0]` when `!direct_out`.
        // (`direct_out` already proved `outputs[0]` is disjoint from every input.)
        operands.write_present(outputs)?;

        // Write Y, reshaping back to the rank of Q.
        if direct_out {
            // Already written directly into `outputs[0]`.
        } else if q_rank == 3 {
            // (batch, q_heads, q_seq, v_head_size) → (batch, q_seq, q_heads·v)
            let hidden = q_heads * v_head_size;
            let total_elems = batch * q_seq * hidden;
            if total_elems != 0
                && outputs[0].dtype == DataType::Float32
                && outputs[0].is_contiguous()
                && outputs[0].device.is_host_accessible()
                && outputs[0].numel() == total_elems
                && !outputs[0].data_ptr_mut::<f32>().is_null()
                && outputs[0].data_ptr_mut::<f32>().is_aligned()
            {
                // SAFETY: validated aligned contiguous Host Float32 output buffer.
                // Writing via raw `copy_nonoverlapping` into `&mut [MaybeUninit<f32>]`
                // stays sound on uninitialized `HostAllocator` outputs.
                let out_uninit = unsafe {
                    std::slice::from_raw_parts_mut(
                        outputs[0].data_ptr_mut::<std::mem::MaybeUninit<f32>>(),
                        total_elems,
                    )
                };
                for b in 0..batch {
                    for s in 0..q_seq {
                        let dst_row = &mut out_uninit[(b * q_seq + s) * hidden..][..hidden];
                        for h in 0..q_heads {
                            let src = ((b * q_heads + h) * q_seq + s) * v_head_size;
                            // SAFETY: `y_owned` is distinct from `outputs[0]` (`direct_out == false`)
                            // and every head slice covers `v_head_size` aligned writable `f32`s.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    y_owned[src..src + v_head_size].as_ptr(),
                                    dst_row[h * v_head_size..].as_mut_ptr().cast::<f32>(),
                                    v_head_size,
                                );
                            }
                        }
                    }
                }
            } else {
                let mut y3 = vec![0.0f32; total_elems];
                for b in 0..batch {
                    for s in 0..q_seq {
                        let dst_row = &mut y3[(b * q_seq + s) * hidden..][..hidden];
                        for h in 0..q_heads {
                            let src = ((b * q_heads + h) * q_seq + s) * v_head_size;
                            dst_row[h * v_head_size..(h + 1) * v_head_size]
                                .copy_from_slice(&y_owned[src..src + v_head_size]);
                        }
                    }
                }
                write_dense_f32_narrow("Attention", &mut outputs[0], &y3)?;
            }
        } else {
            write_dense_f32_narrow("Attention", &mut outputs[0], &y_owned)?;
        }

        if want_qk {
            write_dense_f32_narrow("Attention", &mut outputs[3], &qk_out)?;
        }
        Ok(())
    }
}

impl Kernel for AttentionKernel {
    fn uses_workspace(&self) -> bool {
        self.storage.is_some()
    }

    fn workspace_requirement(
        &self,
        inputs: &[TensorMetadata<'_>],
        outputs: &[OutputMetadata<'_>],
    ) -> Result<WorkspacePreparation> {
        let requirement = if self.storage.is_some() {
            self.storage_plan(inputs, outputs.len() >= 4)?.requirement()
        } else {
            WorkspaceRequirement::NONE
        };
        Ok(WorkspacePreparation::Ready(requirement))
    }

    fn execute(&self, inputs: &[TensorView], outputs: &mut [TensorMut]) -> Result<()> {
        self.run(inputs, outputs, None)
    }

    fn execute_in_context(
        &self,
        inputs: &[TensorView],
        outputs: &mut [TensorMut],
        context: nxrt_ep_api::resources::KernelExecutionContext<'_>,
    ) -> Result<()> {
        self.run(inputs, outputs, context.workspace())
    }

    fn supports_strided_input(&self, _input_idx: usize) -> bool {
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::testutil::Owned;

    #[test]
    fn dense_kv_borrows_layout_compatible_views_and_reorders_other_layouts() {
        use nxrt_ep_api::{DeviceId, DevicePtr};
        let data = [-1., 1., 2., 3., 4., 5., 6., 7., 8.0f32];
        for (shape, heads) in [
            (&[1, 2, 2, 2][..], None),
            (&[1, 1, 8][..], Some(2)),
            (&[1, 4, 2][..], Some(1)),
        ] {
            let strides = nxrt_ir::compute_contiguous_strides(shape).unwrap();
            let view = TensorView::new(
                DevicePtr(data.as_ptr().cast()),
                DataType::Float32,
                shape,
                &strides,
                DeviceId::cpu(),
            )
            .with_byte_offset(size_of::<f32>());
            let (kv, past) = AttentionKv::new(&view, &view, None, heads, None).unwrap();
            let AttentionKv::Dense { key, value } = kv else {
                panic!("expected dense KV")
            };
            assert_eq!(past, 0);
            for tensor in [key, value] {
                assert!(matches!(tensor.data, Cow::Borrowed(_)));
                assert_eq!(tensor.data.as_ptr(), data[1..].as_ptr());
            }
        }
        let view = TensorView::new(
            DevicePtr(data.as_ptr().cast()),
            DataType::Float32,
            &[1, 2, 4],
            &[8, 4, 1],
            DeviceId::cpu(),
        )
        .with_byte_offset(size_of::<f32>());
        let key = to_bhsd(&view, "K", Some(2)).unwrap();
        assert!(matches!(key.data, Cow::Owned(_)));
        assert_eq!(&*key.data, &[1., 2., 5., 6., 3., 4., 7., 8.]);
    }

    #[test]
    fn dense_present_snapshots_both_sources_before_crossed_writes() {
        use nxrt_ep_api::{DeviceId, DevicePtr, DevicePtrMut};
        let mut k = [1.0f32, 2.];
        let mut v = [3.0f32, 4.];
        let (kp, vp) = (k.as_mut_ptr(), v.as_mut_ptr());
        let input = |ptr: *mut f32| {
            TensorView::new(
                DevicePtr(ptr.cast()),
                DataType::Float32,
                &[1, 1, 1, 2],
                &[2, 2, 2, 1],
                DeviceId::cpu(),
            )
        };
        let output = |ptr: *mut f32| {
            TensorMut::new(
                DevicePtrMut(ptr.cast()),
                DataType::Float32,
                &[1, 1, 1, 2],
                &[2, 2, 2, 1],
                DeviceId::cpu(),
            )
        };
        let mut y = [0.0f32; 2];
        let (key, value) = (input(kp), input(vp));
        let (kv, _) = AttentionKv::new(&key, &value, None, None, None).unwrap();
        kv.write_present(&mut [output(y.as_mut_ptr()), output(vp), output(kp)])
            .unwrap();
        assert_eq!(v, [1., 2.]);
        assert_eq!(k, [3., 4.]);
    }

    #[test]
    fn dense_bool_mask_borrows_offset_bytes_and_gathers_strides() {
        let source = Owned::bool_(&[5], &[false, true, false, false, true]);
        let mut view = source.view();
        view.byte_offset = 1;
        view.shape = &[2];
        let dense = crate::dtype::borrow_dense_bool("Attention", &view).unwrap();
        assert_eq!(dense.as_ptr(), view.data_ptr::<u8>());
        assert_eq!(&*dense, &[1, 0]);
        view.strides = &[3];
        let strided = crate::dtype::borrow_dense_bool("Attention", &view).unwrap();
        assert!(matches!(strided, Cow::Owned(_)));
        assert_eq!(&*strided, &[1, 1]);
    }

    #[test]
    fn boolean_key_prefix_keeps_holes_and_covers_every_stored_row() {
        let prefix = |shape: &[usize], data: &[u8], capacity| {
            AttnMaskBias {
                mask: &Mask::Bool {
                    shape,
                    data: Cow::Borrowed(data),
                },
                is_causal: false,
                offsets: &[0, 0],
                pad_limits: &[None, None],
                total_seq: capacity,
            }
            .key_prefix(capacity, 0..shape.iter().rev().nth(1).copied().unwrap_or(1))
        };
        let rows = [0, 1, 0, 0, 0, 1, 0, 255, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        for shape in [&[2, 1, 2, 5][..], &[1, 2, 2, 5], &[4, 5]] {
            assert_eq!(prefix(shape, &rows, 8), 3);
            assert_eq!(prefix(shape, &rows, 2), 2);
        }
        assert_eq!(prefix(&[], &[1], 8), 8);
        assert_eq!(prefix(&[1], &[1], 8), 1);
        assert_eq!(prefix(&[0], &[], 8), 0);
        assert_eq!(prefix(&[3], &[0; 3], 8), 0);
        let mut padded = [0; 2 * 193];
        padded[193 + 2] = 1;
        for index in [3, 63, 64, 65, 128, 192] {
            padded[index] = 1;
            assert_eq!(prefix(&[2, 193], &padded, 193), index + 1);
        }
    }

    #[test]
    fn boolean_key_prefix_scans_the_requested_rows_in_every_plane() {
        let data = [
            1, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1,
        ];
        let prefix = |shape: &[usize], queries| {
            AttnMaskBias {
                mask: &Mask::Bool {
                    shape,
                    data: Cow::Borrowed(&data),
                },
                is_causal: false,
                offsets: &[0, 0],
                pad_limits: &[None, None],
                total_seq: 8,
            }
            .key_prefix(8, queries)
        };
        for shape in [[1, 2, 3, 4], [2, 1, 3, 4]] {
            assert_eq!(prefix(&shape, 0..1), 2);
            assert_eq!(prefix(&shape, 0..2), 3);
            assert_eq!(prefix(&shape, 2..3), 4);
        }
        assert_eq!(prefix(&[2, 3, 1, 4], 64..96), 4);
    }

    #[test]
    fn row_bias_matches_pointwise_broadcast_causal_and_padding() {
        for shape in [&[][..], &[0], &[1], &[3, 4], &[2, 1, 7], &[2, 1, 3, 6]] {
            let len = shape.iter().product::<usize>();
            let floats: Vec<_> = (0..len).map(|v| v as f32 / 7.0 - 1.0).collect();
            let bytes: Vec<_> = (0..len).map(|v| if v % 3 == 1 { 0 } else { 255 }).collect();
            for mask in [
                Mask::None,
                Mask::Bool {
                    data: Cow::Borrowed(&bytes),
                    shape,
                },
                Mask::Float {
                    data: Cow::Borrowed(&floats),
                    shape,
                },
            ] {
                for is_causal in [false, true] {
                    let bias = AttnMaskBias {
                        mask: &mask,
                        is_causal,
                        total_seq: 6,
                        offsets: &[-2, 2],
                        pad_limits: &[None, Some(4)],
                    };
                    for b in 0..2 {
                        for h in 0..2 {
                            for i in 0..3 {
                                let mut row = [-0.0, 1.0, -2.5, 3.0, 0.0, f32::INFINITY];
                                let mut expected = row;
                                for (j, score) in expected.iter_mut().enumerate() {
                                    *score += bias.at(b, h, i, j);
                                }
                                bias.add_row(b, h, i, &mut row);
                                assert_eq!(row.map(f32::to_bits), expected.map(f32::to_bits));
                            }
                        }
                    }
                }
            }
        }
    }

    /// The element-at-a-time scatter `concat_cache` used to be, kept as an
    /// independent oracle. Walks `d` outermost and writes with stride `dim`,
    /// so it shares no index arithmetic with the memcpy form under test.
    fn concat_cache_scalar_reference(past: &Bhsd, cur: &Bhsd) -> Vec<f32> {
        let (batch, heads, dim) = (cur.batch, cur.heads, cur.dim);
        let total = past.seq + cur.seq;
        let mut data = vec![0.0f32; batch * heads * total * dim];
        for b in 0..batch {
            for h in 0..heads {
                for d in 0..dim {
                    for j in 0..past.seq {
                        let dst = ((b * heads + h) * total + j) * dim + d;
                        data[dst] = past.data[((b * heads + h) * past.seq + j) * dim + d];
                    }

                    for j in 0..cur.seq {
                        let dst = ((b * heads + h) * total + past.seq + j) * dim + d;
                        data[dst] = cur.data[((b * heads + h) * cur.seq + j) * dim + d];
                    }
                }
            }
        }
        data
    }

    fn ramp(batch: usize, heads: usize, seq: usize, dim: usize, base: f32) -> Bhsd<'static> {
        let n = batch * heads * seq * dim;
        Bhsd {
            data: Cow::Owned((0..n).map(|i| base + i as f32 * 0.25).collect()),
            batch,
            heads,
            seq,
            dim,
        }
    }

    /// `concat_cache` moves bytes and must not reorder a single element. The
    /// memcpy-per-plane form has to agree with the old stride-`dim` scatter
    /// bit for bit, including the ragged cases (`dim = 1`, a single past step,
    /// an empty past, multi-batch multi-head) where a plane-stride mistake
    /// would still produce a plausible-looking buffer.
    /// The two branches the bit-identity grid steps over: no past cache at all
    /// (first decode step / prefill), and a degenerate shape that hits the
    /// `plane == 0` early return. Both must still report the concatenated
    /// sequence length rather than falling out with the source's.
    #[test]
    fn concat_cache_handles_the_absent_past_and_degenerate_shapes() {
        let cur = ramp(2, 3, 4, 5, 1000.0);
        let original = cur.data.as_ptr();
        let got = concat_cache(None, cur, "key").expect("no past is always valid");
        assert_eq!(
            got.data.as_ptr(),
            original,
            "no past must pass the current step through"
        );
        assert_eq!((got.batch, got.heads, got.seq, got.dim), (2, 3, 4, 5));

        for &(batch, heads, past_seq, cur_seq, dim) in &[
            (1, 1, 0, 0, 4),
            (1, 2, 3, 1, 0),
            (0, 2, 3, 1, 4),
            (1, 0, 3, 1, 4),
        ] {
            let past = ramp(batch, heads, past_seq, dim, 1.0);
            let cur = ramp(batch, heads, cur_seq, dim, 1000.0);
            let got = concat_cache(Some(&past), cur, "key").expect("degenerate shapes are valid");
            assert_eq!(
                got.seq,
                past_seq + cur_seq,
                "degenerate shape b={batch} h={heads} p={past_seq} c={cur_seq} d={dim} \
                 must still report the concatenated length"
            );
            assert_eq!(got.data.len(), batch * heads * (past_seq + cur_seq) * dim);
        }
    }

    #[test]
    fn concat_cache_is_bit_identical_to_the_scalar_scatter() {
        for &(batch, heads, past_seq, cur_seq, dim) in &[
            (1, 1, 1, 1, 1),
            (1, 1, 0, 3, 4),
            (1, 2, 3, 1, 4),
            (2, 3, 5, 2, 7),
            (1, 4, 17, 1, 8),
            (3, 2, 1, 9, 5),
            (2, 2, 4, 4, 1),
        ] {
            let past = ramp(batch, heads, past_seq, dim, 1.0);
            let cur = ramp(batch, heads, cur_seq, dim, 1000.0);
            let expected = concat_cache_scalar_reference(&past, &cur);
            let got = concat_cache(Some(&past), cur, "key").expect("shapes are compatible");

            assert_eq!(got.seq, past_seq + cur_seq);
            assert_eq!(got.batch, batch);
            assert_eq!(got.heads, heads);
            assert_eq!(got.dim, dim);
            assert_eq!(
                got.data, expected,
                "concat_cache diverged from the scalar scatter at \
                 batch={batch} heads={heads} past_seq={past_seq} cur_seq={cur_seq} dim={dim}"
            );
        }
    }

    /// Naive reference SDPA oracle over dense `[batch, heads, seq, dim]` f32
    /// buffers, supporting GQA head sharing, an additive bias, and causal
    /// masking with a `past_seq` offset. Independent of the kernel's loops.
    #[allow(clippy::too_many_arguments)]
    fn reference(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        batch: usize,
        q_heads: usize,
        kv_heads: usize,
        q_seq: usize,
        total_seq: usize,
        head_size: usize,
        v_head_size: usize,
        scale: f32,
        is_causal: bool,
        causal_offset: i64,
        bias: impl Fn(usize, usize, usize, usize) -> f32,
    ) -> Vec<f32> {
        let group = q_heads / kv_heads;
        let mut out = vec![0.0f32; batch * q_heads * q_seq * v_head_size];
        for b in 0..batch {
            for qh in 0..q_heads {
                let kvh = qh / group;
                for i in 0..q_seq {
                    let mut scores = vec![0.0f32; total_seq];
                    for (j, sc) in scores.iter_mut().enumerate() {
                        let mut acc = 0.0f32;
                        for p in 0..head_size {
                            let qi = ((b * q_heads + qh) * q_seq + i) * head_size + p;
                            let kj = ((b * kv_heads + kvh) * total_seq + j) * head_size + p;
                            acc += q[qi] * k[kj];
                        }
                        let mut s = acc * scale + bias(b, qh, i, j);
                        if is_causal && (j as i64) > i as i64 + causal_offset {
                            s = f32::NEG_INFINITY;
                        }
                        *sc = s;
                    }
                    let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                    if max == f32::NEG_INFINITY {
                        continue; // zero row
                    }
                    let mut sum = 0.0f32;
                    for sc in scores.iter_mut() {
                        *sc = (*sc - max).exp();
                        sum += *sc;
                    }
                    for sc in scores.iter_mut() {
                        *sc /= sum;
                    }
                    for c in 0..v_head_size {
                        let mut acc = 0.0f32;
                        for (j, &p) in scores.iter().enumerate() {
                            let vj = ((b * kv_heads + kvh) * total_seq + j) * v_head_size + c;
                            acc += p * v[vj];
                        }
                        out[((b * q_heads + qh) * q_seq + i) * v_head_size + c] = acc;
                    }
                }
            }
        }
        out
    }

    fn approx(a: &[f32], b: &[f32], atol: f32) {
        assert_eq!(
            a.len(),
            b.len(),
            "length mismatch: {} vs {}",
            a.len(),
            b.len()
        );
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            assert!(
                (x - y).abs() < atol,
                "element {i}: {x} vs {y}\n{a:?}\nvs\n{b:?}"
            );
        }
    }

    fn bsh_to_bhsd(src: &[f32], batch: usize, seq: usize, heads: usize, dim: usize) -> Vec<f32> {
        let mut dst = vec![0.0; src.len()];
        for b in 0..batch {
            for s in 0..seq {
                for h in 0..heads {
                    for d in 0..dim {
                        dst[((b * heads + h) * seq + s) * dim + d] =
                            src[((b * seq + s) * heads + h) * dim + d];
                    }
                }
            }
        }
        dst
    }

    fn bhsd_to_bsh(src: &[f32], batch: usize, heads: usize, seq: usize, dim: usize) -> Vec<f32> {
        let mut dst = vec![0.0; src.len()];
        for b in 0..batch {
            for h in 0..heads {
                for s in 0..seq {
                    for d in 0..dim {
                        dst[((b * seq + s) * heads + h) * dim + d] =
                            src[((b * heads + h) * seq + s) * dim + d];
                    }
                }
            }
        }
        dst
    }

    fn concat_bsh(
        first: &[f32],
        second: &[f32],
        batch: usize,
        first_seq: usize,
        second_seq: usize,
        hidden: usize,
    ) -> Vec<f32> {
        let total_seq = first_seq + second_seq;
        let mut dst = vec![0.0; batch * total_seq * hidden];
        for b in 0..batch {
            let first_src = b * first_seq * hidden;
            let second_src = b * second_seq * hidden;
            let dst_base = b * total_seq * hidden;
            dst[dst_base..dst_base + first_seq * hidden]
                .copy_from_slice(&first[first_src..first_src + first_seq * hidden]);
            dst[dst_base + first_seq * hidden..dst_base + total_seq * hidden]
                .copy_from_slice(&second[second_src..second_src + second_seq * hidden]);
        }
        dst
    }

    #[allow(clippy::too_many_arguments)]
    fn concat_bhsd(
        past: &[f32],
        current: &[f32],
        batch: usize,
        heads: usize,
        past_seq: usize,
        current_seq: usize,
        dim: usize,
    ) -> Vec<f32> {
        let total_seq = past_seq + current_seq;
        let mut dst = vec![0.0; batch * heads * total_seq * dim];
        for b in 0..batch {
            for h in 0..heads {
                for s in 0..past_seq {
                    let src = ((b * heads + h) * past_seq + s) * dim;
                    let out = ((b * heads + h) * total_seq + s) * dim;
                    dst[out..out + dim].copy_from_slice(&past[src..src + dim]);
                }
                for s in 0..current_seq {
                    let src = ((b * heads + h) * current_seq + s) * dim;
                    let out = ((b * heads + h) * total_seq + past_seq + s) * dim;
                    dst[out..out + dim].copy_from_slice(&current[src..src + dim]);
                }
            }
        }
        dst
    }

    fn conformance_values(len: usize, salt: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (((i * 17 + salt * 29) % 97) as f32 - 48.0) / 128.0)
            .collect()
    }

    fn kernel(
        scale: Option<f32>,
        is_causal: bool,
        q_num_heads: Option<usize>,
        kv_num_heads: Option<usize>,
        qk_mode: i64,
        softcap: f32,
    ) -> AttentionKernel {
        kernel_v(
            24,
            scale,
            is_causal,
            q_num_heads,
            kv_num_heads,
            qk_mode,
            softcap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn kernel_v(
        since_version: u32,
        scale: Option<f32>,
        is_causal: bool,
        q_num_heads: Option<usize>,
        kv_num_heads: Option<usize>,
        qk_mode: i64,
        softcap: f32,
    ) -> AttentionKernel {
        AttentionKernel {
            window: AttentionWindow::default(),
            scale,
            is_causal,
            q_num_heads,
            kv_num_heads,
            qk_matmul_output_mode: qk_mode,
            softcap,
            since_version,
            storage: None,
        }
    }

    /// An omitted optional input slot (null-backed placeholder view).
    fn absent() -> TensorView<'static> {
        TensorView::absent(DataType::Float32)
    }

    #[test]
    fn mha_4d_no_mask_matches_reference() {
        let (b, h, sq, sk, d, dv) = (2, 2, 3, 4, 5, 6);
        let q: Vec<f32> = (0..b * h * sq * d)
            .map(|i| (i as f32 * 0.1).sin())
            .collect();
        let k: Vec<f32> = (0..b * h * sk * d)
            .map(|i| (i as f32 * 0.07).cos())
            .collect();
        let v: Vec<f32> = (0..b * h * sk * dv)
            .map(|i| (i as f32 * 0.03) - 0.5)
            .collect();
        let scale = 0.3f32;

        let want = reference(
            &q,
            &k,
            &v,
            b,
            h,
            h,
            sq,
            sk,
            d,
            dv,
            scale,
            false,
            0,
            |_, _, _, _| 0.0,
        );

        let qv = Owned::f32(&[b, h, sq, d], &q);
        let kv = Owned::f32(&[b, h, sk, d], &k);
        let vv = Owned::f32(&[b, h, sk, dv], &v);
        let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel(Some(scale), false, None, None, 0, 0.0)
            .execute(&[qv.view(), kv.view(), vv.view()], &mut [out.view_mut()])
            .unwrap();
        approx(&out.to_f32(), &want, 1e-5);
    }

    #[test]
    fn attention_writes_interleaved_heads_with_offset_and_guard_slots() {
        use nxrt_ep_api::{DeviceId, DevicePtrMut};
        let (b, h, seq, dim) = (2, 4, 3, 3);
        let q = Owned::zeros_f32(&[b, h, seq, 2]);
        let k = Owned::zeros_f32(&[b, 2, 1, 2]);
        let v = Owned::f32(
            &[b, 2, 1, dim],
            &(0..12).map(|i| i as f32).collect::<Vec<_>>(),
        );
        let mut dst = vec![-1.0f32; b * h * seq * dim + 2];
        let out = TensorMut::new(
            DevicePtrMut(dst.as_mut_ptr().cast()),
            DataType::Float32,
            &[2, 4, 3, 3],
            &[36, 3, 12, 1],
            DeviceId::cpu(),
        )
        .with_byte_offset(size_of::<f32>());
        kernel(None, false, None, None, 0, 0.)
            .execute(&[q.view(), k.view(), v.view()], &mut [out])
            .unwrap();
        assert_eq!(dst[0], -1.);
        assert_eq!(dst[dst.len() - 1], -1.);
        for (i, row) in dst[1..dst.len() - 1].chunks_exact(dim).enumerate() {
            let first = ((i / (seq * h)) * 2 + (i % h) / 2) * dim;
            assert_eq!(row, &[first as f32, (first + 1) as f32, (first + 2) as f32]);
        }
    }

    #[test]
    fn default_scale_is_inv_sqrt_head_size() {
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 4, 3);
        let q: Vec<f32> = (0..b * h * sq * d).map(|i| i as f32 * 0.2).collect();
        let k: Vec<f32> = (0..b * h * sk * d).map(|i| i as f32 * 0.1).collect();
        let v: Vec<f32> = (0..b * h * sk * dv).map(|i| i as f32 * 0.05).collect();
        let scale = 1.0 / (d as f32).sqrt();
        let want = reference(
            &q,
            &k,
            &v,
            b,
            h,
            h,
            sq,
            sk,
            d,
            dv,
            scale,
            false,
            0,
            |_, _, _, _| 0.0,
        );
        let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel(None, false, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        approx(&out.to_f32(), &want, 1e-6);
    }

    #[test]
    fn three_d_reshape_matches_four_d() {
        // 3D inputs with q_num_heads/kv_num_heads reshape to the same result as
        // the equivalent 4D layout.
        let (b, h, sq, sk, d, dv) = (2, 2, 2, 3, 2, 2);
        let scale = 0.5f32;
        // Build 3D buffers: Q (b, sq, h*d), K (b, sk, h*d), V (b, sk, h*dv).
        let q3: Vec<f32> = (0..b * sq * h * d)
            .map(|i| (i as f32 * 0.13).sin())
            .collect();
        let k3: Vec<f32> = (0..b * sk * h * d)
            .map(|i| (i as f32 * 0.09).cos())
            .collect();
        let v3: Vec<f32> = (0..b * sk * h * dv).map(|i| i as f32 * 0.02).collect();

        // 4D equivalents obtained by transposing (b, s, h, d) → (b, h, s, d).
        let to4d = |src: &[f32], s: usize, dd: usize| {
            let mut out = vec![0.0f32; b * h * s * dd];
            for bb in 0..b {
                for ss in 0..s {
                    for hh in 0..h {
                        for e in 0..dd {
                            let si = ((bb * s + ss) * h + hh) * dd + e;
                            let di = ((bb * h + hh) * s + ss) * dd + e;
                            out[di] = src[si];
                        }
                    }
                }
            }
            out
        };
        let q4 = to4d(&q3, sq, d);
        let k4 = to4d(&k3, sk, d);
        let v4 = to4d(&v3, sk, dv);
        let want4 = reference(
            &q4,
            &k4,
            &v4,
            b,
            h,
            h,
            sq,
            sk,
            d,
            dv,
            scale,
            false,
            0,
            |_, _, _, _| 0.0,
        );
        // Convert reference (b, h, sq, dv) back to 3D (b, sq, h*dv) for compare.
        let mut want3 = vec![0.0f32; b * sq * h * dv];
        for bb in 0..b {
            for hh in 0..h {
                for ss in 0..sq {
                    for c in 0..dv {
                        let si = ((bb * h + hh) * sq + ss) * dv + c;
                        let di = (bb * sq + ss) * (h * dv) + hh * dv + c;
                        want3[di] = want4[si];
                    }
                }
            }
        }

        let mut out = Owned::zeros_f32(&[b, sq, h * dv]);
        kernel(Some(scale), false, Some(h), Some(h), 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, sq, h * d], &q3).view(),
                    Owned::f32(&[b, sk, h * d], &k3).view(),
                    Owned::f32(&[b, sk, h * dv], &v3).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        approx(&out.to_f32(), &want3, 1e-5);
    }

    #[test]
    fn mla_gqa_decode_with_asymmetric_head_dims_matches_hand_computed_result() {
        let (batch, q_heads, kv_heads, seq, past_seq) = (1, 4, 2, 1, 2);
        let (qk_head_dim, v_head_dim) = (2, 1);
        let total_seq = past_seq + seq;

        // Zero Q makes all three cache positions equiprobable. GQA maps query
        // heads 0/1 to KV head 0 and 2/3 to KV head 1.
        let q = [0.0; 8];
        let k = [10.0, 20.0, 30.0, 40.0];
        let v = [5.0, 8.0];
        let past_key = [1.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 2.0];
        let past_value = [1.0, 3.0, 2.0, 4.0];

        let mut y = Owned::zeros_f32(&[batch, seq, q_heads * v_head_dim]);
        let mut present_key = Owned::zeros_f32(&[batch, kv_heads, total_seq, qk_head_dim]);
        let mut present_value = Owned::zeros_f32(&[batch, kv_heads, total_seq, v_head_dim]);
        kernel(None, true, Some(q_heads), Some(kv_heads), 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[batch, seq, q_heads * qk_head_dim], &q).view(),
                    Owned::f32(&[batch, seq, kv_heads * qk_head_dim], &k).view(),
                    Owned::f32(&[batch, seq, kv_heads * v_head_dim], &v).view(),
                    absent(),
                    Owned::f32(&[batch, kv_heads, past_seq, qk_head_dim], &past_key).view(),
                    Owned::f32(&[batch, kv_heads, past_seq, v_head_dim], &past_value).view(),
                ],
                &mut [
                    y.view_mut(),
                    present_key.view_mut(),
                    present_value.view_mut(),
                ],
            )
            .unwrap();

        assert_eq!(y.shape, [batch, seq, q_heads * v_head_dim]);
        assert_eq!(present_key.shape, [batch, kv_heads, total_seq, qk_head_dim]);
        assert_eq!(
            present_value.shape,
            [batch, kv_heads, total_seq, v_head_dim]
        );
        approx(&y.to_f32(), &[3.0, 3.0, 14.0 / 3.0, 14.0 / 3.0], 1e-6);
        assert_eq!(
            present_key.to_f32(),
            [
                1.0, 0.0, 0.0, 1.0, 10.0, 20.0, 2.0, 0.0, 0.0, 2.0, 30.0, 40.0
            ]
        );
        assert_eq!(present_value.to_f32(), [1.0, 3.0, 5.0, 2.0, 4.0, 8.0]);
    }

    fn asymmetric_3d_prefill_decode_case(kv_heads: usize) {
        let (batch, q_heads, prefill_seq, decode_seq) = (1usize, 4usize, 3usize, 1usize);
        let (qk_head_dim, v_head_dim) = (192usize, 128usize);
        assert_ne!(qk_head_dim, v_head_dim);

        let q_prefill =
            conformance_values(batch * prefill_seq * q_heads * qk_head_dim, 1 + kv_heads);
        let k_prefill =
            conformance_values(batch * prefill_seq * kv_heads * qk_head_dim, 3 + kv_heads);
        let v_prefill =
            conformance_values(batch * prefill_seq * kv_heads * v_head_dim, 5 + kv_heads);
        let q_prefill_bhsd = bsh_to_bhsd(&q_prefill, batch, prefill_seq, q_heads, qk_head_dim);
        let k_prefill_bhsd = bsh_to_bhsd(&k_prefill, batch, prefill_seq, kv_heads, qk_head_dim);
        let v_prefill_bhsd = bsh_to_bhsd(&v_prefill, batch, prefill_seq, kv_heads, v_head_dim);
        let scale = 1.0 / (qk_head_dim as f32).sqrt();
        let prefill_oracle_bhsd = reference(
            &q_prefill_bhsd,
            &k_prefill_bhsd,
            &v_prefill_bhsd,
            batch,
            q_heads,
            kv_heads,
            prefill_seq,
            prefill_seq,
            qk_head_dim,
            v_head_dim,
            scale,
            true,
            0,
            |_, _, _, _| 0.0,
        );
        let prefill_oracle = bhsd_to_bsh(
            &prefill_oracle_bhsd,
            batch,
            q_heads,
            prefill_seq,
            v_head_dim,
        );

        let mut prefill_y = Owned::zeros_f32(&[batch, prefill_seq, q_heads * v_head_dim]);
        let mut present_key = Owned::zeros_f32(&[batch, kv_heads, prefill_seq, qk_head_dim]);
        let mut present_value = Owned::zeros_f32(&[batch, kv_heads, prefill_seq, v_head_dim]);
        kernel(None, true, Some(q_heads), Some(kv_heads), 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[batch, prefill_seq, q_heads * qk_head_dim], &q_prefill).view(),
                    Owned::f32(&[batch, prefill_seq, kv_heads * qk_head_dim], &k_prefill).view(),
                    Owned::f32(&[batch, prefill_seq, kv_heads * v_head_dim], &v_prefill).view(),
                ],
                &mut [
                    prefill_y.view_mut(),
                    present_key.view_mut(),
                    present_value.view_mut(),
                ],
            )
            .unwrap();

        assert_eq!(
            prefill_y.shape,
            [batch, prefill_seq, q_heads * v_head_dim],
            "3D Attention output hidden width must use V head width"
        );
        assert_eq!(
            present_key.shape,
            [batch, kv_heads, prefill_seq, qk_head_dim],
            "present_key must preserve Q/K head width"
        );
        assert_eq!(
            present_value.shape,
            [batch, kv_heads, prefill_seq, v_head_dim],
            "present_value must preserve V head width"
        );
        approx(&prefill_y.to_f32(), &prefill_oracle, 1e-5);
        assert_eq!(present_key.to_f32(), k_prefill_bhsd);
        assert_eq!(present_value.to_f32(), v_prefill_bhsd);

        let q_decode = conformance_values(batch * decode_seq * q_heads * qk_head_dim, 7 + kv_heads);
        let k_decode =
            conformance_values(batch * decode_seq * kv_heads * qk_head_dim, 9 + kv_heads);
        let v_decode =
            conformance_values(batch * decode_seq * kv_heads * v_head_dim, 11 + kv_heads);
        let q_decode_bhsd = bsh_to_bhsd(&q_decode, batch, decode_seq, q_heads, qk_head_dim);
        let k_decode_bhsd = bsh_to_bhsd(&k_decode, batch, decode_seq, kv_heads, qk_head_dim);
        let v_decode_bhsd = bsh_to_bhsd(&v_decode, batch, decode_seq, kv_heads, v_head_dim);
        let full_key = concat_bhsd(
            &k_prefill_bhsd,
            &k_decode_bhsd,
            batch,
            kv_heads,
            prefill_seq,
            decode_seq,
            qk_head_dim,
        );
        let full_value = concat_bhsd(
            &v_prefill_bhsd,
            &v_decode_bhsd,
            batch,
            kv_heads,
            prefill_seq,
            decode_seq,
            v_head_dim,
        );
        let total_seq = prefill_seq + decode_seq;
        let decode_oracle_bhsd = reference(
            &q_decode_bhsd,
            &full_key,
            &full_value,
            batch,
            q_heads,
            kv_heads,
            decode_seq,
            total_seq,
            qk_head_dim,
            v_head_dim,
            scale,
            true,
            prefill_seq as i64,
            |_, _, _, _| 0.0,
        );
        let decode_oracle =
            bhsd_to_bsh(&decode_oracle_bhsd, batch, q_heads, decode_seq, v_head_dim);

        let mut decode_y = Owned::zeros_f32(&[batch, decode_seq, q_heads * v_head_dim]);
        let mut decode_present_key = Owned::zeros_f32(&[batch, kv_heads, total_seq, qk_head_dim]);
        let mut decode_present_value = Owned::zeros_f32(&[batch, kv_heads, total_seq, v_head_dim]);
        kernel(None, true, Some(q_heads), Some(kv_heads), 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[batch, decode_seq, q_heads * qk_head_dim], &q_decode).view(),
                    Owned::f32(&[batch, decode_seq, kv_heads * qk_head_dim], &k_decode).view(),
                    Owned::f32(&[batch, decode_seq, kv_heads * v_head_dim], &v_decode).view(),
                    absent(),
                    present_key.view(),
                    present_value.view(),
                ],
                &mut [
                    decode_y.view_mut(),
                    decode_present_key.view_mut(),
                    decode_present_value.view_mut(),
                ],
            )
            .unwrap();

        assert_eq!(decode_y.shape, [batch, decode_seq, q_heads * v_head_dim]);
        assert_eq!(
            decode_present_key.shape,
            [batch, kv_heads, total_seq, qk_head_dim]
        );
        assert_eq!(
            decode_present_value.shape,
            [batch, kv_heads, total_seq, v_head_dim]
        );
        approx(&decode_y.to_f32(), &decode_oracle, 1e-5);
        assert_eq!(decode_present_key.to_f32(), full_key);
        assert_eq!(decode_present_value.to_f32(), full_value);

        let full_q_bsh = concat_bsh(
            &q_prefill,
            &q_decode,
            batch,
            prefill_seq,
            decode_seq,
            q_heads * qk_head_dim,
        );
        let full_k_bsh = concat_bsh(
            &k_prefill,
            &k_decode,
            batch,
            prefill_seq,
            decode_seq,
            kv_heads * qk_head_dim,
        );
        let full_v_bsh = concat_bsh(
            &v_prefill,
            &v_decode,
            batch,
            prefill_seq,
            decode_seq,
            kv_heads * v_head_dim,
        );
        let mut full_y = Owned::zeros_f32(&[batch, total_seq, q_heads * v_head_dim]);
        let mut full_present_key = Owned::zeros_f32(&[batch, kv_heads, total_seq, qk_head_dim]);
        let mut full_present_value = Owned::zeros_f32(&[batch, kv_heads, total_seq, v_head_dim]);
        kernel(None, true, Some(q_heads), Some(kv_heads), 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[batch, total_seq, q_heads * qk_head_dim], &full_q_bsh).view(),
                    Owned::f32(&[batch, total_seq, kv_heads * qk_head_dim], &full_k_bsh).view(),
                    Owned::f32(&[batch, total_seq, kv_heads * v_head_dim], &full_v_bsh).view(),
                ],
                &mut [
                    full_y.view_mut(),
                    full_present_key.view_mut(),
                    full_present_value.view_mut(),
                ],
            )
            .unwrap();

        let expected_full_y = concat_bsh(
            &prefill_oracle,
            &decode_oracle,
            batch,
            prefill_seq,
            decode_seq,
            q_heads * v_head_dim,
        );
        approx(&full_y.to_f32(), &expected_full_y, 1e-5);
        assert_eq!(full_present_key.to_f32(), decode_present_key.to_f32());
        assert_eq!(full_present_value.to_f32(), decode_present_value.to_f32());
    }

    #[test]
    fn asymmetric_3d_prefill_decode_gqa_matches_scalar_oracle() {
        asymmetric_3d_prefill_decode_case(2);
    }

    #[test]
    fn asymmetric_3d_prefill_decode_mqa_matches_scalar_oracle() {
        asymmetric_3d_prefill_decode_case(1);
    }

    #[test]
    fn gqa_head_sharing() {
        // q_heads=4, kv_heads=2 → group of 2 query heads share each KV head.
        let (b, qh, kvh, sq, sk, d, dv) = (1, 4, 2, 2, 3, 3, 2);
        let scale = 0.4f32;
        let q: Vec<f32> = (0..b * qh * sq * d)
            .map(|i| (i as f32 * 0.11).sin())
            .collect();
        let k: Vec<f32> = (0..b * kvh * sk * d)
            .map(|i| (i as f32 * 0.08).cos())
            .collect();
        let v: Vec<f32> = (0..b * kvh * sk * dv)
            .map(|i| i as f32 * 0.04 - 1.0)
            .collect();
        let want = reference(
            &q,
            &k,
            &v,
            b,
            qh,
            kvh,
            sq,
            sk,
            d,
            dv,
            scale,
            false,
            0,
            |_, _, _, _| 0.0,
        );
        let mut out = Owned::zeros_f32(&[b, qh, sq, dv]);
        kernel(Some(scale), false, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, qh, sq, d], &q).view(),
                    Owned::f32(&[b, kvh, sk, d], &k).view(),
                    Owned::f32(&[b, kvh, sk, dv], &v).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        approx(&out.to_f32(), &want, 1e-5);
    }

    #[test]
    fn causal_masking_blocks_future() {
        let (b, h, s, d, dv) = (1, 1, 4, 3, 2);
        let scale = 0.5f32;
        let q: Vec<f32> = (0..b * h * s * d)
            .map(|i| (i as f32 * 0.17).sin())
            .collect();
        let k: Vec<f32> = (0..b * h * s * d)
            .map(|i| (i as f32 * 0.05).cos())
            .collect();
        let v: Vec<f32> = (0..b * h * s * dv).map(|i| i as f32 * 0.1).collect();
        let want = reference(
            &q,
            &k,
            &v,
            b,
            h,
            h,
            s,
            s,
            d,
            dv,
            scale,
            true,
            0,
            |_, _, _, _| 0.0,
        );
        let mut out = Owned::zeros_f32(&[b, h, s, dv]);
        kernel(Some(scale), true, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, s, d], &q).view(),
                    Owned::f32(&[b, h, s, d], &k).view(),
                    Owned::f32(&[b, h, s, dv], &v).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        approx(&out.to_f32(), &want, 1e-5);

        // Independent structural check: with causal masking, query 0's output
        // must equal V[0] (it can attend only to key 0, softmax → 1.0).
        let got = out.to_f32();
        approx(&got[0..dv], &v[0..dv], 1e-5);
    }

    #[test]
    fn float_additive_mask() {
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 3, 2, 2);
        let scale = 0.6f32;
        let q = [1.0f32, 2.0, -1.0, 0.5];
        let k = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
        let v = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mask = [0.0f32, -1e4, 0.0, 0.0, 0.0, -1e4]; // (sq=2, sk=3)
        let want = reference(
            &q,
            &k,
            &v,
            b,
            h,
            h,
            sq,
            sk,
            d,
            dv,
            scale,
            false,
            0,
            |_, _, i, j| mask[i * sk + j],
        );
        let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel(Some(scale), false, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                    Owned::f32(&[sq, sk], &mask).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        approx(&out.to_f32(), &want, 1e-4);
    }

    #[test]
    fn bool_mask_matches_neg_inf_bias() {
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 3, 2, 2);
        let scale = 0.6f32;
        let q = [1.0f32, 2.0, -1.0, 0.5];
        let k = [1.0f32, 0.0, 0.0, 1.0, 1.0, 1.0];
        let v = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        // true = keep. Row 0 drops key 1; row 1 drops key 2.
        let keep = [true, false, true, true, true, false];
        let want = reference(
            &q,
            &k,
            &v,
            b,
            h,
            h,
            sq,
            sk,
            d,
            dv,
            scale,
            false,
            0,
            |_, _, i, j| {
                if keep[i * sk + j] {
                    0.0
                } else {
                    f32::NEG_INFINITY
                }
            },
        );
        let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel(Some(scale), false, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                    Owned::bool_(&[sq, sk], &keep).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        approx(&out.to_f32(), &want, 1e-5);
    }

    #[test]
    fn fully_masked_row_is_zero_not_nan() {
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 2, 2);
        let q = [1.0f32, 2.0, 3.0, 4.0];
        let k = [1.0f32, 0.0, 0.0, 1.0];
        let v = [5.0f32, 6.0, 7.0, 8.0];
        // Row 0 fully masked (all false), row 1 all kept.
        let keep = [false, false, true, true];
        let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel(Some(0.5), false, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                    Owned::bool_(&[sq, sk], &keep).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        let got = out.to_f32();
        assert!(got.iter().all(|x| x.is_finite()), "no NaN/inf: {got:?}");
        approx(&got[0..dv], &[0.0, 0.0], 1e-6);
    }

    #[test]
    fn kv_cache_concat_and_present_outputs() {
        // past_seq=2, current kv_seq=1 → total_seq=3. Verify Y uses the full
        // history and present_key/value = concat(past, current).
        let (b, h, sq, d, dv) = (1, 1, 1, 2, 2);
        let past_seq = 2usize;
        let kv_seq = 1usize;
        let total = past_seq + kv_seq;
        let scale = 0.5f32;

        let q = [0.5f32, -0.5];
        let past_k = [1.0f32, 0.0, 0.0, 1.0]; // (past_seq=2, d=2)
        let cur_k = [1.0f32, 1.0]; // (kv_seq=1, d=2)
        let past_v = [1.0f32, 2.0, 3.0, 4.0];
        let cur_v = [5.0f32, 6.0];

        let mut full_k = past_k.to_vec();
        full_k.extend_from_slice(&cur_k);
        let mut full_v = past_v.to_vec();
        full_v.extend_from_slice(&cur_v);

        let want = reference(
            &q,
            &full_k,
            &full_v,
            b,
            h,
            h,
            sq,
            total,
            d,
            dv,
            scale,
            false,
            past_seq as i64,
            |_, _, _, _| 0.0,
        );

        let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
        let mut pk = Owned::zeros_f32(&[b, h, total, d]);
        let mut pv = Owned::zeros_f32(&[b, h, total, dv]);
        kernel(Some(scale), false, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, kv_seq, d], &cur_k).view(),
                    Owned::f32(&[b, h, kv_seq, dv], &cur_v).view(),
                    absent(), // omitted attn_mask
                    Owned::f32(&[b, h, past_seq, d], &past_k).view(),
                    Owned::f32(&[b, h, past_seq, dv], &past_v).view(),
                ],
                &mut [y.view_mut(), pk.view_mut(), pv.view_mut()],
            )
            .unwrap();
        approx(&y.to_f32(), &want, 1e-5);
        approx(&pk.to_f32(), &full_k, 1e-6);
        approx(&pv.to_f32(), &full_v, 1e-6);
    }

    #[test]
    fn causal_kv_cache_offset() {
        // With a past cache, causal offset = past_seq: query 0 attends keys
        // [0, past_seq]. past_seq=2, kv_seq=2, q_seq=2, total=4.
        let (b, h, sq, d, dv) = (1, 1, 2, 2, 2);
        let past_seq = 2usize;
        let kv_seq = 2usize;
        let total = past_seq + kv_seq;
        let scale = 0.5f32;
        let q: Vec<f32> = (0..b * h * sq * d)
            .map(|i| (i as f32 * 0.3).sin())
            .collect();
        let cur_k: Vec<f32> = (0..kv_seq * d).map(|i| (i as f32 * 0.2).cos()).collect();
        let cur_v: Vec<f32> = (0..kv_seq * dv).map(|i| i as f32 * 0.5).collect();
        let past_k: Vec<f32> = (0..past_seq * d).map(|i| i as f32 * 0.1).collect();
        let past_v: Vec<f32> = (0..past_seq * dv).map(|i| i as f32 * 0.3).collect();
        let mut full_k = past_k.clone();
        full_k.extend_from_slice(&cur_k);
        let mut full_v = past_v.clone();
        full_v.extend_from_slice(&cur_v);
        let want = reference(
            &q,
            &full_k,
            &full_v,
            b,
            h,
            h,
            sq,
            total,
            d,
            dv,
            scale,
            true,
            past_seq as i64,
            |_, _, _, _| 0.0,
        );
        let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel(Some(scale), true, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, kv_seq, d], &cur_k).view(),
                    Owned::f32(&[b, h, kv_seq, dv], &cur_v).view(),
                    absent(),
                    Owned::f32(&[b, h, past_seq, d], &past_k).view(),
                    Owned::f32(&[b, h, past_seq, dv], &past_v).view(),
                ],
                &mut [y.view_mut()],
            )
            .unwrap();
        approx(&y.to_f32(), &want, 1e-5);
    }

    #[test]
    fn softcap_changes_output() {
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 2, 2);
        let scale = 1.0f32;
        let q = [3.0f32, 4.0, -2.0, 1.0];
        let k = [2.0f32, 1.0, -1.0, 3.0];
        let v = [1.0f32, 0.0, 0.0, 1.0];
        let softcap = 2.0f32;
        let want = reference(
            &q,
            &k,
            &v,
            b,
            h,
            h,
            sq,
            sk,
            d,
            dv,
            scale,
            false,
            0,
            |_, _, _, _| 0.0,
        )
        .into_iter()
        .collect::<Vec<_>>();
        // With softcap, scores are squashed → different distribution.
        let want_capped = {
            // Reference with softcap applied on the raw scaled scores.
            let mut out = vec![0.0f32; sq * dv];
            for i in 0..sq {
                let mut scores = [0.0f32; 2];
                for (j, sc) in scores.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for p in 0..d {
                        acc += q[i * d + p] * k[j * d + p];
                    }
                    let s = acc * scale;
                    *sc = softcap * (s / softcap).tanh();
                }
                let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for sc in scores.iter_mut() {
                    *sc = (*sc - max).exp();
                    sum += *sc;
                }
                for sc in scores.iter_mut() {
                    *sc /= sum;
                }
                for c in 0..dv {
                    let mut acc = 0.0f32;
                    for (j, &p) in scores.iter().enumerate() {
                        acc += p * v[j * dv + c];
                    }
                    out[i * dv + c] = acc;
                }
            }
            out
        };

        let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel(Some(scale), false, None, None, 0, softcap)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        approx(&out.to_f32(), &want_capped, 1e-5);
        // Sanity: softcap actually changed the result vs. no-softcap.
        assert!(
            out.to_f32()
                .iter()
                .zip(&want)
                .any(|(a, b)| (a - b).abs() > 1e-3),
            "softcap should change the output"
        );
    }

    #[test]
    fn qk_matmul_output_mode0_is_scaled_scores() {
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 2, 2);
        let scale = 0.5f32;
        let q = [1.0f32, 2.0, 3.0, 4.0];
        let k = [1.0f32, 1.0, 2.0, 0.0];
        let v = [1.0f32, 0.0, 0.0, 1.0];
        let mut expected = [0.0f32; 4];
        for i in 0..sq {
            for j in 0..sk {
                let mut acc = 0.0f32;
                for p in 0..d {
                    acc += q[i * d + p] * k[j * d + p];
                }
                expected[i * sk + j] = acc * scale;
            }
        }
        let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
        let mut pk = Owned::zeros_f32(&[b, h, sk, d]);
        let mut pv = Owned::zeros_f32(&[b, h, sk, dv]);
        let mut qk = Owned::zeros_f32(&[b, h, sq, sk]);
        kernel(Some(scale), false, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                ],
                &mut [y.view_mut(), pk.view_mut(), pv.view_mut(), qk.view_mut()],
            )
            .unwrap();
        approx(&qk.to_f32(), &expected, 1e-6);
    }

    #[test]
    fn qk_matmul_output_mode3_is_softmax() {
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 2, 2);
        let scale = 0.5f32;
        let q = [1.0f32, 0.0, 0.0, 1.0];
        let k = [1.0f32, 3.0, 2.0, 4.0];
        let v = [1.0f32, 0.0, 0.0, 1.0];
        let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
        let mut pk = Owned::zeros_f32(&[b, h, sk, d]);
        let mut pv = Owned::zeros_f32(&[b, h, sk, dv]);
        let mut qk = Owned::zeros_f32(&[b, h, sq, sk]);
        kernel(Some(scale), false, None, None, 3, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                ],
                &mut [y.view_mut(), pk.view_mut(), pv.view_mut(), qk.view_mut()],
            )
            .unwrap();
        let probs = qk.to_f32();
        // Each softmax row sums to 1.
        assert!((probs[0] + probs[1] - 1.0).abs() < 1e-6);
        assert!((probs[2] + probs[3] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn large_logits_are_numerically_stable() {
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 3, 2, 2);
        let scale = 1.0f32;
        // Large magnitudes that would overflow a naive exp without max-subtract.
        let q = [100.0f32, 100.0, -100.0, -100.0];
        let k = [100.0f32, 100.0, -100.0, -100.0, 50.0, 50.0];
        let v = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel(Some(scale), false, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        assert!(out.to_f32().iter().all(|x| x.is_finite()));
    }

    #[test]
    fn factory_rejects_unsupported_qk_mode() {
        use nxrt_ir::{Attribute, NodeId};
        let mut node = Node::new(NodeId(0), "Attention", vec![], vec![]);
        node.attributes
            .insert("qk_matmul_output_mode".to_string(), Attribute::Int(5));
        let err = AttentionFactory { since_version: 24 }.create(&node, &[]);
        assert!(err.is_err(), "qk_matmul_output_mode=5 must be rejected");
    }

    #[test]
    fn factory_accepts_valid_attributes() {
        use nxrt_ir::{Attribute, NodeId};
        let mut node = Node::new(NodeId(0), "Attention", vec![], vec![]);
        node.attributes
            .insert("is_causal".to_string(), Attribute::Int(1));
        node.attributes
            .insert("scale".to_string(), Attribute::Float(0.25));
        node.attributes
            .insert("qk_matmul_output_mode".to_string(), Attribute::Int(3));
        assert!(
            AttentionFactory { since_version: 24 }
                .create(&node, &[])
                .is_ok()
        );
    }

    #[test]
    fn nonpad_kv_seqlen_rejected_for_opset23() {
        // The 7th input was added in opset 24; the v23 kernel must reject it.
        let (b, h, s, d, dv) = (1, 1, 2, 2, 2);
        let q = vec![0.1f32; b * h * s * d];
        let k = vec![0.1f32; b * h * s * d];
        let v = vec![0.1f32; b * h * s * dv];
        let seqlen = [2i64];
        let mut out = Owned::zeros_f32(&[b, h, s, dv]);
        let err = kernel_v(23, Some(0.5), false, None, None, 0, 0.0).execute(
            &[
                Owned::f32(&[b, h, s, d], &q).view(),
                Owned::f32(&[b, h, s, d], &k).view(),
                Owned::f32(&[b, h, s, dv], &v).view(),
                absent(),
                absent(),
                absent(),
                Owned::i64(&[b], &seqlen).view(),
            ],
            &mut [out.view_mut()],
        );
        assert!(err.is_err(), "nonpad_kv_seqlen must error for opset 23");
    }

    #[test]
    fn nonpad_kv_seqlen_rejected_with_past_cache() {
        // nonpad_kv_seqlen (external cache) is mutually exclusive with an in-op
        // past_key/past_value cache.
        let (b, h, s, d, dv) = (1, 1, 2, 2, 2);
        let q = vec![0.1f32; b * h * s * d];
        let k = vec![0.1f32; b * h * s * d];
        let v = vec![0.1f32; b * h * s * dv];
        let past_k = vec![0.1f32; b * h * s * d];
        let past_v = vec![0.1f32; b * h * s * dv];
        let seqlen = [2i64];
        let mut out = Owned::zeros_f32(&[b, h, s, dv]);
        let err = kernel_v(24, Some(0.5), false, None, None, 0, 0.0).execute(
            &[
                Owned::f32(&[b, h, s, d], &q).view(),
                Owned::f32(&[b, h, s, d], &k).view(),
                Owned::f32(&[b, h, s, dv], &v).view(),
                absent(),
                Owned::f32(&[b, h, s, d], &past_k).view(),
                Owned::f32(&[b, h, s, dv], &past_v).view(),
                Owned::i64(&[b], &seqlen).view(),
            ],
            &mut [out.view_mut()],
        );
        assert!(
            err.is_err(),
            "nonpad_kv_seqlen with past_key/past_value must error"
        );
    }

    #[test]
    fn non_divisible_gqa_errors() {
        // q_heads=3, kv_heads=2 → 3 % 2 != 0.
        let (b, qh, kvh, s, d, dv) = (1, 3, 2, 2, 2, 2);
        let q = vec![0.1f32; b * qh * s * d];
        let k = vec![0.1f32; b * kvh * s * d];
        let v = vec![0.1f32; b * kvh * s * dv];
        let mut out = Owned::zeros_f32(&[b, qh, s, dv]);
        let err = kernel(Some(0.5), false, None, None, 0, 0.0).execute(
            &[
                Owned::f32(&[b, qh, s, d], &q).view(),
                Owned::f32(&[b, kvh, s, d], &k).view(),
                Owned::f32(&[b, kvh, s, dv], &v).view(),
            ],
            &mut [out.view_mut()],
        );
        assert!(err.is_err(), "non-divisible GQA must error");
    }

    // ---- Job A: rejection-fix regression tests ----

    #[test]
    fn sqrt_scale_avoids_overflow() {
        // Bug 1: Q=K=1e30, scale=1e-30. The naive `Q·Kᵀ` = 1e60 overflows f32
        // *before* scaling; folding sqrt(scale) into each operand keeps the
        // score finite (~1e30).
        let (b, h, sq, sk, d, dv) = (1, 1, 1, 1, 1, 1);
        let q = [1e30f32];
        let k = [1e30f32];
        let v = [7.0f32];
        let scale = 1e-30f32;
        let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
        let mut pk = Owned::zeros_f32(&[b, h, sk, d]);
        let mut pv = Owned::zeros_f32(&[b, h, sk, dv]);
        let mut qk = Owned::zeros_f32(&[b, h, sq, sk]);
        kernel(Some(scale), false, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                ],
                &mut [y.view_mut(), pk.view_mut(), pv.view_mut(), qk.view_mut()],
            )
            .unwrap();
        // The naive unscaled product overflows; the folded score does not.
        assert!(!(1e30f32 * 1e30f32).is_finite());
        let score = qk.to_f32()[0];
        assert!(score.is_finite(), "score must be finite, got {score}");
        assert!((score - 1e30).abs() < 1e26, "score ~1e30, got {score}");
        approx(&y.to_f32(), &v, 1e-3);
    }

    #[test]
    fn scalar_bool_false_mask_zeros_all_rows() {
        // Bug 2: a rank-0 boolean `false` masks every score → all-zero output.
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 2, 2);
        let q = [1.0f32, 2.0, 3.0, 4.0];
        let k = [1.0f32, 0.0, 0.0, 1.0];
        let v = [5.0f32, 6.0, 7.0, 8.0];
        let mask = [false];
        let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel(Some(0.5), false, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                    Owned::bool_(&[], &mask).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        let got = out.to_f32();
        assert!(
            got.iter().all(|x| *x == 0.0),
            "scalar false → zero: {got:?}"
        );
    }

    #[test]
    fn scalar_bool_true_mask_is_noop() {
        // Bug 2: a rank-0 boolean `true` keeps every score (equivalent to no
        // mask), and is *not* mistaken for an omitted input.
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 3, 2, 2);
        let scale = 0.5f32;
        let q: Vec<f32> = (0..b * h * sq * d)
            .map(|i| (i as f32 * 0.2).sin())
            .collect();
        let k: Vec<f32> = (0..b * h * sk * d)
            .map(|i| (i as f32 * 0.1).cos())
            .collect();
        let v: Vec<f32> = (0..b * h * sk * dv).map(|i| i as f32 * 0.3).collect();
        let want = reference(
            &q,
            &k,
            &v,
            b,
            h,
            h,
            sq,
            sk,
            d,
            dv,
            scale,
            false,
            0,
            |_, _, _, _| 0.0,
        );
        let mask = [true];
        let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel(Some(scale), false, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                    Owned::bool_(&[], &mask).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        approx(&out.to_f32(), &want, 1e-5);
    }

    #[test]
    fn scalar_float_mask_adds_bias() {
        // Bug 2: a rank-0 float mask is added to every score.
        let (b, h, sq, sk, d, dv) = (1, 1, 1, 2, 2, 2);
        let scale = 0.5f32;
        let q = [1.0f32, 2.0];
        let k = [1.0f32, 0.0, 0.0, 1.0];
        let v = [1.0f32, 0.0, 0.0, 1.0];
        let bias = [3.0f32];
        let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
        let mut pk = Owned::zeros_f32(&[b, h, sk, d]);
        let mut pv = Owned::zeros_f32(&[b, h, sk, dv]);
        let mut qk = Owned::zeros_f32(&[b, h, sq, sk]);
        // qk mode 2 (v24) = scores after mask addition.
        kernel(Some(scale), false, None, None, 2, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                    Owned::f32(&[], &bias).view(),
                ],
                &mut [y.view_mut(), pk.view_mut(), pv.view_mut(), qk.view_mut()],
            )
            .unwrap();
        let mut expected = [0.0f32; 2];
        for (j, e) in expected.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for p in 0..d {
                acc += q[p] * k[j * d + p];
            }
            *e = acc * scale + 3.0;
        }
        approx(&qk.to_f32(), &expected, 1e-4);
    }

    #[test]
    fn negative_softcap_is_applied() {
        // Bug 3: softcap applies when nonzero (not only when > 0). A negative
        // softcap yields the same odd-function transform as its positive twin.
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 2, 2);
        let scale = 1.0f32;
        let q = [3.0f32, 4.0, -2.0, 1.0];
        let k = [2.0f32, 1.0, -1.0, 3.0];
        let v = [1.0f32, 0.0, 0.0, 1.0];
        let softcap = -2.0f32;
        let want = {
            let mut out = vec![0.0f32; sq * dv];
            for i in 0..sq {
                let mut scores = [0.0f32; 2];
                for (j, sc) in scores.iter_mut().enumerate() {
                    let mut acc = 0.0f32;
                    for p in 0..d {
                        acc += q[i * d + p] * k[j * d + p];
                    }
                    let s = acc * scale;
                    *sc = softcap * (s / softcap).tanh();
                }
                let max = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0;
                for sc in scores.iter_mut() {
                    *sc = (*sc - max).exp();
                    sum += *sc;
                }
                for sc in scores.iter_mut() {
                    *sc /= sum;
                }
                for c in 0..dv {
                    let mut acc = 0.0f32;
                    for (j, &p) in scores.iter().enumerate() {
                        acc += p * v[j * dv + c];
                    }
                    out[i * dv + c] = acc;
                }
            }
            out
        };
        let want_nocap = reference(
            &q,
            &k,
            &v,
            b,
            h,
            h,
            sq,
            sk,
            d,
            dv,
            scale,
            false,
            0,
            |_, _, _, _| 0.0,
        );
        let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel(Some(scale), false, None, None, 0, softcap)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        approx(&out.to_f32(), &want, 1e-5);
        assert!(
            out.to_f32()
                .iter()
                .zip(&want_nocap)
                .any(|(a, b)| (a - b).abs() > 1e-3),
            "negative softcap must change the output"
        );
    }

    // ---- Job B: opset-24 semantic deltas ----

    #[test]
    fn qk_modes_are_version_independent() {
        // All four modes have the SAME meaning across opsets 23–26 (the schema
        // descriptions are identical): 0 = raw scaled QK, 1 = after softcap,
        // 2 = after mask+softcap, 3 = after softmax. There is no 1↔2 swap.
        let (b, h, sq, sk, d, dv) = (1, 1, 1, 2, 2, 2);
        let scale = 0.5f32;
        let softcap = 3.0f32;
        let q = [1.0f32, 2.0];
        let k = [1.0f32, 1.0, 2.0, 0.0];
        let v = [1.0f32, 0.0, 0.0, 1.0];
        let maskv = [0.5f32, -1.0];
        let scaled: Vec<f32> = (0..sk)
            .map(|j| {
                let mut acc = 0.0f32;
                for p in 0..d {
                    acc += q[p] * k[j * d + p];
                }
                acc * scale
            })
            .collect();
        let capped: Vec<f32> = scaled
            .iter()
            .map(|s| softcap * (s / softcap).tanh())
            .collect();
        let masked: Vec<f32> = capped.iter().zip(&maskv).map(|(s, m)| s + m).collect();
        let softmaxed = {
            let max = masked.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let mut e: Vec<f32> = masked.iter().map(|s| (s - max).exp()).collect();
            let sum: f32 = e.iter().sum();
            for x in e.iter_mut() {
                *x /= sum;
            }
            e
        };
        let run = |ver: u32, mode: i64| {
            let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
            let mut pk = Owned::zeros_f32(&[b, h, sk, d]);
            let mut pv = Owned::zeros_f32(&[b, h, sk, dv]);
            let mut qk = Owned::zeros_f32(&[b, h, sq, sk]);
            kernel_v(ver, Some(scale), false, None, None, mode, softcap)
                .execute(
                    &[
                        Owned::f32(&[b, h, sq, d], &q).view(),
                        Owned::f32(&[b, h, sk, d], &k).view(),
                        Owned::f32(&[b, h, sk, dv], &v).view(),
                        Owned::f32(&[sq, sk], &maskv).view(),
                    ],
                    &mut [y.view_mut(), pk.view_mut(), pv.view_mut(), qk.view_mut()],
                )
                .unwrap();
            qk.to_f32()
        };
        approx(&run(24, 0), &scaled, 1e-5);
        approx(&run(23, 0), &scaled, 1e-5);
        approx(&run(24, 3), &softmaxed, 1e-5);
        approx(&run(23, 3), &softmaxed, 1e-5);
        // Modes are version-independent: 1 = after softcap, 2 = after mask.
        approx(&run(24, 1), &capped, 1e-5);
        approx(&run(24, 2), &masked, 1e-5);
        approx(&run(23, 1), &capped, 1e-5);
        approx(&run(23, 2), &masked, 1e-5);
    }

    #[test]
    fn nonpad_kv_seqlen_offset_positive() {
        // offset = nonpad - q_seq > 0 shifts the causal diagonal to the right.
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 4, 2, 2);
        let scale = 0.5f32;
        let q: Vec<f32> = (0..b * h * sq * d)
            .map(|i| (i as f32 * 0.3).sin())
            .collect();
        let k: Vec<f32> = (0..b * h * sk * d)
            .map(|i| (i as f32 * 0.2).cos())
            .collect();
        let v: Vec<f32> = (0..b * h * sk * dv).map(|i| i as f32 * 0.1).collect();
        let nonpad = [4i64];
        let offset = nonpad[0] - sq as i64; // 2
        let want = reference(
            &q,
            &k,
            &v,
            b,
            h,
            h,
            sq,
            sk,
            d,
            dv,
            scale,
            true,
            offset,
            |_, _, _, _| 0.0,
        );
        let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel_v(24, Some(scale), true, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                    absent(),
                    absent(),
                    absent(),
                    Owned::i64(&[b], &nonpad).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        approx(&out.to_f32(), &want, 1e-5);
    }

    #[test]
    fn nonpad_kv_seqlen_offset_zero_is_lower_triangular() {
        // offset = 0 recovers standard lower-triangular causal masking.
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 2, 2);
        let scale = 0.5f32;
        let q: Vec<f32> = (0..b * h * sq * d)
            .map(|i| (i as f32 * 0.3).sin())
            .collect();
        let k: Vec<f32> = (0..b * h * sk * d)
            .map(|i| (i as f32 * 0.2).cos())
            .collect();
        let v: Vec<f32> = (0..b * h * sk * dv).map(|i| i as f32 * 0.1).collect();
        let nonpad = [2i64];
        let want = reference(
            &q,
            &k,
            &v,
            b,
            h,
            h,
            sq,
            sk,
            d,
            dv,
            scale,
            true,
            0,
            |_, _, _, _| 0.0,
        );
        let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel_v(24, Some(scale), true, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                    absent(),
                    absent(),
                    absent(),
                    Owned::i64(&[b], &nonpad).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        approx(&out.to_f32(), &want, 1e-5);
    }

    #[test]
    fn nonpad_kv_seqlen_offset_negative_zeros_leading_rows() {
        // offset < 0 fully masks leading query rows → zero output rows (no NaN).
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 2, 2, 2);
        let scale = 0.5f32;
        let q: Vec<f32> = (0..b * h * sq * d)
            .map(|i| (i as f32 * 0.3 + 0.1).sin())
            .collect();
        let k: Vec<f32> = (0..b * h * sk * d)
            .map(|i| (i as f32 * 0.2).cos())
            .collect();
        let v: Vec<f32> = (0..b * h * sk * dv).map(|i| i as f32 * 0.1 + 0.2).collect();
        let nonpad = [1i64];
        let offset = nonpad[0] - sq as i64; // -1
        let want = reference(
            &q,
            &k,
            &v,
            b,
            h,
            h,
            sq,
            sk,
            d,
            dv,
            scale,
            true,
            offset,
            |_, _, _, _| 0.0,
        );
        let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel_v(24, Some(scale), true, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                    absent(),
                    absent(),
                    absent(),
                    Owned::i64(&[b], &nonpad).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        let got = out.to_f32();
        assert!(got.iter().all(|x| x.is_finite()), "no NaN/inf: {got:?}");
        approx(&got[0..dv], &[0.0, 0.0], 1e-6);
        approx(&got, &want, 1e-5);
    }

    #[test]
    fn nonpad_kv_seqlen_masks_padding_for_noncausal() {
        // is_causal=false with nonpad < kv_seq: keys j >= nonpad are padding in
        // the external KV cache and must contribute nothing, EVEN though no
        // causal frontier is present. Compare against a reference that masks
        // those keys to -inf, and assert it differs from the no-nonpad result.
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 4, 2, 2);
        let scale = 0.5f32;
        let q: Vec<f32> = (0..b * h * sq * d)
            .map(|i| (i as f32 * 0.3).sin())
            .collect();
        let k: Vec<f32> = (0..b * h * sk * d)
            .map(|i| (i as f32 * 0.2).cos())
            .collect();
        let v: Vec<f32> = (0..b * h * sk * dv).map(|i| i as f32 * 0.1).collect();
        let nonpad = [2i64];
        // Reference: non-causal, but padding keys (j >= nonpad) masked to -inf.
        let pad_bias = |_b: usize, _h: usize, _i: usize, j: usize| {
            if (j as i64) >= nonpad[0] {
                f32::NEG_INFINITY
            } else {
                0.0
            }
        };
        let want = reference(
            &q, &k, &v, b, h, h, sq, sk, d, dv, scale, false, 0, pad_bias,
        );
        // Sanity: the padding mask must actually change the result vs. no mask.
        let no_mask = reference(
            &q,
            &k,
            &v,
            b,
            h,
            h,
            sq,
            sk,
            d,
            dv,
            scale,
            false,
            0,
            |_, _, _, _| 0.0,
        );
        assert!(
            want.iter().zip(&no_mask).any(|(a, c)| (a - c).abs() > 1e-4),
            "padding mask must differ from the unmasked result"
        );
        let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel_v(24, Some(scale), false, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                    absent(),
                    absent(),
                    absent(),
                    Owned::i64(&[b], &nonpad).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        let got = out.to_f32();
        assert!(got.iter().all(|x| x.is_finite()), "no NaN/inf: {got:?}");
        approx(&got, &want, 1e-5);
    }

    #[test]
    fn nonpad_kv_seqlen_causal_and_padding_compose() {
        // Causal + nonpad together: padding keys beyond nonpad are masked AND
        // the causal frontier holds. The kernel offset is nonpad - q_seq.
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 4, 2, 2);
        let scale = 0.5f32;
        let q: Vec<f32> = (0..b * h * sq * d)
            .map(|i| (i as f32 * 0.3).sin())
            .collect();
        let k: Vec<f32> = (0..b * h * sk * d)
            .map(|i| (i as f32 * 0.2).cos())
            .collect();
        let v: Vec<f32> = (0..b * h * sk * dv).map(|i| i as f32 * 0.1).collect();
        let nonpad = [3i64];
        let offset = nonpad[0] - sq as i64; // 1
        // Reference: causal frontier (via offset) intersected with padding mask.
        let pad_bias = |_b: usize, _h: usize, _i: usize, j: usize| {
            if (j as i64) >= nonpad[0] {
                f32::NEG_INFINITY
            } else {
                0.0
            }
        };
        let want = reference(
            &q, &k, &v, b, h, h, sq, sk, d, dv, scale, true, offset, pad_bias,
        );
        let mut out = Owned::zeros_f32(&[b, h, sq, dv]);
        kernel_v(24, Some(scale), true, None, None, 0, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                    absent(),
                    absent(),
                    absent(),
                    Owned::i64(&[b], &nonpad).view(),
                ],
                &mut [out.view_mut()],
            )
            .unwrap();
        let got = out.to_f32();
        assert!(got.iter().all(|x| x.is_finite()), "no NaN/inf: {got:?}");
        approx(&got, &want, 1e-5);
    }

    #[test]
    fn nonpad_kv_seqlen_qk_output_reflects_padding_mask() {
        // mode-2 (after-mask) qk output must be -inf at padding key positions,
        // and mode-3 (post-softmax) must be 0 there, for non-causal attention.
        let (b, h, sq, sk, d, dv) = (1, 1, 2, 3, 2, 2);
        let scale = 0.5f32;
        let q: Vec<f32> = (0..b * h * sq * d)
            .map(|i| (i as f32 * 0.3).sin())
            .collect();
        let k: Vec<f32> = (0..b * h * sk * d)
            .map(|i| (i as f32 * 0.2).cos())
            .collect();
        let v: Vec<f32> = (0..b * h * sk * dv).map(|i| i as f32 * 0.1).collect();
        let nonpad = [2i64];

        // mode 2: after-mask scores. Padding column j=2 must be -inf.
        let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
        let mut pk = Owned::zeros_f32(&[b, h, sk, d]);
        let mut pv = Owned::zeros_f32(&[b, h, sk, dv]);
        let mut qk = Owned::zeros_f32(&[b, h, sq, sk]);
        kernel_v(24, Some(scale), false, None, None, 2, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                    absent(),
                    absent(),
                    absent(),
                    Owned::i64(&[b], &nonpad).view(),
                ],
                &mut [y.view_mut(), pk.view_mut(), pv.view_mut(), qk.view_mut()],
            )
            .unwrap();
        let masked = qk.to_f32();
        for i in 0..sq {
            assert_eq!(
                masked[i * sk + 2],
                f32::NEG_INFINITY,
                "mode-2 padding column must be -inf"
            );
            assert!(masked[i * sk].is_finite() && masked[i * sk + 1].is_finite());
        }

        // mode 3: post-softmax probabilities. Padding column must be 0, and each
        // row's valid probabilities sum to 1.
        let mut y3 = Owned::zeros_f32(&[b, h, sq, dv]);
        let mut pk3 = Owned::zeros_f32(&[b, h, sk, d]);
        let mut pv3 = Owned::zeros_f32(&[b, h, sk, dv]);
        let mut qk3 = Owned::zeros_f32(&[b, h, sq, sk]);
        kernel_v(24, Some(scale), false, None, None, 3, 0.0)
            .execute(
                &[
                    Owned::f32(&[b, h, sq, d], &q).view(),
                    Owned::f32(&[b, h, sk, d], &k).view(),
                    Owned::f32(&[b, h, sk, dv], &v).view(),
                    absent(),
                    absent(),
                    absent(),
                    Owned::i64(&[b], &nonpad).view(),
                ],
                &mut [
                    y3.view_mut(),
                    pk3.view_mut(),
                    pv3.view_mut(),
                    qk3.view_mut(),
                ],
            )
            .unwrap();
        let probs = qk3.to_f32();
        for i in 0..sq {
            assert_eq!(probs[i * sk + 2], 0.0, "mode-3 padding prob must be 0");
            let s = probs[i * sk] + probs[i * sk + 1];
            assert!((s - 1.0).abs() < 1e-6, "valid probs must sum to 1: {s}");
        }
    }

    #[test]
    fn attention_3d_transpose_writeback_accepts_uninitialized_output_buffer() {
        use nxrt_ep_api::{DevicePtr, DevicePtrMut};
        use nxrt_ir::{DeviceId, compute_contiguous_strides};
        use std::mem::MaybeUninit;

        // Multiple heads and tokens require a token-major result. Accelerate
        // writes those columns directly and other backends transpose on output.
        let (b, h, sq, sk, d, dv) = (1usize, 2usize, 2usize, 2usize, 2usize, 2usize);
        let q: Vec<f32> = (0..b * sq * h * d)
            .map(|i| (i as f32 - 3.0) * 0.25)
            .collect();
        let k: Vec<f32> = (0..b * sk * h * d)
            .map(|i| (i as f32 - 4.0) * 0.2)
            .collect();
        let v: Vec<f32> = (0..b * sk * h * dv)
            .map(|i| (i as f32 + 1.0) * 0.1)
            .collect();
        let q_shape = [b, sq, h * d];
        let k_shape = [b, sk, h * d];
        let v_shape = [b, sk, h * dv];
        let q_st = compute_contiguous_strides(&q_shape).unwrap();
        let k_st = compute_contiguous_strides(&k_shape).unwrap();
        let v_st = compute_contiguous_strides(&v_shape).unwrap();
        let qv = TensorView::new(
            DevicePtr(q.as_ptr().cast()),
            DataType::Float32,
            &q_shape,
            &q_st,
            DeviceId::cpu(),
        );
        let kv = TensorView::new(
            DevicePtr(k.as_ptr().cast()),
            DataType::Float32,
            &k_shape,
            &k_st,
            DeviceId::cpu(),
        );
        let vv = TensorView::new(
            DevicePtr(v.as_ptr().cast()),
            DataType::Float32,
            &v_shape,
            &v_st,
            DeviceId::cpu(),
        );

        let mut y_uninit = vec![MaybeUninit::<f32>::uninit(); b * sq * h * dv];
        let y_out = TensorMut::new(
            DevicePtrMut(y_uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &v_shape,
            &v_st,
            DeviceId::cpu(),
        );
        kernel(Some(0.5), false, Some(h), Some(h), 0, 0.0)
            .execute(&[qv, kv, vv], &mut [y_out])
            .unwrap();
        let got: Vec<f32> = y_uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        assert!(got.iter().all(|v| v.is_finite()));

        // Rank-4 Q/K/V exercises `direct_out == true` into genuinely uninitialized `MaybeUninit<f32>`.
        let q4_shape = [b, h, sq, d];
        let k4_shape = [b, h, sk, d];
        let v4_shape = [b, h, sk, dv];
        let q4_st = compute_contiguous_strides(&q4_shape).unwrap();
        let k4_st = compute_contiguous_strides(&k4_shape).unwrap();
        let v4_st = compute_contiguous_strides(&v4_shape).unwrap();
        let q4v = TensorView::new(
            DevicePtr(q.as_ptr().cast()),
            DataType::Float32,
            &q4_shape,
            &q4_st,
            DeviceId::cpu(),
        );
        let k4v = TensorView::new(
            DevicePtr(k.as_ptr().cast()),
            DataType::Float32,
            &k4_shape,
            &k4_st,
            DeviceId::cpu(),
        );
        let v4v = TensorView::new(
            DevicePtr(v.as_ptr().cast()),
            DataType::Float32,
            &v4_shape,
            &v4_st,
            DeviceId::cpu(),
        );
        let mut y4_uninit = vec![MaybeUninit::<f32>::uninit(); b * h * sq * dv];
        let y4_out = TensorMut::new(
            DevicePtrMut(y4_uninit.as_mut_ptr().cast()),
            DataType::Float32,
            &v4_shape,
            &v4_st,
            DeviceId::cpu(),
        );
        kernel(Some(0.5), false, None, None, 0, 0.0)
            .execute(&[q4v, k4v, v4v], &mut [y4_out])
            .unwrap();
        let got4: Vec<f32> = y4_uninit
            .into_iter()
            .map(|s| unsafe { s.assume_init() })
            .collect();
        assert!(got4.iter().all(|v| v.is_finite()));
    }
    /// Byte-identical migration guard: runs the kernel over a broad battery of
    /// configurations and writes the raw f32 *bit patterns* of every output to
    /// the file named by `ATTN_GOLDEN_DUMP`. Run pre- and post-migration and
    /// diff the two dumps to prove bit-for-bit equivalence. `#[ignore]` so it
    /// only runs when invoked explicitly.
    #[test]
    #[ignore]
    fn byte_identical_capture() {
        use std::fmt::Write as _;
        let path = std::env::var("ATTN_GOLDEN_DUMP")
            .unwrap_or_else(|_| "attn_golden_dump.txt".to_string());
        let mut out = String::new();

        // Deterministic case runner: dumps every output slot's bits.
        let mut dump = |name: &str, outs: &[Owned]| {
            let _ = write!(out, "CASE {name}");
            for o in outs {
                let _ = write!(out, " |");
                for x in o.to_f32() {
                    let _ = write!(out, " {:08x}", x.to_bits());
                }
            }
            out.push('\n');
        };

        // Sweep: rank (3D/4D), causal, softcap, qk_mode, GQA group, with a KV
        // cache and a float mask, over deterministic conformance inputs.
        let mut idx = 0usize;
        for &rank4 in &[true, false] {
            for &causal in &[false, true] {
                for &softcap in &[0.0f32, 20.0, -15.0] {
                    for qk_mode in 0..=3i64 {
                        for &(qh, kvh) in &[(2usize, 2usize), (4, 2), (2, 1)] {
                            idx += 1;
                            let (b, sq, sk, d, dv) = (2usize, 3usize, 3usize, 4usize, 4usize);
                            let q = conformance_values(b * qh * sq * d, idx);
                            let k = conformance_values(b * kvh * sk * d, idx + 1);
                            let v = conformance_values(b * kvh * sk * dv, idx + 2);
                            let want_qk = true;
                            let ker =
                                kernel(Some(0.3), causal, Some(qh), Some(kvh), qk_mode, softcap);
                            let mut y;
                            let mut pk = Owned::zeros_f32(&[b, kvh, sk, d]);
                            let mut pv = Owned::zeros_f32(&[b, kvh, sk, dv]);
                            let mut qk = Owned::zeros_f32(&[b, qh, sq, sk]);
                            let (qi, ki, vi);
                            if rank4 {
                                y = Owned::zeros_f32(&[b, qh, sq, dv]);
                                qi = Owned::f32(&[b, qh, sq, d], &q);
                                ki = Owned::f32(&[b, kvh, sk, d], &k);
                                vi = Owned::f32(&[b, kvh, sk, dv], &v);
                            } else {
                                y = Owned::zeros_f32(&[b, sq, qh * dv]);
                                // 3D layout: (b, seq, heads*dim) from the bhsd data.
                                let q3 = bhsd_to_bsh(&q, b, qh, sq, d);
                                let k3 = bhsd_to_bsh(&k, b, kvh, sk, d);
                                let v3 = bhsd_to_bsh(&v, b, kvh, sk, dv);
                                qi = Owned::f32(&[b, sq, qh * d], &q3);
                                ki = Owned::f32(&[b, sk, kvh * d], &k3);
                                vi = Owned::f32(&[b, sk, kvh * dv], &v3);
                            }
                            let _ = want_qk;
                            ker.execute(
                                &[qi.view(), ki.view(), vi.view()],
                                &mut [y.view_mut(), pk.view_mut(), pv.view_mut(), qk.view_mut()],
                            )
                            .unwrap();
                            dump(
                                &format!(
                                    "sweep r4={rank4} causal={causal} softcap={softcap} qk={qk_mode} qh={qh} kvh={kvh}"
                                ),
                                &[y, pk, pv, qk],
                            );
                        }
                    }
                }
            }
        }

        // Float additive mask (4D, broadcast over heads).
        {
            let (b, h, sq, sk, d, dv) = (1, 2, 2, 3, 3, 2);
            let q = conformance_values(b * h * sq * d, 7);
            let k = conformance_values(b * h * sk * d, 8);
            let v = conformance_values(b * h * sk * dv, 9);
            let mask = conformance_values(sq * sk, 11);
            let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
            kernel(Some(0.4), false, None, None, 2, 0.0)
                .execute(
                    &[
                        Owned::f32(&[b, h, sq, d], &q).view(),
                        Owned::f32(&[b, h, sk, d], &k).view(),
                        Owned::f32(&[b, h, sk, dv], &v).view(),
                        Owned::f32(&[1, 1, sq, sk], &mask).view(),
                    ],
                    &mut [y.view_mut()],
                )
                .unwrap();
            dump("float_mask", &[y]);
        }

        // Bool mask, including a fully-masked row.
        {
            let (b, h, sq, sk, d, dv) = (1, 1, 2, 3, 2, 2);
            let q = conformance_values(b * h * sq * d, 13);
            let k = conformance_values(b * h * sk * d, 14);
            let v = conformance_values(b * h * sk * dv, 15);
            let mask = [true, false, false, false, false, false];
            let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
            kernel(Some(0.5), false, None, None, 0, 0.0)
                .execute(
                    &[
                        Owned::f32(&[b, h, sq, d], &q).view(),
                        Owned::f32(&[b, h, sk, d], &k).view(),
                        Owned::f32(&[b, h, sk, dv], &v).view(),
                        Owned::bool_(&[b, sq, sk], &mask).view(),
                    ],
                    &mut [y.view_mut()],
                )
                .unwrap();
            dump("bool_mask_fully_masked_row", &[y]);
        }

        // KV cache concat + present outputs (4D).
        {
            let (b, h, sq, past, cur, d, dv) = (1, 2, 2, 2, 2, 3, 3);
            let q = conformance_values(b * h * sq * d, 21);
            let pk = conformance_values(b * h * past * d, 22);
            let pv = conformance_values(b * h * past * dv, 23);
            let ck = conformance_values(b * h * cur * d, 24);
            let cv = conformance_values(b * h * cur * dv, 25);
            let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
            let mut prk = Owned::zeros_f32(&[b, h, past + cur, d]);
            let mut prv = Owned::zeros_f32(&[b, h, past + cur, dv]);
            kernel(Some(0.3), true, None, None, 0, 0.0)
                .execute(
                    &[
                        Owned::f32(&[b, h, sq, d], &q).view(),
                        Owned::f32(&[b, h, cur, d], &ck).view(),
                        Owned::f32(&[b, h, cur, dv], &cv).view(),
                        absent(),
                        Owned::f32(&[b, h, past, d], &pk).view(),
                        Owned::f32(&[b, h, past, dv], &pv).view(),
                    ],
                    &mut [y.view_mut(), prk.view_mut(), prv.view_mut()],
                )
                .unwrap();
            dump("kv_cache", &[y, prk, prv]);
        }

        // nonpad_kv_seqlen: positive/zero/negative offsets + qk modes.
        for &(off_name, nonpad) in &[("pos", 3i64), ("zero", 2), ("neg", 1)] {
            for qk_mode in [2i64, 3] {
                let (b, h, sq, sk, d, dv) = (1, 1, 2, 3, 2, 2);
                let q = conformance_values(b * h * sq * d, 31);
                let k = conformance_values(b * h * sk * d, 32);
                let v = conformance_values(b * h * sk * dv, 33);
                let seq = [nonpad];
                let mut y = Owned::zeros_f32(&[b, h, sq, dv]);
                let mut pk = Owned::zeros_f32(&[b, h, sk, d]);
                let mut pv = Owned::zeros_f32(&[b, h, sk, dv]);
                let mut qk = Owned::zeros_f32(&[b, h, sq, sk]);
                kernel_v(24, Some(0.5), true, None, None, qk_mode, 0.0)
                    .execute(
                        &[
                            Owned::f32(&[b, h, sq, d], &q).view(),
                            Owned::f32(&[b, h, sk, d], &k).view(),
                            Owned::f32(&[b, h, sk, dv], &v).view(),
                            absent(),
                            absent(),
                            absent(),
                            Owned::i64(&[b], &seq).view(),
                        ],
                        &mut [y.view_mut(), pk.view_mut(), pv.view_mut(), qk.view_mut()],
                    )
                    .unwrap();
                dump(&format!("nonpad_{off_name}_qk{qk_mode}"), &[y, pk, pv, qk]);
            }
        }

        std::fs::write(&path, out).unwrap();
        eprintln!("wrote golden dump to {path}");
    }

    #[test]
    fn attention_bf16_matches_widened_f32_reference() {
        let q = Owned::bf16(&[1, 1, 2, 2], &[1., -1., 0., 2.]);
        let k = Owned::bf16(&[1, 1, 2, 2], &[1., 0., 0., 1.]);
        let v = Owned::bf16(&[1, 1, 2, 2], &[2., -1., -2., 3.]);
        let mut out = Owned::zeros(DataType::BFloat16, &[1, 1, 2, 2]);
        kernel(Some(1.), false, Some(1), Some(1), 0, 0.)
            .execute(&[q.view(), k.view(), v.view()], &mut [out.view_mut()])
            .unwrap();
        let expected = reference(
            &q.to_bf16_as_f32(),
            &k.to_bf16_as_f32(),
            &v.to_bf16_as_f32(),
            1,
            1,
            1,
            2,
            2,
            2,
            2,
            1.,
            false,
            0,
            |_, _, _, _| 0.,
        );
        let expected: Vec<_> = expected
            .into_iter()
            .map(half::bf16::from_f32)
            .map(half::bf16::to_f32)
            .collect();
        assert_eq!(out.to_bf16_as_f32(), expected);
    }
}
