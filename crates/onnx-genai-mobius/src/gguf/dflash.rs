//! DFlash2 speculative sidecar GGUF parser (`general.architecture = "dflash"`).
//!
//! Validates all DFlash2 metadata and tensor roles directly against the GGUF
//! header without touching tensor payloads. When the sidecar omits
//! `token_embd.weight` or `output.weight` (as in `dflash-Qwen4-35B-A3B-Q8_0.gguf`),
//! those roles are resolved zero-copy from the companion trunk GGUF index.

use std::collections::{BTreeMap, BTreeSet};

use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue, GgufTensorMetadata};

use crate::{MobiusError, Result, component::TensorBinding};

fn invalid(what: impl AsRef<str>, detail: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("DFlash2 GGUF {}: {detail}", what.as_ref()))
}

#[derive(Clone, Debug, PartialEq)]
pub struct DFlash2Metadata {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub ffn_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub rope_dim: usize,
    pub rope_base: f64,
    pub rms_epsilon: f32,
    pub block_size: usize,
    pub conv_kernel_size: usize,
    pub conv_group_size: usize,
    pub selector_rank: usize,
    pub selector_top_k: usize,
    pub logit_scale: f32,
    pub sliding_window: usize,
    pub causal_attn: bool,
    pub mask_token_id: u32,
    pub vocab_size: usize,
    pub target_layers: Vec<usize>,
    /// True when `token_embd.weight` was resolved from the companion trunk GGUF.
    pub shared_token_embd: bool,
    /// True when `output.weight` was resolved from the companion trunk GGUF.
    pub shared_output_head: bool,
    /// True when the shared trunk head comes from a tied `token_embd.weight`
    /// and is bound under the distinct initializer name `"trunk.tied_output.weight"`.
    pub shared_tied_output_head: bool,
}

#[derive(Clone, Debug)]
pub struct DFlash2ConvRoles {
    pub base: TensorBinding,
    pub proj: TensorBinding,
}

#[derive(Clone, Debug)]
pub struct DFlash2LayerRoles {
    pub attn_norm: TensorBinding,
    pub attn_q: TensorBinding,
    pub attn_k: TensorBinding,
    pub attn_v: TensorBinding,
    pub attn_output: TensorBinding,
    pub attn_q_norm: TensorBinding,
    pub attn_k_norm: TensorBinding,
    pub attn_conv: Option<DFlash2ConvRoles>,
    pub ffn_norm: TensorBinding,
    pub ffn_gate: TensorBinding,
    pub ffn_up: TensorBinding,
    pub ffn_down: TensorBinding,
    pub ffn_conv: Option<DFlash2ConvRoles>,
}

#[derive(Clone, Debug)]
pub struct DFlash2Facts {
    pub metadata: DFlash2Metadata,
    pub token_embd: TensorBinding,
    pub output_head: TensorBinding,
    pub fc: TensorBinding,
    pub enc_output_norm: TensorBinding,
    pub output_norm: TensorBinding,
    pub selector_hidden: TensorBinding,
    pub selector_predecessor: TensorBinding,
    pub selector_successor: TensorBinding,
    pub layers: Vec<DFlash2LayerRoles>,
}

fn to_binding(name: &str, t: &GgufTensorMetadata) -> Result<TensorBinding> {
    let logical = t.decoded_shape.as_ref().unwrap_or(&t.storage.shape).clone();
    if logical.is_empty() || logical.iter().any(|&d| d == 0 || i64::try_from(d).is_err()) {
        return Err(invalid(
            name,
            format!("invalid logical shape {logical:?}; expected positive INT64 dimensions"),
        ));
    }
    if t.packed_format.is_none() && !t.storage.dtype.is_float() {
        return Err(invalid(
            name,
            format!(
                "unsupported non-float unpacked storage dtype {:?}",
                t.storage.dtype
            ),
        ));
    }
    Ok(TensorBinding {
        name: name.to_owned(),
        storage_dtype: t.storage.dtype,
        storage_shape: t.storage.shape.clone(),
        logical_shape: logical,
        packed_format: t.packed_format.map(str::to_owned),
    })
}

fn meta_usize(index: &GgufIndex<'_>, key: &str) -> Result<usize> {
    match index.metadata.get(key) {
        Some(GgufMetadataValue::Uint32(v)) => Ok(*v as usize),
        Some(GgufMetadataValue::Uint64(v)) => {
            usize::try_from(*v).map_err(|_| invalid(key, "value overflows usize"))
        }
        Some(GgufMetadataValue::Int32(v)) if *v >= 0 => Ok(*v as usize),
        Some(GgufMetadataValue::Int64(v)) if *v >= 0 => {
            usize::try_from(*v).map_err(|_| invalid(key, "value overflows usize"))
        }
        Some(other) => Err(invalid(
            key,
            format!("expected unsigned integer, got {other:?}"),
        )),
        None => Err(invalid(key, "required metadata key missing")),
    }
}

fn meta_usize_opt(index: &GgufIndex<'_>, key: &str) -> Result<Option<usize>> {
    if !index.metadata.contains_key(key) {
        return Ok(None);
    }
    meta_usize(index, key).map(Some)
}

fn meta_f64_opt(index: &GgufIndex<'_>, key: &str) -> Result<Option<f64>> {
    match index.metadata.get(key) {
        None => Ok(None),
        Some(GgufMetadataValue::Float32(v)) if v.is_finite() => Ok(Some(f64::from(*v))),
        Some(GgufMetadataValue::Float64(v)) if v.is_finite() => Ok(Some(*v)),
        Some(other) => Err(invalid(
            key,
            format!("expected finite float, got {other:?}"),
        )),
    }
}

fn meta_usize_array(index: &GgufIndex<'_>, key: &str) -> Result<Vec<usize>> {
    match index.metadata.get(key) {
        Some(GgufMetadataValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items.iter() {
                let val = item.map_err(|e| invalid(key, format!("invalid array element: {e}")))?;
                let v =
                    match val {
                        GgufMetadataValue::Uint32(v) => v as usize,
                        GgufMetadataValue::Uint64(v) => usize::try_from(v)
                            .map_err(|_| invalid(key, "element overflows usize"))?,
                        GgufMetadataValue::Int32(v) if v >= 0 => v as usize,
                        GgufMetadataValue::Int64(v) if v >= 0 => usize::try_from(v)
                            .map_err(|_| invalid(key, "element overflows usize"))?,
                        other => {
                            return Err(invalid(
                                key,
                                format!("expected integer array element, got {other:?}"),
                            ));
                        }
                    };
                out.push(v);
            }
            if out.is_empty() {
                return Err(invalid(key, "array must not be empty"));
            }
            Ok(out)
        }
        Some(other) => Err(invalid(key, format!("expected array, got {other:?}"))),
        None => Err(invalid(key, "required metadata array missing")),
    }
}

impl DFlash2Facts {
    /// Parse a DFlash2 GGUF index, resolving omitted `token_embd.weight` /
    /// `output.weight` from `trunk_index` when supplied.
    pub fn from_indices(
        index: &GgufIndex<'_>,
        trunk_index: Option<&GgufIndex<'_>>,
        max_layers: usize,
        max_tensors: usize,
    ) -> Result<Self> {
        let arch = match index.metadata.get("general.architecture") {
            Some(GgufMetadataValue::String(s)) => *s,
            other => {
                return Err(invalid(
                    "general.architecture",
                    format!("expected string \"dflash\", got {other:?}"),
                ));
            }
        };
        if arch != "dflash" {
            return Err(invalid(
                "general.architecture",
                format!("expected \"dflash\", got {arch:?}"),
            ));
        }
        if index.tensors.len() > max_tensors {
            return Err(invalid(
                "tensors",
                format!(
                    "tensor count {} exceeds limit {max_tensors}",
                    index.tensors.len()
                ),
            ));
        }

        let num_layers = meta_usize(index, "dflash.block_count")?;
        if num_layers == 0 || num_layers > max_layers {
            return Err(invalid(
                "dflash.block_count",
                format!("layer count {num_layers} out of 1..={max_layers}"),
            ));
        }
        let hidden_size = meta_usize(index, "dflash.embedding_length")?;
        let ffn_size = meta_usize(index, "dflash.feed_forward_length")?;
        let num_heads = meta_usize(index, "dflash.attention.head_count")?;
        let num_kv_heads = meta_usize(index, "dflash.attention.head_count_kv")?;
        if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(invalid(
                "dflash.attention.head_count",
                format!("invalid GQA heads {num_heads} / kv_heads {num_kv_heads}"),
            ));
        }
        let key_len = meta_usize_opt(index, "dflash.attention.key_length")?
            .unwrap_or(hidden_size / num_heads);
        let val_len = meta_usize_opt(index, "dflash.attention.value_length")?.unwrap_or(key_len);
        if key_len == 0 || key_len != val_len {
            return Err(invalid(
                "dflash.attention.key_length",
                format!(
                    "DFlash2 requires matching key_length ({key_len}) and value_length ({val_len})"
                ),
            ));
        }
        let head_dim = key_len;
        let rope_dim = meta_usize_opt(index, "dflash.rope.dimension_count")?.unwrap_or(head_dim);
        if rope_dim == 0 || rope_dim > head_dim || rope_dim % 2 != 0 {
            return Err(invalid(
                "dflash.rope.dimension_count",
                format!("invalid rope_dim {rope_dim} for head_dim {head_dim}"),
            ));
        }
        let rope_base = meta_f64_opt(index, "dflash.rope.freq_base")?.unwrap_or(10_000_000.0);
        let rms_epsilon =
            meta_f64_opt(index, "dflash.attention.layer_norm_rms_epsilon")?.unwrap_or(1e-6) as f32;
        let block_size = meta_usize(index, "dflash.block_size")?;
        if block_size < 2 || block_size > 16 {
            return Err(invalid(
                "dflash.block_size",
                format!("unsupported block_size {block_size} (expected 2..=16)"),
            ));
        }
        let conv_kernel_size = meta_usize(index, "dflash.conv_kernel_size")?;
        let conv_group_size = meta_usize(index, "dflash.conv_group_size")?;
        if conv_kernel_size == 0 || conv_group_size == 0 || hidden_size % conv_group_size != 0 {
            return Err(invalid(
                "dflash.conv_group_size",
                format!(
                    "hidden_size ({hidden_size}) must be divisible by conv_group_size ({conv_group_size}) with positive conv_kernel_size ({conv_kernel_size})"
                ),
            ));
        }
        let selector_rank = meta_usize(index, "dflash.selector_rank")?;
        let selector_top_k = meta_usize(index, "dflash.selector_top_k")?;
        if selector_rank == 0 || selector_top_k == 0 || selector_top_k > 64 {
            return Err(invalid(
                "dflash.selector_top_k",
                format!("invalid selector rank={selector_rank}, top_k={selector_top_k}"),
            ));
        }
        let logit_scale = meta_f64_opt(index, "dflash.logit_scale")?.unwrap_or(1.0) as f32;
        let sliding_window =
            meta_usize_opt(index, "dflash.attention.sliding_window")?.unwrap_or(2048);
        if sliding_window == 0 {
            return Err(invalid(
                "dflash.attention.sliding_window",
                "sliding_window must be positive",
            ));
        }
        let causal_attn = match index.metadata.get("dflash.attention.causal") {
            None => false,
            Some(GgufMetadataValue::Bool(b)) => *b,
            Some(other) => {
                return Err(invalid(
                    "dflash.attention.causal",
                    format!("expected bool, got {other:?}"),
                ));
            }
        };
        let mask_token_id_usize = meta_usize(index, "tokenizer.ggml.mask_token_id")?;
        let mask_token_id = u32::try_from(mask_token_id_usize).map_err(|_| {
            invalid(
                "tokenizer.ggml.mask_token_id",
                "mask token id overflows u32",
            )
        })?;
        let target_layers = meta_usize_array(index, "dflash.target_layers")?;

        let mut used = BTreeSet::new();

        let (token_embd, shared_token_embd) =
            if let Some(meta) = index.tensors.get("token_embd.weight") {
                used.insert("token_embd.weight".to_owned());
                (to_binding("token_embd.weight", meta)?, false)
            } else {
                let trunk = trunk_index.ok_or_else(|| {
                invalid(
                    "token_embd.weight",
                    "DFlash2 sidecar omits token_embd.weight and requires its companion trunk GGUF",
                )
            })?;
                let meta = trunk.tensors.get("token_embd.weight").ok_or_else(|| {
                    invalid(
                        "token_embd.weight",
                        "companion trunk GGUF is missing token_embd.weight",
                    )
                })?;
                (to_binding("token_embd.weight", meta)?, true)
            };
        if token_embd.logical_shape.len() != 2 || token_embd.logical_shape[1] != hidden_size {
            return Err(invalid(
                "token_embd.weight",
                format!(
                    "expected [vocab, {hidden_size}], got {:?}",
                    token_embd.logical_shape
                ),
            ));
        }
        let vocab_size = token_embd.logical_shape[0];

        let (output_head, shared_output_head, shared_tied_output_head) =
            if let Some(meta) = index.tensors.get("output.weight") {
                used.insert("output.weight".to_owned());
                (to_binding("output.weight", meta)?, false, false)
            } else {
                let trunk = trunk_index.ok_or_else(|| {
                    invalid(
                        "output.weight",
                        "DFlash2 sidecar omits output.weight and requires its companion trunk GGUF",
                    )
                })?;
                if let Some(meta) = trunk.tensors.get("output.weight") {
                    (to_binding("output.weight", meta)?, true, false)
                } else if let Some(meta) = trunk.tensors.get("token_embd.weight") {
                    if shared_token_embd {
                        // Both embedding and tied head come from the trunk's single `token_embd.weight`.
                        (to_binding("token_embd.weight", meta)?, true, false)
                    } else {
                        // Sidecar owns `token_embd.weight`: use a distinct initializer name for the borrowed trunk head.
                        (to_binding("trunk.tied_output.weight", meta)?, true, true)
                    }
                } else {
                    return Err(invalid(
                        "output.weight",
                        "companion trunk GGUF is missing output.weight",
                    ));
                }
            };
        if output_head.logical_shape != [vocab_size, hidden_size] {
            return Err(invalid(
                "output.weight",
                format!(
                    "expected [{vocab_size}, {hidden_size}], got {:?}",
                    output_head.logical_shape
                ),
            ));
        }

        let mut req_sidecar = |name: &str, expected: &[usize]| -> Result<TensorBinding> {
            let meta = index
                .tensors
                .get(name)
                .ok_or_else(|| invalid(name, "required DFlash2 tensor missing"))?;
            let b = to_binding(name, meta)?;
            if b.logical_shape != expected {
                return Err(invalid(
                    name,
                    format!(
                        "logical shape {:?}, expected {:?}",
                        b.logical_shape, expected
                    ),
                ));
            }
            used.insert(name.to_owned());
            Ok(b)
        };

        let enc_in = target_layers
            .len()
            .checked_mul(hidden_size)
            .ok_or_else(|| invalid("dflash.target_layers", "encoder input width overflow"))?;
        let fc = req_sidecar("fc.weight", &[hidden_size, enc_in])?;
        let enc_output_norm = req_sidecar("enc.output_norm.weight", &[hidden_size])?;
        let output_norm = req_sidecar("output_norm.weight", &[hidden_size])?;
        let selector_hidden = req_sidecar("selector_hidden.weight", &[selector_rank, hidden_size])?;
        let selector_predecessor =
            req_sidecar("selector_predecessor.weight", &[vocab_size, selector_rank])?;
        let selector_successor =
            req_sidecar("selector_successor.weight", &[vocab_size, selector_rank])?;

        let n_groups = hidden_size / conv_group_size;
        let conv_proj_out = 2 * conv_kernel_size * n_groups;
        let q_out = num_heads * head_dim;
        let kv_out = num_kv_heads * head_dim;

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            let p = |suffix: &str| format!("blk.{i}.{suffix}");
            let attn_norm = req_sidecar(&p("attn_norm.weight"), &[hidden_size])?;
            let attn_q = req_sidecar(&p("attn_q.weight"), &[q_out, hidden_size])?;
            let attn_k = req_sidecar(&p("attn_k.weight"), &[kv_out, hidden_size])?;
            let attn_v = req_sidecar(&p("attn_v.weight"), &[kv_out, hidden_size])?;
            let attn_output = req_sidecar(&p("attn_output.weight"), &[hidden_size, q_out])?;
            let attn_q_norm = req_sidecar(&p("attn_q_norm.weight"), &[head_dim])?;
            let attn_k_norm = req_sidecar(&p("attn_k_norm.weight"), &[head_dim])?;
            let attn_conv = if index.tensors.contains_key(&p("attn_conv_proj.weight")) {
                let base = req_sidecar(&p("attn_conv_base"), &[2, conv_kernel_size, hidden_size])?;
                let proj = req_sidecar(&p("attn_conv_proj.weight"), &[conv_proj_out, hidden_size])?;
                if base.storage_dtype != DataType::Float32 || base.packed_format.is_some() {
                    return Err(invalid(
                        &base.name,
                        "expected plain F32 attn_conv_base tensor",
                    ));
                }
                Some(DFlash2ConvRoles { base, proj })
            } else {
                None
            };
            let ffn_norm = req_sidecar(&p("ffn_norm.weight"), &[hidden_size])?;
            let ffn_gate = req_sidecar(&p("ffn_gate.weight"), &[ffn_size, hidden_size])?;
            let ffn_up = req_sidecar(&p("ffn_up.weight"), &[ffn_size, hidden_size])?;
            let ffn_down = req_sidecar(&p("ffn_down.weight"), &[hidden_size, ffn_size])?;
            let ffn_conv = if index.tensors.contains_key(&p("ffn_conv_proj.weight")) {
                let base = req_sidecar(&p("ffn_conv_base"), &[2, conv_kernel_size, hidden_size])?;
                let proj = req_sidecar(&p("ffn_conv_proj.weight"), &[conv_proj_out, hidden_size])?;
                if base.storage_dtype != DataType::Float32 || base.packed_format.is_some() {
                    return Err(invalid(
                        &base.name,
                        "expected plain F32 ffn_conv_base tensor",
                    ));
                }
                Some(DFlash2ConvRoles { base, proj })
            } else {
                None
            };
            layers.push(DFlash2LayerRoles {
                attn_norm,
                attn_q,
                attn_k,
                attn_v,
                attn_output,
                attn_q_norm,
                attn_k_norm,
                attn_conv,
                ffn_norm,
                ffn_gate,
                ffn_up,
                ffn_down,
                ffn_conv,
            });
        }

        let unused: Vec<&String> = index
            .tensors
            .keys()
            .filter(|name| !used.contains(name.as_str()))
            .collect();
        if !unused.is_empty() {
            return Err(invalid(
                "tensors",
                format!(
                    "unconsumed DFlash2 GGUF tensor(s): {:?}",
                    &unused[..unused.len().min(6)]
                ),
            ));
        }

        Ok(Self {
            metadata: DFlash2Metadata {
                num_layers,
                hidden_size,
                ffn_size,
                num_heads,
                num_kv_heads,
                head_dim,
                rope_dim,
                rope_base,
                rms_epsilon,
                block_size,
                conv_kernel_size,
                conv_group_size,
                selector_rank,
                selector_top_k,
                logit_scale,
                sliding_window,
                causal_attn,
                mask_token_id,
                vocab_size,
                target_layers,
                shared_token_embd,
                shared_output_head,
                shared_tied_output_head,
            },
            token_embd,
            output_head,
            fc,
            enc_output_norm,
            output_norm,
            selector_hidden,
            selector_predecessor,
            selector_successor,
            layers,
        })
    }

    pub fn inject_bindings(&self) -> Vec<TensorBinding> {
        let mut by_name = BTreeMap::new();
        let mut add = |b: &TensorBinding| {
            by_name.entry(b.name.clone()).or_insert_with(|| b.clone());
        };
        add(&self.fc);
        add(&self.enc_output_norm);
        for layer in &self.layers {
            add(&layer.attn_k);
            add(&layer.attn_v);
            add(&layer.attn_k_norm);
        }
        by_name.into_values().collect()
    }

    pub fn draft_bindings(&self) -> Vec<TensorBinding> {
        let mut by_name = BTreeMap::new();
        let mut add = |b: &TensorBinding| {
            by_name.entry(b.name.clone()).or_insert_with(|| b.clone());
        };
        add(&self.token_embd);
        add(&self.output_head);
        add(&self.output_norm);
        add(&self.selector_hidden);
        for layer in &self.layers {
            add(&layer.attn_norm);
            add(&layer.attn_q);
            add(&layer.attn_k);
            add(&layer.attn_v);
            add(&layer.attn_output);
            add(&layer.attn_q_norm);
            add(&layer.attn_k_norm);
            if let Some(conv) = &layer.attn_conv {
                add(&conv.base);
                add(&conv.proj);
            }
            add(&layer.ffn_norm);
            add(&layer.ffn_gate);
            add(&layer.ffn_up);
            add(&layer.ffn_down);
            if let Some(conv) = &layer.ffn_conv {
                add(&conv.base);
                add(&conv.proj);
            }
        }
        by_name.into_values().collect()
    }
}
