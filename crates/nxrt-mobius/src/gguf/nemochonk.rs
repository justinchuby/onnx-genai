//! NemoChonk source contract: wide residuals, grouped delta products, sparse MQA,
//! and latent routed experts. The GGUF header declares per-layer topology.
use super::BuildOptions;
use super::dense::{bindings, optional_layer_integer, scalar};
use super::modern_dense::{invalid, opt_bool, opt_f64, opt_usize, validate_common_header};
use crate::Result;
use crate::component::{LinearWeights, TensorBinding};
use crate::models::nemochonk::{
    Definition, Ffn, FfnKind, Gdp, Layer, Mixer, MoeFfn, Mqa, MtpBlock, NemoChonk, Norm, Stream,
    Topology,
};
use nxrt_ir::DataType;
use nxrt_loader::{GgufIndex, GgufMetadataValue as M};
use std::collections::BTreeMap;

const P: &str = "nemochonk";

fn field(key: &str) -> String {
    format!("{P}.{key}")
}

fn role_rank(key: &str) -> usize {
    // The rank is a property of the tensor role, not the first non-singleton
    // dimension. A one-row projection or one-expert bank retains that axis.
    let mut tail = key.rsplit('.');
    let extension = tail.next();
    let role = tail.next().unwrap_or("");
    if extension == Some("bias")
        || role.ends_with("_norm")
        || role.ends_with("_read")
        || role.ends_with("_write")
        || matches!(role, "ssm_a" | "enorm" | "hnorm")
    {
        1
    } else if matches!(role, "ffn_up_exps" | "ffn_down_exps") {
        3
    } else {
        2
    }
}

fn required(t: &BTreeMap<String, TensorBinding>, key: &str) -> Result<String> {
    if t.contains_key(key) {
        Ok(key.to_string())
    } else {
        Err(invalid(
            key,
            "NemoChonk requires this original weight; restore the complete GGUF group",
        ))
    }
}

fn linear(t: &BTreeMap<String, TensorBinding>, stem: &str) -> Result<LinearWeights> {
    let weight = required(t, &format!("{stem}.weight"))?;
    let bias = format!("{stem}.bias");
    Ok(LinearWeights {
        weight,
        bias: t.contains_key(&bias).then_some(bias),
    })
}

fn norm(t: &BTreeMap<String, TensorBinding>, stem: &str) -> Result<Norm> {
    Ok(Norm {
        scale: required(t, &format!("{stem}.weight"))?,
        bias: {
            let b = format!("{stem}.bias");
            t.contains_key(&b).then_some(b)
        },
    })
}

fn rms_norm(t: &BTreeMap<String, TensorBinding>, stem: &str) -> Result<Norm> {
    let n = norm(t, stem)?;
    if let Some(bias) = &n.bias {
        return Err(invalid(
            bias,
            "this RMS normalization has no bias; supply the original scale-only tensor",
        ));
    }
    Ok(n)
}

fn streams(t: &BTreeMap<String, TensorBinding>, stem: &str) -> Result<Stream> {
    Ok(Stream {
        read: required(t, &format!("{stem}_read.weight"))?,
        write: required(t, &format!("{stem}_write.weight"))?,
        mix: required(t, &format!("{stem}_mix.weight"))?,
    })
}

fn shape<'a>(t: &'a BTreeMap<String, TensorBinding>, key: &str) -> Result<&'a [usize]> {
    t.get(key)
        .map(|t| t.logical_shape.as_slice())
        .ok_or_else(|| invalid(key, "missing weight geometry"))
}

fn positive(key: &str, n: usize) -> Result<usize> {
    if n == 0 {
        Err(invalid(key, "must be positive"))
    } else {
        Ok(n)
    }
}

fn checked_product(key: &str, a: usize, b: usize) -> Result<usize> {
    positive(
        key,
        a.checked_mul(b)
            .ok_or_else(|| invalid(key, "dimension product overflows"))?,
    )
}

fn expect_shape(t: &BTreeMap<String, TensorBinding>, key: &str, dims: &[usize]) -> Result<()> {
    let actual = shape(t, key)?;
    if actual != dims {
        return Err(invalid(
            key,
            format!("expected {dims:?}, got {actual:?}; use a matching GGUF export"),
        ));
    }
    Ok(())
}

pub(super) fn resolve(index: &GgufIndex<'_>, options: BuildOptions) -> Result<NemoChonk> {
    resolve_for_task(index, options, false)
}

pub(super) fn resolve_mtp(index: &GgufIndex<'_>, options: BuildOptions) -> Result<NemoChonk> {
    resolve_for_task(index, options, true)
}

pub(super) fn validate_mtp_pair(target: &GgufIndex<'_>, draft: &GgufIndex<'_>) -> Result<()> {
    let incompatible = |key: &str| {
        invalid(
            key,
            "NemoChonk target and MTP sidecar disagree; use the companion trained for the loaded target",
        )
    };
    for index in [target, draft] {
        if !matches!(
            index.metadata.get("general.architecture"),
            Some(M::String(P))
        ) {
            return Err(incompatible("general.architecture"));
        }
    }
    for name in ["embedding_length", "context_length"] {
        let key = field(name);
        if scalar(target, &key)? != scalar(draft, &key)? {
            return Err(incompatible(&key));
        }
    }
    let key = field("block_count");
    if scalar(target, &key)?.checked_add(1) != Some(scalar(draft, &key)?) {
        return Err(incompatible(&key));
    }
    let key = "tokenizer.ggml.tokens";
    let (Some(M::Array(a)), Some(M::Array(b))) =
        (target.metadata.get(key), draft.metadata.get(key))
    else {
        return Err(incompatible(key));
    };
    if a.len() != b.len() {
        return Err(incompatible(key));
    }
    let rows = |index: &GgufIndex<'_>, name: &str| {
        let tensor = index.tensors.get(name).ok_or_else(|| incompatible(name))?;
        let shape = tensor
            .decoded_shape
            .as_deref()
            .unwrap_or(&tensor.storage.shape);
        let hidden = scalar(index, &field("embedding_length"))?;
        let (leading, &[vocab, width]) = shape
            .split_last_chunk::<2>()
            .ok_or_else(|| incompatible(name))?;
        if leading.iter().all(|&d| d == 1) && width == hidden {
            Ok(vocab)
        } else {
            Err(incompatible(name))
        }
    };
    let target_embeddings = rows(target, "token_embd.weight")?;
    let draft_embeddings = rows(draft, "token_embd.weight")?;
    let target_logits = rows(target, "output.weight")?;
    let draft_logits = rows(draft, "output.weight")?;
    if draft_embeddings < a.len()
        || target_embeddings < a.len()
        || target_logits > draft_embeddings
        || draft_logits > target_embeddings.min(draft_embeddings)
        || draft_logits != target_logits
    {
        return Err(invalid(
            "MTP token ranges",
            format!(
                "token table has {} IDs; target embedding/logits have {target_embeddings}/{target_logits} rows, draft has {draft_embeddings}/{draft_logits}; use the matching standalone draft with the same output token range",
                a.len(),
            ),
        ));
    }
    for (x, y) in a.iter().zip(b.iter()) {
        if !matches!((x?, y?), (M::String(x), M::String(y)) if x == y) {
            return Err(incompatible(key));
        }
    }
    Ok(())
}

fn resolve_for_task(
    index: &GgufIndex<'_>,
    options: BuildOptions,
    draft: bool,
) -> Result<NemoChonk> {
    let layers = validate_common_header(index, P, options)?;
    if options.cache_dtype != DataType::Float32 {
        return Err(invalid(
            "cache dtype",
            format!(
                "NemoChonk uses Float32 state in this importer, got {:?}; select Float32 GGUF cache storage",
                options.cache_dtype
            ),
        ));
    }
    let nextn = opt_usize(index, &field("nextn_predict_layers"))?.unwrap_or(0);
    if nextn != usize::from(draft) || (draft && layers < 2) {
        return Err(invalid(
            &field("nextn_predict_layers"),
            if draft {
                "expected a single trailing MTP block after the trunk inventory; supply the standalone NemoChonk MTP sidecar"
            } else {
                "the decoder task does not load MTP weights; pass the base shards as the decoder and load the MTP sidecar separately"
            },
        ));
    }
    if index.tensors.len() > options.max_tensors {
        return Err(invalid(
            "tensor inventory",
            format!(
                "{} exceeds max_tensors={}",
                index.tensors.len(),
                options.max_tensors
            ),
        ));
    }
    let hidden = positive(
        &field("embedding_length"),
        scalar(index, &field("embedding_length"))?,
    )?;
    let context = positive(
        &field("context_length"),
        scalar(index, &field("context_length"))?,
    )?;
    let epsilon = opt_f64(index, &field("attention.layer_norm_rms_epsilon"))?.ok_or_else(|| {
        invalid(
            &field("attention.layer_norm_rms_epsilon"),
            "required RMS epsilon missing",
        )
    })? as f32;
    let idx_epsilon = opt_f64(index, &field("attention.layer_norm_epsilon"))?.ok_or_else(|| {
        invalid(
            &field("attention.layer_norm_epsilon"),
            "required indexer LayerNorm epsilon missing",
        )
    })? as f32;
    if !epsilon.is_finite() || epsilon <= 0.0 || !idx_epsilon.is_finite() || idx_epsilon <= 0.0 {
        return Err(invalid(
            "normalization epsilon",
            "RMS and indexer LayerNorm epsilon must be finite and positive",
        ));
    }
    let mut tensors = bindings(index);
    for (name, tensor) in &mut tensors {
        tensor.trim_leading_singletons(role_rank(name));
    }
    let embedding = required(&tensors, "token_embd.weight")?;
    let output = required(&tensors, "output.weight")?;
    let emb_dims = shape(&tensors, &embedding)?;
    let out_dims = shape(&tensors, &output)?;
    if emb_dims.len() != 2 || emb_dims[1] != hidden || out_dims.len() != 2 || out_dims[1] != hidden
    {
        return Err(invalid(
            "token embedding / output",
            format!(
                "expected [vocab,{hidden}] after removing redundant leading singleton axes; got {emb_dims:?} / {out_dims:?}"
            ),
        ));
    }
    let (input_vocab, output_vocab) = (emb_dims[0], out_dims[0]);
    if let Some(v) = opt_usize(index, &field("vocab_size"))?
        && v != input_vocab
    {
        return Err(invalid(
            &field("vocab_size"),
            format!("declares {v} but input embedding has {input_vocab} rows"),
        ));
    }
    let lanes = scalar(index, &field("hyper_connection.count"))?;
    positive(&field("hyper_connection.count"), lanes)?;
    let trunk_head = if draft {
        if tensors.contains_key("blk.0.attn_norm.weight")
            || tensors.contains_key("output_norm.weight")
        {
            return Err(invalid(
                "MTP inventory",
                "supply the standalone NemoChonk MTP sidecar, not an inline trunk-and-draft GGUF",
            ));
        }
        None
    } else {
        let head = required(&tensors, "hc_head_read.weight")?;
        expect_shape(&tensors, &head, &[lanes])?;
        let output_norm = rms_norm(&tensors, "output_norm")?;
        expect_shape(&tensors, &output_norm.scale, &[hidden])?;
        Some((head, output_norm))
    };

    let experts = positive(
        &field("expert_count"),
        scalar(index, &field("expert_count"))?,
    )?;
    let selected = positive(
        &field("expert_used_count"),
        scalar(index, &field("expert_used_count"))?,
    )?;
    if selected > experts {
        return Err(invalid(
            &field("expert_used_count"),
            format!("selected {selected} exceeds {experts} experts"),
        ));
    }
    let shared_count = scalar(index, &field("expert_shared_count"))?;
    if shared_count != 1 {
        return Err(invalid(
            &field("expert_shared_count"),
            format!("NemoChonk supports exactly one shared expert, got {shared_count}"),
        ));
    }
    let gating = scalar(index, &field("expert_gating_func"))?;
    if gating != 2 {
        return Err(invalid(
            &field("expert_gating_func"),
            format!("expected sigmoid (2), got {gating}"),
        ));
    }
    let bias_space = match index.metadata.get(field("router_bias_space").as_str()) {
        Some(M::String("score")) => false,
        Some(M::String("logit")) => true,
        Some(v) => {
            return Err(invalid(
                &field("router_bias_space"),
                format!("expected score or logit, got {v:?}"),
            ));
        }
        None => {
            return Err(invalid(
                &field("router_bias_space"),
                "required router selection bias space is missing",
            ));
        }
    };
    let latent = positive(
        &field("moe_latent_size"),
        scalar(index, &field("moe_latent_size"))?,
    )?;
    let moe_scale = opt_f64(index, &field("expert_weights_scale"))?.unwrap_or(1.0) as f32;
    let moe_norm = opt_bool(index, &field("expert_weights_norm"))?.unwrap_or(true);
    if !moe_scale.is_finite() || moe_scale <= 0.0 {
        return Err(invalid(
            &field("expert_weights_scale"),
            "must be finite and positive",
        ));
    }

    let idx_heads = positive(
        &field("attention.indexer.head_count"),
        scalar(index, &field("attention.indexer.head_count"))?,
    )?;
    let idx_dim = positive(
        &field("attention.indexer.key_length"),
        scalar(index, &field("attention.indexer.key_length"))?,
    )?;
    let top_k = positive(
        &field("attention.indexer.top_k"),
        scalar(index, &field("attention.indexer.top_k"))?,
    )?;
    let attn_heads = positive(
        &field("attention.head_count"),
        scalar(index, &field("attention.head_count"))?,
    )?;
    let attn_dim = positive(
        &field("attention.key_length"),
        scalar(index, &field("attention.key_length"))?,
    )?;
    let value_dim = scalar(index, &field("attention.value_length"))?;
    if value_dim != attn_dim {
        return Err(invalid(
            &field("attention.value_length"),
            format!("NemoChonk MQA requires equal key/value widths, got {attn_dim}/{value_dim}"),
        ));
    }

    let groups = positive(
        &field("ssm.group_count"),
        scalar(index, &field("ssm.group_count"))?,
    )?;
    let state = positive(
        &field("ssm.state_size"),
        scalar(index, &field("ssm.state_size"))?,
    )?;
    let inner = positive(
        &field("ssm.inner_size"),
        scalar(index, &field("ssm.inner_size"))?,
    )?;
    let rank = scalar(index, &field("ssm.time_step_rank"))?;
    let conv = scalar(index, &field("ssm.conv_kernel"))?;
    let decay_min = opt_f64(index, &field("ssm.decay_min"))?.map(|n| n as f32);
    if conv == 0 || rank != groups || !inner.is_multiple_of(groups) || inner / groups > state {
        return Err(invalid(
            "GDP geometry",
            format!(
                "expected positive convolution width, rank equal to groups, and inner divisible by groups with value width at most state; got state={state}, conv={conv}, rank={rank}, groups={groups}, inner={inner}"
            ),
        ));
    }
    if decay_min.is_some_and(|n| !n.is_finite() || n >= 0.0) {
        return Err(invalid(
            &field("ssm.decay_min"),
            "when present, decay lower bound must be finite and negative",
        ));
    }
    let value = inner / groups;

    let mut resolved = Vec::with_capacity(if draft { 0 } else { layers });
    let mut draft_block = None;
    for i in (if draft { layers - 1 } else { 0 })..layers {
        let stem = format!("blk.{i}");
        let attn_norm = rms_norm(&tensors, &format!("{stem}.attn_norm"))?;
        expect_shape(&tensors, &attn_norm.scale, &[hidden])?;

        let kv = optional_layer_integer(index, &field("attention.head_count_kv"), i, layers)?
            .ok_or_else(|| {
                invalid(
                    &field("attention.head_count_kv"),
                    "NemoChonk requires per-layer mixer inventory",
                )
            })?;
        let mixer = if kv == 0 && !draft {
            let q = linear(&tensors, &format!("{stem}.attn_q"))?;
            let k = linear(&tensors, &format!("{stem}.attn_k"))?;
            let v = linear(&tensors, &format!("{stem}.attn_v"))?;
            let gate = linear(&tensors, &format!("{stem}.attn_gate"))?;
            let output = linear(&tensors, &format!("{stem}.attn_output"))?;
            let beta = linear(&tensors, &format!("{stem}.ssm_beta"))?;
            let beta_shape = shape(&tensors, &beta.weight)?;
            let steps = match beta_shape {
                &[width, input] if width > 0 && width.is_multiple_of(groups) && input == hidden => {
                    width / groups
                }
                _ => {
                    return Err(invalid(
                        &beta.weight,
                        format!(
                            "GDP beta must be [groups * updates, {hidden}] with groups={groups} and positive updates; got {beta_shape:?}"
                        ),
                    ));
                }
            };
            expect_shape(
                &tensors,
                &q.weight,
                &[checked_product("GDP Q", groups, state)?, hidden],
            )?;
            expect_shape(
                &tensors,
                &k.weight,
                &[
                    checked_product("GDP K", checked_product("GDP K", groups, state)?, steps)?,
                    hidden,
                ],
            )?;
            expect_shape(
                &tensors,
                &v.weight,
                &[checked_product("GDP V", inner, steps)?, hidden],
            )?;
            expect_shape(&tensors, &gate.weight, &[inner, hidden])?;
            expect_shape(&tensors, &output.weight, &[hidden, inner])?;
            let conv_key = required(&tensors, &format!("{stem}.ssm_conv1d.weight"))?;
            let conv_channels = state.checked_add(value)
                .and_then(|n| n.checked_mul(steps))
                .and_then(|n| n.checked_add(state))
                .and_then(|n| n.checked_mul(groups))
                .filter(|&n| i64::try_from(n).is_ok())
                .ok_or_else(|| invalid(&conv_key, "GDP convolution channel count exceeds INT64; check group, state and update dimensions"))?;
            expect_shape(&tensors, &conv_key, &[conv_channels, conv])?;
            let alpha = linear(&tensors, &format!("{stem}.ssm_alpha"))?;
            expect_shape(&tensors, &alpha.weight, &[groups, hidden])?;
            let dt = required(&tensors, &format!("{stem}.ssm_dt.bias"))?;
            let a = required(&tensors, &format!("{stem}.ssm_a.weight"))?;
            expect_shape(&tensors, &dt, &[groups])?;
            expect_shape(&tensors, &a, &[groups])?;
            let n = rms_norm(&tensors, &format!("{stem}.ssm_norm"))?;
            expect_shape(&tensors, &n.scale, &[inner])?;
            Mixer::Gdp(Gdp {
                steps,
                conv_channels,
                q,
                k,
                v,
                gate,
                output,
                conv: conv_key,
                alpha,
                beta,
                dt,
                a,
                norm: n.scale,
            })
        } else {
            if kv != 1 {
                return Err(invalid(
                    &field("attention.head_count_kv"),
                    format!("layer {i}: NemoChonk attention requires 1 KV head, got {kv}"),
                ));
            }
            let q = linear(&tensors, &format!("{stem}.attn_q"))?;
            let k = linear(&tensors, &format!("{stem}.attn_k"))?;
            let v = linear(&tensors, &format!("{stem}.attn_v"))?;
            let output = linear(&tensors, &format!("{stem}.attn_output"))?;
            expect_shape(
                &tensors,
                &q.weight,
                &[checked_product("MQA Q", attn_heads, attn_dim)?, hidden],
            )?;
            expect_shape(&tensors, &k.weight, &[attn_dim, hidden])?;
            expect_shape(&tensors, &v.weight, &[attn_dim, hidden])?;
            expect_shape(
                &tensors,
                &output.weight,
                &[hidden, checked_product("MQA output", attn_heads, attn_dim)?],
            )?;
            let q_norm = norm(&tensors, &format!("{stem}.indexer.q_norm"))?;
            let k_norm = norm(&tensors, &format!("{stem}.indexer.k_norm"))?;
            expect_shape(&tensors, &q_norm.scale, &[hidden])?;
            expect_shape(&tensors, &k_norm.scale, &[idx_dim])?;
            if q_norm.bias.is_none() || k_norm.bias.is_none() {
                return Err(invalid(
                    &stem,
                    "NemoChonk indexer Q and K use affine LayerNorm, not RMSNorm",
                ));
            }
            let iq = linear(&tensors, &format!("{stem}.indexer.attn_q_b"))?;
            let ik = linear(&tensors, &format!("{stem}.indexer.attn_k"))?;
            let iw = linear(&tensors, &format!("{stem}.indexer.proj"))?;
            expect_shape(
                &tensors,
                &iq.weight,
                &[checked_product("indexer Q", idx_heads, idx_dim)?, hidden],
            )?;
            expect_shape(&tensors, &ik.weight, &[idx_dim, hidden])?;
            expect_shape(&tensors, &iw.weight, &[idx_heads, hidden])?;
            Mixer::Mqa(Mqa {
                q,
                k,
                v,
                output,
                idx_q: iq,
                idx_k: ik,
                idx_w: iw,
                q_norm,
                k_norm,
            })
        };

        let dense_ff =
            optional_layer_integer(index, &field("feed_forward_length"), i, layers)?.unwrap_or(0);
        let expert_ff =
            optional_layer_integer(index, &field("expert_feed_forward_length"), i, layers)?
                .unwrap_or(0);
        if dense_ff > 0 && expert_ff > 0 {
            return Err(invalid(
                &stem,
                "layer declares both dense and routed FFN; retain a single explicit FFN topology",
            ));
        }
        if draft && (dense_ff != 0 || expert_ff == 0) {
            return Err(invalid(&stem, "MTP requires one latent routed FFN"));
        }
        let ffn = if dense_ff == 0 && expert_ff == 0 {
            None
        } else {
            let n = rms_norm(&tensors, &format!("{stem}.ffn_norm"))?;
            expect_shape(&tensors, &n.scale, &[hidden])?;
            if dense_ff > 0 {
                let up = linear(&tensors, &format!("{stem}.ffn_up"))?;
                let down = linear(&tensors, &format!("{stem}.ffn_down"))?;
                expect_shape(&tensors, &up.weight, &[dense_ff, hidden])?;
                expect_shape(&tensors, &down.weight, &[hidden, dense_ff])?;
                Some(Ffn {
                    norm: n,
                    stream: resolved_stream(&tensors, &format!("{stem}.hc_ffn"), lanes)?,
                    kind: FfnKind::Dense { up, down },
                })
            } else {
                let pre = rms_norm(&tensors, &format!("{stem}.ffn_pre_exp_norm"))?;
                let routed = rms_norm(&tensors, &format!("{stem}.ffn_routed_norm"))?;
                expect_shape(&tensors, &pre.scale, &[hidden])?;
                expect_shape(&tensors, &routed.scale, &[latent])?;
                let router = linear(&tensors, &format!("{stem}.ffn_gate_inp"))?;
                let selection_bias = required(&tensors, &format!("{stem}.exp_probs_b.bias"))?;
                let latent_down = linear(&tensors, &format!("{stem}.ffn_latent_down"))?;
                let latent_up = linear(&tensors, &format!("{stem}.ffn_latent_up"))?;
                let up = required(&tensors, &format!("{stem}.ffn_up_exps.weight"))?;
                let down = required(&tensors, &format!("{stem}.ffn_down_exps.weight"))?;
                let shared_up = linear(&tensors, &format!("{stem}.ffn_up_shexp"))?;
                let shared_down = linear(&tensors, &format!("{stem}.ffn_down_shexp"))?;
                expect_shape(&tensors, &router.weight, &[experts, hidden])?;
                expect_shape(&tensors, &selection_bias, &[experts])?;
                expect_shape(&tensors, &latent_down.weight, &[latent, hidden])?;
                expect_shape(&tensors, &latent_up.weight, &[hidden, latent])?;
                expect_shape(&tensors, &up, &[experts, expert_ff, latent])?;
                expect_shape(&tensors, &down, &[experts, latent, expert_ff])?;
                expect_shape(&tensors, &shared_up.weight, &[expert_ff, hidden])?;
                expect_shape(&tensors, &shared_down.weight, &[hidden, expert_ff])?;
                let moe = MoeFfn {
                    pre,
                    routed,
                    router,
                    selection_bias,
                    latent_down,
                    latent_up,
                    up,
                    down,
                    shared_up,
                    shared_down,
                };
                if draft {
                    let Mixer::Mqa(mixer) = mixer else {
                        return Err(invalid(&stem, "MTP requires multi-query attention"));
                    };
                    let nextn = format!("{stem}.nextn");
                    let embed_norm = rms_norm(&tensors, &format!("{nextn}.enorm"))?;
                    let hidden_norm = rms_norm(&tensors, &format!("{nextn}.hnorm"))?;
                    let output_norm = rms_norm(&tensors, &format!("{nextn}.shared_head_norm"))?;
                    for norm in [&embed_norm, &hidden_norm, &output_norm] {
                        expect_shape(&tensors, &norm.scale, &[hidden])?;
                    }
                    let projection = linear(&tensors, &format!("{nextn}.eh_proj"))?;
                    expect_shape(
                        &tensors,
                        &projection.weight,
                        &[
                            hidden,
                            checked_product("MTP concatenated hidden", hidden, 2)?,
                        ],
                    )?;
                    draft_block = Some(Box::new(MtpBlock {
                        embed_norm,
                        hidden_norm,
                        projection,
                        attn_norm,
                        mixer,
                        ffn_norm: n,
                        moe,
                        output_norm,
                    }));
                    continue;
                }
                let shortcut = required(&tensors, &format!("{stem}.hc_moe_read.weight"))?;
                expect_shape(&tensors, &shortcut, &[lanes])?;
                Some(Ffn {
                    norm: n,
                    stream: resolved_stream(&tensors, &format!("{stem}.hc_ffn"), lanes)?,
                    kind: FfnKind::Moe {
                        block: Box::new(moe),
                        shortcut,
                    },
                })
            }
        };
        resolved.push(Layer {
            attn_norm,
            attn_stream: resolved_stream(&tensors, &format!("{stem}.hc_attn"), lanes)?,
            mixer,
            ffn,
        });
    }
    NemoChonk::new(Definition {
        hidden,
        context,
        input_vocab,
        output_vocab,
        epsilon,
        idx_epsilon,
        lanes,
        groups,
        state,
        inner,
        conv,
        decay_min,
        idx_heads,
        idx_dim,
        top_k,
        attn_heads,
        attn_dim,
        selected,
        moe_scale,
        moe_norm,
        bias_logit: bias_space,
        embedding,
        output,
        topology: if let Some((head, output_norm)) = trunk_head {
            Topology::Trunk {
                head,
                output_norm,
                layers: resolved,
            }
        } else {
            Topology::Draft(
                draft_block
                    .ok_or_else(|| invalid("MTP topology", "missing resolved draft block"))?,
            )
        },
        tensors,
    })
}

fn resolved_stream(
    tensors: &BTreeMap<String, TensorBinding>,
    stem: &str,
    lanes: usize,
) -> Result<Stream> {
    let stream = streams(tensors, stem)?;
    for key in [&stream.read, &stream.write] {
        expect_shape(tensors, key, &[lanes])?;
    }
    expect_shape(tensors, &stream.mix, &[lanes, lanes])?;
    Ok(stream)
}
