//! GGUF frontends for RWKV-6 (`rwkv6`, `rwkv6qwen2`) and RWKV-7 (`rwkv7`,
//! `arwkv7`) recurrent language models.
use super::BuildOptions;
use super::dense::{bindings, layer_integer, scalar};
use super::modern_dense::{
    invalid, norm_epsilon, opt_usize, resolve_output_head, validate_common_header,
};
use crate::Result;
use crate::component::{LinearWeights, TensorBinding};
use crate::models::dense::NormalizationKind;
use crate::models::rwkv::{
    Rwkv6Lerp, Rwkv6TimeMix, Rwkv7TimeMix, RwkvChannelMix, RwkvDecoder, RwkvDefinition,
    RwkvLayerDefinition, RwkvNorm, RwkvTimeMix,
};
use onnx_runtime_loader::GgufIndex;
use std::collections::BTreeMap;

pub(crate) fn supports(arch: &str) -> bool {
    matches!(arch, "rwkv6" | "rwkv6qwen2" | "rwkv7" | "arwkv7")
}

fn opt_linear(tensors: &BTreeMap<String, TensorBinding>, stem: &str) -> Option<LinearWeights> {
    let weight = format!("{stem}.weight");
    if !tensors.contains_key(&weight) {
        return None;
    }
    let bias = format!("{stem}.bias");
    Some(LinearWeights {
        weight,
        bias: tensors.contains_key(&bias).then_some(bias),
    })
}

fn req_linear(tensors: &BTreeMap<String, TensorBinding>, stem: &str) -> Result<LinearWeights> {
    opt_linear(tensors, stem).ok_or_else(|| {
        invalid(
            &format!("{stem}.weight"),
            "missing required RWKV linear weight tensor",
        )
    })
}

fn req_tensor(tensors: &BTreeMap<String, TensorBinding>, name: &str) -> Result<String> {
    if tensors.contains_key(name) {
        Ok(name.to_owned())
    } else {
        Err(invalid(name, "missing required RWKV tensor"))
    }
}

fn req_norm(
    tensors: &BTreeMap<String, TensorBinding>,
    stem: &str,
    kind: NormalizationKind,
    epsilon: f32,
    allow_rms_bias: bool,
) -> Result<RwkvNorm> {
    let weight = req_tensor(tensors, &format!("{stem}.weight"))?;
    let bias = if kind == NormalizationKind::Layer || allow_rms_bias {
        let b = format!("{stem}.bias");
        tensors.contains_key(&b).then_some(b)
    } else {
        None
    };
    Ok(RwkvNorm {
        kind,
        weight,
        bias,
        epsilon,
    })
}

pub(crate) fn resolve(
    index: &GgufIndex<'_>,
    arch: &str,
    options: BuildOptions,
) -> Result<RwkvDecoder> {
    let p = arch;
    let key = |s: &str| format!("{p}.{s}");
    let count = validate_common_header(index, p, options)?;
    let hidden = scalar(index, &key("embedding_length"))?;
    let context = opt_usize(index, &key("context_length"))?.unwrap_or(4096);
    let head_size = scalar(index, &key("wkv.head_size"))?;
    if head_size == 0 || !hidden.is_multiple_of(head_size) {
        return Err(invalid(
            &key("wkv.head_size"),
            format!("wkv.head_size={head_size} must divide embedding_length={hidden}"),
        ));
    }
    let heads = hidden / head_size;
    let is_hybrid_qwen = matches!(arch, "rwkv6qwen2" | "arwkv7");
    let is_v7 = matches!(arch, "rwkv7" | "arwkv7");
    let norm_kind = if is_hybrid_qwen {
        NormalizationKind::Rms
    } else {
        NormalizationKind::Layer
    };
    let epsilon = norm_epsilon(index, p, norm_kind)?;
    let rescale_every = if arch == "rwkv6" {
        opt_usize(index, &key("rescale_every_n_layers"))?.unwrap_or(0)
    } else {
        0
    };
    let tensors = bindings(index);
    let emb = tensors
        .get("token_embd.weight")
        .ok_or_else(|| invalid("token_embd.weight", "missing token embedding weight"))?;
    let input_vocab = emb.logical_shape[0];
    let output = resolve_output_head(&tensors);
    let output_vocab = tensors[&output.weight].logical_shape[0];

    let embedding_norm = if !is_hybrid_qwen && tensors.contains_key("token_embd_norm.weight") {
        Some(req_norm(
            &tensors,
            "token_embd_norm",
            NormalizationKind::Layer,
            epsilon,
            false,
        )?)
    } else {
        None
    };
    let output_norm = req_norm(
        &tensors,
        "output_norm",
        norm_kind,
        epsilon,
        arch == "rwkv6qwen2",
    )?;

    let mut layers = Vec::with_capacity(count);
    for i in 0..count {
        let stem = format!("blk.{i}");
        let attn_norm = req_norm(
            &tensors,
            &format!("{stem}.attn_norm"),
            norm_kind,
            epsilon,
            false,
        )?;
        let ffn_norm = if is_hybrid_qwen {
            req_norm(
                &tensors,
                &format!("{stem}.ffn_norm"),
                norm_kind,
                epsilon,
                false,
            )?
        } else {
            req_norm(
                &tensors,
                &format!("{stem}.attn_norm_2"),
                norm_kind,
                epsilon,
                false,
            )?
        };
        let ln_w_key = format!("{stem}.time_mix_ln.weight");
        let ln_b_key = format!("{stem}.time_mix_ln.bias");
        let has_ln_w = tensors.contains_key(&ln_w_key);
        let has_ln_b = tensors.contains_key(&ln_b_key);
        let ln = match (has_ln_w, has_ln_b, is_hybrid_qwen) {
            (true, true, _) => Some((ln_w_key, ln_b_key)),
            (false, false, true) => None,
            (false, false, false) => {
                return Err(invalid(
                    &ln_w_key,
                    "plain rwkv6/rwkv7 requires time_mix_ln weight and bias tensors",
                ));
            }
            (true, false, _) => {
                return Err(invalid(
                    &ln_b_key,
                    "time_mix_ln.weight is present without matching time_mix_ln.bias",
                ));
            }
            (false, true, _) => {
                return Err(invalid(
                    &ln_w_key,
                    "time_mix_ln.bias is present without matching time_mix_ln.weight",
                ));
            }
        };

        let time_mix = if !is_v7 {
            let extra_dim = scalar(index, &key("time_mix_extra_dim"))?;
            let raw_kv = layer_integer(
                index,
                &key("attention.head_count_kv"),
                i,
                count,
                Some(heads),
            )?;
            let kv_heads = if raw_kv == 0 { heads } else { raw_kv };
            if !heads.is_multiple_of(kv_heads) {
                return Err(invalid(
                    &key("attention.head_count_kv"),
                    format!("layer {i} head_count_kv={kv_heads} must divide head_count={heads}"),
                ));
            }
            let lerp = if tensors.contains_key(&format!("{stem}.time_mix_lerp_fused.weight")) {
                Rwkv6Lerp::Fused(format!("{stem}.time_mix_lerp_fused.weight"))
            } else {
                Rwkv6Lerp::Separate {
                    w: req_tensor(&tensors, &format!("{stem}.time_mix_lerp_w.weight"))?,
                    k: req_tensor(&tensors, &format!("{stem}.time_mix_lerp_k.weight"))?,
                    v: req_tensor(&tensors, &format!("{stem}.time_mix_lerp_v.weight"))?,
                    r: req_tensor(&tensors, &format!("{stem}.time_mix_lerp_r.weight"))?,
                    g: req_tensor(&tensors, &format!("{stem}.time_mix_lerp_g.weight"))?,
                }
            };
            let first = if arch == "rwkv6" {
                Some(req_tensor(
                    &tensors,
                    &format!("{stem}.time_mix_first.weight"),
                )?)
            } else {
                tensors
                    .contains_key(&format!("{stem}.time_mix_first.weight"))
                    .then(|| format!("{stem}.time_mix_first.weight"))
            };
            RwkvTimeMix::V6(Rwkv6TimeMix {
                head_size,
                kv_heads,
                extra_dim,
                lerp_x: req_tensor(&tensors, &format!("{stem}.time_mix_lerp_x.weight"))?,
                lerp,
                w1: req_linear(&tensors, &format!("{stem}.time_mix_w1"))?,
                w2: req_tensor(&tensors, &format!("{stem}.time_mix_w2.weight"))?,
                decay: req_tensor(&tensors, &format!("{stem}.time_mix_decay.weight"))?,
                decay_w1: req_linear(&tensors, &format!("{stem}.time_mix_decay_w1"))?,
                decay_w2: req_linear(&tensors, &format!("{stem}.time_mix_decay_w2"))?,
                first,
                key: req_linear(&tensors, &format!("{stem}.time_mix_key"))?,
                value: req_linear(&tensors, &format!("{stem}.time_mix_value"))?,
                receptance: req_linear(&tensors, &format!("{stem}.time_mix_receptance"))?,
                gate: req_linear(&tensors, &format!("{stem}.time_mix_gate"))?,
                ln,
                output: req_linear(&tensors, &format!("{stem}.time_mix_output"))?,
            })
        } else {
            let v0 = if i > 0 {
                Some(req_tensor(&tensors, &format!("{stem}.time_mix_v0.weight"))?)
            } else {
                None
            };
            let v1 = if i > 0 {
                Some(req_linear(&tensors, &format!("{stem}.time_mix_v1"))?)
            } else {
                None
            };
            let v2 = if i > 0 {
                Some(req_linear(&tensors, &format!("{stem}.time_mix_v2"))?)
            } else {
                None
            };
            let g1 = opt_linear(&tensors, &format!("{stem}.time_mix_g1"));
            let g2 = opt_linear(&tensors, &format!("{stem}.time_mix_g2"));
            RwkvTimeMix::V7(Rwkv7TimeMix {
                head_size,
                lerp_fused: req_tensor(&tensors, &format!("{stem}.time_mix_lerp_fused.weight"))?,
                w0: req_tensor(&tensors, &format!("{stem}.time_mix_w0.weight"))?,
                w1: req_linear(&tensors, &format!("{stem}.time_mix_w1"))?,
                w2: req_linear(&tensors, &format!("{stem}.time_mix_w2"))?,
                a0: req_tensor(&tensors, &format!("{stem}.time_mix_a0.weight"))?,
                a1: req_linear(&tensors, &format!("{stem}.time_mix_a1"))?,
                a2: req_linear(&tensors, &format!("{stem}.time_mix_a2"))?,
                v0,
                v1,
                v2,
                g1,
                g2,
                k_k: req_tensor(&tensors, &format!("{stem}.time_mix_k_k.weight"))?,
                k_a: req_tensor(&tensors, &format!("{stem}.time_mix_k_a.weight"))?,
                r_k: req_tensor(&tensors, &format!("{stem}.time_mix_r_k.weight"))?,
                key: req_linear(&tensors, &format!("{stem}.time_mix_key"))?,
                value: req_linear(&tensors, &format!("{stem}.time_mix_value"))?,
                receptance: req_linear(&tensors, &format!("{stem}.time_mix_receptance"))?,
                ln,
                output: req_linear(&tensors, &format!("{stem}.time_mix_output"))?,
            })
        };

        let channel_mix = if is_hybrid_qwen {
            RwkvChannelMix::SwiGlu {
                gate: req_linear(&tensors, &format!("{stem}.ffn_gate"))?,
                up: req_linear(&tensors, &format!("{stem}.ffn_up"))?,
                down: req_linear(&tensors, &format!("{stem}.ffn_down"))?,
            }
        } else if !is_v7 {
            RwkvChannelMix::V6 {
                lerp_k: req_tensor(&tensors, &format!("{stem}.channel_mix_lerp_k.weight"))?,
                lerp_r: req_tensor(&tensors, &format!("{stem}.channel_mix_lerp_r.weight"))?,
                key: req_linear(&tensors, &format!("{stem}.channel_mix_key"))?,
                value: req_linear(&tensors, &format!("{stem}.channel_mix_value"))?,
                receptance: req_linear(&tensors, &format!("{stem}.channel_mix_receptance"))?,
            }
        } else {
            RwkvChannelMix::V7 {
                lerp_k: req_tensor(&tensors, &format!("{stem}.channel_mix_lerp_k.weight"))?,
                key: req_linear(&tensors, &format!("{stem}.channel_mix_key"))?,
                value: req_linear(&tensors, &format!("{stem}.channel_mix_value"))?,
            }
        };

        layers.push(RwkvLayerDefinition {
            attn_norm,
            ffn_norm,
            time_mix,
            channel_mix,
            rescale_half: rescale_every > 0 && (i + 1).is_multiple_of(rescale_every),
        });
    }

    RwkvDecoder::new(RwkvDefinition {
        arch: arch.to_owned(),
        hidden,
        context,
        input_vocab,
        output_vocab,
        embedding: "token_embd.weight".to_owned(),
        embedding_norm,
        layers,
        output_norm,
        output,
        tensors,
    })
}
