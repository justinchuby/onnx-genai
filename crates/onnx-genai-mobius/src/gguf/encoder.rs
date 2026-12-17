//! GGUF frontends for non-causal bidirectional encoders, T5 encoder-decoders,
//! and masked diffusion language models:
//! - Non-causal encoders (13): `bert`, `modern-bert`, `nomic-bert`,
//!   `nomic-bert-moe`, `neo-bert`, `jina-bert-v2`, `jina-bert-v3`, `eurobert`,
//!   `gemma-embedding`, `gemma-embedding2`, `llama-embed`, `t5encoder`, `t5`.
//! - Masked diffusion LLMs (4): `dream`, `llada`, `llada-moe`, `rnd1`.
use super::BuildOptions;
use super::dense::{bindings, layer_integer, number, optional_layer_integer, scalar};
use super::modern_dense::{
    infer_head_width, invalid, norm_epsilon, opt_bool, opt_f64, opt_usize, parse_rope,
    resolve_output_head, resolve_qkv, resolve_swa_layer_flags_ordered,
};
use crate::Result;
use crate::component::{LinearWeights, TensorBinding};
use crate::models::dense::{NormalizationKind, QkvWeights, RotaryFactors, RotaryLayout};
use crate::models::encoder::{
    EncoderDefinition, EncoderFfn, EncoderHead, EncoderLayerDefinition, EncoderNormPlacement,
    EncoderPooling, EncoderPosEncoding, EncoderQkNorm, NonCausalEncoder, NormSpec,
    PerLayerEmbedInput, PerLayerEmbedLayer, T5CrossDecoderLayer, T5DecoderDefinition,
};
use crate::nn::Activation;
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
use std::collections::BTreeMap;

pub(crate) fn supports(arch: &str) -> bool {
    matches!(
        arch,
        "bert"
            | "modern-bert"
            | "nomic-bert"
            | "nomic-bert-moe"
            | "neo-bert"
            | "jina-bert-v2"
            | "jina-bert-v3"
            | "eurobert"
            | "gemma-embedding"
            | "gemma-embedding2"
            | "llama-embed"
            | "t5encoder"
            | "t5"
            | "dream"
            | "llada"
            | "llada-moe"
            | "rnd1"
            | "kokoro"
            | "tiny-voca"
            | "cohere_asr_v2"
    )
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
            "missing required linear projection weight tensor",
        )
    })
}

fn opt_norm(
    tensors: &BTreeMap<String, TensorBinding>,
    stem: &str,
    kind: NormalizationKind,
    epsilon: f32,
) -> Option<NormSpec> {
    let weight = format!("{stem}.weight");
    if !tensors.contains_key(&weight) {
        return None;
    }
    let bias = if kind == NormalizationKind::Layer {
        let b = format!("{stem}.bias");
        tensors.contains_key(&b).then_some(b)
    } else {
        None
    };
    Some(NormSpec {
        kind,
        weight,
        bias,
        epsilon,
    })
}

fn req_norm(
    tensors: &BTreeMap<String, TensorBinding>,
    stem: &str,
    kind: NormalizationKind,
    epsilon: f32,
) -> Result<NormSpec> {
    opt_norm(tensors, stem, kind, epsilon).ok_or_else(|| {
        invalid(
            &format!("{stem}.weight"),
            "missing required normalization scale tensor",
        )
    })
}

fn parse_pooling(index: &GgufIndex<'_>, prefix: &str, default: EncoderPooling) -> EncoderPooling {
    match opt_usize(index, &format!("{prefix}.pooling_type"))
        .ok()
        .flatten()
    {
        Some(0) => EncoderPooling::None,
        Some(1) => EncoderPooling::Mean,
        Some(2) => EncoderPooling::Cls,
        Some(3) => EncoderPooling::LastToken,
        Some(4) => EncoderPooling::Rank,
        _ => default,
    }
}

fn parse_hidden_activation(index: &GgufIndex<'_>, prefix: &str, default: Activation) -> Activation {
    let key = format!("{prefix}.hidden_activation");
    match index.metadata.get(key.as_str()) {
        Some(M::String(s)) => match s.to_ascii_lowercase().as_str() {
            "silu" | "swish" => Activation::Silu,
            "gelu" | "gelu_erf" => Activation::GeluErf,
            "gelu_pytorch_tanh" | "gelu_tanh" | "gelu_new" => Activation::GeluTanh,
            "relu" => Activation::Relu,
            "relu2" | "relu_squared" => Activation::ReluSquared,
            _ => default,
        },
        _ => default,
    }
}

fn resolve_t5_ffn(tensors: &BTreeMap<String, TensorBinding>, stem: &str) -> Result<EncoderFfn> {
    let up = req_linear(tensors, &format!("{stem}.ffn_up"))?;
    let down = req_linear(tensors, &format!("{stem}.ffn_down"))?;
    if let Some(gate) = opt_linear(tensors, &format!("{stem}.ffn_gate")) {
        Ok(EncoderFfn::Gated {
            gate,
            up,
            down,
            activation: Activation::GeluTanh,
        })
    } else {
        Ok(EncoderFfn::Plain {
            up,
            down,
            activation: Activation::Relu,
        })
    }
}

pub(crate) fn resolve(
    index: &GgufIndex<'_>,
    arch: &str,
    options: BuildOptions,
) -> Result<NonCausalEncoder> {
    if !matches!(
        index.metadata.get("general.type"),
        None | Some(M::String("model"))
    ) {
        return Err(invalid(
            "general.type",
            "adapter containers are not base models",
        ));
    }
    let p = arch;
    let key = |s: &str| format!("{p}.{s}");
    let count = scalar(index, &key("block_count"))?;
    if count == 0 || count > options.max_layers {
        return Err(invalid(
            &key("block_count"),
            format!(
                "layer count {count} must be between 1 and {}",
                options.max_layers
            ),
        ));
    }
    let hidden = scalar(index, &key("embedding_length"))?;
    let context = opt_usize(index, &key("context_length"))?.unwrap_or(512);
    let tensors = bindings(index);
    let emb_binding = tensors.get("token_embd.weight").ok_or_else(|| {
        invalid(
            "token_embd.weight",
            "missing required token embedding weight",
        )
    })?;
    let input_vocab = emb_binding.logical_shape[0];

    let is_diffusion = matches!(arch, "dream" | "llada" | "llada-moe" | "rnd1");
    let is_t5 = matches!(arch, "t5" | "t5encoder");
    let is_cohere_asr = arch == "cohere_asr_v2";
    let is_kokoro = arch == "kokoro";
    let is_tiny_voca = arch == "tiny-voca";
    let is_post_norm_bert = matches!(
        arch,
        "bert" | "nomic-bert" | "nomic-bert-moe" | "jina-bert-v2" | "jina-bert-v3" | "kokoro"
    );
    let is_gemma_emb = matches!(arch, "gemma-embedding" | "gemma-embedding2");

    let norm_kind = if is_post_norm_bert || arch == "modern-bert" || is_tiny_voca {
        NormalizationKind::Layer
    } else {
        NormalizationKind::Rms
    };
    let epsilon = norm_epsilon(index, p, norm_kind)?;
    let norm_placement = if is_post_norm_bert {
        EncoderNormPlacement::PostNorm
    } else if is_gemma_emb {
        EncoderNormPlacement::PreAndPostNorm
    } else {
        EncoderNormPlacement::PreNorm
    };

    let embedding_scale = if is_gemma_emb {
        (hidden as f32).sqrt()
    } else {
        1.0
    };
    let token_embd_proj = if is_kokoro {
        let proj = req_linear(&tensors, "token_embd_proj")?;
        let shape = &tensors[&proj.weight].logical_shape;
        if shape.len() != 2 || shape[1] == 0 {
            return Err(invalid(
                "token_embd_proj.weight",
                format!("expected rank-2 projection weight, got {shape:?}"),
            ));
        }
        Some((shape[1], proj))
    } else {
        None
    };
    let token_types = if is_post_norm_bert && tensors.contains_key("token_types.weight") {
        Some("token_types.weight".to_string())
    } else {
        None
    };
    let position_embedding =
        if (arch == "bert" || is_kokoro) && tensors.contains_key("position_embd.weight") {
            Some("position_embd.weight".to_string())
        } else {
            None
        };
    let embedding_norm = if is_post_norm_bert || arch == "modern-bert" {
        opt_norm(
            &tensors,
            "token_embd_norm",
            NormalizationKind::Layer,
            epsilon,
        )
    } else {
        None
    };

    // RoPE configuration when applicable.
    let uses_rope = matches!(
        arch,
        "nomic-bert"
            | "nomic-bert-moe"
            | "jina-bert-v3"
            | "modern-bert"
            | "neo-bert"
            | "eurobert"
            | "gemma-embedding"
            | "gemma-embedding2"
            | "llama-embed"
            | "dream"
            | "llada"
            | "llada-moe"
            | "rnd1"
            | "tiny-voca"
            | "cohere_asr_v2"
    );
    let rope_layout = match arch {
        "neo-bert" | "llama-embed" | "llada" | "tiny-voca" => RotaryLayout::AdjacentPairs,
        _ => RotaryLayout::SplitHalves,
    };
    let default_rope_base = match arch {
        "gemma-embedding" | "gemma-embedding2" | "dream" => 1_000_000.0,
        "modern-bert" => 160_000.0,
        _ => 10_000.0,
    };
    let rope = if uses_rope {
        Some(parse_rope(index, p, context, &tensors, default_rope_base)?)
    } else {
        None
    };
    let rope_base_swa = opt_f64(index, &key("rope.freq_base_swa"))?;
    let declared_rope_dim = opt_usize(index, &key("rope.dimension_count"))?;

    // Symmetric SWA pattern for ModernBERT (every 3rd layer global, starting at 0)
    // and Gemma-Embedding / Gemma-Embedding2 (every 6th layer global, i % 6 == 5).
    let swa_window = opt_usize(index, &key("attention.sliding_window"))?.filter(|&w| w > 0);
    let swa_flags: Vec<bool> = if swa_window.is_some() {
        match arch {
            "modern-bert" => {
                // `load_swa_pattern(ml, 3, true)`: layer 0, 3, 6... are full attention.
                resolve_swa_layer_flags_ordered(index, p, count, false, Some(3), Some(3), true)?
            }
            "gemma-embedding" | "gemma-embedding2" => {
                // `load_swa_pattern(ml, 6)`: layer 5, 11, 17... are full attention.
                resolve_swa_layer_flags_ordered(index, p, count, false, Some(6), Some(6), false)?
            }
            _ => vec![false; count],
        }
    } else {
        vec![false; count]
    };

    // Per-layer input projection for EmbeddingGemma2.
    let per_layer_input = if arch == "gemma-embedding2" {
        let ple_width = scalar(index, &key("embedding_length_per_layer_input"))?;
        Some(PerLayerEmbedInput {
            model_proj: req_linear(&tensors, "per_layer_model_proj")?,
            proj_norm: req_norm(
                &tensors,
                "per_layer_proj_norm",
                NormalizationKind::Rms,
                epsilon,
            )?,
            per_layer_width: ple_width,
        })
    } else {
        None
    };

    let moe_every = opt_usize(index, &key("moe_every_n_layers"))?.unwrap_or(0);
    let n_expert = opt_usize(index, &key("expert_count"))?.unwrap_or(0);
    let n_expert_used = opt_usize(index, &key("expert_used_count"))?.unwrap_or(0);
    let expert_weights_scale = opt_f64(index, &key("expert_weights_scale"))?
        .filter(|&v| v > 0.0)
        .unwrap_or(1.0) as f32;
    let modern_bert_act = parse_hidden_activation(index, p, Activation::GeluErf);
    let t5_rel_buckets = if is_t5 {
        opt_usize(index, &key("attention.relative_buckets_count"))?.unwrap_or(32)
    } else {
        32
    };

    let mut layers = Vec::with_capacity(if is_cohere_asr { 0 } else { count });
    for (i, &is_swa_layer) in swa_flags.iter().enumerate() {
        if is_cohere_asr {
            break;
        }
        let stem = if is_t5 {
            format!("enc.blk.{i}")
        } else if is_kokoro {
            // ALBERT phoneme encoder shares blk.0 weights across all `count` layers.
            "blk.0".to_string()
        } else {
            format!("blk.{i}")
        };
        let heads = layer_integer(index, &key("attention.head_count"), i, count, None)?;
        let kv_heads = layer_integer(
            index,
            &key("attention.head_count_kv"),
            i,
            count,
            Some(heads),
        )?;
        let declared_k = if is_swa_layer {
            optional_layer_integer(index, &key("attention.key_length_swa"), i, count)?.or(
                optional_layer_integer(index, &key("attention.key_length"), i, count)?,
            )
        } else {
            optional_layer_integer(index, &key("attention.key_length"), i, count)?
        };
        let head_width = infer_head_width(&tensors, &stem, hidden, heads, declared_k);
        let qkv = if is_t5 {
            QkvWeights::Separate {
                query: req_linear(&tensors, &format!("{stem}.attn_q"))?,
                key: req_linear(&tensors, &format!("{stem}.attn_k"))?,
                value: req_linear(&tensors, &format!("{stem}.attn_v"))?,
            }
        } else {
            resolve_qkv(&tensors, &stem, heads, kv_heads, head_width, head_width)?
        };
        let attn_out = if is_t5 {
            req_linear(&tensors, &format!("{stem}.attn_o"))?
        } else {
            req_linear(&tensors, &format!("{stem}.attn_output"))?
        };

        // Q/K/V normalization
        let qk_norm = if arch == "jina-bert-v2" {
            let q = opt_norm(
                &tensors,
                &format!("{stem}.attn_q_norm"),
                NormalizationKind::Layer,
                epsilon,
            );
            let k = opt_norm(
                &tensors,
                &format!("{stem}.attn_k_norm"),
                NormalizationKind::Layer,
                epsilon,
            );
            if q.is_some() || k.is_some() {
                EncoderQkNorm::FullWidthLayer { query: q, key: k }
            } else {
                EncoderQkNorm::None
            }
        } else if tensors.contains_key(&format!("{stem}.attn_q_norm.weight"))
            && tensors.contains_key(&format!("{stem}.attn_k_norm.weight"))
        {
            EncoderQkNorm::PerHeadRms {
                query: format!("{stem}.attn_q_norm.weight"),
                key: format!("{stem}.attn_k_norm.weight"),
                epsilon,
                unit_v_rms: arch == "gemma-embedding2",
            }
        } else {
            EncoderQkNorm::None
        };

        let attention_scale = if is_t5 || arch == "gemma-embedding2" {
            1.0
        } else {
            1.0 / (head_width as f32).sqrt()
        };

        let positional = if is_t5 {
            let layer_rel = format!("{stem}.attn_rel_b.weight");
            let table = if tensors.contains_key(&layer_rel) {
                layer_rel
            } else {
                "enc.blk.0.attn_rel_b.weight".to_string()
            };
            EncoderPosEncoding::T5RelativeBias {
                table,
                num_buckets: t5_rel_buckets,
                max_distance: 128,
            }
        } else if arch == "jina-bert-v2" {
            let max_bias = number(index, &key("attention.max_alibi_bias"), Some(8.0))? as f32;
            EncoderPosEncoding::SymmetricAlibi { max_bias }
        } else if let Some(rope) = &rope {
            let layer_base = if is_swa_layer {
                rope_base_swa.unwrap_or(rope.base)
            } else {
                rope.base
            };
            let layer_scale = if is_swa_layer {
                opt_f64(index, &key("rope.scale_linear_swa"))?
                    .filter(|&v| v > 0.0)
                    .unwrap_or(1.0) as f32
            } else {
                rope.scale
            };
            let rot_w = if is_swa_layer {
                opt_usize(index, &key("rope.dimension_count_swa"))?
                    .or(declared_rope_dim)
                    .unwrap_or(head_width)
            } else {
                declared_rope_dim.unwrap_or(head_width)
            };
            let factors = if is_swa_layer {
                RotaryFactors::None
            } else {
                rope.factors.clone()
            };
            EncoderPosEncoding::Rotary {
                base: layer_base,
                scale: layer_scale,
                layout: rope_layout,
                rotary_width: rot_w.min(head_width),
                factors,
                cos_sin_scale: if is_swa_layer {
                    1.0
                } else {
                    rope.cos_sin_scale
                },
                yarn: if is_swa_layer { None } else { rope.yarn },
            }
        } else {
            EncoderPosEncoding::None
        };

        let (attn_norm, attn_post_norm, attn_norm_2, ffn_norm, ffn_post_norm) = match norm_placement
        {
            EncoderNormPlacement::PostNorm => (
                None,
                Some(req_norm(
                    &tensors,
                    &format!("{stem}.attn_output_norm"),
                    NormalizationKind::Layer,
                    epsilon,
                )?),
                opt_norm(
                    &tensors,
                    &format!("{stem}.attn_norm_2"),
                    NormalizationKind::Layer,
                    epsilon,
                ),
                None,
                Some(req_norm(
                    &tensors,
                    &format!("{stem}.layer_output_norm"),
                    NormalizationKind::Layer,
                    epsilon,
                )?),
            ),
            EncoderNormPlacement::PreNorm => (
                if arch == "modern-bert" && i == 0 {
                    opt_norm(&tensors, &format!("{stem}.attn_norm"), norm_kind, epsilon)
                } else {
                    Some(req_norm(
                        &tensors,
                        &format!("{stem}.attn_norm"),
                        norm_kind,
                        epsilon,
                    )?)
                },
                None,
                None,
                Some(req_norm(
                    &tensors,
                    &format!("{stem}.ffn_norm"),
                    norm_kind,
                    epsilon,
                )?),
                None,
            ),
            EncoderNormPlacement::PreAndPostNorm => (
                Some(req_norm(
                    &tensors,
                    &format!("{stem}.attn_norm"),
                    NormalizationKind::Rms,
                    epsilon,
                )?),
                Some(req_norm(
                    &tensors,
                    &format!("{stem}.attn_post_norm"),
                    NormalizationKind::Rms,
                    epsilon,
                )?),
                None,
                Some(req_norm(
                    &tensors,
                    &format!("{stem}.ffn_norm"),
                    NormalizationKind::Rms,
                    epsilon,
                )?),
                Some(req_norm(
                    &tensors,
                    &format!("{stem}.ffn_post_norm"),
                    NormalizationKind::Rms,
                    epsilon,
                )?),
            ),
        };

        // FFN per architecture
        let ffn = if is_t5 {
            resolve_t5_ffn(&tensors, &stem)?
        } else if arch == "nomic-bert-moe"
            && ((moe_every > 0 && i % moe_every == 1)
                || tensors.contains_key(&format!("{stem}.ffn_up_exps.weight")))
        {
            EncoderFfn::MoE {
                router: req_linear(&tensors, &format!("{stem}.ffn_gate_inp"))?,
                gate_exps: None,
                up_exps: format!("{stem}.ffn_up_exps.weight"),
                down_exps: format!("{stem}.ffn_down_exps.weight"),
                experts: n_expert,
                selected: n_expert_used,
                activation: Activation::GeluTanh,
                normalize: false,
                output_scale: expert_weights_scale,
            }
        } else if matches!(arch, "llada-moe" | "rnd1") {
            let normalize = opt_bool(index, &key("expert_weights_norm"))?.unwrap_or(arch == "rnd1");
            EncoderFfn::MoE {
                router: req_linear(&tensors, &format!("{stem}.ffn_gate_inp"))?,
                gate_exps: Some(format!("{stem}.ffn_gate_exps.weight")),
                up_exps: format!("{stem}.ffn_up_exps.weight"),
                down_exps: format!("{stem}.ffn_down_exps.weight"),
                experts: n_expert,
                selected: n_expert_used,
                activation: Activation::Silu,
                normalize,
                output_scale: expert_weights_scale,
            }
        } else if arch == "modern-bert" {
            EncoderFfn::SplitGated {
                gate_up: req_linear(&tensors, &format!("{stem}.ffn_up"))?,
                down: req_linear(&tensors, &format!("{stem}.ffn_down"))?,
                activation: modern_bert_act,
            }
        } else if arch == "neo-bert" {
            EncoderFfn::SplitGated {
                gate_up: req_linear(&tensors, &format!("{stem}.ffn_up"))?,
                down: req_linear(&tensors, &format!("{stem}.ffn_down"))?,
                activation: Activation::Silu,
            }
        } else if arch == "jina-bert-v2" {
            let up = req_linear(&tensors, &format!("{stem}.ffn_up"))?;
            let down = req_linear(&tensors, &format!("{stem}.ffn_down"))?;
            if let Some(gate) = opt_linear(&tensors, &format!("{stem}.ffn_gate")) {
                EncoderFfn::Gated {
                    gate,
                    up,
                    down,
                    activation: Activation::GeluTanh,
                }
            } else {
                let up_rows = tensors[&up.weight].logical_shape[0];
                let down_cols = tensors[&down.weight].logical_shape[1];
                if up_rows == 2 * down_cols {
                    EncoderFfn::SplitGated {
                        gate_up: up,
                        down,
                        activation: Activation::GeluTanh,
                    }
                } else {
                    EncoderFfn::Plain {
                        up,
                        down,
                        activation: Activation::GeluTanh,
                    }
                }
            }
        } else if matches!(arch, "bert" | "nomic-bert-moe" | "jina-bert-v3" | "kokoro") {
            EncoderFfn::Plain {
                up: req_linear(&tensors, &format!("{stem}.ffn_up"))?,
                down: req_linear(&tensors, &format!("{stem}.ffn_down"))?,
                activation: Activation::GeluTanh,
            }
        } else if is_tiny_voca {
            EncoderFfn::Plain {
                up: req_linear(&tensors, &format!("{stem}.ffn_up"))?,
                down: req_linear(&tensors, &format!("{stem}.ffn_down"))?,
                activation: Activation::GeluErf,
            }
        } else if is_gemma_emb {
            EncoderFfn::Gated {
                gate: req_linear(&tensors, &format!("{stem}.ffn_gate"))?,
                up: req_linear(&tensors, &format!("{stem}.ffn_up"))?,
                down: req_linear(&tensors, &format!("{stem}.ffn_down"))?,
                activation: Activation::GeluTanh,
            }
        } else {
            // nomic-bert, eurobert, llama-embed, dream, llada
            EncoderFfn::Gated {
                gate: req_linear(&tensors, &format!("{stem}.ffn_gate"))?,
                up: req_linear(&tensors, &format!("{stem}.ffn_up"))?,
                down: req_linear(&tensors, &format!("{stem}.ffn_down"))?,
                activation: Activation::Silu,
            }
        };

        let per_layer_embed = if arch == "gemma-embedding2" {
            Some(PerLayerEmbedLayer {
                inp_gate: req_linear(&tensors, &format!("{stem}.inp_gate"))?,
                proj: req_linear(&tensors, &format!("{stem}.proj"))?,
                post_norm: req_norm(
                    &tensors,
                    &format!("{stem}.post_norm"),
                    NormalizationKind::Rms,
                    epsilon,
                )?,
                out_scale: format!("{stem}.layer_output_scale.weight"),
            })
        } else {
            None
        };

        let ffn_pre_dwconv = if is_tiny_voca {
            let w = format!("{stem}.ssm_conv1d.weight");
            let b = format!("{stem}.ssm_conv1d.bias");
            Some((w, tensors.contains_key(&b).then_some(b)))
        } else {
            None
        };

        layers.push(EncoderLayerDefinition {
            heads,
            kv_heads,
            head_width,
            attention_scale,
            qkv,
            qk_norm,
            attn_out,
            positional,
            symmetric_window: is_swa_layer.then_some(swa_window).flatten(),
            attn_norm,
            attn_post_norm,
            attn_norm_2,
            ffn_norm,
            ffn_post_norm,
            ffn_pre_dwconv,
            ffn,
            per_layer_embed,
        });
    }

    let final_norm = if is_post_norm_bert || is_cohere_asr {
        None
    } else if is_t5 || arch == "neo-bert" {
        Some(req_norm(
            &tensors,
            "enc.output_norm",
            NormalizationKind::Rms,
            epsilon,
        )?)
    } else {
        Some(req_norm(&tensors, "output_norm", norm_kind, epsilon)?)
    };

    let head = if is_diffusion {
        let output = resolve_output_head(&tensors);
        let output_vocab = tensors[&output.weight].logical_shape[0];
        EncoderHead::MaskedDiffusionLm {
            output,
            output_vocab,
        }
    } else {
        let mut projections = Vec::new();
        let mut output_dim = hidden;
        if arch == "gemma-embedding2" {
            let proj = req_linear(&tensors, "output")?;
            output_dim = tensors[&proj.weight].logical_shape[0];
            projections.push(proj);
        } else {
            if let Some(d2) = opt_linear(&tensors, "dense_2") {
                output_dim = tensors[&d2.weight].logical_shape[0];
                projections.push(d2);
            }
            if let Some(d3) = opt_linear(&tensors, "dense_3") {
                output_dim = tensors[&d3.weight].logical_shape[0];
                projections.push(d3);
            }
        }
        EncoderHead::HiddenStates {
            projections,
            output_dim,
        }
    };

    let default_pooling = if is_diffusion {
        EncoderPooling::None
    } else if arch == "llama-embed" {
        EncoderPooling::LastToken
    } else {
        EncoderPooling::Mean
    };
    let pooling = parse_pooling(index, p, default_pooling);

    // Optional cross-attention decoder for full `t5` and `cohere_asr_v2` GGUFs.
    let t5_decoder = if arch == "t5" && tensors.contains_key("dec.blk.0.attn_q.weight") {
        let dec_count = opt_usize(index, &key("decoder_block_count"))?.unwrap_or(count);
        if dec_count == 0 || dec_count > options.max_layers {
            return Err(invalid(
                &key("decoder_block_count"),
                format!(
                    "T5 decoder layer count {dec_count} must be between 1 and {}",
                    options.max_layers
                ),
            ));
        }
        let dec_heads = layer_integer(index, &key("attention.head_count"), 0, count, None)?;
        let dec_kv_heads = layer_integer(
            index,
            &key("attention.head_count_kv"),
            0,
            count,
            Some(dec_heads),
        )?;
        let declared_k = optional_layer_integer(index, &key("attention.key_length"), 0, count)?;
        let dec_head_width = infer_head_width(&tensors, "dec.blk.0", hidden, dec_heads, declared_k);
        let mut dec_layers = Vec::with_capacity(dec_count);
        for i in 0..dec_count {
            let stem = format!("dec.blk.{i}");
            let rel_key = format!("{stem}.attn_rel_b.weight");
            let self_rel_bias = if tensors.contains_key(&rel_key) {
                rel_key
            } else {
                "dec.blk.0.attn_rel_b.weight".to_string()
            };
            dec_layers.push(T5CrossDecoderLayer {
                self_norm: req_norm(
                    &tensors,
                    &format!("{stem}.attn_norm"),
                    NormalizationKind::Rms,
                    epsilon,
                )?,
                self_qkv: QkvWeights::Separate {
                    query: req_linear(&tensors, &format!("{stem}.attn_q"))?,
                    key: req_linear(&tensors, &format!("{stem}.attn_k"))?,
                    value: req_linear(&tensors, &format!("{stem}.attn_v"))?,
                },
                self_o: req_linear(&tensors, &format!("{stem}.attn_o"))?,
                self_q_norm: None,
                self_k_norm: None,
                self_rel_bias: Some(self_rel_bias),
                cross_norm: req_norm(
                    &tensors,
                    &format!("{stem}.cross_attn_norm"),
                    NormalizationKind::Rms,
                    epsilon,
                )?,
                cross_q: req_linear(&tensors, &format!("{stem}.cross_attn_q"))?,
                cross_k: req_linear(&tensors, &format!("{stem}.cross_attn_k"))?,
                cross_v: req_linear(&tensors, &format!("{stem}.cross_attn_v"))?,
                cross_o: req_linear(&tensors, &format!("{stem}.cross_attn_o"))?,
                cross_q_norm: None,
                cross_k_norm: None,
                ffn_norm: req_norm(
                    &tensors,
                    &format!("{stem}.ffn_norm"),
                    NormalizationKind::Rms,
                    epsilon,
                )?,
                ffn: resolve_t5_ffn(&tensors, &stem)?,
            });
        }
        let output = resolve_output_head(&tensors);
        let output_vocab = tensors[&output.weight].logical_shape[0];
        let decoder_start_token_id =
            opt_usize(index, &key("decoder_start_token_id"))?.and_then(|v| u32::try_from(v).ok());
        Some(T5DecoderDefinition {
            heads: dec_heads,
            kv_heads: dec_kv_heads,
            cross_kv_heads: dec_kv_heads,
            head_width: dec_head_width,
            attention_scale: 1.0,
            self_rope: None,
            num_buckets: t5_rel_buckets,
            max_distance: 128,
            epsilon,
            layers: dec_layers,
            output_norm: req_norm(&tensors, "dec.output_norm", NormalizationKind::Rms, epsilon)?,
            output,
            output_vocab,
            decoder_start_token_id,
        })
    } else if is_cohere_asr {
        let dec_heads = layer_integer(index, &key("attention.head_count"), 0, count, None)?;
        let dec_kv_heads = layer_integer(
            index,
            &key("attention.head_count_kv"),
            0,
            count,
            Some(dec_heads),
        )?;
        let declared_k = optional_layer_integer(index, &key("attention.key_length"), 0, count)?;
        let dec_head_width = infer_head_width(&tensors, "blk.0", hidden, dec_heads, declared_k);
        let mut dec_layers = Vec::with_capacity(count);
        for i in 0..count {
            let s = format!("blk.{i}");
            let dec_s = format!("dec.blk.{i}");
            let cross_prefix = if tensors.contains_key(&format!("{dec_s}.cross_attn_q.weight")) {
                dec_s
            } else {
                s.clone()
            };
            dec_layers.push(T5CrossDecoderLayer {
                self_norm: req_norm(
                    &tensors,
                    &format!("{s}.attn_norm"),
                    NormalizationKind::Rms,
                    epsilon,
                )?,
                self_qkv: resolve_qkv(
                    &tensors,
                    &s,
                    dec_heads,
                    dec_kv_heads,
                    dec_head_width,
                    dec_head_width,
                )?,
                self_o: req_linear(&tensors, &format!("{s}.attn_output"))?,
                self_q_norm: tensors
                    .contains_key(&format!("{s}.attn_q_norm.weight"))
                    .then(|| format!("{s}.attn_q_norm.weight")),
                self_k_norm: tensors
                    .contains_key(&format!("{s}.attn_k_norm.weight"))
                    .then(|| format!("{s}.attn_k_norm.weight")),
                self_rel_bias: None,
                cross_norm: req_norm(
                    &tensors,
                    &format!("{cross_prefix}.cross_attn_norm"),
                    NormalizationKind::Rms,
                    epsilon,
                )?,
                cross_q: req_linear(&tensors, &format!("{cross_prefix}.cross_attn_q"))?,
                cross_k: req_linear(&tensors, &format!("{cross_prefix}.cross_attn_k"))?,
                cross_v: req_linear(&tensors, &format!("{cross_prefix}.cross_attn_v"))?,
                cross_o: req_linear(&tensors, &format!("{cross_prefix}.cross_attn_o"))?,
                cross_q_norm: tensors
                    .contains_key(&format!("{cross_prefix}.cross_attn_q_norm.weight"))
                    .then(|| format!("{cross_prefix}.cross_attn_q_norm.weight")),
                cross_k_norm: tensors
                    .contains_key(&format!("{cross_prefix}.cross_attn_k_norm.weight"))
                    .then(|| format!("{cross_prefix}.cross_attn_k_norm.weight")),
                ffn_norm: req_norm(
                    &tensors,
                    &format!("{s}.ffn_norm"),
                    NormalizationKind::Rms,
                    epsilon,
                )?,
                ffn: EncoderFfn::Gated {
                    gate: req_linear(&tensors, &format!("{s}.ffn_gate"))?,
                    up: req_linear(&tensors, &format!("{s}.ffn_up"))?,
                    down: req_linear(&tensors, &format!("{s}.ffn_down"))?,
                    activation: Activation::Silu,
                },
            });
        }
        let output = resolve_output_head(&tensors);
        let output_vocab = tensors[&output.weight].logical_shape[0];
        let decoder_start_token_id =
            opt_usize(index, &key("decoder_start_token_id"))?.and_then(|v| u32::try_from(v).ok());
        let rot_w = declared_rope_dim
            .unwrap_or(dec_head_width)
            .min(dec_head_width);
        let rope_cfg = rope.as_ref().map(|r| (rot_w, r.base, r.scale, rope_layout));
        Some(T5DecoderDefinition {
            heads: dec_heads,
            kv_heads: dec_kv_heads,
            cross_kv_heads: dec_heads,
            head_width: dec_head_width,
            attention_scale: 1.0 / (dec_head_width as f32).sqrt(),
            self_rope: rope_cfg,
            num_buckets: 0,
            max_distance: 0,
            epsilon,
            layers: dec_layers,
            output_norm: req_norm(&tensors, "output_norm", NormalizationKind::Rms, epsilon)?,
            output,
            output_vocab,
            decoder_start_token_id,
        })
    } else {
        None
    };

    NonCausalEncoder::new(
        EncoderDefinition {
            arch: arch.to_string(),
            hidden,
            context,
            input_vocab,
            embedding: "token_embd.weight".to_string(),
            embedding_scale,
            token_embd_proj,
            token_types,
            position_embedding,
            embedding_norm,
            norm_placement,
            per_layer_input,
            layers,
            final_norm,
            head,
            pooling,
            t5_decoder,
            tensors,
        },
        options.max_inline_bytes,
    )
}
