// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
//! Property-driven GGUF frontends for ShortConv, Mamba-1, Mamba-2, and
//! SSM/Attention hybrid architectures:
//! LFM2, LFM2-MoE, Mamba-1 / Falcon-Mamba, Jamba, Mamba-2, Nemotron-H,
//! Nemotron-H-MoE (Nemotron-3-Nano), Granite Hybrid (Granite 4.0 H),
//! Falcon-H1, and Bamba.
use super::BuildOptions;
use super::dense::{bindings, layer_integer, optional_layer_integer, projection, scalar};
use super::modern_dense::{
    infer_head_width, invalid, norm_epsilon, opt_bool, opt_f64, opt_usize, parse_rope,
    resolve_dense_ffn, resolve_output_head, resolve_qkv, validate_common_header,
};
use super::modern_moe::resolve_moe_ffn;
use crate::Result;
use crate::component::TensorBinding;
use crate::models::dense::{NormalizationKind, RotaryLayout};
use crate::models::sequential_hybrid::{
    AttentionDefinition, AttentionExtras, AttentionProjection, DecoderSources, FfnSources,
    HeadNormalization, LayerSources, Mamba1Sources, Mamba2Sources, MixerSources, SequentialHybrid,
    ShortConvSources,
};
use crate::nn::{Activation, ExpertActivation, Mamba1MixerConfig, Mamba2MixerConfig, RouterScore};
use nxrt_ir::DataType;
use nxrt_loader::GgufIndex;
use std::collections::BTreeMap;

#[derive(Clone, Copy)]
struct HybridProfile {
    prefix: &'static str,
    activation: Activation,
    rotary_layout: RotaryLayout,
    default_rope_base: f64,
    /// `norm_before_gate` for Mamba-2 (`false` in llama.cpp Mamba-2/Nemotron-H/Falcon-H1/GraniteHybrid).
    mamba2_norm_before_gate: bool,
    /// Plain Relu2 experts (`nemotron_h_moe`).
    plain_relu2_experts: bool,
    /// Granite-style reciprocal logit scale (`logits / logit_scale`).
    reciprocal_logit_scale: bool,
    /// Parallel Attention + Mamba-2 in the same layer (`falcon_h1`).
    parallel_attn_mamba2: bool,
    /// NoPE on attention layers when `rope.freq_base` is absent (`nemotron_h` / `jamba`).
    nope_when_no_rope_metadata: bool,
    /// Disable RoPE unconditionally on attention layers (`jamba`: `LLAMA_ROPE_TYPE_NONE`).
    always_nope: bool,
    /// Default `expert_weights_norm` when omitted from metadata (`jamba` = `false`).
    default_moe_norm: bool,
}

fn profile_for(arch: &str) -> Option<HybridProfile> {
    let base = HybridProfile {
        prefix: "",
        activation: Activation::Silu,
        rotary_layout: RotaryLayout::SplitHalves,
        default_rope_base: 1_000_000.0,
        mamba2_norm_before_gate: false,
        plain_relu2_experts: false,
        reciprocal_logit_scale: false,
        parallel_attn_mamba2: false,
        nope_when_no_rope_metadata: false,
        always_nope: false,
        default_moe_norm: true,
    };
    Some(match arch {
        "lfm2" => HybridProfile {
            prefix: "lfm2",
            ..base
        },
        "lfm2moe" => HybridProfile {
            prefix: "lfm2moe",
            ..base
        },
        "mamba" => HybridProfile {
            prefix: "mamba",
            always_nope: true,
            ..base
        },
        "jamba" => HybridProfile {
            prefix: "jamba",
            always_nope: true,
            default_moe_norm: false,
            ..base
        },
        "mamba2" => HybridProfile {
            prefix: "mamba2",
            ..base
        },
        "nemotron_h" => HybridProfile {
            prefix: "nemotron_h",
            activation: Activation::ReluSquared,
            nope_when_no_rope_metadata: true,
            ..base
        },
        "nemotron_h_moe" => HybridProfile {
            prefix: "nemotron_h_moe",
            activation: Activation::ReluSquared,
            plain_relu2_experts: true,
            nope_when_no_rope_metadata: true,
            ..base
        },
        "granitehybrid" => HybridProfile {
            prefix: "granitehybrid",
            reciprocal_logit_scale: true,
            ..base
        },
        "falcon-h1" => HybridProfile {
            prefix: "falcon-h1",
            parallel_attn_mamba2: true,
            ..base
        },
        "bamba" => HybridProfile {
            prefix: "bamba",
            ..base
        },
        "plamo2" => HybridProfile {
            prefix: "plamo2",
            ..base
        },
        "zaya1" => HybridProfile {
            prefix: "zaya1",
            ..base
        },
        "clover_moe" => HybridProfile {
            prefix: "clover_moe",
            ..base
        },
        "clef" => HybridProfile {
            prefix: "clef",
            ..base
        },
        "zonos3" => HybridProfile {
            prefix: "zonos3",
            rotary_layout: RotaryLayout::AdjacentPairs,
            ..base
        },
        _ => return None,
    })
}

pub(super) fn supports(arch: &str) -> bool {
    profile_for(arch).is_some()
}

struct HybridLayerCtx<'a> {
    stem: &'a str,
    layer: usize,
    count: usize,
    hidden: usize,
    rope_base: f64,
    rope_scale: f32,
}

fn build_attention_def(
    index: &GgufIndex<'_>,
    profile: HybridProfile,
    tensors: &BTreeMap<String, TensorBinding>,
    ctx: &HybridLayerCtx<'_>,
) -> Result<(AttentionDefinition, AttentionExtras)> {
    let HybridLayerCtx {
        stem,
        layer: i,
        count,
        hidden,
        rope_base,
        rope_scale,
    } = *ctx;
    let p = profile.prefix;
    let key = |s: &str| format!("{p}.{s}");
    let qh = layer_integer(index, &key("attention.head_count"), i, count, None)?;
    let kh = layer_integer(index, &key("attention.head_count_kv"), i, count, Some(qh))?;
    let declared_k = optional_layer_integer(index, &key("attention.key_length"), i, count)?;
    let head_width = infer_head_width(tensors, stem, hidden, qh, declared_k);

    let proj =
        AttentionProjection::Qkv(resolve_qkv(tensors, stem, qh, kh, head_width, head_width)?);
    let head_norm = if tensors.contains_key(&format!("{stem}.attn_q_norm.weight"))
        && tensors.contains_key(&format!("{stem}.attn_k_norm.weight"))
    {
        HeadNormalization::Rms {
            query: format!("{stem}.attn_q_norm.weight"),
            key: format!("{stem}.attn_k_norm.weight"),
        }
    } else {
        HeadNormalization::None
    };

    let has_rope_meta = index.metadata.contains_key(key("rope.freq_base").as_str())
        || index
            .metadata
            .contains_key(key("rope.dimension_count").as_str());
    let rotary_width = if profile.always_nope
        || (profile.nope_when_no_rope_metadata && !has_rope_meta)
    {
        0
    } else {
        optional_layer_integer(index, &key("rope.dimension_count"), i, count)?.unwrap_or(head_width)
    };

    let window = opt_usize(index, &key("attention.sliding_window"))?.filter(|&w| w > 0);
    let scale = opt_f64(index, &key("attention.scale"))?
        .filter(|&v| v > 0.0)
        .map(|v| v as f32);
    let sinks = tensors
        .contains_key(&format!("{stem}.attn_sinks.weight"))
        .then(|| format!("{stem}.attn_sinks.weight"));

    Ok((
        AttentionDefinition {
            projection: proj,
            head_norm,
            output: projection(tensors, &format!("{stem}.attn_output")),
            query_heads: qh,
            kv_heads: kh,
            head_width,
            rotary_width,
            rotary_base: rope_base,
            rotary_scale: rope_scale,
            rotary_layout: profile.rotary_layout,
        },
        AttentionExtras {
            window,
            scale,
            softcap: None,
            sinks,
        },
    ))
}

fn build_mamba1_sources(
    index: &GgufIndex<'_>,
    profile: HybridProfile,
    tensors: &BTreeMap<String, TensorBinding>,
    stem: &str,
    hidden: usize,
    epsilon: f32,
) -> Result<Mamba1Sources> {
    let p = profile.prefix;
    let key = |s: &str| format!("{p}.{s}");
    let d_inner = opt_usize(index, &key("ssm.inner_size"))?.unwrap_or(hidden * 2);
    let d_state = scalar(index, &key("ssm.state_size"))?;
    let dt_rank = scalar(index, &key("ssm.time_step_rank"))?;
    let dt_b_c_rms = opt_bool(index, &key("ssm.dt_b_c_rms"))?.unwrap_or(false);

    let conv_key = if tensors.contains_key(&format!("{stem}.ssm_conv1d.weight")) {
        format!("{stem}.ssm_conv1d.weight")
    } else {
        format!("{stem}.ssm_conv1d")
    };
    let conv_bias = tensors
        .contains_key(&format!("{stem}.ssm_conv1d.bias"))
        .then(|| format!("{stem}.ssm_conv1d.bias"));
    let dt_norm = tensors
        .contains_key(&format!("{stem}.ssm_dt_norm.weight"))
        .then(|| format!("{stem}.ssm_dt_norm.weight"));
    let b_norm = tensors
        .contains_key(&format!("{stem}.ssm_b_norm.weight"))
        .then(|| format!("{stem}.ssm_b_norm.weight"));
    let c_norm = tensors
        .contains_key(&format!("{stem}.ssm_c_norm.weight"))
        .then(|| format!("{stem}.ssm_c_norm.weight"));
    let ssm_a = if tensors.contains_key(&format!("{stem}.ssm_a")) {
        format!("{stem}.ssm_a")
    } else {
        format!("{stem}.ssm_a.weight")
    };
    let ssm_d = if tensors.contains_key(&format!("{stem}.ssm_d")) {
        format!("{stem}.ssm_d")
    } else {
        format!("{stem}.ssm_d.weight")
    };

    Ok(Mamba1Sources {
        config: Mamba1MixerConfig {
            hidden,
            d_inner,
            d_state,
            dt_rank,
            epsilon,
            dt_b_c_rms,
            dtype: DataType::Float32,
        },
        in_proj: projection(tensors, &format!("{stem}.ssm_in")),
        conv: conv_key,
        conv_bias,
        x_proj: projection(tensors, &format!("{stem}.ssm_x")),
        dt_norm,
        b_norm,
        c_norm,
        dt_proj: projection(tensors, &format!("{stem}.ssm_dt")),
        ssm_a,
        ssm_d,
        out_proj: projection(tensors, &format!("{stem}.ssm_out")),
    })
}

fn build_mamba2_sources(
    index: &GgufIndex<'_>,
    profile: HybridProfile,
    tensors: &BTreeMap<String, TensorBinding>,
    stem: &str,
    hidden: usize,
    epsilon: f32,
) -> Result<Mamba2Sources> {
    if tensors.contains_key(&format!("{stem}.ssm_x.weight")) {
        return Err(invalid(
            &format!("{stem}.ssm_x.weight"),
            "Mamba-1 SSM layer (ssm_x.weight) is not compatible with the Mamba-2 hybrid mixer; Mamba-1 requires dedicated ssm_x/ssm_dt projections and [d_state, d_inner] diagonal A recurrence",
        ));
    }
    let p = profile.prefix;
    let key = |s: &str| format!("{p}.{s}");
    let d_inner = opt_usize(index, &key("ssm.inner_size"))?.unwrap_or(hidden * 2);
    let d_state = scalar(index, &key("ssm.state_size"))?;
    let n_groups = opt_usize(index, &key("ssm.group_count"))?.unwrap_or(1);
    let n_heads = opt_usize(index, &key("ssm.time_step_rank"))?
        .or_else(|| {
            tensors
                .get(&format!("{stem}.ssm_a"))
                .and_then(|t| t.logical_shape.first().copied())
        })
        .ok_or_else(|| {
            invalid(
                &key("ssm.time_step_rank"),
                "required Mamba-2 head count missing",
            )
        })?;
    if n_heads == 0 || !d_inner.is_multiple_of(n_heads) {
        return Err(invalid(
            &key("ssm.inner_size"),
            format!("d_inner {d_inner} must be divisible by n_heads {n_heads}"),
        ));
    }
    let d_head = d_inner / n_heads;

    let conv_key = if tensors.contains_key(&format!("{stem}.ssm_conv1d.weight")) {
        format!("{stem}.ssm_conv1d.weight")
    } else {
        format!("{stem}.ssm_conv1d")
    };
    let conv_bias = tensors
        .contains_key(&format!("{stem}.ssm_conv1d.bias"))
        .then(|| format!("{stem}.ssm_conv1d.bias"));
    let dt_bias = if tensors.contains_key(&format!("{stem}.ssm_dt.bias")) {
        format!("{stem}.ssm_dt.bias")
    } else {
        format!("{stem}.ssm_dt")
    };
    let ssm_a = if tensors.contains_key(&format!("{stem}.ssm_a")) {
        format!("{stem}.ssm_a")
    } else {
        format!("{stem}.ssm_a.weight")
    };
    let ssm_d = if tensors.contains_key(&format!("{stem}.ssm_d")) {
        Some(format!("{stem}.ssm_d"))
    } else if tensors.contains_key(&format!("{stem}.ssm_d.weight")) {
        Some(format!("{stem}.ssm_d.weight"))
    } else {
        None
    };
    let ssm_norm = tensors
        .contains_key(&format!("{stem}.ssm_norm.weight"))
        .then(|| format!("{stem}.ssm_norm.weight"));

    Ok(Mamba2Sources {
        config: Mamba2MixerConfig {
            hidden,
            d_inner,
            d_state,
            d_head,
            n_heads,
            n_groups,
            epsilon,
            norm_before_gate: profile.mamba2_norm_before_gate,
            dtype: DataType::Float32,
        },
        in_proj: projection(tensors, &format!("{stem}.ssm_in")),
        conv: conv_key,
        conv_bias,
        dt_bias,
        ssm_a,
        ssm_d,
        ssm_norm,
        out_proj: projection(tensors, &format!("{stem}.ssm_out")),
    })
}

pub(super) fn resolve(
    index: &GgufIndex<'_>,
    arch: &str,
    options: BuildOptions,
) -> Result<SequentialHybrid> {
    let profile = profile_for(arch).ok_or_else(|| invalid("general.architecture", arch))?;
    let p = profile.prefix;
    let key = |s: &str| format!("{p}.{s}");
    let count = validate_common_header(index, p, options)?;
    let hidden = scalar(index, &key("embedding_length"))?;
    let context = scalar(index, &key("context_length"))?;
    let epsilon = norm_epsilon(index, p, NormalizationKind::Rms)?;
    let tensors = bindings(index);
    let rope = parse_rope(index, p, context, &tensors, profile.default_rope_base)?;

    let embedding_gain = opt_f64(index, &key("embedding_scale"))?
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let residual_gain = opt_f64(index, &key("residual_scale"))?
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let logits_gain = if let Some(s) = opt_f64(index, &key("logit_scale"))?
        && s > 0.0
    {
        if profile.reciprocal_logit_scale {
            1.0 / (s as f32)
        } else {
            s as f32
        }
    } else {
        1.0
    };
    let attn_out_scale = opt_f64(index, &key("attention.out_scale"))?
        .filter(|&v| v > 0.0)
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let ssm_out_scale = opt_f64(index, &key("ssm.out_scale"))?
        .filter(|&v| v > 0.0)
        .map(|v| v as f32)
        .unwrap_or(1.0);

    let mut layers = Vec::with_capacity(count);
    for i in 0..count {
        let stem = format!("blk.{i}");
        let has_shortconv = tensors.contains_key(&format!("{stem}.shortconv.in_proj.weight"));
        let has_mamba1 = tensors.contains_key(&format!("{stem}.ssm_x.weight"));
        let has_mamba2 = tensors.contains_key(&format!("{stem}.ssm_in.weight")) && !has_mamba1;
        let has_attn = tensors.contains_key(&format!("{stem}.attn_q.weight"))
            || tensors.contains_key(&format!("{stem}.attn_qkv.weight"));
        let has_moe = tensors.contains_key(&format!("{stem}.ffn_gate_inp.weight"));
        let has_dense_ffn = tensors.contains_key(&format!("{stem}.ffn_up.weight"));

        let layer_ctx = HybridLayerCtx {
            stem: &stem,
            layer: i,
            count,
            hidden,
            rope_base: rope.base,
            rope_scale: rope.scale,
        };
        let mixer = if profile.parallel_attn_mamba2 && has_attn && has_mamba2 {
            let (attn_def, attn_extras) =
                build_attention_def(index, profile, &tensors, &layer_ctx)?;
            let mamba2 = build_mamba2_sources(index, profile, &tensors, &stem, hidden, epsilon)?;
            Some(MixerSources::ParallelAttnMamba2 {
                attention: Box::new(attn_def),
                attention_output_gate: None,
                attention_extras: attn_extras,
                attention_scale_out: attn_out_scale,
                mamba2: Box::new(mamba2),
                mamba2_scale_out: ssm_out_scale,
            })
        } else if has_shortconv {
            Some(MixerSources::ShortConv(ShortConvSources {
                in_proj: projection(&tensors, &format!("{stem}.shortconv.in_proj")),
                conv: format!("{stem}.shortconv.conv.weight"),
                conv_bias: tensors
                    .contains_key(&format!("{stem}.shortconv.conv.bias"))
                    .then(|| format!("{stem}.shortconv.conv.bias")),
                out_proj: projection(&tensors, &format!("{stem}.shortconv.out_proj")),
            }))
        } else if has_mamba1 {
            Some(MixerSources::Mamba1(Box::new(build_mamba1_sources(
                index, profile, &tensors, &stem, hidden, epsilon,
            )?)))
        } else if has_mamba2 {
            Some(MixerSources::Mamba2(Box::new(build_mamba2_sources(
                index, profile, &tensors, &stem, hidden, epsilon,
            )?)))
        } else if has_attn {
            let (attn_def, attn_extras) =
                build_attention_def(index, profile, &tensors, &layer_ctx)?;
            let output_gate = tensors
                .contains_key(&format!("{stem}.attn_gate.weight"))
                .then(|| projection(&tensors, &format!("{stem}.attn_gate")));
            Some(MixerSources::Attention {
                definition: attn_def,
                output_gate,
                extras: attn_extras,
            })
        } else {
            None
        };

        let (ffn, declared_ffn) = if has_moe {
            let layer_experts = tensors
                .get(&format!("{stem}.ffn_gate_inp.weight"))
                .and_then(|t| t.logical_shape.first().copied())
                .or(optional_layer_integer(
                    index,
                    &key("expert_count"),
                    i,
                    count,
                )?)
                .unwrap_or(0);
            let layer_selected =
                optional_layer_integer(index, &key("expert_used_count"), i, count)?.unwrap_or(0);
            if layer_experts == 0 || layer_selected == 0 || layer_selected > layer_experts {
                return Err(invalid(
                    &key("expert_used_count"),
                    format!(
                        "layer {i} MoE requires 1 <= expert_used_count <= expert_count, got selected={layer_selected}, experts={layer_experts}"
                    ),
                ));
            }
            let exp_act = if profile.plain_relu2_experts {
                ExpertActivation::Plain(Activation::ReluSquared)
            } else {
                ExpertActivation::Gated(profile.activation)
            };
            let routed = resolve_moe_ffn(
                index,
                p,
                &tensors,
                &stem,
                layer_experts,
                layer_selected,
                RouterScore::Softmax,
                profile.default_moe_norm,
                crate::nn::ExpertWeightPlacement::Output,
                exp_act,
                profile.activation,
                false,
                1.0,
                None,
            )?;
            (
                Some(FfnSources::Dense(routed)),
                optional_layer_integer(index, &key("expert_feed_forward_length"), i, count)?
                    .filter(|&w| w > 0),
            )
        } else if has_dense_ffn {
            (
                Some(FfnSources::Dense(resolve_dense_ffn(&tensors, &stem))),
                optional_layer_integer(index, &key("feed_forward_length"), i, count)?
                    .filter(|&w| w > 0),
            )
        } else {
            (None, None)
        };

        // Resolve pre/post norms: Nemotron-H single-stage FFN-only layers store their norm
        // under `blk.{i}.attn_norm.weight` when `blk.{i}.ffn_norm.weight` is absent.
        let attn_norm_key = format!("{stem}.attn_norm.weight");
        let ffn_norm_key = format!("{stem}.ffn_norm.weight");
        let (mixer_norm, ffn_norm) = if mixer.is_some() {
            (
                tensors
                    .contains_key(&attn_norm_key)
                    .then_some(attn_norm_key),
                (ffn.is_some() && tensors.contains_key(&ffn_norm_key)).then_some(ffn_norm_key),
            )
        } else {
            let norm = if tensors.contains_key(&ffn_norm_key) {
                Some(ffn_norm_key)
            } else if tensors.contains_key(&attn_norm_key) {
                Some(attn_norm_key)
            } else {
                None
            };
            (None, norm)
        };
        let mixer_post_norm = (mixer.is_some()
            && tensors.contains_key(&format!("{stem}.post_attention_norm.weight")))
        .then(|| format!("{stem}.post_attention_norm.weight"));
        let ffn_post_norm = (ffn.is_some()
            && tensors.contains_key(&format!("{stem}.post_ffw_norm.weight")))
        .then(|| format!("{stem}.post_ffw_norm.weight"));

        layers.push(LayerSources {
            mixer_norm,
            mixer_post_norm,
            ffn_norm,
            ffn_post_norm,
            mixer,
            ffn,
            declared_ffn,
        });
    }

    let output_norm = if matches!(arch, "lfm2" | "lfm2moe")
        && !tensors.contains_key("output_norm.weight")
        && tensors.contains_key("token_embd_norm.weight")
    {
        "token_embd_norm.weight".into()
    } else {
        "output_norm.weight".into()
    };
    let sources = DecoderSources {
        hidden,
        context,
        input_vocab: opt_usize(index, &key("vocab_size"))?,
        epsilon,
        activation: profile.activation,
        embedding: "token_embd.weight".into(),
        output_norm,
        output: resolve_output_head(&tensors),
        embedding_gain,
        residual_gain,
        logits_gain,
        final_softcap: None,
        tensors,
    };

    SequentialHybrid::resolve_sources(
        sources,
        layers,
        options.max_layers,
        options.max_tensors,
        options.max_inline_bytes,
    )?
    .with_kv_dtype(options.cache_dtype)
}
