// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
//! Property-driven GGUF frontends for modern 2024-2026 MoE decoder architectures:
//! Llama 4 (Scout/Maverick), GPT-OSS (20B/120B), GLM-4.5/4.6 MoE, Phi-3.5-MoE,
//! Granite MoE, Hunyuan MoE, ERNIE 4.5 MoE, MiniMax-M2, Dots1, BailingMoE / BailingMoE2,
//! DBRX, Arctic, Grok, and AFMoE.
use super::BuildOptions;
use super::dense::{bindings, layer_integer, optional_layer_integer, projection, scalar};
use super::modern_dense::{
    detect_qk_norm, infer_head_width, invalid, norm_epsilon, opt_bool, opt_f64, opt_norm_slot,
    opt_usize, parse_rope, resolve_dense_ffn, resolve_output_head, resolve_qkv,
    resolve_swa_layer_flags, validate_common_header,
};
use crate::Result;
use crate::component::TensorBinding;
use crate::models::dense::{
    self, AttentionDefinition, AttentionTempTuning, CausalAttentionDefinition, CausalMaskPolicy,
    DenseDefinition, DenseLayerDefinition, DenseSharedWeights, DenseWeights, FeedForwardWeights,
    FinishDefinition, LayerAttentionExtensions, LayerRotary, NormalizationKind, PositionEncoding,
    QueryKeyNorm, ResidualKind, ResolvedDenseModel, RotaryLayout, RoutedCustomWeights,
};
use crate::nn::{
    Activation, ExpertActivation, ExpertGroupRouting, ExpertGroupScoring, ExpertWeightPlacement,
    RouterScore, Routing, SelectedNormalization,
};
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue as M};
use std::collections::BTreeMap;

/// Parse `expert_gating_func` per `llama.cpp` enum:
/// 1 = SOFTMAX, 2 = SIGMOID, 3 = SOFTMAX_WEIGHT (TopK then Softmax).
pub(super) fn resolve_router_score(
    index: &GgufIndex<'_>,
    prefix: &str,
    has_selection_bias: bool,
    default_score: RouterScore,
) -> Result<RouterScore> {
    if let Some(code) = opt_usize(index, &format!("{prefix}.expert_gating_func"))? {
        return Ok(match code {
            1 => RouterScore::Softmax,
            2 => RouterScore::Sigmoid,
            3 => RouterScore::TopKSoftmax,
            _ => default_score,
        });
    }
    if has_selection_bias {
        Ok(RouterScore::Sigmoid)
    } else {
        Ok(default_score)
    }
}

/// Build `FeedForwardWeights::RoutedCustom` for any modern MoE layer directly from
/// its declared metadata and actual expert/shared tensors.
#[allow(clippy::too_many_arguments)]
pub(super) fn resolve_moe_ffn(
    index: &GgufIndex<'_>,
    prefix: &str,
    tensors: &BTreeMap<String, TensorBinding>,
    stem: &str,
    experts: usize,
    selected: usize,
    default_score: RouterScore,
    default_norm: bool,
    weight_placement: ExpertWeightPlacement,
    expert_activation: ExpertActivation,
    shared_activation: Activation,
    allow_dense_fallback_shared: bool,
) -> Result<FeedForwardWeights> {
    let selection_bias = tensors
        .contains_key(&format!("{stem}.exp_probs_b.bias"))
        .then(|| format!("{stem}.exp_probs_b.bias"));
    let score = resolve_router_score(index, prefix, selection_bias.is_some(), default_score)?;
    let normalize =
        opt_bool(index, &format!("{prefix}.expert_weights_norm"))?.unwrap_or(default_norm);
    let output_scale = opt_f64(index, &format!("{prefix}.expert_weights_scale"))?
        .filter(|&v| v > 0.0)
        .unwrap_or(1.0) as f32;
    let group_routing = if let Some(groups) =
        opt_usize(index, &format!("{prefix}.expert_group_count"))?
        && groups > 1
    {
        let selected_groups =
            opt_usize(index, &format!("{prefix}.expert_group_used_count"))?.unwrap_or(groups);
        // Upstream `llama.cpp` (`src/llama-graph.cpp`) ranks expert groups by the
        // sum of the top-2 scores per group regardless of router activation
        // (`ExpertGroupScoring::TopK2Sum` falls back to max when group_size < 2).
        Some(ExpertGroupRouting {
            groups,
            selected_groups,
            scoring: ExpertGroupScoring::TopK2Sum,
        })
    } else {
        None
    };
    let routing = Routing {
        selected,
        normalization: if normalize && !matches!(score, RouterScore::TopKSoftmax) {
            SelectedNormalization::Sum { floor: 1e-20 }
        } else {
            SelectedNormalization::None
        },
        output_scale,
    };

    let gate = tensors
        .contains_key(&format!("{stem}.ffn_gate_exps.weight"))
        .then(|| format!("{stem}.ffn_gate_exps.weight"));
    let gate_bias = tensors
        .contains_key(&format!("{stem}.ffn_gate_exps.bias"))
        .then(|| format!("{stem}.ffn_gate_exps.bias"));
    let up = format!("{stem}.ffn_up_exps.weight");
    let up_bias = tensors
        .contains_key(&format!("{stem}.ffn_up_exps.bias"))
        .then(|| format!("{stem}.ffn_up_exps.bias"));
    let down = format!("{stem}.ffn_down_exps.weight");
    let down_bias = tensors
        .contains_key(&format!("{stem}.ffn_down_exps.bias"))
        .then(|| format!("{stem}.ffn_down_exps.bias"));

    // Detect shared expert (`ffn_*_shexp` or Arctic's parallel dense `ffn_*` branch).
    let shared = if tensors.contains_key(&format!("{stem}.ffn_up_shexp.weight"))
        && tensors.contains_key(&format!("{stem}.ffn_down_shexp.weight"))
    {
        let shexp_gate = tensors
            .contains_key(&format!("{stem}.ffn_gate_shexp.weight"))
            .then(|| projection(tensors, &format!("{stem}.ffn_gate_shexp")));
        let scalar_gate = tensors
            .contains_key(&format!("{stem}.ffn_gate_inp_shexp.weight"))
            .then(|| format!("{stem}.ffn_gate_inp_shexp.weight"));
        Some(DenseSharedWeights {
            gate: shexp_gate,
            up: projection(tensors, &format!("{stem}.ffn_up_shexp")),
            down: projection(tensors, &format!("{stem}.ffn_down_shexp")),
            scalar_gate,
            activation: shared_activation,
        })
    } else if allow_dense_fallback_shared
        && tensors.contains_key(&format!("{stem}.ffn_up.weight"))
        && tensors.contains_key(&format!("{stem}.ffn_down.weight"))
    {
        let shexp_gate = tensors
            .contains_key(&format!("{stem}.ffn_gate.weight"))
            .then(|| projection(tensors, &format!("{stem}.ffn_gate")));
        Some(DenseSharedWeights {
            gate: shexp_gate,
            up: projection(tensors, &format!("{stem}.ffn_up")),
            down: projection(tensors, &format!("{stem}.ffn_down")),
            scalar_gate: None,
            activation: shared_activation,
        })
    } else {
        None
    };

    let latent_down = tensors
        .contains_key(&format!("{stem}.ffn_latent_down.weight"))
        .then(|| projection(tensors, &format!("{stem}.ffn_latent_down")));
    let latent_up = tensors
        .contains_key(&format!("{stem}.ffn_latent_up.weight"))
        .then(|| projection(tensors, &format!("{stem}.ffn_latent_up")));

    Ok(FeedForwardWeights::RoutedCustom(Box::new(
        RoutedCustomWeights {
            router: projection(tensors, &format!("{stem}.ffn_gate_inp")),
            gate,
            gate_bias,
            up,
            up_bias,
            down,
            down_bias,
            experts,
            routing,
            score,
            selection_bias,
            group_routing,
            weight_placement,
            activation: expert_activation,
            shared,
            latent_down,
            latent_up,
        },
    )))
}

#[derive(Clone, Copy)]
struct ModernMoeProfile {
    prefix: &'static str,
    normalization: NormalizationKind,
    activation: Activation,
    rotary_layout: RotaryLayout,
    default_rope_base: f64,
    default_score: RouterScore,
    default_norm_weights: bool,
    weight_placement: ExpertWeightPlacement,
    /// Default chunk size for chunked causal attention (Llama 4 = 8192).
    chunked_attention_default: Option<usize>,
    /// GPT-OSS alternating SWA: even layers `i % 2 == 0` use SWA, odd layers global.
    even_layers_swa: bool,
    /// Every N-th layer `(i+1) % N == 0` disables RoPE (Llama 4).
    default_nope_step: Option<usize>,
    /// Global layers (non-SWA) disable RoPE (AFMoE).
    nope_on_global_layers: bool,
    /// Default Llama 4 attention temperature tuning on NoPE layers.
    default_temp_tuning: Option<(f32, f32)>,
    /// Default Llama 4 post-RoPE weightless per-head Q/K RMSNorm (`use_kq_norm`).
    default_use_kq_norm: bool,
    /// GPT-OSS clamped SwiGLU `(alpha, default_limit, up_offset)`.
    clamped_swiglu: Option<(f32, f32, f32)>,
    /// Arctic parallel residual dense FFN alongside routed experts.
    allow_dense_fallback_shared: bool,
    /// Granite-style reciprocal logit scale (`logits / logit_scale`).
    reciprocal_logit_scale: bool,
}

fn profile_for(arch: &str) -> Option<ModernMoeProfile> {
    let base = ModernMoeProfile {
        prefix: "",
        normalization: NormalizationKind::Rms,
        activation: Activation::Silu,
        rotary_layout: RotaryLayout::SplitHalves,
        default_rope_base: 10_000.0,
        default_score: RouterScore::Softmax,
        default_norm_weights: true,
        weight_placement: ExpertWeightPlacement::Output,
        chunked_attention_default: None,
        even_layers_swa: false,
        default_nope_step: None,
        nope_on_global_layers: false,
        default_temp_tuning: None,
        default_use_kq_norm: false,
        clamped_swiglu: None,
        allow_dense_fallback_shared: false,
        reciprocal_logit_scale: false,
    };
    Some(match arch {
        "llama4" => ModernMoeProfile {
            prefix: "llama4",
            rotary_layout: RotaryLayout::AdjacentPairs,
            default_rope_base: 500_000.0,
            default_score: RouterScore::Sigmoid,
            default_norm_weights: false,
            weight_placement: ExpertWeightPlacement::Input,
            chunked_attention_default: Some(8192),
            default_nope_step: Some(4),
            default_temp_tuning: Some((0.1, 8192.0)),
            default_use_kq_norm: true,
            ..base
        },
        "gpt-oss" => ModernMoeProfile {
            prefix: "gpt-oss",
            default_rope_base: 150_000.0,
            default_score: RouterScore::TopKSoftmax,
            default_norm_weights: false,
            even_layers_swa: true,
            clamped_swiglu: Some((1.702, 7.0, 1.0)),
            ..base
        },
        "glm4moe" => ModernMoeProfile {
            prefix: "glm4moe",
            rotary_layout: RotaryLayout::AdjacentPairs,
            default_rope_base: 1_000_000.0,
            default_score: RouterScore::Sigmoid,
            default_norm_weights: true,
            ..base
        },
        "phimoe" => ModernMoeProfile {
            prefix: "phimoe",
            normalization: NormalizationKind::Layer,
            default_score: RouterScore::TopKSoftmax,
            default_norm_weights: false,
            ..base
        },
        "granitemoe" => ModernMoeProfile {
            prefix: "granitemoe",
            default_score: RouterScore::Softmax,
            default_norm_weights: true,
            reciprocal_logit_scale: true,
            ..base
        },
        "hunyuan-moe" => ModernMoeProfile {
            prefix: "hunyuan-moe",
            default_score: RouterScore::Softmax,
            default_norm_weights: true,
            ..base
        },
        "ernie4_5-moe" => ModernMoeProfile {
            prefix: "ernie4_5-moe",
            rotary_layout: RotaryLayout::AdjacentPairs,
            default_score: RouterScore::Softmax,
            default_norm_weights: true,
            ..base
        },
        "minimax-m2" => ModernMoeProfile {
            prefix: "minimax-m2",
            default_rope_base: 5_000_000.0,
            default_score: RouterScore::Sigmoid,
            default_norm_weights: true,
            ..base
        },
        "dots1" => ModernMoeProfile {
            prefix: "dots1",
            default_score: RouterScore::Sigmoid,
            default_norm_weights: true,
            ..base
        },
        "bailingmoe" => ModernMoeProfile {
            prefix: "bailingmoe",
            default_score: RouterScore::Softmax,
            default_norm_weights: true,
            ..base
        },
        "bailingmoe2" => ModernMoeProfile {
            prefix: "bailingmoe2",
            default_score: RouterScore::Sigmoid,
            default_norm_weights: true,
            ..base
        },
        "dbrx" => ModernMoeProfile {
            prefix: "dbrx",
            normalization: NormalizationKind::Layer,
            default_score: RouterScore::TopKSoftmax,
            default_norm_weights: false,
            ..base
        },
        "arctic" => ModernMoeProfile {
            prefix: "arctic",
            default_score: RouterScore::Softmax,
            default_norm_weights: true,
            allow_dense_fallback_shared: true,
            ..base
        },
        "grok" => ModernMoeProfile {
            prefix: "grok",
            activation: Activation::GeluTanh,
            default_score: RouterScore::Softmax,
            default_norm_weights: false,
            ..base
        },
        "afmoe" => ModernMoeProfile {
            prefix: "afmoe",
            default_score: RouterScore::Sigmoid,
            default_norm_weights: true,
            nope_on_global_layers: true,
            ..base
        },
        _ => return None,
    })
}

pub(super) fn supports(arch: &str) -> bool {
    profile_for(arch).is_some()
}

pub(super) fn resolve(
    index: &GgufIndex<'_>,
    arch: &str,
    options: BuildOptions,
) -> Result<ResolvedDenseModel> {
    let profile = profile_for(arch).ok_or_else(|| invalid("general.architecture", arch))?;
    let p = profile.prefix;
    let key = |s: &str| format!("{p}.{s}");
    let count = validate_common_header(index, p, options)?;
    let hidden = scalar(index, &key("embedding_length"))?;
    let context = scalar(index, &key("context_length"))?;
    let epsilon = norm_epsilon(index, p, profile.normalization)?;
    let tensors = bindings(index);
    let rope = parse_rope(index, p, context, &tensors, profile.default_rope_base)?;

    let experts = scalar(index, &key("expert_count"))?;
    let selected = scalar(index, &key("expert_used_count"))?;
    let raw_swa = opt_usize(index, &key("attention.sliding_window"))?
        .or(opt_usize(index, &key("attention.chunk_size"))?);
    let swa_disabled = matches!(raw_swa, Some(0));
    let use_chunked_mask = profile.chunked_attention_default.is_some() && !swa_disabled;
    let swa_window = if swa_disabled {
        None
    } else {
        raw_swa
            .or(profile.chunked_attention_default)
            .filter(|&w| w > 0)
    };
    let explicit_nope_step = opt_usize(index, &key("rope.no_rope_layer_step"))?
        .or(opt_usize(index, &key("attention.no_rope_layer_step"))?)
        .filter(|&n| n > 0);
    let rope_pattern_key = key("attention.rope_pattern");
    let rope_pattern_scalar = match index.metadata.get(rope_pattern_key.as_str()) {
        Some(M::Array(_)) | None => None,
        Some(_) => opt_usize(index, &rope_pattern_key)?,
    };
    let rope_pattern_is_array = matches!(
        index.metadata.get(rope_pattern_key.as_str()),
        Some(M::Array(_))
    );
    let nope_layers_key = key("rope.no_rope_layers");
    let has_explicit_rope_schedule = explicit_nope_step.is_some()
        || rope_pattern_scalar.is_some()
        || rope_pattern_is_array
        || index.metadata.contains_key(nope_layers_key.as_str());
    let nope_step = if let Some(step) = explicit_nope_step {
        Some(step)
    } else if let Some(step) = rope_pattern_scalar {
        (step > 0).then_some(step)
    } else if rope_pattern_is_array || (swa_disabled && profile.chunked_attention_default.is_some())
    {
        // `llama4.cpp`: explicit `sliding_window = 0` disables implicit default chunked attention
        // and default NoPE unless an explicit rope/no-rope schedule was provided.
        None
    } else {
        profile.default_nope_step
    };
    let swa_flags = if swa_window.is_some() {
        resolve_swa_layer_flags(index, p, count, profile.even_layers_swa, None, nope_step)?
    } else {
        vec![false; count]
    };
    let use_kq_norm = opt_bool(index, &key("attention.use_kq_norm"))?
        .unwrap_or(profile.default_use_kq_norm && !(arch == "llama4" && experts == 128));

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
    let attention_scale = opt_f64(index, &key("attention.scale"))?
        .filter(|&v| v > 0.0)
        .map(|v| v as f32);
    let attention_softcap = opt_f64(index, &key("attn_logit_softcapping"))?
        .filter(|&v| v > 0.0)
        .map(|v| v as f32);
    let final_softcap = opt_f64(index, &key("final_logit_softcapping"))?
        .filter(|&v| v > 0.0)
        .map(|v| v as f32);
    let temp_tuning = if let Some(s) = opt_f64(index, &key("attention.temperature_scale"))? {
        (s > 0.0).then_some(AttentionTempTuning {
            scale: s as f32,
            floor_scale: opt_f64(index, &key("attention.floor_scale"))?.unwrap_or(8192.0) as f32,
        })
    } else {
        profile
            .default_temp_tuning
            .map(|(scale, floor_scale)| AttentionTempTuning { scale, floor_scale })
    };

    let expert_activation = if let Some((alpha, default_limit, up_offset)) = profile.clamped_swiglu
    {
        let limit = opt_f64(index, &key("expert_clamp_limit"))?
            .filter(|&v| v > 0.0)
            .map(|v| v as f32)
            .unwrap_or(default_limit);
        ExpertActivation::ClampedSwiglu {
            alpha,
            limit,
            up_offset,
        }
    } else {
        ExpertActivation::Gated(profile.activation)
    };

    let mut layers = Vec::with_capacity(count);
    let mut extensions = Vec::with_capacity(count);
    let mut any_rotary = false;

    for (i, &is_swa_layer) in swa_flags.iter().enumerate() {
        let stem = format!("blk.{i}");
        let qh = layer_integer(index, &key("attention.head_count"), i, count, None)?;
        let kh = layer_integer(index, &key("attention.head_count_kv"), i, count, Some(qh))?;
        let declared_k = optional_layer_integer(index, &key("attention.key_length"), i, count)?;
        let declared_v = optional_layer_integer(index, &key("attention.value_length"), i, count)?;
        let k_width = infer_head_width(&tensors, &stem, hidden, qh, declared_k);
        let v_width = declared_v.unwrap_or(k_width);

        let layer_window = if is_swa_layer { swa_window } else { None };

        let explicit_nope = if index.metadata.contains_key(nope_layers_key.as_str()) {
            layer_integer(index, &nope_layers_key, i, count, Some(0))? != 0
        } else if rope_pattern_is_array {
            layer_integer(index, &rope_pattern_key, i, count, Some(1))? == 0
        } else {
            false
        };
        let is_nope = if has_explicit_rope_schedule {
            explicit_nope || nope_step.is_some_and(|step| (i + 1).is_multiple_of(step))
        } else {
            (profile.nope_on_global_layers && swa_window.is_some() && !is_swa_layer)
                || nope_step.is_some_and(|step| (i + 1).is_multiple_of(step))
        };

        let rotary_width = if is_nope {
            None
        } else {
            any_rotary = true;
            optional_layer_integer(index, &key("rope.dimension_count"), i, count)?
                .filter(|&w| w > 0)
                .or(Some(k_width))
        };

        let attn_norm = opt_norm_slot(
            &tensors,
            &format!("{stem}.attn_norm"),
            profile.normalization,
        );
        let attn_post_norm = opt_norm_slot(
            &tensors,
            &format!("{stem}.post_attention_norm"),
            profile.normalization,
        );
        let ffn_norm = opt_norm_slot(&tensors, &format!("{stem}.ffn_norm"), profile.normalization);
        let ffn_post_norm = opt_norm_slot(
            &tensors,
            &format!("{stem}.post_ffw_norm"),
            profile.normalization,
        );

        let qkv = resolve_qkv(&tensors, &stem, qh, kh, k_width, v_width)?;
        let qk_norm = detect_qk_norm(&tensors, &stem, qh, kh, k_width, epsilon, false);
        let sinks = tensors
            .contains_key(&format!("{stem}.attn_sinks.weight"))
            .then(|| format!("{stem}.attn_sinks.weight"));
        let attn_gate = tensors
            .contains_key(&format!("{stem}.attn_gate.weight"))
            .then(|| projection(&tensors, &format!("{stem}.attn_gate")));

        let is_moe_layer = tensors.contains_key(&format!("{stem}.ffn_gate_inp.weight"));
        let (ffn, declared_width) = if is_moe_layer {
            let ffn = resolve_moe_ffn(
                index,
                p,
                &tensors,
                &stem,
                experts,
                selected,
                profile.default_score,
                profile.default_norm_weights,
                profile.weight_placement,
                expert_activation,
                profile.activation,
                profile.allow_dense_fallback_shared,
            )?;
            let exp_ff = opt_usize(index, &key("expert_feed_forward_length"))?;
            (ffn, exp_ff)
        } else {
            let ffn = resolve_dense_ffn(&tensors, &stem);
            let dense_ff = optional_layer_integer(index, &key("feed_forward_length"), i, count)?;
            (ffn, dense_ff)
        };

        let mask = match (use_chunked_mask, layer_window) {
            (true, Some(chunk_size)) => CausalMaskPolicy::Chunked { chunk_size },
            (_, window) => CausalMaskPolicy::AppendOrder { window },
        };

        let post_rotary_qk_norm_epsilon =
            (!is_nope && use_kq_norm && matches!(qk_norm, QueryKeyNorm::None)).then_some(epsilon);
        layers.push(DenseLayerDefinition {
            residual: ResidualKind::Sequential,
            attention: AttentionDefinition::Causal(Box::new(CausalAttentionDefinition {
                qkv_clip: opt_f64(index, &key("attention.clamp_kqv"))?.map(|v| v as f32),
                norm: attn_norm,
                post_norm: attn_post_norm,
                query_key_norm: qk_norm,
                qkv,
                output: projection(&tensors, &format!("{stem}.attn_output")),
                mask,
                query_heads: qh,
                kv_heads: kh,
                rotary_width,
                declared_key_width: declared_k,
                declared_value_width: declared_v,
            })),
            finish: FinishDefinition::FeedForward {
                weights: Box::new(ffn),
                norm: ffn_norm,
                post_norm: ffn_post_norm,
                declared_width,
            },
        });
        extensions.push(LayerAttentionExtensions {
            rotary: if is_nope {
                LayerRotary::None
            } else {
                LayerRotary::Default
            },
            temp_tuning: if is_nope { temp_tuning } else { None },
            post_rotary_qk_norm_epsilon,
            sinks,
            attn_gate,
        });
    }

    let output_norm =
        opt_norm_slot(&tensors, "output_norm", profile.normalization).ok_or_else(|| {
            invalid(
                "output_norm.weight",
                "required final norm tensor is missing",
            )
        })?;

    let def = DenseDefinition {
        attention_softcap,
        final_softcap,
        normalization: profile.normalization,
        embedding_gain,
        residual_gain,
        logits_gain,
        activation: profile.activation,
        hidden,
        max_sequence_length: context,
        declared_input_vocab: opt_usize(index, &key("vocab_size"))?,
        epsilon,
        position: if any_rotary {
            PositionEncoding::Rotary {
                base: rope.base,
                scale: rope.scale,
                layout: profile.rotary_layout,
                factors: rope.factors,
                cos_sin_scale: rope.cos_sin_scale,
            }
        } else {
            PositionEncoding::None
        },
        attention_scale,
        cache_dtype: options.cache_dtype,
        weights: DenseWeights {
            embedding: "token_embd.weight".into(),
            output_norm,
            output: resolve_output_head(&tensors),
        },
        layers,
        tensors,
    };

    let ext_map: BTreeMap<usize, LayerAttentionExtensions> =
        extensions.into_iter().enumerate().collect();
    dense::resolve_with_extensions(
        def,
        options.max_layers,
        options.max_tensors,
        BTreeMap::new(),
        ext_map,
    )
}
