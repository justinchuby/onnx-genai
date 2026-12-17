// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
//! Property-driven GGUF frontends for MoE decoder architectures:
//! Llama 4 (Scout/Maverick), GPT-OSS (20B/120B), GLM-4.5/4.6 MoE, Phi-3.5-MoE,
//! Granite MoE / Granite SWA, Hunyuan MoE / HY-v3, ERNIE 4.5 MoE, MiniMax-M2, Dots1,
//! BailingMoE / BailingMoE2, DBRX, Arctic, Grok, AFMoE, Cohere 2 MoE, EXAONE-MoE,
//! Qwen3-VL-MoE, DeepSeek2-OCR, MiMo2, Flint, Mellum, Maple, Bienenelfe1, Kolibri1,
//! Maion-Coder, and Step3.5.
use super::BuildOptions;
use super::dense::{bindings, layer_integer, optional_layer_integer, projection, scalar};
use super::modern_dense::{
    detect_qk_norm, infer_head_width, invalid, norm_epsilon, opt_bool, opt_f64,
    opt_layer_f32_array, opt_norm_slot, opt_usize, parse_bool_flag_array, parse_rope,
    resolve_dense_ffn, resolve_output_head, resolve_qkv, resolve_swa_layer_flags_ordered,
    validate_common_header,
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
    if matches!(default_score, RouterScore::SigmoidLogitBias) {
        return Ok(RouterScore::SigmoidLogitBias);
    }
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
    shared_sum_scale: f32,
    shared_swiglu_clamp: Option<(f32, bool)>,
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

    let fused_gate_up_key = format!("{stem}.ffn_gate_up_exps.weight");
    let gate_up_fused = tensors.contains_key(&fused_gate_up_key);
    let (gate, gate_bias, up, up_bias) = if gate_up_fused {
        let bias = tensors
            .contains_key(&format!("{stem}.ffn_gate_up_exps.bias"))
            .then(|| format!("{stem}.ffn_gate_up_exps.bias"));
        (None, None, fused_gate_up_key, bias)
    } else {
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
        (gate, gate_bias, up, up_bias)
    };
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
            sum_scale: shared_sum_scale,
            swiglu_clamp: shared_swiglu_clamp,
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
            sum_scale: shared_sum_scale,
            swiglu_clamp: shared_swiglu_clamp,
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
            gate_up_fused,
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
    /// Cohere 2 MoE chooses RMSNorm when `layer_norm_rms_epsilon` is present, else LayerNorm.
    dynamic_norm_from_rms_eps: bool,
    residual: ResidualKind,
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
    /// Default sliding-window size when SWA is implicit (EXAONE-MoE = 128).
    default_swa_window: Option<usize>,
    /// Default SWA stride when `sliding_window_pattern` is absent.
    default_swa_pattern: Option<usize>,
    /// `llama_hparams::set_swa_pattern(n_pattern, dense_first=true)`: layer 0 is global (Cohere2MoE).
    dense_first_swa: bool,
    /// SWA layers use `rope.freq_base_swa` (defaulting to global `rope.base`) without YaRN/factors.
    separate_swa_rope: bool,
    /// Every N-th layer `(i+1) % N == 0` disables RoPE (Llama 4).
    default_nope_step: Option<usize>,
    /// Global layers (non-SWA) disable RoPE (AFMoE, Cohere2MoE, EXAONE-MoE, Maple, Bienenelfe1, Maion-Coder).
    nope_on_global_layers: bool,
    /// Leading dense layers keep RoPE even if they are global (Cohere2MoE).
    keep_rope_on_leading_dense: bool,
    /// Default Llama 4 attention temperature tuning on NoPE layers.
    default_temp_tuning: Option<(f32, f32)>,
    /// Default Llama 4 post-RoPE weightless per-head Q/K RMSNorm (`use_kq_norm`).
    default_use_kq_norm: bool,
    /// GPT-OSS clamped SwiGLU `(alpha, default_limit, up_offset)`.
    clamped_swiglu: Option<(f32, f32, f32)>,
    /// Arctic parallel residual dense FFN alongside routed experts.
    allow_dense_fallback_shared: bool,
    /// Scale factor applied to `(routed + shared)` sum (Cohere2MoE = 0.5).
    shared_sum_scale: f32,
    /// Granite-style reciprocal logit scale (`logits / logit_scale`).
    reciprocal_logit_scale: bool,
    /// DeepSeek2-OCR (`deepseek2ocr.cpp:77-91`): unscaled full-head NEOX RoPE without factors.
    unscaled_full_rope: bool,
    /// Step3.5 (`step35.cpp:9`): global (non-SWA) layers rotate half of the rotary width.
    half_global_rope: bool,
    /// SwiGLU clamp mode when `swiglu_clamp_{exp,shexp}` metadata is positive:
    /// `Some(false)` = `ggml_swiglu_clamp` (Maple), `Some(true)` = clamp after SiLU (Step3.5).
    swiglu_clamp_after_silu: Option<bool>,
    /// SmallThinker (`smallthinker.cpp:107`): router logits are computed from the
    /// pre-attention block input `inpL` rather than `ffn_norm(ffn_inp)`.
    router_from_block_input: bool,
}

fn profile_for(arch: &str) -> Option<ModernMoeProfile> {
    let base = ModernMoeProfile {
        prefix: "",
        normalization: NormalizationKind::Rms,
        dynamic_norm_from_rms_eps: false,
        residual: ResidualKind::Sequential,
        activation: Activation::Silu,
        rotary_layout: RotaryLayout::SplitHalves,
        default_rope_base: 10_000.0,
        default_score: RouterScore::Softmax,
        default_norm_weights: true,
        weight_placement: ExpertWeightPlacement::Output,
        chunked_attention_default: None,
        even_layers_swa: false,
        default_swa_window: None,
        default_swa_pattern: None,
        dense_first_swa: false,
        separate_swa_rope: false,
        default_nope_step: None,
        nope_on_global_layers: false,
        keep_rope_on_leading_dense: false,
        default_temp_tuning: None,
        default_use_kq_norm: false,
        clamped_swiglu: None,
        allow_dense_fallback_shared: false,
        shared_sum_scale: 1.0,
        reciprocal_logit_scale: false,
        unscaled_full_rope: false,
        half_global_rope: false,
        swiglu_clamp_after_silu: None,
        router_from_block_input: false,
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
        "granite_swa" => ModernMoeProfile {
            prefix: "granite_swa",
            rotary_layout: RotaryLayout::AdjacentPairs,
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
        "hy_v3" => ModernMoeProfile {
            prefix: "hy_v3",
            rotary_layout: RotaryLayout::SplitHalves,
            default_score: RouterScore::Sigmoid,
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
        "cohere2moe" => ModernMoeProfile {
            prefix: "cohere2moe",
            normalization: NormalizationKind::Layer,
            dynamic_norm_from_rms_eps: true,
            residual: ResidualKind::ParallelSharedNorm,
            rotary_layout: RotaryLayout::AdjacentPairs,
            default_score: RouterScore::Sigmoid,
            default_norm_weights: false,
            default_swa_pattern: Some(4),
            dense_first_swa: true,
            separate_swa_rope: true,
            nope_on_global_layers: true,
            keep_rope_on_leading_dense: true,
            shared_sum_scale: 0.5,
            ..base
        },
        "exaone-moe" => ModernMoeProfile {
            prefix: "exaone-moe",
            rotary_layout: RotaryLayout::SplitHalves,
            default_score: RouterScore::Sigmoid,
            default_norm_weights: true,
            default_swa_window: Some(128),
            default_swa_pattern: Some(4),
            separate_swa_rope: true,
            nope_on_global_layers: true,
            ..base
        },
        "qwen3vlmoe" => ModernMoeProfile {
            prefix: "qwen3vlmoe",
            rotary_layout: RotaryLayout::SplitHalves,
            default_score: RouterScore::Softmax,
            default_norm_weights: true,
            ..base
        },
        "deepseek2-ocr" => ModernMoeProfile {
            prefix: "deepseek2-ocr",
            rotary_layout: RotaryLayout::SplitHalves,
            default_score: RouterScore::Softmax,
            default_norm_weights: false,
            unscaled_full_rope: true,
            ..base
        },
        "mimo2" => ModernMoeProfile {
            prefix: "mimo2",
            rotary_layout: RotaryLayout::SplitHalves,
            default_score: RouterScore::Sigmoid,
            default_norm_weights: true,
            separate_swa_rope: true,
            ..base
        },
        "flint" => ModernMoeProfile {
            prefix: "flint",
            rotary_layout: RotaryLayout::SplitHalves,
            default_score: RouterScore::Sigmoid,
            default_norm_weights: true,
            ..base
        },
        "mellum" => ModernMoeProfile {
            prefix: "mellum",
            rotary_layout: RotaryLayout::SplitHalves,
            default_score: RouterScore::Softmax,
            default_norm_weights: true,
            default_swa_pattern: Some(4),
            separate_swa_rope: true,
            ..base
        },
        "maple" => ModernMoeProfile {
            prefix: "maple",
            rotary_layout: RotaryLayout::SplitHalves,
            default_score: RouterScore::Softmax,
            default_norm_weights: true,
            separate_swa_rope: true,
            nope_on_global_layers: true,
            swiglu_clamp_after_silu: Some(false),
            ..base
        },
        "bienenelfe1" => ModernMoeProfile {
            prefix: "bienenelfe1",
            rotary_layout: RotaryLayout::SplitHalves,
            default_score: RouterScore::SigmoidLogitBias,
            default_norm_weights: true,
            nope_on_global_layers: true,
            ..base
        },
        "kolibri1" => ModernMoeProfile {
            prefix: "kolibri1",
            rotary_layout: RotaryLayout::SplitHalves,
            default_score: RouterScore::SigmoidLogitBias,
            default_norm_weights: true,
            nope_on_global_layers: true,
            ..base
        },
        "maion-coder" => ModernMoeProfile {
            prefix: "maion-coder",
            rotary_layout: RotaryLayout::SplitHalves,
            default_score: RouterScore::Softmax,
            default_norm_weights: true,
            nope_on_global_layers: true,
            ..base
        },
        "step35" => ModernMoeProfile {
            prefix: "step35",
            rotary_layout: RotaryLayout::SplitHalves,
            default_score: RouterScore::Sigmoid,
            default_norm_weights: true,
            separate_swa_rope: true,
            half_global_rope: true,
            swiglu_clamp_after_silu: Some(true),
            ..base
        },
        "smallthinker" => ModernMoeProfile {
            prefix: "smallthinker",
            activation: Activation::Relu,
            rotary_layout: RotaryLayout::SplitHalves,
            default_score: RouterScore::Softmax,
            default_norm_weights: true,
            default_swa_pattern: Some(4),
            dense_first_swa: true,
            separate_swa_rope: true,
            router_from_block_input: true,
            ..base
        },
        "clef-omni" => ModernMoeProfile {
            prefix: "clef-omni",
            rotary_layout: RotaryLayout::SplitHalves,
            default_rope_base: 1_000_000.0,
            ..base
        },
        "muse-spark" => ModernMoeProfile {
            prefix: "muse-spark",
            rotary_layout: RotaryLayout::AdjacentPairs,
            default_rope_base: 1_000_000.0,
            separate_swa_rope: true,
            ..base
        },
        "laguna" => ModernMoeProfile {
            prefix: "laguna",
            rotary_layout: RotaryLayout::SplitHalves,
            default_rope_base: 1_000_000.0,
            separate_swa_rope: true,
            ..base
        },
        "grovemoe" => ModernMoeProfile {
            prefix: "grovemoe",
            rotary_layout: RotaryLayout::SplitHalves,
            default_rope_base: 1_000_000.0,
            ..base
        },
        "minimax-01" => ModernMoeProfile {
            prefix: "minimax-01",
            rotary_layout: RotaryLayout::SplitHalves,
            default_rope_base: 1_000_000.0,
            ..base
        },
        "minimax-m3" => ModernMoeProfile {
            prefix: "minimax-m3",
            rotary_layout: RotaryLayout::SplitHalves,
            default_rope_base: 1_000_000.0,
            default_score: RouterScore::Sigmoid,
            ..base
        },
        "k2-horizon" => ModernMoeProfile {
            prefix: "k2-horizon",
            rotary_layout: RotaryLayout::SplitHalves,
            default_rope_base: 1_000_000.0,
            default_score: RouterScore::Sigmoid,
            ..base
        },
        "beam" => ModernMoeProfile {
            prefix: "beam",
            rotary_layout: RotaryLayout::SplitHalves,
            default_rope_base: 1_000_000.0,
            separate_swa_rope: true,
            ..base
        },
        "ergo" => ModernMoeProfile {
            prefix: "ergo",
            activation: Activation::ReluSquared,
            rotary_layout: RotaryLayout::AdjacentPairs,
            default_rope_base: 1_000_000.0,
            separate_swa_rope: true,
            ..base
        },
        "inkling2" => ModernMoeProfile {
            prefix: "inkling2",
            rotary_layout: RotaryLayout::SplitHalves,
            default_nope_step: Some(1),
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
    let total_blocks = validate_common_header(index, p, options)?;
    let nextn_layers = opt_usize(index, &key("nextn_predict_layers"))?.unwrap_or(0);
    if nextn_layers >= total_blocks {
        return Err(invalid(
            &key("nextn_predict_layers"),
            format!(
                "nextn_predict_layers={nextn_layers} must be less than block_count={total_blocks}"
            ),
        ));
    }
    let count = total_blocks - nextn_layers;
    let hidden = scalar(index, &key("embedding_length"))?;
    let context = scalar(index, &key("context_length"))?;
    let normalization = if profile.dynamic_norm_from_rms_eps {
        if index
            .metadata
            .contains_key(key("attention.layer_norm_rms_epsilon").as_str())
        {
            NormalizationKind::Rms
        } else {
            NormalizationKind::Layer
        }
    } else {
        profile.normalization
    };
    let epsilon = norm_epsilon(index, p, normalization)?;
    let mut tensors = bindings(index);
    if nextn_layers > 0 {
        // Upstream `llama.cpp` appends NextN / MTP draft blocks (`blk.{count..total_blocks}`)
        // to the GGUF; strip those draft-only tensors when building the main trunk decoder.
        tensors.retain(|name, _| {
            let Some(rest) = name.strip_prefix("blk.") else {
                return true;
            };
            let Some((idx_str, _)) = rest.split_once('.') else {
                return true;
            };
            idx_str.parse::<usize>().is_ok_and(|idx| idx < count)
        });
    }
    let mut rope = parse_rope(index, p, context, &tensors, profile.default_rope_base)?;
    if profile.unscaled_full_rope {
        rope.scale = 1.0;
        rope.factors = crate::models::dense::RotaryFactors::None;
        rope.cos_sin_scale = 1.0;
    }

    let default_experts = opt_usize(index, &key("expert_count"))?;
    let leading_dense = opt_usize(index, &key("leading_dense_block_count"))?.unwrap_or(0);
    let raw_swa = opt_usize(index, &key("attention.sliding_window"))?
        .or(opt_usize(index, &key("attention.chunk_size"))?);
    let swa_disabled = matches!(raw_swa, Some(0));
    let use_chunked_mask = profile.chunked_attention_default.is_some() && !swa_disabled;
    let swa_window = if swa_disabled {
        None
    } else if arch == "smallthinker" && raw_swa.is_some_and(|w| w > 0) {
        // Upstream `smallthinker.cpp:6-8`: any positive sliding_window enables SWA with 4096 window.
        Some(4096)
    } else {
        raw_swa
            .or(profile.chunked_attention_default)
            .or(profile.default_swa_window)
            .filter(|&w| w > 0)
    };
    let rope_base_swa = opt_f64(index, &key("rope.freq_base_swa"))?.unwrap_or(rope.base);
    let explicit_nope_step = opt_usize(index, &key("rope.no_rope_layer_step"))?
        .or(opt_usize(index, &key("attention.no_rope_layer_step"))?)
        .filter(|&n| n > 0);
    let rope_pattern_key = key("attention.rope_pattern");
    let rope_pattern_scalar = match index.metadata.get(rope_pattern_key.as_str()) {
        Some(M::Array(_)) | None => None,
        Some(_) => opt_usize(index, &rope_pattern_key)?,
    };
    let rope_pattern_flags = if matches!(
        index.metadata.get(rope_pattern_key.as_str()),
        Some(M::Array(_))
    ) {
        Some(parse_bool_flag_array(
            index,
            &rope_pattern_key,
            total_blocks,
        )?)
    } else {
        None
    };
    let nope_layers_key = key("rope.no_rope_layers");
    let has_explicit_rope_schedule = explicit_nope_step.is_some()
        || rope_pattern_scalar.is_some()
        || rope_pattern_flags.is_some()
        || index.metadata.contains_key(nope_layers_key.as_str());
    let nope_step = if let Some(step) = explicit_nope_step {
        Some(step)
    } else if let Some(step) = rope_pattern_scalar {
        (step > 0).then_some(step)
    } else if rope_pattern_flags.is_some()
        || (swa_disabled && profile.chunked_attention_default.is_some())
    {
        // `llama4.cpp`: explicit `sliding_window = 0` disables implicit default chunked attention
        // and default NoPE unless an explicit rope/no-rope schedule was provided.
        None
    } else {
        profile.default_nope_step
    };
    let swa_flags = if swa_window.is_some() {
        let mut flags = resolve_swa_layer_flags_ordered(
            index,
            p,
            total_blocks,
            profile.even_layers_swa,
            profile.default_swa_pattern,
            nope_step,
            profile.dense_first_swa,
        )?;
        flags.truncate(count);
        flags
    } else {
        vec![false; count]
    };
    let use_kq_norm = opt_bool(index, &key("attention.use_kq_norm"))?.unwrap_or(
        profile.default_use_kq_norm && !(arch == "llama4" && default_experts == Some(128)),
    );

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
    let attention_value_scale = opt_f64(index, &key("attention.value_scale"))?
        .filter(|&v| v != 1.0)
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

    let base_expert_activation =
        if let Some((alpha, default_limit, up_offset)) = profile.clamped_swiglu {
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
    let swiglu_clamp_exp = if profile.swiglu_clamp_after_silu.is_some() {
        opt_layer_f32_array(index, &key("swiglu_clamp_exp"), total_blocks)?
    } else {
        None
    };
    let swiglu_clamp_shexp = if profile.swiglu_clamp_after_silu.is_some() {
        opt_layer_f32_array(index, &key("swiglu_clamp_shexp"), total_blocks)?
    } else {
        None
    };

    let mut layers = Vec::with_capacity(count);
    let mut extensions = Vec::with_capacity(count);
    let mut any_rotary = false;

    for (i, &is_swa_layer) in swa_flags.iter().enumerate() {
        let stem = format!("blk.{i}");
        let qh = layer_integer(index, &key("attention.head_count"), i, total_blocks, None)?;
        let kh = layer_integer(
            index,
            &key("attention.head_count_kv"),
            i,
            total_blocks,
            Some(qh),
        )?;
        let declared_k =
            optional_layer_integer(index, &key("attention.key_length"), i, total_blocks)?;
        let declared_v =
            optional_layer_integer(index, &key("attention.value_length"), i, total_blocks)?;
        let k_width = infer_head_width(&tensors, &stem, hidden, qh, declared_k);
        let v_width = declared_v.unwrap_or(k_width);

        let layer_window = if is_swa_layer { swa_window } else { None };

        let explicit_nope = if index.metadata.contains_key(nope_layers_key.as_str()) {
            layer_integer(index, &nope_layers_key, i, total_blocks, Some(0))? != 0
        } else if let Some(ref flags) = rope_pattern_flags {
            !flags[i]
        } else {
            false
        };
        let is_nope = if arch == "smallthinker" {
            // Upstream `smallthinker.cpp:6-21`: when SWA is enabled, `n_no_rope_layer_step`
            // defaults to 4 (so dense-first global layers 0, 4, 8... are NoPE).
            swa_window.is_some() && {
                let step = explicit_nope_step.unwrap_or(4);
                step > 0 && step != total_blocks && i.is_multiple_of(step)
            }
        } else if has_explicit_rope_schedule {
            explicit_nope || nope_step.is_some_and(|step| (i + 1).is_multiple_of(step))
        } else {
            let global_nope = profile.nope_on_global_layers
                && swa_window.is_some()
                && !is_swa_layer
                && !(profile.keep_rope_on_leading_dense && i < leading_dense);
            global_nope || nope_step.is_some_and(|step| (i + 1).is_multiple_of(step))
        };

        let layer_rotary = if is_nope {
            LayerRotary::None
        } else if is_swa_layer && profile.separate_swa_rope {
            LayerRotary::Custom {
                base: rope_base_swa,
                scale: 1.0,
                use_model_factors: false,
            }
        } else {
            LayerRotary::Default
        };

        let rotary_width = if is_nope {
            None
        } else {
            any_rotary = true;
            let base_rot = if profile.unscaled_full_rope {
                k_width
            } else {
                optional_layer_integer(index, &key("rope.dimension_count"), i, total_blocks)?
                    .filter(|&w| w > 0)
                    .unwrap_or(k_width)
            };
            let rot = if profile.half_global_rope && !is_swa_layer && base_rot >= 4 {
                base_rot / 2
            } else {
                base_rot
            };
            Some(rot)
        };

        let attn_norm = opt_norm_slot(&tensors, &format!("{stem}.attn_norm"), normalization);
        let attn_post_norm = opt_norm_slot(
            &tensors,
            &format!("{stem}.post_attention_norm"),
            normalization,
        );
        let ffn_norm = opt_norm_slot(&tensors, &format!("{stem}.ffn_norm"), normalization);
        let ffn_post_norm =
            opt_norm_slot(&tensors, &format!("{stem}.post_ffw_norm"), normalization);
        let residual = if profile.residual == ResidualKind::ParallelSharedNorm && ffn_norm.is_none()
        {
            ResidualKind::ParallelSharedNorm
        } else {
            ResidualKind::Sequential
        };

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
            let layer_experts = optional_layer_integer(index, &key("expert_count"), i, total_blocks)?
                .or(default_experts)
                .ok_or_else(|| {
                    invalid(
                        &key("expert_count"),
                        format!("layer {i} has MoE router {stem}.ffn_gate_inp.weight but missing expert_count"),
                    )
                })?;
            let layer_selected = optional_layer_integer(
                index,
                &key("expert_used_count"),
                i,
                total_blocks,
            )?
            .ok_or_else(|| {
                invalid(
                    &key("expert_used_count"),
                    format!("layer {i} has MoE router {stem}.ffn_gate_inp.weight but missing expert_used_count"),
                )
            })?;
            let layer_exp_act = if let (Some(clamp_after_silu), Some(limits)) =
                (profile.swiglu_clamp_after_silu, &swiglu_clamp_exp)
                && limits[i] > 1e-6
            {
                ExpertActivation::SwigluClamp {
                    limit: limits[i],
                    clamp_after_silu,
                }
            } else {
                base_expert_activation
            };
            let shared_swiglu_clamp = if let (Some(clamp_after_silu), Some(limits)) =
                (profile.swiglu_clamp_after_silu, &swiglu_clamp_shexp)
                && limits[i] > 1e-6
            {
                Some((limits[i], clamp_after_silu))
            } else {
                None
            };
            let ffn = resolve_moe_ffn(
                index,
                p,
                &tensors,
                &stem,
                layer_experts,
                layer_selected,
                profile.default_score,
                profile.default_norm_weights,
                profile.weight_placement,
                layer_exp_act,
                profile.activation,
                profile.allow_dense_fallback_shared,
                profile.shared_sum_scale,
                shared_swiglu_clamp,
            )?;
            let exp_ff =
                optional_layer_integer(index, &key("expert_feed_forward_length"), i, total_blocks)?;
            (ffn, exp_ff)
        } else {
            let ffn = resolve_dense_ffn(&tensors, &stem);
            let dense_ff =
                optional_layer_integer(index, &key("feed_forward_length"), i, total_blocks)?;
            (ffn, dense_ff)
        };

        let mask = match (use_chunked_mask, layer_window) {
            (true, Some(chunk_size)) => CausalMaskPolicy::Chunked { chunk_size },
            (_, window) => CausalMaskPolicy::AppendOrder { window },
        };

        let post_rotary_qk_norm_epsilon =
            (!is_nope && use_kq_norm && matches!(qk_norm, QueryKeyNorm::None)).then_some(epsilon);
        layers.push(DenseLayerDefinition {
            residual,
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
                norm: if residual == ResidualKind::ParallelSharedNorm {
                    None
                } else {
                    ffn_norm
                },
                post_norm: ffn_post_norm,
                declared_width,
            },
        });
        extensions.push(LayerAttentionExtensions {
            rotary: layer_rotary,
            temp_tuning: if is_nope { temp_tuning } else { None },
            post_rotary_qk_norm_epsilon,
            post_rotary_qk_norm: None,
            weightless_q_weighted_k_rms: None,
            attention_sub_norm: None,
            attention_value_scale,
            loop_post_norm: None,
            router_from_block_input: profile.router_from_block_input,
            sinks,
            attn_gate,
        });
    }

    let output_norm = opt_norm_slot(&tensors, "output_norm", normalization).ok_or_else(|| {
        invalid(
            "output_norm.weight",
            "required final norm tensor is missing",
        )
    })?;

    let def = DenseDefinition {
        attention_softcap,
        final_softcap,
        normalization,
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
