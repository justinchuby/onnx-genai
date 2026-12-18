// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
//! Property-driven GGUF frontends for dense & attention-variant architectures:
//! Gemma 3, Cohere 2 (Command A / R7B), Mistral 3, SmolLM 3, EXAONE 4, OLMo 3, GLM-4 / ChatGLM,
//! Baichuan, Nemotron, Seed-OSS, Hunyuan Dense, ERNIE 4.5 Dense, Chameleon, Solar, Apertus,
//! Falcon, DeepSeek v1, BLOOM, CodeShell, Refact, XVERSE, JAIS, PLaMo / PLaMo 3, BitNet,
//! OpenELM, Pangu-Embedded, MainCoder, NanBeige, Hunyuan-VL, Qwen2-VL, Qwen3-VL, PaddleOCR,
//! Moshi, and CogVLM.
use super::dense::{
    bindings, integer, layer_integer, number, optional_layer_integer, projection, rms_epsilon,
    scalar,
};
use super::{BuildOptions, projection as qkv_projection};
use crate::component::{LinearWeights, TensorBinding};
use crate::models::dense::{
    self, AttentionDefinition, CausalAttentionDefinition, CausalMaskPolicy, DenseDefinition,
    DenseLayerDefinition, DenseModelExtensions, DenseWeights, FeedForwardWeights, FinishDefinition,
    GateUpWeights, LayerAttentionExtensions, LayerRotary, NormalizationKind, NormalizationWeights,
    PositionEncoding, QkvWeights, QueryKeyNorm, ResidualKind, ResolvedDenseModel, RotaryFactors,
    RotaryLayout,
};
use crate::nn::Activation;
use crate::{MobiusError, Result};
use nxrt_loader::{GgufIndex, GgufMetadataValue as M};
use std::collections::BTreeMap;

pub(super) fn invalid(field: &str, reason: impl std::fmt::Display) -> MobiusError {
    MobiusError::InvalidArgument(format!("GGUF field {field:?}: {reason}"))
}

pub(super) fn opt_usize(index: &GgufIndex<'_>, key: &str) -> Result<Option<usize>> {
    index
        .metadata
        .get(key)
        .map(|v| integer(*v, key))
        .transpose()
}

pub(super) fn opt_f64(index: &GgufIndex<'_>, key: &str) -> Result<Option<f64>> {
    match index.metadata.get(key) {
        None => Ok(None),
        Some(_) => number(index, key, None).map(Some),
    }
}

pub(super) fn opt_bool(index: &GgufIndex<'_>, key: &str) -> Result<Option<bool>> {
    match index.metadata.get(key) {
        None => Ok(None),
        Some(M::Bool(b)) => Ok(Some(*b)),
        Some(other) => Err(invalid(
            key,
            format!("expected boolean metadata, got {other:?}"),
        )),
    }
}

pub(super) fn validate_common_header(
    index: &GgufIndex<'_>,
    prefix: &str,
    options: BuildOptions,
) -> Result<usize> {
    if !matches!(
        index.metadata.get("general.type"),
        None | Some(M::String("model"))
    ) {
        return Err(invalid(
            "general.type",
            "adapter containers are not base models",
        ));
    }
    let causal_key = format!("{prefix}.attention.causal");
    if !matches!(
        index.metadata.get(causal_key.as_str()),
        None | Some(M::Bool(true))
    ) {
        return Err(invalid(
            &causal_key,
            "non-causal topology is not supported by causal text decoder",
        ));
    }
    let count = scalar(index, &format!("{prefix}.block_count"))?;
    if count > options.max_layers {
        return Err(invalid(
            &format!("{prefix}.block_count"),
            format!(
                "layer count {count} exceeds configured construction bound {}",
                options.max_layers
            ),
        ));
    }
    Ok(count)
}

pub(super) struct ParsedRope {
    pub base: f64,
    pub scale: f32,
    pub factors: RotaryFactors,
    pub cos_sin_scale: f32,
    /// YaRN attention mscale (`1.0 + log_mul * ln(factor)`) for MLA QK scaling.
    pub yarn_mscale: f32,
    pub yarn: Option<(usize, f32, f32, f32)>,
}

/// Parse standard/linear/YaRN/freq-factor RoPE metadata matching `llama.cpp`.
pub(super) fn parse_rope(
    index: &GgufIndex<'_>,
    prefix: &str,
    context: usize,
    tensors: &BTreeMap<String, TensorBinding>,
    default_base: f64,
) -> Result<ParsedRope> {
    let base = number(
        index,
        &format!("{prefix}.rope.freq_base"),
        Some(default_base),
    )?;
    let kind_key = format!("{prefix}.rope.scaling.type");
    let factor_key = format!("{prefix}.rope.scaling.factor");
    let legacy_key = format!("{prefix}.rope.scale_linear");
    let scaling_type = match index.metadata.get(kind_key.as_str()) {
        Some(M::String(s)) => *s,
        None => "none",
        Some(other) => {
            return Err(invalid(
                &kind_key,
                format!("expected string rotary scaling type, got {other:?}"),
            ));
        }
    };
    let factor = if index.metadata.contains_key(factor_key.as_str()) {
        number(index, &factor_key, None)?
    } else if index.metadata.contains_key(legacy_key.as_str()) {
        number(index, &legacy_key, None)?
    } else {
        1.0
    };
    let static_factors = if tensors.contains_key("rope_freqs.weight") {
        RotaryFactors::Static {
            source: "rope_freqs.weight".into(),
        }
    } else {
        RotaryFactors::None
    };

    match scaling_type {
        "none" => Ok(ParsedRope {
            base,
            scale: if factor > 0.0 { factor as f32 } else { 1.0 },
            factors: static_factors,
            cos_sin_scale: 1.0,
            yarn_mscale: 1.0,
            yarn: None,
        }),
        "linear" => Ok(ParsedRope {
            base,
            scale: factor as f32,
            factors: static_factors,
            cos_sin_scale: 1.0,
            yarn_mscale: 1.0,
            yarn: None,
        }),
        "yarn" => {
            let orig_ctx = opt_usize(
                index,
                &format!("{prefix}.rope.scaling.original_context_length"),
            )?
            .unwrap_or(context)
            .max(1);
            let beta_fast = number(
                index,
                &format!("{prefix}.rope.scaling.yarn_beta_fast"),
                Some(32.0),
            )? as f32;
            let beta_slow = number(
                index,
                &format!("{prefix}.rope.scaling.yarn_beta_slow"),
                Some(1.0),
            )? as f32;
            let attn_factor = opt_f64(index, &format!("{prefix}.rope.scaling.attn_factor"))?;
            // `llama.cpp` converter writes `rope.scaling.yarn_log_multiplier = 0.1 * mscale_all_dim`.
            let yarn_log_mul =
                opt_f64(index, &format!("{prefix}.rope.scaling.yarn_log_multiplier"))?;
            let mscale_all_dim =
                opt_f64(index, &format!("{prefix}.rope.scaling.yarn_mscale_all_dim"))?;
            let log_mul = yarn_log_mul.unwrap_or_else(|| 0.1 * mscale_all_dim.unwrap_or(1.0));
            let base_mscale = if factor > 1.0 {
                (log_mul * factor.ln() + 1.0) as f32
            } else {
                1.0
            };
            let yarn_mscale = if let Some(a) = attn_factor
                && a > 0.0
            {
                (a as f32) * base_mscale
            } else {
                base_mscale
            };
            let cos_sin_scale = if let Some(a) = attn_factor
                && a > 0.0
            {
                a as f32
            } else {
                base_mscale
            };
            Ok(ParsedRope {
                base,
                scale: factor as f32,
                factors: RotaryFactors::Yarn {
                    orig_ctx,
                    beta_fast,
                    beta_slow,
                },
                cos_sin_scale,
                yarn_mscale,
                yarn: Some((orig_ctx, beta_fast, beta_slow, cos_sin_scale)),
            })
        }
        other => Err(invalid(
            &kind_key,
            format!("unsupported rotary scaling type {other:?}"),
        )),
    }
}

pub(super) fn norm_epsilon(
    index: &GgufIndex<'_>,
    prefix: &str,
    norm_kind: NormalizationKind,
) -> Result<f32> {
    match norm_kind {
        NormalizationKind::Rms => {
            let rms_key = format!("{prefix}.attention.layer_norm_rms_epsilon");
            let ln_key = format!("{prefix}.attention.layer_norm_epsilon");
            if index.metadata.contains_key(rms_key.as_str())
                || index.metadata.contains_key(ln_key.as_str())
            {
                rms_epsilon(index, prefix)
            } else {
                Ok(1e-5)
            }
        }
        NormalizationKind::Layer => {
            let ln_key = format!("{prefix}.attention.layer_norm_epsilon");
            let rms_key = format!("{prefix}.attention.layer_norm_rms_epsilon");
            if index.metadata.contains_key(ln_key.as_str()) {
                Ok(number(index, &ln_key, None)? as f32)
            } else if index.metadata.contains_key(rms_key.as_str()) {
                Ok(number(index, &rms_key, None)? as f32)
            } else {
                Ok(1e-5)
            }
        }
    }
}

pub(super) fn opt_norm_slot(
    tensors: &BTreeMap<String, TensorBinding>,
    role: &str,
    norm_kind: NormalizationKind,
) -> Option<NormalizationWeights> {
    let suffixed = format!("{role}.weight");
    let scale = if tensors.contains_key(&suffixed) {
        suffixed
    } else if tensors.contains_key(role) {
        // Upstream `llama.cpp` stores certain post-norm weights without a `.weight`
        // suffix (e.g. `plamo3.cpp`: `blk.{i}.post_attention_norm`, `blk.{i}.post_ffw_norm`).
        role.to_string()
    } else {
        return None;
    };
    let bias_key = format!("{role}.bias");
    let bias = (norm_kind == NormalizationKind::Layer && tensors.contains_key(&bias_key))
        .then_some(bias_key);
    Some(NormalizationWeights::Affine { scale, bias })
}

pub(super) fn resolve_output_head(tensors: &BTreeMap<String, TensorBinding>) -> LinearWeights {
    if tensors.contains_key("output.weight") {
        projection(tensors, "output")
    } else {
        LinearWeights {
            weight: "token_embd.weight".into(),
            bias: tensors
                .contains_key("output.bias")
                .then(|| "output.bias".into()),
        }
    }
}

/// Detect per-head RMS, full-width RMS, or per-head LayerNorm Q/K normalization
/// directly from the actual `blk.{i}.attn_{q,k}_norm.weight` tensors and shapes.
pub(super) fn detect_qk_norm(
    tensors: &BTreeMap<String, TensorBinding>,
    stem: &str,
    qh: usize,
    kh: usize,
    head_width: usize,
    epsilon: f32,
    prefer_layer_norm: bool,
) -> QueryKeyNorm {
    let q_key = format!("{stem}.attn_q_norm.weight");
    let k_key = format!("{stem}.attn_k_norm.weight");
    let (Some(qt), Some(kt)) = (tensors.get(&q_key), tensors.get(&k_key)) else {
        return QueryKeyNorm::None;
    };
    if (prefer_layer_norm || qt.logical_shape == [qh, head_width])
        && qt.logical_shape == [qh, head_width]
        && kt.logical_shape == [kh, head_width]
    {
        return QueryKeyNorm::PerHeadLayer {
            query: q_key,
            key: k_key,
            epsilon,
        };
    }
    if qt.logical_shape == [qh * head_width] && kt.logical_shape == [kh * head_width] {
        QueryKeyNorm::FullRms {
            query: q_key,
            key: k_key,
            epsilon,
        }
    } else {
        QueryKeyNorm::PerHeadRms {
            query: q_key,
            key: k_key,
            epsilon,
        }
    }
}

pub(super) fn infer_head_width(
    tensors: &BTreeMap<String, TensorBinding>,
    stem: &str,
    hidden: usize,
    qh: usize,
    declared_key_width: Option<usize>,
) -> usize {
    if let Some(w) = declared_key_width
        && w > 0
    {
        return w;
    }
    if let Some(q) = tensors.get(&format!("{stem}.attn_q.weight"))
        && let Some(&rows) = q.logical_shape.first()
        && qh > 0
        && rows.is_multiple_of(qh)
    {
        return rows / qh;
    }
    if qh > 0 && hidden.is_multiple_of(qh) {
        hidden / qh
    } else {
        hidden
    }
}

pub(super) fn resolve_qkv(
    tensors: &BTreeMap<String, TensorBinding>,
    stem: &str,
    qh: usize,
    kh: usize,
    k_width: usize,
    v_width: usize,
) -> Result<QkvWeights> {
    let q_width = qh.checked_mul(k_width).ok_or_else(|| {
        invalid(
            stem,
            format!("attention Q width overflow for head_count={qh}, key_length={k_width}"),
        )
    })?;
    let k_proj = kh.checked_mul(k_width).ok_or_else(|| {
        invalid(
            stem,
            format!("attention K width overflow for head_count_kv={kh}, key_length={k_width}"),
        )
    })?;
    let v_proj = kh.checked_mul(v_width).ok_or_else(|| {
        invalid(
            stem,
            format!("attention V width overflow for head_count_kv={kh}, value_length={v_width}"),
        )
    })?;
    qkv_projection::qkv(tensors, stem, [q_width, k_proj, v_proj])
}

pub(super) fn parse_bool_flag_array(
    index: &GgufIndex<'_>,
    key: &str,
    count: usize,
) -> Result<Vec<bool>> {
    let value = index
        .metadata
        .get(key)
        .ok_or_else(|| invalid(key, "missing boolean flag array"))?;
    let M::Array(arr) = value else {
        return Err(invalid(
            key,
            format!("expected boolean/integer array of length {count}, got {value:?}"),
        ));
    };
    if arr.len() != count {
        return Err(invalid(
            key,
            format!("expected array of length {count}, got {}", arr.len()),
        ));
    }
    let mut flags = Vec::with_capacity(count);
    for elem in arr.iter() {
        let elem = elem.map_err(|e| invalid(key, format!("malformed array element: {e}")))?;
        let flag = match elem {
            M::Bool(b) => b,
            M::Uint8(v) => v != 0,
            M::Int8(v) => v != 0,
            M::Uint16(v) => v != 0,
            M::Int16(v) => v != 0,
            M::Uint32(v) => v != 0,
            M::Int32(v) => v != 0,
            M::Uint64(v) => v != 0,
            M::Int64(v) => v != 0,
            other => {
                return Err(invalid(
                    key,
                    format!("expected bool or integer layer flag, got {other:?}"),
                ));
            }
        };
        flags.push(flag);
    }
    Ok(flags)
}

/// Resolve per-layer local/sliding/chunked attention flags from `llama.cpp` GGUF metadata:
/// supports `{prefix}.attention.sliding_window_layers`, scalar OR per-layer array
/// `{prefix}.attention.sliding_window_pattern`, alternating even-layer SWA, and default stride
/// (with optional `dense_first`, matching `llama_hparams::set_swa_pattern`).
pub(super) fn resolve_swa_layer_flags(
    index: &GgufIndex<'_>,
    prefix: &str,
    count: usize,
    even_layers_swa: bool,
    default_pattern: Option<usize>,
    fallback_step: Option<usize>,
) -> Result<Vec<bool>> {
    resolve_swa_layer_flags_ordered(
        index,
        prefix,
        count,
        even_layers_swa,
        default_pattern,
        fallback_step,
        false,
    )
}

pub(super) fn resolve_swa_layer_flags_ordered(
    index: &GgufIndex<'_>,
    prefix: &str,
    count: usize,
    even_layers_swa: bool,
    default_pattern: Option<usize>,
    fallback_step: Option<usize>,
    dense_first: bool,
) -> Result<Vec<bool>> {
    let layers_key = format!("{prefix}.attention.sliding_window_layers");
    if index.metadata.contains_key(layers_key.as_str()) {
        return parse_bool_flag_array(index, &layers_key, count);
    }
    let pattern_key = format!("{prefix}.attention.sliding_window_pattern");
    let pattern_is_swa = |i: usize, stride: usize| -> bool {
        if stride == 0 {
            true
        } else if dense_first {
            !i.is_multiple_of(stride)
        } else {
            !(i + 1).is_multiple_of(stride)
        }
    };
    if let Some(val) = index.metadata.get(pattern_key.as_str()) {
        if matches!(val, M::Array(_)) {
            return parse_bool_flag_array(index, &pattern_key, count);
        }
        let stride = opt_usize(index, &pattern_key)?.unwrap_or(0);
        return Ok((0..count).map(|i| pattern_is_swa(i, stride)).collect());
    }
    if even_layers_swa {
        return Ok((0..count).map(|i| i % 2 == 0).collect());
    }
    if let Some(step) = default_pattern.or(fallback_step)
        && step > 0
    {
        return Ok((0..count).map(|i| pattern_is_swa(i, step)).collect());
    }
    Ok(vec![true; count])
}

pub(super) fn opt_layer_f32_array(
    index: &GgufIndex<'_>,
    key: &str,
    count: usize,
) -> Result<Option<Vec<f32>>> {
    let Some(val) = index.metadata.get(key) else {
        return Ok(None);
    };
    let to_f32 = |v: &M<'_>| -> Result<f32> {
        let f = match *v {
            M::Float32(x) => x as f64,
            M::Float64(x) => x,
            M::Int8(x) => x as f64,
            M::Uint8(x) => x as f64,
            M::Int16(x) => x as f64,
            M::Uint16(x) => x as f64,
            M::Int32(x) => x as f64,
            M::Uint32(x) => x as f64,
            M::Int64(x) => x as f64,
            M::Uint64(x) => x as f64,
            ref other => {
                return Err(invalid(
                    key,
                    format!("expected finite float metadata, got {other:?}"),
                ));
            }
        };
        if !f.is_finite() {
            return Err(invalid(key, "expected finite float metadata"));
        }
        Ok(f as f32)
    };
    match val {
        M::Array(arr) => {
            if arr.len() != count {
                return Err(invalid(
                    key,
                    format!(
                        "expected per-layer float array of length {count}, got {}",
                        arr.len()
                    ),
                ));
            }
            let mut out = Vec::with_capacity(count);
            for elem in arr.iter() {
                let elem =
                    elem.map_err(|e| invalid(key, format!("malformed array element: {e}")))?;
                out.push(to_f32(&elem)?);
            }
            Ok(Some(out))
        }
        scalar => Ok(Some(vec![to_f32(scalar)?; count])),
    }
}

struct PerLayerXIelu {
    alpha_p: Vec<f32>,
    alpha_n: Vec<f32>,
    beta: Vec<f32>,
    eps: Vec<f32>,
}

fn resolve_xielu_metadata(
    index: &GgufIndex<'_>,
    prefix: &str,
    count: usize,
) -> Result<Option<PerLayerXIelu>> {
    // Upstream `llama.cpp` (`gguf-py/gguf/constants.py`) writes unprefixed
    // `xielu.{alpha_p,alpha_n,beta,eps}` metadata keys for Apertus. Accept
    // those canonically and fall back to `{prefix}.xielu.*` only when no
    // unprefixed keys are present.
    let read_group = |stem: &str| -> Result<Option<PerLayerXIelu>> {
        let k_ap = format!("{stem}.alpha_p");
        let k_an = format!("{stem}.alpha_n");
        let k_beta = format!("{stem}.beta");
        let k_eps = format!("{stem}.eps");
        let ap = opt_layer_f32_array(index, &k_ap, count)?;
        let an = opt_layer_f32_array(index, &k_an, count)?;
        let beta = opt_layer_f32_array(index, &k_beta, count)?;
        let eps = opt_layer_f32_array(index, &k_eps, count)?;
        match (ap, an, beta, eps) {
            (None, None, None, None) => Ok(None),
            (Some(alpha_p), Some(alpha_n), Some(beta), Some(eps)) => Ok(Some(PerLayerXIelu {
                alpha_p,
                alpha_n,
                beta,
                eps,
            })),
            _ => Err(invalid(
                &format!("{stem}.*"),
                format!(
                    "incomplete xIELU metadata: require all four keys ({k_ap}, {k_an}, {k_beta}, {k_eps})"
                ),
            )),
        }
    };
    if let Some(meta) = read_group("xielu")? {
        return Ok(Some(meta));
    }
    read_group(&format!("{prefix}.xielu"))
}

pub(super) fn resolve_dense_ffn(
    tensors: &BTreeMap<String, TensorBinding>,
    stem: &str,
) -> FeedForwardWeights {
    let alpha_p = format!("{stem}.ffn_act.alpha_p");
    let alpha_n = format!("{stem}.ffn_act.alpha_n");
    if tensors.contains_key(&alpha_p) && tensors.contains_key(&alpha_n) {
        return FeedForwardWeights::XIelu {
            up: projection(tensors, &format!("{stem}.ffn_up")),
            down: projection(tensors, &format!("{stem}.ffn_down")),
            alpha_p: dense::XIeluAlphaSource::Tensor(alpha_p),
            alpha_n: dense::XIeluAlphaSource::Tensor(alpha_n),
            beta: 0.5,
            eps: -1e-6,
        };
    }
    let gate_key = format!("{stem}.ffn_gate.weight");
    let up_key = format!("{stem}.ffn_up.weight");
    let down_key = format!("{stem}.ffn_down.weight");
    if tensors.contains_key(&gate_key) {
        FeedForwardWeights::Gated {
            gate_up: GateUpWeights::Separate {
                gate: projection(tensors, &format!("{stem}.ffn_gate")),
                up: projection(tensors, &format!("{stem}.ffn_up")),
            },
            down: projection(tensors, &format!("{stem}.ffn_down")),
        }
    } else if let (Some(up_t), Some(down_t)) = (tensors.get(&up_key), tensors.get(&down_key))
        && up_t.logical_shape.first().copied()
            == down_t
                .logical_shape
                .get(1)
                .and_then(|&ff| ff.checked_mul(2))
    {
        // Fused gate+up projection (e.g. GLM-4 / ChatGLM where `ffn_up` is `[2*ff, hidden]`).
        FeedForwardWeights::Gated {
            gate_up: GateUpWeights::Concatenated {
                projection: projection(tensors, &format!("{stem}.ffn_up")),
            },
            down: projection(tensors, &format!("{stem}.ffn_down")),
        }
    } else {
        FeedForwardWeights::Plain {
            up: projection(tensors, &format!("{stem}.ffn_up")),
            down: projection(tensors, &format!("{stem}.ffn_down")),
        }
    }
}

/// Property descriptor for dense decoder architectures.
#[derive(Clone, Copy)]
struct ModernDenseProfile {
    prefix: &'static str,
    normalization: NormalizationKind,
    residual: ResidualKind,
    activation: Activation,
    rotary_layout: RotaryLayout,
    default_rope_base: f64,
    scale_embeddings_by_sqrt_hidden: bool,
    /// Every N-th layer `(i+1) % N == 0` is global; others use SWA.
    default_swa_pattern: Option<usize>,
    /// Global layers (when SWA pattern is active) disable RoPE (Cohere2, Exaone4).
    nope_on_global_layers: bool,
    /// Every N-th layer `(i+1) % N == 0` disables RoPE (SmolLM3).
    default_nope_step: Option<usize>,
    /// SWA layers override RoPE base to `freq_base_swa` (default 10000.0) without global scaling.
    separate_swa_rope: bool,
    /// Prefer per-head LayerNorm for Q/K norm when `attn_{q,k}_norm` exists (Chameleon).
    prefer_layer_qk_norm: bool,
    /// Default rotary width ratio (e.g., GLM-4 defaults to half head width when omitted).
    half_head_rotary_default: bool,
    /// Default `attention.max_alibi_bias` when omitted from metadata (BLOOM, Refact).
    default_max_alibi_bias: Option<f64>,
    /// Architecture does not apply RoPE even when ALiBi is omitted (JAIS).
    no_rope: bool,
    /// Use `1 / head_dim` µP attention scaling instead of `1 / sqrt(head_dim)` (JAIS).
    inv_head_dim_attention_scale: bool,
    /// Apply weighted Q/K RMSNorm after RoPE instead of before (MainCoder).
    post_rotary_qk_norm: bool,
    /// Weightless per-head Q RMSNorm + weighted per-head K RMSNorm (`domynedge`).
    weightless_q_weighted_k_rms: bool,
}

fn profile_for(arch: &str) -> Option<ModernDenseProfile> {
    let base = ModernDenseProfile {
        prefix: "",
        normalization: NormalizationKind::Rms,
        residual: ResidualKind::Sequential,
        activation: Activation::Silu,
        rotary_layout: RotaryLayout::SplitHalves,
        default_rope_base: 10_000.0,
        scale_embeddings_by_sqrt_hidden: false,
        default_swa_pattern: None,
        nope_on_global_layers: false,
        default_nope_step: None,
        separate_swa_rope: false,
        prefer_layer_qk_norm: false,
        half_head_rotary_default: false,
        default_max_alibi_bias: None,
        no_rope: false,
        inv_head_dim_attention_scale: false,
        post_rotary_qk_norm: false,
        weightless_q_weighted_k_rms: false,
    };
    Some(match arch {
        "gemma3" => ModernDenseProfile {
            prefix: "gemma3",
            activation: Activation::GeluTanh,
            default_rope_base: 1_000_000.0,
            scale_embeddings_by_sqrt_hidden: true,
            default_swa_pattern: Some(6),
            separate_swa_rope: true,
            ..base
        },
        "cohere2" => ModernDenseProfile {
            prefix: "cohere2",
            normalization: NormalizationKind::Layer,
            residual: ResidualKind::ParallelSharedNorm,
            default_swa_pattern: Some(4),
            nope_on_global_layers: true,
            ..base
        },
        "mistral3" => ModernDenseProfile {
            prefix: "mistral3",
            default_rope_base: 1_000_000.0,
            separate_swa_rope: true,
            ..base
        },
        "smollm3" => ModernDenseProfile {
            prefix: "smollm3",
            default_rope_base: 2_000_000.0,
            default_nope_step: Some(4),
            ..base
        },
        "exaone4" => ModernDenseProfile {
            prefix: "exaone4",
            default_rope_base: 1_000_000.0,
            nope_on_global_layers: true,
            ..base
        },
        "olmo3" => ModernDenseProfile {
            prefix: "olmo3",
            default_rope_base: 500_000.0,
            default_swa_pattern: Some(4),
            ..base
        },
        "glm4" => ModernDenseProfile {
            prefix: "glm4",
            rotary_layout: RotaryLayout::AdjacentPairs,
            half_head_rotary_default: true,
            ..base
        },
        "chatglm" => ModernDenseProfile {
            prefix: "chatglm",
            rotary_layout: RotaryLayout::AdjacentPairs,
            half_head_rotary_default: true,
            ..base
        },
        "baichuan" => ModernDenseProfile {
            prefix: "baichuan",
            ..base
        },
        "nemotron" => ModernDenseProfile {
            prefix: "nemotron",
            normalization: NormalizationKind::Layer,
            activation: Activation::ReluSquared,
            ..base
        },
        "seed_oss" => ModernDenseProfile {
            prefix: "seed_oss",
            default_rope_base: 10_000_000.0,
            ..base
        },
        "hunyuan-dense" => ModernDenseProfile {
            prefix: "hunyuan-dense",
            ..base
        },
        "ernie4_5" => ModernDenseProfile {
            prefix: "ernie4_5",
            rotary_layout: RotaryLayout::AdjacentPairs,
            ..base
        },
        "chameleon" => ModernDenseProfile {
            prefix: "chameleon",
            prefer_layer_qk_norm: true,
            ..base
        },
        "solar" => ModernDenseProfile {
            prefix: "solar",
            ..base
        },
        "apertus" => ModernDenseProfile {
            prefix: "apertus",
            default_rope_base: 12_000_000.0,
            ..base
        },
        "falcon" => ModernDenseProfile {
            prefix: "falcon",
            normalization: NormalizationKind::Layer,
            activation: Activation::GeluErf,
            rotary_layout: RotaryLayout::AdjacentPairs,
            ..base
        },
        "deepseek" => ModernDenseProfile {
            prefix: "deepseek",
            ..base
        },
        "bloom" => ModernDenseProfile {
            prefix: "bloom",
            normalization: NormalizationKind::Layer,
            activation: Activation::GeluTanh,
            default_max_alibi_bias: Some(8.0),
            no_rope: true,
            ..base
        },
        "codeshell" => ModernDenseProfile {
            prefix: "codeshell",
            normalization: NormalizationKind::Layer,
            activation: Activation::GeluTanh,
            rotary_layout: RotaryLayout::SplitHalves,
            ..base
        },
        "refact" => ModernDenseProfile {
            prefix: "refact",
            default_max_alibi_bias: Some(8.0),
            no_rope: true,
            ..base
        },
        "xverse" => ModernDenseProfile {
            prefix: "xverse",
            rotary_layout: RotaryLayout::AdjacentPairs,
            ..base
        },
        "jais" => ModernDenseProfile {
            prefix: "jais",
            normalization: NormalizationKind::Layer,
            no_rope: true,
            inv_head_dim_attention_scale: true,
            ..base
        },
        "plamo" => ModernDenseProfile {
            prefix: "plamo",
            residual: ResidualKind::ParallelSharedNorm,
            rotary_layout: RotaryLayout::SplitHalves,
            ..base
        },
        "plamo3" => ModernDenseProfile {
            prefix: "plamo3",
            rotary_layout: RotaryLayout::SplitHalves,
            separate_swa_rope: true,
            ..base
        },
        "bitnet" => ModernDenseProfile {
            prefix: "bitnet",
            rotary_layout: RotaryLayout::SplitHalves,
            ..base
        },
        "openelm" => ModernDenseProfile {
            prefix: "openelm",
            rotary_layout: RotaryLayout::SplitHalves,
            ..base
        },
        "pangu-embedded" => ModernDenseProfile {
            prefix: "pangu-embedded",
            rotary_layout: RotaryLayout::SplitHalves,
            ..base
        },
        "maincoder" => ModernDenseProfile {
            prefix: "maincoder",
            rotary_layout: RotaryLayout::AdjacentPairs,
            post_rotary_qk_norm: true,
            ..base
        },
        "nanbeige" => ModernDenseProfile {
            prefix: "nanbeige",
            rotary_layout: RotaryLayout::AdjacentPairs,
            ..base
        },
        "hunyuan_vl" => ModernDenseProfile {
            prefix: "hunyuan_vl",
            rotary_layout: RotaryLayout::SplitHalves,
            ..base
        },
        "qwen2vl" => ModernDenseProfile {
            prefix: "qwen2vl",
            rotary_layout: RotaryLayout::SplitHalves,
            ..base
        },
        "qwen3vl" => ModernDenseProfile {
            prefix: "qwen3vl",
            rotary_layout: RotaryLayout::SplitHalves,
            ..base
        },
        "paddleocr" => ModernDenseProfile {
            prefix: "paddleocr",
            rotary_layout: RotaryLayout::SplitHalves,
            ..base
        },
        "moshi" => ModernDenseProfile {
            prefix: "moshi",
            rotary_layout: RotaryLayout::AdjacentPairs,
            ..base
        },
        "cogvlm" => ModernDenseProfile {
            prefix: "cogvlm",
            rotary_layout: RotaryLayout::SplitHalves,
            ..base
        },
        "spark2_5" => ModernDenseProfile {
            prefix: "spark2_5",
            activation: Activation::GeluErf,
            rotary_layout: RotaryLayout::SplitHalves,
            separate_swa_rope: true,
            ..base
        },
        "domynedge" => ModernDenseProfile {
            prefix: "domynedge",
            rotary_layout: RotaryLayout::SplitHalves,
            weightless_q_weighted_k_rms: true,
            ..base
        },
        "gptj" => ModernDenseProfile {
            prefix: "gptj",
            normalization: NormalizationKind::Layer,
            residual: ResidualKind::ParallelSharedNorm,
            activation: Activation::GeluTanh,
            rotary_layout: RotaryLayout::AdjacentPairs,
            ..base
        },
        "sensenova_u1" => ModernDenseProfile {
            prefix: "sensenova_u1",
            rotary_layout: RotaryLayout::SplitHalves,
            default_rope_base: 1_000_000.0,
            ..base
        },
        "vllm-decision2" => ModernDenseProfile {
            prefix: "vllm-decision2",
            rotary_layout: RotaryLayout::SplitHalves,
            default_rope_base: 1_000_000.0,
            ..base
        },
        "graniteswitch" => ModernDenseProfile {
            prefix: "graniteswitch",
            rotary_layout: RotaryLayout::AdjacentPairs,
            default_rope_base: 10_000.0,
            ..base
        },
        "gemma4-assistant" => ModernDenseProfile {
            prefix: "gemma4-assistant",
            activation: Activation::GeluTanh,
            rotary_layout: RotaryLayout::SplitHalves,
            default_rope_base: 1_000_000.0,
            scale_embeddings_by_sqrt_hidden: true,
            default_swa_pattern: Some(6),
            separate_swa_rope: true,
            ..base
        },
        "muse-glimmer" => ModernDenseProfile {
            prefix: "muse-glimmer",
            rotary_layout: RotaryLayout::AdjacentPairs,
            default_rope_base: 1_000_000.0,
            default_swa_pattern: Some(4),
            nope_on_global_layers: true,
            separate_swa_rope: true,
            ..base
        },
        "hrm_text" => ModernDenseProfile {
            prefix: "hrm_text",
            rotary_layout: RotaryLayout::SplitHalves,
            ..base
        },
        "limite" => ModernDenseProfile {
            prefix: "limite",
            rotary_layout: RotaryLayout::AdjacentPairs,
            separate_swa_rope: true,
            ..base
        },
        "ricursive" => ModernDenseProfile {
            prefix: "ricursive",
            rotary_layout: RotaryLayout::SplitHalves,
            default_swa_pattern: Some(4),
            nope_on_global_layers: true,
            separate_swa_rope: true,
            ..base
        },
        "inkling2_loop" => ModernDenseProfile {
            prefix: "inkling2_loop",
            no_rope: true,
            ..base
        },
        "talkie" => ModernDenseProfile {
            prefix: "talkie",
            rotary_layout: RotaryLayout::SplitHalves,
            default_rope_base: 1_000_000.0,
            ..base
        },
        "qwen3tts" => ModernDenseProfile {
            prefix: "qwen3tts",
            rotary_layout: RotaryLayout::SplitHalves,
            default_rope_base: 1_000_000.0,
            ..base
        },
        "pockettts" => ModernDenseProfile {
            prefix: "pockettts",
            normalization: NormalizationKind::Layer,
            activation: Activation::GeluTanh,
            rotary_layout: RotaryLayout::AdjacentPairs,
            ..base
        },
        _ => return None,
    })
}

pub(super) fn supports(arch: &str) -> bool {
    profile_for(arch).is_some()
}

pub(super) fn mrope_sections(index: &GgufIndex<'_>) -> Result<[usize; 3]> {
    // This frontend declares contiguous split-half MRoPE bands. Other
    // architectures may use different layouts for similarly named metadata.
    let Some(M::String("qwen2vl")) = index.metadata.get("general.architecture") else {
        return Err(invalid(
            "general.architecture",
            "the explicit multi-axis decoder requires the contiguous split-half Qwen2-VL rotary dialect",
        ));
    };
    let key = "qwen2vl.rope.dimension_sections";
    let Some(M::Array(array)) = index.metadata.get(key) else {
        return Err(invalid(
            key,
            "declare the three temporal/height/width frequency-pair counts",
        ));
    };
    if !matches!(array.len(), 3 | 4) {
        return Err(invalid(
            key,
            "expected three axis sections and an optional zero fourth section",
        ));
    }
    let mut sections = [0; 3];
    for (axis, value) in array.iter().enumerate() {
        let pairs = integer(value?, key)?;
        if let Some(section) = sections.get_mut(axis) {
            *section = pairs;
        } else if pairs != 0 {
            return Err(invalid(
                key,
                format!("the unused fourth section must be zero, got {pairs}"),
            ));
        }
    }
    Ok(sections)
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
    let num_loops = if arch == "nanbeige" {
        let loops = opt_usize(index, &key("num_loops"))?.unwrap_or(1);
        if loops == 0
            || count
                .checked_mul(loops)
                .is_none_or(|n| n > options.max_layers)
        {
            return Err(invalid(
                &key("num_loops"),
                format!(
                    "num_loops={loops} with block_count={count} must be positive and within max_layers={}",
                    options.max_layers
                ),
            ));
        }
        loops
    } else {
        1
    };
    let skip_loop_final_norm = if arch == "nanbeige" {
        opt_bool(index, &key("skip_loop_final_norm"))?.unwrap_or(false)
    } else {
        true
    };
    let hidden = scalar(index, &key("embedding_length"))?;
    let context = scalar(index, &key("context_length"))?;
    let epsilon = norm_epsilon(index, p, profile.normalization)?;
    let tensors = bindings(index);
    let mut rope = parse_rope(index, p, context, &tensors, profile.default_rope_base)?;
    // Upstream `hunyuan-vl.cpp`: XD-RoPE / NTK-aware base adjustment:
    //   base = rope_theta * alpha^(head_dim / (head_dim - 2))
    if arch == "hunyuan_vl"
        && let Some(alpha) = opt_f64(index, &key("rope.scaling.alpha"))?
        && alpha > 0.0
    {
        let qh0 = layer_integer(index, &key("attention.head_count"), 0, count, None)?;
        let declared_k0 = optional_layer_integer(index, &key("attention.key_length"), 0, count)?;
        let dim = infer_head_width(&tensors, "blk.0", hidden, qh0, declared_k0);
        if dim > 2 {
            rope.base *= alpha.powf((dim as f64) / ((dim - 2) as f64));
        }
    }

    let raw_swa = opt_usize(index, &key("attention.sliding_window"))?;
    let (swa_window, default_swa_pattern) = if arch == "exaone4" && count == 64 {
        // `llama.cpp` EXAONE 4 32B (64 layers): 3 sliding layers + 1 global NoPE layer,
        // defaulting to window=4096 when `attention.sliding_window` is absent.
        (raw_swa.or(Some(4096)).filter(|&w| w > 0), Some(4))
    } else if arch == "plamo3" && raw_swa.is_some_and(|w| w > 0) {
        // `llama.cpp` PLaMo 3 (`plamo3.cpp:9`): `load_swa_pattern(ml, 8)` when SWA is enabled.
        (raw_swa.filter(|&w| w > 0), Some(8))
    } else {
        (raw_swa.filter(|&w| w > 0), profile.default_swa_pattern)
    };
    let has_swa_schedule = swa_window.is_some()
        || default_swa_pattern.is_some()
        || index
            .metadata
            .contains_key(key("attention.sliding_window_pattern").as_str());
    let swa_flags = if has_swa_schedule {
        resolve_swa_layer_flags(index, p, count, false, default_swa_pattern, None)?
    } else {
        vec![false; count]
    };
    let rope_base_swa = opt_f64(index, &key("rope.freq_base_swa"))?.unwrap_or_else(|| {
        if arch == "exaone4" || arch == "plamo3" || arch == "spark2_5" {
            rope.base
        } else {
            10_000.0
        }
    });
    let nope_step = opt_usize(index, &key("rope.no_rope_layer_step"))?
        .or(opt_usize(index, &key("attention.no_rope_layer_step"))?)
        .filter(|&n| n > 0)
        .or(profile.default_nope_step);

    // Optional explicit per-layer NoPE / rope_pattern arrays (e.g. EXAONE4 / SmolLM3 / Gemma3 / DomynEdge) and xIELU metadata (Apertus).
    let nope_layers_key = key("rope.no_rope_layers");
    let rope_pattern_key = key("attention.rope_pattern");
    let rope_pattern_flags = if matches!(
        index.metadata.get(rope_pattern_key.as_str()),
        Some(M::Array(_))
    ) {
        Some(parse_bool_flag_array(index, &rope_pattern_key, count)?)
    } else {
        None
    };
    let key_length_swa = opt_usize(index, &key("attention.key_length_swa"))?.filter(|&w| w > 0);
    let value_length_swa = opt_usize(index, &key("attention.value_length_swa"))?.filter(|&w| w > 0);
    let rope_dim_swa = opt_usize(index, &key("rope.dimension_count_swa"))?.filter(|&w| w > 0);
    let xielu_meta = resolve_xielu_metadata(index, p, count)?;
    let alibi_bias_max = opt_f64(index, &key("attention.max_alibi_bias"))?
        .or(profile.default_max_alibi_bias)
        .filter(|&v| v > 0.0);

    let embedding_gain = if let Some(s) = opt_f64(index, &key("embedding_scale"))? {
        s as f32
    } else if profile.scale_embeddings_by_sqrt_hidden {
        (hidden as f32).sqrt()
    } else {
        1.0
    };
    let residual_gain = opt_f64(index, &key("residual_scale"))?
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let logits_gain = opt_f64(index, &key("logit_scale"))?
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let attention_scale = if let Some(s) = opt_f64(index, &key("attention.scale"))?
        && s > 0.0
    {
        Some(s as f32)
    } else if let Some(q) = opt_f64(index, &key("attention.query_pre_attn_scalar"))?
        && q > 0.0
    {
        Some(1.0 / (q as f32).sqrt())
    } else if profile.inv_head_dim_attention_scale {
        let qh0 = layer_integer(index, &key("attention.head_count"), 0, count, None)?;
        let declared_k0 = optional_layer_integer(index, &key("attention.key_length"), 0, count)?;
        let head_dim = infer_head_width(&tensors, "blk.0", hidden, qh0, declared_k0);
        if head_dim == 0 {
            return Err(invalid(
                &key("attention.head_count"),
                "head_dim must be positive for 1/head_dim attention scaling",
            ));
        }
        Some(1.0 / (head_dim as f32))
    } else if arch == "gemma3" && count == 62 {
        // `llama.cpp` Gemma 3 27B (62 layers): `1 / sqrt(n_embd / n_head(0))`.
        let qh0 = layer_integer(index, &key("attention.head_count"), 0, count, None)?;
        if qh0 == 0 || hidden < qh0 {
            return Err(invalid(
                &key("attention.head_count"),
                format!(
                    "Gemma 3 27B requires 0 < attention.head_count <= embedding_length ({hidden}), got {qh0}"
                ),
            ));
        }
        Some(1.0 / ((hidden / qh0) as f32).sqrt())
    } else {
        None
    };
    let attention_softcap = opt_f64(index, &key("attn_logit_softcapping"))?
        .filter(|&v| v > 0.0)
        .map(|v| v as f32);
    let final_softcap = opt_f64(index, &key("final_logit_softcapping"))?
        .filter(|&v| v > 0.0)
        .map(|v| v as f32);
    let temp_tuning = opt_f64(index, &key("attention.temperature_scale"))?
        .filter(|&s| s > 0.0)
        .map(|s| dense::AttentionTempTuning {
            scale: s as f32,
            floor_scale: opt_f64(index, &key("attention.floor_scale"))
                .ok()
                .flatten()
                .unwrap_or(8192.0) as f32,
        });

    let mut layers = Vec::with_capacity(count);
    let mut extensions = Vec::with_capacity(count);
    let mut any_rotary = false;

    for i in 0..count {
        let stem = format!("blk.{i}");
        let qh = layer_integer(index, &key("attention.head_count"), i, count, None)?;
        let kh = layer_integer(index, &key("attention.head_count_kv"), i, count, Some(qh))?;
        if qh == 0 || kh == 0 {
            return Err(invalid(
                &key("attention.head_count"),
                format!(
                    "layer {i} requires positive attention head counts, got head_count={qh}, head_count_kv={kh}"
                ),
            ));
        }
        let is_swa_layer = swa_flags[i];
        let declared_k = if is_swa_layer && key_length_swa.is_some() {
            key_length_swa
        } else {
            optional_layer_integer(index, &key("attention.key_length"), i, count)?
        };
        let declared_v = if is_swa_layer && value_length_swa.is_some() {
            value_length_swa
        } else {
            optional_layer_integer(index, &key("attention.value_length"), i, count)?
        };
        let k_width = infer_head_width(&tensors, &stem, hidden, qh, declared_k);
        let v_width = declared_v.unwrap_or(k_width);
        if alibi_bias_max.is_some() {
            let expected_q_rows = qh.checked_mul(k_width);
            let expected_qkv_rows = expected_q_rows
                .and_then(|q_rows| {
                    kh.checked_mul(k_width)
                        .and_then(|k_rows| q_rows.checked_add(k_rows))
                })
                .and_then(|qk_rows| {
                    kh.checked_mul(v_width)
                        .and_then(|v_rows| qk_rows.checked_add(v_rows))
                });
            if let Some(q_binding) = tensors.get(&format!("{stem}.attn_q.weight")) {
                let q_rows = q_binding.logical_shape.first().copied().unwrap_or(0);
                if q_rows == 0 || expected_q_rows != Some(q_rows) {
                    return Err(invalid(
                        &key("attention.head_count"),
                        format!(
                            "layer {i} ALiBi head_count={qh} (k_width={k_width}) does not match attn_q.weight output width {q_rows}"
                        ),
                    ));
                }
            } else if let Some(qkv_binding) = tensors.get(&format!("{stem}.attn_qkv.weight")) {
                let qkv_rows = qkv_binding.logical_shape.first().copied().unwrap_or(0);
                if qkv_rows == 0 || expected_qkv_rows != Some(qkv_rows) {
                    return Err(invalid(
                        &key("attention.head_count"),
                        format!(
                            "layer {i} ALiBi head_count={qh}, head_count_kv={kh} (k_width={k_width}, v_width={v_width}) does not match attn_qkv.weight output width {qkv_rows}"
                        ),
                    ));
                }
            } else {
                return Err(invalid(
                    &key("attention.head_count"),
                    format!(
                        "layer {i} ALiBi requires {stem}.attn_q.weight or {stem}.attn_qkv.weight to validate head_count={qh}"
                    ),
                ));
            }
        }

        // Determine per-layer sliding window.
        let layer_window = if is_swa_layer { swa_window } else { None };

        // Determine per-layer rotary policy (Default, NoPE, or SWA-custom RoPE).
        let explicit_nope = if index.metadata.contains_key(nope_layers_key.as_str()) {
            layer_integer(index, &nope_layers_key, i, count, Some(0))? != 0
        } else if let Some(ref flags) = rope_pattern_flags {
            !flags[i]
        } else {
            false
        };
        let is_nope = explicit_nope
            || profile.no_rope
            || alibi_bias_max.is_some()
            || (profile.nope_on_global_layers && has_swa_schedule && !is_swa_layer)
            || nope_step.is_some_and(|step| (i + 1).is_multiple_of(step));

        let layer_rotary = if is_nope {
            LayerRotary::None
        } else if is_swa_layer && profile.separate_swa_rope {
            LayerRotary::Custom {
                base: rope_base_swa,
                scale: if arch == "spark2_5" { rope.scale } else { 1.0 },
                use_model_factors: false,
            }
        } else {
            LayerRotary::Default
        };

        let declared_rotary = if is_swa_layer && rope_dim_swa.is_some() {
            rope_dim_swa
        } else {
            optional_layer_integer(index, &key("rope.dimension_count"), i, count)?
        };
        let rotary_width = if is_nope {
            None
        } else {
            any_rotary = true;
            if let Some(w) = declared_rotary
                && w > 0
            {
                Some(w)
            } else if profile.half_head_rotary_default && k_width >= 4 {
                Some(k_width / 2)
            } else {
                Some(k_width)
            }
        };

        let mask = if let Some(max_bias) = alibi_bias_max {
            let slopes = alibi_slopes(qh, max_bias as f32);
            CausalMaskPolicy::PositionOrder {
                slopes: Some(slopes),
                window: layer_window,
            }
        } else {
            CausalMaskPolicy::AppendOrder {
                window: layer_window,
            }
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
        if arch == "plamo3" && (attn_post_norm.is_none() || ffn_post_norm.is_none()) {
            return Err(invalid(
                &stem,
                "PLaMo 3 requires blk.{i}.post_attention_norm and blk.{i}.post_ffw_norm tensors",
            ));
        }

        let residual = if (profile.residual == ResidualKind::ParallelSharedNorm
            || profile.prefix == "falcon")
            && ffn_norm.is_none()
        {
            ResidualKind::ParallelSharedNorm
        } else {
            ResidualKind::Sequential
        };

        let qkv = resolve_qkv(&tensors, &stem, qh, kh, k_width, v_width)?;
        let weightless_q_weighted_k_rms = (profile.weightless_q_weighted_k_rms
            && tensors.contains_key(&format!("{stem}.attn_k_norm.weight"))
            && !tensors.contains_key(&format!("{stem}.attn_q_norm.weight")))
        .then(|| (format!("{stem}.attn_k_norm.weight"), epsilon));
        let detected_qk_norm = detect_qk_norm(
            &tensors,
            &stem,
            qh,
            kh,
            k_width,
            epsilon,
            profile.prefer_layer_qk_norm,
        );
        let (qk_norm, post_rotary_qk_norm) = if profile.post_rotary_qk_norm {
            (
                QueryKeyNorm::None,
                (!matches!(detected_qk_norm, QueryKeyNorm::None)).then_some(detected_qk_norm),
            )
        } else {
            (detected_qk_norm, None)
        };
        let attn_sub_norm = opt_norm_slot(
            &tensors,
            &format!("{stem}.attn_sub_norm"),
            profile.normalization,
        );
        let ffn = if let Some(xielu) = &xielu_meta {
            FeedForwardWeights::XIelu {
                up: projection(&tensors, &format!("{stem}.ffn_up")),
                down: projection(&tensors, &format!("{stem}.ffn_down")),
                alpha_p: dense::XIeluAlphaSource::Scalar(xielu.alpha_p[i]),
                alpha_n: dense::XIeluAlphaSource::Scalar(xielu.alpha_n[i]),
                beta: xielu.beta[i],
                eps: xielu.eps[i],
            }
        } else {
            let resolved = resolve_dense_ffn(&tensors, &stem);
            if arch == "apertus" && !matches!(resolved, FeedForwardWeights::XIelu { .. }) {
                return Err(invalid(
                    &format!("{p}.xielu.*"),
                    "Apertus requires xIELU parameters (apertus.xielu.{alpha_p,alpha_n,beta,eps} metadata or ffn_act.alpha_{p,n} tensors)",
                ));
            }
            let ffn_sub_norm_key = format!("{stem}.ffn_sub_norm.weight");
            if tensors.contains_key(&ffn_sub_norm_key)
                && let FeedForwardWeights::Gated { gate_up, down } = resolved
            {
                FeedForwardWeights::GatedSubNorm {
                    gate_up,
                    sub_norm: ffn_sub_norm_key,
                    sub_norm_epsilon: epsilon,
                    down,
                }
            } else {
                resolved
            }
        };
        let sinks = tensors
            .contains_key(&format!("{stem}.attn_sinks.weight"))
            .then(|| format!("{stem}.attn_sinks.weight"));
        let attn_gate = tensors
            .contains_key(&format!("{stem}.attn_gate.weight"))
            .then(|| projection(&tensors, &format!("{stem}.attn_gate")));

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
                declared_width: optional_layer_integer(
                    index,
                    &key("feed_forward_length"),
                    i,
                    count,
                )?,
            },
        });
        extensions.push(LayerAttentionExtensions {
            rotary: layer_rotary,
            temp_tuning: if is_nope { temp_tuning } else { None },
            post_rotary_qk_norm_epsilon: None,
            post_rotary_qk_norm,
            weightless_q_weighted_k_rms,
            attention_sub_norm: attn_sub_norm,
            attention_value_scale: None,
            loop_post_norm: None,
            router_from_block_input: false,
            sinks,
            attn_gate,
        });
    }

    let embedding_norm = opt_norm_slot(&tensors, "token_embd_norm", profile.normalization);
    let output_norm =
        opt_norm_slot(&tensors, "output_norm", profile.normalization).ok_or_else(|| {
            invalid(
                "output_norm.weight",
                "required final norm tensor is missing",
            )
        })?;

    // Nanbeige4.2 (`nanbeige.cpp:67-73,156-163`): repeat physical layers `num_loops`
    // times sharing physical weights with distinct KV slots, optionally applying
    // `output_norm` between passes.
    if num_loops > 1 {
        let base_layers = layers.clone();
        let base_exts = extensions.clone();
        layers.reserve(count * (num_loops - 1));
        extensions.reserve(count * (num_loops - 1));
        for loop_idx in 0..num_loops {
            if loop_idx > 0 {
                layers.extend(base_layers.iter().cloned());
                extensions.extend(base_exts.iter().cloned());
            }
            if !skip_loop_final_norm && loop_idx + 1 < num_loops {
                let boundary = (loop_idx + 1) * count - 1;
                extensions[boundary].loop_post_norm = Some(output_norm.clone());
            }
        }
    }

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
    dense::resolve_with_model_extensions(
        def,
        options.max_layers,
        options.max_tensors,
        BTreeMap::new(),
        ext_map,
        DenseModelExtensions { embedding_norm },
    )
}

fn alibi_slopes(heads: usize, max_bias: f32) -> Vec<f32> {
    if heads == 0 {
        return Vec::new();
    }
    let closest_pow2 = 1usize << (usize::BITS - 1 - heads.leading_zeros());
    let base = 2.0f32.powf(-max_bias / closest_pow2 as f32);
    let mut slopes = Vec::with_capacity(heads);
    for h in 0..closest_pow2.min(heads) {
        slopes.push(base.powi((h + 1) as i32));
    }
    if heads > closest_pow2 {
        let extra_base = 2.0f32.powf(-max_bias / (2 * closest_pow2) as f32);
        for h in 0..(heads - closest_pow2) {
            slopes.push(extra_base.powi((2 * h + 1) as i32));
        }
    }
    slopes
}
