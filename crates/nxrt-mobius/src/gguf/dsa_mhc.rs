//! GGUF frontends for DeepSeek Sparse Attention (DSA), Manifold-Constrained
//! Hyper-Connections (mHC), and Kimi Delta Attention (KDA) experimental models:
//! - DSA MLA + MoE: `deepseek32`, `glm-dsa`, `mistral-large4`, `dots3note`
//! - KDA + MLA/DSA + MoE: `kimi-linear`, `kimi-k3`, `kimi-k31`, `bailingmoe3`
//! - mHC (+ DSA / MLA / GQA / KDA / Mamba-2 + MoE): `deepseek4`, `deepseek41`,
//!   `glm5-next`, `hy_v4`, `hy_v4_flash`, `xing4_0`, `raon1`, `metis16`, `clef2`.
use super::BuildOptions;
use super::dense::{bindings, layer_integer, optional_layer_integer, scalar};
use super::modern_dense::{
    infer_head_width, invalid, norm_epsilon, opt_bool, opt_f64, opt_usize, parse_rope,
    resolve_output_head, validate_common_header,
};
use super::modern_moe::resolve_router_score;
use crate::Result;
use crate::component::{LinearWeights, TensorBinding};
use crate::models::dense::{NormalizationKind, RotaryLayout};
use crate::models::dsa_mhc::{
    DsaGqaSpec, DsaIndexerSpec, DsaLayerDefinition, DsaLayerFfn, DsaLayerMixer, DsaMamba2Spec,
    DsaMhcDecoder, DsaMhcDefinition, DsaMlaSpec, DsaMoeSpec, GqaKvSource, GqaOutputProj,
    HcHeadSpec, HcSublayerSpec, KdaSpec, MlaKvBSpec, MlaQSpec,
};
use crate::nn::{Activation, Mamba2MixerConfig, RouterScore};
use onnx_runtime_loader::GgufIndex;
use std::collections::BTreeMap;

pub(crate) fn supports(arch: &str) -> bool {
    matches!(
        arch,
        "deepseek32"
            | "glm-dsa"
            | "mistral-large4"
            | "dots3note"
            | "kimi-linear"
            | "kimi-k3"
            | "kimi-k31"
            | "bailingmoe3"
            | "deepseek4"
            | "deepseek41"
            | "glm5-next"
            | "hy_v4"
            | "hy_v4_flash"
            | "xing4_0"
            | "raon1"
            | "metis16"
            | "clef2"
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
            "missing required DSA/mHC projection weight tensor",
        )
    })
}

fn req_hc(
    tensors: &BTreeMap<String, TensorBinding>,
    prefix: &str,
    epsilon: f32,
    sinkhorn_iters: usize,
) -> Result<HcSublayerSpec> {
    let fn_proj = req_linear(tensors, &format!("{prefix}_fn"))?;
    let base = format!("{prefix}_base.weight");
    let scale = format!("{prefix}_scale.weight");
    if !tensors.contains_key(&base) {
        return Err(invalid(&base, "mHC sublayer missing base bias tensor"));
    }
    if !tensors.contains_key(&scale) {
        return Err(invalid(&scale, "mHC sublayer missing scale tensor"));
    }
    Ok(HcSublayerSpec {
        fn_proj,
        base,
        scale,
        epsilon,
        sinkhorn_iters,
    })
}

fn opt_hc_head(
    tensors: &BTreeMap<String, TensorBinding>,
    prefix: &str,
    epsilon: f32,
) -> Result<Option<HcHeadSpec>> {
    let fn_w = format!("{prefix}_fn.weight");
    let base = format!("{prefix}_base.weight");
    let scale = format!("{prefix}_scale.weight");
    let present = [
        tensors.contains_key(&fn_w),
        tensors.contains_key(&base),
        tensors.contains_key(&scale),
    ];
    if present.iter().all(|&p| !p) {
        return Ok(None);
    }
    if !present.iter().all(|&p| p) {
        return Err(invalid(
            prefix,
            "incomplete output hyper-connection head tensors (need fn, base, and scale)",
        ));
    }
    Ok(Some(HcHeadSpec {
        fn_proj: req_linear(tensors, &format!("{prefix}_fn"))?,
        base,
        scale,
        epsilon,
    }))
}

#[allow(clippy::too_many_arguments)]
fn resolve_indexer(
    index: &GgufIndex<'_>,
    p: &str,
    tensors: &BTreeMap<String, TensorBinding>,
    stem: &str,
    rope_base: f64,
    rope_scale: f32,
    rope_yarn: Option<(usize, f32, f32, f32)>,
    rope_dim_default: usize,
    epsilon: f32,
) -> Result<Option<DsaIndexerSpec>> {
    let q_b = opt_linear(tensors, &format!("{stem}.indexer.attn_q_b"));
    let q_p = opt_linear(tensors, &format!("{stem}.indexer.q_proj"));
    let (q_proj, q_from_q_a) = match (q_b, q_p) {
        (Some(w), _) => (w, true),
        (None, Some(w)) => (w, false),
        (None, None) => return Ok(None),
    };
    let k_proj = opt_linear(tensors, &format!("{stem}.indexer.attn_k"))
        .or_else(|| opt_linear(tensors, &format!("{stem}.indexer.k_proj")))
        .ok_or_else(|| {
            invalid(
                &format!("{stem}.indexer.attn_k.weight"),
                "DSA indexer missing key projection",
            )
        })?;
    let proj = req_linear(tensors, &format!("{stem}.indexer.proj"))?;
    let key = |s: &str| format!("{p}.{s}");
    let heads = opt_usize(index, &key("attention.indexer.head_count"))?
        .unwrap_or_else(|| tensors[&proj.weight].logical_shape[0]);
    let head_width = opt_usize(index, &key("attention.indexer.key_length"))?
        .unwrap_or_else(|| tensors[&k_proj.weight].logical_shape[0]);
    let top_k = opt_usize(index, &key("attention.indexer.top_k"))?.unwrap_or(2048);
    let k_norm_weight = format!("{stem}.indexer.k_norm.weight");
    if !tensors.contains_key(&k_norm_weight) {
        return Err(invalid(&k_norm_weight, "DSA indexer missing k_norm.weight"));
    }
    let k_norm_bias_key = format!("{stem}.indexer.k_norm.bias");
    let k_norm_bias = tensors
        .contains_key(&k_norm_bias_key)
        .then_some(k_norm_bias_key);
    let k_norm_is_rms = k_norm_bias.is_none();
    let idx_eps = opt_f64(index, &key("attention.layer_norm_epsilon"))?
        .map(|v| v as f32)
        .unwrap_or(epsilon);
    Ok(Some(DsaIndexerSpec {
        heads,
        head_width,
        top_k,
        rope_width: rope_dim_default.min(head_width),
        rope_base,
        rope_scale,
        yarn: rope_yarn,
        q_proj,
        q_from_q_a,
        k_proj,
        k_norm_weight,
        k_norm_bias,
        k_norm_is_rms,
        proj,
        epsilon: idx_eps,
    }))
}

pub(crate) fn resolve(
    index: &GgufIndex<'_>,
    arch: &str,
    options: BuildOptions,
) -> Result<DsaMhcDecoder> {
    let p = arch;
    let key = |s: &str| format!("{p}.{s}");
    let count = validate_common_header(index, p, options)?;
    let hidden = scalar(index, &key("embedding_length"))?;
    let context = opt_usize(index, &key("context_length"))?.unwrap_or(4096);
    let epsilon = norm_epsilon(index, p, NormalizationKind::Rms)?;
    let tensors = bindings(index);
    let rope = parse_rope(index, p, context, &tensors, 10_000.0)?;

    let emb = tensors
        .get("token_embd.weight")
        .ok_or_else(|| invalid("token_embd.weight", "missing token embedding weight"))?;
    let input_vocab = emb.logical_shape[0];
    let output = resolve_output_head(&tensors);
    let output_vocab = tensors[&output.weight].logical_shape[0];
    if !tensors.contains_key("output_norm.weight") {
        return Err(invalid("output_norm.weight", "missing output_norm.weight"));
    }

    let hc_lanes = opt_usize(index, &key("hyper_connection.count"))?
        .or(opt_usize(index, &key("hyper_connection_count"))?)
        .filter(|&n| n > 1)
        .unwrap_or(1);
    let hc_eps = opt_f64(index, &key("hyper_connection.epsilon"))?
        .or(opt_f64(index, &key("hyper_connection_epsilon"))?)
        .map(|v| v as f32)
        .unwrap_or(1e-6);
    let hc_iters = opt_usize(index, &key("hyper_connection.sinkhorn_iterations"))?
        .or(opt_usize(
            index,
            &key("hyper_connection_sinkhorn_iterations"),
        )?)
        .unwrap_or(20);
    let hc_head = if hc_lanes > 1 {
        opt_hc_head(&tensors, "output_hc", hc_eps)?
    } else {
        None
    };

    let kv_lora_rank_global = opt_usize(index, &key("attention.kv_lora_rank"))?;
    let rope_dim_global = opt_usize(index, &key("rope.dimension_count"))?;
    let mla_k_global = opt_usize(index, &key("attention.key_length_mla"))?
        .or(opt_usize(index, &key("attention.key_length"))?);
    let mla_v_global = opt_usize(index, &key("attention.value_length_mla"))?
        .or(opt_usize(index, &key("attention.value_length"))?);
    let no_rope_arch = matches!(
        arch,
        "kimi-linear" | "kimi-k3" | "kimi-k31" | "glm5-next" | "raon1" | "metis16"
    );
    let rotary_layout = match arch {
        "bailingmoe3" | "clef2" => RotaryLayout::SplitHalves,
        _ => RotaryLayout::AdjacentPairs,
    };

    let n_expert = opt_usize(index, &key("expert_count"))?.unwrap_or(0);
    let n_expert_used = opt_usize(index, &key("expert_used_count"))?.unwrap_or(0);
    let default_moe_norm = opt_bool(index, &key("expert_weights_norm"))?.unwrap_or(true);
    let moe_scale = opt_f64(index, &key("expert_weights_scale"))?
        .filter(|&v| v > 0.0)
        .unwrap_or(1.0) as f32;

    let mut layers = Vec::with_capacity(count);
    for i in 0..count {
        let stem = format!("blk.{i}");
        let attn_norm = format!("{stem}.attn_norm.weight");
        let ffn_norm = format!("{stem}.ffn_norm.weight");
        if !tensors.contains_key(&attn_norm) {
            return Err(invalid(&attn_norm, "missing layer attn_norm.weight"));
        }
        if !tensors.contains_key(&ffn_norm) {
            return Err(invalid(&ffn_norm, "missing layer ffn_norm.weight"));
        }

        let hc_attn = if hc_lanes > 1 {
            Some(req_hc(
                &tensors,
                &format!("{stem}.hc_attn"),
                hc_eps,
                hc_iters,
            )?)
        } else {
            None
        };
        let hc_ffn = if hc_lanes > 1 {
            Some(req_hc(
                &tensors,
                &format!("{stem}.hc_ffn"),
                hc_eps,
                hc_iters,
            )?)
        } else {
            None
        };

        // Determine per-layer mixer from actual layer tensors:
        // KDA (`ssm_conv1d_q`) | Mamba-2 (`ssm_in`) | MLA (`attn_kv_a_mqa`) | GQA (`attn_k` / `attn_kv`).
        let mixer = if tensors.contains_key(&format!("{stem}.ssm_conv1d_q.weight")) {
            let q_proj = req_linear(&tensors, &format!("{stem}.attn_q"))?;
            let d_inner = tensors[&q_proj.weight].logical_shape[0];
            let conv_shape = &tensors[&format!("{stem}.ssm_conv1d_q.weight")].logical_shape;
            let total_conv_elems: usize = conv_shape.iter().product();
            if d_inner == 0 || !total_conv_elems.is_multiple_of(d_inner) {
                return Err(invalid(
                    &format!("{stem}.ssm_conv1d_q.weight"),
                    format!(
                        "KDA conv weight shape {conv_shape:?} is incompatible with projection width {d_inner}"
                    ),
                ));
            }
            let conv_kernel = total_conv_elems / d_inner;
            let head_dim = opt_usize(index, &key("kda.head_dim"))?
                .or(opt_usize(index, &key("attention.key_length"))?)
                .unwrap_or(128);
            if head_dim == 0 || !d_inner.is_multiple_of(head_dim) {
                return Err(invalid(
                    &key("kda.head_dim"),
                    format!("KDA head_dim={head_dim} must divide d_inner={d_inner}"),
                ));
            }
            let heads = d_inner / head_dim;
            let g_a = opt_linear(&tensors, &format!("{stem}.ssm_g_a"))
                .or_else(|| opt_linear(&tensors, &format!("{stem}.ssm_g")))
                .ok_or_else(|| {
                    invalid(&format!("{stem}.ssm_g_a.weight"), "KDA missing gate proj")
                })?;
            let g_b = opt_linear(&tensors, &format!("{stem}.ssm_g_b"));
            let output = opt_linear(&tensors, &format!("{stem}.ssm_out"))
                .or_else(|| opt_linear(&tensors, &format!("{stem}.attn_output")))
                .ok_or_else(|| {
                    invalid(
                        &format!("{stem}.attn_output.weight"),
                        "KDA missing out proj",
                    )
                })?;
            DsaLayerMixer::Kda(Box::new(KdaSpec {
                heads,
                head_dim,
                conv_kernel,
                q_proj,
                k_proj: req_linear(&tensors, &format!("{stem}.attn_k"))?,
                v_proj: req_linear(&tensors, &format!("{stem}.attn_v"))?,
                q_conv: format!("{stem}.ssm_conv1d_q.weight"),
                k_conv: format!("{stem}.ssm_conv1d_k.weight"),
                v_conv: format!("{stem}.ssm_conv1d_v.weight"),
                f_a: req_linear(&tensors, &format!("{stem}.ssm_f_a"))?,
                f_b: opt_linear(&tensors, &format!("{stem}.ssm_f_b")),
                dt_bias: tensors
                    .contains_key(&format!("{stem}.ssm_dt.bias"))
                    .then(|| format!("{stem}.ssm_dt.bias")),
                ssm_a: format!("{stem}.ssm_a"),
                beta_proj: req_linear(&tensors, &format!("{stem}.ssm_beta"))?,
                g_a,
                g_b,
                norm: format!("{stem}.ssm_norm.weight"),
                output,
                epsilon,
            }))
        } else if tensors.contains_key(&format!("{stem}.ssm_in.weight")) {
            let conv_kernel = scalar(index, &key("ssm.conv_kernel"))?;
            let state_size = scalar(index, &key("ssm.state_size"))?;
            let group_count = scalar(index, &key("ssm.group_count"))?;
            let inner_size = scalar(index, &key("ssm.inner_size"))?;
            let heads = scalar(index, &key("ssm.time_step_rank"))?;
            let head_dim = inner_size / heads.max(1);
            let ssm_eps = opt_f64(index, &key("ssm.norm_eps"))?
                .map(|v| v as f32)
                .unwrap_or(epsilon);
            DsaLayerMixer::Mamba2(Box::new(DsaMamba2Spec {
                config: Mamba2MixerConfig {
                    hidden,
                    d_inner: inner_size,
                    d_state: state_size,
                    n_groups: group_count,
                    n_heads: heads,
                    d_head: head_dim,
                    epsilon: ssm_eps,
                    norm_before_gate: false,
                    dtype: onnx_runtime_ir::DataType::Float32,
                },
                conv_kernel,
                in_proj: req_linear(&tensors, &format!("{stem}.ssm_in"))?,
                conv_weight: format!("{stem}.ssm_conv1d.weight"),
                conv_bias: tensors
                    .contains_key(&format!("{stem}.ssm_conv1d.bias"))
                    .then(|| format!("{stem}.ssm_conv1d.bias")),
                dt_bias: format!("{stem}.ssm_dt.bias"),
                ssm_a: format!("{stem}.ssm_a"),
                ssm_d: format!("{stem}.ssm_d"),
                norm: format!("{stem}.ssm_norm.weight"),
                out_proj: req_linear(&tensors, &format!("{stem}.ssm_out"))?,
            }))
        } else if tensors.contains_key(&format!("{stem}.attn_kv_a_mqa.weight")) {
            let heads = layer_integer(index, &key("attention.head_count"), i, count, None)?;
            let kv_lora_rank = kv_lora_rank_global.ok_or_else(|| {
                invalid(
                    &key("attention.kv_lora_rank"),
                    "MLA layer missing kv_lora_rank",
                )
            })?;
            let kv_a_out = tensors[&format!("{stem}.attn_kv_a_mqa.weight")].logical_shape[0];
            let rope_width =
                rope_dim_global.unwrap_or_else(|| kv_a_out.saturating_sub(kv_lora_rank));
            let key_len = mla_k_global.unwrap_or(kv_lora_rank + rope_width);
            let nope_width = key_len.saturating_sub(rope_width);
            let value_width = mla_v_global.unwrap_or(nope_width);
            let query = if tensors.contains_key(&format!("{stem}.attn_q_a.weight")) {
                MlaQSpec::LowRank {
                    a: req_linear(&tensors, &format!("{stem}.attn_q_a"))?,
                    a_norm: format!("{stem}.attn_q_a_norm.weight"),
                    b: req_linear(&tensors, &format!("{stem}.attn_q_b"))?,
                }
            } else {
                MlaQSpec::Direct(req_linear(&tensors, &format!("{stem}.attn_q"))?)
            };
            let kv_b = if tensors.contains_key(&format!("{stem}.attn_k_b.weight"))
                && tensors.contains_key(&format!("{stem}.attn_v_b.weight"))
            {
                MlaKvBSpec::Split {
                    k_b: format!("{stem}.attn_k_b.weight"),
                    v_b: format!("{stem}.attn_v_b.weight"),
                }
            } else {
                MlaKvBSpec::Fused(req_linear(&tensors, &format!("{stem}.attn_kv_b"))?)
            };
            let mscale = rope.yarn_mscale;
            let attention_scale = (mscale * mscale) / (key_len as f32).sqrt();
            let indexer = resolve_indexer(
                index, p, &tensors, &stem, rope.base, rope.scale, rope.yarn, rope_width, epsilon,
            )?;
            DsaLayerMixer::Mla(Box::new(DsaMlaSpec {
                heads,
                kv_lora_rank,
                nope_width,
                rope_width,
                value_width,
                use_rope: !no_rope_arch,
                rope_base: rope.base,
                rope_scale: rope.scale,
                rope_layout: rotary_layout,
                yarn: rope.yarn,
                attention_scale,
                query,
                kv_a_mqa: req_linear(&tensors, &format!("{stem}.attn_kv_a_mqa"))?,
                kv_a_norm: format!("{stem}.attn_kv_a_norm.weight"),
                kv_b,
                output: req_linear(&tensors, &format!("{stem}.attn_output"))?,
                output_gate: opt_linear(&tensors, &format!("{stem}.attn_gate")),
                indexer,
            }))
        } else {
            let heads = layer_integer(index, &key("attention.head_count"), i, count, None)?;
            let kv_heads = layer_integer(
                index,
                &key("attention.head_count_kv"),
                i,
                count,
                Some(heads),
            )?;
            let declared_k = optional_layer_integer(index, &key("attention.key_length"), i, count)?;
            let head_width = infer_head_width(&tensors, &stem, hidden, heads, declared_k);
            let rope_width = rope_dim_global.unwrap_or(head_width).min(head_width);
            let query = if tensors.contains_key(&format!("{stem}.attn_q_a.weight")) {
                MlaQSpec::LowRank {
                    a: req_linear(&tensors, &format!("{stem}.attn_q_a"))?,
                    a_norm: format!("{stem}.attn_q_a_norm.weight"),
                    b: req_linear(&tensors, &format!("{stem}.attn_q_b"))?,
                }
            } else {
                MlaQSpec::Direct(req_linear(&tensors, &format!("{stem}.attn_q"))?)
            };
            let kv = if let Some(fused_kv) = opt_linear(&tensors, &format!("{stem}.attn_kv")) {
                GqaKvSource::Fused(fused_kv)
            } else {
                GqaKvSource::Separate {
                    key: req_linear(&tensors, &format!("{stem}.attn_k"))?,
                    value: req_linear(&tensors, &format!("{stem}.attn_v"))?,
                }
            };
            let output = if let (Some(oa), Some(ob)) = (
                opt_linear(&tensors, &format!("{stem}.attn_output_a")),
                opt_linear(&tensors, &format!("{stem}.attn_output_b")),
            ) {
                GqaOutputProj::LowRank { a: oa, b: ob }
            } else {
                GqaOutputProj::Direct(req_linear(&tensors, &format!("{stem}.attn_output"))?)
            };
            let indexer = resolve_indexer(
                index, p, &tensors, &stem, rope.base, rope.scale, rope.yarn, rope_width, epsilon,
            )?;
            DsaLayerMixer::Gqa(Box::new(DsaGqaSpec {
                heads,
                kv_heads,
                head_width,
                use_rope: !no_rope_arch,
                rope_width,
                rope_base: rope.base,
                rope_scale: rope.scale,
                rope_layout: rotary_layout,
                attention_scale: 1.0 / (head_width as f32).sqrt(),
                query,
                kv,
                q_norm: tensors
                    .contains_key(&format!("{stem}.attn_q_norm.weight"))
                    .then(|| format!("{stem}.attn_q_norm.weight")),
                k_norm: tensors
                    .contains_key(&format!("{stem}.attn_k_norm.weight"))
                    .then(|| format!("{stem}.attn_k_norm.weight"))
                    .or_else(|| {
                        tensors
                            .contains_key(&format!("{stem}.attn_kv_norm.weight"))
                            .then(|| format!("{stem}.attn_kv_norm.weight"))
                    }),
                output,
                output_gate: opt_linear(&tensors, &format!("{stem}.attn_gate")),
                indexer,
            }))
        };

        // Per-layer FFN: MoE if `ffn_gate_inp` present, otherwise dense SwiGLU.
        let ffn = if let Some(router) = opt_linear(&tensors, &format!("{stem}.ffn_gate_inp")) {
            let sel_bias = tensors
                .contains_key(&format!("{stem}.exp_probs_b.bias"))
                .then(|| format!("{stem}.exp_probs_b.bias"));
            let score = resolve_router_score(
                index,
                p,
                sel_bias.is_some(),
                if sel_bias.is_some() {
                    RouterScore::Sigmoid
                } else {
                    RouterScore::Softmax
                },
            )?;
            let gate_up_fused = tensors
                .contains_key(&format!("{stem}.ffn_gate_up_exps.weight"))
                .then(|| format!("{stem}.ffn_gate_up_exps.weight"));
            let gate_exps = tensors
                .contains_key(&format!("{stem}.ffn_gate_exps.weight"))
                .then(|| format!("{stem}.ffn_gate_exps.weight"));
            let up_exps = tensors
                .contains_key(&format!("{stem}.ffn_up_exps.weight"))
                .then(|| format!("{stem}.ffn_up_exps.weight"));
            let down_exps = format!("{stem}.ffn_down_exps.weight");
            if !tensors.contains_key(&down_exps) {
                return Err(invalid(
                    &down_exps,
                    "MoE layer missing ffn_down_exps.weight",
                ));
            }
            let shared = if let (Some(sg), Some(su), Some(sd)) = (
                opt_linear(&tensors, &format!("{stem}.ffn_gate_shexp")),
                opt_linear(&tensors, &format!("{stem}.ffn_up_shexp")),
                opt_linear(&tensors, &format!("{stem}.ffn_down_shexp")),
            ) {
                Some((sg, su, sd))
            } else {
                None
            };
            let selected = if n_expert_used > 0 {
                n_expert_used
            } else if n_expert > 0 {
                1
            } else {
                return Err(invalid(
                    &key("expert_used_count"),
                    "MoE layer requires positive expert_used_count",
                ));
            };
            DsaLayerFfn::Moe(Box::new(DsaMoeSpec {
                router,
                selection_bias: sel_bias,
                gate_up_fused,
                gate_exps,
                up_exps,
                down_exps,
                selected,
                score,
                normalize: default_moe_norm,
                output_scale: moe_scale,
                latent_down: opt_linear(&tensors, &format!("{stem}.ffn_latent_down")),
                latent_up: opt_linear(&tensors, &format!("{stem}.ffn_latent_up")),
                shared,
            }))
        } else {
            DsaLayerFfn::Dense {
                gate: req_linear(&tensors, &format!("{stem}.ffn_gate"))?,
                up: req_linear(&tensors, &format!("{stem}.ffn_up"))?,
                down: req_linear(&tensors, &format!("{stem}.ffn_down"))?,
                activation: Activation::Silu,
            }
        };

        layers.push(DsaLayerDefinition {
            attn_norm,
            ffn_norm,
            hc_attn,
            hc_ffn,
            mixer,
            ffn,
        });
    }

    DsaMhcDecoder::new(DsaMhcDefinition {
        arch: arch.to_owned(),
        hidden,
        context,
        input_vocab,
        output_vocab,
        epsilon,
        hc_lanes,
        hc_head,
        embedding: "token_embd.weight".to_owned(),
        output_norm: "output_norm.weight".to_owned(),
        output,
        layers,
        tensors,
    })
}
