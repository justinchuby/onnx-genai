// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
//! GGUF frontend for Google Gemma 4 (`gemma4`): Dense (31B / 12B), MoE
//! (26B-A4B), and Edge (E2B / E4B with Per-Layer Embeddings & KV sharing).
use super::BuildOptions;
use super::dense::{bindings, layer_integer, optional_layer_integer, projection, scalar};
use super::modern_dense::{
    infer_head_width, invalid, norm_epsilon, opt_f64, opt_usize, parse_rope, resolve_output_head,
    resolve_qkv, resolve_swa_layer_flags, validate_common_header,
};
use crate::Result;
use crate::builder::Parameter;
use crate::component::{LinearWeights, TensorBinding};
use crate::models::dense::{NormalizationKind, QkvWeights, Rotary, RotaryLayout};
use crate::models::gemma4::{
    Gemma4, Gemma4Attention, Gemma4Ffn, Gemma4KvSource, Gemma4Layer, Gemma4PleLayer,
    Gemma4PleModel, Gemma4Qkv,
};
use crate::nn::{
    Activation, ExpertActivation, ExpertGateUp, ExpertLinear, ExpertWeightPlacement, GatedMlp,
    Linear, Projection3, ProjectionPair, RmsNorm, RoutedMlp, RouterScore, Routing,
    SelectedNormalization, SlidingWindowMask, Softcap,
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::GgufIndex;
use std::collections::{BTreeMap, BTreeSet};

const F32: DataType = DataType::Float32;

fn param(
    tensors: &BTreeMap<String, TensorBinding>,
    used: &mut BTreeSet<String>,
    name: &str,
) -> Result<Parameter> {
    let b = tensors
        .get(name)
        .cloned()
        .ok_or_else(|| invalid(name, "required Gemma 4 tensor is missing"))?;
    used.insert(name.to_owned());
    Ok(Parameter::new(b))
}

fn affine(
    tensors: &BTreeMap<String, TensorBinding>,
    used: &mut BTreeSet<String>,
    lw: &LinearWeights,
) -> Result<Linear> {
    let w = param(tensors, used, &lw.weight)?;
    let b = lw
        .bias
        .as_deref()
        .map(|n| param(tensors, used, n))
        .transpose()?;
    Linear::new(w, b, F32)
}

fn rms(
    tensors: &BTreeMap<String, TensorBinding>,
    used: &mut BTreeSet<String>,
    name: &str,
    epsilon: f32,
) -> Result<RmsNorm> {
    RmsNorm::new(param(tensors, used, name)?, epsilon, F32)
}

pub(super) fn resolve(index: &GgufIndex<'_>, options: BuildOptions) -> Result<Gemma4> {
    let p = "gemma4";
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
    let epsilon = norm_epsilon(index, p, NormalizationKind::Rms)?;
    let mut tensors = bindings(index);
    if nextn_layers > 0 {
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
    let rope = parse_rope(index, p, context, &tensors, 1_000_000.0)?;
    let rope_base_swa = opt_f64(index, &key("rope.freq_base_swa"))?.unwrap_or(10_000.0);

    let swa_window = opt_usize(index, &key("attention.sliding_window"))?.filter(|&w| w > 0);
    let mut swa_flags = if swa_window.is_some()
        || index
            .metadata
            .contains_key(key("attention.sliding_window_pattern").as_str())
    {
        resolve_swa_layer_flags(index, p, total_blocks, false, None, None)?
    } else {
        vec![false; total_blocks]
    };
    swa_flags.truncate(count);

    // KV-cache sharing (`gemma4.cpp:8-18`)
    let n_kv_shared = opt_usize(index, &key("attention.shared_kv_layers"))?.unwrap_or(0);
    if n_kv_shared > 0 && count.saturating_sub(n_kv_shared) < 2 {
        return Err(invalid(
            &key("attention.shared_kv_layers"),
            format!(
                "shared_kv_layers={n_kv_shared} leaves fewer than 2 KV-owning layers out of {count}"
            ),
        ));
    }
    let n_layer_kv_from_start = count - n_kv_shared;

    let key_length_swa = opt_usize(index, &key("attention.key_length_swa"))?.filter(|&w| w > 0);
    let ple_dim = opt_usize(index, &key("embedding_length_per_layer_input"))?.unwrap_or(0);
    let final_softcap = opt_f64(index, &key("final_logit_softcapping"))?
        .filter(|&v| v > 0.0)
        .map(|v| Softcap::new(v as f32))
        .transpose()?;

    let default_experts = opt_usize(index, &key("expert_count"))?;
    let mut used = BTreeSet::new();

    let embedding = param(&tensors, &mut used, "token_embd.weight")?;
    let vocab = embedding.binding().logical_shape[0];
    let output_norm = rms(&tensors, &mut used, "output_norm.weight", epsilon)?;
    let output = affine(&tensors, &mut used, &resolve_output_head(&tensors))?;

    let ple = if ple_dim > 0 {
        let tok_embd = param(&tensors, &mut used, "per_layer_token_embd.weight")?;
        let model_proj = affine(
            &tensors,
            &mut used,
            &projection(&tensors, "per_layer_model_proj"),
        )?;
        let proj_norm = param(&tensors, &mut used, "per_layer_proj_norm.weight")?;
        Some(Gemma4PleModel {
            dim: ple_dim,
            tok_embd,
            model_proj,
            proj_norm,
        })
    } else {
        None
    };

    let global_rope_factors_key = tensors
        .contains_key("rope_freqs.weight")
        .then_some("rope_freqs.weight");
    let mut rotary_factors_binding: Option<TensorBinding> = None;

    let mut layers = Vec::with_capacity(count);
    for (i, &is_swa) in swa_flags.iter().enumerate() {
        let stem = format!("blk.{i}");
        let qh = layer_integer(index, &key("attention.head_count"), i, total_blocks, None)?;
        let kh = layer_integer(
            index,
            &key("attention.head_count_kv"),
            i,
            total_blocks,
            Some(qh),
        )?;
        let declared_k = if is_swa && key_length_swa.is_some() {
            key_length_swa
        } else {
            optional_layer_integer(index, &key("attention.key_length"), i, total_blocks)?
        };
        let head_width = infer_head_width(&tensors, &stem, hidden, qh, declared_k);
        let rotary_width = if is_swa {
            opt_usize(index, &key("rope.dimension_count_swa"))?
                .filter(|&w| w > 0)
                .unwrap_or(head_width)
        } else {
            optional_layer_integer(index, &key("rope.dimension_count"), i, total_blocks)?
                .filter(|&w| w > 0)
                .unwrap_or(head_width)
        };

        let rotary = if is_swa {
            Rotary::new(
                rotary_width,
                rope_base_swa,
                1.0,
                RotaryLayout::SplitHalves,
                None,
                1.0,
            )?
        } else {
            let factors = if let Some(fk) = global_rope_factors_key {
                let p = param(&tensors, &mut used, fk)?;
                if rotary_factors_binding.is_none() {
                    rotary_factors_binding = Some(p.binding().clone());
                }
                Some(p)
            } else {
                None
            };
            Rotary::new(
                rotary_width,
                rope.base,
                rope.scale,
                RotaryLayout::SplitHalves,
                factors,
                rope.cos_sin_scale,
            )?
        };

        let attn_norm = rms(
            &tensors,
            &mut used,
            &format!("{stem}.attn_norm.weight"),
            epsilon,
        )?;
        let q_norm = rms(
            &tensors,
            &mut used,
            &format!("{stem}.attn_q_norm.weight"),
            epsilon,
        )?;
        let attn_post_norm = rms(
            &tensors,
            &mut used,
            &format!("{stem}.post_attention_norm.weight"),
            epsilon,
        )?;
        let out = affine(
            &tensors,
            &mut used,
            &projection(&tensors, &format!("{stem}.attn_output")),
        )?;

        let has_kv = i < n_layer_kv_from_start;
        let kv = if has_kv {
            let k_norm = rms(
                &tensors,
                &mut used,
                &format!("{stem}.attn_k_norm.weight"),
                epsilon,
            )?;
            let qkv = if tensors.contains_key(&format!("{stem}.attn_qkv.weight")) {
                let qkv_w = resolve_qkv(&tensors, &stem, qh, kh, head_width, head_width)?;
                let QkvWeights::Fused {
                    projection: proj_w,
                    widths,
                    output_biases,
                } = qkv_w
                else {
                    unreachable!();
                };
                let proj_lin = affine(&tensors, &mut used, &proj_w)?;
                let biases = match output_biases {
                    None => None,
                    Some([qb, kb, vb]) => Some([
                        param(&tensors, &mut used, &qb)?,
                        param(&tensors, &mut used, &kb)?,
                        param(&tensors, &mut used, &vb)?,
                    ]),
                };
                Gemma4Qkv::Fused(Projection3::fused(proj_lin, widths, biases)?)
            } else {
                let q = affine(
                    &tensors,
                    &mut used,
                    &projection(&tensors, &format!("{stem}.attn_q")),
                )?;
                let k = affine(
                    &tensors,
                    &mut used,
                    &projection(&tensors, &format!("{stem}.attn_k")),
                )?;
                let v = tensors
                    .contains_key(&format!("{stem}.attn_v.weight"))
                    .then(|| {
                        affine(
                            &tensors,
                            &mut used,
                            &projection(&tensors, &format!("{stem}.attn_v")),
                        )
                    })
                    .transpose()?;
                Gemma4Qkv::Separate { q, k, v }
            };
            Gemma4KvSource::Own { qkv, k_norm }
        } else {
            // Published Unsloth Gemma 4 E2B/E4B GGUFs may retain unused K/V weights on
            // KV-shared layers; drop them without projecting K/V or allocating KV ports.
            for suffix in [
                "attn_k.weight",
                "attn_k.bias",
                "attn_v.weight",
                "attn_v.bias",
                "attn_k_norm.weight",
            ] {
                tensors.remove(&format!("{stem}.{suffix}"));
            }
            let source_layer = n_layer_kv_from_start - if is_swa { 2 } else { 1 };
            let q_proj = affine(
                &tensors,
                &mut used,
                &projection(&tensors, &format!("{stem}.attn_q")),
            )?;
            Gemma4KvSource::Shared {
                q_proj,
                source_layer,
            }
        };

        let window = if is_swa {
            swa_window.map(SlidingWindowMask::new).transpose()?
        } else {
            None
        };
        let attn = Gemma4Attention {
            kv,
            q_norm,
            rotary,
            out,
            heads: qh,
            kv_heads: kh,
            head_width,
            epsilon,
            cache_dtype: options.cache_dtype,
            window,
        };

        // Dense GeGLU MLP (used alone on dense layers, or in parallel with MoE on MoE layers)
        let ffn_pre_norm = rms(
            &tensors,
            &mut used,
            &format!("{stem}.ffn_norm.weight"),
            epsilon,
        )?;
        let ffn_gate = affine(
            &tensors,
            &mut used,
            &projection(&tensors, &format!("{stem}.ffn_gate")),
        )?;
        let ffn_up = affine(
            &tensors,
            &mut used,
            &projection(&tensors, &format!("{stem}.ffn_up")),
        )?;
        let ffn_down = affine(
            &tensors,
            &mut used,
            &projection(&tensors, &format!("{stem}.ffn_down")),
        )?;
        let dense_mlp = GatedMlp::new(
            ProjectionPair::separate(ffn_gate, ffn_up)?,
            ffn_down,
            Activation::GeluTanh,
        )?;
        let ffn_post_norm = rms(
            &tensors,
            &mut used,
            &format!("{stem}.post_ffw_norm.weight"),
            epsilon,
        )?;

        let ffn = if tensors.contains_key(&format!("{stem}.ffn_gate_inp.weight")) {
            let layer_experts =
                optional_layer_integer(index, &key("expert_count"), i, total_blocks)?
                    .or(default_experts)
                    .ok_or_else(|| {
                        invalid(
                            &key("expert_count"),
                            format!("Gemma 4 layer {i} MoE requires expert_count"),
                        )
                    })?;
            let layer_selected =
                optional_layer_integer(index, &key("expert_used_count"), i, total_blocks)?
                    .ok_or_else(|| {
                        invalid(
                            &key("expert_used_count"),
                            format!("Gemma 4 layer {i} MoE requires expert_used_count"),
                        )
                    })?;
            let dense_post_norm = rms(
                &tensors,
                &mut used,
                &format!("{stem}.post_ffw_norm_1.weight"),
                epsilon,
            )?;
            let moe_pre_norm = rms(
                &tensors,
                &mut used,
                &format!("{stem}.pre_ffw_norm_2.weight"),
                epsilon,
            )?;
            let moe_post_norm = rms(
                &tensors,
                &mut used,
                &format!("{stem}.post_ffw_norm_2.weight"),
                epsilon,
            )?;
            let router_scale = param(&tensors, &mut used, &format!("{stem}.ffn_gate_inp.scale"))?;
            let router = affine(
                &tensors,
                &mut used,
                &projection(&tensors, &format!("{stem}.ffn_gate_inp")),
            )?;
            let down_scale = tensors
                .contains_key(&format!("{stem}.ffn_down_exps.scale"))
                .then(|| param(&tensors, &mut used, &format!("{stem}.ffn_down_exps.scale")))
                .transpose()?;
            let down_exps = ExpertLinear::with_bias_and_scale(
                param(&tensors, &mut used, &format!("{stem}.ffn_down_exps.weight"))?,
                None,
                down_scale,
            )?;
            let gate_up = if tensors.contains_key(&format!("{stem}.ffn_gate_up_exps.weight")) {
                let bank = ExpertLinear::new(param(
                    &tensors,
                    &mut used,
                    &format!("{stem}.ffn_gate_up_exps.weight"),
                )?)?;
                ExpertGateUp::concatenated(bank, down_exps.input_width())?
            } else {
                let gate = ExpertLinear::new(param(
                    &tensors,
                    &mut used,
                    &format!("{stem}.ffn_gate_exps.weight"),
                )?)?;
                let up = ExpertLinear::new(param(
                    &tensors,
                    &mut used,
                    &format!("{stem}.ffn_up_exps.weight"),
                )?)?;
                ExpertGateUp::separate(gate, up)?
            };
            if gate_up.experts() != layer_experts {
                return Err(invalid(
                    &key("expert_count"),
                    format!(
                        "layer {i}: declared expert_count={layer_experts} differs from expert bank {}",
                        gate_up.experts()
                    ),
                ));
            }
            let moe = RoutedMlp::with_full_options(
                router,
                gate_up,
                down_exps,
                ExpertActivation::Gated(Activation::GeluTanh),
                Routing {
                    selected: layer_selected,
                    normalization: SelectedNormalization::Sum { floor: 1e-20 },
                    output_scale: 1.0,
                },
                RouterScore::Softmax,
                None,
                None,
                ExpertWeightPlacement::Output,
                None,
                None,
            )?;
            Gemma4Ffn::ParallelDenseMoe {
                dense_pre_norm: ffn_pre_norm,
                dense_mlp,
                dense_post_norm,
                moe_pre_norm,
                router_scale,
                moe: Box::new(moe),
                moe_post_norm,
            }
        } else {
            Gemma4Ffn::Dense {
                pre_norm: ffn_pre_norm,
                mlp: dense_mlp,
            }
        };

        let ple_layer = if ple_dim > 0 {
            let inp_gate = affine(
                &tensors,
                &mut used,
                &projection(&tensors, &format!("{stem}.inp_gate")),
            )?;
            let proj = affine(
                &tensors,
                &mut used,
                &projection(&tensors, &format!("{stem}.proj")),
            )?;
            let post_norm = rms(
                &tensors,
                &mut used,
                &format!("{stem}.post_norm.weight"),
                epsilon,
            )?;
            Some(Gemma4PleLayer {
                inp_gate,
                proj,
                post_norm,
            })
        } else {
            None
        };

        let out_scale = tensors
            .contains_key(&format!("{stem}.layer_output_scale.weight"))
            .then(|| {
                param(
                    &tensors,
                    &mut used,
                    &format!("{stem}.layer_output_scale.weight"),
                )
            })
            .transpose()?;

        layers.push(Gemma4Layer {
            attn_norm,
            attn,
            attn_post_norm,
            ffn,
            ffn_post_norm,
            ple: ple_layer,
            out_scale,
        });
    }

    for key_name in tensors.keys() {
        if !used.contains(key_name) {
            return Err(invalid(
                key_name,
                "initializer has no semantic role in the Gemma 4 topology",
            ));
        }
    }

    Ok(Gemma4 {
        hidden,
        context,
        vocab,
        epsilon,
        embedding,
        ple,
        output_norm,
        output,
        final_softcap,
        layers,
        rotary_factors: rotary_factors_binding,
        sources: tensors.into_values().collect(),
    })
}
