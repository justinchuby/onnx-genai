// Copyright (c) Microsoft Corporation. Licensed under the MIT License.
//! GGUF frontend for Multi-Head Latent Attention (MLA) architectures (`deepseek2`, `mistral4`,
//! `minicpm3`, `plm`): DeepSeek-V2/V3/R1, Moonlight, Kimi-K2, Mistral 4, MiniCPM3, and PLM.
use super::BuildOptions;
use super::dense::{bindings, layer_integer, optional_layer_integer, projection, scalar};
use super::modern_dense::{
    invalid, norm_epsilon, opt_f64, opt_usize, parse_rope, resolve_dense_ffn, resolve_output_head,
    validate_common_header,
};
use super::modern_moe::resolve_moe_ffn;
use crate::Result;
use crate::models::dense::{NormalizationKind, RotaryLayout};
use crate::models::sequential_hybrid::{
    DecoderSources, FfnSources, LayerSources, MixerSources, MlaKvBSources, MlaQuerySources,
    MlaSources, SequentialHybrid,
};
use crate::nn::{Activation, ExpertActivation, RouterScore};
use nxrt_loader::GgufIndex;

pub(super) fn supports(arch: &str) -> bool {
    matches!(arch, "deepseek2" | "mistral4" | "minicpm3" | "plm")
}

pub(super) fn resolve(
    index: &GgufIndex<'_>,
    arch: &str,
    options: BuildOptions,
) -> Result<SequentialHybrid> {
    let p = arch;
    let rotary_layout = if arch == "minicpm3" {
        RotaryLayout::SplitHalves
    } else {
        RotaryLayout::AdjacentPairs
    };
    let activation = if arch == "plm" {
        Activation::ReluSquared
    } else {
        Activation::Silu
    };
    let key = |s: &str| format!("{p}.{s}");
    let count = validate_common_header(index, p, options)?;
    let hidden = scalar(index, &key("embedding_length"))?;
    let context = scalar(index, &key("context_length"))?;
    let epsilon = norm_epsilon(index, p, NormalizationKind::Rms)?;
    let mut tensors = bindings(index);
    let rope = parse_rope(index, p, context, &tensors, 10_000.0)?;

    let q_lora_rank = opt_usize(index, &key("attention.q_lora_rank"))?.unwrap_or(0);
    let kv_lora_rank = scalar(index, &key("attention.kv_lora_rank"))?;
    let rope_width = scalar(index, &key("rope.dimension_count"))?;
    let mla_k = opt_usize(index, &key("attention.key_length_mla"))?;
    let mla_v = opt_usize(index, &key("attention.value_length_mla"))?;
    let cache_k = opt_usize(index, &key("attention.key_length"))?;
    let cache_v = opt_usize(index, &key("attention.value_length"))?;
    let key_length = mla_k.or(cache_k).ok_or_else(|| {
        invalid(
            &key("attention.key_length_mla"),
            "missing MLA key head length",
        )
    })?;
    let head_count_0 = layer_integer(index, &key("attention.head_count"), 0, count, None)?;
    let value_length = match mla_v.or(cache_v) {
        Some(v) => v,
        None if arch == "minicpm3" && head_count_0 > 0 && hidden.is_multiple_of(head_count_0) => {
            // Upstream `minicpm3.cpp:45` defaults `n_embd_head_v = n_embd / n_head`
            // because the upstream converter omits `attention.value_length`.
            hidden / head_count_0
        }
        None => {
            return Err(invalid(
                &key("attention.value_length_mla"),
                "missing MLA value head length",
            ));
        }
    };

    // MiniCPM3 LongRoPE (`minicpm3.cpp:54-55`): pick long factors when effective context
    // exceeds `rope.scaling.original_context_length`, otherwise short factors, and drop the
    // unselected factor tensor from the trunk binding map.
    let orig_ctx = opt_usize(index, &key("rope.scaling.original_context_length"))?;
    let effective_ctx = options
        .context_limit
        .map_or(context, |limit| context.min(limit.get()));
    let use_long_factors = orig_ctx.is_some_and(|orig| effective_ctx > orig);
    let selected_rope_factors = if tensors.contains_key("rope_factors_long.weight")
        && tensors.contains_key("rope_factors_short.weight")
    {
        let (keep, drop_key) = if use_long_factors {
            ("rope_factors_long.weight", "rope_factors_short.weight")
        } else {
            ("rope_factors_short.weight", "rope_factors_long.weight")
        };
        tensors.remove(drop_key);
        Some(keep.to_string())
    } else if tensors.contains_key("rope_freqs.weight") {
        Some("rope_freqs.weight".to_string())
    } else {
        None
    };
    if let (Some(_), Some(ck)) = (mla_k, cache_k)
        && ck != key_length
        && ck != kv_lora_rank + rope_width
    {
        return Err(invalid(
            &key("attention.key_length"),
            format!(
                "MLA compressed key_length {ck} must equal kv_lora_rank + rope.dimension_count ({}) or key_length_mla ({key_length})",
                kv_lora_rank + rope_width,
            ),
        ));
    }
    if let (Some(_), Some(cv)) = (mla_v, cache_v)
        && cv != value_length
        && cv != kv_lora_rank
    {
        return Err(invalid(
            &key("attention.value_length"),
            format!(
                "MLA compressed value_length {cv} must equal kv_lora_rank ({kv_lora_rank}) or value_length_mla ({value_length})",
            ),
        ));
    }
    if key_length <= rope_width {
        return Err(invalid(
            &key("attention.key_length_mla"),
            format!("MLA key_length {key_length} must exceed rope.dimension_count {rope_width}"),
        ));
    }
    let nope_width = key_length - rope_width;

    // DeepSeek-V2/V3/R1 YaRN (`llama.cpp` `deepseek2.cpp::get_yarn_attn_factor`):
    // cos/sin amplitude cancels to 1.0 for `deepseek2`, while the QK softmax
    // scale receives `(1 / sqrt(key_length_mla)) * mscale^2`. Other MLA arches
    // (e.g. `mistral4`) preserve their resolved `cos_sin_scale`.
    let mla_yarn = rope.yarn.map(|(orig_ctx, beta_fast, beta_slow, cs)| {
        (
            orig_ctx,
            beta_fast,
            beta_slow,
            if arch == "deepseek2" { 1.0f32 } else { cs },
        )
    });
    let mscale = if arch == "deepseek2" || arch == "mistral4" {
        rope.yarn_mscale
    } else {
        1.0
    };
    let attention_scale = if let Some(explicit) = opt_f64(index, &key("attention.scale"))?
        && explicit > 0.0
    {
        Some(explicit as f32)
    } else {
        Some((1.0 / (key_length as f32).sqrt()) * mscale * mscale)
    };

    let experts = opt_usize(index, &key("expert_count"))?.unwrap_or(0);
    let selected = opt_usize(index, &key("expert_used_count"))?.unwrap_or(0);

    let mut layers = Vec::with_capacity(count);
    for i in 0..count {
        let stem = format!("blk.{i}");
        let heads = layer_integer(index, &key("attention.head_count"), i, count, None)?;

        let query = if q_lora_rank > 0 || tensors.contains_key(&format!("{stem}.attn_q_a.weight")) {
            MlaQuerySources::LowRank {
                a: projection(&tensors, &format!("{stem}.attn_q_a")),
                a_norm: format!("{stem}.attn_q_a_norm.weight"),
                b: projection(&tensors, &format!("{stem}.attn_q_b")),
            }
        } else {
            MlaQuerySources::Direct(projection(&tensors, &format!("{stem}.attn_q")))
        };

        let kv_b = if tensors.contains_key(&format!("{stem}.attn_kv_b.weight")) {
            MlaKvBSources::Fused(projection(&tensors, &format!("{stem}.attn_kv_b")))
        } else if tensors.contains_key(&format!("{stem}.attn_k_b.weight"))
            && tensors.contains_key(&format!("{stem}.attn_v_b.weight"))
        {
            MlaKvBSources::Split {
                k_b: format!("{stem}.attn_k_b.weight"),
                v_b: format!("{stem}.attn_v_b.weight"),
            }
        } else {
            return Err(invalid(
                &stem,
                "MLA layer requires either attn_kv_b.weight or split attn_k_b.weight + attn_v_b.weight",
            ));
        };

        let mixer = MixerSources::Mla(Box::new(MlaSources {
            query,
            kv_a_mqa: projection(&tensors, &format!("{stem}.attn_kv_a_mqa")),
            kv_a_norm: format!("{stem}.attn_kv_a_norm.weight"),
            kv_b,
            output: projection(&tensors, &format!("{stem}.attn_output")),
            heads,
            kv_lora_rank,
            nope_width,
            rope_width,
            value_width: value_length,
            rotary_base: rope.base,
            rotary_scale: rope.scale,
            rotary_layout,
            rotary_factors: selected_rope_factors.clone(),
            yarn: mla_yarn,
            attention_scale,
        }));

        let (ffn, declared_ffn) = if tensors.contains_key(&format!("{stem}.ffn_gate_inp.weight")) {
            let routed = resolve_moe_ffn(
                index,
                p,
                &tensors,
                &stem,
                experts,
                selected,
                RouterScore::Softmax,
                true,
                crate::nn::ExpertWeightPlacement::Output,
                ExpertActivation::Gated(activation),
                activation,
                false,
                1.0,
                None,
            )?;
            (
                FfnSources::Dense(routed),
                opt_usize(index, &key("expert_feed_forward_length"))?,
            )
        } else {
            (
                FfnSources::Dense(resolve_dense_ffn(&tensors, &stem)),
                optional_layer_integer(index, &key("feed_forward_length"), i, count)?,
            )
        };

        layers.push(LayerSources {
            mixer_norm: Some(format!("{stem}.attn_norm.weight")),
            mixer_post_norm: None,
            ffn_norm: Some(format!("{stem}.ffn_norm.weight")),
            ffn_post_norm: None,
            mixer: Some(mixer),
            ffn: Some(ffn),
            declared_ffn,
        });
    }

    // Upstream `minicpm3.cpp:65-67,81,187,231`:
    //   embedding_gain = 12.0, residual_gain = 1.4 / sqrt(n_layer), logits_gain = 256 / n_embd.
    let (embedding_gain, residual_gain, logits_gain) = if arch == "minicpm3" {
        (12.0, 1.4 / (count as f32).sqrt(), 256.0 / (hidden as f32))
    } else {
        (1.0, 1.0, 1.0)
    };

    let sources = DecoderSources {
        hidden,
        context,
        input_vocab: opt_usize(index, &key("vocab_size"))?,
        epsilon,
        activation,
        embedding: "token_embd.weight".into(),
        output_norm: "output_norm.weight".into(),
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
