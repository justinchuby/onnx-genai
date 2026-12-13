//! Original LiquidCodec source roles; decoder semantics absent in GGUF are explicit.
use super::{
    causal_audio::{BuildOptions, LayerGeometry, Sources, bad, positive},
    dense::bindings,
};
use crate::{
    Result,
    models::audio_codec::{AudioCodec, BuiltAudioCodec},
    nn::SlidingWindowMask,
};
use onnx_runtime_loader::{AdmittedGgufGroup, GgufMetadataValue as M};
use std::collections::BTreeSet;

#[derive(Clone, Copy)]
pub struct CodecSemantics {
    pub rope_base: f64,
    pub epsilon: f32,
    pub attention_heads: usize,
    pub kv_heads: usize,
    pub window: usize,
    pub frame_stack: usize,
}

pub fn build_codec(
    group: &AdmittedGgufGroup<'_>,
    semantics: CodecSemantics,
    options: BuildOptions,
) -> Result<BuiltAudioCodec> {
    let index = &group.index().index;
    if !matches!(
        index.metadata.get("general.architecture"),
        Some(M::String("clip"))
    ) || !matches!(
        index.metadata.get("clip.has_gen_audio_encoder"),
        Some(M::Bool(true))
    ) {
        return Err(bad(
            "clip.has_gen_audio_encoder",
            "requires declared audio generation tensors",
        ));
    }
    if index.tensors.len() > options.max_tensors {
        return Err(bad(
            "inventory",
            format!(
                "{} tensors exceed max_tensors={}",
                index.tensors.len(),
                options.max_tensors
            ),
        ));
    }
    for (field, n) in [
        ("frame_stack", semantics.frame_stack),
        ("attention_heads", semantics.attention_heads),
        ("kv_heads", semantics.kv_heads),
        ("window", semantics.window),
    ] {
        positive(n, field)?;
    }
    if !semantics.attention_heads.is_multiple_of(semantics.kv_heads)
        || !semantics.epsilon.is_finite()
        || semantics.epsilon <= 0.
        || !semantics.rope_base.is_finite()
        || semantics.rope_base <= 0.
    {
        return Err(bad(
            "codec configuration",
            "requires finite positive epsilon/RoPE and query heads divisible by KV heads",
        ));
    }
    let mut sources = Sources {
        all: bindings(index)
            .into_iter()
            .filter(|(k, _)| k.starts_with("a.gen.wav."))
            .collect(),
        used: BTreeSet::new(),
    };
    let shape = sources
        .shape("a.gen.wav.quant.first.codebook.weight")?
        .to_vec();
    let [vocabulary, levels] = shape.as_slice() else {
        return Err(bad(
            "codec codebook",
            "requires [vocabulary,scalar_levels] table",
        ));
    };
    let vocabulary = positive(*vocabulary, "codec vocabulary")?;
    let levels = positive(*levels, "scalar levels")?;
    let quant_shape = sources
        .shape("a.gen.wav.quant.first.out_proj.weight")?
        .to_vec();
    let [quant_width, quant_input] = quant_shape.as_slice() else {
        return Err(bad(
            "codec quant projection",
            "requires rank-two original projection",
        ));
    };
    let quant_width = positive(*quant_width, "quantizer output width")?;
    let quant_input = positive(*quant_input, "quantizer input width")?;
    if !quant_input.is_multiple_of(levels) {
        return Err(bad(
            "quantizer input width",
            format!("{quant_input} must be a multiple of level width {levels}"),
        ));
    }
    let codebooks = quant_input / levels;
    let hidden = positive(
        *sources
            .shape("a.gen.wav.tfm.output_norm.weight")?
            .first()
            .ok_or_else(|| bad("codec output norm", "requires vector scale"))?,
        "codec hidden",
    )?;
    let count = sources
        .all
        .keys()
        .filter(|k| k.starts_with("a.gen.wav.tfm.blk.") && k.ends_with(".ln1.weight"))
        .count();
    if count == 0 || count > options.max_layers {
        return Err(bad(
            "codec layer inventory",
            format!("{count} must be in 1..={}", options.max_layers),
        ));
    }
    let shape = sources.shape("a.gen.wav.tfm.out_proj.weight")?.to_vec();
    let [polar_width, _] = shape.as_slice() else {
        return Err(bad("codec polar output", "requires rank-two projection"));
    };
    let polar_width = positive(*polar_width, "codec polar width")?;
    if polar_width < 4 || !polar_width.is_multiple_of(2) {
        return Err(bad(
            "codec polar width",
            "requires equally sized magnitude and phase spectra with at least two bins",
        ));
    }
    let codec = AudioCodec {
        codebooks,
        vocabulary,
        levels,
        hidden,
        frame_stack: semantics.frame_stack,
        codebook: sources.parameter(
            "a.gen.wav.quant.first.codebook.weight",
            &[vocabulary, levels],
        )?,
        quant_projection: sources.linear(
            "a.gen.wav.quant.first.out_proj",
            quant_width,
            quant_input,
            true,
        )?,
        input_projection: sources.linear("a.gen.wav.tfm.in_proj", hidden, quant_width, true)?,
        layers: sources.layers(
            "a.gen.wav.tfm.blk",
            count,
            LayerGeometry {
                hidden,
                heads: semantics.attention_heads,
                kv_heads: semantics.kv_heads,
                epsilon: semantics.epsilon,
                rope_base: semantics.rope_base,
                window: Some(SlidingWindowMask::new(semantics.window)?),
                gated: true,
                sandwich: true,
            },
        )?,
        final_norm: sources.norm("a.gen.wav.tfm.output_norm", hidden, semantics.epsilon)?,
        output: sources.linear("a.gen.wav.tfm.out_proj", polar_width, hidden, true)?,
        sources: Vec::new(),
    };
    if let Some(key) = sources.all.keys().find(|k| !sources.used.contains(*k)) {
        return Err(bad(
            key,
            "original codec tensor has no implemented semantic consumer",
        ));
    }
    AudioCodec {
        sources: sources.all.into_values().collect(),
        ..codec
    }
    .build(options.limits)
}
