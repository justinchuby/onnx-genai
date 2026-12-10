use super::{
    causal_audio::{BuildOptions, LayerGeometry, Sources, bad, positive},
    dense::{bindings, number, scalar},
};
use crate::{
    Result,
    models::depthformer::{BuiltDepthformer, Depthformer},
};
use onnx_runtime_loader::{AdmittedGgufGroup, GgufMetadataValue as M};
use std::collections::BTreeSet;

#[derive(Clone, Copy)]
pub struct DepthformerSemantics {
    pub rope_base: f64,
}

pub fn build_depthformer(
    group: &AdmittedGgufGroup<'_>,
    semantics: DepthformerSemantics,
    options: BuildOptions,
) -> Result<BuiltDepthformer> {
    let index = &group.index().index;
    if !matches!(
        index.metadata.get("general.architecture"),
        Some(M::String("clip"))
    ) || !matches!(
        index.metadata.get("clip.gen.audio.projector_type"),
        Some(M::String("lfm3a_gen"))
    ) {
        return Err(bad(
            "clip.gen.audio.projector_type",
            "requires declared lfm3a_gen depthformer tensors",
        ));
    }
    if index.tensors.len() > options.max_tensors {
        return Err(bad(
            "inventory",
            format!(
                "{} exceeds max_tensors={}",
                index.tensors.len(),
                options.max_tensors
            ),
        ));
    }
    if !semantics.rope_base.is_finite() || semantics.rope_base <= 0. {
        return Err(bad(
            "depthformer rope_base",
            "must be finite and positive; read the original depth configuration",
        ));
    }
    let mut sources = Sources {
        all: bindings(index)
            .into_iter()
            .filter(|(k, _)| k.starts_with("a.gen.code."))
            .collect(),
        used: BTreeSet::new(),
    };
    let shape = sources.shape("a.gen.code.embd.weight")?.to_vec();
    let [codebooks, vocabulary, hidden] = shape.as_slice() else {
        return Err(bad(
            "depth codebook",
            "requires [codebooks,vocabulary,hidden]",
        ));
    };
    let codebooks = positive(*codebooks, "codebooks")?;
    let vocabulary = positive(*vocabulary, "code vocabulary")?;
    let hidden = positive(*hidden, "depth hidden")?;
    if codebooks
        .checked_mul(vocabulary)
        .is_none_or(|n| i64::try_from(n).is_err())
        || codebooks
            .checked_mul(hidden)
            .is_none_or(|n| i64::try_from(n).is_err())
    {
        return Err(bad("depth codebook", "codebook products must fit INT64"));
    }
    let shape = sources.shape("a.gen.code.out_embd.weight")?;
    let [_, backbone] = shape else {
        return Err(bad(
            "feedback embedding",
            "requires rank-two original table",
        ));
    };
    let backbone = positive(*backbone, "backbone hidden")?;
    if scalar(index, "clip.gen.audio.embedding_length")? != hidden
        || scalar(index, "clip.gen.audio.projection_dim")? != backbone
    {
        return Err(bad(
            "depth geometry",
            "original tensors disagree with declared embedding_length/projection_dim",
        ));
    }
    let count = positive(scalar(index, "clip.gen.audio.block_count")?, "depth layers")?;
    if count > options.max_layers {
        return Err(bad(
            "depth layers",
            format!("{count} exceeds max_layers={}", options.max_layers),
        ));
    }
    let heads = positive(
        scalar(index, "clip.gen.audio.attention.head_count")?,
        "depth query heads",
    )?;
    let kv_heads = positive(
        scalar(index, "clip.gen.audio.attention.head_count_kv")?,
        "depth KV heads",
    )?;
    if !heads.is_multiple_of(kv_heads) {
        return Err(bad(
            "depth heads",
            "query heads must be a multiple of KV heads",
        ));
    }
    let epsilon = number(index, "clip.gen.audio.attention.layer_norm_epsilon", None)? as f32;
    let depth = Depthformer {
        codebooks,
        vocabulary,
        hidden,
        backbone,
        epsilon,
        codebook: sources.parameter("a.gen.code.embd.weight", &[codebooks, vocabulary, hidden])?,
        feedback: sources.parameter(
            "a.gen.code.out_embd.weight",
            &[codebooks * vocabulary, backbone],
        )?,
        projection: sources.linear("a.gen.code.proj_in", codebooks * hidden, backbone, true)?,
        mask: sources.parameter("a.gen.code.mask_embd", &[hidden])?,
        final_norm: sources.norm("a.gen.code.output_norm", hidden, epsilon)?,
        head_norm: sources.parameter("a.gen.code.head_norm.weight", &[codebooks, hidden])?,
        layers: sources.layers(
            "a.gen.code.blk",
            count,
            LayerGeometry {
                hidden,
                heads,
                kv_heads,
                epsilon,
                rope_base: semantics.rope_base,
                window: None,
                gated: true,
                sandwich: false,
            },
        )?,
        sources: Vec::new(),
    };
    if let Some(key) = sources.all.keys().find(|k| !sources.used.contains(*k)) {
        return Err(bad(
            key,
            "original depthformer tensor has no implemented semantic consumer",
        ));
    }
    Depthformer {
        sources: sources.all.into_values().collect(),
        ..depth
    }
    .build(options.limits)
}
