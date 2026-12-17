//! Original GGUF roles -> reusable hybrid modules. No tensor payload transforms.
use super::qwen4exp_facts::*;
use crate::{MobiusError, Result, builder::Parameter, models::hybrid::*, nn::*};
use onnx_runtime_ir::DataType;
fn invalid(v: &TensorView, what: &str) -> MobiusError {
    MobiusError::InvalidArgument(format!(
        "GGUF role {:?}: {what}; preserve its original source and use an explicit supported activation view",
        v.source().binding().name
    ))
}
fn original(v: &TensorView) -> Parameter {
    Parameter::new(v.source().binding().clone())
}
fn direct(v: &TensorView) -> Result<Parameter> {
    if !v.steps().is_empty() {
        return Err(invalid(v, "unexpected source transform"));
    }
    Ok(original(v))
}
fn norm(v: &TensorView) -> Result<Parameter> {
    match v.steps() {
        [] => {}
        [View::Reshape(shape)] if shape.as_slice() == v.shape() => {}
        _ => {
            return Err(invalid(
                v,
                "effective norm only permits its declared flatten reshape",
            ));
        }
    }
    Ok(original(v))
}
fn linear(v: &TensorView) -> Result<Linear> {
    Linear::new(direct(v)?, None, DataType::Float32)
}
fn same_source(a: &TensorView, b: &TensorView) -> bool {
    a.source().binding().name == b.source().binding().name
}
fn merged(a: &TensorView, b: &TensorView, axis: usize) -> Result<Option<Parameter>> {
    if !same_source(a, b) {
        direct(a)?;
        direct(b)?;
        return Ok(None);
    }
    match (a.steps(), b.steps()) {
        (
            [
                View::Slice {
                    axis: aa,
                    start: 0,
                    end: first,
                },
            ],
            [
                View::Slice {
                    axis: ba,
                    start,
                    end,
                },
            ],
        ) if *aa == axis
            && *ba == axis
            && *start == *first
            && *end == a.source().binding().logical_shape[axis]
            && a.shape()[axis] == *first
            && b.shape()[axis] == end - start =>
        {
            Ok(Some(original(a)))
        }
        _ => Err(invalid(
            a,
            "shared source roles are not complementary original projection slices",
        )),
    }
}
fn projection_pair(a: &TensorView, b: &TensorView) -> Result<ProjectionPairWeights> {
    Ok(match merged(a, b, 0)? {
        Some(p) => ProjectionPairWeights::Concatenated(p),
        None => ProjectionPairWeights::Separate {
            first: direct(a)?,
            second: direct(b)?,
        },
    })
}
fn grouped_norm(v: &TensorView, g: &Geometry) -> Result<GroupedRmsNorm> {
    GroupedRmsNorm::new(norm(v)?, g.hidden, g.epsilon, ScaleConvention::Effective)
}
fn geometry(g: &Geometry) -> Result<StreamGeometry> {
    StreamGeometry::new(g.streams, g.hidden, g.lowrank)
}
fn mixer(r: &ResidualRoles, g: &Geometry) -> Result<StreamMixer> {
    if r.inject.is_some() {
        return Err(invalid(
            &r.down,
            "final stream mixer must not declare injection",
        ));
    }
    StreamMixer::new(
        geometry(g)?,
        grouped_norm(&r.effective_norm, g)?,
        linear(&r.down)?,
        linear(&r.up)?,
    )
}
fn residual(r: &ResidualRoles, g: &Geometry) -> Result<GatedResidual> {
    let inject = r
        .inject
        .as_ref()
        .ok_or_else(|| invalid(&r.down, "residual requires actual injection projection"))?;
    match merged(&r.down, inject, 0)? {
        Some(p) => GatedResidual::from_combined(
            geometry(g)?,
            grouped_norm(&r.effective_norm, g)?,
            Linear::new(p, None, DataType::Float32)?,
            linear(&r.up)?,
        ),
        None => GatedResidual::new(
            StreamMixer::new(
                geometry(g)?,
                grouped_norm(&r.effective_norm, g)?,
                linear(&r.down)?,
                linear(&r.up)?,
            )?,
            linear(inject)?,
        ),
    }
}
fn shared(r: &MoeRoles) -> Result<RoutedWithShared> {
    let gate_up = match merged(&r.gate, &r.up, 1)? {
        Some(p) => ExpertGateUp::concatenated(ExpertLinear::new(p)?, r.intermediate)?,
        None => ExpertGateUp::separate(
            ExpertLinear::new(direct(&r.gate)?)?,
            ExpertLinear::new(direct(&r.up)?)?,
        )?,
    };
    let routed = RoutedMlp::new(
        linear(&r.router)?,
        gate_up,
        ExpertLinear::new(direct(&r.down)?)?,
        Activation::Silu,
        Routing {
            selected: r.selected,
            normalization: if r.normalize_selected {
                SelectedNormalization::Sum { floor: 1e-8 }
            } else {
                SelectedNormalization::None
            },
            output_scale: r.routed_output_scale,
        },
    )?;
    let shared = GatedMlp::new(
        crate::nn::ProjectionPair::separate(linear(&r.shared_gate)?, linear(&r.shared_up)?)?,
        linear(&r.shared_down)?,
        Activation::Silu,
    )?;
    match r.shared_scalar_gate.steps() {
        [View::Reshape(shape)] if shape.as_slice() == r.shared_scalar_gate.shape() => {
            RoutedWithShared::from_vector_gate(
                routed,
                shared,
                original(&r.shared_scalar_gate),
                DataType::Float32,
            )
        }
        [] => RoutedWithShared::new(
            routed,
            shared,
            linear(&r.shared_scalar_gate)?,
            DataType::Float32,
        ),
        _ => Err(invalid(
            &r.shared_scalar_gate,
            "shared scalar gate requires original vector row view or actual matrix",
        )),
    }
}
fn head_layout(v: ValueHeadOrder) -> ValueHeadLayout {
    match v {
        ValueHeadOrder::TiledRepeatKey => ValueHeadLayout::Tiled,
        ValueHeadOrder::GroupedKeyRepeat => ValueHeadLayout::Grouped,
    }
}
fn attention(r: &MixerRoles, g: &Geometry) -> Result<HybridMixer> {
    match r {
        MixerRoles::GatedDelta {
            output_gate,
            qkv,
            z,
            beta,
            alpha,
            negative_exp_a,
            dt_bias,
            conv,
            direct_norm,
            out,
            stored_v,
            stored_out_v,
        } => HybridMixer::gated_delta(
            GatedDeltaMixerConfig {
                hidden: g.hidden,
                core: GatedDeltaConfig {
                    key_heads: g.linear_key_heads,
                    value_heads: g.linear_value_heads,
                    key_width: g.linear_key_width,
                    value_width: g.linear_value_width,
                    l2_epsilon: 1e-6,
                    query_scale: 1. / (g.linear_key_width as f32).sqrt(),
                    trajectory: false,
                },
                dtype: DataType::Float32,
                norm_epsilon: g.epsilon,
                output_gate: *output_gate,
                stored_value_layout: head_layout(*stored_v),
                output_value_layout: head_layout(*stored_out_v),
            },
            GatedDeltaMixerWeights {
                qkv_gate: projection_pair(qkv, z)?,
                beta_alpha: projection_pair(beta, alpha)?,
                convolution: direct(conv)?,
                decay: direct(negative_exp_a)?,
                dt_bias: direct(dt_bias)?,
                norm: direct(direct_norm)?,
                output: direct(out)?,
            },
        ),
        MixerRoles::Qsa {
            query,
            gate,
            key,
            value,
            out,
            effective_q_norm,
            effective_k_norm,
            index_q,
            index_k,
            effective_index_q_norm,
            effective_index_k_norm,
        } => {
            if !same_source(query, gate)
                || query.steps()
                    != [View::InterleavedHeadHalf {
                        heads: g.query_heads,
                        width: g.key_width,
                        half: 0,
                    }]
                || gate.steps()
                    != [View::InterleavedHeadHalf {
                        heads: g.query_heads,
                        width: g.key_width,
                        half: 1,
                    }]
            {
                return Err(invalid(
                    query,
                    "Q/gate must use the same actual interleaved head projection",
                ));
            }
            HybridMixer::indexed(
                IndexedMixerConfig {
                    hidden: g.hidden,
                    query_heads: g.query_heads,
                    kv_heads: g.kv_heads,
                    head_width: g.key_width,
                    rotary_width: g.rope_width,
                    norm_epsilon: g.epsilon,
                    attention_scale: 1. / (g.key_width as f32).sqrt(),
                    token_budget: g.index_budget,
                    indexer: PooledKeyIndexerConfig {
                        hidden: g.hidden,
                        query_heads: g.index_heads,
                        head_width: g.index_width,
                        rotary_width: g.rope_width,
                        group_size: g.compression,
                        dtype: DataType::Float32,
                        norm_epsilon: g.epsilon,
                        count_layout: CompressionCountLayout::Batched,
                    },
                },
                IndexedMixerWeights {
                    query_gate: original(query),
                    key: direct(key)?,
                    value: direct(value)?,
                    output: direct(out)?,
                    query_norm: direct(effective_q_norm)?,
                    key_norm: direct(effective_k_norm)?,
                    indexer: PooledKeyIndexerWeights {
                        projection: IndexProjectionWeights::Separate {
                            query: direct(index_q)?,
                            key: direct(index_k)?,
                        },
                        query_norm: direct(effective_index_q_norm)?,
                        key_norm: direct(effective_index_k_norm)?,
                    },
                },
            )
        }
    }
}
fn ple(r: &PleRoles, g: &Geometry) -> Result<ConditionedNGram> {
    let mut lookup = NGramLookup::new(
        direct(&r.table)?,
        NGramConfig {
            size: r.size,
            heads_per_order: r.heads_per_order,
            eos_token: r.eos,
            multipliers: r.multipliers.clone(),
            head_offsets: r.head_offsets.clone(),
            head_vocab_sizes: r.head_vocab_sizes.clone(),
        },
        DataType::Float32,
    )?;
    if let Some(scale) = &r.table_scale {
        lookup = lookup.with_scale(direct(scale)?)?;
    }
    ConditionedNGram::new(
        lookup,
        ConditionedNGramWeights {
            key: direct(&r.key)?,
            value: direct(&r.value)?,
            norm_key: norm(&r.effective_norm_key)?,
            norm_query: norm(&r.effective_norm_query)?,
            norm_conv: norm(&r.effective_norm_conv)?,
            convolution: direct(&r.conv)?,
        },
        g.streams,
        g.hidden,
        g.epsilon,
    )
}
/// Construct the actual F32 trunk modules. Optional MTP roles stay explicitly
/// separate; this does not advertise an MTP or multimodal execution capability.
pub fn backbone(facts: &Qwen4ExpDefinition) -> Result<HybridBackbone> {
    let g = facts.geometry();
    let mut layers = Vec::with_capacity(g.trunk_layers);
    for layer in facts.layers().iter().filter(|l| !l.mtp) {
        layers.push(HybridLayer::new(
            geometry(g)?,
            residual(&layer.attention_residual, g)?,
            attention(&layer.mixer, g)?,
            residual(&layer.ffn_residual, g)?,
            shared(&layer.moe)?,
            layer.ple.as_ref().map(|p| ple(p, g)).transpose()?,
        )?);
    }
    if layers.len() != g.trunk_layers {
        return Err(MobiusError::InvalidArgument("GGUF hybrid trunk count differs from sealed facts; do not execute MTP layers as ordinary text blocks".into()));
    }
    HybridBackbone::new(
        geometry(g)?,
        direct(facts.embedding())?,
        layers,
        mixer(facts.head(), g)?,
    )
}

/// Construct the standalone Qwen4Exp MTP block (`blk.(stored - next)`) from an
/// admitted MTP sidecar (or full model with inline MTP layer).
pub fn mtp_block(facts: &Qwen4ExpDefinition) -> Result<crate::models::hybrid_mtp::HybridMtpBlock> {
    let g = facts.geometry();
    let mtp_roles = facts.mtp().first().ok_or_else(|| {
        MobiusError::InvalidArgument(
            "GGUF qwen4exp source does not declare any nextn MTP layer".into(),
        )
    })?;
    let layer_def = facts.layers().iter().find(|l| l.mtp).ok_or_else(|| {
        MobiusError::InvalidArgument("GGUF qwen4exp MTP layer definition missing".into())
    })?;
    let layer = HybridLayer::new(
        geometry(g)?,
        residual(&layer_def.attention_residual, g)?,
        attention(&layer_def.mixer, g)?,
        residual(&layer_def.ffn_residual, g)?,
        shared(&layer_def.moe)?,
        None,
    )?;
    let embedding_norm = GroupedRmsNorm::new(
        norm(&mtp_roles.effective_embedding_norm)?,
        g.hidden,
        g.epsilon,
        ScaleConvention::Effective,
    )?;
    let stream_norm = grouped_norm(&mtp_roles.effective_stream_norm, g)?;
    crate::models::hybrid_mtp::HybridMtpBlock::new(
        direct(facts.embedding())?,
        embedding_norm,
        stream_norm,
        linear(&mtp_roles.embedding_hidden)?,
        layer,
        mixer(&mtp_roles.head, g)?,
        linear(facts.output())?,
    )
}
