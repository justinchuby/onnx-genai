//! GGUF input resolution into shared typed architecture builders. Selection is
//! owned here; Engine callers never dispatch on model-family names.
mod companion;
pub use companion::CompanionModelConfig;
mod dense;
mod gemma2;
mod gemma2_companion;
mod gpt2;
mod gptneox;
mod internlm2;
mod linear_rope;
mod phi2;
mod qwen2moe;
mod qwen35;
pub mod qwen4exp_facts;
pub use crate::models::decoder::BuiltModel;
mod olmo2;
mod olmoe;
mod projection;
mod stablelm;
mod starcoder2;
use crate::models::dense as model;
use crate::{MobiusError, Result};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{GgufIndex, GgufMetadataValue};

/// Coarse construction guards. No per-node credit or mutable budget owner.
#[derive(Clone, Copy, Debug)]
pub struct BuildOptions {
    pub sequence_source: onnx_genai_metadata::SequenceInputKind,
    pub context_limit: Option<std::num::NonZeroUsize>,
    pub cache_dtype: DataType,
    pub max_layers: usize,
    pub max_tensors: usize,
    pub max_nodes: usize,
    pub max_inline_bytes: usize,
}
/// Build the architecture actually declared by this admitted GGUF index.
/// Current direct production coverage is explicit dense causal LLAMA/Qwen2/Qwen3/Gemma and explicit-window StarCoder2 profiles. Other
/// Mobius architecture routes remain explicit work, not a generic fallback.
/// This convenience task entry has no companion. For caller-selected original
/// model config facts, use `resolve(index, options, Some(&config))` followed by
/// the resolved module's existing `build` method.
pub fn build(index: &GgufIndex<'_>, options: BuildOptions) -> Result<BuiltModel> {
    resolve(index, options, None)?.build(
        options.sequence_source,
        crate::builder::Limits {
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
        },
    )
}
/// A fully constructed topology, not a metadata-only architecture admission.
pub struct ResolvedDecoder {
    model: ResolvedKind,
    context_limit: Option<std::num::NonZeroUsize>,
}
enum ResolvedKind {
    Dense(Box<model::DenseDecoder>),
    Sequential(Box<crate::models::sequential_hybrid::SequentialHybrid>),
    Hybrid {
        facts: Box<qwen4exp_facts::Qwen4ExpDefinition>,
        module: Box<crate::models::hybrid::HybridBackbone>,
    },
}
impl ResolvedDecoder {
    pub fn source_context(&self) -> usize {
        match &self.model {
            ResolvedKind::Dense(module) => module.source_context(),
            ResolvedKind::Sequential(module) => module.source_context(),
            ResolvedKind::Hybrid { facts, .. } => facts.geometry().context,
        }
    }
    pub fn build(
        &self,
        sequence_source: onnx_genai_metadata::SequenceInputKind,
        limits: crate::builder::Limits,
    ) -> Result<BuiltModel> {
        let task = crate::models::decoder::TaskOptions {
            sequence_source,
            context_limit: self.context_limit,
        };
        match &self.model {
            ResolvedKind::Dense(module) => {
                model::CausalLMTask { options: task }.build(module, limits)
            }
            ResolvedKind::Sequential(module) => module.build(task, limits),
            ResolvedKind::Hybrid { facts, module } => {
                if sequence_source != onnx_genai_metadata::SequenceInputKind::TokenIds {
                    return Err(MobiusError::InvalidArgument("hybrid text task requires true token IDs; InputsEmbeds additionally needs explicit lexical IDs and actual media-position/mask producers, which this task does not declare".into()));
                }
                crate::models::hybrid_causal::HybridCausalLMTask.build(facts, module, task, limits)
            }
        }
    }
}
pub fn resolve(
    index: &GgufIndex<'_>,
    options: BuildOptions,
    companion: Option<&CompanionModelConfig>,
) -> Result<ResolvedDecoder> {
    if companion.is_some()
        && !matches!(
            index.metadata.get("general.architecture"),
            Some(GgufMetadataValue::String("gemma2"))
        )
    {
        return Err(MobiusError::InvalidArgument(format!(
            "GGUF companion model configuration {:?} is not consumed by this source frontend; omit it or select a frontend with a complete typed companion contract",
            companion.map(CompanionModelConfig::origin)
        )));
    }
    if matches!(
        index.metadata.get("general.architecture"),
        Some(GgufMetadataValue::String("qwen2moe"))
    ) {
        return Ok(ResolvedDecoder {
            model: ResolvedKind::Sequential(Box::new(qwen2moe::resolve(index, options)?)),
            context_limit: options.context_limit,
        });
    }
    if matches!(
        index.metadata.get("general.architecture"),
        Some(GgufMetadataValue::String(
            "qwen35" | "qwen35moe" | "qwen3next"
        ))
    ) {
        return Ok(ResolvedDecoder {
            model: ResolvedKind::Sequential(Box::new(qwen35::resolve(index, options)?)),
            context_limit: options.context_limit,
        });
    }
    if matches!(
        index.metadata.get("general.architecture"),
        Some(GgufMetadataValue::String("qwen4exp"))
    ) {
        if options.cache_dtype != DataType::Float32 {
            return Err(MobiusError::InvalidArgument("hybrid text task currently declares F32 KV/recurrent/convolution state; select Float32 state storage instead of silently changing its numerical contract".into()));
        }
        let facts = qwen4exp_facts::Qwen4ExpDefinition::from_index(
            index,
            qwen4exp_facts::FactLimits {
                max_layers: options.max_layers,
                max_tensors: options.max_tensors,
                max_array_values: options.max_tensors,
            },
        )?;
        let module = qwen4exp::backbone(&facts)?;
        Ok(ResolvedDecoder {
            context_limit: options.context_limit,
            model: ResolvedKind::Hybrid {
                facts: Box::new(facts),
                module: Box::new(module),
            },
        })
    } else {
        Ok(ResolvedDecoder {
            context_limit: options.context_limit,
            model: ResolvedKind::Dense(Box::new(resolve_dense(index, options, companion)?)),
        })
    }
}

/// Resolve original parameter roles once; tasks choose their sequence input separately.
fn resolve_dense(
    index: &GgufIndex<'_>,
    options: BuildOptions,
    companion: Option<&CompanionModelConfig>,
) -> Result<model::DenseDecoder> {
    match index.metadata.get("general.architecture") {
        Some(GgufMetadataValue::String("olmoe"))=>model::DenseDecoder::new(olmoe::resolve(index,options)?,options.max_inline_bytes),
        Some(GgufMetadataValue::String("internlm2")) => model::DenseDecoder::new(internlm2::resolve(index, options)?, options.max_inline_bytes),
        Some(GgufMetadataValue::String("olmo2"))=>model::DenseDecoder::new(olmo2::resolve(index,options)?,options.max_inline_bytes),
        Some(GgufMetadataValue::String("stablelm")) => { model::DenseDecoder::new(stablelm::resolve(index,options)?,options.max_inline_bytes) }
        Some(GgufMetadataValue::String("gpt2")) => {
            model::DenseDecoder::new(gpt2::resolve(index, options)?, options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String("gemma2")) => {
            model::DenseDecoder::new(gemma2::resolve(index, options, companion)?, options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String("gptneox")) => {
            model::DenseDecoder::new(gptneox::resolve(index, options)?, options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String("phi2")) => {
            model::DenseDecoder::new(phi2::resolve(index, options)?, options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String("starcoder2")) => {
            model::DenseDecoder::new(starcoder2::resolve(index, options)?, options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String("llama")) => {
            let config = dense::resolve_dense(
                index, dense::DenseProfile::Llama, options.cache_dtype, options.max_layers, options.max_tensors,
            )?;
            model::DenseDecoder::new(config, options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String("qwen2")) => {
            let config=dense::resolve_dense(index,dense::DenseProfile::Qwen2,options.cache_dtype,options.max_layers,options.max_tensors)?;
            model::DenseDecoder::new(config, options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String("qwen3")) => {
            let config = dense::resolve_dense(index, dense::DenseProfile::Qwen3,
                options.cache_dtype, options.max_layers, options.max_tensors)?;
            model::DenseDecoder::new(config, options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String("qwen3moe")) => {
            let config=dense::resolve_dense(index,dense::DenseProfile::Qwen3Moe,options.cache_dtype,options.max_layers,options.max_tensors)?;
            model::DenseDecoder::new(config,options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String("gemma")) => {
            let config = dense::resolve_dense(index, dense::DenseProfile::Gemma,
                options.cache_dtype, options.max_layers, options.max_tensors)?;
            model::DenseDecoder::new(config, options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String(architecture)) => Err(MobiusError::InvalidArgument(format!(
            "GGUF architecture {architecture:?} has no direct typed builder in this revision; implement its complete declared topology, tensor transforms and state contract rather than treating it as LLAMA"
        ))),
        _ => Err(MobiusError::InvalidArgument(
            "GGUF general.architecture must be an actual string metadata field; supply a complete model container".into(),
        )),
    }
}
/// Small source segments for the caller's existing framed identity digest.
pub fn compiler_source_inputs() -> Vec<(&'static str, &'static [u8])> {
    vec![
        ("gguf/mod.rs", include_bytes!("mod.rs")),
        ("gguf/gpt2.rs", include_bytes!("gpt2.rs")),
        ("gguf/gptneox.rs", include_bytes!("gptneox.rs")),
        ("gguf/internlm2.rs", include_bytes!("internlm2.rs")),
        ("gguf/linear_rope.rs", include_bytes!("linear_rope.rs")),
        ("gguf/qwen35.rs", include_bytes!("qwen35.rs")),
        ("gguf/qwen2moe.rs", include_bytes!("qwen2moe.rs")),
        (
            "models/sequential_hybrid.rs",
            include_bytes!("../models/sequential_hybrid.rs"),
        ),
        (
            "models/state_ports.rs",
            include_bytes!("../models/state_ports.rs"),
        ),
        (
            "nn/learned_position.rs",
            include_bytes!("../nn/learned_position.rs"),
        ),
        ("gguf/dense.rs", include_bytes!("dense.rs")),
        ("gguf/gemma2.rs", include_bytes!("gemma2.rs")),
        ("gguf/companion.rs", include_bytes!("companion.rs")),
        (
            "gguf/gemma2_companion.rs",
            include_bytes!("gemma2_companion.rs"),
        ),
        ("nn/softcap.rs", include_bytes!("../nn/softcap.rs")),
        ("gguf/starcoder2.rs", include_bytes!("starcoder2.rs")),
        ("gguf/stablelm.rs", include_bytes!("stablelm.rs")),
        ("gguf/olmo2.rs", include_bytes!("olmo2.rs")),
        ("gguf/olmoe.rs", include_bytes!("olmoe.rs")),
        ("gguf/projection.rs", include_bytes!("projection.rs")),
        (
            "nn/head_layer_norm.rs",
            include_bytes!("../nn/head_layer_norm.rs"),
        ),
        ("gguf/phi2.rs", include_bytes!("phi2.rs")),
        ("nn/projection.rs", include_bytes!("../nn/projection.rs")),
        (
            "nn/attention_window.rs",
            include_bytes!("../nn/attention_window.rs"),
        ),
        ("models/mod.rs", include_bytes!("../models/mod.rs")),
        ("models/dense.rs", include_bytes!("../models/dense.rs")),
        ("builder.rs", include_bytes!("../builder.rs")),
        ("nn.rs", include_bytes!("../nn.rs")),
        ("nn/routed.rs", include_bytes!("../nn/routed.rs")),
        ("component.rs", include_bytes!("../component.rs")),
        (
            "models/embedding.rs",
            include_bytes!("../models/embedding.rs"),
        ),
        ("gguf/qwen4exp.rs", include_bytes!("qwen4exp.rs")),
        (
            "gguf/qwen4exp_facts.rs",
            include_bytes!("qwen4exp_facts.rs"),
        ),
        ("models/decoder.rs", include_bytes!("../models/decoder.rs")),
        ("models/hybrid.rs", include_bytes!("../models/hybrid.rs")),
        (
            "models/hybrid_causal.rs",
            include_bytes!("../models/hybrid_causal.rs"),
        ),
        ("nn/ngram.rs", include_bytes!("../nn/ngram.rs")),
        (
            "nn/conditioned_ngram.rs",
            include_bytes!("../nn/conditioned_ngram.rs"),
        ),
        ("nn/stateful.rs", include_bytes!("../nn/stateful.rs")),
        (
            "nn/stream_residual.rs",
            include_bytes!("../nn/stream_residual.rs"),
        ),
        (
            "nn/projection_views.rs",
            include_bytes!("../nn/projection_views.rs"),
        ),
        ("nn/gated_delta.rs", include_bytes!("../nn/gated_delta.rs")),
        (
            "nn/gated_delta_mixer.rs",
            include_bytes!("../nn/gated_delta_mixer.rs"),
        ),
        (
            "nn/routed_shared.rs",
            include_bytes!("../nn/routed_shared.rs"),
        ),
        (
            "nn/compression_groups.rs",
            include_bytes!("../nn/compression_groups.rs"),
        ),
        (
            "nn/compression_boundaries.rs",
            include_bytes!("../nn/compression_boundaries.rs"),
        ),
        (
            "nn/pooled_key_indexer.rs",
            include_bytes!("../nn/pooled_key_indexer.rs"),
        ),
        (
            "nn/grouped_selection.rs",
            include_bytes!("../nn/grouped_selection.rs"),
        ),
        (
            "nn/rank_to_physical.rs",
            include_bytes!("../nn/rank_to_physical.rs"),
        ),
    ]
}

/// Stateless vision frontend; not a decoder or complete chat package.
pub mod clip;

mod qwen4exp;
