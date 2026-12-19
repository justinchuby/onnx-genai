//! GGUF input resolution into shared typed architecture builders. Selection is
//! owned here; Engine callers never dispatch on model-family names.
mod arcee;
pub mod audio_codec;
pub mod audio_mmproj;
pub mod causal_audio;
mod command_r;
mod companion;
mod deci;
pub mod decision;
mod deepseek2;
pub mod depthformer;
mod dsa_mhc;
mod granite;
mod jais2;
mod minicpm;
mod modern_dense;
mod modern_hybrid;
mod modern_moe;
mod mpt;
mod nemochonk;
mod package_functions;
pub use package_functions::package_gguf_functions;
mod scaled_dense;
mod source_values;
pub use companion::CompanionModelConfig;
mod dense;
pub mod dflash;
pub mod eagle3;
pub mod encoder;
mod exaone;
mod gemma2;
mod gemma2_companion;
mod gemma4;
mod gpt2;
mod gptneox;
mod internlm2;
mod lfm3;
mod linear_rope;
mod minicpm5_moe;
mod mmproj;
pub mod omni;
pub use mmproj::{MmprojFrontend, mmproj_frontend};
mod orion;
mod phi2;
mod phi3;
mod qwen;
mod qwen2moe;
mod qwen35;
pub mod qwen4exp_facts;
mod rwkv;
pub use crate::models::decoder::BuiltModel;
mod olmo;
mod olmo2;
mod olmoe;
mod projection;
mod stablelm;
mod starcoder;
mod starcoder2;
mod wavtokenizer;
use crate::models::dense as model;
pub use crate::models::hybrid_causal::{HybridExportExtras, MAX_VERIFY_TRAJECTORY_STEPS};
use crate::{MobiusError, Result};
use nxrt_ir::DataType;
use nxrt_loader::{AdmittedGgufGroup, GgufIndex, GgufMetadataValue};

/// Coarse construction guards. No per-node credit or mutable budget owner.
#[derive(Clone, Copy, Debug)]
pub struct BuildOptions {
    pub sequence_source: nxrt_metadata::SequenceInputKind,
    pub context_limit: Option<std::num::NonZeroUsize>,
    pub cache_dtype: DataType,
    pub max_layers: usize,
    pub max_tensors: usize,
    pub max_nodes: usize,
    pub max_inline_bytes: usize,
}
/// Build the stateless `encoder` and 1-layer `decoder` ONNX graphs for a GGUF
/// EAGLE-3 speculative sidecar, resolving omitted `token_embd.weight` /
/// `output.weight` zero-copy from `trunk_group`.
pub fn build_eagle3_sidecar(
    eagle3_group: &AdmittedGgufGroup<'_>,
    trunk_group: Option<&AdmittedGgufGroup<'_>>,
    options: BuildOptions,
) -> Result<crate::models::eagle3::BuiltEagle3Models> {
    let facts = eagle3::Eagle3Facts::from_indices(
        &eagle3_group.index().index,
        trunk_group.map(|g| &g.index().index),
        options.max_tensors,
    )?;
    let limits = crate::builder::Limits {
        max_nodes: options.max_nodes,
        max_inline_bytes: options.max_inline_bytes,
    };
    crate::models::eagle3::build_eagle3_models(&facts, limits, options.cache_dtype)
}

/// Build the stateless `inject` and fixed-block `draft` ONNX graphs for a
/// DFlash2 speculative sidecar GGUF, resolving shared `token_embd.weight` and
/// `output.weight` zero-copy from `trunk_group` when omitted by the sidecar.
pub fn build_dflash2_sidecar(
    dflash_group: &AdmittedGgufGroup<'_>,
    trunk_group: Option<&AdmittedGgufGroup<'_>>,
    options: BuildOptions,
) -> Result<crate::models::dflash2::BuiltDFlash2Models> {
    let facts = dflash::DFlash2Facts::from_indices(
        &dflash_group.index().index,
        trunk_group.map(|g| &g.index().index),
        options.max_layers,
        options.max_tensors,
    )?;
    let limits = crate::builder::Limits {
        max_nodes: options.max_nodes,
        max_inline_bytes: options.max_inline_bytes,
    };
    crate::models::dflash2::build_dflash2_models(&facts, limits, options.cache_dtype)
}

/// Build an executable 1-layer Qwen4Exp MTP sidecar graph from an admitted GGUF
/// (standalone `mtp-Qwen4-*.gguf` or inline `nextn_predict_layers >= 1`).
pub fn build_qwen4_mtp_sidecar(
    group: &AdmittedGgufGroup<'_>,
    options: BuildOptions,
    logits_indices_input: Option<&str>,
    prefer_fixed_qsa: bool,
    prefer_fixed_sparse_qsa: bool,
) -> Result<BuiltModel> {
    let index = &group.index().index;
    let fact_limits = qwen4exp_facts::FactLimits {
        max_layers: options.max_layers,
        max_tensors: options.max_tensors,
        max_array_values: options.max_tensors,
    };
    let has_trunk_layer0 = index.tensors.keys().any(|name| name.starts_with("blk.0."));
    let facts = if has_trunk_layer0 {
        qwen4exp_facts::Qwen4ExpDefinition::from_index(index, fact_limits)?
    } else {
        qwen4exp_facts::Qwen4ExpDefinition::mtp_sidecar_from_index(index, fact_limits)?
    };
    let block = qwen4exp::mtp_block(&facts)?;
    let limits = crate::builder::Limits {
        max_nodes: options.max_nodes,
        max_inline_bytes: options.max_inline_bytes,
    };
    let task = crate::models::decoder::TaskOptions {
        sequence_source: nxrt_metadata::SequenceInputKind::TokenIds,
        context_limit: options.context_limit,
    };
    crate::models::hybrid_mtp::HybridMtpTask.build(
        &facts,
        &block,
        task,
        limits,
        logits_indices_input,
        prefer_fixed_qsa,
        prefer_fixed_sparse_qsa,
        options.cache_dtype,
    )
}

/// Lower a standalone NemoChonk MTP sidecar to a draft decoder with
/// token IDs and normalized target hidden rows as its sequence inputs.
pub fn build_nemochonk_mtp_sidecar(
    group: &AdmittedGgufGroup<'_>,
    options: BuildOptions,
    logits_indices: Option<&str>,
) -> Result<BuiltModel> {
    let index = &group.index().index;
    if !matches!(
        index.metadata.get("general.architecture"),
        Some(nxrt_loader::GgufMetadataValue::String("nemochonk"))
    ) {
        return Err(MobiusError::InvalidArgument(
            "NemoChonk MTP requires a sidecar declaring general.architecture=nemochonk".into(),
        ));
    }
    let module = nemochonk::resolve_mtp(index, options)?;
    let mut model = module.build_mtp(
        crate::models::decoder::TaskOptions {
            sequence_source: nxrt_metadata::SequenceInputKind::TokenIds,
            context_limit: options.context_limit,
        },
        crate::builder::Limits {
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
        },
        logits_indices,
    )?;
    package_gguf_functions(&mut model.graph)?;
    Ok(model)
}

/// Validate the token and hidden-row boundary before pairing a NemoChonk
/// target with a standalone draft. Shape alone cannot identify a token table.
pub fn validate_nemochonk_mtp_pair(
    target: &nxrt_loader::GgufIndex<'_>,
    draft: &nxrt_loader::GgufIndex<'_>,
) -> Result<()> {
    nemochonk::validate_mtp_pair(target, draft)
}

/// Build the actual architecture from one canonically admitted complete source group.
/// Original payload owners, shared split encoding and scalar-role checks stay
/// coupled to this group. For no-payload graph tooling use inspect_headers.
pub fn build(group: &AdmittedGgufGroup<'_>, options: BuildOptions) -> Result<BuiltModel> {
    resolve(group, options, None)?.build(
        options.sequence_source,
        crate::builder::Limits {
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
        },
    )
}

/// Explicit opt-in graph for a decoder with declared split-half MRoPE sections.
/// The caller binds INT64 `[3, batch, tokens]` in temporal, height, width order.
/// Cache input lengths and causal visibility remain physical append order;
/// continuation positions must come from the caller's rotary cursor, not the
/// number of cached rows. The ordinary GGUF serving build does not use this API.
pub fn build_mrope(group: &AdmittedGgufGroup<'_>, options: BuildOptions) -> Result<BuiltModel> {
    build_mrope_task(group, options, None)
}

/// Build the same opt-in decoder, projecting only the query rows selected by
/// the named INT64 logits-indices input. K/V still includes every input row.
pub fn build_mrope_with_logits_indices(
    group: &AdmittedGgufGroup<'_>,
    options: BuildOptions,
    logits_indices_input: &str,
) -> Result<BuiltModel> {
    build_mrope_task(group, options, Some(logits_indices_input))
}

fn build_mrope_task(
    group: &AdmittedGgufGroup<'_>,
    options: BuildOptions,
    logits_indices_input: Option<&str>,
) -> Result<BuiltModel> {
    resolve_mrope(group, options)?.build_with_logits_indices(
        options.sequence_source,
        crate::builder::Limits {
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
        },
        logits_indices_input,
    )
}

/// Resolve the opt-in decoder over its original source. Consumers must supply
/// the three-axis tape and retain physical and rotary progress separately.
pub fn resolve_mrope(
    group: &AdmittedGgufGroup<'_>,
    options: BuildOptions,
) -> Result<ResolvedDecoder> {
    let sections = modern_dense::mrope_sections(&group.index().index)?;
    let mut model = resolve(group, options, None)?;
    let ResolvedKind::Dense(dense) = &mut model.model else {
        return Err(MobiusError::InvalidArgument(
            "GGUF multi-axis rotary task requires the resolved dense decoder".into(),
        ));
    };
    dense.set_rotary_sections(sections)?;
    Ok(model)
}
/// Structural graph inspection only, not executable source-value admission.
/// The graph remains editable IR; canonical Engine execution uses resolve(group).
pub struct HeaderInspection {
    graph: nxrt_ir::Graph,
    decoder: nxrt_metadata::DecoderAbi,
    source_bindings: Vec<crate::component::TensorBinding>,
    input_vocab: usize,
    output_vocab: usize,
    max_sequence_length: usize,
    source_context: usize,
    unvalidated_source_values: Vec<UnvalidatedSourceValue>,
}
#[derive(Clone, Debug)]
pub struct UnvalidatedSourceValue {
    pub original_key: String,
    /// The original plain F32 vector must be finite and strictly positive.
    pub elements: usize,
}
impl HeaderInspection {
    pub fn graph(&self) -> &nxrt_ir::Graph {
        &self.graph
    }
    /// Explicit header-only IR rewriting; this does not admit source values.
    pub fn graph_mut(&mut self) -> &mut nxrt_ir::Graph {
        &mut self.graph
    }
    pub fn decoder_abi(&self) -> &nxrt_metadata::DecoderAbi {
        &self.decoder
    }
    pub fn source_bindings(&self) -> &[crate::component::TensorBinding] {
        &self.source_bindings
    }
    pub fn input_vocab(&self) -> usize {
        self.input_vocab
    }
    pub fn output_vocab(&self) -> usize {
        self.output_vocab
    }
    pub fn max_sequence_length(&self) -> usize {
        self.max_sequence_length
    }
    pub fn source_context(&self) -> usize {
        self.source_context
    }
    pub fn unvalidated_source_values(&self) -> &[UnvalidatedSourceValue] {
        &self.unvalidated_source_values
    }
}
/// Build only a structural graph from complete original header facts. Numeric
/// source obligations are explicitly reported, never certified from offsets.
pub fn inspect_headers(
    index: &GgufIndex<'_>,
    options: BuildOptions,
    companion: Option<&CompanionModelConfig>,
) -> Result<HeaderInspection> {
    let topology = resolve_header_topology(index, options, companion)?;
    let source_context = topology.source_context();
    let unvalidated_source_values = topology.source_value_requirements()?;
    let built = topology.build(
        options.sequence_source,
        crate::builder::Limits {
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
        },
    )?;
    Ok(HeaderInspection {
        graph: built.graph,
        decoder: built.decoder,
        source_bindings: built.source_bindings,
        input_vocab: built.input_vocab,
        output_vocab: built.output_vocab,
        max_sequence_length: built.max_sequence_length,
        source_context,
        unvalidated_source_values,
    })
}
/// A fully constructed topology, not a metadata-only architecture admission.
pub struct ResolvedDecoder {
    model: ResolvedKind,
    context_limit: Option<std::num::NonZeroUsize>,
    graph_name: String,
    model_metadata_props: Vec<(String, String)>,
    decision: Option<decision::DecisionGgufConfig>,
}
enum ResolvedKind {
    Dense(Box<model::DenseDecoder>),
    Gemma4(Box<crate::models::gemma4::Gemma4>),
    Lfm3(Box<crate::models::lfm3::Lfm3>),
    Sequential(Box<crate::models::sequential_hybrid::SequentialHybrid>),
    Encoder(Box<crate::models::encoder::NonCausalEncoder>),
    Rwkv(Box<crate::models::rwkv::RwkvDecoder>),
    DsaMhc(Box<crate::models::dsa_mhc::DsaMhcDecoder>),
    NemoChonk(Box<crate::models::nemochonk::NemoChonk>),
    WavTokenizer(Box<crate::models::wavtokenizer::WavTokenizerDecoder>),
    Hybrid {
        facts: Box<qwen4exp_facts::Qwen4ExpDefinition>,
        module: Box<crate::models::hybrid::HybridBackbone>,
        cache_dtype: DataType,
    },
}
impl ResolvedDecoder {
    fn source_value_requirements(&self) -> Result<Vec<UnvalidatedSourceValue>> {
        let bindings = match &self.model {
            ResolvedKind::Dense(module) => module.rotary_factor_bindings(),
            ResolvedKind::Gemma4(module) => module.rotary_factors.iter().collect(),
            ResolvedKind::Lfm3(module) => vec![&module.rotary_factors],
            ResolvedKind::Sequential(_)
            | ResolvedKind::Encoder(_)
            | ResolvedKind::Rwkv(_)
            | ResolvedKind::DsaMhc(_)
            | ResolvedKind::NemoChonk(_)
            | ResolvedKind::WavTokenizer(_)
            | ResolvedKind::Hybrid { .. } => Vec::new(),
        };
        let mut requirements = std::collections::BTreeMap::new();
        for binding in bindings {
            let [elements] = binding.logical_shape.as_slice() else {
                return Err(MobiusError::InvalidArgument(format!(
                    "GGUF rotary factor {:?} must preserve its one-dimensional original role, got {:?}; correct the source shape",
                    binding.name, binding.logical_shape
                )));
            };
            if *elements == 0
                || binding.storage_dtype != DataType::Float32
                || binding.packed_format.is_some()
                || binding.storage_shape != binding.logical_shape
            {
                return Err(MobiusError::InvalidArgument(format!(
                    "GGUF rotary factor {:?} requires original plain F32 [{elements}], got storage {:?} {:?}, logical {:?}, packed {:?}; re-export a plain F32 factor vector",
                    binding.name,
                    binding.storage_dtype,
                    binding.storage_shape,
                    binding.logical_shape,
                    binding.packed_format
                )));
            }
            match requirements.insert(binding.name.clone(), *elements) {
                Some(previous) if previous != *elements => {
                    return Err(MobiusError::InvalidArgument(format!(
                        "GGUF rotary factor {:?} has conflicting consuming extents {previous} and {elements}; provide consistent original positional geometry",
                        binding.name
                    )));
                }
                _ => {}
            }
        }
        Ok(requirements
            .into_iter()
            .map(|(original_key, elements)| UnvalidatedSourceValue {
                original_key,
                elements,
            })
            .collect())
    }
    pub fn decision_config(&self) -> Option<&decision::DecisionGgufConfig> {
        self.decision.as_ref()
    }
    /// Build a prefill-only non-generative decision graph emitting calibrated
    /// `probabilities: float32 [options]` with packaged `pkg.gguf` functions.
    pub fn build_decision(
        &self,
        head: &crate::models::decision::DecisionHeadSpec,
        limits: crate::builder::Limits,
    ) -> Result<crate::models::decision::BuiltDecisionModel> {
        let mut built = match &self.model {
            ResolvedKind::Sequential(module) => {
                module.build_decision(self.context_limit, head, limits)
            }
            ResolvedKind::Dense(module) => model::CausalLMTask {
                options: crate::models::decoder::TaskOptions {
                    sequence_source: nxrt_metadata::SequenceInputKind::TokenIds,
                    context_limit: self.context_limit,
                },
            }
            .build_decision(module, head, limits),
            _ => Err(MobiusError::InvalidArgument(
                "bare GGUF decision graph construction is currently implemented for Dense and SequentialHybrid backbones".into(),
            )),
        }?;
        if !self.graph_name.is_empty() {
            built.graph.name = self.graph_name.clone();
        }
        if !self.model_metadata_props.is_empty() {
            let mut props: Vec<nxrt_ir::onnx::StringStringEntryProto> =
                built.graph.model_metadata_props.iter().cloned().collect();
            for (key, value) in &self.model_metadata_props {
                if let Some(existing) = props.iter_mut().find(|entry| entry.key == *key) {
                    existing.value = value.clone();
                } else {
                    props.push(nxrt_ir::onnx::StringStringEntryProto {
                        key: key.clone(),
                        value: value.clone(),
                    });
                }
            }
            built.graph.model_metadata_props = props.into();
        }
        package_functions::package_gguf_functions(&mut built.graph)?;
        Ok(built)
    }
    pub fn is_non_causal_encoder(&self) -> bool {
        matches!(&self.model, ResolvedKind::Encoder(_))
    }

    pub fn is_masked_diffusion(&self) -> bool {
        matches!(&self.model, ResolvedKind::Encoder(enc) if enc.is_diffusion())
    }

    pub fn has_t5_decoder(&self) -> bool {
        matches!(&self.model, ResolvedKind::Encoder(enc) if enc.has_t5_decoder())
    }

    /// Build a non-causal bidirectional encoder or masked diffusion graph with
    /// packaged `pkg.gguf` model-local functions and `ai.ggml.gguf.*` metadata.
    pub fn build_encoder(
        &self,
        limits: crate::builder::Limits,
    ) -> Result<crate::models::encoder::BuiltEncoderModel> {
        self.build_encoder_with_source(nxrt_metadata::SequenceInputKind::TokenIds, limits)
    }

    /// Build a non-causal encoder accepting either `TokenIds` or conditioned `InputsEmbeds`.
    pub fn build_encoder_with_source(
        &self,
        sequence_source: nxrt_metadata::SequenceInputKind,
        limits: crate::builder::Limits,
    ) -> Result<crate::models::encoder::BuiltEncoderModel> {
        let ResolvedKind::Encoder(enc) = &self.model else {
            return Err(MobiusError::InvalidArgument(
                "build_encoder requires a resolved non-causal encoder or masked diffusion GGUF"
                    .into(),
            ));
        };
        let mut built = enc.build_with_source(sequence_source, self.context_limit, limits)?;
        self.stamp_graph_metadata(&mut built.graph);
        package_functions::package_gguf_functions(&mut built.graph)?;
        Ok(built)
    }

    /// Build the cross-attention causal T5 decoder graph for `t5` GGUFs.
    pub fn build_t5_decoder(
        &self,
        limits: crate::builder::Limits,
    ) -> Result<crate::models::encoder::BuiltT5DecoderModel> {
        let ResolvedKind::Encoder(enc) = &self.model else {
            return Err(MobiusError::InvalidArgument(
                "build_t5_decoder requires a resolved T5 encoder-decoder GGUF".into(),
            ));
        };
        let mut built = enc.build_t5_decoder(self.context_limit, limits)?;
        self.stamp_graph_metadata(&mut built.graph);
        package_functions::package_gguf_functions(&mut built.graph)?;
        Ok(built)
    }

    fn stamp_graph_metadata(&self, graph: &mut nxrt_ir::Graph) {
        if !self.graph_name.is_empty() {
            graph.name = self.graph_name.clone();
        }
        if !self.model_metadata_props.is_empty() {
            let mut props: Vec<nxrt_ir::onnx::StringStringEntryProto> =
                graph.model_metadata_props.iter().cloned().collect();
            for (key, value) in &self.model_metadata_props {
                if let Some(existing) = props.iter_mut().find(|entry| entry.key == *key) {
                    existing.value = value.clone();
                } else {
                    props.push(nxrt_ir::onnx::StringStringEntryProto {
                        key: key.clone(),
                        value: value.clone(),
                    });
                }
            }
            graph.model_metadata_props = props.into();
        }
    }

    /// Build a `wavtokenizer-dec` audio-codec decoder graph with packaged `pkg.gguf` functions.
    pub fn build_wavtokenizer(
        &self,
        limits: crate::builder::Limits,
    ) -> Result<crate::models::wavtokenizer::BuiltWavTokenizerModel> {
        let ResolvedKind::WavTokenizer(wt) = &self.model else {
            return Err(MobiusError::InvalidArgument(
                "build_wavtokenizer requires a resolved wavtokenizer-dec GGUF".into(),
            ));
        };
        let mut built = wt.build(self.context_limit, limits)?;
        self.stamp_graph_metadata(&mut built.graph);
        package_functions::package_gguf_functions(&mut built.graph)?;
        Ok(built)
    }

    pub fn is_wavtokenizer(&self) -> bool {
        matches!(&self.model, ResolvedKind::WavTokenizer(_))
    }

    pub fn source_context(&self) -> usize {
        match &self.model {
            ResolvedKind::Dense(module) => module.source_context(),
            ResolvedKind::Gemma4(module) => module.context,
            ResolvedKind::Lfm3(module) => module.context,
            ResolvedKind::Sequential(module) => module.source_context(),
            ResolvedKind::Encoder(module) => module.source_context(),
            ResolvedKind::Rwkv(module) => module.source_context(),
            ResolvedKind::DsaMhc(module) => module.source_context(),
            ResolvedKind::NemoChonk(module) => module.source_context(),
            ResolvedKind::WavTokenizer(module) => module.source_context(),
            ResolvedKind::Hybrid { facts, .. } => facts.geometry().context,
        }
    }

    pub fn hybrid_trunk_layers(&self) -> Option<usize> {
        match &self.model {
            ResolvedKind::Hybrid { facts, .. } => Some(facts.geometry().trunk_layers),
            _ => None,
        }
    }
    pub fn build(
        &self,
        sequence_source: nxrt_metadata::SequenceInputKind,
        limits: crate::builder::Limits,
    ) -> Result<BuiltModel> {
        self.build_with_logits_indices(sequence_source, limits, None)
    }

    pub fn supports_logits_indices(&self) -> bool {
        true
    }

    /// Whether this decoder accepts an optional standard ONNX `attention_mask`
    /// (`Int64 [batch, total_tokens]`) input alongside `is_causal = 1`.
    pub fn supports_attention_mask(&self) -> bool {
        match &self.model {
            ResolvedKind::Dense(module) => module.supports_attention_mask(),
            ResolvedKind::Gemma4(module) => module.supports_attention_mask(),
            ResolvedKind::Sequential(module) => module.supports_attention_mask(),
            _ => false,
        }
    }

    /// Whether this task can produce target hidden rows without a padded verify graph.
    pub fn supports_unpadded_mtp_hidden(&self) -> bool {
        matches!(&self.model, ResolvedKind::NemoChonk(_))
    }

    /// A declared index port selects query rows before the vocabulary
    /// projection. Supply an INT64 vector of query-relative indices, in
    /// output order. The default build returns every query row.
    ///
    /// Gemma 4 decoders with KV-shared layers run those layers only on
    /// `len(indices)` contiguous rows: from the smallest requested row, or the
    /// chunk's last `len(indices)` rows when that block would overrun it.
    /// `indices` must be non-empty, `len(indices)` must not exceed the query
    /// rows, and every requested row must fall in that block. Any order,
    /// repeats and negative indices are allowed within it. A request outside
    /// the block is rejected as an out-of-range index. `last_hidden_state`
    /// then holds each requested row's final hidden state.
    pub fn build_with_logits_indices(
        &self,
        sequence_source: nxrt_metadata::SequenceInputKind,
        limits: crate::builder::Limits,
        logits_indices_input: Option<&str>,
    ) -> Result<BuiltModel> {
        self.build_with_cache_profile(sequence_source, limits, logits_indices_input, false)
    }

    /// Prefer a fixed-capacity QSA cache when all causal groups are visible.
    /// Other decoder geometries use their normal state layout.
    pub fn build_with_cache_profile(
        &self,
        sequence_source: nxrt_metadata::SequenceInputKind,
        limits: crate::builder::Limits,
        logits_indices_input: Option<&str>,
        prefer_fixed_qsa: bool,
    ) -> Result<BuiltModel> {
        self.build_with_qsa_profiles(
            sequence_source,
            limits,
            logits_indices_input,
            prefer_fixed_qsa,
            false,
        )
    }

    /// Whether the resolved model supports a `[1]` INT64 `valid_tokens` input
    /// for right-padded prefill buckets under the selected QSA profile.
    pub fn supports_valid_tokens_for_qsa(
        &self,
        prefer_fixed_qsa: bool,
        prefer_fixed_sparse_qsa: bool,
        max_inline_bytes: usize,
    ) -> bool {
        match &self.model {
            ResolvedKind::Hybrid { facts, module, .. } => {
                let g = facts.geometry();
                let context = self
                    .context_limit
                    .map_or(g.context, |limit| g.context.min(limit.get()));
                let fixed_qsa = prefer_fixed_qsa
                    && module.fixed_qsa_eligible(context)
                    && context <= max_inline_bytes / std::mem::size_of::<i64>();
                let fixed_sparse_qsa = prefer_fixed_sparse_qsa
                    && !fixed_qsa
                    && context > 0
                    && i64::try_from(context).is_ok();
                fixed_qsa || fixed_sparse_qsa
            }
            _ => false,
        }
    }

    /// Select fixed QSA state for contiguous short or sparse decoder profiles.
    pub fn build_with_qsa_profiles(
        &self,
        sequence_source: nxrt_metadata::SequenceInputKind,
        limits: crate::builder::Limits,
        logits_indices_input: Option<&str>,
        prefer_fixed_qsa: bool,
        prefer_fixed_sparse_qsa: bool,
    ) -> Result<BuiltModel> {
        self.build_with_qsa_profiles_and_valid_tokens(
            sequence_source,
            limits,
            logits_indices_input,
            None,
            prefer_fixed_qsa,
            prefer_fixed_sparse_qsa,
        )
    }

    /// Select fixed QSA state and optional right-padded prefill `valid_tokens`
    /// prefix masking for hybrid decoders.
    pub fn build_with_qsa_profiles_and_valid_tokens(
        &self,
        sequence_source: nxrt_metadata::SequenceInputKind,
        limits: crate::builder::Limits,
        logits_indices_input: Option<&str>,
        valid_tokens_input: Option<&str>,
        prefer_fixed_qsa: bool,
        prefer_fixed_sparse_qsa: bool,
    ) -> Result<BuiltModel> {
        self.build_with_hybrid_extras(
            sequence_source,
            limits,
            logits_indices_input,
            valid_tokens_input,
            prefer_fixed_qsa,
            prefer_fixed_sparse_qsa,
            HybridExportExtras::default(),
        )
    }

    /// Select fixed QSA state, optional `valid_tokens` prefix masking, and
    /// optional speculative-decoding extras (MTP pre-head hidden, DFlash2/EAGLE-3
    /// hidden layer taps, and bounded zero-replay verify step trajectories).
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_hybrid_extras(
        &self,
        sequence_source: nxrt_metadata::SequenceInputKind,
        limits: crate::builder::Limits,
        logits_indices_input: Option<&str>,
        valid_tokens_input: Option<&str>,
        prefer_fixed_qsa: bool,
        prefer_fixed_sparse_qsa: bool,
        extras: HybridExportExtras<'_>,
    ) -> Result<BuiltModel> {
        self.build_with_attention_mask_and_hybrid_extras(
            sequence_source,
            limits,
            logits_indices_input,
            None,
            valid_tokens_input,
            prefer_fixed_qsa,
            prefer_fixed_sparse_qsa,
            extras,
        )
    }

    /// Like [`Self::build_with_hybrid_extras`], also accepting an optional
    /// standard ONNX `attention_mask` (`Int64 [batch, total_tokens]`) input on
    /// models where [`Self::supports_attention_mask`] is true.
    #[allow(clippy::too_many_arguments)]
    pub fn build_with_attention_mask_and_hybrid_extras(
        &self,
        sequence_source: nxrt_metadata::SequenceInputKind,
        limits: crate::builder::Limits,
        logits_indices_input: Option<&str>,
        attention_mask_input: Option<&str>,
        valid_tokens_input: Option<&str>,
        prefer_fixed_qsa: bool,
        prefer_fixed_sparse_qsa: bool,
        extras: HybridExportExtras<'_>,
    ) -> Result<BuiltModel> {
        if logits_indices_input.is_some() && !self.supports_logits_indices() {
            return Err(MobiusError::InvalidArgument(
                "this decoder task does not declare a logits-indices input; build its full-sequence logits graph".into(),
            ));
        }
        if attention_mask_input.is_some() && !self.supports_attention_mask() {
            return Err(MobiusError::InvalidArgument(
                "this decoder task does not support an external attention_mask input".into(),
            ));
        }
        if valid_tokens_input.is_some()
            && !self.supports_valid_tokens_for_qsa(
                prefer_fixed_qsa,
                prefer_fixed_sparse_qsa,
                limits.max_inline_bytes,
            )
        {
            return Err(MobiusError::InvalidArgument(
                "this decoder task/profile does not support valid_tokens prefix masking".into(),
            ));
        }
        let task = crate::models::decoder::TaskOptions {
            sequence_source,
            context_limit: self.context_limit,
        };
        let built = match &self.model {
            ResolvedKind::Dense(module) => model::CausalLMTask { options: task }.build_with_inputs(
                module,
                limits,
                logits_indices_input,
                attention_mask_input,
            ),
            ResolvedKind::Gemma4(module) => {
                module.build_with_inputs(task, limits, logits_indices_input, attention_mask_input)
            }
            ResolvedKind::Sequential(module) => {
                module.build_with_inputs(task, limits, logits_indices_input, attention_mask_input)
            }
            ResolvedKind::Lfm3(module) => {
                use crate::models::lfm3::CacheProfile;
                let profile = if prefer_fixed_qsa {
                    CacheProfile::PreferFixed
                } else {
                    CacheProfile::Standard
                };
                module
                    .build_profile(task, limits, logits_indices_input, profile)
                    .map(|(model, _)| model)
            }
            ResolvedKind::Rwkv(module) => module.build(task, limits, logits_indices_input),
            ResolvedKind::DsaMhc(module) => module.build(task, limits, logits_indices_input),
            ResolvedKind::NemoChonk(module) => {
                module.build(task, limits, logits_indices_input, extras.export_mtp_hidden)
            }
            ResolvedKind::Encoder(_) | ResolvedKind::WavTokenizer(_) => {
                return Err(MobiusError::InvalidArgument(
                    "non-causal encoder / masked diffusion / wavtokenizer GGUF requires build_encoder() or build_wavtokenizer() rather than the causal KV-cached decoder task".into(),
                ));
            }
            ResolvedKind::Hybrid {
                facts,
                module,
                cache_dtype,
            } => {
                if sequence_source != nxrt_metadata::SequenceInputKind::TokenIds {
                    return Err(MobiusError::InvalidArgument("hybrid text task requires true token IDs; InputsEmbeds additionally needs explicit lexical IDs and actual media-position/mask producers, which this task does not declare".into()));
                }
                crate::models::hybrid_causal::HybridCausalLMTask.build_with_extras(
                    facts,
                    module,
                    task,
                    limits,
                    logits_indices_input,
                    valid_tokens_input,
                    prefer_fixed_qsa,
                    prefer_fixed_sparse_qsa,
                    *cache_dtype,
                    extras,
                )
            }
        }?;
        self.finish_decoder(built)
    }

    /// Build a single-sequence decoder with contiguous absolute positions,
    /// fixed-size replacement K/V and no padding or external mask.
    pub fn build_fixed_attention(
        &self,
        limits: crate::builder::Limits,
        indices: Option<&str>,
    ) -> Result<BuiltModel> {
        self.build_fixed_attention_with_residuals(limits, indices)
            .map(|(model, _)| model)
    }

    /// Return the post-block residual edges in source order, scoped to the returned graph.
    /// Consumers must select boundaries before optimizing or rewriting the graph.
    pub fn build_fixed_attention_with_residuals(
        &self,
        limits: crate::builder::Limits,
        indices: Option<&str>,
    ) -> Result<(BuiltModel, Vec<nxrt_ir::ValueId>)> {
        if self.decision_config().is_some() {
            return Err(MobiusError::InvalidArgument(
                "fixed attention does not support decision decoders. Use the standard cache profile".into(),
            ));
        }
        let task = model::CausalLMTask {
            options: crate::models::decoder::TaskOptions {
                sequence_source: nxrt_metadata::SequenceInputKind::TokenIds,
                context_limit: self.context_limit,
            },
        };
        let (model, edges) = match &self.model {
            ResolvedKind::Dense(module) => task.build_profile(module, limits, indices, None, true)?,
            ResolvedKind::Lfm3(module) => module.build_profile(
                task.options, limits, indices, crate::models::lfm3::CacheProfile::FixedWithResiduals,
            )?,
            _ => return Err(MobiusError::InvalidArgument(
                "this decoder cannot build fixed attention. Use the standard cache profile for this topology".into(),
            )),
        };
        Ok((self.finish_decoder(model)?, edges))
    }

    fn finish_decoder(&self, mut built: BuiltModel) -> Result<BuiltModel> {
        if !self.graph_name.is_empty() {
            built.graph.name = self.graph_name.clone();
        }
        if !self.model_metadata_props.is_empty() {
            let mut props: Vec<nxrt_ir::onnx::StringStringEntryProto> =
                built.graph.model_metadata_props.iter().cloned().collect();
            for (key, value) in &self.model_metadata_props {
                if let Some(existing) = props.iter_mut().find(|entry| entry.key == *key) {
                    existing.value = value.clone();
                } else {
                    props.push(nxrt_ir::onnx::StringStringEntryProto {
                        key: key.clone(),
                        value: value.clone(),
                    });
                }
            }
            built.graph.model_metadata_props = props.into();
        }
        package_functions::package_gguf_functions(&mut built.graph)?;
        Ok(built)
    }
}

/// Canonical `llama.cpp` `llama_ftype` display label for `general.file_type`.
pub fn gguf_file_type_name(file_type: u64) -> Option<&'static str> {
    Some(match file_type {
        0 => "ALL_F32",
        1 => "MOSTLY_F16",
        2 => "MOSTLY_Q4_0",
        3 => "MOSTLY_Q4_1",
        7 => "MOSTLY_Q8_0",
        8 => "MOSTLY_Q5_0",
        9 => "MOSTLY_Q5_1",
        10 => "MOSTLY_Q2_K",
        11 => "MOSTLY_Q3_K_S",
        12 => "MOSTLY_Q3_K_M",
        13 => "MOSTLY_Q3_K_L",
        14 => "MOSTLY_Q4_K_S",
        15 => "MOSTLY_Q4_K_M",
        16 => "MOSTLY_Q5_K_S",
        17 => "MOSTLY_Q5_K_M",
        18 => "MOSTLY_Q6_K",
        19 => "MOSTLY_IQ2_XXS",
        20 => "MOSTLY_IQ2_XS",
        21 => "MOSTLY_Q2_K_S",
        22 => "MOSTLY_IQ3_XS",
        23 => "MOSTLY_IQ3_XXS",
        24 => "MOSTLY_IQ1_S",
        25 => "MOSTLY_IQ4_NL",
        26 => "MOSTLY_IQ3_S",
        27 => "MOSTLY_IQ3_M",
        28 => "MOSTLY_IQ2_S",
        29 => "MOSTLY_IQ2_M",
        30 => "MOSTLY_IQ4_XS",
        31 => "MOSTLY_IQ1_M",
        32 => "MOSTLY_BF16",
        36 => "MOSTLY_TQ1_0",
        37 => "MOSTLY_TQ2_0",
        38 => "MOSTLY_MXFP4_MOE",
        _ => return None,
    })
}

fn format_gguf_metadata_value(value: GgufMetadataValue<'_>) -> Option<String> {
    use GgufMetadataValue as V;
    match value {
        V::Uint8(v) => Some(v.to_string()),
        V::Int8(v) => Some(v.to_string()),
        V::Uint16(v) => Some(v.to_string()),
        V::Int16(v) => Some(v.to_string()),
        V::Uint32(v) => Some(v.to_string()),
        V::Int32(v) => Some(v.to_string()),
        V::Uint64(v) => Some(v.to_string()),
        V::Int64(v) => Some(v.to_string()),
        V::Float32(v) if v.is_finite() => Some(v.to_string()),
        V::Float64(v) if v.is_finite() => Some(v.to_string()),
        V::Bool(v) => Some(v.to_string()),
        V::String(s) => Some(s.to_owned()),
        V::Array(arr) => {
            if arr.len() > 64 {
                return None;
            }
            let mut items = Vec::with_capacity(arr.len());
            for elem in arr.iter() {
                let elem = elem.ok()?;
                items.push(format_gguf_metadata_value(elem)?);
            }
            Some(items.join(","))
        }
        _ => None,
    }
}

fn gguf_uint(value: GgufMetadataValue<'_>) -> Option<u64> {
    use GgufMetadataValue as V;
    match value {
        V::Uint8(v) => Some(u64::from(v)),
        V::Uint16(v) => Some(u64::from(v)),
        V::Uint32(v) => Some(u64::from(v)),
        V::Uint64(v) => Some(v),
        V::Int8(v) => u64::try_from(v).ok(),
        V::Int16(v) => u64::try_from(v).ok(),
        V::Int32(v) => u64::try_from(v).ok(),
        V::Int64(v) => u64::try_from(v).ok(),
        _ => None,
    }
}

/// Derive a clean ONNX `GraphProto.name` identifier from GGUF metadata.
fn gguf_graph_name(index: &GgufIndex<'_>) -> String {
    if let Some(GgufMetadataValue::String(name)) = index.metadata.get("general.name") {
        let trimmed = name.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    if let Some(GgufMetadataValue::String(base)) = index.metadata.get("general.basename") {
        let trimmed = base.trim();
        if !trimmed.is_empty() {
            if let Some(GgufMetadataValue::String(size)) = index.metadata.get("general.size_label")
                && !size.trim().is_empty()
            {
                return format!("{trimmed}-{}", size.trim());
            }
            return trimmed.to_owned();
        }
    }
    if let Some(GgufMetadataValue::String(arch)) = index.metadata.get("general.architecture") {
        let trimmed = arch.trim();
        if !trimmed.is_empty() {
            return trimmed.to_owned();
        }
    }
    "model".to_owned()
}

/// Collect `ai.ggml.gguf.*` model metadata entries from GGUF `general.*` keys
/// (including `general.file_type`, `general.quantization_version`, and model
/// summary dimensions used by `llama-server` / `llama-chat` UI).
fn gguf_model_metadata_props(index: &GgufIndex<'_>) -> Vec<(String, String)> {
    let mut props = std::collections::BTreeMap::<String, String>::new();
    for (&key, &val) in &index.metadata {
        if key.starts_with("general.")
            && let Some(formatted) = format_gguf_metadata_value(val)
        {
            props.insert(format!("ai.ggml.gguf.{key}"), formatted);
        }
    }
    if let Some(&val) = index.metadata.get("general.file_type")
        && let Some(ft) = gguf_uint(val)
        && let Some(name) = gguf_file_type_name(ft)
    {
        props.insert("ai.ggml.gguf.general.file_type_name".into(), name.into());
    }
    let arch = match index.metadata.get("general.architecture") {
        Some(GgufMetadataValue::String(s)) => Some(*s),
        _ => None,
    };
    if let Some(arch) = arch {
        if let Some(&v) = index
            .metadata
            .get(format!("{arch}.context_length").as_str())
            && let Some(n) = gguf_uint(v)
        {
            props.insert("ai.ggml.gguf.n_ctx_train".into(), n.to_string());
        }
        if let Some(&v) = index
            .metadata
            .get(format!("{arch}.embedding_length").as_str())
            && let Some(n) = gguf_uint(v)
        {
            props.insert("ai.ggml.gguf.n_embd".into(), n.to_string());
        }
        if let Some(&v) = index.metadata.get(format!("{arch}.vocab_size").as_str())
            && let Some(n) = gguf_uint(v)
        {
            props.insert("ai.ggml.gguf.n_vocab".into(), n.to_string());
        }
    }
    if !props.contains_key("ai.ggml.gguf.n_vocab") {
        if let Some(GgufMetadataValue::Array(tokens)) = index.metadata.get("tokenizer.ggml.tokens")
            && !tokens.is_empty()
        {
            props.insert("ai.ggml.gguf.n_vocab".into(), tokens.len().to_string());
        } else if let Some(embd) = index.tensors.get("token_embd.weight") {
            let shape = embd.decoded_shape.as_deref().unwrap_or(&embd.storage.shape);
            if let Some(&rows) = shape.first()
                && rows > 0
            {
                props.insert("ai.ggml.gguf.n_vocab".into(), rows.to_string());
            }
        }
    }
    let mut n_params = 0u64;
    let mut total_bytes = 0u64;
    for tensor in index.tensors.values() {
        let shape = tensor
            .decoded_shape
            .as_deref()
            .unwrap_or(&tensor.storage.shape);
        let elems = shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
            .unwrap_or(0);
        n_params = n_params.saturating_add(elems);
        total_bytes = total_bytes.saturating_add(tensor.storage.bytes as u64);
    }
    if n_params > 0 {
        props.insert("ai.ggml.gguf.n_params".into(), n_params.to_string());
    }
    if total_bytes > 0 {
        props.insert("ai.ggml.gguf.size".into(), total_bytes.to_string());
    }
    props.into_iter().collect()
}
/// Resolve and admit original semantic roles from the same complete source
/// group that will back the actual graph. No independent editable header index
/// or pathname is accepted as source-value authority.
pub fn resolve(
    group: &AdmittedGgufGroup<'_>,
    options: BuildOptions,
    companion: Option<&CompanionModelConfig>,
) -> Result<ResolvedDecoder> {
    let topology = resolve_header_topology(&group.index().index, options, companion)?;
    source_values::admit(group, &topology.source_value_requirements()?)?;
    Ok(topology)
}
fn resolve_header_topology(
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
    let graph_name = gguf_graph_name(index);
    let model_metadata_props = gguf_model_metadata_props(index);
    let decision = match index.metadata.get("general.architecture") {
        Some(GgufMetadataValue::String(arch)) => decision::parse_decision_config(index, arch)?,
        _ => None,
    };
    let wrap = |model| {
        Ok(ResolvedDecoder {
            model,
            context_limit: options.context_limit,
            graph_name,
            model_metadata_props,
            decision,
        })
    };
    if let Some(GgufMetadataValue::String(arch)) = index.metadata.get("general.architecture")
        && wavtokenizer::supports(arch)
    {
        return wrap(ResolvedKind::WavTokenizer(Box::new(wavtokenizer::resolve(
            index, options,
        )?)));
    }
    if let Some(GgufMetadataValue::String(arch)) = index.metadata.get("general.architecture")
        && dsa_mhc::supports(arch)
    {
        return wrap(ResolvedKind::DsaMhc(Box::new(dsa_mhc::resolve(
            index, arch, options,
        )?)));
    }
    if matches!(
        index.metadata.get("general.architecture"),
        Some(GgufMetadataValue::String("nemochonk"))
    ) {
        return wrap(ResolvedKind::NemoChonk(Box::new(nemochonk::resolve(
            index, options,
        )?)));
    }
    if let Some(GgufMetadataValue::String(arch)) = index.metadata.get("general.architecture")
        && rwkv::supports(arch)
    {
        return wrap(ResolvedKind::Rwkv(Box::new(rwkv::resolve(
            index, arch, options,
        )?)));
    }
    if let Some(GgufMetadataValue::String(arch)) = index.metadata.get("general.architecture")
        && encoder::supports(arch)
    {
        return wrap(ResolvedKind::Encoder(Box::new(encoder::resolve(
            index, arch, options,
        )?)));
    }
    if let Some(GgufMetadataValue::String(arch)) = index.metadata.get("general.architecture")
        && deepseek2::supports(arch)
    {
        return wrap(ResolvedKind::Sequential(Box::new(deepseek2::resolve(
            index, arch, options,
        )?)));
    }
    if let Some(GgufMetadataValue::String(arch)) = index.metadata.get("general.architecture")
        && modern_hybrid::supports(arch)
    {
        return wrap(ResolvedKind::Sequential(Box::new(modern_hybrid::resolve(
            index, arch, options,
        )?)));
    }
    if matches!(
        index.metadata.get("general.architecture"),
        Some(GgufMetadataValue::String("minicpm5_moe"))
    ) {
        return wrap(ResolvedKind::Sequential(Box::new(minicpm5_moe::resolve(
            index, options,
        )?)));
    }
    if matches!(
        index.metadata.get("general.architecture"),
        Some(GgufMetadataValue::String("gemma4"))
    ) {
        return wrap(ResolvedKind::Gemma4(Box::new(gemma4::resolve(
            index, options,
        )?)));
    }
    if matches!(
        index.metadata.get("general.architecture"),
        Some(GgufMetadataValue::String("lfm3"))
    ) {
        return wrap(ResolvedKind::Lfm3(Box::new(lfm3::resolve(index, options)?)));
    }
    if matches!(
        index.metadata.get("general.architecture"),
        Some(GgufMetadataValue::String("qwen2moe"))
    ) {
        return wrap(ResolvedKind::Sequential(Box::new(qwen2moe::resolve(
            index, options,
        )?)));
    }
    if matches!(
        index.metadata.get("general.architecture"),
        Some(GgufMetadataValue::String(
            "qwen35" | "qwen35moe" | "qwen3next"
        ))
    ) {
        return wrap(ResolvedKind::Sequential(Box::new(qwen35::resolve(
            index, options,
        )?)));
    }
    if matches!(
        index.metadata.get("general.architecture"),
        Some(GgufMetadataValue::String("qwen4exp"))
    ) {
        if !matches!(
            options.cache_dtype,
            DataType::Float32 | DataType::Float16 | DataType::Float8E4M3FN
        ) {
            return Err(MobiusError::InvalidArgument(
                "hybrid text task requires F32 or fixed-capacity F16/FP8 K/V storage".into(),
            ));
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
        wrap(ResolvedKind::Hybrid {
            facts: Box::new(facts),
            module: Box::new(module),
            cache_dtype: options.cache_dtype,
        })
    } else {
        wrap(ResolvedKind::Dense(Box::new(resolve_dense(
            index, options, companion,
        )?)))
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
        Some(GgufMetadataValue::String("deci")) => model::DenseDecoder::new(deci::resolve(index, options)?, options.max_inline_bytes),
        Some(GgufMetadataValue::String("arcee")) => model::DenseDecoder::new(arcee::resolve(index, options)?, options.max_inline_bytes),
        Some(GgufMetadataValue::String("jais2")) => model::DenseDecoder::new(jais2::resolve(index, options)?, options.max_inline_bytes),
        Some(GgufMetadataValue::String("granite")) => model::DenseDecoder::new(granite::resolve(index, options)?, options.max_inline_bytes),
        Some(GgufMetadataValue::String("minicpm")) => model::DenseDecoder::new(minicpm::resolve(index, options)?, options.max_inline_bytes),
        Some(GgufMetadataValue::String("exaone")) => model::DenseDecoder::new(exaone::resolve(index, options)?, options.max_inline_bytes),
        Some(GgufMetadataValue::String("qwen")) => model::DenseDecoder::new(qwen::resolve(index, options)?, options.max_inline_bytes),
        Some(GgufMetadataValue::String("orion")) => model::DenseDecoder::new(orion::resolve(index, options)?, options.max_inline_bytes),
        Some(GgufMetadataValue::String("internlm2")) => model::DenseDecoder::new(internlm2::resolve(index, options)?, options.max_inline_bytes),
        Some(GgufMetadataValue::String("mpt")) => {
            model::DenseDecoder::new(mpt::resolve(index, options)?, options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String("command-r")) => {
            model::DenseDecoder::new(command_r::resolve(index, options)?, options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String("olmo")) => {
            model::DenseDecoder::new(olmo::resolve(index, options)?, options.max_inline_bytes)
        }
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
        Some(GgufMetadataValue::String("phi3")) => {
            model::DenseDecoder::new(phi3::resolve(index, options)?, options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String("starcoder")) => {
            model::DenseDecoder::new(starcoder::resolve(index, options)?, options.max_inline_bytes)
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
        Some(GgufMetadataValue::String(arch)) if modern_dense::supports(arch) => {
            model::DenseDecoder::new(modern_dense::resolve(index, arch, options)?, options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String(arch)) if modern_moe::supports(arch) => {
            model::DenseDecoder::new(modern_moe::resolve(index, arch, options)?, options.max_inline_bytes)
        }
        Some(GgufMetadataValue::String("gemma3n")) => Err(MobiusError::InvalidArgument(
            "GGUF architecture \"gemma3n\" is not compatible with the standard Gemma 3 dense builder (it requires AltUp, Laurel, per-layer embeddings, and KV-cache sharing); use a Gemma 3 dense GGUF or add a dedicated Gemma 3n builder".into(),
        )),
        Some(GgufMetadataValue::String(architecture)) => Err(MobiusError::InvalidArgument(format!(
            "GGUF architecture {architecture:?} has no direct typed builder in this revision; implement its complete declared topology, tensor transforms and state contract rather than treating it as LLAMA"
        ))),
        _ => Err(MobiusError::InvalidArgument(
            "GGUF general.architecture must be an actual string metadata field; supply a complete model container".into(),
        )),
    }
}
/// Stateless vision frontend; not a decoder or complete chat package.
pub mod clip;

mod qwen4exp;
