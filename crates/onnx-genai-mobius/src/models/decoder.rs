//! Actual task graph and its canonical decoder contract, shared by topology families.
use crate::{Result, component::TensorBinding};
use onnx_runtime_ir::Graph;
/// Task construction choices independent of original model facts and weights.
#[derive(Clone, Copy, Debug)]
pub struct TaskOptions {
    pub sequence_source: onnx_genai_metadata::SequenceInputKind,
    pub context_limit: Option<std::num::NonZeroUsize>,
}
impl TaskOptions {
    pub fn effective_context(self, source_context: usize) -> usize {
        self.context_limit
            .map_or(source_context, |cap| source_context.min(cap.get()))
    }
}
impl Default for TaskOptions {
    fn default() -> Self {
        Self {
            sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
            context_limit: None,
        }
    }
}
pub struct BuiltModel {
    pub input_embedding: TensorBinding,
    pub decoder: onnx_genai_metadata::DecoderAbi,
    pub graph: Graph,
    pub source_bindings: Vec<TensorBinding>,
    pub input_vocab: usize,
    pub output_vocab: usize,
    pub max_sequence_length: usize,
}
impl BuiltModel {
    /// Actual graph ports are authoritative; no ONNX serialization is involved.
    pub fn graph_info(&self) -> Result<crate::ModelGraphInfo> {
        crate::io::model_graph_info(&self.graph)
    }
    pub fn decoder_abi(&self) -> onnx_genai_metadata::DecoderAbi {
        self.decoder.clone()
    }
    /// Tokenizer artifacts, actual resolved special tokens and source labels are
    /// supplied separately by the Engine's prepared tokenizer/source product.
    pub fn metadata_facts(&self) -> serde_json::Map<String, serde_json::Value> {
        serde_json::Map::from_iter([
            (
                "schema_version".into(),
                serde_json::json!(onnx_genai_metadata::SUPPORTED_SCHEMA_VERSION.to_string()),
            ),
            (
                "model".into(),
                serde_json::json!({"max_sequence_length":self.max_sequence_length,"vocab_size":self.output_vocab}),
            ),
        ])
    }
}

pub(crate) fn head_major_decoder_abi(
    sequence_source: onnx_genai_metadata::SequenceInputKind,
    cache_bindings: &[onnx_genai_metadata::DecoderStatePort],
) -> onnx_genai_metadata::DecoderAbi {
    use onnx_genai_metadata::{
        DecoderAbi, KvCacheLayout, KvNamedLayout, SequenceInputKind, StateAliasing,
    };
    DecoderAbi {
        sequence_source: Some(sequence_source),
        token_input: (sequence_source == SequenceInputKind::TokenIds).then(|| "input_ids".into()),
        inputs_embeds_input: (sequence_source == SequenceInputKind::InputsEmbeds)
            .then(|| "inputs_embeds".into()),
        position_ids_input: Some("position_ids".into()),
        logits_output: Some("logits".into()),
        hidden_output: Some("last_hidden_state".into()),
        kv_layout: Some(KvCacheLayout::Named(KvNamedLayout::HeadMajorBnsh)),
        kv_inputs: Some(
            cache_bindings
                .iter()
                .map(|port| port.input.clone())
                .collect(),
        ),
        kv_outputs: Some(
            cache_bindings
                .iter()
                .map(|port| port.output.clone())
                .collect(),
        ),
        aliasing: Some(StateAliasing::Forbidden),
        state_groups: if cache_bindings.is_empty() {
            Vec::new()
        } else {
            let mut group =
                super::state_ports::group("decoder_kv".into(), cache_bindings.to_vec(), true);
            // Match the existing canonical raw-Dense fallback, while retaining
            // explicit original layer ordinals and actual typed port contracts.
            group.update = None;
            group.reuse = onnx_genai_metadata::StateReuse {
                prefix_reusable: true,
                evictable_prefix: true,
            };
            vec![group]
        },
        ..DecoderAbi::default()
    }
}
