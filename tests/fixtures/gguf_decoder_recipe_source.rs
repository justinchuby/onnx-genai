// Legacy direct-recipe fixture source; production-route tests use bare source instead.
use onnx_genai_mobius::graph_recipe::{
    LLAMA_DENSE_GRAPH_RECIPE,
    gguf_facts::{FactLimits, FactSelection, gguf_graph_facts},
    render_graph_recipe_into,
};
use onnx_runtime_loader::{gguf_index, proto::textproto_to_binary};
use serde_json::json;
use std::num::NonZeroU64;
impl Fixture {
    pub fn model(&self, factors: bool, cache_dtype: i32) -> (Vec<u8>, Vec<u8>) {
        let heads = self
            .head_dims
            .iter()
            .map(|&d| (self.hidden / d) as u32)
            .collect::<Vec<_>>();
        let mut array = 4u32.to_le_bytes().to_vec();
        array.extend((heads.len() as u64).to_le_bytes());
        for h in heads {
            array.extend(h.to_le_bytes());
        }
        let mut facts = vec![
            ("general.architecture".into(), 8, wire::string("llama")),
            (
                "llama.block_count".into(),
                4,
                (self.head_dims.len() as u32).to_le_bytes().to_vec(),
            ),
            (
                "llama.embedding_length".into(),
                4,
                (self.hidden as u32).to_le_bytes().to_vec(),
            ),
            ("llama.attention.head_count".into(), 9, array),
            (
                "llama.attention.head_count_kv".into(),
                4,
                1u32.to_le_bytes().to_vec(),
            ),
            (
                "llama.attention.layer_norm_rms_epsilon".into(),
                6,
                0.00001f32.to_le_bytes().to_vec(),
            ),
        ];
        if self.wire.iter().any(|row| row.1 == 2) {
            facts.push((
                "general.quantization_version".into(),
                4,
                2u32.to_le_bytes().to_vec(),
            ));
        }
        let mut tensors = self.wire.clone();
        if factors {
            assert!(self.head_dims.iter().all(|&d| d == 2));
            tensors.push((
                "rope_freqs.weight".into(),
                0,
                vec![1],
                2f32.to_le_bytes().to_vec(),
            ));
        }
        let container = wire::container(&facts, &tensors);
        let index = gguf_index(&container, container.len() as u64).unwrap();
        let metadata = index
            .metadata
            .keys()
            .map(|&key| FactSelection {
                key,
                required: true,
            })
            .collect::<Vec<_>>();
        let tensors = index
            .tensors
            .keys()
            .map(|key| FactSelection {
                key,
                required: true,
            })
            .collect::<Vec<_>>();
        let mut facts = gguf_graph_facts(
            &index,
            &metadata,
            &tensors,
            FactLimits {
                max_values: 10_000,
                max_text_bytes: 100_000,
            },
        )
        .unwrap();
        facts["policy"] = json!({"cache_dtype":cache_dtype});
        let mut scratch = vec![0; 256 * 1024];
        let len = render_graph_recipe_into(
            LLAMA_DENSE_GRAPH_RECIPE,
            &facts,
            NonZeroU64::new(1_000_000).unwrap(),
            &mut scratch,
        )
        .unwrap();
        let binary = textproto_to_binary(
            std::str::from_utf8(&scratch[..len]).unwrap(),
            &onnx_runtime_loader::OnnxLoadLimits::default(),
        )
        .unwrap();
        (container, binary)
    }
}
