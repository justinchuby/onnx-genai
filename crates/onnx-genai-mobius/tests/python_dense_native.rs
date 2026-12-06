//! Same original GGUF bytes as the actually executed Python Mobius/NumPy oracle.
//! All inputs and golden arrays are packaged locally; no env skip/download/ORT.
use onnx_genai_mobius::gguf::{self, BuildOptions};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{KeyedWeightFile, OpenedWeightSource};
use onnx_runtime_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::{collections::BTreeMap, path::Path, sync::Arc};

#[derive(Debug)]
struct OriginalMapping;
impl ExternalMappingAdmission for OriginalMapping {
    fn reserve(
        &self,
        _: &Path,
        _: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(Box::new(()))
    }
}
#[test]
fn direct_ir_native_matches_same_python_gguf_full_logits_hidden_and_kv() {
    assert_same_python_source(
        include_bytes!("fixtures/python_llama_f32.gguf"),
        include_str!("fixtures/python_llama_f32_golden.json"),
        "original GGUF interleaved Q/K; Python split-half key cache explicitly canonicalized by oracle",
        2,
        5,
        32,
    );
}

#[test]
fn direct_ir_native_qwen2_split_half_bias_matches_same_python_gguf_all_outputs() {
    assert_same_python_source(
        include_bytes!("fixtures/qwen2_split_half_bias_f32.gguf"),
        include_str!("fixtures/qwen2_split_half_bias_f32_golden.json"),
        "original GGUF split-half Q/K; no basis permutation",
        1,
        4,
        7,
    );
}

#[test]
fn direct_ir_native_qwen3_per_head_rms_matches_same_python_gguf_all_outputs() {
    assert_same_python_source(
        include_bytes!("fixtures/qwen3_per_head_rms_f32.gguf"),
        include_str!("fixtures/qwen3_per_head_rms_f32_golden.json"),
        "original GGUF split-half Q/K with per-head RMS; no basis permutation",
        1,
        4,
        7,
    );
}

#[test]
fn direct_ir_native_gemma_effective_norm_tied_output_matches_same_python_gguf_all_outputs() {
    assert_same_python_source(
        include_bytes!("fixtures/gemma_effective_norm_f32.gguf"),
        include_str!("fixtures/gemma_effective_norm_f32_golden.json"),
        "original GGUF split-half Q/K, effective norm scales, exact sqrt lookup gain, tanh GeGLU and raw tied output",
        1,
        4,
        7,
    );
}

fn assert_same_python_source(
    bytes: &[u8],
    golden_json: &str,
    basis: &str,
    expected_kv_heads: usize,
    expected_total_tokens: usize,
    expected_vocab: usize,
) {
    let golden: serde_json::Value = serde_json::from_str(golden_json).unwrap();
    assert_eq!(golden["format"], 1);
    assert_eq!(golden["basis"], basis);
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("source.gguf"), bytes).unwrap();
    let admission = Arc::new(OriginalMapping);
    let source = OpenedWeightSource::open_confined(dir.path(), "source.gguf", "source.gguf")
        .unwrap()
        .admit_and_map(admission.clone(), || Ok(()))
        .unwrap();
    let actual_digest = source
        .digest()
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    assert_eq!(golden["source_sha256"].as_str().unwrap(), actual_digest);
    let admitted_group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let product = gguf::build(
        &admitted_group,
        BuildOptions {
            sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
            context_limit: None,
            cache_dtype: DataType::Float32,
            max_layers: 8,
            max_tensors: 256,
            max_nodes: 1024,
            max_inline_bytes: 65536,
        },
    )
    .unwrap();
    assert_eq!(product.input_vocab, expected_vocab);
    assert_eq!(product.output_vocab, expected_vocab);
    assert_eq!(
        product.decoder.kv_inputs.as_ref().unwrap().len(),
        4,
        "actual two layers with independent key/value bindings"
    );
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            product.graph,
            vec![KeyedWeightFile::gguf_source(source.clone())],
        )
        .external_weight_mapping_admission(admission)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let chunks = golden["chunks"].as_array().unwrap();
    let steps = golden["steps"].as_array().unwrap();
    assert_eq!(chunks.len(), 3);
    assert_eq!(steps.len(), 3);
    let mut offset = 0;
    let mut cache = BTreeMap::<String, Tensor>::new();
    for (step, (chunk, expected)) in chunks.iter().zip(steps).enumerate() {
        let ids = chunk
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect::<Vec<_>>();
        let token = Tensor::from_i64(&[1, ids.len()], &ids).unwrap();
        let positions = Tensor::from_i64(
            &[1, ids.len()],
            &(offset..offset + ids.len())
                .map(|v| i64::try_from(v).unwrap())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let expected = expected.as_object().unwrap();
        if step == 0 {
            for (input, output) in product
                .decoder
                .kv_inputs
                .as_ref()
                .unwrap()
                .iter()
                .zip(product.decoder.kv_outputs.as_ref().unwrap())
            {
                let mut shape = expected[output.as_str()]["shape"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|v| usize::try_from(v.as_u64().unwrap()).unwrap())
                    .collect::<Vec<_>>();
                assert_eq!(
                    shape[1], expected_kv_heads,
                    "the original Python fixture must have its declared KV head count"
                );
                assert_eq!(
                    shape[3], 8,
                    "head width avoids forward/inverse permutation coincidence at width4"
                );
                shape[2] = 0;
                cache.insert(
                    input.clone(),
                    Tensor::zeros(DataType::Float32, shape).unwrap(),
                );
            }
        }
        let mut inputs = vec![("input_ids", &token), ("position_ids", &positions)];
        inputs.extend(cache.iter().map(|(name, tensor)| (name.as_str(), tensor)));
        let names = session
            .outputs()
            .iter()
            .map(|p| p.name.clone())
            .collect::<Vec<_>>();
        let outputs = names
            .into_iter()
            .zip(session.run(&inputs).unwrap())
            .collect::<BTreeMap<_, _>>();
        assert_eq!(outputs.len(), expected.len());
        assert!(outputs.contains_key("logits") && outputs.contains_key("last_hidden_state"));
        for (name, reference) in expected {
            let output = &outputs[name];
            assert_eq!(output.dtype, DataType::Float32);
            let shape = reference["shape"]
                .as_array()
                .unwrap()
                .iter()
                .map(|v| usize::try_from(v.as_u64().unwrap()).unwrap())
                .collect::<Vec<_>>();
            assert_eq!(output.shape, shape, "step{step}/{name}");
            let expected = reference["values"].as_array().unwrap();
            let actual = output.to_vec_f32();
            assert_eq!(actual.len(), expected.len());
            for (i, (&actual, expected)) in actual.iter().zip(expected).enumerate() {
                let expected = expected.as_f64().unwrap() as f32;
                assert!(
                    actual.is_finite()
                        && expected.is_finite()
                        && (actual - expected).abs() <= 5e-5 * (1. + expected.abs()),
                    "step{step}/{name}[{i}]: Native={actual} actualPython/NumPy={expected}"
                );
            }
        }
        cache = outputs
            .into_iter()
            .filter_map(|(name, value)| {
                name.strip_prefix("present.")
                    .map(|tail| (format!("past_key_values.{tail}"), value))
            })
            .collect();
        assert_eq!(cache.len(), 4);
        offset += ids.len();
    }
    assert_eq!(offset, expected_total_tokens);
    let weights = session.initializer_store();
    let mappings = weights.retained_external_mappings().collect::<Vec<_>>();
    assert_eq!(
        mappings.len(),
        1,
        "same original GGUF backing, no independent map"
    );
    assert_eq!(mappings[0].identity(), source.mapping().identity());
    assert_eq!(
        mappings[0].bytes().as_ptr(),
        source.mapping().bytes().as_ptr()
    );
    for name in [
        "token_embd.weight",
        "blk.0.attn_q.weight",
        "blk.1.attn_k.weight",
    ] {
        let weight = weights.named_initializer(name).unwrap();
        assert_eq!(
            weights.external_mmap_provenance(weight.weight()).unwrap().0,
            source.mapping().identity()
        );
    }
    assert_eq!(
        std::fs::read_dir(dir.path()).unwrap().count(),
        1,
        "source-only direct graph must not emit ONNX/cache artifacts"
    );
}

#[test]
fn direct_ir_native_qwen3moe_matches_frozen_actual_python_source_all_eighteen_arrays() {
    assert_same_python_source(
        include_bytes!("fixtures/qwen3moe_routed_f32.gguf"),
        include_str!("fixtures/qwen3moe_routed_f32_golden.json"),
        "original GGUF split-half Q/K with per-head RMS and full-softmax top-k selected expert renormalization; no basis permutation",
        1,
        4,
        7,
    );
}
