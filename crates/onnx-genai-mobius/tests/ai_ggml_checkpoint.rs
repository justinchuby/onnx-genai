//! Compare a public GGUF checkpoint's packed wire graph with llama.cpp.
#[path = "support/admitted_gguf_source.rs"]
mod admitted_source;
#[path = "support/ai_ggml_wire.rs"]
mod ai_ggml_wire;

use onnx_genai_metadata::SequenceInputKind;
use onnx_genai_mobius::gguf::{self, BuildOptions};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{AdmittedGgufGroup, KeyedWeightFile};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::{collections::BTreeMap, path::Path};

#[test]
#[ignore = "requires the public SmolLM2 checkpoint and the pinned llama.cpp logits oracle"]
fn smollm2_q4_k_m_ai_ggml_logits() {
    let model_path = std::env::var_os("NXRT_AI_GGML_CHECKPOINT").expect("set the checkpoint path");
    let reference = std::fs::read(
        std::env::var_os("NXRT_AI_GGML_LLAMA_LOGITS").expect("set the llama.cpp logits path"),
    )
    .unwrap();
    let source = admitted_source::open(Path::new(&model_path));
    let admitted = AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let mut model = gguf::build(
        &admitted,
        BuildOptions {
            sequence_source: SequenceInputKind::TokenIds,
            context_limit: std::num::NonZeroUsize::new(64),
            cache_dtype: DataType::Float32,
            max_layers: 64,
            max_tensors: 2048,
            max_nodes: 16384,
            max_inline_bytes: 1024 * 1024,
        },
    )
    .unwrap();
    let vocab = model.output_vocab;
    assert_eq!(reference.len(), 3 * vocab * 4);
    let (packed_matmuls, grouped, _) = ai_ggml_wire::encode_packed_ops(&mut model.graph);
    assert_eq!(packed_matmuls, 211);
    assert_eq!(grouped, 0, "SmolLM2 uses dense feed-forward layers");
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(model.graph, vec![KeyedWeightFile::gguf_source(source)])
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let output_names = session
        .outputs()
        .iter()
        .map(|p| p.name.clone())
        .collect::<Vec<_>>();
    let mut cache = BTreeMap::new();
    for name in &output_names {
        if let Some(port) = name.strip_prefix("present.") {
            // SmolLM2-135M uses 3 KV heads of width 64 in each layer.
            cache.insert(
                format!("past_key_values.{port}"),
                Tensor::zeros(DataType::Float32, vec![1, 3, 0, 64]).unwrap(),
            );
        }
    }
    assert!(!cache.is_empty());

    let mut offset = 0;
    for (step, ids) in [&[1_i64, 100, 200][..], &[300], &[400]]
        .into_iter()
        .enumerate()
    {
        let length = ids.len();
        let tokens = Tensor::from_i64(&[1, length], ids).unwrap();
        let positions = (offset..offset + length)
            .map(|i| i as i64)
            .collect::<Vec<_>>();
        let positions = Tensor::from_i64(&[1, length], &positions).unwrap();
        let mut inputs = vec![("input_ids", &tokens), ("position_ids", &positions)];
        inputs.extend(cache.iter().map(|(name, value)| (name.as_str(), value)));
        let mut outputs = output_names
            .iter()
            .zip(session.run(&inputs).unwrap())
            .collect::<BTreeMap<_, _>>();
        let logits = outputs.remove(&"logits".to_owned()).unwrap().to_vec_f32();
        let row = &logits[logits.len() - vocab..];
        let expected = reference[step * vocab * 4..(step + 1) * vocab * 4]
            .chunks_exact(4)
            .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
            .collect::<Vec<_>>();
        let mut max_error = 0.0f32;
        let mut squared_error = 0.0f64;
        for (&actual, &reference) in row.iter().zip(&expected) {
            assert!(actual.is_finite() && reference.is_finite());
            let error = (actual - reference).abs();
            max_error = max_error.max(error);
            squared_error += f64::from(error).powi(2);
        }
        let rms = (squared_error / vocab as f64).sqrt();
        eprintln!(
            "step {step}: {packed_matmuls} packed projections, max abs {max_error:.6}, RMS {rms:.6}"
        );
        assert!(
            max_error < 0.001 && rms < 0.0001,
            "step {step}: max abs {max_error}, RMS {rms}"
        );
        for (name, tensor) in outputs {
            if let Some(port) = name.strip_prefix("present.") {
                cache.insert(format!("past_key_values.{port}"), tensor);
            }
        }
        offset += length;
    }
}
