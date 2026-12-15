//! Compare a public GGUF checkpoint's packed wire graph with llama.cpp.
#[path = "support/admitted_gguf_source.rs"]
mod admitted_source;
#[path = "support/ai_ggml_wire.rs"]
mod ai_ggml_wire;

use onnx_genai_metadata::SequenceInputKind;
use onnx_genai_mobius::gguf::{self, BuildOptions};
use onnx_runtime_ep_cpu::CpuExecutionProvider;
use onnx_runtime_ir::graph_rewrite::{OptimizationPass, PassContext};
use onnx_runtime_ir::{DataType, Graph, ai_ggml, quantized_grouped};
use onnx_runtime_loader::{AdmittedGgufGroup, KeyedWeightFile};
use onnx_runtime_optimizer::quantized_grouped::PackedGroupedSwiGluFusion;
use onnx_runtime_session::{DevicePreference, InferenceSession, PluginExecutionProvider, Tensor};
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
    sync::Arc,
};

#[test]
#[ignore = "requires the public SmolLM2 checkpoint and the pinned llama.cpp logits oracle"]
fn smollm2_q4_k_m_ai_ggml_logits() {
    compare_checkpoint(
        "NXRT_AI_GGML_CHECKPOINT",
        "NXRT_AI_GGML_LLAMA_LOGITS",
        [3, 64],
        (211, 0),
        None,
    );
}

#[test]
#[ignore = "requires the public Huihui MoE checkpoint and the pinned llama.cpp logits oracle"]
fn huihui_moe_q4_k_m_ai_ggml_logits() {
    compare_checkpoint(
        "NXRT_AI_GGML_MOE_CHECKPOINT",
        "NXRT_AI_GGML_MOE_LLAMA_LOGITS",
        [8, 128],
        (113, 84),
        None,
    );
}

#[test]
#[ignore = "requires the public Huihui MoE checkpoint, llama.cpp logits and Drift Metal"]
fn huihui_moe_q4_k_m_ai_ggml_fused_metal_logits() {
    compare_fused_experts(
        "NXRT_AI_GGML_MOE_CHECKPOINT",
        "NXRT_AI_GGML_MOE_LLAMA_LOGITS",
        1,
    );
}

#[test]
#[ignore = "requires the Huihui MoE top-2 variant, llama.cpp logits and Drift Metal"]
fn huihui_moe_top2_ai_ggml_fused_metal_logits() {
    compare_fused_experts(
        "NXRT_AI_GGML_MOE_TOP2_CHECKPOINT",
        "NXRT_AI_GGML_MOE_TOP2_LLAMA_LOGITS",
        2,
    );
}

fn compare_fused_experts(checkpoint_env: &str, reference_env: &str, selections: usize) {
    let plugin = PathBuf::from(
        std::env::var_os("NXRT_ML_DRIFT_TEST_PLUGIN").expect("set the Drift plugin path"),
    );
    for fusion in [
        quantized_grouped::PACKED_EXPERT_MLP_OP,
        quantized_grouped::PACKED_SWIGLU_OP,
    ] {
        let provider = PluginExecutionProvider::new(
            onnx_runtime_session::plugin_interop::NativePluginSpec::host(
                plugin.clone(),
                Some("ml_drift:metal".into()),
                "ml_drift",
                "metal",
                Default::default(),
                onnx_runtime_session::plugin_interop::HostPluginPlacement::AllowCpuFallback,
            )
            .unwrap(),
            Arc::new(CpuExecutionProvider::new().unwrap()),
        )
        .unwrap();
        let grouped = if fusion == quantized_grouped::PACKED_EXPERT_MLP_OP {
            0
        } else {
            28
        };
        compare_checkpoint(
            checkpoint_env,
            reference_env,
            [8, 128],
            (113, grouped),
            Some((provider, fusion, selections)),
        );
    }
}

fn encode_fused_experts(graph: &mut Graph, fusion: &str, selections: usize) -> Option<String> {
    let accepts: fn(&onnx_runtime_ir::Node) -> bool =
        if fusion == quantized_grouped::PACKED_EXPERT_MLP_OP {
            |node| node.op_type == quantized_grouped::PACKED_EXPERT_MLP_OP
        } else {
            |node| node.op_type == quantized_grouped::PACKED_SWIGLU_OP
        };
    PackedGroupedSwiGluFusion::selecting(accepts)
        .run(graph, &PassContext::new())
        .unwrap();
    let mut fused = 0;
    let mut coefficients = None;
    for mut node in graph.nodes_mut() {
        if node.domain() == onnx_runtime_ir::RUNTIME_DOMAIN && node.op_type == fusion {
            node.set_domain(ai_ggml::DOMAIN);
            node.set_op_type(if fusion == quantized_grouped::PACKED_EXPERT_MLP_OP {
                assert_eq!(
                    node.attr("mixture_selections")
                        .and_then(onnx_runtime_ir::Attribute::as_int),
                    Some(selections as i64),
                    "fuse the weighted mixture with the requested expert count"
                );
                if selections > 1 && coefficients.is_none() {
                    coefficients = node.inputs()[5];
                }
                ai_ggml::PACKED_EXPERT_MLP
            } else {
                ai_ggml::MUL_MAT_ID_SWIGLU
            });
            node.set_version(None);
            node.attributes_mut().remove("output_dtype");
            fused += 1;
        }
    }
    assert_eq!(fused, 28, "expect one {fusion} for each expert layer");
    coefficients.map(|value| {
        graph.add_output(value);
        graph
            .value(value)
            .name
            .clone()
            .expect("mixture coefficients have an output name")
    })
}

fn compare_checkpoint(
    checkpoint_env: &str,
    reference_env: &str,
    [kv_heads, head_width]: [usize; 2],
    expected_packed_ops: (usize, usize),
    metal: Option<(PluginExecutionProvider, &str, usize)>,
) {
    let model_path = std::env::var_os(checkpoint_env).expect(checkpoint_env);
    let reference = std::fs::read(std::env::var_os(reference_env).expect(reference_env)).unwrap();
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
    let coefficients = metal.as_ref().and_then(|(_, fusion, selections)| {
        eprintln!("Metal: 28 {fusion} nodes, top-{selections}");
        encode_fused_experts(&mut model.graph, fusion, *selections)
    });
    let (packed_matmuls, grouped, _) = ai_ggml_wire::encode_packed_ops(&mut model.graph);
    assert_eq!((packed_matmuls, grouped), expected_packed_ops);
    let builder = InferenceSession::builder()
        .model_graph_with_keyed_weights(model.graph, vec![KeyedWeightFile::gguf_source(source)])
        .option("optimization", "none");
    let fusion = metal.as_ref().map(|(_, op, _)| *op);
    let builder = match metal {
        Some((provider, _, _)) => builder.execution_provider(Arc::new(provider)),
        None => builder.device(DevicePreference::Cpu),
    };
    let mut session = builder.build().unwrap();
    if let Some(fusion) = fusion {
        let metal_experts = session
            .graph()
            .nodes()
            .values()
            .filter_map(onnx_runtime_session::plugin_interop::plugin_shape_graph)
            .flat_map(|region| region.nodes().values())
            .filter(|node| {
                node.domain() == onnx_runtime_ir::RUNTIME_DOMAIN && node.op_type == fusion
            })
            .count();
        assert_eq!(metal_experts, 28, "Drift must compile every {fusion} node");
    }
    let output_names = session
        .outputs()
        .iter()
        .map(|p| p.name.clone())
        .collect::<Vec<_>>();
    let mut cache = BTreeMap::new();
    for name in &output_names {
        if let Some(port) = name.strip_prefix("present.") {
            cache.insert(
                format!("past_key_values.{port}"),
                Tensor::zeros(DataType::Float32, vec![1, kv_heads, 0, head_width]).unwrap(),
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
        if let Some(name) = &coefficients {
            let weights = outputs.remove(name).unwrap();
            assert_eq!(weights.shape, [length, 2]);
            for pair in weights.to_vec_f32().chunks_exact(2) {
                assert!(pair[0] > pair[1] && pair[1] > 0., "{pair:?}");
                assert!((pair[0] + pair[1] - 1.).abs() < 1e-6, "{pair:?}");
            }
        }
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
            "step {step}: {packed_matmuls} dense and {grouped} grouped packed projections, max abs {max_error:.6}, RMS {rms:.6}"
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
