//! Actual GGUF frontend/task and canonical declared state, Native CPU only.
#[allow(dead_code)]
mod fixture {
    include!("support/qwen4exp_mixed_fixture.rs");
}
use fixture::{MixedQwen4Fixture, TOKENS};
use onnx_genai_metadata::SequenceInputKind;
use onnx_genai_mobius::gguf::{self, BuildOptions};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::gguf_index;
use std::collections::BTreeSet;
#[path = "support/qwen4exp_native_task.rs"]
mod task;
fn options() -> BuildOptions {
    task::options()
}
fn run(path: &std::path::Path, chunks: &[usize]) -> (Vec<f32>, Vec<f32>, Vec<serde_json::Value>) {
    task::run(path, chunks, &TOKENS)
}
#[test]
fn qwen4_mixed_original_storage_task_native_whole_eos_chunks_all_states() {
    let fixture = MixedQwen4Fixture::new();
    let bytes = fixture.single_file();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("actual.gguf");
    std::fs::write(&path, &bytes).unwrap();
    let (whole_hidden, whole_logits, whole) = run(&path, &[7]);
    let (chunk_hidden, chunk_logits, chunked) = run(&path, &[2, 1, 2, 2]);
    assert!(!whole_hidden.is_empty() && !whole_logits.is_empty());
    assert_eq!(whole_hidden.len(), chunk_hidden.len());
    assert_eq!(whole_logits.len(), chunk_logits.len());
    for (a, b) in whole_hidden
        .iter()
        .zip(&chunk_hidden)
        .chain(whole_logits.iter().zip(&chunk_logits))
    {
        assert!((a - b).abs() <= 2e-4 * (1. + b.abs()), "{a} != {b}");
    }
    let index = gguf_index(&bytes, bytes.len() as u64).unwrap();
    assert!(
        bytes.len() < 8 * 1024 * 1024,
        "synthetic original source remains modest"
    );
    let formats = index
        .tensors
        .values()
        .filter_map(|t| t.packed_format)
        .collect::<BTreeSet<_>>();
    assert_eq!(
        formats,
        BTreeSet::from(["gguf:q4_k", "gguf:q8_0", "gguf:iq4_nl"])
    );
    assert!(
        index
            .tensors
            .values()
            .any(|t| t.storage.dtype == DataType::BFloat16)
    );
    assert_eq!(
        index.tensors["blk.0.ffn_gate_exps.weight"]
            .decoded_shape
            .as_deref(),
        Some(&[4, 256, 256][..])
    );
    assert_eq!(
        index.tensors["per_layer_token_embd.weight"]
            .decoded_shape
            .as_deref(),
        Some(&[8192, 128][..])
    );

    check_independent_reference(&bytes, &whole, &chunked);
    // Whole/chunk is a causal consistency control, not independent math proof.
    // The separate NumPy oracle compares every full table for EACH schedule.
    if let Some(directory) = std::env::var_os("NXRT_QWEN4_MIXED_ORACLE_EXPORT_DIR") {
        use std::io::Write;
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        let source = directory.join("synthetic-qwen4exp-mixed.gguf");
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&source)
            .unwrap()
            .write_all(&bytes)
            .unwrap();
        let document = serde_json::json!({"version":1,"synthetic":true,"source_gguf":source,"source_gguf_bytes":bytes.len(),"source_gguf_bytes_sequence":bytes,"tokens":[TOKENS],"whole":{"chunk_sizes":[7],"steps":whole},"chunked":{"chunk_sizes":[2,1,2,2],"steps":chunked}});
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(directory.join("native.json"))
            .unwrap()
            .write_all(&serde_json::to_vec_pretty(&document).unwrap())
            .unwrap();
    }
}
#[test]
fn qwen4_mixed_ai_ggml_packed_projections_and_complete_state() {
    let bytes = MixedQwen4Fixture::new().single_file();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("actual.gguf");
    std::fs::write(&path, &bytes).unwrap();
    let (_, _, whole) = task::run_with_graph(&path, &[7], &TOKENS, encode_packed_ops);
    let (_, _, chunked) = task::run_with_graph(&path, &[2, 1, 2, 2], &TOKENS, encode_packed_ops);
    check_independent_reference(&bytes, &whole, &chunked);
}

// Exercise the wire boundary on the original packed GGUF bindings. This
// fixture changes only equivalent packed operators in the generated graph.
fn encode_packed_ops(graph: &mut onnx_runtime_ir::Graph) {
    use onnx_runtime_ir::{
        Attribute, Node, ai_ggml, dequantize_packed::Format, packed_matmul::PackedMatMul,
        quantized_grouped,
    };

    let captured: std::collections::HashSet<_> = graph
        .captured_inputs_by_node()
        .into_values()
        .flatten()
        .collect();
    let mut grouped = 0;
    let mut candidates = BTreeSet::new();
    for id in graph.nodes.keys().collect::<Vec<_>>() {
        let root = graph.node(id);
        if let Ok((decoded, mut wire)) = quantized_grouped::recognize_packed(graph, root) {
            wire.op_type = ai_ggml::MUL_MAT_ID.into();
            wire.version = None;
            wire.domain = ai_ggml::DOMAIN.into();
            wire.attributes.remove("output_dtype");
            graph.replace_node(id, wire);
            candidates.extend(decoded);
            grouped += 1;
        }
    }
    for id in candidates {
        if graph.node(id).output_values().all(|output| {
            graph.uses(output).is_empty()
                && !graph.outputs.contains(&output)
                && !captured.contains(&output)
        }) {
            graph.remove_node(id);
        }
    }
    let mut dense = 0;
    for id in graph.nodes.keys().collect::<Vec<_>>() {
        if !graph.nodes.contains(id) {
            continue;
        }
        let root = graph.node(id);
        let Ok(spec) = PackedMatMul::recognize_dynamic(graph, root, &captured, |name| {
            Format::parse(name).map(Format::block)
        }) else {
            continue;
        };
        let mut wire = Node::new(
            id,
            ai_ggml::MUL_MAT,
            vec![Some(spec.activation), Some(spec.weight)],
            vec![spec.output],
        );
        wire.domain = ai_ggml::DOMAIN.into();
        wire.name.clone_from(&root.name);
        wire.attributes.extend([
            ("format".into(), Attribute::String(spec.format.into_bytes())),
            (
                "shape".into(),
                Attribute::Ints(vec![spec.n as i64, spec.k as i64]),
            ),
        ]);
        graph.replace_node(id, wire);
        for removed in spec.removed {
            graph.remove_node(removed);
        }
        dense += 1;
    }
    let mut decoded = 0;
    for id in graph.nodes.keys().collect::<Vec<_>>() {
        let node = graph.node(id);
        if node.op_type == "DequantizePacked" && node.is_default_domain() {
            let mut wire = node.clone();
            wire.op_type = ai_ggml::DEQUANTIZE.into();
            wire.domain = ai_ggml::DOMAIN.into();
            wire.version = None;
            graph.replace_node(id, wire);
            decoded += 1;
        }
    }
    graph
        .opset_imports
        .insert(ai_ggml::DOMAIN.into(), ai_ggml::VERSION);
    assert!(dense > 0, "fixture must exercise ai.ggml MulMat");
    assert!(grouped > 0, "fixture must exercise ai.ggml MulMatId");
    assert!(decoded > 0, "fixture must exercise ai.ggml Dequantize");
}

#[test]
fn qwen4_mixed_task_refuses_changed_state_precision_then_healthy_build() {
    let bytes = MixedQwen4Fixture::new().single_file();
    let index = gguf_index(&bytes, bytes.len() as u64).unwrap();
    let mut options = options();
    options.sequence_source = SequenceInputKind::InputsEmbeds;
    let error = gguf::inspect_headers(&index, options, None).err().unwrap();
    assert!(error.to_string().contains("lexical IDs"), "{error}");
    options.sequence_source = SequenceInputKind::TokenIds;
    options.cache_dtype = DataType::Float16;
    let error = gguf::inspect_headers(&index, options, None).err().unwrap();
    assert!(error.to_string().contains("F32"), "{error}");
    options.cache_dtype = DataType::Float32;
    assert!(gguf::inspect_headers(&index, options, None).is_ok());
}

fn check_independent_reference(
    bytes: &[u8],
    whole: &[serde_json::Value],
    chunked: &[serde_json::Value],
) {
    assert_eq!(
        bytes,
        include_bytes!("fixtures/qwen4_mixed/source.gguf"),
        "the independent reference must use these exact original GGUF bytes"
    );
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/qwen4_mixed/expected.json")).unwrap();
    for (schedule, actual) in [("whole", whole), ("chunked", chunked)] {
        let expected = reference[schedule].as_array().unwrap();
        assert_eq!(actual.len(), expected.len(), "{schedule} step count");
        for (step, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            assert_eq!(actual["query_start"], expected["query_start"]);
            assert_eq!(actual["query_length"], expected["query_length"]);
            let actual = actual["outputs"].as_object().unwrap();
            let expected = expected["outputs"].as_object().unwrap();
            assert_eq!(
                actual.keys().collect::<BTreeSet<_>>(),
                expected.keys().collect::<BTreeSet<_>>(),
                "{schedule}/{step} complete output inventory"
            );
            for (name, expected) in expected {
                let actual = &actual[name];
                assert_eq!(
                    actual["dtype"], expected["dtype"],
                    "{schedule}/{step}/{name} dtype"
                );
                assert_eq!(
                    actual["shape"], expected["shape"],
                    "{schedule}/{step}/{name} shape"
                );
                let a = actual["values"].as_array().unwrap();
                let b = expected["values"].as_array().unwrap();
                assert_eq!(
                    a.len(),
                    b.len(),
                    "{schedule}/{step}/{name} complete array length"
                );
                if expected["dtype"] == "I64" {
                    assert_eq!(a, b, "{schedule}/{step}/{name} exact integer history");
                } else {
                    assert_eq!(expected["dtype"], "F32");
                    for (index, (a, b)) in a.iter().zip(b).enumerate() {
                        let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
                        assert!(
                            a.is_finite()
                                && b.is_finite()
                                && (a - b).abs() <= 2e-4 * (1. + b.abs()),
                            "{schedule}/{step}/{name}[{index}] actual {a}, independent NumPy {b}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn qwen4_context_ceiling_bounds_actual_task_states_without_changing_sources() {
    let bytes = MixedQwen4Fixture::with_context(1_048_576).single_file();
    let index = gguf_index(&bytes, bytes.len() as u64).unwrap();
    let mut opts = options();
    use onnx_genai_mobius::gguf::qwen4exp_facts::{FactLimits, MixerRoles, Qwen4ExpDefinition};
    let facts = Qwen4ExpDefinition::from_index(
        &index,
        FactLimits {
            max_layers: opts.max_layers,
            max_tensors: opts.max_tensors,
            max_array_values: opts.max_tensors,
        },
    )
    .unwrap();
    let geometry = facts.geometry();
    let qsa_layers = facts
        .layers()
        .iter()
        .filter(|layer| !layer.mtp && matches!(&layer.mixer, MixerRoles::Qsa { .. }))
        .count();
    assert!(
        qsa_layers > 0,
        "fixture must exercise actual QSA KV and pooled ports"
    );
    for cap in [16, 17, 2_097_152] {
        opts.context_limit = std::num::NonZeroUsize::new(cap);
        let built = gguf::inspect_headers(&index, opts, None).unwrap();
        let effective = cap.min(geometry.context);
        assert_eq!(built.max_sequence_length(), effective);
        let mut kv_ports = 0;
        let mut pooled_ports = 0;
        for group in &built.decoder_abi().state_groups {
            for port in &group.ports {
                if group.name.ends_with(".kv") {
                    kv_ports += 1;
                    assert_eq!(port.maximum_extent, Some(effective));
                } else if group.name.ends_with(".pooled") {
                    pooled_ports += 1;
                    assert_eq!(
                        port.maximum_extent,
                        Some(effective.div_ceil(geometry.compression))
                    );
                }
            }
        }
        assert_eq!(
            kv_ports,
            2 * qsa_layers,
            "every QSA layer must expose both bounded K/V ports"
        );
        assert_eq!(
            pooled_ports, qsa_layers,
            "every QSA layer must expose its bounded pooled index table"
        );
        assert!(!built.source_bindings().is_empty());
    }
    assert_eq!(
        gguf::inspect_headers(&index, options(), None)
            .unwrap()
            .max_sequence_length(),
        1_048_576
    );
    // The same borrowed source index is unchanged throughout construction.
    assert_eq!(
        MixedQwen4Fixture::with_context(1_048_576).single_file(),
        bytes
    );
}
