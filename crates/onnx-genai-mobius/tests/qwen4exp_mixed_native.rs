//! Actual GGUF frontend/task and canonical declared state, Native CPU only.
#[allow(dead_code)]
mod fixture {
    include!("support/qwen4exp_mixed_fixture.rs");
}
use fixture::{MixedQwen4Fixture, TOKENS};
use onnx_genai_metadata::{
    ComponentImplementation, DecoderAbi, LiteralValue, ScalarValue, SequenceInputKind, StateUpdate,
    TensorDimension, TokenFacts,
};
use onnx_genai_mobius::{
    gguf::{self, BuildOptions},
    metadata,
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{KeyedWeightFile, gguf_index};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::collections::{BTreeMap, BTreeSet};
fn options() -> BuildOptions {
    BuildOptions {
        sequence_source: SequenceInputKind::TokenIds,
        cache_dtype: DataType::Float32,
        max_layers: 8,
        max_tensors: 1024,
        max_nodes: 16384,
        max_inline_bytes: 1024 * 1024,
    }
}
fn seed(abi: &DecoderAbi) -> BTreeMap<String, Tensor> {
    abi.state_groups
        .iter()
        .flat_map(|g| g.ports.iter())
        .map(|p| {
            let init = p.initializer.as_ref().expect("actual task seed");
            let shape = init
                .contract
                .shape
                .iter()
                .map(|d| match d {
                    TensorDimension::Fixed(n) => usize::try_from(*n).unwrap(),
                    _ => panic!("initial state shape must be concrete"),
                })
                .collect::<Vec<_>>();
            let count = shape.iter().product();
            let value = match &init.value {
                LiteralValue::Scalar(v) => v,
                _ => panic!("task emits scalar-filled seeds"),
            };
            let tensor = match value {
                ScalarValue::Integer(v) => Tensor::from_i64(&shape, &vec![*v; count]).unwrap(),
                ScalarValue::Float(v) => Tensor::from_f32(&shape, &vec![*v as f32; count]).unwrap(),
                _ => panic!("unexpected task seed"),
            };
            (p.input.clone(), tensor)
        })
        .collect()
}
fn tensor_json(t: &Tensor) -> serde_json::Value {
    if t.dtype == DataType::Int64 {
        serde_json::json!({"dtype":"I64","shape":t.shape,"values":t.to_vec_i64()})
    } else {
        serde_json::json!({"dtype":"F32","shape":t.shape,"values":t.to_vec_f32()})
    }
}
fn run(path: &std::path::Path, chunks: &[usize]) -> (Vec<f32>, Vec<f32>, Vec<serde_json::Value>) {
    let bytes = std::fs::read(path).unwrap();
    let index = gguf_index(&bytes, bytes.len() as u64).unwrap();
    let built = gguf::build(&index, options()).unwrap();
    let hidden_width = built.input_embedding.logical_shape[1];
    let output_vocab = built.output_vocab;
    assert!(hidden_width > 0 && output_vocab > 0);
    let compression = match index
        .metadata
        .get("qwen4exp.attention.compress_ratios")
        .unwrap()
    {
        onnx_runtime_loader::GgufMetadataValue::Array(values) => values
            .iter()
            .map(|v| match v.unwrap() {
                onnx_runtime_loader::GgufMetadataValue::Uint32(n) => n as usize,
                other => panic!(
                    "fixture compression array must retain its actual U32 wire type: {other:?}"
                ),
            })
            .find(|&n| n > 0)
            .unwrap(),
        other => panic!("fixture needs its actual per-layer compression array: {other:?}"),
    };
    let abi = built.decoder_abi();
    let facts = TokenFacts {
        eos_token_id: vec![2],
        ..TokenFacts::default()
    };
    let product = metadata::decoder_metadata(
        abi.clone(),
        0,
        &built.graph_info().unwrap(),
        ComponentImplementation::Graph,
        built.metadata_facts(),
        &facts,
    )
    .unwrap();
    assert!(product.document()["pipeline"]["workflow"]["state"].is_object());
    let mut current = seed(&abi);
    let lexical = abi
        .state_groups
        .iter()
        .flat_map(|g| g.ports.iter())
        .find(|p| p.input.ends_with("ple_tokens"))
        .unwrap();
    assert_eq!(
        current[&lexical.input].to_vec_i64(),
        vec![2, 2],
        "actual EOS seed must not become zeros"
    );
    assert_eq!(
        abi.state_groups
            .iter()
            .filter(|g| g.update == Some(StateUpdate::Append))
            .count(),
        1
    );
    assert!(abi.state_groups.iter().any(|g| {
        g.ports
            .iter()
            .any(|p| p.input.ends_with("pooled") && p.maximum_extent == Some(16))
    }));
    let pairs = abi
        .state_groups
        .iter()
        .flat_map(|g| g.ports.iter())
        .map(|p| (p.output.clone(), p.input.clone()))
        .collect::<BTreeMap<_, _>>();
    let state_ports = abi
        .state_groups
        .iter()
        .flat_map(|g| g.ports.iter())
        .collect::<Vec<_>>();
    assert_eq!(
        state_ports.len(),
        8,
        "fixture has exactly eight actual state ports"
    );
    assert_eq!(
        pairs.len(),
        state_ports.len(),
        "state output aliases must be unique"
    );
    assert_eq!(
        current.len(),
        state_ports.len(),
        "state input aliases must be unique"
    );
    let expected_names = pairs
        .keys()
        .cloned()
        .chain(["logits".into(), "last_hidden_state".into()])
        .collect::<BTreeSet<_>>();
    let output_names = built
        .graph
        .outputs
        .iter()
        .map(|id| built.graph.value(*id).name.clone().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(
        output_names.len(),
        expected_names.len(),
        "all graph outputs appear exactly once"
    );
    assert_eq!(
        output_names.iter().cloned().collect::<BTreeSet<_>>(),
        expected_names
    );
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(built.graph, vec![KeyedWeightFile::gguf(path)])
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let mut start = 0;
    let mut hidden = Vec::new();
    let mut logits = Vec::new();
    let mut steps = Vec::new();
    for &length in chunks {
        let ids = Tensor::from_i64(&[1, length], &TOKENS[start..start + length]).unwrap();
        let positions = Tensor::from_i64(
            &[1, length],
            &(start..start + length)
                .map(|p| p as i64)
                .collect::<Vec<_>>(),
        )
        .unwrap();
        let mut input = vec![("input_ids", &ids), ("position_ids", &positions)];
        input.extend(current.iter().map(|(name, value)| (name.as_str(), value)));
        let outputs = session.run(&input).unwrap();
        assert_eq!(
            outputs.len(),
            output_names.len(),
            "Native output count must match all declared ports before zip"
        );
        let mut observed = serde_json::Map::new();
        let mut updated_states = BTreeSet::new();
        for (name, value) in output_names.iter().zip(outputs) {
            let alias = if name == "last_hidden_state" {
                "hidden"
            } else if name == "logits" {
                "logits"
            } else if name.ends_with("gdn_conv") {
                "gconv"
            } else if name.ends_with("gdn_recurrent") {
                "grecurrent"
            } else if name.ends_with("ple_tokens") {
                "ple_tokens"
            } else if name.ends_with("ple_conv") {
                "ple_conv"
            } else if name.ends_with("key") {
                "key"
            } else if name.ends_with("value") {
                "value"
            } else if name.ends_with("pooled") {
                "pooled"
            } else if name.ends_with("tail") {
                "tail"
            } else {
                panic!("unmapped actual output {name}")
            };
            assert!(
                observed.insert(alias.into(), tensor_json(&value)).is_none(),
                "normalized observation alias {alias} repeats"
            );
            if name == "last_hidden_state" {
                assert_eq!(value.shape, &[1, length, hidden_width]);
                let values = value.to_vec_f32();
                assert_eq!(values.len(), length * hidden_width);
                hidden.extend(values);
            } else if name == "logits" {
                assert_eq!(value.shape, &[1, length, output_vocab]);
                let values = value.to_vec_f32();
                assert_eq!(values.len(), length * output_vocab);
                logits.extend(values);
            }
            if let Some(input) = pairs.get(name) {
                let port = state_ports.iter().find(|p| p.output == *name).unwrap();
                let wanted = port
                    .contract
                    .shape
                    .iter()
                    .map(|d| match d {
                        TensorDimension::Fixed(n) => usize::try_from(*n).unwrap(),
                        TensorDimension::Symbol(n) if n == "past_tokens" => start + length,
                        TensorDimension::Symbol(n) if n == "pooled_groups" => {
                            (start + length).div_ceil(compression)
                        }
                        other => panic!("unexpected fixture state extent {other:?}"),
                    })
                    .collect::<Vec<_>>();
                assert_eq!(
                    value.shape,
                    wanted.as_slice(),
                    "state port {name} full shape"
                );
                let numel = wanted.iter().product::<usize>();
                if port.contract.dtype == "int64" {
                    assert_eq!(value.dtype, DataType::Int64);
                    assert_eq!(value.to_vec_i64().len(), numel);
                } else {
                    assert_eq!(port.contract.dtype, "float32");
                    assert_eq!(value.dtype, DataType::Float32);
                    let values = value.to_vec_f32();
                    assert_eq!(values.len(), numel);
                    assert!(
                        values.iter().all(|v| v.is_finite()),
                        "state port {name} must expose finite full data"
                    );
                }
                assert!(updated_states.insert(input.clone()));
                current.insert(input.clone(), value);
            }
        }
        assert_eq!(
            updated_states,
            current.keys().cloned().collect::<BTreeSet<_>>(),
            "every actual state must be updated once"
        );
        assert_eq!(observed.len(), state_ports.len() + 2);
        steps.push(
            serde_json::json!({"query_start":start,"query_length":length,"outputs":observed}),
        );
        start += length;
    }
    assert_eq!(start, TOKENS.len());
    assert_eq!(hidden.len(), TOKENS.len() * hidden_width);
    assert_eq!(logits.len(), TOKENS.len() * output_vocab);
    assert!(!hidden.is_empty() && !logits.is_empty());
    (hidden, logits, steps)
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
fn qwen4_mixed_task_refuses_changed_state_precision_then_healthy_build() {
    let bytes = MixedQwen4Fixture::new().single_file();
    let index = gguf_index(&bytes, bytes.len() as u64).unwrap();
    let mut options = options();
    options.sequence_source = SequenceInputKind::InputsEmbeds;
    let error = gguf::build(&index, options).err().unwrap();
    assert!(error.to_string().contains("lexical IDs"), "{error}");
    options.sequence_source = SequenceInputKind::TokenIds;
    options.cache_dtype = DataType::Float16;
    let error = gguf::build(&index, options).err().unwrap();
    assert!(error.to_string().contains("F32"), "{error}");
    options.cache_dtype = DataType::Float32;
    assert!(gguf::build(&index, options).is_ok());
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
