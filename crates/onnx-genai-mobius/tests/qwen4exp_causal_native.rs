//! Actual GGUF frontend/task and canonical declared state, Native CPU only.
#[allow(dead_code)]
mod fixture {
    include!("support/qwen4exp_fixture.rs");
}
use fixture::{SyntheticQwen4Fixture, TOKENS};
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

#[path = "support/fixed_capacity_pair.rs"]
mod fixed_capacity_pair;

#[test]
fn fixed_capacity_producer_qualification() {
    let dir = tempfile::tempdir().unwrap();
    fixed_capacity_pair::check_profile_and_geometry(dir.path());
}

fn options() -> BuildOptions {
    BuildOptions {
        sequence_source: SequenceInputKind::TokenIds,
        context_limit: None,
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
                ScalarValue::Float(v) if p.contract.dtype == "float16" => {
                    assert_eq!(*v, 0.0);
                    Tensor::from_raw(DataType::Float16, shape, &vec![0; count * 2]).unwrap()
                }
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
    } else if t.dtype == DataType::Float16 {
        let bits = t
            .as_bytes()
            .chunks_exact(2)
            .map(|word| u16::from_le_bytes([word[0], word[1]]))
            .collect::<Vec<_>>();
        serde_json::json!({"dtype":"F16","shape":t.shape,"values":bits})
    } else {
        serde_json::json!({"dtype":"F32","shape":t.shape,"values":t.to_vec_f32()})
    }
}
fn run(path: &std::path::Path, chunks: &[usize]) -> (Vec<f32>, Vec<f32>, Vec<serde_json::Value>) {
    run_with_context(path, chunks, None)
}
fn run_with_context(
    path: &std::path::Path,
    chunks: &[usize],
    context_limit: Option<usize>,
) -> (Vec<f32>, Vec<f32>, Vec<serde_json::Value>) {
    run_with_logits_indices(path, chunks, context_limit, None)
}

fn run_with_logits_indices(
    path: &std::path::Path,
    chunks: &[usize],
    context_limit: Option<usize>,
    logits_indices: Option<&[i64]>,
) -> (Vec<f32>, Vec<f32>, Vec<serde_json::Value>) {
    run_with_cache_profile(path, chunks, context_limit, logits_indices, false)
}

fn run_with_cache_profile(
    path: &std::path::Path,
    chunks: &[usize],
    context_limit: Option<usize>,
    logits_indices: Option<&[i64]>,
    prefer_fixed_qsa: bool,
) -> (Vec<f32>, Vec<f32>, Vec<serde_json::Value>) {
    run_with_qsa_profiles(
        path,
        chunks,
        context_limit,
        logits_indices,
        prefer_fixed_qsa,
        false,
        DataType::Float32,
    )
}

fn run_with_qsa_profiles(
    path: &std::path::Path,
    chunks: &[usize],
    context_limit: Option<usize>,
    logits_indices: Option<&[i64]>,
    prefer_fixed_qsa: bool,
    fixed_sparse_qsa: bool,
    cache_dtype: DataType,
) -> (Vec<f32>, Vec<f32>, Vec<serde_json::Value>) {
    let source = admitted_source::open(path);
    let bytes = source.bytes();
    let admitted_group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        bytes.len(),
        || Ok(()),
    )
    .unwrap();
    let index = &admitted_group.index().index;
    let options = BuildOptions {
        context_limit: context_limit.map(|limit| std::num::NonZeroUsize::new(limit).unwrap()),
        cache_dtype,
        ..options()
    };
    let limits = onnx_genai_mobius::builder::Limits {
        max_nodes: options.max_nodes,
        max_inline_bytes: options.max_inline_bytes,
    };
    let built = gguf::resolve(&admitted_group, options, None)
        .unwrap()
        .build_with_qsa_profiles(
            options.sequence_source,
            limits,
            logits_indices.map(|_| "logits_indices"),
            prefer_fixed_qsa,
            fixed_sparse_qsa,
        )
        .unwrap();
    // This fixture's third group first completes at token six.
    let fixed_qsa = prefer_fixed_qsa && context_limit.is_some_and(|limit| limit <= 5);
    if let Some(limit) = context_limit {
        let attention = built
            .graph
            .nodes
            .values()
            .find(|n| n.op_type == "Attention")
            .unwrap();
        if fixed_qsa || fixed_sparse_qsa {
            assert_eq!(attention.inputs.len(), 4);
            assert!(attention.inputs[3].is_some());
        } else {
            let expect_causal = limit <= 5;
            assert_eq!(
                attention.attr("is_causal").and_then(|a| a.as_int()),
                Some(i64::from(expect_causal))
            );
            assert_eq!(attention.inputs[3].is_none(), expect_causal);
        }
    }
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
        usize::from(!fixed_qsa && !fixed_sparse_qsa)
    );
    assert_eq!(
        abi.state_groups.iter().any(|g| {
            g.ports.iter().any(|p| {
                p.input.ends_with("pooled")
                    && p.maximum_extent == Some(context_limit.unwrap_or(32).div_ceil(compression))
            })
        }),
        !fixed_qsa && !fixed_sparse_qsa
    );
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
        if fixed_qsa { 6 } else { 8 },
        "fixture state outputs match the selected cache profile"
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
        .model_graph_with_keyed_weights(
            built.graph,
            vec![KeyedWeightFile::gguf_source(source.clone())],
        )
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
        let requested = logits_indices.map(|rows| Tensor::from_i64(&[rows.len()], rows).unwrap());
        if let Some(rows) = &requested {
            input.push(("logits_indices", rows));
        }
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
                let rows = logits_indices.map_or(length, <[i64]>::len);
                assert_eq!(value.shape, &[1, rows, output_vocab]);
                let values = value.to_vec_f32();
                assert_eq!(values.len(), rows * output_vocab);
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
                } else if port.contract.dtype == "float16" {
                    assert_eq!(value.dtype, DataType::Float16);
                    assert_eq!(value.as_bytes().len(), numel * 2);
                    assert!(
                        value.as_bytes().chunks_exact(2).all(|pair| {
                            u16::from_le_bytes([pair[0], pair[1]]) & 0x7c00 != 0x7c00
                        })
                    );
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
    assert_eq!(start, chunks.iter().sum::<usize>());
    assert_eq!(hidden.len(), start * hidden_width);
    let total_rows = logits_indices.map_or(start, |rows| chunks.len() * rows.len());
    assert_eq!(logits.len(), total_rows * output_vocab);
    assert!(!hidden.is_empty() && !logits.is_empty());
    (hidden, logits, steps)
}
#[test]
fn qwen4exp_original_gguf_causal_task_native_canonical_seeds_and_multistep_outputs() {
    let fixture = SyntheticQwen4Fixture::new();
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
    check_independent_reference(&bytes, &whole, &chunked);
    // Whole/chunk is a causal consistency control, not independent math proof.
    // The separate NumPy oracle compares every full table for EACH schedule.
    if let Some(directory) = std::env::var_os("NXRT_QWEN4_TASK_ORACLE_EXPORT_DIR") {
        use std::io::Write;
        let directory = std::path::PathBuf::from(directory);
        std::fs::create_dir_all(&directory).unwrap();
        let source = directory.join("synthetic-qwen4exp.gguf");
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&source)
            .unwrap()
            .write_all(&bytes)
            .unwrap();
        let document = serde_json::json!({"version":1,"synthetic":true,"source_gguf":source,"source_gguf_bytes":bytes.len(),"source_gguf_sha256":null,"tokens":[TOKENS],"whole":{"chunk_sizes":[7],"steps":whole},"chunked":{"chunk_sizes":[2,1,2,2],"steps":chunked}});
        std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(directory.join("raw-export.json"))
            .unwrap()
            .write_all(&serde_json::to_vec_pretty(&document).unwrap())
            .unwrap();
    }
}
#[test]
fn qwen4exp_causal_attention_switches_at_the_first_over_budget_group() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("actual.gguf");
    std::fs::write(&path, SyntheticQwen4Fixture::new().single_file()).unwrap();
    // The fixture selects four tokens, grouped by two. At five tokens the
    // extra token is an unfinished tail. At six, the third group is ranked.
    let (short_hidden, short_logits, _) = run_with_context(&path, &[4, 1], Some(5));
    let (sparse_hidden, sparse_logits, _) = run_with_context(&path, &[4, 1], Some(6));
    assert_eq!(short_hidden.len(), sparse_hidden.len());
    assert_eq!(short_logits.len(), sparse_logits.len());
    for (short, sparse) in short_hidden
        .iter()
        .zip(&sparse_hidden)
        .chain(short_logits.iter().zip(&sparse_logits))
    {
        assert!(
            (short - sparse).abs() <= 2e-4 * (1. + sparse.abs()),
            "{short} != {sparse}"
        );
    }
    let (_, selected_logits, _) = run_with_context(&path, &[4, 1, 1], Some(6));
    let (_, reference_logits, _) = run_with_context(&path, &[4, 1, 1], None);
    assert_eq!(selected_logits, reference_logits);
    let (_, preferred_logits, _) = run_with_cache_profile(&path, &[4, 1, 1], Some(6), None, true);
    assert_eq!(preferred_logits, selected_logits);
}

#[test]
fn qwen4exp_fixed_qsa_matches_growing_cache_across_prefill_and_decode() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("actual.gguf");
    std::fs::write(&path, SyntheticQwen4Fixture::new().single_file()).unwrap();
    let (reference_hidden, reference_logits, _) = run_with_context(&path, &[3, 1, 1], Some(5));
    for schedule in [&[5][..], &[3, 1, 1][..]] {
        let (hidden, logits, _) = run_with_cache_profile(&path, schedule, Some(5), None, true);
        assert_eq!(hidden.len(), reference_hidden.len());
        assert_eq!(logits.len(), reference_logits.len());
        for (actual, reference) in hidden
            .iter()
            .zip(&reference_hidden)
            .chain(logits.iter().zip(&reference_logits))
        {
            assert!(
                (actual - reference).abs() <= 2e-4 * (1. + reference.abs()),
                "{actual} != {reference}"
            );
        }
    }
}

#[test]
fn qwen4exp_fixed_sparse_qsa_matches_growing_cache_past_budget() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("actual.gguf");
    std::fs::write(&path, SyntheticQwen4Fixture::new().single_file()).unwrap();
    let (reference_hidden, reference_logits, _) = run_with_context(&path, &[4, 1, 1, 1], Some(7));
    for schedule in [&[7][..], &[4, 1, 1, 1][..]] {
        let (hidden, logits, _) = run_with_qsa_profiles(
            &path,
            schedule,
            Some(7),
            None,
            true,
            true,
            DataType::Float32,
        );
        assert_eq!(hidden.len(), reference_hidden.len());
        assert_eq!(logits.len(), reference_logits.len());
        for (actual, reference) in hidden
            .iter()
            .zip(&reference_hidden)
            .chain(logits.iter().zip(&reference_logits))
        {
            assert!((actual - reference).abs() <= 2e-4 * (1. + reference.abs()));
        }
    }
}

#[test]
fn qwen4exp_fixed_f16_kv_keeps_prefill_and_decode_consistent() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("actual.gguf");
    std::fs::write(&path, SyntheticQwen4Fixture::new().single_file()).unwrap();
    for (limit, chunks, sparse) in [(5, &[3, 1, 1][..], false), (7, &[4, 1, 1, 1][..], true)] {
        let (_, whole, whole_steps) = run_with_qsa_profiles(
            &path,
            &[limit],
            Some(limit),
            None,
            true,
            sparse,
            DataType::Float16,
        );
        let (_, chunked, steps) = run_with_qsa_profiles(
            &path,
            chunks,
            Some(limit),
            None,
            true,
            sparse,
            DataType::Float16,
        );
        assert_eq!(whole.len(), chunked.len());
        for (a, b) in whole.iter().zip(chunked) {
            assert!((a - b).abs() <= 2e-4 * (1. + a.abs()));
        }
        let caches = if sparse {
            &["key", "value", "pooled"][..]
        } else {
            &["key", "value"][..]
        };
        for &name in caches {
            let whole = &whole_steps[0]["outputs"][name];
            assert_eq!(whole["dtype"], "F16");
            assert_eq!(
                whole["shape"],
                steps.last().unwrap()["outputs"][name]["shape"]
            );
        }
        if sparse {
            assert_eq!(whole_steps[0]["outputs"]["tail"]["dtype"], "F32");
            let pool = &steps.last().unwrap()["outputs"]["pooled"]["values"];
            assert!(
                pool.as_array()
                    .unwrap()
                    .iter()
                    .any(|v| v.as_u64().unwrap() & 0x7fff != 0)
            );
        }
    }
}

#[test]
fn qwen4exp_logits_indices_select_before_projection_without_trimming_hidden() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("actual.gguf");
    std::fs::write(&path, SyntheticQwen4Fixture::new().single_file()).unwrap();
    let (hidden, full, _) = run_with_context(&path, &[5], Some(5));
    let (selected_hidden, last, _) = run_with_logits_indices(&path, &[5], Some(5), Some(&[-1]));
    assert_eq!(selected_hidden, hidden);
    assert_eq!(last.len() * 5, full.len());
    let expected = &full[full.len() - last.len()..];
    for (actual, reference) in last.iter().zip(expected) {
        assert!((actual - reference).abs() <= 2e-4 * (1. + reference.abs()));
    }
    let (_, all, _) = run_with_logits_indices(&path, &[5], Some(5), Some(&[0, 1, 2, 3, 4]));
    assert_eq!(all, full);
}

#[test]
fn qwen4exp_task_refuses_unbound_media_and_changed_state_precision_then_healthy_build() {
    let bytes = SyntheticQwen4Fixture::new().single_file();
    let index = gguf_index(&bytes, bytes.len() as u64).unwrap();
    let mut options = options();
    options.sequence_source = SequenceInputKind::InputsEmbeds;
    let error = gguf::inspect_headers(&index, options, None).err().unwrap();
    assert!(error.to_string().contains("lexical IDs"), "{error}");
    options.sequence_source = SequenceInputKind::TokenIds;
    options.cache_dtype = DataType::Float16;
    let error = gguf::inspect_headers(&index, options, None).err().unwrap();
    assert!(error.to_string().contains("fixed-capacity"), "{error}");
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
        include_bytes!("fixtures/qwen4/synthetic-qwen4exp.gguf"),
        "the independent reference must use these exact original GGUF bytes"
    );
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/qwen4/expected.json")).unwrap();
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

mod admitted_source {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/admitted_gguf_source.rs"
    ));
}
