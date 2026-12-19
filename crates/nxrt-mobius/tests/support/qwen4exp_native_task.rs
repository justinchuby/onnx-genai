use nxrt_ir::DataType;
use nxrt_loader::KeyedWeightFile;
use nxrt_metadata::{
    ComponentImplementation, DecoderAbi, LiteralValue, ScalarValue, SequenceInputKind, StateUpdate,
    TensorDimension, TokenFacts,
};
use nxrt_mobius::{
    gguf::{self, BuildOptions},
    metadata,
};
use nxrt_session::{DevicePreference, InferenceSession, SessionBuilder, Tensor};
use std::collections::{BTreeMap, BTreeSet};
pub fn options() -> BuildOptions {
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
pub fn run(
    path: &std::path::Path,
    chunks: &[usize],
    tokens: &[i64],
) -> (Vec<f32>, Vec<f32>, Vec<serde_json::Value>) {
    run_with_graph(path, chunks, tokens, |_| {})
}

pub fn run_with_graph(
    path: &std::path::Path,
    chunks: &[usize],
    tokens: &[i64],
    rewrite: impl FnOnce(&mut nxrt_ir::Graph),
) -> (Vec<f32>, Vec<f32>, Vec<serde_json::Value>) {
    run_with_session(path, chunks, tokens, rewrite, |builder| {
        builder.device(DevicePreference::Cpu).build().unwrap()
    })
}

pub fn run_with_session(
    path: &std::path::Path,
    chunks: &[usize],
    tokens: &[i64],
    rewrite: impl FnOnce(&mut nxrt_ir::Graph),
    build_session: impl FnOnce(SessionBuilder) -> InferenceSession,
) -> (Vec<f32>, Vec<f32>, Vec<serde_json::Value>) {
    run_with_profile(path, chunks, tokens, rewrite, build_session, false)
}

pub fn run_with_profile(
    path: &std::path::Path,
    chunks: &[usize],
    tokens: &[i64],
    rewrite: impl FnOnce(&mut nxrt_ir::Graph),
    build_session: impl FnOnce(SessionBuilder) -> InferenceSession,
    fixed_qsa: bool,
) -> (Vec<f32>, Vec<f32>, Vec<serde_json::Value>) {
    let source = admitted_source::open(path);
    let bytes = source.bytes();
    let admitted_group = nxrt_loader::AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        bytes.len(),
        || Ok(()),
    )
    .unwrap();
    let index = &admitted_group.index().index;
    let mut built = if fixed_qsa {
        let options = BuildOptions {
            context_limit: std::num::NonZeroUsize::new(5),
            ..options()
        };
        let limits = nxrt_mobius::builder::Limits {
            max_nodes: options.max_nodes,
            max_inline_bytes: options.max_inline_bytes,
        };
        gguf::resolve(&admitted_group, options, None)
            .unwrap()
            .build_with_cache_profile(options.sequence_source, limits, None, true)
            .unwrap()
    } else {
        gguf::build(&admitted_group, options()).unwrap()
    };
    let hidden_width = built.input_embedding.logical_shape[1];
    let output_vocab = built.output_vocab;
    assert!(hidden_width > 0 && output_vocab > 0);
    let compression = match index
        .metadata
        .get("qwen4exp.attention.compress_ratios")
        .unwrap()
    {
        nxrt_loader::GgufMetadataValue::Array(values) => values
            .iter()
            .map(|v| match v.unwrap() {
                nxrt_loader::GgufMetadataValue::Uint32(n) => n as usize,
                other => panic!(
                    "fixture compression array must retain its actual U32 wire type: {other:?}"
                ),
            })
            .find(|&n| n > 0)
            .unwrap(),
        other => panic!("fixture needs its actual per-layer compression array: {other:?}"),
    };
    let maximum_pools = built.max_sequence_length.div_ceil(compression);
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
        usize::from(!fixed_qsa)
    );
    if !fixed_qsa {
        assert!(abi.state_groups.iter().any(|g| {
            g.ports
                .iter()
                .any(|p| p.input.ends_with("pooled") && p.maximum_extent == Some(maximum_pools))
        }));
    }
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
        "fixture has the expected state ports for the selected cache profile"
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
        .outputs()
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
    rewrite(&mut built.graph);
    let mut session = build_session(
        InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built.graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .option("optimization", "none"),
    );
    let mut start = 0;
    let mut hidden = Vec::new();
    let mut logits = Vec::new();
    let mut steps = Vec::new();
    for &length in chunks {
        let ids = Tensor::from_i64(&[1, length], &tokens[start..start + length]).unwrap();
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
    assert_eq!(start, tokens.len());
    assert_eq!(hidden.len(), tokens.len() * hidden_width);
    assert_eq!(logits.len(), tokens.len() * output_vocab);
    assert!(!hidden.is_empty() && !logits.is_empty());
    (hidden, logits, steps)
}

mod admitted_source {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/admitted_gguf_source.rs"
    ));
}
