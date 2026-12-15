//! StarCoder2 LayerNorm/plain MLP/windowed Native execution against independent scalar.
//! The authored/exported source is also consumed unchanged by the Python oracle driver.
use onnx_genai_mobius::gguf::{self, BuildOptions};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{KeyedWeightFile, OpenedWeightSource};
use onnx_runtime_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::{
    collections::BTreeMap,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/gguf_decoder_oracle.rs"
    ));
    impl Fixture {
        pub fn starcoder2() -> Self {
            let mut fixture = Self::new(32, vec![8, 8]);
            fixture.layer_norm = true;
            fixture.plain_mlp = true;
            fixture.gelu_tanh = true;
            fixture.rotary_split_half = true;
            fixture.attention_window = Some(2);
            for layer in 0..2 {
                let gate = format!("blk.{layer}.ffn_gate.weight");
                fixture.weights.remove(&gate);
                fixture.wire.retain(|t| t.0 != gate);
                for kind in ["attn_norm", "ffn_norm"] {
                    fixture.add(format!("blk.{layer}.{kind}.bias"), &[32], false);
                }
                for (kind, rows) in [
                    ("attn_q", 32),
                    ("attn_k", 8),
                    ("attn_v", 8),
                    ("attn_output", 32),
                    ("ffn_up", 64),
                    ("ffn_down", 32),
                ] {
                    fixture.add(format!("blk.{layer}.{kind}.bias"), &[rows], false);
                }
            }
            fixture.add("output_norm.bias".into(), &[32], false);
            fixture
        }
        pub fn gguf_bytes(&self) -> Vec<u8> {
            let mut facts = vec![("general.architecture".into(), 8, wire::string("starcoder2"))];
            for (name, value) in [
                ("vocab_size", self.vocab),
                ("block_count", self.head_dims.len()),
                ("embedding_length", self.hidden),
                ("feed_forward_length", 2 * self.hidden),
                ("context_length", 64),
                ("attention.head_count", 4),
                ("attention.head_count_kv", 1),
                ("rope.dimension_count", 8),
                (
                    "attention.sliding_window",
                    self.attention_window.unwrap_or(0),
                ),
            ] {
                facts.push((
                    format!("starcoder2.{name}"),
                    4,
                    (value as u32).to_le_bytes().to_vec(),
                ));
            }
            facts.push((
                "starcoder2.rope.freq_base".into(),
                6,
                10000f32.to_le_bytes().to_vec(),
            ));
            facts.push((
                "starcoder2.attention.layer_norm_epsilon".into(),
                6,
                0.00001f32.to_le_bytes().to_vec(),
            ));
            wire::container(&facts, &self.wire)
        }
    }
}
use oracle::Fixture;

#[derive(Debug, Default)]
struct MappingPolicy {
    reserves: AtomicUsize,
    live: Arc<AtomicUsize>,
}
#[derive(Debug)]
struct MappingLease(Arc<AtomicUsize>);
impl Drop for MappingLease {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}
impl ExternalMappingAdmission for MappingPolicy {
    fn reserve(
        &self,
        _path: &Path,
        _bytes: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        self.reserves.fetch_add(1, Ordering::SeqCst);
        self.live.fetch_add(1, Ordering::SeqCst);
        Ok(Box::new(MappingLease(self.live.clone())))
    }
}
fn values(tensor: &Tensor) -> Vec<f32> {
    match tensor.dtype {
        DataType::Float32 => tensor.to_vec_f32(),
        DataType::Float16 => tensor
            .as_bytes()
            .chunks_exact(2)
            .map(|b| half::f16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        DataType::BFloat16 => tensor
            .as_bytes()
            .chunks_exact(2)
            .map(|b| half::bf16::from_bits(u16::from_le_bytes([b[0], b[1]])).to_f32())
            .collect(),
        dtype => panic!("unexpected numeric output dtype {dtype:?}"),
    }
}
fn near(actual: &[f32], expected: &[f32], label: &str) {
    assert_eq!(actual.len(), expected.len(), "{label}");
    for (i, (&a, &e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            a.is_finite() && e.is_finite() && (a - e).abs() <= 0.00015 * (1. + e.abs()),
            "{label}[{i}] Native={a} scalar={e}"
        );
    }
}
fn execute(
    session: &mut InferenceSession,
    ids: &[i64],
    offset: usize,
    cache: &BTreeMap<String, Tensor>,
    dims: &[usize],
    dtype: DataType,
) -> BTreeMap<String, Tensor> {
    let tokens = Tensor::from_i64(&[1, ids.len()], ids).unwrap();
    let positions = Tensor::from_i64(
        &[1, ids.len()],
        &(offset..offset + ids.len())
            .map(|v| v as i64)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let mut cold = BTreeMap::new();
    if offset == 0 {
        for (i, &d) in dims.iter().enumerate() {
            for kind in ["key", "value"] {
                cold.insert(
                    format!("past_key_values.{i}.{kind}"),
                    Tensor::zeros(dtype, vec![1, 1, 0, d]).unwrap(),
                );
            }
        }
    }
    let mut inputs = vec![("input_ids", &tokens), ("position_ids", &positions)];
    for (name, tensor) in &cold {
        inputs.push((name.as_str(), tensor));
    }
    let renamed = cache
        .keys()
        .map(|name| name.replacen("present.", "past_key_values.", 1))
        .collect::<Vec<_>>();
    for ((_, tensor), name) in cache.iter().zip(&renamed) {
        inputs.push((name.as_str(), tensor));
    }
    let names = session
        .outputs()
        .iter()
        .map(|p| p.name.clone())
        .collect::<Vec<_>>();
    names
        .into_iter()
        .zip(session.run(&inputs).unwrap())
        .collect()
}
fn assert_outputs(
    outputs: &BTreeMap<String, Tensor>,
    expected: &BTreeMap<String, Vec<f32>>,
    current_tokens: usize,
    total_tokens: usize,
    fixture: &Fixture,
    dtype: DataType,
) {
    assert_eq!(outputs.len(), expected.len());
    for (name, reference) in expected {
        let tensor = &outputs[name];
        let data = values(tensor);
        if name.starts_with("present.") {
            let layer = name.split('.').nth(1).unwrap().parse::<usize>().unwrap();
            assert_eq!(
                tensor.shape,
                vec![1, 1, total_tokens, fixture.head_dims[layer]]
            );
            assert_eq!(tensor.dtype, dtype);
            near(&data, reference, name);
        } else {
            assert_eq!(tensor.dtype, DataType::Float32);
            let width = if name == "logits" {
                fixture.weights["output.weight"].len() / fixture.hidden
            } else {
                fixture.hidden
            };
            assert_eq!(tensor.shape, vec![1, current_tokens, width]);
            near(
                &data,
                &reference[reference.len() - current_tokens * width..],
                name,
            );
        }
    }
}
fn assert_fixture(dtype: DataType, export: bool, window: Option<usize>) {
    let mut fixture = Fixture::starcoder2();
    fixture.attention_window = window;
    let dir = tempfile::tempdir().unwrap();
    let bytes = fixture.gguf_bytes();
    if export && let Some(path) = std::env::var_os("NXRT_STARCODER2_ORACLE_SOURCE") {
        std::fs::write(path, &bytes).unwrap();
    }
    std::fs::write(dir.path().join("original.gguf"), &bytes).unwrap();
    let policy = Arc::new(MappingPolicy::default());
    let source = OpenedWeightSource::open_confined(dir.path(), "original.gguf", "original.gguf")
        .unwrap()
        .admit_and_map(policy.clone(), || Ok(()))
        .unwrap();
    let admitted_group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let model = gguf::build(
        &admitted_group,
        BuildOptions {
            sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
            context_limit: None,
            cache_dtype: dtype,
            max_layers: 16,
            max_tensors: 1000,
            max_nodes: 3000,
            max_inline_bytes: 65536,
        },
    )
    .unwrap();
    assert_eq!(model.input_vocab, fixture.vocab);
    let mut wrong_graph = model.graph.clone();
    for id in wrong_graph
        .nodes()
        .iter()
        .filter_map(|(id, n)| (n.op_type == "Attention").then_some(id))
        .collect::<Vec<_>>()
    {
        assert_eq!(wrong_graph.node(id).inputs()[3].is_some(), window.is_some());
        wrong_graph.replace_input(id, 3, None);
    }
    let make_session = |graph| {
        InferenceSession::builder()
            .model_graph_with_keyed_weights(
                graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .external_weight_mapping_admission(policy.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap()
    };
    let mut session = make_session(model.graph);
    assert_eq!(policy.reserves.load(Ordering::SeqCst), 1);
    for name in fixture.weights.keys() {
        let weight = session.initializer_store().named_initializer(name).unwrap();
        assert_eq!(
            session
                .initializer_store()
                .external_mmap_provenance(weight.weight())
                .unwrap()
                .0,
            source.mapping().identity()
        );
    }
    let mut observed = Vec::new();
    let mut history = vec![];
    let mut cache = BTreeMap::new();
    // Prefill crosses W=2 inside the first chunk, then two cached appends cross
    // the boundary again. Every retained KV value stays present, not cropped.
    for chunk in [&[1i64, 3, 2][..], &[5i64][..], &[4i64, 6][..]] {
        let offset = history.len();
        history.extend(chunk.iter().map(|&v| v as usize));
        let outputs = execute(
            &mut session,
            chunk,
            offset,
            &cache,
            &fixture.head_dims,
            dtype,
        );
        assert_outputs(
            &outputs,
            &fixture.reference(&history, 1., dtype.to_onnx()),
            chunk.len(),
            history.len(),
            &fixture,
            dtype,
        );
        observed.push(observation(&outputs));
        cache = outputs
            .into_iter()
            .filter(|(name, _)| name.starts_with("present."))
            .collect();
    }
    let ids = [1i64, 3, 2, 5, 4, 6];
    let mut full = make_session(session_graph(&admitted_group, dtype));
    let outputs = execute(
        &mut full,
        &ids,
        0,
        &BTreeMap::new(),
        &fixture.head_dims,
        dtype,
    );
    assert_outputs(
        &outputs,
        &fixture.reference(&ids.map(|v| v as usize), 1., dtype.to_onnx()),
        ids.len(),
        ids.len(),
        &fixture,
        dtype,
    );
    if export {
        check_independent_golden(&bytes, &observed, &[observation(&outputs)]);
    }
    if export && let Some(path) = std::env::var_os("NXRT_STARCODER2_ORACLE_SOURCE") {
        let document = serde_json::json!({"source_bytes":bytes, "chunked":observed, "whole":[observation(&outputs)]});
        std::fs::write(
            std::path::Path::new(&path).with_extension("native.json"),
            serde_json::to_vec(&document).unwrap(),
        )
        .unwrap();
    }
    let mut wrong = make_session(wrong_graph);
    let actual_wrong = execute(
        &mut wrong,
        &ids,
        0,
        &BTreeMap::new(),
        &fixture.head_dims,
        dtype,
    );
    let mut wrong_fixture = Fixture::starcoder2();
    wrong_fixture.attention_window = None;
    assert_outputs(
        &actual_wrong,
        &wrong_fixture.reference(&ids.map(|v| v as usize), 1., dtype.to_onnx()),
        ids.len(),
        ids.len(),
        &wrong_fixture,
        dtype,
    );
    let expected = fixture.reference(&ids.map(|v| v as usize), 1., dtype.to_onnx());
    if window.is_some() {
        assert!(
            values(&actual_wrong["logits"])
                .iter()
                .zip(&expected["logits"])
                .any(|(&a, &b)| (a - b).abs() > 0.00015 * (1. + b.abs())),
            "full attention must fail the cross-window control"
        );
    }
    assert_eq!(
        std::fs::read_dir(dir.path()).unwrap().count(),
        1,
        "only original GGUF, no on-disk ONNX/metadata"
    );
    drop(session);
    drop(full);
    drop(wrong);
    drop(admitted_group);
    drop(source);
    assert_eq!(policy.live.load(Ordering::SeqCst), 0);
}
fn session_graph(
    group: &onnx_runtime_loader::AdmittedGgufGroup<'_>,
    dtype: DataType,
) -> onnx_runtime_ir::Graph {
    gguf::build(
        group,
        BuildOptions {
            sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
            context_limit: None,
            cache_dtype: dtype,
            max_layers: 16,
            max_tensors: 1000,
            max_nodes: 3000,
            max_inline_bytes: 65536,
        },
    )
    .unwrap()
    .graph
}
#[test]
fn starcoder2_native_full_layernorm_plain_gelu_and_window_match_scalar_all_outputs() {
    assert_fixture(DataType::Float32, true, Some(2));
}
#[test]
fn starcoder2_native_windowed_prefill_decode_preserve_real_half_cache_roundtrip() {
    assert_fixture(DataType::Float16, false, Some(2));
    assert_fixture(DataType::BFloat16, false, Some(2));
}

#[test]
fn starcoder2_explicit_zero_window_is_full_causal_not_missing_metadata_default() {
    assert_fixture(DataType::Float32, false, None);
}
#[test]
fn starcoder2_missing_window_unknown_fact_and_norm_geometry_refuse_then_retry() {
    let fixture = Fixture::starcoder2();
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("original.gguf"), fixture.gguf_bytes()).unwrap();
    let source = OpenedWeightSource::open_confined(dir.path(), "original.gguf", "original.gguf")
        .unwrap()
        .admit_and_map(Arc::new(MappingPolicy::default()), || Ok(()))
        .unwrap();
    // Negative header mutations are parser-level tests. The admitted source
    // index remains immutable and is never changed underneath a live session.
    let mut index =
        onnx_runtime_loader::gguf_index(source.bytes(), source.bytes().len() as u64).unwrap();
    let options = BuildOptions {
        sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
        context_limit: None,
        cache_dtype: DataType::Float32,
        max_layers: 16,
        max_tensors: 1000,
        max_nodes: 3000,
        max_inline_bytes: 65536,
    };
    let window = index
        .metadata
        .remove("starcoder2.attention.sliding_window")
        .unwrap();
    assert!(
        gguf::inspect_headers(&index, options, None)
            .err()
            .unwrap()
            .to_string()
            .contains("no implicit 4096/full fallback")
    );
    index
        .metadata
        .insert("starcoder2.attention.sliding_window", window);
    index.metadata.insert(
        "starcoder2.undeclared_attention",
        onnx_runtime_loader::GgufMetadataValue::Uint32(0),
    );
    assert!(gguf::inspect_headers(&index, options, None).is_err());
    index.metadata.remove("starcoder2.undeclared_attention");
    let shape = index.tensors["blk.0.attn_norm.bias"].storage.shape.clone();
    index
        .tensors
        .get_mut("blk.0.attn_norm.bias")
        .unwrap()
        .storage
        .shape = vec![31];
    assert!(
        gguf::inspect_headers(&index, options, None)
            .err()
            .unwrap()
            .to_string()
            .contains("normalization bias")
    );
    index
        .tensors
        .get_mut("blk.0.attn_norm.bias")
        .unwrap()
        .storage
        .shape = shape;
    assert!(gguf::inspect_headers(&index, options, None).is_ok());
}

fn observation(outputs: &BTreeMap<String, Tensor>) -> serde_json::Value {
    serde_json::Value::Object(outputs.iter().map(|(name,t)| (name.clone(),serde_json::json!({"shape":t.shape,"dtype":format!("{:?}",t.dtype),"values":values(t)}))).collect())
}

fn check_independent_golden(
    bytes: &[u8],
    chunked: &[serde_json::Value],
    whole: &[serde_json::Value],
) {
    assert_eq!(
        bytes,
        include_bytes!("fixtures/starcoder2/source.gguf"),
        "independent reference source bytes"
    );
    let reference: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/starcoder2/expected.json")).unwrap();
    for (schedule, actual) in [("chunked", chunked), ("whole", whole)] {
        let expected = reference[schedule].as_array().unwrap();
        assert_eq!(
            actual.len(),
            expected.len(),
            "{schedule} complete step inventory"
        );
        for (step, (actual, expected)) in actual.iter().zip(expected).enumerate() {
            let actual = actual.as_object().unwrap();
            let expected = expected.as_object().unwrap();
            assert_eq!(
                actual.keys().collect::<std::collections::BTreeSet<_>>(),
                expected.keys().collect::<std::collections::BTreeSet<_>>(),
                "{schedule}/{step} complete output inventory"
            );
            for (name, expected) in expected {
                let actual = &actual[name];
                assert_eq!(actual["dtype"], expected["dtype"]);
                assert_eq!(actual["shape"], expected["shape"]);
                let actual = actual["values"].as_array().unwrap();
                let expected = expected["values"].as_array().unwrap();
                assert_eq!(actual.len(), expected.len());
                for (i, (a, b)) in actual.iter().zip(expected).enumerate() {
                    let (a, b) = (a.as_f64().unwrap(), b.as_f64().unwrap());
                    assert!(
                        a.is_finite() && b.is_finite() && (a - b).abs() <= 0.00015 * (1. + b.abs()),
                        "{schedule}/{step}/{name}[{i}] Native={a} independent={b}"
                    );
                }
            }
        }
    }
}
