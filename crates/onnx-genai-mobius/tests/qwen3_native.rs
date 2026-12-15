//! Qwen3 direct split-half Native execution against an independent scalar.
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
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/gguf_decoder_q4_source.rs"
    ));
    impl Fixture {
        pub fn qwen3() -> Self {
            let mut fixture = Self::new(32, vec![8, 8]);
            fixture.rotary_split_half = true;
            fixture.per_head_qk_norm = true;
            for layer in 0..2 {
                for (kind, offset) in [("q", 0.61f32), ("k", 0.83f32)] {
                    let name = format!("blk.{layer}.attn_{kind}_norm.weight");
                    let values = (0..8)
                        .map(|i| offset + i as f32 * 0.09 + layer as f32 * 0.03)
                        .collect::<Vec<_>>();
                    fixture.wire.push((
                        name.clone(),
                        0,
                        vec![8],
                        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    ));
                    fixture.weights.insert(name, values);
                }
            }
            for layer in 0..2 {
                for (kind, rows) in [("q", 32), ("k", 8), ("v", 8)] {
                    fixture.add(format!("blk.{layer}.attn_{kind}.bias"), &[rows], false);
                }
            }
            fixture
        }
        /// Wire-only GGUF source. This helper deliberately does not render or
        /// encode ONNX, and shares the independent existing writer.
        pub fn gguf_bytes(&self) -> Vec<u8> {
            assert!(self.head_dims.iter().all(|&d| d == 8));
            let mut facts = vec![
                ("general.architecture".into(), 8, wire::string("qwen3")),
                (
                    "qwen3.vocab_size".into(),
                    4,
                    (self.vocab as u32).to_le_bytes().to_vec(),
                ),
                (
                    "qwen3.block_count".into(),
                    4,
                    (self.head_dims.len() as u32).to_le_bytes().to_vec(),
                ),
                (
                    "qwen3.embedding_length".into(),
                    4,
                    (self.hidden as u32).to_le_bytes().to_vec(),
                ),
                (
                    "qwen3.feed_forward_length".into(),
                    4,
                    (2 * self.hidden as u32).to_le_bytes().to_vec(),
                ),
                (
                    "qwen3.context_length".into(),
                    4,
                    64u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3.attention.head_count".into(),
                    4,
                    4u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3.attention.head_count_kv".into(),
                    4,
                    1u32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3.rope.freq_base".into(),
                    6,
                    10000f32.to_le_bytes().to_vec(),
                ),
                (
                    "qwen3.attention.layer_norm_rms_epsilon".into(),
                    6,
                    0.00001f32.to_le_bytes().to_vec(),
                ),
            ];
            if self.wire.iter().any(|t| t.1 == 2) {
                facts.push((
                    "general.quantization_version".into(),
                    4,
                    2u32.to_le_bytes().to_vec(),
                ));
            }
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
fn assert_fixture(fixture: Fixture, dtype: DataType, wrong_control: bool) {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original.gguf");
    let bytes = fixture.gguf_bytes();
    if wrong_control {
        assert!(
            bytes.as_slice() == include_bytes!("fixtures/qwen3_per_head_rms_f32.gguf"),
            "actual Qwen3 input must match the committed same-Python GGUF; rerun the real reference before updating this fixture"
        );
        if let Some(path) = std::env::var_os("NXRT_QWEN3_ORACLE_SOURCE") {
            std::fs::write(path, &bytes).unwrap();
        }
    }
    std::fs::write(&path, bytes).unwrap();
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
            max_nodes: 2000,
            max_inline_bytes: 65536,
        },
    )
    .unwrap();
    assert_eq!(model.input_vocab, fixture.vocab);
    let io = model.graph_info().unwrap();
    assert_eq!(io.inputs.len(), 2 + 2 * fixture.head_dims.len());
    let mut wrong_graph = model.graph.clone();
    let replaced = wrong_graph
        .nodes()
        .iter()
        .filter_map(|(id, node)| {
            if node.op_type != "RMSNormalization" || node.inputs().len() != 2 {
                return None;
            }
            let scale = model
                .graph
                .values()
                .get(node.inputs()[1].unwrap())
                .unwrap()
                .name
                .as_deref()
                .unwrap();
            (scale.contains("attn_q_norm.weight") || scale.contains("attn_k_norm.weight"))
                .then_some(id)
        })
        .collect::<Vec<_>>();
    for &id in &replaced {
        // Keep the deliberately wrong graph structurally valid: remove the
        // scale's actual consumer edge before changing the operator arity.
        wrong_graph.replace_input(id, 1, None);
        wrong_graph.truncate_inputs(id, 1);
        let mut node = wrong_graph.node_mut(id);
        node.set_op_type("Identity");
        node.attributes_mut().clear();
    }
    assert_eq!(replaced.len(), 2 * fixture.head_dims.len());
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            model.graph,
            vec![KeyedWeightFile::gguf_source(source.clone())],
        )
        .external_weight_mapping_admission(policy.clone())
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    assert_eq!(
        policy.reserves.load(Ordering::SeqCst),
        1,
        "typed binding retains original admitted mapping"
    );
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
    let mut history = vec![];
    let mut cache = BTreeMap::new();
    for chunk in [&[1i64, 3][..], &[2i64][..], &[5i64][..]] {
        let offset = history.len();
        history.extend(chunk.iter().map(|&v| v as usize));
        let expected = fixture.reference(&history, 1., dtype.to_onnx());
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
            &expected,
            chunk.len(),
            history.len(),
            &fixture,
            dtype,
        );
        cache = outputs
            .into_iter()
            .filter(|(name, _)| name.starts_with("present."))
            .collect();
    }
    if wrong_control {
        let mut wrong = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                wrong_graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .external_weight_mapping_admission(policy.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        let actual = execute(
            &mut wrong,
            &[1, 3, 2],
            0,
            &BTreeMap::new(),
            &fixture.head_dims,
            dtype,
        );
        let correct = fixture.reference(&[1, 3, 2], 1., dtype.to_onnx());
        let mut adjacent_fixture = Fixture::qwen3();
        adjacent_fixture.per_head_qk_norm = false;
        let adjacent = adjacent_fixture.reference(&[1, 3, 2], 1., dtype.to_onnx());
        assert_outputs(&actual, &adjacent, 3, 3, &adjacent_fixture, dtype);
        for name in ["logits", "present.0.key"] {
            let values = values(&actual[name]);
            assert!(
                values
                    .iter()
                    .zip(&correct[name])
                    .any(|(&a, &e)| (a - e).abs() > 0.00015 * (1. + e.abs())),
                "wrong omitted per-head RMS normalization must fail the same complete numeric acceptance for {name}"
            );
        }
        drop(actual);
        drop(wrong);
    }
    // Full-prefill must match the same scalar trajectory, not just the last ID.
    let expected = fixture.reference(&history, 1., dtype.to_onnx());
    let full = execute(
        &mut session,
        &[1, 3, 2, 5],
        0,
        &BTreeMap::new(),
        &fixture.head_dims,
        dtype,
    );
    assert_outputs(&full, &expected, 4, 4, &fixture, dtype);
    for entry in std::fs::read_dir(dir.path()).unwrap() {
        assert_eq!(
            entry.unwrap().path(),
            path,
            "no ONNX/cache artifact is produced"
        );
    }
    let escaped = session
        .initializer_store()
        .named_initializer("token_embd.weight")
        .unwrap();
    drop(admitted_group);
    drop(source);
    drop(session);
    drop(full);
    drop(cache);
    assert_eq!(
        policy.live.load(Ordering::SeqCst),
        1,
        "escaped original initializer owns its actual map/grant"
    );
    assert!(!escaped.bytes().unwrap().is_empty());
    drop(escaped);
    assert_eq!(policy.live.load(Ordering::SeqCst), 0);
}
#[test]
fn qwen3_native_per_head_rms_split_half_matches_scalar_and_rejects_no_norm_control() {
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        assert_fixture(Fixture::qwen3(), dtype, dtype == DataType::Float32);
    }
}
#[test]
fn qwen3_native_authored_q4_per_head_rms_matches_scalar_multistep() {
    for dtype in [DataType::Float32, DataType::Float16] {
        let mut fixture = Fixture::qwen3();
        fixture.pack_q4_0_weights();
        assert_fixture(fixture, dtype, false);
    }
}
