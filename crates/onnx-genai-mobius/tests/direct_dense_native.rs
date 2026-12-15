//! Actual direct typed-IR execution. No Engine dependency, ONNX artifact, or
//! recipe renderer; the scalar oracle never calls the Native runtime.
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
        /// Wire-only GGUF source. This helper deliberately does not render or
        /// encode ONNX, and shares the independent existing writer.
        pub fn gguf_bytes(&self, factors: bool, declared_window: Option<usize>) -> Vec<u8> {
            let heads = self
                .head_dims
                .iter()
                .map(|&d| (self.hidden / d) as u32)
                .collect::<Vec<_>>();
            let mut array = 4u32.to_le_bytes().to_vec();
            array.extend((heads.len() as u64).to_le_bytes());
            for head in heads {
                array.extend(head.to_le_bytes());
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
                (
                    "llama.context_length".into(),
                    4,
                    64u32.to_le_bytes().to_vec(),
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
            if let Some(width) = declared_window.or(self.attention_window) {
                facts.push((
                    "llama.attention.sliding_window".into(),
                    4,
                    u32::try_from(width).unwrap().to_le_bytes().to_vec(),
                ));
            }
            if self.wire.iter().any(|t| t.1 == 2) {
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
            wire::container(&facts, &tensors)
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
    positions: &[i64],
    cache: &BTreeMap<String, Tensor>,
    dims: &[usize],
    dtype: DataType,
) -> BTreeMap<String, Tensor> {
    let tokens = Tensor::from_i64(&[1, ids.len()], ids).unwrap();
    assert_eq!(positions.len(), ids.len());
    let positions = Tensor::from_i64(&[1, ids.len()], positions).unwrap();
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
fn assert_fixture(
    mut fixture: Fixture,
    factors: bool,
    dtype: DataType,
    positions: &[i64],
    declared_window: Option<usize>,
) {
    assert_eq!(positions.len(), 4);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original.gguf");
    std::fs::write(&path, fixture.gguf_bytes(factors, declared_window)).unwrap();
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
    let chunks: &[&[i64]] = if fixture.attention_window.is_some() {
        &[&[1, 3, 2], &[5]]
    } else {
        &[&[1, 3], &[2], &[5]]
    };
    for &chunk in chunks {
        let offset = history.len();
        history.extend(chunk.iter().map(|&v| v as usize));
        let expected = fixture.reference_positions(
            &history,
            &positions[..history.len()],
            if factors { 2. } else { 1. },
            dtype.to_onnx(),
        );
        let outputs = execute(
            &mut session,
            chunk,
            offset,
            &positions[offset..history.len()],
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
    // Full-prefill must match the same scalar trajectory, not just the last ID.
    let expected = if positions == [0, 1, 2, 3] {
        fixture.reference(&history, if factors { 2. } else { 1. }, dtype.to_onnx())
    } else {
        fixture.reference_positions(
            &history,
            &positions[..history.len()],
            if factors { 2. } else { 1. },
            dtype.to_onnx(),
        )
    };
    let full = execute(
        &mut session,
        &[1, 3, 2, 5],
        0,
        positions,
        &BTreeMap::new(),
        &fixture.head_dims,
        dtype,
    );
    assert_outputs(&full, &expected, 4, 4, &fixture, dtype);
    if fixture.attention_window.is_some() {
        // Execute the wrong full-causal graph, rather than only evaluating a
        // scalar control. The same original mappings and RoPE positions remain.
        let mut wrong_graph = gguf::build(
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
        .unwrap()
        .graph;
        let attention_nodes = wrong_graph
            .nodes()
            .iter()
            .filter_map(|(id, node)| (node.op_type == "Attention").then_some(id))
            .collect::<Vec<_>>();
        for id in attention_nodes {
            assert!(wrong_graph.node(id).inputs()[3].is_some());
            wrong_graph.replace_input(id, 3, None);
        }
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
        let wrong_outputs = execute(
            &mut wrong,
            &[1, 3, 2, 5],
            0,
            positions,
            &BTreeMap::new(),
            &fixture.head_dims,
            dtype,
        );
        let original_window = fixture.attention_window.take();
        let wrong_expected = fixture.reference_positions(
            &history,
            positions,
            if factors { 2. } else { 1. },
            dtype.to_onnx(),
        );
        fixture.attention_window = original_window;
        assert_outputs(&wrong_outputs, &wrong_expected, 4, 4, &fixture, dtype);
        assert!(
            values(&wrong_outputs["logits"])
                .iter()
                .zip(&expected["logits"])
                .any(|(&a, &b)| (a - b).abs() > 0.00015 * (1. + b.abs())),
            "wrong full attention must differ at the same tolerance"
        );
    }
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
fn direct_ir_native_dense_matches_scalar_full_outputs_and_multistep_kv() {
    for (dims, factors, dtype) in [
        (vec![2, 4, 6], false, DataType::Float32),
        (vec![2, 2, 2], true, DataType::Float32),
        (vec![2, 4, 6], false, DataType::Float16),
        (vec![2, 4, 6], false, DataType::BFloat16),
    ] {
        assert_fixture(Fixture::new(24, dims), factors, dtype, &[0, 1, 2, 3], None);
    }
}
#[test]
fn direct_ir_native_packed_q4_matches_authored_levels_and_multistep_kv() {
    for dtype in [DataType::Float32, DataType::Float16] {
        let mut fixture = Fixture::new(32, vec![2, 4, 8]);
        fixture.pack_q4_0_weights();
        assert_fixture(fixture, false, dtype, &[0, 1, 2, 3], None);
    }
}

#[test]
fn llama_explicit_window_native_full_outputs_cached_boundaries_and_rope_positions() {
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        for positions in [[0, 1, 2, 3], [3, 7, 12, 19]] {
            for (window, field) in [(Some(2), Some(2)), (None, Some(0))] {
                let mut fixture = Fixture::new(24, vec![2, 4, 6]);
                fixture.attention_window = window;
                assert_fixture(fixture, false, dtype, &positions, field);
            }
        }
    }
}

mod scaled_profiles {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/scaled_dense_native_checks.rs"
    ));
}
