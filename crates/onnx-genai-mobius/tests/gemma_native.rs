//! Gemma direct split-half Native execution against an independent scalar.
//! The committed source is also consumed unchanged by the Python oracle driver.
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
        pub fn gemma() -> Self {
            Self::gemma_with_hidden(64)
        }
        pub fn gemma_with_hidden(hidden: usize) -> Self {
            let mut fixture = Self::new(hidden, vec![8, 8]);
            fixture.rotary_split_half = true;
            fixture.embedding_gain = (fixture.hidden as f32).sqrt();
            fixture.gelu_tanh = true;
            fixture.weights.remove("output.weight");
            fixture.wire.retain(|(name, ..)| name != "output.weight");
            for (name, values) in fixture
                .weights
                .iter_mut()
                .filter(|(name, _)| name.ends_with("norm.weight"))
            {
                for (i, v) in values.iter_mut().enumerate() {
                    *v = 0.65 + (i % 17) as f32 * 0.047;
                }
                fixture.wire.iter_mut().find(|(n, ..)| n == name).unwrap().3 =
                    values.iter().flat_map(|v| v.to_le_bytes()).collect();
            }
            fixture
        }
        /// Wire-only GGUF source. This helper deliberately does not render or
        /// encode ONNX, and shares the independent existing writer.
        pub fn gguf_bytes(&self) -> Vec<u8> {
            assert!(self.head_dims.iter().all(|&d| d == 8));
            let mut facts = vec![
                ("general.architecture".into(), 8, wire::string("gemma")),
                (
                    "gemma.vocab_size".into(),
                    4,
                    (self.vocab as u32).to_le_bytes().to_vec(),
                ),
                (
                    "gemma.block_count".into(),
                    4,
                    (self.head_dims.len() as u32).to_le_bytes().to_vec(),
                ),
                (
                    "gemma.embedding_length".into(),
                    4,
                    (self.hidden as u32).to_le_bytes().to_vec(),
                ),
                (
                    "gemma.feed_forward_length".into(),
                    4,
                    (2 * self.hidden as u32).to_le_bytes().to_vec(),
                ),
                (
                    "gemma.context_length".into(),
                    4,
                    64u32.to_le_bytes().to_vec(),
                ),
                (
                    "gemma.attention.head_count".into(),
                    4,
                    ((self.hidden / 8) as u32).to_le_bytes().to_vec(),
                ),
                (
                    "gemma.attention.head_count_kv".into(),
                    4,
                    1u32.to_le_bytes().to_vec(),
                ),
                (
                    "gemma.rope.freq_base".into(),
                    6,
                    10000f32.to_le_bytes().to_vec(),
                ),
                (
                    "gemma.attention.layer_norm_rms_epsilon".into(),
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
                fixture.vocab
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
    if wrong_control && let Some(path) = std::env::var_os("NXRT_GEMMA_ORACLE_SOURCE") {
        std::fs::write(path, &bytes).unwrap();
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
    // Inspect the actual compiled parameter, independently of the scalar fixture
    // and output tolerance: round-to-two-decimals is not primary Gemma semantics.
    // Identify the scalar on the actual token-lookup result, independent of
    // private SSA spelling. Its source table remains the original tied weight.
    let gain_nodes = model
        .graph
        .nodes()
        .iter()
        .filter(|(_, node)| {
            node.op_type == "Mul"
                && node
                    .inputs()
                    .first()
                    .copied()
                    .flatten()
                    .is_some_and(|input| {
                        let source = model.input_embedding.name.as_str();
                        let is_source_init = |raw| {
                            model.graph.initializers().contains_key(&raw)
                                && model.graph.value(raw).name.as_deref() == Some(source)
                        };
                        model.graph.nodes().values().any(|producer| {
                            if producer.domain() == onnx_runtime_ir::gguf_functions::DOMAIN
                                && producer.op_type == "GetRows"
                                && producer.outputs().contains(&Some(input))
                            {
                                return producer
                                    .inputs()
                                    .first()
                                    .copied()
                                    .flatten()
                                    .is_some_and(is_source_init);
                            }
                            producer.op_type == "Gather"
                                && producer.outputs().contains(&Some(input))
                                && producer.inputs().first().copied().flatten().is_some_and(
                                    |table| {
                                        model.graph.value(table).name.as_deref() == Some(source)
                                            || model.graph.value(table).producer().is_some_and(
                                                |id| {
                                                    let decode = model.graph.node(id);
                                                    matches!(
                                                        decode.op_type.as_str(),
                                                        "Cast" | "DequantizePacked"
                                                    ) && decode
                                                        .inputs()
                                                        .first()
                                                        .copied()
                                                        .flatten()
                                                        .is_some_and(is_source_init)
                                                },
                                            )
                                    },
                                )
                        })
                    })
        })
        .map(|(id, _)| id)
        .collect::<Vec<_>>();
    assert_eq!(
        gain_nodes.len(),
        1,
        "one gain on the actual raw token lookup"
    );
    let gain_id = model.graph.node(gain_nodes[0]).inputs()[1].unwrap();
    let gain = &model.graph.initializers()[&gain_id];
    let onnx_runtime_ir::WeightRef::Inline(gain) = gain else {
        panic!("lookup gain must be the actual inline F32 graph parameter");
    };
    assert_eq!(gain.dtype, DataType::Float32);
    assert!(gain.dims.is_empty());
    let actual_gain_bits = u32::from_le_bytes(gain.data.as_ref().try_into().unwrap());
    let primary_gain = (fixture.hidden as f32).sqrt();
    assert_eq!(
        actual_gain_bits,
        primary_gain.to_bits(),
        "compiled embedding.gain must use unrounded sqrtf(actual hidden width)"
    );
    if fixture.hidden == 32 {
        let rounded = (primary_gain * 100.).round() / 100.;
        assert_ne!(
            actual_gain_bits,
            rounded.to_bits(),
            "actual IR must reject the Python two-decimal gain difference"
        );
    }
    assert_eq!(model.input_vocab, fixture.vocab);
    let io = model.graph_info().unwrap();
    assert_eq!(io.inputs.len(), 2 + 2 * fixture.head_dims.len());
    let mut wrong_graph = model.graph.clone();
    assert_eq!(
        gain_nodes.len(),
        1,
        "wrong control removes only lookup gain, never raw tied output weights"
    );
    for id in gain_nodes {
        assert_eq!(wrong_graph.node(id).inputs()[1], Some(gain_id));
        // Disconnect through the public graph API before shortening the node,
        // so the gain initializer cannot retain a dangling consumer slot.
        assert_eq!(wrong_graph.replace_input(id, 1, None), Some(gain_id));
        wrong_graph.truncate_inputs(id, 1);
        let mut node = wrong_graph.node_mut(id);
        node.set_op_type("Identity");
        node.attributes_mut().clear();
    }
    assert!(wrong_graph.value(gain_id).consumers().is_empty());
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
        let mut adjacent_fixture = Fixture::gemma();
        adjacent_fixture.embedding_gain = 1.;
        let adjacent = adjacent_fixture.reference(&[1, 3, 2], 1., dtype.to_onnx());
        assert_outputs(&actual, &adjacent, 3, 3, &adjacent_fixture, dtype);
        for name in ["logits", "present.1.key"] {
            let values = values(&actual[name]);
            assert!(
                values
                    .iter()
                    .zip(&correct[name])
                    .any(|(&a, &e)| (a - e).abs() > 0.00015 * (1. + e.abs())),
                "wrong missing lookup gain must fail the same complete numeric acceptance for {name}"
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
fn gemma_native_effective_norm_gelu_tanh_tied_raw_output_matches_scalar_wrong_gain_control() {
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        assert_fixture(Fixture::gemma(), dtype, dtype == DataType::Float32);
    }
}
#[test]
fn gemma_native_authored_q4_effective_norm_gelu_matches_scalar_multistep() {
    for dtype in [DataType::Float32, DataType::Float16] {
        let mut fixture = Fixture::gemma();
        fixture.pack_q4_0_weights();
        assert_fixture(fixture, dtype, false);
    }
}

#[test]
fn gemma_native_non_square_lookup_gain_keeps_unrounded_primary_semantics() {
    let fixture = Fixture::gemma_with_hidden(32);
    assert_ne!(
        fixture.embedding_gain,
        (fixture.embedding_gain * 100.).round() / 100.
    );
    assert_fixture(fixture, DataType::Float32, false);
}
