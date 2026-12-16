//! Complete routed-expert Native decoder against the canonical independent scalar.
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
        pub fn qwen3moe(selected: usize, per_layer_width: bool) -> Self {
            let mut fixture = Self::new(32, vec![8, 8]);
            fixture.rotary_split_half = true;
            fixture.per_head_qk_norm = true;
            fixture.routed_experts = Some((4, selected));
            for layer in 0..2 {
                for role in ["gate", "up", "down"] {
                    let name = format!("blk.{layer}.ffn_{role}.weight");
                    fixture.weights.remove(&name);
                    fixture.wire.retain(|(key, _, _, _)| key != &name);
                }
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
                fixture.add(format!("blk.{layer}.ffn_gate_inp.weight"), &[4, 32], false);
                let width = if per_layer_width && layer == 1 {
                    64
                } else {
                    32
                };
                for (kind, shape) in [
                    ("gate", [4, width, 32]),
                    ("up", [4, width, 32]),
                    ("down", [4, 32, width]),
                ] {
                    fixture.add(format!("blk.{layer}.ffn_{kind}_exps.weight"), &shape, false);
                }
            }
            fixture
        }
        pub fn gguf_bytes(&self) -> Vec<u8> {
            let (_, selected) = self.routed_experts.unwrap();
            let widths = (0..self.head_dims.len())
                .map(|i| {
                    self.weights[&format!("blk.{i}.ffn_gate_exps.weight")].len() / 4 / self.hidden
                })
                .collect::<Vec<_>>();
            let mut facts = vec![("general.architecture".into(), 8, wire::string("qwen3moe"))];
            for (name, value) in [
                ("vocab_size", self.vocab),
                ("block_count", self.head_dims.len()),
                ("embedding_length", self.hidden),
                ("context_length", 64),
                ("attention.head_count", 4),
                ("attention.head_count_kv", 1),
                ("expert_count", 4),
                ("expert_used_count", selected),
                ("feed_forward_length", widths[0] * selected),
            ] {
                facts.push((
                    format!("qwen3moe.{name}"),
                    4,
                    (value as u32).to_le_bytes().to_vec(),
                ));
            }
            if widths.iter().all(|&w| w == widths[0]) {
                facts.push((
                    "qwen3moe.expert_feed_forward_length".into(),
                    4,
                    (widths[0] as u32).to_le_bytes().to_vec(),
                ));
            } else {
                let mut array = 4u32.to_le_bytes().to_vec();
                array.extend((widths.len() as u64).to_le_bytes());
                for w in widths {
                    array.extend((w as u32).to_le_bytes());
                }
                facts.push(("qwen3moe.expert_feed_forward_length".into(), 9, array));
            }
            for (name, value) in [
                ("rope.freq_base", 10000f32),
                ("attention.layer_norm_rms_epsilon", 0.00001),
            ] {
                facts.push((format!("qwen3moe.{name}"), 6, value.to_le_bytes().to_vec()));
            }
            if self.wire.iter().any(|t| t.1 == 2) {
                facts.push((
                    "general.quantization_version".into(),
                    4,
                    2u32.to_le_bytes().to_vec(),
                ));
            }
            wire::container(&facts, &self.wire)
        }
        pub fn pack_expert_banks(&mut self) {
            for (seed, (name, kind, shape, payload)) in self.wire.iter_mut().enumerate() {
                if shape.len() != 3 {
                    continue;
                }
                assert_eq!(shape[2] % 32, 0);
                let values = self.weights.get_mut(name).unwrap();
                let mut packed = Vec::new();
                for (block_index, block) in values.chunks_exact_mut(32).enumerate() {
                    let scale = half::f16::from_f32(0.0625);
                    packed.extend(scale.to_bits().to_le_bytes());
                    let mut nibbles = [0u8; 32];
                    for (i, value) in block.iter_mut().enumerate() {
                        let nibble = ((i * 7 + seed * 3 + block_index * 5) % 16) as u8;
                        nibbles[i] = nibble;
                        *value = (f32::from(nibble) - 8.) * scale.to_f32();
                    }
                    for i in 0..16 {
                        packed.push(nibbles[i] | (nibbles[i + 16] << 4));
                    }
                }
                *kind = 2;
                *payload = packed;
            }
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
                fixture.weights[if fixture.weights.contains_key("output.weight") {
                    "output.weight"
                } else {
                    "token_embd.weight"
                }]
                .len()
                    / fixture.hidden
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
    if wrong_control && let Some(path) = std::env::var_os("NXRT_QWEN3MOE_ORACLE_SOURCE") {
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
    assert_eq!(model.input_vocab, fixture.vocab);
    let io = model.graph_info().unwrap();
    assert_eq!(io.inputs.len(), 2 + 2 * fixture.head_dims.len());
    let mut wrong_graph = model.graph.clone();
    let renormalizers = wrong_graph
        .nodes()
        .iter()
        .filter_map(|(id, node)| {
            if node.op_type != "Div" || node.inputs().len() != 2 {
                return None;
            }
            let numerator = wrong_graph.value(node.inputs()[0]?).producer()?;
            if wrong_graph.node(numerator).op_type != "TopK" {
                return None;
            }
            let denominator = wrong_graph.value(node.inputs()[1]?).producer()?;
            let clip = wrong_graph.node(denominator);
            if clip.op_type != "Clip" {
                return None;
            }
            let sum = wrong_graph.node(wrong_graph.value(clip.inputs()[0]?).producer()?);
            (sum.op_type == "ReduceSum" && sum.inputs()[0] == node.inputs()[0]).then_some(id)
        })
        .collect::<Vec<_>>();
    assert_eq!(renormalizers.len(), fixture.head_dims.len());
    for id in renormalizers {
        wrong_graph.replace_input(id, 1, None);
        wrong_graph.truncate_inputs(id, 1);
        let mut node = wrong_graph.node_mut(id);
        node.set_op_type("Identity");
        node.attributes_mut().clear();
    }
    let packed = fixture.wire.iter().filter(|t| t.1 == 2).count();
    if packed > 0 {
        let gguf_packed_nodes = model
            .graph
            .nodes()
            .iter()
            .filter(|(_, node)| {
                node.domain() == onnx_runtime_ir::gguf_functions::DOMAIN
                    && matches!(
                        node.op_type.as_str(),
                        "MulMat" | "MulMatId" | "GetRows" | "Dequantize"
                    )
            })
            .count();
        assert!(
            gguf_packed_nodes >= packed,
            "packed banks are packaged into pkg.gguf ops backed by standard ONNX opset-29 model-local functions (got {gguf_packed_nodes}, expected >= {packed})"
        );
        assert_eq!(
            model
                .graph
                .nodes()
                .iter()
                .filter(|(_, node)| {
                    node.domain() == onnx_runtime_ir::gguf_functions::DOMAIN
                        && node.op_type == "MulMatId"
                })
                .count(),
            3 * fixture.head_dims.len()
        );
        assert!(
            !model
                .graph
                .nodes()
                .iter()
                .any(|(_, node)| node.op_type == "PackedGroupedMatMul"
                    || node.domain().starts_with("pkg.nxrt")),
            "EP-private runtime fusion is not authored by the model"
        );
    }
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
    if packed > 0 {
        // Inspect the actual CPU executor graph after EP-scoped optimization,
        // rather than treating the raw standard graph as a memory claim.
        assert!(
            !session
                .graph()
                .nodes()
                .iter()
                .any(|(_, node)| node.op_type == "DequantizePacked"),
            "this CPU executor must fuse packed expert projections before executing the complete bank decode"
        );
        let selected_ops = session
            .graph()
            .nodes()
            .iter()
            .filter(|(_, node)| {
                matches!(
                    node.op_type.as_str(),
                    "PackedGroupedMatMul" | "SoftmaxFirstRoutedMoE" | "QuantizedRoutedMoE"
                )
            })
            .count();
        assert!(
            selected_ops > 0,
            "actual selected-expert CPU fusion must be present"
        );
        for (name, code, _, _) in fixture.wire.iter().filter(|tensor| tensor.1 == 2) {
            assert_eq!(*code, 2);
            let (_, value) = session
                .graph()
                .values()
                .iter()
                .find(|(_, value)| value.name.as_deref() == Some(name.as_str()))
                .expect("actual original packed bank remains a source of the CPU graph");
            assert_eq!(value.tensor_dtype(), Some(DataType::Uint8));
        }
    }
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
    if wrong_control {
        let tokens = Tensor::from_i64(&[1, 1], &[1]).unwrap();
        let error = session.run(&[("input_ids", &tokens)]).unwrap_err();
        assert!(
            error.to_string().contains("position_ids"),
            "missing input must retain its actual field: {error}"
        );
        assert_eq!(
            policy.live.load(Ordering::SeqCst),
            1,
            "failed invocation retains original mapping for healthy retry"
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
        let actual_logits = values(&actual["logits"]);
        assert!(
            actual_logits
                .iter()
                .zip(&correct["logits"])
                .any(|(&a, &e)| (a - e).abs() > 0.00015 * (1. + e.abs())),
            "removing actual selected-probability renormalization must fail full-logit acceptance"
        );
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
fn qwen3moe_native_f32_full_prefill_multistep_kv_matches_scalar() {
    for dtype in [DataType::Float32, DataType::Float16, DataType::BFloat16] {
        assert_fixture(
            Fixture::qwen3moe(2, false),
            dtype,
            dtype == DataType::Float32,
        );
    }
}
#[test]
fn qwen3moe_native_q4_original_expert_banks_match_scalar_multistep() {
    for dtype in [DataType::Float32, DataType::Float16] {
        let mut fixture = Fixture::qwen3moe(2, true);
        fixture.pack_expert_banks();
        assert_fixture(fixture, dtype, false);
    }
}
#[test]
fn qwen3moe_native_topk_boundaries_and_per_layer_widths_match_scalar() {
    for selected in [1, 4] {
        let mut fixture = Fixture::qwen3moe(selected, true);
        if selected == 1 {
            fixture.weights.remove("output.weight");
            fixture.wire.retain(|(n, _, _, _)| n != "output.weight");
        }
        assert_fixture(fixture, DataType::Float32, false);
    }
}
#[test]
fn qwen3moe_invalid_expert_source_and_topk_refuse_then_valid_retry() {
    let valid = Fixture::qwen3moe(2, false);
    let mut missing = Fixture::qwen3moe(2, false);
    missing
        .wire
        .retain(|(name, _, _, _)| name != "blk.0.ffn_up_exps.weight");
    let mut invalid = Fixture::qwen3moe(5, false);
    invalid.routed_experts = Some((4, 5));
    for fixture in [missing, invalid] {
        let bytes = fixture.gguf_bytes();
        let index = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
        let error = match gguf::inspect_headers(
            &index,
            BuildOptions {
                sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
                context_limit: None,
                cache_dtype: DataType::Float32,
                max_layers: 16,
                max_tensors: 1000,
                max_nodes: 2000,
                max_inline_bytes: 65536,
            },
            None,
        ) {
            Ok(_) => panic!("invalid expert source admitted"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("expert") || error.to_string().contains("ffn_up_exps"),
            "{error}"
        );
    }
    let bytes = valid.gguf_bytes();
    let mut unknown = onnx_runtime_loader::gguf_index(&bytes, bytes.len() as u64).unwrap();
    unknown.metadata.insert(
        "qwen3moe.expert_shared_count",
        onnx_runtime_loader::GgufMetadataValue::Uint32(1),
    );
    let error = match gguf::inspect_headers(
        &unknown,
        BuildOptions {
            sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
            context_limit: None,
            cache_dtype: DataType::Float32,
            max_layers: 16,
            max_tensors: 1000,
            max_nodes: 2000,
            max_inline_bytes: 65536,
        },
        None,
    ) {
        Ok(_) => panic!("unimplemented shared-expert fact admitted"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("qwen3moe.expert_shared_count"),
        "{error}"
    );
    assert_fixture(valid, DataType::Float32, false);
}
