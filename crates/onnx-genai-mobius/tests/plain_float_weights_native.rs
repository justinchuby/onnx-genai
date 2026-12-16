//! Original plain F16/BF16 weights, independently of F32 KV cache storage.
use onnx_genai_mobius::gguf::{self, BuildOptions};
use onnx_runtime_ir::{DataType, WeightRef};
use onnx_runtime_loader::{
    KeyedWeightFile, OnnxLoadLimits, OpenedWeightSource, bind_graph_keyed_weights,
};
use onnx_runtime_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::{
    collections::{BTreeMap, BTreeSet},
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
};
#[derive(Clone, Copy)]
enum Storage {
    F16,
    BF16,
    Mixed,
    Fp8Embedding,
}
const FP8_VALUES: [(u8, f32); 8] = [
    (0x00, 0.),
    (0x01, 0.001953125),
    (0x88, -0.015625),
    (0x24, 0.1875),
    (0xa9, -0.28125),
    (0x34, 0.75),
    (0x3a, 1.25),
    (0xc3, -2.75),
];
mod oracle {
    use super::DataType;
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/gguf_decoder_oracle.rs"
    ));
    impl Fixture {
        pub(super) fn plain(qwen3: bool, tied: bool, storage: super::Storage) -> Self {
            let mut f = Self::new(32, vec![8, 8]);
            f.rotary_split_half = qwen3;
            f.per_head_qk_norm = qwen3;
            if qwen3 {
                for layer in 0..2 {
                    for (kind, offset) in [("q", 0.61f32), ("k", 0.83f32)] {
                        let name = format!("blk.{layer}.attn_{kind}_norm.weight");
                        let v = (0..8)
                            .map(|i| offset + i as f32 * 0.09 + layer as f32 * 0.03)
                            .collect::<Vec<_>>();
                        f.wire.push((
                            name.clone(),
                            0,
                            vec![8],
                            v.iter().flat_map(|v| v.to_le_bytes()).collect(),
                        ));
                        f.weights.insert(name, v);
                    }
                }
            } else {
                for layer in 0..2 {
                    for (kind, rows) in [("q", 32), ("k", 8), ("v", 8)] {
                        f.add(format!("blk.{layer}.attn_{kind}.bias"), &[rows], false);
                    }
                }
            }
            if tied {
                f.weights.remove("output.weight");
                f.wire.retain(|(name, _, _, _)| name != "output.weight");
            }
            for (ordinal, (name, kind, _, payload)) in f.wire.iter_mut().enumerate() {
                let values = f.weights.get_mut(name).unwrap();
                // Normalization weights must exercise actual storage/casts too.
                if name.ends_with("norm.weight")
                    && !name.contains("attn_q_norm")
                    && !name.contains("attn_k_norm")
                {
                    for (i, v) in values.iter_mut().enumerate() {
                        *v = 0.71 + (i % 11) as f32 * 0.037;
                    }
                }
                let dtype = match storage {
                    super::Storage::F16 => DataType::Float16,
                    super::Storage::BF16 => DataType::BFloat16,
                    super::Storage::Fp8Embedding if name == "token_embd.weight" => {
                        DataType::Float8E4M3FN
                    }
                    super::Storage::Fp8Embedding => DataType::Float32,
                    super::Storage::Mixed => {
                        if name == "token_embd.weight"
                            || name.contains("_q_norm")
                            || name.contains("_k_norm")
                        {
                            DataType::BFloat16
                        } else if name == "output.weight" || name.ends_with(".bias") {
                            DataType::Float16
                        } else {
                            match ordinal % 3 {
                                0 => DataType::Float32,
                                1 => DataType::Float16,
                                _ => DataType::BFloat16,
                            }
                        }
                    }
                };
                payload.clear();
                *kind = match dtype {
                    DataType::Float16 => 1,
                    DataType::BFloat16 => 30,
                    DataType::Float8E4M3FN => 43,
                    DataType::Float32 => 0,
                    _ => unreachable!(),
                };
                for (i, v) in values.iter_mut().enumerate() {
                    match dtype {
                        DataType::Float16 => {
                            let bits = half::f16::from_f32(*v).to_bits();
                            payload.extend(bits.to_le_bytes());
                            *v = half::f16::from_bits(bits).to_f32();
                        }
                        DataType::BFloat16 => {
                            let bits = half::bf16::from_f32(*v).to_bits();
                            payload.extend(bits.to_le_bytes());
                            *v = half::bf16::from_bits(bits).to_f32();
                        }
                        DataType::Float32 => payload.extend(v.to_le_bytes()),
                        DataType::Float8E4M3FN => {
                            let (code, value) =
                                super::FP8_VALUES[(i + i / 32) % super::FP8_VALUES.len()];
                            payload.push(code);
                            *v = value;
                        }
                        _ => unreachable!(),
                    }
                }
            }
            f
        }
        pub(super) fn plain_bytes(&self, qwen3: bool) -> Vec<u8> {
            let ns = if qwen3 { "qwen3" } else { "llama" };
            let mut facts = vec![("general.architecture".into(), 8, wire::string(ns))];
            for (suffix, value) in [
                ("vocab_size", 7u32),
                ("block_count", 2),
                ("embedding_length", 32),
                ("context_length", 64),
                ("feed_forward_length", 64),
                ("attention.head_count", 4),
                ("attention.head_count_kv", 1),
            ] {
                facts.push((format!("{ns}.{suffix}"), 4, value.to_le_bytes().to_vec()));
            }
            facts.extend([
                (
                    format!("{ns}.rope.freq_base"),
                    6,
                    10000f32.to_le_bytes().to_vec(),
                ),
                (
                    format!("{ns}.attention.layer_norm_rms_epsilon"),
                    6,
                    0.00001f32.to_le_bytes().to_vec(),
                ),
            ]);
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

fn assert_plain(storage: Storage, qwen3: bool, tied: bool) {
    let fixture = Fixture::plain(qwen3, tied, storage);
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original.gguf");
    std::fs::write(&path, fixture.plain_bytes(qwen3)).unwrap();
    let policy = Arc::new(MappingPolicy::default());
    let source = OpenedWeightSource::open_confined(dir.path(), "original.gguf", "original.gguf")
        .unwrap()
        .admit_and_map(policy.clone(), || Ok(()))
        .unwrap();
    let index = source.gguf_index().unwrap();
    let admitted_group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let mut seen = BTreeSet::new();
    for (name, kind, shape, payload) in &fixture.wire {
        let dtype = match kind {
            0 => DataType::Float32,
            1 => DataType::Float16,
            30 => DataType::BFloat16,
            43 => DataType::Float8E4M3FN,
            _ => panic!("not a plainfloat wire tensor"),
        };
        seen.insert(*kind);
        let t = &index.tensors[name];
        assert_eq!(t.storage.dtype, dtype);
        assert_eq!(
            t.storage.shape,
            shape.iter().map(|&v| v as usize).collect::<Vec<_>>()
        );
        assert_eq!(t.storage.bytes, payload.len());
        assert!(t.packed_format.is_none());
        let lanes = if *kind == 0 {
            payload
                .chunks_exact(4)
                .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
                .collect::<Vec<_>>()
        } else if *kind == 43 {
            payload
                .iter()
                .map(|b| FP8_VALUES.iter().find(|(code, _)| code == b).unwrap().1)
                .collect()
        } else {
            payload
                .chunks_exact(2)
                .map(|v| {
                    let bits = u16::from_le_bytes(v.try_into().unwrap());
                    if *kind == 1 {
                        half::f16::from_bits(bits).to_f32()
                    } else {
                        half::bf16::from_bits(bits).to_f32()
                    }
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(
            lanes, fixture.weights[name],
            "scalar must use actual rounded source bytes"
        );
    }
    match storage {
        Storage::F16 => assert_eq!(seen, BTreeSet::from([1])),
        Storage::BF16 => assert_eq!(seen, BTreeSet::from([30])),
        Storage::Mixed => assert_eq!(seen, BTreeSet::from([0, 1, 30])),
        Storage::Fp8Embedding => assert_eq!(seen, BTreeSet::from([0, 43])),
    }
    let model = gguf::build(
        &admitted_group,
        BuildOptions {
            sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
            context_limit: None,
            cache_dtype: DataType::Float32,
            max_layers: 16,
            max_tensors: 1000,
            max_nodes: 2000,
            max_inline_bytes: 65536,
        },
    );
    if matches!(storage, Storage::Fp8Embedding) && tied {
        let error = match model {
            Ok(_) => panic!("unsupported FP8 output projection widened the original table"),
            Err(error) => error.to_string(),
        };
        assert!(
            error.contains("token_embd.weight") && error.contains("selected-row lookup"),
            "{error}"
        );
        return;
    }
    let model = model.unwrap();
    for (name, kind, _, _) in &fixture.wire {
        let (&id, weight) = model
            .graph
            .initializers()
            .iter()
            .find(|(id, _)| {
                model
                    .graph
                    .values()
                    .get(**id)
                    .expect("initializer has graph value")
                    .name
                    .as_deref()
                    == Some(name.as_str())
            })
            .unwrap();
        let dtype = index.tensors[name].storage.dtype;
        assert_eq!(weight.dtype(), dtype);
        let casts_to_f32 = |source| {
            model.graph.nodes().values().any(|n| {
                n.op_type == "Cast"
                    && n.inputs().first() == Some(&Some(source))
                    && matches!(
                        n.attributes.get("to"),
                        Some(onnx_runtime_ir::Attribute::Int(1))
                    )
            })
        };
        let packaged_half_mulmat = |source| {
            model.graph.nodes().values().any(|n| {
                n.domain() == onnx_runtime_ir::gguf_functions::DOMAIN
                    && n.op_type == "MulMat"
                    && n.inputs().get(1) == Some(&Some(source))
            })
        };
        if *kind != 0 {
            if name == "token_embd.weight" {
                let rows = model
                    .graph
                    .nodes()
                    .values()
                    .find(|n| n.op_type == "Gather" && n.inputs().first() == Some(&Some(id)))
                    .and_then(|n| n.outputs()[0])
                    .expect("gather original narrow rows before casting");
                assert!(casts_to_f32(rows));
                assert_eq!(casts_to_f32(id) || packaged_half_mulmat(id), tied);
            } else {
                assert!(casts_to_f32(id) || packaged_half_mulmat(id));
            }
        }
    }
    if tied {
        assert!(
            !model
                .source_bindings
                .iter()
                .any(|t| t.name == "output.weight")
        );
        assert_eq!(
            model
                .source_bindings
                .iter()
                .filter(|t| t.name == "token_embd.weight")
                .count(),
            1
        );
    }
    // Reject a real source/declared dtype disagreement, then retry the unmodified graph.
    let mut bad = model.graph.clone();
    let id = bad
        .initializers()
        .keys()
        .copied()
        .find(|id| {
            bad.values()
                .get(*id)
                .expect("initializer has graph value")
                .name
                .as_deref()
                == Some("token_embd.weight")
        })
        .unwrap();
    let dims = index.tensors["token_embd.weight"].storage.shape.clone();
    bad.set_initializer(
        id,
        WeightRef::Unresolved {
            dtype: DataType::Float32,
            dims,
        },
    );
    let error = match bind_graph_keyed_weights(
        bad,
        &[KeyedWeightFile::gguf_source(source.clone())],
        Some(policy.clone()),
        &OnnxLoadLimits::default(),
    ) {
        Ok(_) => panic!("wrong source dtype must reject"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("dtype") || error.to_string().contains("requires"),
        "{error:#}"
    );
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
    assert_eq!(policy.reserves.load(Ordering::SeqCst), 1);
    for (name, _, _, payload) in &fixture.wire {
        let value = session.initializer_store().named_initializer(name).unwrap();
        assert_eq!(value.bytes().unwrap(), payload);
        assert_eq!(value.weight().dtype(), index.tensors[name].storage.dtype);
        assert_eq!(
            session
                .initializer_store()
                .external_mmap_provenance(value.weight())
                .unwrap()
                .0,
            source.mapping().identity()
        );
    }
    let mut history = Vec::new();
    let mut cache = BTreeMap::new();
    for chunk in [&[1i64, 3][..], &[2i64][..], &[5i64][..]] {
        let offset = history.len();
        history.extend(chunk.iter().map(|&v| v as usize));
        let expected = fixture.reference(&history, 1., DataType::Float32.to_onnx());
        let actual = execute(
            &mut session,
            chunk,
            offset,
            &cache,
            &fixture.head_dims,
            DataType::Float32,
        );
        assert_outputs(
            &actual,
            &expected,
            chunk.len(),
            history.len(),
            &fixture,
            DataType::Float32,
        );
        cache = actual
            .into_iter()
            .filter(|(name, _)| name.starts_with("present."))
            .collect();
    }
    let full = execute(
        &mut session,
        &[1, 3, 2, 5],
        0,
        &BTreeMap::new(),
        &fixture.head_dims,
        DataType::Float32,
    );
    assert_outputs(
        &full,
        &fixture.reference(&history, 1., DataType::Float32.to_onnx()),
        4,
        4,
        &fixture,
        DataType::Float32,
    );
    let escaped = session
        .initializer_store()
        .named_initializer("token_embd.weight")
        .unwrap();
    drop(index);
    drop(admitted_group);
    drop(source);
    drop(session);
    drop(cache);
    drop(full);
    assert_eq!(policy.live.load(Ordering::SeqCst), 1);
    assert!(!escaped.bytes().unwrap().is_empty());
    drop(escaped);
    assert_eq!(policy.live.load(Ordering::SeqCst), 0);
}
#[test]
fn original_all_f16_weights_match_scalar_full_prefill_decode_and_kv() {
    assert_plain(Storage::F16, false, false);
}
#[test]
fn original_all_bf16_weights_match_scalar_full_prefill_decode_and_kv() {
    assert_plain(Storage::BF16, false, false);
}
#[test]
fn mixed_plain_weights_with_qwen3_head_norms_match_scalar_full_outputs() {
    assert_plain(Storage::Mixed, true, false);
}
#[test]
fn mixed_plain_weights_tied_embedding_output_keep_original_binding_and_values() {
    assert_plain(Storage::Mixed, false, true);
}

#[test]
fn gguf_fp8_embedding_gathers_original_rows_before_widening() {
    assert_plain(Storage::Fp8Embedding, false, false);
    assert_plain(Storage::Fp8Embedding, false, true);
}
