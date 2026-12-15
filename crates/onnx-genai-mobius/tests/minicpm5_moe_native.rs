//! MiniCPM5 MoE source-to-Native parity against an independent scalar decoder.
use onnx_genai_metadata::SequenceInputKind;
use onnx_genai_mobius::{
    builder::Limits,
    gguf::{self, BuildOptions},
};
use onnx_runtime_ir::DataType;
use onnx_runtime_loader::{
    AdmittedGgufGroup, GgufMetadataValue, KeyedWeightFile, OpenedWeightSource,
};
use onnx_runtime_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::{collections::BTreeMap, path::Path, sync::Arc};

#[path = "support/build_gguf_lora.rs"]
mod wire;

const D: usize = 32;
const HEADS: usize = 2;
const Q: usize = D * HEADS;
const E: usize = 3;
const V: usize = 5;
const L: usize = 2;
const EPS: f32 = 1e-5;
const BASE: f32 = 107.;

struct Fixture {
    bytes: Vec<u8>,
    weights: BTreeMap<String, Vec<f32>>,
    routing: Router,
}

#[derive(Clone, Copy)]
enum Router {
    Sigmoid,
    Softmax,
}

impl Fixture {
    fn new(routing: Router, packed: bool, shared: bool) -> Self {
        let mut facts = vec![(
            "general.architecture".into(),
            8,
            wire::string("minicpm5_moe"),
        )];
        if packed {
            facts.push((
                "general.quantization_version".into(),
                4,
                2u32.to_le_bytes().to_vec(),
            ));
        }
        for (key, x) in [
            ("block_count", L),
            ("embedding_length", D),
            ("context_length", 16),
            ("vocab_size", V),
            ("feed_forward_length", D + 3),
            ("leading_dense_block_count", 1),
            ("attention.head_count", HEADS),
            ("attention.head_count_kv", 1),
            ("attention.key_length", D),
            ("attention.value_length", D),
            ("rope.dimension_count", D),
            ("expert_count", E),
            ("expert_used_count", 2),
            ("expert_feed_forward_length", D),
            ("expert_shared_count", usize::from(shared)),
        ] {
            facts.push((
                format!("minicpm5_moe.{key}"),
                4,
                (x as u32).to_le_bytes().to_vec(),
            ));
        }
        if matches!(routing, Router::Softmax) {
            facts.push((
                "minicpm5_moe.expert_gating_func".into(),
                4,
                1u32.to_le_bytes().to_vec(),
            ));
        }
        facts.push((
            "minicpm5_moe.expert_weights_norm".into(),
            7,
            vec![u8::from(matches!(routing, Router::Sigmoid))],
        ));
        for (key, x) in [
            ("rope.freq_base", BASE),
            ("attention.layer_norm_rms_epsilon", EPS),
            ("expert_weights_scale", 1.75),
        ] {
            facts.push((format!("minicpm5_moe.{key}"), 6, x.to_le_bytes().to_vec()));
        }
        let mut tensors = vec![];
        let mut weights = BTreeMap::new();
        let mut add = |name: &str, shape: &[usize], data: Vec<f32>, bank: bool| {
            let (kind, bytes) = if bank && packed {
                let mut bytes = vec![];
                for block in data.chunks_exact(32) {
                    // Every authored value is exactly representable by this Q4_0 block.
                    bytes.extend(0x2800u16.to_le_bytes()); // F16 scale 1/32.
                    let nibble = |i| (block[i] * 32. + 8.) as u8;
                    bytes.extend((0..16).map(|i| nibble(i) | (nibble(i + 16) << 4)));
                }
                (2, bytes)
            } else {
                (0, data.iter().flat_map(|n| n.to_le_bytes()).collect())
            };
            assert_eq!(data.len(), shape.iter().product::<usize>());
            weights.insert(name.to_owned(), data);
            tensors.push((
                name.to_owned(),
                kind,
                shape.iter().map(|&n| n as u64).collect(),
                bytes,
            ));
        };
        let values = |rows, cols, seed, scale| {
            (0..rows * cols)
                .map(|i| ((i * 19 + (i / cols) * 11 + seed * 13) % 15) as f32 * scale - 7. * scale)
                .collect::<Vec<_>>()
        };
        add(
            "token_embd.weight",
            &[V, D],
            values(V, D, 1, 1. / 24.),
            false,
        );
        add("output_norm.weight", &[D], vec![1.; D], false);
        if shared {
            add("output.weight", &[V, D], values(V, D, 2, 1. / 32.), false);
        }
        for layer in 0..L {
            let mut put = |role: &str, shape: &[usize], data, bank| {
                add(&format!("blk.{layer}.{role}"), shape, data, bank);
            };
            put(
                "attn_norm.weight",
                &[D],
                (0..D).map(|i| 0.75 + i as f32 / 64.).collect(),
                false,
            );
            put(
                "ffn_norm.weight",
                &[D],
                (0..D).map(|i| 1.25 - i as f32 / 64.).collect(),
                false,
            );
            for (j, (role, rows, cols)) in [
                ("attn_q", Q, D),
                ("attn_k", D, D),
                ("attn_v", D, D),
                ("attn_gate", Q, D),
                ("attn_output", D, Q),
            ]
            .into_iter()
            .enumerate()
            {
                put(
                    &format!("{role}.weight"),
                    &[rows, cols],
                    values(rows, cols, layer + j, 1. / 48.),
                    false,
                );
            }
            if layer == 0 {
                put(
                    "ffn_gate.weight",
                    &[D + 3, D],
                    values(D + 3, D, 1, 1. / 48.),
                    false,
                );
                put(
                    "ffn_up.weight",
                    &[D + 3, D],
                    values(D + 3, D, 2, 1. / 48.),
                    false,
                );
                put(
                    "ffn_down.weight",
                    &[D, D + 3],
                    values(D, D + 3, 3, 1. / 48.),
                    false,
                );
            } else {
                for (i, name) in ["gate", "up", "down"].into_iter().enumerate() {
                    put(
                        &format!("ffn_{name}_exps.weight"),
                        &[E, D, D],
                        values(E * D, D, i + 4, 1. / 32.),
                        true,
                    );
                    if shared {
                        put(
                            &format!("ffn_{name}_shexp.weight"),
                            &[D, D],
                            values(D, D, i + 8, 1. / 48.),
                            false,
                        );
                    }
                }
                put("exp_probs_b.bias", &[E], vec![2., -0.3, 0.1], false);
                put(
                    "ffn_gate_inp.weight",
                    &[E, D],
                    values(E, D, 5, 1. / 32.),
                    false,
                );
            }
        }
        Self {
            bytes: wire::container(&facts, &tensors),
            weights,
            routing,
        }
    }

    fn forward(&self, ids: &[i64], positions: &[i64], wrong: Wrong) -> BTreeMap<String, Vec<f32>> {
        let mut output = BTreeMap::new();
        let mut x = ids
            .iter()
            .map(|&id| {
                self.weights["token_embd.weight"]
                    .chunks_exact(D)
                    .nth(id as usize)
                    .unwrap()
                    .to_vec()
            })
            .collect::<Vec<_>>();
        for l in 0..L {
            let weights = |role: &str| self.weights[&format!("blk.{l}.{role}")].as_slice();
            let linear = |name: &str, x: &[f32]| affine(weights(&format!("{name}.weight")), x);
            let norm = x
                .iter()
                .map(|row| rms(row, weights("attn_norm.weight")))
                .collect::<Vec<_>>();
            let q = norm
                .iter()
                .zip(positions)
                .map(|(n, &p)| rope(linear("attn_q", n), p))
                .collect::<Vec<_>>();
            let k = norm
                .iter()
                .zip(positions)
                .map(|(n, &p)| rope(linear("attn_k", n), p))
                .collect::<Vec<_>>();
            let v = norm.iter().map(|n| linear("attn_v", n)).collect::<Vec<_>>();
            output.insert(
                format!("present.{l}.key"),
                k.iter().flatten().copied().collect(),
            );
            output.insert(
                format!("present.{l}.value"),
                v.iter().flatten().copied().collect(),
            );
            for t in 0..x.len() {
                let gate = linear("attn_gate", &norm[t]);
                let mut context = vec![];
                for h in 0..HEADS {
                    let query = &q[t][h * D..(h + 1) * D];
                    let probabilities = softmax(
                        k[..=t]
                            .iter()
                            .map(|key| dot(query, key) / (D as f32).sqrt())
                            .collect(),
                    );
                    context.extend((0..D).map(|d| {
                        let raw = probabilities
                            .iter()
                            .zip(&v)
                            .map(|(&p, row)| p * row[d])
                            .sum::<f32>();
                        if matches!(wrong, Wrong::NoAttentionGate) {
                            raw
                        } else {
                            raw * sigmoid(gate[h * D + d])
                        }
                    }));
                }
                add_in_place(&mut x[t], &linear("attn_output", &context));
                let n = rms(&x[t], weights("ffn_norm.weight"));
                let swiglu = |gate: Vec<f32>, up: Vec<f32>| {
                    gate.into_iter()
                        .zip(up)
                        .map(|(a, b)| a * sigmoid(a) * b)
                        .collect::<Vec<_>>()
                };
                if l == 0 {
                    let inner = swiglu(linear("ffn_gate", &n), linear("ffn_up", &n));
                    add_in_place(&mut x[t], &linear("ffn_down", &inner));
                    continue;
                }
                let logits = linear("ffn_gate_inp", &n);
                let scores = match self.routing {
                    Router::Sigmoid => logits.into_iter().map(sigmoid).collect(),
                    Router::Softmax => softmax(logits),
                };
                let bias = weights("exp_probs_b.bias");
                let selection = |i: usize| {
                    scores[i]
                        + if matches!(wrong, Wrong::NoSelectionBias) {
                            0.
                        } else {
                            bias[i]
                        }
                };
                let mut order = [0, 1, 2];
                order.sort_by(|&a, &b| selection(b).total_cmp(&selection(a)));
                let selected = &order[..2];
                let mix = |i: usize| {
                    if matches!(wrong, Wrong::BiasMixtureWeights) {
                        selection(i)
                    } else {
                        scores[i]
                    }
                };
                let divisor = if matches!(self.routing, Router::Sigmoid) {
                    selected
                        .iter()
                        .map(|&i| mix(i))
                        .sum::<f32>()
                        .max(6.103_515_6e-5)
                } else {
                    1.
                };
                for &id in selected {
                    let bank = |role| &weights(role)[id * D * D..(id + 1) * D * D];
                    let inner = swiglu(
                        affine(bank("ffn_gate_exps.weight"), &n),
                        affine(bank("ffn_up_exps.weight"), &n),
                    );
                    let coefficient = 1.75 * mix(id) / divisor;
                    let projected = affine(bank("ffn_down_exps.weight"), &inner);
                    add_in_place(
                        &mut x[t],
                        &projected
                            .into_iter()
                            .map(|v| coefficient * v)
                            .collect::<Vec<_>>(),
                    );
                }
                if self.weights.contains_key("blk.1.ffn_gate_shexp.weight")
                    && !matches!(wrong, Wrong::NoSharedExpert)
                {
                    let inner = swiglu(linear("ffn_gate_shexp", &n), linear("ffn_up_shexp", &n));
                    add_in_place(&mut x[t], &linear("ffn_down_shexp", &inner));
                }
            }
        }
        let normalized = x
            .iter()
            .map(|r| rms(r, &self.weights["output_norm.weight"]))
            .collect::<Vec<_>>();
        let output_weight = self
            .weights
            .get("output.weight")
            .unwrap_or(&self.weights["token_embd.weight"]);
        output.insert(
            "logits".into(),
            normalized
                .iter()
                .flat_map(|row| affine(output_weight, row))
                .collect(),
        );
        output.insert(
            "last_hidden_state".into(),
            normalized.into_iter().flatten().collect(),
        );
        output
    }
}

#[derive(Clone, Copy)]
enum Wrong {
    Correct,
    NoAttentionGate,
    NoSelectionBias,
    BiasMixtureWeights,
    NoSharedExpert,
}

fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(&a, &b)| a * b).sum()
}
fn affine(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).map(|r| dot(r, x)).collect()
}
fn add_in_place(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}
fn rms(x: &[f32], scale: &[f32]) -> Vec<f32> {
    let norm = (dot(x, x) / x.len() as f32 + EPS).sqrt();
    x.iter().zip(scale).map(|(a, b)| a * b / norm).collect()
}
fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
fn softmax(mut x: Vec<f32>) -> Vec<f32> {
    let max = x.iter().copied().reduce(f32::max).unwrap();
    x.iter_mut().for_each(|v| *v = (*v - max).exp());
    let sum = x.iter().sum::<f32>();
    x.iter_mut().for_each(|v| *v /= sum);
    x
}
fn rope(mut x: Vec<f32>, position: i64) -> Vec<f32> {
    for head in x.chunks_exact_mut(D) {
        for j in 0..D / 2 {
            let (sin, cos) = (position as f32 / BASE.powf(2. * j as f32 / D as f32)).sin_cos();
            let a = head[j];
            let b = head[j + D / 2];
            head[j] = a * cos - b * sin;
            head[j + D / 2] = b * cos + a * sin;
        }
    }
    x
}

#[derive(Debug)]
struct Mapping;
impl ExternalMappingAdmission for Mapping {
    fn reserve(
        &self,
        _path: &Path,
        _bytes: u64,
    ) -> Result<Box<dyn ExternalMappingLease>, Box<dyn std::error::Error + Send + Sync>> {
        Ok(Box::new(()))
    }
}

fn options() -> BuildOptions {
    BuildOptions {
        sequence_source: SequenceInputKind::TokenIds,
        cache_dtype: DataType::Float32,
        context_limit: None,
        max_layers: 4,
        max_tensors: 64,
        max_nodes: 1000,
        max_inline_bytes: 65536,
    }
}

fn parity(routing: Router, packed: bool, shared: bool) {
    let fixture = Fixture::new(routing, packed, shared);
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("model.gguf"), &fixture.bytes).unwrap();
    let policy = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(dir.path(), "model.gguf", "model.gguf")
        .unwrap()
        .admit_and_map(policy.clone(), || Ok(()))
        .unwrap();
    let group = AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        fixture.bytes.len(),
        || Ok(()),
    )
    .unwrap();
    let opts = options();
    let module = gguf::resolve(&group, opts, None).unwrap();
    let built = module
        .build(
            opts.sequence_source,
            Limits {
                max_nodes: opts.max_nodes,
                max_inline_bytes: opts.max_inline_bytes,
            },
        )
        .unwrap();
    assert_eq!(built.source_bindings.len(), fixture.weights.len());
    assert_eq!(built.decoder.state_groups.len(), L);
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(built.graph, vec![KeyedWeightFile::gguf_source(source)])
        .external_weight_mapping_admission(policy)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    if packed {
        assert_eq!(
            session
                .graph()
                .nodes()
                .iter()
                .filter(|(_, n)| n.op_type == "PackedGroupedMatMul")
                .count(),
            3
        );
        assert!(
            !session
                .graph()
                .nodes()
                .iter()
                .any(|(_, n)| n.op_type == "DequantizePacked")
        );
    }
    let ids = [1, 4, 2];
    let positions = [0, 2, 5];
    let mut carry = BTreeMap::new();
    for layer in 0..L {
        for tag in ["key", "value"] {
            carry.insert(
                format!("past_key_values.{layer}.{tag}"),
                Tensor::zeros(DataType::Float32, vec![1, 1, 0, D]).unwrap(),
            );
        }
    }
    let names = session
        .outputs()
        .iter()
        .map(|p| p.name.clone())
        .collect::<Vec<_>>();
    for (start, end) in [(0, 2), (2, 3)] {
        let token = Tensor::from_i64(&[1, end - start], &ids[start..end]).unwrap();
        let position = Tensor::from_i64(&[1, end - start], &positions[start..end]).unwrap();
        let mut inputs = vec![("input_ids", &token), ("position_ids", &position)];
        inputs.extend(carry.iter().map(|(name, t)| (name.as_str(), t)));
        let actual = session.run(&inputs).unwrap();
        let expected = fixture.forward(&ids[..end], &positions[..end], Wrong::Correct);
        assert_eq!(actual.len(), expected.len());
        for (name, value) in names.iter().zip(actual) {
            let (offset, shape) = match name.as_str() {
                "logits" => (start * V, vec![1, end - start, V]),
                "last_hidden_state" => (start * D, vec![1, end - start, D]),
                _ => (0, vec![1, 1, end, D]),
            };
            let expected = &expected[name][offset..];
            assert_eq!(value.dtype, DataType::Float32, "{name}");
            assert_eq!(value.shape, shape, "{name}");
            let data = value.to_vec_f32();
            assert_eq!(data.len(), expected.len(), "{name}");
            for (i, (&a, &e)) in data.iter().zip(expected).enumerate() {
                assert!(
                    a.is_finite() && (a - e).abs() <= 0.00015 * (1. + e.abs()),
                    "{name}[{i}] on {start}..{end}: {a} versus {e}"
                );
            }
            if let Some(state) = name.strip_prefix("present.") {
                carry.insert(format!("past_key_values.{state}"), value);
            }
        }
    }
    let correct = fixture.forward(&ids, &positions, Wrong::Correct);
    for wrong in [
        Wrong::NoAttentionGate,
        Wrong::NoSelectionBias,
        Wrong::BiasMixtureWeights,
        Wrong::NoSharedExpert,
    ] {
        if !shared && matches!(wrong, Wrong::NoSharedExpert) {
            continue;
        }
        let other = fixture.forward(&ids, &positions, wrong);
        assert!(
            correct["logits"]
                .iter()
                .zip(&other["logits"])
                .any(|(&a, &b)| (a - b).abs() > 0.001)
        );
    }
}

#[test]
fn native_packed_sigmoid_correction_and_ungated_shared_expert() {
    parity(Router::Sigmoid, true, true);
}

#[test]
fn native_softmax_routing_without_shared_experts_and_tied_output() {
    parity(Router::Softmax, false, false);
}

#[test]
fn rejects_unsupported_routing_and_missing_original_gate_or_bias() {
    let fixture = Fixture::new(Router::Sigmoid, true, true);
    let mut index =
        onnx_runtime_loader::gguf_index(&fixture.bytes, fixture.bytes.len() as u64).unwrap();
    assert!(gguf::inspect_headers(&index, options(), None).is_ok());
    for key in ["blk.0.attn_gate.weight", "blk.1.exp_probs_b.bias"] {
        let weight = index.tensors.remove(key).unwrap();
        let error = gguf::inspect_headers(&index, options(), None)
            .err()
            .unwrap();
        assert!(error.to_string().contains(key), "{error}");
        index.tensors.insert(key.to_owned(), weight);
    }
    index.metadata.insert(
        "minicpm5_moe.expert_gating_func",
        GgufMetadataValue::Uint32(3),
    );
    let error = gguf::inspect_headers(&index, options(), None)
        .err()
        .unwrap();
    assert!(error.to_string().contains("expert_gating_func"), "{error}");
}
