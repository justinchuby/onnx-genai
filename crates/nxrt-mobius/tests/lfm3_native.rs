//! Original GGUF -> Native CPU versus independent scalar token-step LFM3.
use nxrt_ir::DataType;
use nxrt_loader::{AdmittedGgufGroup, KeyedWeightFile, gguf_index};
use nxrt_metadata::SequenceInputKind;
use nxrt_mobius::gguf::{self, BuildOptions};
use nxrt_session::{DevicePreference, InferenceSession, Tensor};
use std::{collections::BTreeMap, num::NonZeroUsize};

#[path = "support/native_projection_inventory.rs"]
mod projection_inventory;
#[path = "support/admitted_gguf_source.rs"]
mod source;
#[path = "support/build_gguf_lora.rs"]
mod wire;

const H: usize = 32;
const VOCAB: usize = 11;
const FF: usize = 32;
const EPS: f32 = 1e-5;
const KERNEL: usize = 3;
const WINDOW: usize = 2;
const IDS: [i64; 5] = [2, 7, 1, 8, 3];
const POSITIONS: [i64; 5] = [1, 2, 3, 4, 5];

struct Fixture {
    facts: Vec<wire::Fact>,
    wire: Vec<wire::Tensor>,
    values: BTreeMap<String, Vec<f32>>,
    packed: bool,
}

fn array(key: &str, dtype: u32, count: usize, data: impl IntoIterator<Item = u8>) -> wire::Fact {
    let mut body = dtype.to_le_bytes().to_vec();
    body.extend((count as u64).to_le_bytes());
    body.extend(data);
    (key.into(), 9, body)
}

impl Fixture {
    fn new(packed: bool) -> Self {
        let u = |key: &str, n: usize| (format!("lfm3.{key}"), 4, (n as u32).to_le_bytes().to_vec());
        let f = |key: &str, n: f32| (format!("lfm3.{key}"), 6, n.to_le_bytes().to_vec());
        let mut fixture = Self {
            facts: vec![
                ("general.architecture".into(), 8, wire::string("lfm3")),
                u("block_count", 3),
                u("context_length", 64),
                u("embedding_length", H),
                u("feed_forward_length", FF),
                u("attention.head_count", 2),
                array(
                    "lfm3.attention.head_count_kv",
                    4,
                    3,
                    [0u32, 1, 1].into_iter().flat_map(u32::to_le_bytes),
                ),
                array("lfm3.attention.sliding_window_pattern", 7, 3, [0, 0, 1]),
                u("attention.sliding_window", WINDOW),
                u("attention.key_length", 4),
                u("attention.value_length", 4),
                u("attention.key_length_swa", 6),
                u("attention.value_length_swa", 6),
                u("rope.dimension_count", 4),
                f("rope.freq_base", 81.),
                f("rope.freq_base_swa", 16.),
                f("attention.layer_norm_rms_epsilon", EPS),
                u("shortconv.l_cache", KERNEL),
            ],
            wire: vec![],
            values: BTreeMap::new(),
            packed,
        };
        if packed {
            fixture.facts.push((
                "general.quantization_version".into(),
                4,
                2u32.to_le_bytes().to_vec(),
            ));
        }
        fixture.add("token_embd.weight", &[VOCAB, H], false);
        if !packed {
            fixture.add("output.weight", &[VOCAB, H], false);
        }
        fixture.add("output_norm.weight", &[H], true);
        fixture.put("rope_freqs.weight", &[2], vec![0.7, 1.65], false);
        for i in 0..3 {
            let mut add = |role: &str, dims: &[usize], norm| {
                fixture.add(&format!("blk.{i}.{role}.weight"), dims, norm)
            };
            add("attn_norm", &[H], true);
            add("ffn_norm", &[H], true);
            if i != 1 {
                add("post_attention_norm", &[H], true);
                add("post_ffw_norm", &[H], true);
            }
            add("ffn_gate", &[FF, H], false);
            add("ffn_up", &[FF, H], false);
            add("ffn_down", &[H, FF], false);
            if i == 0 {
                add("shortconv.conv", &[H, KERNEL], false);
                add("shortconv.in_proj", &[3 * H, H], false);
                add("shortconv.out_proj", &[H, H], false);
            } else {
                let width = if i == 1 { 4 } else { 6 };
                if i == 1 {
                    add("attn_q", &[2 * width, H], false);
                    add("attn_k", &[width, H], false);
                    add("attn_v", &[width, H], false);
                } else {
                    add("attn_qkv", &[4 * width, H], false);
                }
                add("attn_q_norm", &[width], true);
                add("attn_k_norm", &[width], true);
                add("attn_gate", &[2, H], false);
                add("attn_output", &[H, 2 * width], false);
            }
        }
        fixture
    }

    fn add(&mut self, name: &str, shape: &[usize], norm: bool) {
        let salt = self.wire.len() as f32 + 1.;
        let values = (0..shape.iter().product())
            .map(|i| {
                let i = i as f32;
                let v = (i * 1.713 + salt * 0.77).sin() + 0.4 * (i * 0.543 - salt * 0.94).cos();
                if norm { 0.91 + 0.12 * v } else { 0.18 * v }
            })
            .collect();
        self.put(
            name,
            shape,
            values,
            self.packed && shape.len() == 2 && shape[1] == H,
        );
    }

    fn put(&mut self, name: &str, shape: &[usize], mut values: Vec<f32>, packed: bool) {
        let (kind, bytes) = if packed {
            let mut bytes = vec![];
            for row in values.chunks_exact_mut(32) {
                let mut nibble = [0u8; 32];
                for (i, x) in row.iter_mut().enumerate() {
                    nibble[i] = ((*x * 32.).round() as i32 + 8).clamp(0, 15) as u8;
                    *x = (f32::from(nibble[i]) - 8.) / 32.;
                }
                bytes.extend(0x2800u16.to_le_bytes()); // binary16 1/32
                bytes.extend((0..16).map(|i| nibble[i] | nibble[i + 16] << 4));
            }
            (2, bytes)
        } else {
            (0, values.iter().flat_map(|v| v.to_le_bytes()).collect())
        };
        self.values.insert(name.into(), values);
        self.wire.push((
            name.into(),
            kind,
            shape.iter().map(|&n| n as u64).collect(),
            bytes,
        ));
    }

    fn bytes(&self) -> Vec<u8> {
        wire::container(&self.facts, &self.wire)
    }

    fn weight(&self, layer: usize, role: &str) -> &[f32] {
        &self.values[&format!("blk.{layer}.{role}.weight")]
    }

    fn expected(
        &self,
        end: usize,
        local_window: usize,
        cache_dtype: DataType,
    ) -> BTreeMap<String, Vec<f32>> {
        let mut outputs = BTreeMap::<String, Vec<f32>>::new();
        let mut history = [[0.; KERNEL - 1]; H];
        let mut cache: [[Vec<f32>; 2]; 2] = std::array::from_fn(|_| [vec![], vec![]]);
        for (&id, &pos) in IDS.iter().zip(&POSITIONS).take(end) {
            let embedding = &self.values["token_embd.weight"];
            let mut x = embedding[id as usize * H..][..H].to_vec();
            for i in 0..3 {
                let norm = |role| self.weight(i, role);
                let h = rms(&x, norm("attn_norm"));
                let mut y = if i == 0 {
                    let bcx = matvec(norm("shortconv.in_proj"), &h);
                    let filter = norm("shortconv.conv");
                    let conv = (0..H)
                        .map(|j| {
                            let bx = bcx[j] * bcx[2 * H + j];
                            let ys = filter[j * KERNEL] * history[j][0]
                                + filter[j * KERNEL + 1] * history[j][1]
                                + filter[j * KERNEL + 2] * bx;
                            history[j] = [history[j][1], bx];
                            ys * bcx[H + j]
                        })
                        .collect::<Vec<_>>();
                    matvec(norm("shortconv.out_proj"), &conv)
                } else {
                    let local = i == 2;
                    let d = if local { 6 } else { 4 };
                    let [q, k, v] = if local {
                        let fused = matvec(norm("attn_qkv"), &h);
                        [
                            fused[..2 * d].to_vec(),
                            fused[2 * d..3 * d].to_vec(),
                            fused[3 * d..].to_vec(),
                        ]
                    } else {
                        ["attn_q", "attn_k", "attn_v"].map(|role| matvec(norm(role), &h))
                    };
                    let rotate = |head: &[f32], gamma: &[f32]| {
                        let mut r = rms(head, gamma);
                        let base: f32 = if local { 16. } else { 81. };
                        for j in 0..2 {
                            let factor = if local {
                                1.
                            } else {
                                self.values["rope_freqs.weight"][j]
                            };
                            let (s, c) =
                                (pos as f32 * base.powf(-0.5 * j as f32) / factor).sin_cos();
                            let (a, b) = (r[j], r[j + 2]);
                            (r[j], r[j + 2]) = (a * c - b * s, b * c + a * s);
                        }
                        r
                    };
                    let [keys, vals] = &mut cache[i - 1];
                    let store = |value| match cache_dtype {
                        DataType::Float32 => value,
                        DataType::Float16 => half::f16::from_f32(value).to_f32(),
                        DataType::BFloat16 => half::bf16::from_f32(value).to_f32(),
                        other => panic!("unsupported scalar KV storage {other:?}"),
                    };
                    keys.extend(rotate(&k, norm("attn_k_norm")).into_iter().map(store));
                    vals.extend(v.into_iter().map(store));
                    let gate = matvec(norm("attn_gate"), &h);
                    let context = q
                        .chunks_exact(d)
                        .zip(gate)
                        .flat_map(|(qh, g)| {
                            let qh = rotate(qh, norm("attn_q_norm"));
                            let count = keys.len() / d;
                            let start = if local {
                                count.saturating_sub(local_window)
                            } else {
                                0
                            };
                            let scores: Vec<_> = keys
                                .chunks_exact(d)
                                .skip(start)
                                .map(|key| dot(&qh, key) / (d as f32).sqrt())
                                .collect();
                            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                            let exp: Vec<_> = scores.iter().map(|s| (s - max).exp()).collect();
                            let sum: f32 = exp.iter().sum();
                            (0..d)
                                .map(|j| {
                                    exp.iter()
                                        .zip(vals.chunks_exact(d).skip(start))
                                        .map(|(p, row)| p / sum * row[j])
                                        .sum::<f32>()
                                        * sigmoid(g)
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>();
                    matvec(norm("attn_output"), &context)
                };
                if i != 1 {
                    y = rms(&y, norm("post_attention_norm"));
                }
                add_assign(&mut x, &y);
                let ff_in = rms(&x, norm("ffn_norm"));
                let f = matvec(norm("ffn_gate"), &ff_in)
                    .into_iter()
                    .zip(matvec(norm("ffn_up"), &ff_in))
                    .map(|(g, up)| g * sigmoid(g) * up)
                    .collect::<Vec<_>>();
                let mut f = matvec(norm("ffn_down"), &f);
                if i != 1 {
                    f = rms(&f, norm("post_ffw_norm"));
                }
                add_assign(&mut x, &f);
            }
            let h = rms(&x, &self.values["output_norm.weight"]);
            let output = self.values.get("output.weight").unwrap_or(embedding);
            outputs
                .entry("logits".into())
                .or_default()
                .extend(matvec(output, &h));
            outputs
                .entry("last_hidden_state".into())
                .or_default()
                .extend(h);
        }
        outputs.insert(
            "present_state.0.shortconv".into(),
            history.into_iter().flatten().collect(),
        );
        for (i, [k, v]) in cache.into_iter().enumerate() {
            for (role, values) in [("key", k), ("value", v)] {
                if i == 1 {
                    let retained = values.len().min(local_window * 6);
                    outputs.insert(
                        format!("present_state.{}.{}", i + 1, role),
                        values[values.len() - retained..].to_vec(),
                    );
                } else {
                    outputs.insert(format!("present.{}.{}", i + 1, role), values);
                }
            }
        }
        outputs
    }
}

fn sigmoid(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn matvec(w: &[f32], x: &[f32]) -> Vec<f32> {
    w.chunks_exact(x.len()).map(|r| dot(r, x)).collect()
}
fn rms(x: &[f32], gamma: &[f32]) -> Vec<f32> {
    let r = (dot(x, x) / x.len() as f32 + EPS).sqrt().recip();
    x.iter().zip(gamma).map(|(x, g)| x * g * r).collect()
}
fn add_assign(x: &mut [f32], y: &[f32]) {
    for (a, b) in x.iter_mut().zip(y) {
        *a += b;
    }
}

fn options() -> BuildOptions {
    BuildOptions {
        sequence_source: SequenceInputKind::TokenIds,
        context_limit: NonZeroUsize::new(8),
        cache_dtype: DataType::Float32,
        max_layers: 64,
        max_tensors: 512,
        max_nodes: 4096,
        max_inline_bytes: 65536,
    }
}

fn tensor_values(tensor: &Tensor) -> Vec<f32> {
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
        other => panic!("unexpected Native output dtype {other:?}"),
    }
}

#[test]
fn native_lfm3_prefill_and_cached_decode_match_scalar_with_original_packed_weights() {
    for (cache_dtype, packed, window) in [DataType::Float32, DataType::Float16, DataType::BFloat16]
        .into_iter()
        .flat_map(|dtype| {
            [false, true].into_iter().flat_map(move |packed| {
                [1, WINDOW, IDS.len() + 1].map(move |window| (dtype, packed, window))
            })
        })
    {
        let mut fixture = Fixture::new(packed);
        fixture
            .facts
            .iter_mut()
            .find(|f| f.0 == "lfm3.attention.sliding_window")
            .unwrap()
            .2 = (window as u32).to_le_bytes().to_vec();
        let bytes = fixture.bytes();
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("original.gguf");
        std::fs::write(&path, &bytes).unwrap();
        let original = source::open(&path);
        let group = AdmittedGgufGroup::from_sources(
            std::slice::from_ref(&original),
            1,
            bytes.len(),
            || Ok(()),
        )
        .unwrap();
        let built = gguf::build(
            &group,
            BuildOptions {
                cache_dtype,
                ..options()
            },
        )
        .unwrap();
        assert_eq!(built.max_sequence_length, 8);
        assert_eq!(built.decoder.state_groups.len(), 3);
        for (i, group) in built.decoder.state_groups.iter().enumerate() {
            let dtype = if i == 0 {
                "float32"
            } else {
                match cache_dtype {
                    DataType::Float32 => "float32",
                    DataType::Float16 => "float16",
                    DataType::BFloat16 => "bfloat16",
                    _ => unreachable!(),
                }
            };
            for port in &group.ports {
                assert_eq!(port.contract.dtype, dtype);
                assert_eq!(port.initializer.as_ref().unwrap().contract.dtype, dtype);
            }
        }
        let metadata = nxrt_mobius::metadata::decoder_metadata(
            built.decoder.clone(),
            0,
            &built.graph_info().unwrap(),
            nxrt_metadata::ComponentImplementation::Graph,
            built.metadata_facts(),
            &nxrt_metadata::TokenFacts {
                eos_token_id: vec![3],
                ..Default::default()
            },
        )
        .unwrap();
        let metadata = metadata.into_metadata();
        nxrt_metadata::validate_metadata(&metadata).unwrap();
        let local = &built.decoder.state_groups[2];
        assert_eq!(local.update, Some(nxrt_metadata::StateUpdate::Replace));
        assert!(!local.reuse.prefix_reusable);
        assert!(local.ports.iter().all(|p| {
            p.role.is_none()
                && p.maximum_extent == Some(window)
                && matches!(
                    p.recurrence,
                    nxrt_metadata::ShapeRecurrence::Bounded { axis: 2, .. }
                )
        }));
        assert!(
            built
                .decoder
                .state_groups
                .iter()
                .all(|g| g.capabilities.cascade.len() == 2)
        );
        let mut session = InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built.graph,
                vec![KeyedWeightFile::gguf_source(original)],
            )
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap();
        projection_inventory::record("fixture_backbone", &session);
        if packed {
            assert!(
                session
                    .graph()
                    .nodes()
                    .iter()
                    .any(|(_, n)| n.op_type == "DequantizePackedGather")
            );
            assert!(
                !session
                    .graph()
                    .nodes()
                    .iter()
                    .any(|(_, n)| n.op_type == "DequantizePacked"),
                "no full weight decode in the Native CPU graph"
            );
        }
        let names: Vec<_> = session.outputs().iter().map(|p| p.name.clone()).collect();
        let full = fixture.expected(IDS.len(), window, cache_dtype);
        let no_window = fixture.expected(IDS.len(), IDS.len(), cache_dtype);
        if window < IDS.len() {
            assert!(
                full["logits"]
                    .iter()
                    .zip(&no_window["logits"])
                    .any(|(a, b)| (a - b).abs() > 0.001),
                "oracle must discriminate omission of window {window}"
            );
        }
        for chunks in [&[5][..], &[2, 1, 2][..], &[1, 1, 1, 1, 1][..]] {
            let mut carry = BTreeMap::from([(
                "past_state.0.shortconv".to_owned(),
                Tensor::zeros(DataType::Float32, vec![1, H, KERNEL - 1]).unwrap(),
            )]);
            for (i, d) in [(1, 4), (2, 6)] {
                for role in ["key", "value"] {
                    carry.insert(
                        if i == 2 {
                            format!("past_state.{i}.{role}")
                        } else {
                            format!("past_key_values.{i}.{role}")
                        },
                        Tensor::zeros(cache_dtype, vec![1, 1, 0, d]).unwrap(),
                    );
                }
            }
            let mut end = 0;
            for &n in chunks {
                let start = end;
                end += n;
                let ids = Tensor::from_i64(&[1, n], &IDS[start..end]).unwrap();
                let pos = Tensor::from_i64(&[1, n], &POSITIONS[start..end]).unwrap();
                let mut inputs = vec![("input_ids", &ids), ("position_ids", &pos)];
                inputs.extend(carry.iter().map(|(k, t)| (k.as_str(), t)));
                let actual: BTreeMap<_, _> = names
                    .iter()
                    .cloned()
                    .zip(session.run(&inputs).unwrap())
                    .collect();
                let expected = fixture.expected(end, window, cache_dtype);
                assert_eq!(expected.len(), actual.len());
                for (name, tensor) in actual {
                    let e = &expected[&name];
                    let e = match name.as_str() {
                        "logits" => &e[start * VOCAB..],
                        "last_hidden_state" => &e[start * H..],
                        _ => &e[..],
                    };
                    let expected_dtype = if name == "logits"
                        || name == "last_hidden_state"
                        || name.ends_with("shortconv")
                    {
                        DataType::Float32
                    } else {
                        cache_dtype
                    };
                    assert_eq!(tensor.dtype, expected_dtype, "{name}");
                    let a = tensor_values(&tensor);
                    assert_eq!(a.len(), e.len(), "{name}");
                    for (i, (&a, &e)) in a.iter().zip(e).enumerate() {
                        let tolerance = if packed { 0.025 } else { 0.0004 };
                        assert!(
                            (a - e).abs() <= tolerance * (1. + e.abs()),
                            "{name}[{i}] at {start}..{end}, packed={packed}, cache={cache_dtype:?}: Native {a}, scalar {e}"
                        );
                    }
                    if let Some(state) = name.strip_prefix("present_state.") {
                        carry.insert(format!("past_state.{state}"), tensor);
                    } else if let Some(state) = name.strip_prefix("present.") {
                        carry.insert(format!("past_key_values.{state}"), tensor);
                    }
                }
            }
        }
    }
}

#[test]
fn rejects_inconsistent_lfm3_roles_and_noncausal_profiles() {
    let inspect = |f: &Fixture| {
        let bytes = f.bytes();
        let index = gguf_index(&bytes, bytes.len() as u64).unwrap();
        gguf::inspect_headers(&index, options(), None)
            .err()
            .unwrap()
            .to_string()
    };
    let mut noncausal = Fixture::new(false);
    noncausal
        .facts
        .push(("lfm3.attention.causal".into(), 7, vec![0]));
    assert!(inspect(&noncausal).contains("only causal text"));

    let mut unpaired = Fixture::new(false);
    unpaired
        .wire
        .retain(|t| t.0 != "blk.0.post_ffw_norm.weight");
    assert!(
        inspect(&unpaired)
            .contains("both blk.0.post_attention_norm.weight and blk.0.post_ffw_norm.weight")
    );

    let mut bad_window = Fixture::new(false);
    let field = bad_window
        .facts
        .iter_mut()
        .find(|f| f.0.ends_with("sliding_window_pattern"))
        .unwrap();
    field.2[12] = 1;
    assert!(inspect(&bad_window).contains("layer 0 is short convolution"));

    let fixture = Fixture::new(false);
    let bytes = fixture.bytes();
    let index = gguf_index(&bytes, bytes.len() as u64).unwrap();
    for cache_dtype in [DataType::Int8, DataType::Float64] {
        let error = gguf::inspect_headers(
            &index,
            BuildOptions {
                cache_dtype,
                ..options()
            },
            None,
        )
        .err()
        .unwrap()
        .to_string();
        assert!(error.contains("select Float32, Float16 or BFloat16 attention KV storage"));
        assert!(error.contains("short-convolution history remains Float32"));
    }
}

#[test]
fn native_lfm3_logits_indices_selects_requested_rows_and_preserves_full_hidden() {
    let fixture = Fixture::new(false);
    let bytes = fixture.bytes();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original.gguf");
    std::fs::write(&path, &bytes).unwrap();
    let original = source::open(&path);
    let group =
        AdmittedGgufGroup::from_sources(std::slice::from_ref(&original), 1, bytes.len(), || Ok(()))
            .unwrap();
    let opts = options();
    let resolved = gguf::resolve(&group, opts, None).unwrap();
    assert!(resolved.supports_logits_indices());
    let built = resolved
        .build_with_logits_indices(
            opts.sequence_source,
            nxrt_mobius::builder::Limits {
                max_nodes: opts.max_nodes,
                max_inline_bytes: opts.max_inline_bytes,
            },
            Some("logits_indices"),
        )
        .unwrap();
    assert_eq!(
        built.decoder.logits_indices_input.as_deref(),
        Some("logits_indices")
    );
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(built.graph, vec![KeyedWeightFile::gguf_source(original)])
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let names: Vec<_> = session.outputs().iter().map(|p| p.name.clone()).collect();
    let ids = Tensor::from_i64(&[1, IDS.len()], &IDS).unwrap();
    let pos = Tensor::from_i64(&[1, POSITIONS.len()], &POSITIONS).unwrap();
    let last_idx = Tensor::from_i64(&[1], &[-1]).unwrap();
    let sc = Tensor::zeros(DataType::Float32, vec![1, H, KERNEL - 1]).unwrap();
    let k1 = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 4]).unwrap();
    let v1 = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 4]).unwrap();
    let k2 = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 6]).unwrap();
    let v2 = Tensor::zeros(DataType::Float32, vec![1, 1, 0, 6]).unwrap();
    let actual: BTreeMap<_, _> = names
        .iter()
        .cloned()
        .zip(
            session
                .run(&[
                    ("input_ids", &ids),
                    ("position_ids", &pos),
                    ("logits_indices", &last_idx),
                    ("past_state.0.shortconv", &sc),
                    ("past_key_values.1.key", &k1),
                    ("past_key_values.1.value", &v1),
                    ("past_state.2.key", &k2),
                    ("past_state.2.value", &v2),
                ])
                .unwrap(),
        )
        .collect();
    let expected = fixture.expected(IDS.len(), WINDOW, DataType::Float32);
    assert_eq!(actual["logits"].shape, vec![1, 1, VOCAB]);
    assert_eq!(actual["last_hidden_state"].shape, vec![1, IDS.len(), H]);
    let last_expected = &expected["logits"][(IDS.len() - 1) * VOCAB..];
    for (&got, &want) in actual["logits"].to_vec_f32().iter().zip(last_expected) {
        assert!((got - want).abs() <= 0.0004 * (1. + want.abs()));
    }
    for (&got, &want) in actual["last_hidden_state"]
        .to_vec_f32()
        .iter()
        .zip(&expected["last_hidden_state"])
    {
        assert!((got - want).abs() <= 0.0004 * (1. + want.abs()));
    }
}

#[test]
fn explicit_fixed_kv_rejects_capacity_where_a_preference_can_fall_back() {
    let mut fixture = Fixture::new(true);
    fixture
        .facts
        .iter_mut()
        .find(|f| f.0 == "lfm3.context_length")
        .unwrap()
        .2 = 131_073u32.to_le_bytes().to_vec();
    let bytes = fixture.bytes();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("capacity.gguf");
    std::fs::write(&path, &bytes).unwrap();
    let original = source::open(&path);
    let group =
        AdmittedGgufGroup::from_sources(std::slice::from_ref(&original), 1, bytes.len(), || Ok(()))
            .unwrap();
    let resolved = gguf::resolve(
        &group,
        BuildOptions {
            context_limit: None,
            ..options()
        },
        None,
    )
    .unwrap();
    let limits = nxrt_mobius::builder::Limits {
        max_nodes: 100_000,
        max_inline_bytes: 16 * 1024 * 1024,
    };
    let error = resolved.build_fixed_attention(limits, None).err().unwrap();
    assert!(error.to_string().contains("131073"), "{error}");
    let preferred = resolved
        .build_with_cache_profile(SequenceInputKind::TokenIds, limits, None, true)
        .unwrap();
    assert!(
        preferred
            .decoder
            .state_groups
            .iter()
            .any(|g| g.update == Some(nxrt_metadata::StateUpdate::Append))
    );
}

#[test]
fn native_lfm3_fixed_kv_tensor_scatter_matches_scalar_reference() {
    let fixture = Fixture::new(true);
    let bytes = fixture.bytes();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("original_fixed_kv.gguf");
    std::fs::write(&path, &bytes).unwrap();
    let original = source::open(&path);
    let group =
        AdmittedGgufGroup::from_sources(std::slice::from_ref(&original), 1, bytes.len(), || Ok(()))
            .unwrap();
    let resolved = gguf::resolve(&group, options(), None).unwrap();
    assert!(!resolved.supports_attention_mask());
    let (built, edges) = resolved
        .build_fixed_attention_with_residuals(
            nxrt_mobius::builder::Limits {
                max_nodes: 100_000,
                max_inline_bytes: 16 * 1024 * 1024,
            },
            None,
        )
        .unwrap();
    let preferred = resolved
        .build_with_cache_profile(
            SequenceInputKind::TokenIds,
            nxrt_mobius::builder::Limits {
                max_nodes: 100_000,
                max_inline_bytes: 16 * 1024 * 1024,
            },
            None,
            true,
        )
        .unwrap();
    assert_eq!(preferred.decoder.state_groups, built.decoder.state_groups);
    assert_eq!(edges.len(), 3);
    assert!(edges.iter().all(|&id| built.graph.try_value(id).is_some()));
    assert!(edges.windows(2).all(|pair| pair[0] != pair[1]));

    // Fixed-capacity LFM3 emits TensorScatter KV updates with StateAliasing::Permitted.
    let scatter_count = built
        .graph
        .nodes()
        .values()
        .filter(|n| n.is_default_domain() && n.op_type == "TensorScatter")
        .count();
    assert_eq!(
        scatter_count, 4,
        "2 attention layers (full + sliding) must emit 4 TensorScatter nodes"
    );
    for layer_group in &built.decoder.state_groups[1..] {
        assert_eq!(
            layer_group.aliasing,
            nxrt_metadata::StateAliasing::Permitted
        );
        assert!(layer_group.ports.iter().all(|p| {
            matches!(p.recurrence, nxrt_metadata::ShapeRecurrence::Invariant)
                && matches!(
                    p.contract.shape[2],
                    nxrt_metadata::TensorDimension::Fixed(8)
                )
        }));
    }

    // Build matching dynamic-KV reference graph at 0-based positions [0..5]
    // (fixed-capacity TensorScatter indexes slots 0..capacity from position_ids).
    let dynamic_built = resolved
        .build_with_qsa_profiles_and_valid_tokens(
            SequenceInputKind::TokenIds,
            nxrt_mobius::builder::Limits {
                max_nodes: 100_000,
                max_inline_bytes: 16 * 1024 * 1024,
            },
            None,
            None,
            false,
            false,
        )
        .unwrap();
    let mut dynamic_session = InferenceSession::builder()
        .model_graph_with_keyed_weights(
            dynamic_built.graph,
            vec![KeyedWeightFile::gguf_source(source::open(&path))],
        )
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let zero_positions: [i64; 5] = [0, 1, 2, 3, 4];
    let mut dyn_inputs: Vec<(String, Tensor)> = vec![
        (
            "input_ids".into(),
            Tensor::from_i64(&[1, IDS.len()], &IDS).unwrap(),
        ),
        (
            "position_ids".into(),
            Tensor::from_i64(&[1, zero_positions.len()], &zero_positions).unwrap(),
        ),
    ];
    for state_group in &dynamic_built.decoder.state_groups {
        for port in &state_group.ports {
            let dims: Vec<usize> = port
                .contract
                .shape
                .iter()
                .map(|d| match d {
                    nxrt_metadata::TensorDimension::Fixed(n) => usize::try_from(*n).unwrap(),
                    _ => 0,
                })
                .collect();
            dyn_inputs.push((
                port.input.clone(),
                Tensor::zeros(DataType::Float32, dims).unwrap(),
            ));
        }
    }
    let dyn_refs: Vec<(&str, &Tensor)> = dyn_inputs.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let dyn_names: Vec<_> = dynamic_session
        .outputs()
        .iter()
        .map(|p| p.name.clone())
        .collect();
    let dyn_out: BTreeMap<String, Tensor> = dyn_names
        .into_iter()
        .zip(dynamic_session.run(&dyn_refs).unwrap())
        .collect();
    let expected_logits = tensor_values(&dyn_out["logits"]);

    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(built.graph, vec![KeyedWeightFile::gguf_source(original)])
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();

    let mut states: BTreeMap<String, Tensor> = BTreeMap::new();
    for state_group in &built.decoder.state_groups {
        for port in &state_group.ports {
            let dims: Vec<usize> = port
                .contract
                .shape
                .iter()
                .map(|d| match d {
                    nxrt_metadata::TensorDimension::Fixed(n) => usize::try_from(*n).unwrap(),
                    other => panic!("fixed KV port has non-static dim {other:?}"),
                })
                .collect();
            states.insert(
                port.input.clone(),
                Tensor::zeros(DataType::Float32, dims).unwrap(),
            );
        }
    }

    // Run 3-token prefill followed by two 1-token decode steps (spanning beyond WINDOW=2).
    let chunks: &[(&[i64], &[i64])] = &[
        (&IDS[..3], &zero_positions[..3]),
        (&IDS[3..4], &zero_positions[3..4]),
        (&IDS[4..5], &zero_positions[4..5]),
    ];
    let names: Vec<_> = session.outputs().iter().map(|p| p.name.clone()).collect();
    let mut collected_logits = Vec::new();
    for &(tok_slice, pos_slice) in chunks {
        let mut owned: Vec<(String, Tensor)> = vec![
            (
                "input_ids".into(),
                Tensor::from_i64(&[1, tok_slice.len()], tok_slice).unwrap(),
            ),
            (
                "position_ids".into(),
                Tensor::from_i64(&[1, pos_slice.len()], pos_slice).unwrap(),
            ),
        ];
        for (name, tensor) in &states {
            owned.push((name.clone(), tensor.clone()));
        }
        let refs: Vec<(&str, &Tensor)> = owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let out: BTreeMap<String, Tensor> = names
            .iter()
            .cloned()
            .zip(session.run(&refs).unwrap())
            .collect();
        collected_logits.extend_from_slice(&tensor_values(&out["logits"]));
        for state_group in &built.decoder.state_groups {
            for port in &state_group.ports {
                states.insert(port.input.clone(), out[&port.output].clone());
            }
        }
    }

    assert_eq!(collected_logits.len(), expected_logits.len());
    for (&got, &want) in collected_logits.iter().zip(&expected_logits) {
        assert!(
            (got - want).abs() <= 0.0004 * (1. + want.abs()),
            "fixed-KV TensorScatter (full + sliding window) logit mismatch: got={got} want={want}"
        );
    }
}

#[test]
#[ignore = "requires the original LiquidAI LFM3-1.7B Q4_K_M checkpoint in LFM3_GGUF"]
fn vendor_lfm3_q4_k_m_prefill_and_cached_decode_keep_weights_packed() {
    let path = std::env::var_os("LFM3_GGUF").expect("set LFM3_GGUF to the original vendor file");
    vendor_lfm3(std::path::Path::new(&path), Some([38362, 1007, 1007]), None);
}

#[test]
#[ignore = "requires the original LiquidAI LFM3-Omni-2B Q4_K_M backbone in LFM3_OMNI_GGUF"]
fn vendor_lfm3_omni_backbone_prefill_and_cached_decode_keep_weights_packed() {
    let path = std::env::var_os("LFM3_OMNI_GGUF")
        .expect("set LFM3_OMNI_GGUF to the original Omni backbone, not its mmproj");
    let oracle = std::env::var_os("LFM3_OMNI_ORACLE_DIR").map(std::path::PathBuf::from);
    vendor_lfm3(std::path::Path::new(&path), None, oracle.as_deref());
}

fn vendor_lfm3(
    path: &std::path::Path,
    reference_tokens: Option<[usize; 3]>,
    oracle: Option<&std::path::Path>,
) {
    let original = source::open(path);
    let group = AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&original),
        1,
        original.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let built = gguf::build(&group, options()).unwrap();
    let state_shapes: BTreeMap<_, _> = built
        .decoder
        .state_groups
        .iter()
        .flat_map(|g| &g.ports)
        .map(|p| {
            use nxrt_metadata::TensorDimension;
            let shape = p
                .initializer
                .as_ref()
                .unwrap()
                .contract
                .shape
                .iter()
                .map(|d| match d {
                    TensorDimension::Fixed(n) => usize::try_from(*n).unwrap(),
                    _ => panic!("zero-state dimensions must be fixed for {}", p.input),
                })
                .collect();
            (p.input.clone(), (p.output.clone(), shape))
        })
        .collect();
    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(built.graph, vec![KeyedWeightFile::gguf_source(original)])
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap();
    let mut counts = BTreeMap::new();
    for (_, node) in session.graph().nodes().iter() {
        *counts.entry(node.op_type.as_str()).or_insert(0) += 1;
    }
    projection_inventory::record("backbone_and_head", &session);
    assert_eq!(counts.get("BlockQuantizedMatMul"), Some(&154));
    assert_eq!(counts.get("DequantizePackedGather"), Some(&1));
    assert!(!counts.contains_key("DequantizePacked"));
    let names: Vec<_> = session.outputs().iter().map(|p| p.name.clone()).collect();
    let initial = || {
        state_shapes
            .iter()
            .map(|(name, (_, shape)): (&String, &(String, Vec<usize>))| {
                (
                    name.clone(),
                    Tensor::zeros(DataType::Float32, shape.clone()).unwrap(),
                )
            })
            .collect::<BTreeMap<_, _>>()
    };
    let mut turn = |tokens: &[i64], start: i64, carry: &BTreeMap<String, Tensor>| {
        let ids = Tensor::from_i64(&[1, tokens.len()], tokens).unwrap();
        let positions: Vec<_> = (start..start + tokens.len() as i64).collect();
        let pos = Tensor::from_i64(&[1, tokens.len()], &positions).unwrap();
        let mut inputs = vec![("input_ids", &ids), ("position_ids", &pos)];
        inputs.extend(carry.iter().map(|(name, t)| (name.as_str(), t)));
        names
            .iter()
            .cloned()
            .zip(session.run(&inputs).unwrap())
            .collect::<BTreeMap<_, _>>()
    };
    let prefill = turn(&[1000, 1007], 0, &initial());
    let cached = state_shapes
        .iter()
        .map(|(input, (output, _))| (input.clone(), prefill[output].clone()))
        .collect();
    let decode = turn(&[1007], 2, &cached);
    let full = turn(&[1000, 1007, 1007], 0, &initial());
    if let Some(dir) = oracle {
        let ids: Vec<i64> =
            serde_json::from_slice(&std::fs::read(dir.join("reference-input-ids.json")).unwrap())
                .unwrap();
        let actual = turn(&ids, 0, &initial());
        let hidden = actual["last_hidden_state"].try_as_slice_f32().unwrap();
        let reference = std::fs::read(dir.join("reference-hidden.f32")).unwrap();
        let reference: Vec<_> = reference
            .chunks_exact(4)
            .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
            .collect();
        assert_eq!(hidden.len(), reference.len());
        let dot = hidden
            .iter()
            .zip(&reference)
            .map(|(a, b)| f64::from(*a) * f64::from(*b))
            .sum::<f64>();
        let norm = |data: &[f32]| {
            data.iter()
                .map(|v| f64::from(*v).powi(2))
                .sum::<f64>()
                .sqrt()
        };
        let similarity = dot / (norm(hidden) * norm(&reference));
        let maximum_error = hidden
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0., f32::max);
        eprintln!(
            "independent original backbone hidden cosine={similarity}, max_error={maximum_error}"
        );
        std::fs::write(
            dir.join("native-hidden.f32"),
            hidden
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
        assert!(similarity > 0.999, "original backbone reference mismatch");
    }
    for (name, tensor) in &decode {
        let a = tensor.try_as_slice_f32().unwrap();
        let f = full[name].try_as_slice_f32().unwrap();
        let expected = if matches!(name.as_str(), "logits" | "last_hidden_state") {
            &f[f.len() - a.len()..]
        } else {
            f
        };
        assert_eq!(a.len(), expected.len(), "{name}");
        assert!(
            a.iter()
                .zip(expected)
                .all(|(a, e)| a.is_finite() && e.is_finite()),
            "{name}"
        );
        let max = a
            .iter()
            .zip(expected)
            .map(|(a, e)| (a - e).abs())
            .fold(0., f32::max);
        assert!(
            max <= 0.001,
            "{name}: cached-vs-recomputed max absolute delta {max}"
        );
    }
    // Text-only reference tokens are not an accuracy oracle for an Omni checkpoint.
    for (index, (label, result)) in [
        ("prefill", &prefill),
        ("decode", &decode),
        ("recomputed", &full),
    ]
    .into_iter()
    .enumerate()
    {
        let logits = result["logits"]
            .try_as_slice_f32()
            .unwrap()
            .rchunks_exact(built.output_vocab)
            .next()
            .unwrap();
        let (best, _) = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .unwrap();
        assert!(logits.iter().all(|x| x.is_finite()));
        if let Some(reference) = reference_tokens {
            // llama.cpp CPU b12970, original LFM3-1.7B Q4_K_M, F32 KV.
            assert_eq!(best, reference[index], "{label} greedy token");
        }
        eprintln!("{label}: greedy token {best}, packed Native CPU");
    }
}
