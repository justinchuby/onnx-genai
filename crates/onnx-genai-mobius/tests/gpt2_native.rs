//! Full original GPT-2 learned-position table, fused source and chronological KV.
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

// Shared fixture helpers intentionally serve additional decoder profiles.
#[allow(dead_code)]
mod oracle {
    include!(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/support/gguf_decoder_oracle.rs"
    ));
    impl Fixture {
        fn drop_role(&mut self, name: &str) {
            self.weights.remove(name);
            self.wire.retain(|w| w.0 != name);
        }
        pub fn gpt2(tied: bool, head_bias: bool) -> Self {
            let mut f = Self::new(16, vec![8, 8]);
            f.kv_heads = 2;
            f.layer_norm = true;
            f.add("position_embd.weight".into(), &[19, 16], false);
            for i in 0..2 {
                let stem = format!("blk.{i}");
                f.drop_role(&format!("{stem}.ffn_gate.weight"));
                for kind in ["attn_k", "attn_v"] {
                    f.drop_role(&format!("{stem}.{kind}.weight"));
                    f.add(format!("{stem}.{kind}.weight"), &[16, 16], false);
                }
                for (kind, shape) in [("ffn_up", vec![24, 16]), ("ffn_down", vec![16, 24])] {
                    f.drop_role(&format!("{stem}.{kind}.weight"));
                    f.add(format!("{stem}.{kind}.weight"), &shape, false);
                }
                for kind in [
                    "attn_norm",
                    "ffn_norm",
                    "attn_q",
                    "attn_k",
                    "attn_v",
                    "attn_output",
                    "ffn_down",
                ] {
                    f.add(format!("{stem}.{kind}.bias"), &[16], false);
                }
                f.add(format!("{stem}.ffn_up.bias"), &[24], false);
                for (suffix, shape) in [("weight", vec![48, 16]), ("bias", vec![48])] {
                    let values = ["q", "k", "v"]
                        .into_iter()
                        .flat_map(|k| f.weights[&format!("{stem}.attn_{k}.{suffix}")].clone())
                        .collect::<Vec<_>>();
                    for k in ["q", "k", "v"] {
                        f.drop_role(&format!("{stem}.attn_{k}.{suffix}"));
                    }
                    let name = format!("{stem}.attn_qkv.{suffix}");
                    f.wire.push((
                        name.clone(),
                        0,
                        shape,
                        values.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    ));
                    f.weights.insert(name, values);
                }
            }
            f.add("output_norm.bias".into(), &[16], false);
            if tied {
                f.drop_role("output.weight");
            }
            if head_bias {
                f.add("output.bias".into(), &[f.vocab], false);
            }
            f
        }
        pub fn bytes(&self) -> Vec<u8> {
            let mut md = vec![("general.architecture".into(), 8, wire::string("gpt2"))];
            for (k, v) in [
                ("block_count", 2),
                ("embedding_length", 16),
                ("feed_forward_length", 24),
                ("context_length", 19),
                ("attention.head_count", 2),
                ("vocab_size", 7),
            ] {
                md.push((format!("gpt2.{k}"), 4, (v as u32).to_le_bytes().to_vec()));
            }
            md.push((
                "gpt2.attention.layer_norm_epsilon".into(),
                6,
                0.00001f32.to_le_bytes().to_vec(),
            ));
            wire::container(&md, &self.wire)
        }
        // Independent token-at-a-time scalar loop. Reads original fused rows,
        // has no RoPE, never derives position lookup from cache length.
        pub fn expected(
            &self,
            ids: &[i64],
            positions: &[i64],
            dtype: DataType,
            wrong_clock: bool,
        ) -> BTreeMap<String, Vec<f32>> {
            let round = |v: f32| match dtype {
                DataType::Float16 => half::f16::from_f32(v).to_f32(),
                DataType::BFloat16 => half::bf16::from_f32(v).to_f32(),
                _ => v,
            };
            let mut keys = vec![Vec::<Vec<f32>>::new(); 2];
            let mut vals = keys.clone();
            let mut hidden = vec![];
            let mut logits = vec![];
            for (t, &id) in ids.iter().enumerate() {
                let position = if wrong_clock {
                    t
                } else {
                    positions[t] as usize
                };
                let mut x = (0..16)
                    .map(|j| {
                        self.weights["token_embd.weight"][id as usize * 16 + j]
                            + self.weights["position_embd.weight"][position * 16 + j]
                    })
                    .collect::<Vec<_>>();
                for layer in 0..2 {
                    let stem = format!("blk.{layer}");
                    let n = self.weighted_norm(&x, &format!("{stem}.attn_norm.weight"));
                    let projected = self.linear(&n, &format!("{stem}.attn_qkv.weight"), 48);
                    let q = &projected[..16];
                    keys[layer].push(projected[16..32].iter().map(|&v| round(v)).collect());
                    vals[layer].push(projected[32..].iter().map(|&v| round(v)).collect());
                    let mut attended = vec![0.; 16];
                    for head in 0..2 {
                        let scores = (0..=t)
                            .map(|p| {
                                (0..8)
                                    .map(|d| q[head * 8 + d] * keys[layer][p][head * 8 + d])
                                    .sum::<f32>()
                                    / 8f32.sqrt()
                            })
                            .collect::<Vec<_>>();
                        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        let weights = scores.iter().map(|s| (s - max).exp()).collect::<Vec<_>>();
                        let sum = weights.iter().sum::<f32>();
                        for p in 0..=t {
                            for d in 0..8 {
                                attended[head * 8 + d] +=
                                    weights[p] / sum * vals[layer][p][head * 8 + d];
                            }
                        }
                    }
                    let branch = self.linear(&attended, &format!("{stem}.attn_output.weight"), 16);
                    for j in 0..16 {
                        x[j] += branch[j];
                    }
                    let n = self.weighted_norm(&x, &format!("{stem}.ffn_norm.weight"));
                    let mut up = self.linear(&n, &format!("{stem}.ffn_up.weight"), 24);
                    for v in &mut up {
                        *v = 0.5
                            * *v
                            * (1.
                                + (std::f32::consts::FRAC_2_PI.sqrt()
                                    * (*v + 0.044715 * *v * *v * *v))
                                    .tanh());
                    }
                    let down = self.linear(&up, &format!("{stem}.ffn_down.weight"), 16);
                    for j in 0..16 {
                        x[j] += down[j];
                    }
                }
                let n = self.weighted_norm(&x, "output_norm.weight");
                hidden.extend(&n);
                let source = if self.weights.contains_key("output.weight") {
                    "output.weight"
                } else {
                    "token_embd.weight"
                };
                // Head bias belongs to output independently of tied source.
                let w = &self.weights[source];
                for r in 0..self.vocab {
                    logits.push(
                        (0..16).map(|c| w[r * 16 + c] * n[c]).sum::<f32>()
                            + self.weights.get("output.bias").map_or(0., |b| b[r]),
                    );
                }
            }
            let mut out = BTreeMap::from([
                ("logits".into(), logits),
                ("last_hidden_state".into(), hidden),
            ]);
            for layer in 0..2 {
                for (kind, bank) in [("key", &keys), ("value", &vals)] {
                    let mut flat = vec![];
                    for head in 0..2 {
                        assert_eq!(bank[layer].len(), ids.len());
                        for token in &bank[layer] {
                            flat.extend_from_slice(&token[head * 8..head * 8 + 8]);
                        }
                    }
                    out.insert(format!("present.{layer}.{kind}"), flat);
                }
            }
            out
        }
    }
    use onnx_runtime_ir::DataType;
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

fn options(dtype: DataType) -> BuildOptions {
    BuildOptions {
        sequence_source: onnx_genai_metadata::SequenceInputKind::TokenIds,
        context_limit: std::num::NonZeroUsize::new(4),
        cache_dtype: dtype,
        max_layers: 16,
        max_tensors: 1000,
        max_nodes: 3000,
        max_inline_bytes: 65536,
    }
}
fn check(tied: bool, head_bias: bool, dtype: DataType) {
    let f = Fixture::gpt2(tied, head_bias);
    let bytes = f.bytes();
    let dir = tempfile::tempdir().unwrap();
    std::fs::write(dir.path().join("original.gguf"), &bytes).unwrap();
    if dtype == DataType::Float32
        && let Some(path) = std::env::var_os("NXRT_GPT2_ORACLE_DIR")
    {
        let path = std::path::PathBuf::from(path);
        std::fs::create_dir_all(&path).unwrap();
        std::fs::write(
            path.join(format!(
                "gpt2-{}-{}.gguf",
                if tied { "tied" } else { "untied" },
                if head_bias { "bias" } else { "no-bias" }
            )),
            &bytes,
        )
        .unwrap();
    }
    let policy = Arc::new(MappingPolicy::default());
    let source = OpenedWeightSource::open_confined(dir.path(), "original.gguf", "original.gguf")
        .unwrap()
        .admit_and_map(policy.clone(), || Ok(()))
        .unwrap();
    let mut index =
        onnx_runtime_loader::gguf_index(source.bytes(), source.bytes().len() as u64).unwrap();
    let admitted_group = onnx_runtime_loader::AdmittedGgufGroup::from_sources(
        std::slice::from_ref(&source),
        1,
        source.bytes().len(),
        || Ok(()),
    )
    .unwrap();
    let make = |embeds: bool| {
        let mut opt = options(dtype);
        if embeds {
            opt.sequence_source = onnx_genai_metadata::SequenceInputKind::InputsEmbeds;
        }
        let built = gguf::build(&admitted_group, opt).unwrap();
        InferenceSession::builder()
            .model_graph_with_keyed_weights(
                built.graph,
                vec![KeyedWeightFile::gguf_source(source.clone())],
            )
            .external_weight_mapping_admission(policy.clone())
            .device(DevicePreference::Cpu)
            .option("optimization", "none")
            .build()
            .unwrap()
    };
    if !tied && !head_bias && dtype == DataType::Float32 {
        let mut session = make(false);
        let tokens = Tensor::from_i64(&[1, 1], &[1]).unwrap();
        let cold = (0..2)
            .flat_map(|layer| {
                ["key", "value"].map(move |kind| {
                    (
                        format!("past_key_values.{layer}.{kind}"),
                        Tensor::zeros(dtype, vec![1, 2, 0, 8]).unwrap(),
                    )
                })
            })
            .collect::<Vec<_>>();
        for position in [-1, 19, 12] {
            let positions = Tensor::from_i64(&[1, 1], &[position]).unwrap();
            let mut input = vec![("input_ids", &tokens), ("position_ids", &positions)];
            for (name, tensor) in &cold {
                input.push((name.as_str(), tensor));
            }
            let result = session.run(&input);
            if position == 12 {
                assert!(
                    result.is_ok(),
                    "valid source index above load cap must succeed after refusal"
                );
            } else {
                assert!(
                    result.is_err(),
                    "learned IDs must reject negative wrapping and source-table upper bound"
                );
            }
        }
    }
    let ids = [1, 3, 2, 5];
    let pos = [2, 5, 9, 12];
    let mut exported_suites = Vec::new();
    for (chunks, embeds) in [
        (vec![4], false),
        (vec![2, 1, 1], false),
        (vec![2, 1, 1], true),
    ] {
        let mut session = make(embeds);
        let mut cache = BTreeMap::<String, Tensor>::new();
        let mut end = 0;
        let mut exported_steps = Vec::new();
        for &n in &chunks {
            let start = end;
            end += n;
            let tokens = Tensor::from_i64(&[1, n], &ids[start..end]).unwrap();
            let positions = Tensor::from_i64(&[1, n], &pos[start..end]).unwrap();
            if start == 0 {
                for layer in 0..2 {
                    for kind in ["key", "value"] {
                        cache.insert(
                            format!("past_key_values.{layer}.{kind}"),
                            Tensor::zeros(dtype, vec![1, 2, 0, 8]).unwrap(),
                        );
                    }
                }
            }
            let raw = ids[start..end]
                .iter()
                .flat_map(|&id| {
                    f.weights["token_embd.weight"][id as usize * 16..id as usize * 16 + 16]
                        .iter()
                        .copied()
                })
                .collect::<Vec<_>>();
            let embedding = Tensor::from_f32(&[1, n, 16], &raw).unwrap();
            let mut input = vec![
                (
                    if embeds { "inputs_embeds" } else { "input_ids" },
                    if embeds { &embedding } else { &tokens },
                ),
                ("position_ids", &positions),
            ];
            for (name, tensor) in &cache {
                input.push((name.as_str(), tensor));
            }
            let names = session
                .outputs()
                .iter()
                .map(|p| p.name.clone())
                .collect::<Vec<_>>();
            let actual = names
                .into_iter()
                .zip(session.run(&input).unwrap())
                .collect::<BTreeMap<_, _>>();
            let expected = f.expected(&ids[..end], &pos[..end], dtype, false);
            assert_eq!(actual.len(), expected.len());
            for (name, tensor) in &actual {
                let v = &expected[name];
                let v = if name.starts_with("present.") {
                    v.as_slice()
                } else {
                    let width = if name == "logits" { 7 } else { 16 };
                    &v[start * width..]
                };
                near(&values(tensor), v, name);
            }
            if dtype == DataType::Float32 {
                let outputs = actual.iter().map(|(name,tensor)| (name.clone(),serde_json::json!({"shape":tensor.shape,"dtype":tensor.dtype.to_onnx(),"values":values(tensor)}))).collect::<BTreeMap<_,_>>();
                exported_steps.push(serde_json::json!({"step":exported_steps.len(),"offset":start,"current_tokens":n,"total_tokens":end,"outputs":outputs}));
            }
            cache = actual
                .into_iter()
                .filter(|(n, _)| n.starts_with("present."))
                .map(|(n, t)| (n.replacen("present.", "past_key_values.", 1), t))
                .collect();
        }
        if dtype == DataType::Float32 {
            exported_suites.push(
                serde_json::json!({"chunks":chunks,"inputs_embeds":embeds,"steps":exported_steps}),
            );
        }
    }
    if dtype == DataType::Float32
        && let Some(path) = std::env::var_os("NXRT_GPT2_ORACLE_DIR")
    {
        let file = std::path::PathBuf::from(path).join(format!(
            "gpt2-{}-{}-native.json",
            if tied { "tied" } else { "untied" },
            if head_bias { "bias" } else { "no-bias" }
        ));
        let observation = serde_json::json!({"schema":"original-gpt2-native-arrays-v1","source_sha256":source.digest().iter().map(|byte|format!("{byte:02x}")).collect::<String>(),"source_bytes":source.bytes().len(),"tied_head":tied,"output_bias":head_bias,"cache_dtype":dtype.to_onnx(),"context_limit":options(dtype).context_limit.map(std::num::NonZeroUsize::get),"input_ids":ids,"position_ids":pos,"suites":exported_suites});
        std::fs::write(file, serde_json::to_vec_pretty(&observation).unwrap()).unwrap();
    }
    let correct = f.expected(&ids, &pos, dtype, false);
    let wrong = f.expected(&ids, &pos, dtype, true);
    assert!(
        correct["logits"]
            .iter()
            .zip(&wrong["logits"])
            .any(|(a, b)| (a - b).abs() > 0.001),
        "fixture must detect append-clock positional lookup"
    );
    let mut tensor_bound = options(dtype);
    tensor_bound.max_tensors = index.tensors.len() - 1;
    let error = gguf::inspect_headers(&index, tensor_bound, None)
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("tensor inventory") && error.contains("max_tensors"),
        "{error}"
    );
    // Declared adapter/projector ownership must not be reinterpreted as a model.
    let original_type = index.metadata.insert(
        "general.type",
        onnx_runtime_loader::GgufMetadataValue::String("adapter"),
    );
    let error = gguf::inspect_headers(&index, options(dtype), None)
        .err()
        .unwrap()
        .to_string();
    assert!(
        error.contains("general.type") && error.contains("decoder model"),
        "{error}"
    );
    if let Some(original) = original_type {
        index.metadata.insert("general.type", original);
    } else {
        index.metadata.remove("general.type");
    }
    // Strict source facts and mandatory bias errors do not poison a retry.
    let norm = index.tensors.remove("blk.0.ffn_norm.bias").unwrap();
    assert!(gguf::inspect_headers(&index, options(dtype), None).is_err());
    index.tensors.insert("blk.0.ffn_norm.bias".into(), norm);
    index.metadata.insert(
        "gpt2.rope.dimension_count",
        onnx_runtime_loader::GgufMetadataValue::Uint32(8),
    );
    assert!(
        gguf::inspect_headers(&index, options(dtype), None)
            .err()
            .unwrap()
            .to_string()
            .contains("semantic consumer")
    );
    index.metadata.remove("gpt2.rope.dimension_count");
    assert!(gguf::inspect_headers(&index, options(dtype), None).is_ok());
}
#[test]
fn gpt2_learned_positions_fused_nonfourfold_ffn_tied_and_untied_heads() {
    for tied in [false, true] {
        for bias in [false, true] {
            check(tied, bias, DataType::Float32);
        }
    }
}
#[test]
fn gpt2_learned_positions_half_kv_boundaries() {
    for dtype in [DataType::Float16, DataType::BFloat16] {
        check(true, true, dtype);
    }
}
