//! End-to-end synthetic GGUF build + native CPU EP execution tests for all 4
//! RWKV-6 / RWKV-7 architectures (`rwkv6`, `rwkv6qwen2`, `rwkv7`, `arwkv7`),
//! proving:
//! 1. Mobius emits canonical `ai.ggml::RwkvWkv6` / `GatedLinearAttn` / `RwkvWkv7`
//! 2. `onnx-runtime-session` seamlessly lowers and executes them on native CPU
//! 3. Multi-token prefill logits match sequential single-token stateful decode
//!    step-by-step to `< 1e-4` (exact recurrent state-carry invariance).
use onnx_genai_metadata::SequenceInputKind;
use onnx_genai_mobius::{
    builder::Limits,
    gguf::{self, BuildOptions},
};
use onnx_runtime_ir::{DataType, ai_ggml};
use onnx_runtime_loader::{AdmittedGgufGroup, KeyedWeightFile, OpenedWeightSource};
use onnx_runtime_memory_api::source_mapping::{ExternalMappingAdmission, ExternalMappingLease};
use onnx_runtime_session::{DevicePreference, InferenceSession, Tensor};
use std::{collections::BTreeMap, path::Path, sync::Arc};

#[path = "support/build_gguf_lora.rs"]
mod wire;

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

struct GgufBuilder {
    facts: Vec<(String, u32, Vec<u8>)>,
    tensors: Vec<(String, u32, Vec<u64>, Vec<u8>)>,
}

impl GgufBuilder {
    fn new(arch: &str, name: &str) -> Self {
        let mut b = Self {
            facts: Vec::new(),
            tensors: Vec::new(),
        };
        b.str("general.architecture", arch);
        b.str("general.name", name);
        b.u32("general.file_type", 0);
        b.u32("general.quantization_version", 2);
        b
    }

    fn str(&mut self, key: &str, val: &str) {
        self.facts.push((key.to_owned(), 8, wire::string(val)));
    }

    fn u32(&mut self, key: &str, val: u32) {
        self.facts
            .push((key.to_owned(), 4, val.to_le_bytes().to_vec()));
    }

    fn f32(&mut self, key: &str, val: f32) {
        self.facts
            .push((key.to_owned(), 6, val.to_le_bytes().to_vec()));
    }

    fn add_f32(&mut self, name: &str, shape: &[usize], seed: usize, scale: f32) {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| {
                let x =
                    ((i.wrapping_mul(31).wrapping_add(seed.wrapping_mul(17))) % 29) as f32 - 14.0;
                x * scale
            })
            .collect();
        self.add_f32_exact(name, shape, &data);
    }

    fn add_ones(&mut self, name: &str, shape: &[usize]) {
        let n: usize = shape.iter().product();
        self.add_f32_exact(name, shape, &vec![1.0f32; n]);
    }

    fn add_zeros(&mut self, name: &str, shape: &[usize]) {
        let n: usize = shape.iter().product();
        self.add_f32_exact(name, shape, &vec![0.0f32; n]);
    }

    fn add_f32_exact(&mut self, name: &str, shape: &[usize], data: &[f32]) {
        assert_eq!(data.len(), shape.iter().product::<usize>(), "tensor {name}");
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        self.tensors.push((
            name.to_owned(),
            0,
            shape.iter().map(|&d| d as u64).collect(),
            bytes,
        ));
    }
}

fn verify_rwkv_chunk_equivalence(
    b: &GgufBuilder,
    label: &str,
    expected_ggml_op: &str,
    vocab: usize,
) {
    let dir = tempfile::tempdir().unwrap();
    let filename = format!("{label}.gguf");
    let bytes = wire::container(&b.facts, &b.tensors);
    std::fs::write(dir.path().join(&filename), &bytes).unwrap();
    let policy = Arc::new(Mapping);
    let source = OpenedWeightSource::open_confined(dir.path(), &filename, &filename)
        .unwrap()
        .admit_and_map(policy.clone(), || Ok(()))
        .unwrap();
    let group =
        AdmittedGgufGroup::from_sources(std::slice::from_ref(&source), 1, bytes.len(), || Ok(()))
            .unwrap();
    let opts = BuildOptions {
        sequence_source: SequenceInputKind::TokenIds,
        context_limit: None,
        cache_dtype: DataType::Float32,
        max_layers: 16,
        max_tensors: 1024,
        max_nodes: 8192,
        max_inline_bytes: 1024 * 1024,
    };
    let resolved =
        gguf::resolve(&group, opts, None).unwrap_or_else(|e| panic!("resolve {label} failed: {e}"));
    let built = resolved
        .build(
            opts.sequence_source,
            Limits {
                max_nodes: opts.max_nodes,
                max_inline_bytes: opts.max_inline_bytes,
            },
        )
        .unwrap_or_else(|e| panic!("build {label} failed: {e}"));

    assert!(
        built
            .graph
            .nodes()
            .values()
            .any(|n| n.domain() == ai_ggml::DOMAIN && n.op_type == expected_ggml_op),
        "{label}: expected ai.ggml::{expected_ggml_op} node in Mobius graph"
    );

    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(built.graph, vec![KeyedWeightFile::gguf_source(source)])
        .external_weight_mapping_admission(policy)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap_or_else(|e| panic!("session build {label} failed: {e}"));

    let zero_states = |session: &InferenceSession| -> BTreeMap<String, Tensor> {
        let mut map = BTreeMap::new();
        for info in session.inputs() {
            if info.name.starts_with("past_state.") {
                let shape: Vec<usize> = info.shape.iter().map(|d| d.as_static().unwrap()).collect();
                let n: usize = shape.iter().product();
                map.insert(
                    info.name.clone(),
                    Tensor::from_f32(&shape, &vec![0.0f32; n]).unwrap(),
                );
            }
        }
        map
    };

    // 1. Single 3-token prefill [1, 2, 4]
    let seq = [1i64, 2, 4];
    let prefill_logits = {
        let mut inputs = zero_states(&session);
        inputs.insert(
            "input_ids".into(),
            Tensor::from_i64(&[1, seq.len()], &seq).unwrap(),
        );
        let refs: Vec<(&str, &Tensor)> = inputs.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let outs = session
            .run(&refs)
            .unwrap_or_else(|e| panic!("prefill {label} failed: {e}"));
        outs[0].to_vec_f32()
    };
    assert_eq!(prefill_logits.len(), seq.len() * vocab);
    assert!(prefill_logits.iter().all(|v| v.is_finite()));

    // 2. Step-by-step autoregressive decode [1] -> [2] -> [4]
    let mut state = zero_states(&session);
    let mut step_logits_all = Vec::new();
    let out_names: Vec<String> = session.outputs().iter().map(|o| o.name.clone()).collect();
    for &tok in &seq {
        state.insert(
            "input_ids".into(),
            Tensor::from_i64(&[1, 1], &[tok]).unwrap(),
        );
        let refs: Vec<(&str, &Tensor)> = state.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let outs = session
            .run(&refs)
            .unwrap_or_else(|e| panic!("decode {label} failed: {e}"));
        step_logits_all.extend_from_slice(&outs[0].to_vec_f32());
        let mut next_state = BTreeMap::new();
        for (name, tensor) in out_names.iter().zip(outs) {
            if let Some(rest) = name.strip_prefix("present_state.") {
                next_state.insert(format!("past_state.{rest}"), tensor);
            }
        }
        state = next_state;
    }

    let max_err = prefill_logits
        .iter()
        .zip(&step_logits_all)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        max_err < 1e-4,
        "{label}: chunk prefill vs step-by-step decode diverged (max_err = {max_err})"
    );
}

#[test]
fn all_4_rwkv6_and_rwkv7_models_match_chunk_vs_stepwise_decode() {
    let (h, head_size, extra, decay_dim, ff, vocab) =
        (8usize, 4usize, 4usize, 4usize, 12usize, 10usize);
    let heads = h / head_size;

    // 1. rwkv6
    {
        let mut b = GgufBuilder::new("rwkv6", "tiny-rwkv6");
        b.u32("rwkv6.context_length", 32);
        b.u32("rwkv6.embedding_length", h as u32);
        b.u32("rwkv6.block_count", 2);
        b.u32("rwkv6.wkv.head_size", head_size as u32);
        b.u32("rwkv6.time_mix_extra_dim", extra as u32);
        b.u32("rwkv6.time_decay_extra_dim", decay_dim as u32);
        b.f32("rwkv6.attention.layer_norm_epsilon", 1e-5);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        b.add_ones("token_embd_norm.weight", &[h]);
        b.add_zeros("token_embd_norm.bias", &[h]);
        b.add_ones("output_norm.weight", &[h]);
        b.add_zeros("output_norm.bias", &[h]);
        b.add_f32("output.weight", &[vocab, h], 99, 0.05);
        for i in 0..2 {
            let s = format!("blk.{i}");
            b.add_ones(&format!("{s}.attn_norm.weight"), &[h]);
            b.add_zeros(&format!("{s}.attn_norm.bias"), &[h]);
            b.add_ones(&format!("{s}.attn_norm_2.weight"), &[h]);
            b.add_zeros(&format!("{s}.attn_norm_2.bias"), &[h]);
            b.add_f32(
                &format!("{s}.time_mix_lerp_x.weight"),
                &[1, 1, h],
                10 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.time_mix_lerp_fused.weight"),
                &[5, 1, 1, h],
                11 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.time_mix_w1.weight"),
                &[5 * extra, h],
                12 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.time_mix_w2.weight"),
                &[5, h, extra],
                13 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.time_mix_first.weight"),
                &[heads, head_size],
                14 + i,
                0.05,
            );
            b.add_f32(&format!("{s}.time_mix_decay.weight"), &[h], 15 + i, 0.05);
            b.add_f32(
                &format!("{s}.time_mix_decay_w1.weight"),
                &[decay_dim, h],
                16 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.time_mix_decay_w2.weight"),
                &[h, decay_dim],
                17 + i,
                0.05,
            );
            b.add_f32(&format!("{s}.time_mix_key.weight"), &[h, h], 18 + i, 0.05);
            b.add_f32(&format!("{s}.time_mix_value.weight"), &[h, h], 19 + i, 0.05);
            b.add_f32(
                &format!("{s}.time_mix_receptance.weight"),
                &[h, h],
                20 + i,
                0.05,
            );
            b.add_f32(&format!("{s}.time_mix_gate.weight"), &[h, h], 21 + i, 0.05);
            b.add_ones(&format!("{s}.time_mix_ln.weight"), &[h]);
            b.add_zeros(&format!("{s}.time_mix_ln.bias"), &[h]);
            b.add_f32(
                &format!("{s}.time_mix_output.weight"),
                &[h, h],
                22 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.channel_mix_lerp_k.weight"),
                &[1, 1, h],
                23 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.channel_mix_lerp_r.weight"),
                &[1, 1, h],
                24 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.channel_mix_key.weight"),
                &[ff, h],
                25 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.channel_mix_value.weight"),
                &[h, ff],
                26 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.channel_mix_receptance.weight"),
                &[h, h],
                27 + i,
                0.05,
            );
        }
        verify_rwkv_chunk_equivalence(&b, "rwkv6", ai_ggml::RWKV_WKV6, vocab);
    }

    // 2. rwkv6qwen2 (GatedLinearAttn + GQA + SwiGLU)
    {
        let mut b = GgufBuilder::new("rwkv6qwen2", "tiny-rwkv6qwen2");
        b.u32("rwkv6qwen2.context_length", 32);
        b.u32("rwkv6qwen2.embedding_length", h as u32);
        b.u32("rwkv6qwen2.block_count", 2);
        b.u32("rwkv6qwen2.wkv.head_size", head_size as u32);
        b.u32("rwkv6qwen2.attention.head_count_kv", 1);
        b.u32("rwkv6qwen2.time_mix_extra_dim", extra as u32);
        b.u32("rwkv6qwen2.time_decay_extra_dim", decay_dim as u32);
        b.f32("rwkv6qwen2.attention.layer_norm_rms_epsilon", 1e-6);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        b.add_ones("output_norm.weight", &[h]);
        b.add_f32("output.weight", &[vocab, h], 99, 0.05);
        for i in 0..2 {
            let s = format!("blk.{i}");
            b.add_ones(&format!("{s}.attn_norm.weight"), &[h]);
            b.add_f32(
                &format!("{s}.time_mix_lerp_x.weight"),
                &[1, 1, h],
                10 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.time_mix_lerp_fused.weight"),
                &[5, 1, 1, h],
                11 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.time_mix_w1.weight"),
                &[5 * extra, h],
                12 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.time_mix_w2.weight"),
                &[5, h, extra],
                13 + i,
                0.05,
            );
            b.add_f32(&format!("{s}.time_mix_decay.weight"), &[h], 15 + i, 0.05);
            b.add_f32(
                &format!("{s}.time_mix_decay_w1.weight"),
                &[decay_dim, h],
                16 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.time_mix_decay_w2.weight"),
                &[h, decay_dim],
                17 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.time_mix_key.weight"),
                &[head_size, h],
                18 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.time_mix_value.weight"),
                &[head_size, h],
                19 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.time_mix_receptance.weight"),
                &[h, h],
                20 + i,
                0.05,
            );
            b.add_f32(&format!("{s}.time_mix_gate.weight"), &[h, h], 21 + i, 0.05);
            b.add_f32(
                &format!("{s}.time_mix_output.weight"),
                &[h, h],
                22 + i,
                0.05,
            );
            b.add_ones(&format!("{s}.ffn_norm.weight"), &[h]);
            b.add_f32(&format!("{s}.ffn_gate.weight"), &[ff, h], 25 + i, 0.05);
            b.add_f32(&format!("{s}.ffn_up.weight"), &[ff, h], 26 + i, 0.05);
            b.add_f32(&format!("{s}.ffn_down.weight"), &[h, ff], 27 + i, 0.05);
        }
        verify_rwkv_chunk_equivalence(&b, "rwkv6qwen2", ai_ggml::GATED_LINEAR_ATTN, vocab);
    }

    // 3. rwkv7 & 4. arwkv7
    for (arch, is_arwkv7) in [("rwkv7", false), ("arwkv7", true)] {
        let mut b = GgufBuilder::new(arch, &format!("tiny-{arch}"));
        b.u32(&format!("{arch}.context_length"), 32);
        b.u32(&format!("{arch}.embedding_length"), h as u32);
        b.u32(&format!("{arch}.block_count"), 2);
        b.u32(&format!("{arch}.wkv.head_size"), head_size as u32);
        if is_arwkv7 {
            b.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
        } else {
            b.f32(&format!("{arch}.attention.layer_norm_epsilon"), 1e-5);
        }
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        if !is_arwkv7 {
            b.add_ones("token_embd_norm.weight", &[h]);
            b.add_zeros("token_embd_norm.bias", &[h]);
            b.add_zeros("output_norm.bias", &[h]);
        }
        b.add_ones("output_norm.weight", &[h]);
        b.add_f32("output.weight", &[vocab, h], 99, 0.05);
        for i in 0..2 {
            let s = format!("blk.{i}");
            b.add_ones(&format!("{s}.attn_norm.weight"), &[h]);
            if !is_arwkv7 {
                b.add_zeros(&format!("{s}.attn_norm.bias"), &[h]);
                b.add_ones(&format!("{s}.attn_norm_2.weight"), &[h]);
                b.add_zeros(&format!("{s}.attn_norm_2.bias"), &[h]);
                b.add_ones(&format!("{s}.time_mix_ln.weight"), &[h]);
                b.add_zeros(&format!("{s}.time_mix_ln.bias"), &[h]);
            }
            b.add_f32(
                &format!("{s}.time_mix_lerp_fused.weight"),
                &[6, 1, 1, h],
                10 + i,
                0.05,
            );
            b.add_f32(&format!("{s}.time_mix_w0.weight"), &[h], 11 + i, 0.05);
            b.add_f32(&format!("{s}.time_mix_w1.weight"), &[4, h], 12 + i, 0.05);
            b.add_f32(&format!("{s}.time_mix_w2.weight"), &[h, 4], 13 + i, 0.05);
            b.add_f32(&format!("{s}.time_mix_a0.weight"), &[h], 14 + i, 0.05);
            b.add_f32(&format!("{s}.time_mix_a1.weight"), &[4, h], 15 + i, 0.05);
            b.add_f32(&format!("{s}.time_mix_a2.weight"), &[h, 4], 16 + i, 0.05);
            if i > 0 {
                b.add_f32(&format!("{s}.time_mix_v0.weight"), &[h], 17 + i, 0.05);
                b.add_f32(&format!("{s}.time_mix_v1.weight"), &[4, h], 18 + i, 0.05);
                b.add_f32(&format!("{s}.time_mix_v2.weight"), &[h, 4], 19 + i, 0.05);
            }
            b.add_f32(&format!("{s}.time_mix_g1.weight"), &[4, h], 20 + i, 0.05);
            b.add_f32(&format!("{s}.time_mix_g2.weight"), &[h, 4], 21 + i, 0.05);
            b.add_f32(&format!("{s}.time_mix_k_k.weight"), &[h], 22 + i, 0.05);
            b.add_f32(&format!("{s}.time_mix_k_a.weight"), &[h], 23 + i, 0.05);
            b.add_f32(&format!("{s}.time_mix_r_k.weight"), &[h], 24 + i, 0.05);
            b.add_f32(&format!("{s}.time_mix_key.weight"), &[h, h], 25 + i, 0.05);
            b.add_f32(&format!("{s}.time_mix_value.weight"), &[h, h], 26 + i, 0.05);
            b.add_f32(
                &format!("{s}.time_mix_receptance.weight"),
                &[h, h],
                27 + i,
                0.05,
            );
            b.add_f32(
                &format!("{s}.time_mix_output.weight"),
                &[h, h],
                28 + i,
                0.05,
            );
            if is_arwkv7 {
                b.add_ones(&format!("{s}.ffn_norm.weight"), &[h]);
                b.add_f32(&format!("{s}.ffn_gate.weight"), &[ff, h], 30 + i, 0.05);
                b.add_f32(&format!("{s}.ffn_up.weight"), &[ff, h], 31 + i, 0.05);
                b.add_f32(&format!("{s}.ffn_down.weight"), &[h, ff], 32 + i, 0.05);
            } else {
                b.add_f32(
                    &format!("{s}.channel_mix_lerp_k.weight"),
                    &[1, 1, h],
                    30 + i,
                    0.05,
                );
                b.add_f32(
                    &format!("{s}.channel_mix_key.weight"),
                    &[ff, h],
                    31 + i,
                    0.05,
                );
                b.add_f32(
                    &format!("{s}.channel_mix_value.weight"),
                    &[h, ff],
                    32 + i,
                    0.05,
                );
            }
        }
        verify_rwkv_chunk_equivalence(&b, arch, ai_ggml::RWKV_WKV7, vocab);
    }
}
