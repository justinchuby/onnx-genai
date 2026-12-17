//! End-to-end native CPU EP execution tests for all 17 Wave 4A DSA,
//! Manifold-Constrained Hyper-Connections (mHC), and Kimi Delta Attention (KDA)
//! experimental GGUF architectures:
//! `deepseek32`, `glm-dsa`, `mistral-large4`, `dots3note`, `kimi-linear`,
//! `kimi-k3`, `kimi-k31`, `bailingmoe3`, `deepseek4`, `deepseek41`,
//! `glm5-next`, `hy_v4`, `hy_v4_flash`, `xing4_0`, `raon1`, `metis16`, `clef2`.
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

#[allow(clippy::too_many_arguments)]
fn add_mla_layer(
    b: &mut GgufBuilder,
    i: usize,
    h: usize,
    heads: usize,
    q_lora: usize,
    kv_lora: usize,
    nope: usize,
    rope: usize,
    val_w: usize,
    with_dsa: bool,
    with_gate: bool,
) {
    let s = format!("blk.{i}");
    b.add_ones(&format!("{s}.attn_norm.weight"), &[h]);
    b.add_f32(&format!("{s}.attn_q_a.weight"), &[q_lora, h], 10 + i, 0.05);
    b.add_ones(&format!("{s}.attn_q_a_norm.weight"), &[q_lora]);
    b.add_f32(
        &format!("{s}.attn_q_b.weight"),
        &[heads * (nope + rope), q_lora],
        11 + i,
        0.05,
    );
    b.add_f32(
        &format!("{s}.attn_kv_a_mqa.weight"),
        &[kv_lora + rope, h],
        12 + i,
        0.05,
    );
    b.add_ones(&format!("{s}.attn_kv_a_norm.weight"), &[kv_lora]);
    b.add_f32(
        &format!("{s}.attn_k_b.weight"),
        &[heads, kv_lora, nope],
        13 + i,
        0.05,
    );
    b.add_f32(
        &format!("{s}.attn_v_b.weight"),
        &[heads, val_w, kv_lora],
        14 + i,
        0.05,
    );
    b.add_f32(
        &format!("{s}.attn_output.weight"),
        &[h, heads * val_w],
        15 + i,
        0.05,
    );
    if with_gate {
        b.add_f32(
            &format!("{s}.attn_gate.weight"),
            &[heads * val_w, h],
            16 + i,
            0.05,
        );
    }
    if with_dsa {
        b.add_f32(
            &format!("{s}.indexer.attn_q_b.weight"),
            &[2 * 4, q_lora],
            20 + i,
            0.05,
        );
        b.add_f32(&format!("{s}.indexer.attn_k.weight"), &[4, h], 21 + i, 0.05);
        b.add_ones(&format!("{s}.indexer.k_norm.weight"), &[4]);
        b.add_zeros(&format!("{s}.indexer.k_norm.bias"), &[4]);
        b.add_f32(&format!("{s}.indexer.proj.weight"), &[2, h], 22 + i, 0.05);
    }
}

fn add_kda_layer(
    b: &mut GgufBuilder,
    i: usize,
    h: usize,
    heads: usize,
    head_dim: usize,
    conv_k: usize,
) {
    let s = format!("blk.{i}");
    let d_in = heads * head_dim;
    b.add_ones(&format!("{s}.attn_norm.weight"), &[h]);
    b.add_f32(&format!("{s}.attn_q.weight"), &[d_in, h], 30 + i, 0.05);
    b.add_f32(&format!("{s}.attn_k.weight"), &[d_in, h], 31 + i, 0.05);
    b.add_f32(&format!("{s}.attn_v.weight"), &[d_in, h], 32 + i, 0.05);
    b.add_f32(
        &format!("{s}.ssm_conv1d_q.weight"),
        &[d_in, conv_k],
        33 + i,
        0.05,
    );
    b.add_f32(
        &format!("{s}.ssm_conv1d_k.weight"),
        &[d_in, conv_k],
        34 + i,
        0.05,
    );
    b.add_f32(
        &format!("{s}.ssm_conv1d_v.weight"),
        &[d_in, conv_k],
        35 + i,
        0.05,
    );
    b.add_f32(&format!("{s}.ssm_f_a.weight"), &[4, h], 36 + i, 0.05);
    b.add_f32(&format!("{s}.ssm_f_b.weight"), &[d_in, 4], 37 + i, 0.05);
    b.add_zeros(&format!("{s}.ssm_dt.bias"), &[d_in]);
    b.add_f32_exact(&format!("{s}.ssm_a"), &[heads], &vec![-0.25f32; heads]);
    b.add_f32(&format!("{s}.ssm_beta.weight"), &[heads, h], 38 + i, 0.05);
    b.add_f32(&format!("{s}.ssm_g_a.weight"), &[4, h], 39 + i, 0.05);
    b.add_f32(&format!("{s}.ssm_g_b.weight"), &[d_in, 4], 40 + i, 0.05);
    b.add_ones(&format!("{s}.ssm_norm.weight"), &[head_dim]);
    b.add_f32(&format!("{s}.attn_output.weight"), &[h, d_in], 41 + i, 0.05);
}

fn add_hc_head(b: &mut GgufBuilder, prefix: &str, h: usize, lanes: usize, seed: usize) {
    b.add_f32(
        &format!("{prefix}_fn.weight"),
        &[lanes, lanes * h],
        seed,
        0.04,
    );
    b.add_zeros(&format!("{prefix}_base.weight"), &[lanes]);
    b.add_f32_exact(&format!("{prefix}_scale.weight"), &[1], &[0.1]);
}

fn add_hc(b: &mut GgufBuilder, prefix: &str, h: usize, lanes: usize, seed: usize) {
    let mix = lanes * (lanes + 2);
    b.add_f32(
        &format!("{prefix}_fn.weight"),
        &[mix, lanes * h],
        seed,
        0.04,
    );
    b.add_zeros(&format!("{prefix}_base.weight"), &[mix]);
    b.add_f32_exact(&format!("{prefix}_scale.weight"), &[3], &[0.1, 0.1, 0.1]);
}

fn add_moe_ffn(b: &mut GgufBuilder, i: usize, h: usize, ff: usize, n_exp: usize) {
    let s = format!("blk.{i}");
    b.add_ones(&format!("{s}.ffn_norm.weight"), &[h]);
    b.add_f32(
        &format!("{s}.ffn_gate_inp.weight"),
        &[n_exp, h],
        50 + i,
        0.05,
    );
    b.add_zeros(&format!("{s}.exp_probs_b.bias"), &[n_exp]);
    b.add_f32(
        &format!("{s}.ffn_gate_exps.weight"),
        &[n_exp, ff, h],
        51 + i,
        0.05,
    );
    b.add_f32(
        &format!("{s}.ffn_up_exps.weight"),
        &[n_exp, ff, h],
        52 + i,
        0.05,
    );
    b.add_f32(
        &format!("{s}.ffn_down_exps.weight"),
        &[n_exp, h, ff],
        53 + i,
        0.05,
    );
    b.add_f32(
        &format!("{s}.ffn_gate_shexp.weight"),
        &[ff, h],
        54 + i,
        0.05,
    );
    b.add_f32(&format!("{s}.ffn_up_shexp.weight"), &[ff, h], 55 + i, 0.05);
    b.add_f32(
        &format!("{s}.ffn_down_shexp.weight"),
        &[h, ff],
        56 + i,
        0.05,
    );
}

fn verify_dsa_mhc_prefill_decode(
    b: &GgufBuilder,
    label: &str,
    expect_ggml_ops: &[&str],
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
        max_nodes: 16384,
        max_inline_bytes: 4 * 1024 * 1024,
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

    for &op in expect_ggml_ops {
        assert!(
            built
                .graph
                .nodes()
                .values()
                .any(|n| n.domain() == ai_ggml::DOMAIN && n.op_type == op),
            "{label}: expected ai.ggml::{op} node in Mobius graph"
        );
    }

    let mut session = InferenceSession::builder()
        .model_graph_with_keyed_weights(built.graph, vec![KeyedWeightFile::gguf_source(source)])
        .external_weight_mapping_admission(policy)
        .device(DevicePreference::Cpu)
        .option("optimization", "none")
        .build()
        .unwrap_or_else(|e| panic!("session build {label} failed: {e}"));

    let init_states = |session: &InferenceSession| -> BTreeMap<String, Tensor> {
        let mut map = BTreeMap::new();
        for info in session.inputs() {
            if info.name.starts_with("past_") {
                let shape: Vec<usize> = info
                    .shape
                    .iter()
                    .map(|d| d.as_static().unwrap_or(0))
                    .collect();
                let n: usize = shape.iter().product();
                map.insert(
                    info.name.clone(),
                    Tensor::from_f32(&shape, &vec![0.0f32; n]).unwrap(),
                );
            }
        }
        map
    };

    // Prefill 3 tokens [1, 2, 3], then decode 1 token [4].
    let mut state = init_states(&session);
    state.insert(
        "input_ids".into(),
        Tensor::from_i64(&[1, 3], &[1, 2, 3]).unwrap(),
    );
    state.insert(
        "position_ids".into(),
        Tensor::from_i64(&[1, 3], &[0, 1, 2]).unwrap(),
    );
    let refs: Vec<(&str, &Tensor)> = state.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let out_names: Vec<String> = session.outputs().iter().map(|o| o.name.clone()).collect();
    let prefill_outs = session
        .run(&refs)
        .unwrap_or_else(|e| panic!("prefill {label} failed: {e}"));
    let prefill_logits = prefill_outs[0].to_vec_f32();
    assert_eq!(prefill_logits.len(), 3 * vocab);
    assert!(prefill_logits.iter().all(|v| v.is_finite()));

    let mut next_state = BTreeMap::new();
    for (name, tensor) in out_names.iter().zip(prefill_outs) {
        if let Some(rest) = name.strip_prefix("present.") {
            next_state.insert(format!("past_key_values.{rest}"), tensor);
        } else if let Some(rest) = name.strip_prefix("present_state.") {
            next_state.insert(format!("past_state.{rest}"), tensor);
        }
    }
    next_state.insert("input_ids".into(), Tensor::from_i64(&[1, 1], &[4]).unwrap());
    next_state.insert(
        "position_ids".into(),
        Tensor::from_i64(&[1, 1], &[3]).unwrap(),
    );
    let refs2: Vec<(&str, &Tensor)> = next_state.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let decode_outs = session
        .run(&refs2)
        .unwrap_or_else(|e| panic!("decode {label} failed: {e}"));
    let decode_logits = decode_outs[0].to_vec_f32();
    assert_eq!(decode_logits.len(), vocab);
    assert!(decode_logits.iter().all(|v| v.is_finite()));
}

#[test]
fn all_17_dsa_mhc_and_kda_architectures_execute_prefill_and_decode() {
    let (h, ff, vocab) = (8usize, 12usize, 10usize);

    // 1. DSA MLA + MoE family: deepseek32, glm-dsa, mistral-large4, dots3note
    for arch in ["deepseek32", "glm-dsa", "mistral-large4", "dots3note"] {
        let mut b = GgufBuilder::new(arch, &format!("tiny-{arch}"));
        b.u32(&format!("{arch}.context_length"), 32);
        b.u32(&format!("{arch}.embedding_length"), h as u32);
        b.u32(&format!("{arch}.block_count"), 2);
        b.u32(&format!("{arch}.attention.head_count"), 2);
        b.u32(&format!("{arch}.attention.q_lora_rank"), 6);
        b.u32(&format!("{arch}.attention.kv_lora_rank"), 6);
        b.u32(&format!("{arch}.attention.key_length_mla"), 8);
        b.u32(&format!("{arch}.attention.value_length_mla"), 4);
        b.u32(&format!("{arch}.rope.dimension_count"), 4);
        b.u32(&format!("{arch}.attention.indexer.head_count"), 2);
        b.u32(&format!("{arch}.attention.indexer.key_length"), 4);
        b.u32(&format!("{arch}.attention.indexer.top_k"), 2);
        b.u32(&format!("{arch}.expert_count"), 4);
        b.u32(&format!("{arch}.expert_used_count"), 2);
        b.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        b.add_ones("output_norm.weight", &[h]);
        b.add_f32("output.weight", &[vocab, h], 99, 0.05);
        for i in 0..2 {
            add_mla_layer(&mut b, i, h, 2, 6, 6, 4, 4, 4, true, arch == "dots3note");
            add_moe_ffn(&mut b, i, h, ff, 4);
        }
        verify_dsa_mhc_prefill_decode(&b, arch, &[ai_ggml::LIGHTNING_INDEXER], vocab);
    }

    // 2. KDA + MLA/DSA + MoE family: kimi-linear, kimi-k3, kimi-k31, bailingmoe3
    for arch in ["kimi-linear", "kimi-k3", "kimi-k31", "bailingmoe3"] {
        let with_dsa = arch == "kimi-k31";
        let mut b = GgufBuilder::new(arch, &format!("tiny-{arch}"));
        b.u32(&format!("{arch}.context_length"), 32);
        b.u32(&format!("{arch}.embedding_length"), h as u32);
        b.u32(&format!("{arch}.block_count"), 2);
        b.u32(&format!("{arch}.attention.head_count"), 2);
        b.u32(&format!("{arch}.attention.q_lora_rank"), 6);
        b.u32(&format!("{arch}.attention.kv_lora_rank"), 6);
        b.u32(&format!("{arch}.attention.key_length_mla"), 8);
        b.u32(&format!("{arch}.attention.value_length_mla"), 4);
        b.u32(&format!("{arch}.rope.dimension_count"), 4);
        b.u32(&format!("{arch}.kda.head_dim"), 4);
        b.u32(&format!("{arch}.expert_count"), 4);
        b.u32(&format!("{arch}.expert_used_count"), 2);
        if with_dsa {
            b.u32(&format!("{arch}.attention.indexer.head_count"), 2);
            b.u32(&format!("{arch}.attention.indexer.key_length"), 4);
            b.u32(&format!("{arch}.attention.indexer.top_k"), 2);
        }
        b.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        b.add_ones("output_norm.weight", &[h]);
        b.add_f32("output.weight", &[vocab, h], 99, 0.05);
        // Layer 0: KDA, Layer 1: MLA (+ DSA for kimi-k31)
        add_kda_layer(&mut b, 0, h, 2, 4, 4);
        add_moe_ffn(&mut b, 0, h, ff, 4);
        add_mla_layer(&mut b, 1, h, 2, 6, 6, 4, 4, 4, with_dsa, true);
        add_moe_ffn(&mut b, 1, h, ff, 4);
        let ops: &[&str] = if with_dsa {
            &[ai_ggml::LIGHTNING_INDEXER]
        } else {
            &[]
        };
        verify_dsa_mhc_prefill_decode(&b, arch, ops, vocab);
    }

    // 3. mHC Hyper-Connections (+ DSA / MLA / KDA / GQA) family:
    //    deepseek4, deepseek41, glm5-next, hy_v4, hy_v4_flash, xing4_0, raon1, metis16, clef2
    for arch in [
        "deepseek4",
        "deepseek41",
        "glm5-next",
        "hy_v4",
        "hy_v4_flash",
        "xing4_0",
        "raon1",
        "metis16",
        "clef2",
    ] {
        let lanes = 2usize;
        let has_dsa = matches!(
            arch,
            "deepseek4" | "deepseek41" | "glm5-next" | "hy_v4" | "hy_v4_flash" | "clef2"
        );
        let has_kda = matches!(arch, "glm5-next" | "raon1");
        let mut b = GgufBuilder::new(arch, &format!("tiny-{arch}"));
        b.u32(&format!("{arch}.context_length"), 32);
        b.u32(&format!("{arch}.embedding_length"), h as u32);
        b.u32(&format!("{arch}.block_count"), 2);
        b.u32(&format!("{arch}.attention.head_count"), 2);
        b.u32(&format!("{arch}.attention.q_lora_rank"), 6);
        b.u32(&format!("{arch}.attention.kv_lora_rank"), 6);
        b.u32(&format!("{arch}.attention.key_length_mla"), 8);
        b.u32(&format!("{arch}.attention.value_length_mla"), 4);
        b.u32(&format!("{arch}.rope.dimension_count"), 4);
        b.u32(&format!("{arch}.hyper_connection.count"), lanes as u32);
        b.f32(&format!("{arch}.hyper_connection.epsilon"), 1e-6);
        b.u32(&format!("{arch}.hyper_connection.sinkhorn_iterations"), 4);
        b.u32(&format!("{arch}.expert_count"), 4);
        b.u32(&format!("{arch}.expert_used_count"), 2);
        if has_kda {
            b.u32(&format!("{arch}.kda.head_dim"), 4);
        }
        if has_dsa {
            b.u32(&format!("{arch}.attention.indexer.head_count"), 2);
            b.u32(&format!("{arch}.attention.indexer.key_length"), 4);
            b.u32(&format!("{arch}.attention.indexer.top_k"), 2);
        }
        b.f32(&format!("{arch}.attention.layer_norm_rms_epsilon"), 1e-6);
        b.add_f32("token_embd.weight", &[vocab, h], 1, 0.08);
        b.add_ones("output_norm.weight", &[h]);
        b.add_f32("output.weight", &[vocab, h], 99, 0.05);
        add_hc_head(&mut b, "output_hc", h, lanes, 90);
        for i in 0..2 {
            add_hc(&mut b, &format!("blk.{i}.hc_attn"), h, lanes, 70 + i);
            add_hc(&mut b, &format!("blk.{i}.hc_ffn"), h, lanes, 80 + i);
            if has_kda && i == 0 {
                add_kda_layer(&mut b, i, h, 2, 4, 4);
            } else {
                add_mla_layer(&mut b, i, h, 2, 6, 6, 4, 4, 4, has_dsa, false);
            }
            add_moe_ffn(&mut b, i, h, ff, 4);
        }
        let mut ops = vec![
            ai_ggml::DSV4_HC_COMB,
            ai_ggml::DSV4_HC_PRE,
            ai_ggml::DSV4_HC_POST,
        ];
        if has_dsa {
            ops.push(ai_ggml::LIGHTNING_INDEXER);
        }
        verify_dsa_mhc_prefill_decode(&b, arch, &ops, vocab);
    }
}
